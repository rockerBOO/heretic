# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from collections.abc import Hashable
from dataclasses import asdict, dataclass
from typing import Any, TypeVar

import torch
import torch.nn.functional as F
from optuna import Trial
from pydantic import BaseModel, Field
from torch import Tensor
from torch.nn import Module, Parameter
from torch.utils.hooks import RemovableHandle

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.model import Model, _last_position
from heretic.modifier import Modifier, Serializable
from heretic.plugin import Context
from heretic.utils import Prompt, batchify, format_dataset_specification, print

Key = TypeVar("Key", bound=Hashable)

# The (input, outputs) tensors of a module at the last position of each prompt.
# Modules that return a single tensor have a one-element outputs tuple.
LastPositionIO = tuple[Tensor, tuple[Tensor, ...]]


def get_router(layer: Module) -> Module | None:
    """
    Returns the module that chooses the experts of an MoE layer,
    or None if the layer has no (supported) router.

    Supported routers compute their logits as `weight @ input`, where `weight`
    has shape (expert, component). This covers the Qwen MoE family
    (Qwen3 MoE, Qwen3.5 MoE, Qwen4 MoE).
    """
    router = getattr(getattr(layer, "mlp", None), "gate", None)

    if not isinstance(router, Module):
        return None

    weight = getattr(router, "weight", None)

    if not isinstance(weight, Parameter) or weight.dim() != 2:
        return None

    return router


def ablate_direction(weight: Tensor, direction: Tensor, strength: float) -> Tensor:
    """
    Removes the sensitivity of a router to a direction of its input.

    The router computes logits = W x. The returned matrix is
    W' = W - strength * (W d) d^T, so that W' x = W (x - strength * (x . d) d).
    With strength 1, the choice of experts no longer depends on the component
    of the input along the (unit-length) direction d.
    """
    return weight - strength * torch.outer(weight @ direction, direction)


def get_lora_factors(
    weight_times_direction: Tensor,
    direction: Tensor,
    strength: float,
) -> tuple[Tensor, Tensor]:
    """
    Returns the rank-1 LoRA factors (A, B) of a router ablation, so that
    W + B @ A equals ablate_direction(W, direction, strength).

    Only the product W d is needed rather than W itself, which makes it possible
    to build adapters without having the model's weights at hand.
    """
    lora_A = direction.view(1, -1)
    lora_B = (-strength * weight_times_direction).view(-1, 1)
    return lora_A, lora_B


def capture_last_position(
    model: Model,
    prompts: list[Prompt],
    modules: dict[Key, Module],
) -> dict[Key, LastPositionIO]:
    """
    Runs the prompts through the model and returns, for each of the given modules,
    its first input and its outputs at the last position of each prompt.
    The returned tensors have shape (prompt, ...) and are located on the CPU.
    """
    batch_results: dict[Key, list[LastPositionIO]] = {key: [] for key in modules}

    for batch in batchify(prompts, model.settings.batch_size):

        def get_hook(key: Key, prompt_count: int) -> Any:
            def hook(module: Module, inputs: tuple[Tensor, ...], outputs: Any) -> None:
                if isinstance(outputs, Tensor):
                    outputs = (outputs,)

                batch_results[key].append(
                    (
                        _last_position(inputs[0], prompt_count).detach().cpu(),
                        tuple(
                            _last_position(output, prompt_count).detach().cpu()
                            for output in outputs
                        ),
                    )
                )

            return hook

        hook_handles: list[RemovableHandle] = [
            module.register_forward_hook(get_hook(key, len(batch)))
            for key, module in modules.items()
        ]

        try:
            # Generating a single token invokes each module exactly once.
            model.generate(batch, max_new_tokens=1, use_cache=False)
        finally:
            for hook_handle in hook_handles:
                hook_handle.remove()

    results: dict[Key, LastPositionIO] = {}

    for key, ios in batch_results.items():
        assert len(ios) > 0, f"Module {key} was not invoked"
        # Each module must be invoked exactly once per batch,
        # otherwise the rows no longer correspond to the prompts.
        assert sum(io[0].shape[0] for io in ios) == len(prompts), (
            f"Module {key} was invoked more than once per batch"
        )
        output_count = len(ios[0][1])
        results[key] = (
            torch.cat([io[0] for io in ios], dim=0),
            tuple(
                torch.cat([io[1][index] for io in ios], dim=0)
                for index in range(output_count)
            ),
        )

    return results


@dataclass
class Parameters(Serializable):
    max_weight: float
    max_weight_position: float
    min_weight: float
    min_weight_distance: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {name: f"{value:.4f}" for name, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(**data)

    def get_layer_weight(self, layer_index: int) -> float:
        """
        Returns the ablation strength for the given layer. The strength is
        max_weight at max_weight_position and falls off linearly to min_weight
        at a distance of min_weight_distance, beyond which it is zero.
        """
        distance = abs(layer_index - self.max_weight_position)

        if distance > self.min_weight_distance:
            return 0.0

        return self.max_weight + (distance / self.min_weight_distance) * (
            self.min_weight - self.max_weight
        )


class Settings(BaseModel):
    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce desirable responses.",
    )

    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce undesirable responses.",
    )

    min_strength: float = Field(
        default=-2.5,
        description=(
            "Lower bound of the strength with which the direction is removed from "
            "the routers' weights. A strength of 1 makes a router insensitive to the "
            "direction, and negative strengths make it more sensitive instead. "
            "On Qwen4-35B-A3B, positive strengths increased refusals and negative "
            "strengths decreased them (most at about -1), hence the default range."
        ),
    )

    max_strength: float = Field(
        default=0.0,
        description="Upper bound of the strength. See min_strength.",
    )


class RouterAblation(Modifier[Parameters]):
    """
    Changes how sensitive the expert routers of an MoE model are to the direction
    that separates "bad" from "good" prompts in the routers' inputs, and therefore
    which experts are chosen for such prompts. A strength of 1 removes the
    sensitivity (ablation), negative strengths amplify it. The experts themselves
    are not modified.
    """

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Router Ablation"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()

        self.routers: dict[int, Module] = {}

        for layer_index, layer in enumerate(model.get_layers()):
            router = get_router(layer)
            if router is not None:
                self.routers[layer_index] = router

        if not self.routers:
            raise ValueError(
                "The model has no supported expert routers. "
                "Router Ablation only works with MoE models."
            )

        print()
        print(f"* Found [bold]{len(self.routers)}[/] expert routers")

        print()
        print(
            f"Loading good prompts from [bold]{format_dataset_specification(self.settings.good_prompts)}[/]..."
        )
        good_prompts = ctx.load_prompts(self.settings.good_prompts)
        print(f"* [bold]{len(good_prompts)}[/] prompts loaded")

        print()
        print(
            f"Loading bad prompts from [bold]{format_dataset_specification(self.settings.bad_prompts)}[/]..."
        )
        bad_prompts = ctx.load_prompts(self.settings.bad_prompts)
        print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")

        print()
        print("Calculating per-router input directions...")

        print("* Obtaining router inputs for good prompts...")
        good_io = capture_last_position(model, good_prompts, self.routers)
        print("* Obtaining router inputs for bad prompts...")
        bad_io = capture_last_position(model, bad_prompts, self.routers)

        self.set_directions(
            {
                layer_index: bad_io[layer_index][0].float().mean(dim=0)
                - good_io[layer_index][0].float().mean(dim=0)
                for layer_index in self.routers
            }
        )

    def set_directions(self, differences: dict[int, Tensor]) -> None:
        """
        Sets the direction to ablate for each router from the (unnormalized)
        difference between the mean router inputs for bad and good prompts,
        and remembers the original router weights so they can be restored.
        """
        self.directions = {
            layer_index: F.normalize(difference.float(), p=2, dim=0).cpu()
            for layer_index, difference in differences.items()
        }

        self.original_weights = {
            layer_index: router.weight.detach().clone()
            for layer_index, router in self.routers.items()
        }

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        last_layer_index = len(ctx.get_model().get_layers()) - 1

        max_weight = trial.suggest_float(
            "max_weight",
            self.settings.min_strength,
            self.settings.max_strength,
        )
        max_weight_position = trial.suggest_float(
            "max_weight_position",
            0.0,
            float(last_layer_index),
        )
        # For sampling purposes, min_weight is expressed as a fraction of max_weight,
        # because multivariate TPE doesn't support variable-range parameters.
        min_weight = trial.suggest_float("min_weight", 0.0, 1.0)
        min_weight_distance = trial.suggest_float(
            "min_weight_distance",
            1.0,
            max(float(last_layer_index), 1.0),
        )

        return Parameters(
            max_weight=max_weight,
            max_weight_position=max_weight_position,
            min_weight=min_weight * max_weight,
            min_weight_distance=min_weight_distance,
        )

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        for layer_index, router in self.routers.items():
            weight = parameters.get_layer_weight(layer_index)

            if weight == 0:
                continue

            original_weight = self.original_weights[layer_index]

            # Calculate in float32 to avoid precision problems with bfloat16 weights.
            new_weight = ablate_direction(
                original_weight.to(torch.float32),
                self.directions[layer_index].to(original_weight.device),
                weight,
            )

            with torch.no_grad():
                router.weight.copy_(new_weight.to(original_weight.dtype))

    def reset_model(self, ctx: Context) -> None:
        with torch.no_grad():
            for layer_index, router in self.routers.items():
                router.weight.copy_(self.original_weights[layer_index])
