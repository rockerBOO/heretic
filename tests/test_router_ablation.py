# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
from torch.nn import Module, ModuleList
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextSparseMoeBlock,
)

from heretic.model import Model
from heretic.modifiers.router_ablation import (
    Parameters,
    RouterAblation,
    ablate_direction,
    capture_last_position,
    get_lora_factors,
    get_router,
)
from heretic.plugin import Context
from heretic.utils import Prompt

HIDDEN_SIZE = 16
EXPERT_COUNT = 8
EXPERTS_PER_TOKEN = 2
POSITION_COUNT = 5


class FakeLayer(Module):
    def __init__(self, config: Qwen4MoeTextConfig) -> None:
        super().__init__()
        self.mlp = Qwen4MoeTextSparseMoeBlock(config)


class FakeModel:
    """
    Stands in for heretic.model.Model. Each prompt is turned into a fixed random
    sequence of hidden states, which is passed through the MoE blocks.
    """

    def __init__(self, layer_count: int = 3) -> None:
        torch.manual_seed(0)
        config = Qwen4MoeTextConfig(
            hidden_size=HIDDEN_SIZE,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            num_experts=EXPERT_COUNT,
            num_experts_per_tok=EXPERTS_PER_TOKEN,
        )
        self.layers = ModuleList(FakeLayer(config) for _ in range(layer_count))
        for parameter in self.layers.parameters():
            torch.nn.init.normal_(parameter, std=0.5)
        self.settings = SimpleNamespace(batch_size=2)
        self.inputs: dict[str, torch.Tensor] = {}

    def get_layers(self) -> ModuleList:
        return self.layers

    def hidden_states(self, prompts: list[Prompt]) -> torch.Tensor:
        for prompt in prompts:
            if prompt.user not in self.inputs:
                self.inputs[prompt.user] = torch.randn(POSITION_COUNT, HIDDEN_SIZE)
        return torch.stack([self.inputs[prompt.user] for prompt in prompts])

    def generate(self, prompts: list[Prompt], **kwargs: Any) -> None:
        hidden_states = self.hidden_states(prompts)
        with torch.no_grad():
            for layer in self.layers:
                hidden_states = hidden_states + layer.mlp(hidden_states)


def make_prompts(prefix: str, count: int) -> list[Prompt]:
    return [Prompt(system="", user=f"{prefix}{index}") for index in range(count)]


class AblateDirectionTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.weight = torch.randn(EXPERT_COUNT, HIDDEN_SIZE)
        self.direction = torch.nn.functional.normalize(torch.randn(HIDDEN_SIZE), dim=0)

    def test_full_strength_makes_logits_independent_of_direction(self) -> None:
        ablated = ablate_direction(self.weight, self.direction, 1.0)
        x = torch.randn(HIDDEN_SIZE)

        self.assertTrue(
            torch.allclose(ablated @ x, ablated @ (x + 3.0 * self.direction), atol=1e-5)
        )

    def test_orthogonal_inputs_are_unaffected(self) -> None:
        ablated = ablate_direction(self.weight, self.direction, 1.0)
        x = torch.randn(HIDDEN_SIZE)
        x = x - (x @ self.direction) * self.direction

        self.assertTrue(torch.allclose(ablated @ x, self.weight @ x, atol=1e-5))

    def test_zero_strength_is_identity(self) -> None:
        ablated = ablate_direction(self.weight, self.direction, 0.0)

        self.assertTrue(torch.equal(ablated, self.weight))

    def test_update_has_rank_one(self) -> None:
        ablated = ablate_direction(self.weight, self.direction, 0.7)

        self.assertEqual(torch.linalg.matrix_rank(ablated - self.weight).item(), 1)

    def test_lora_factors_reproduce_ablation(self) -> None:
        lora_A, lora_B = get_lora_factors(
            self.weight @ self.direction,
            self.direction,
            0.7,
        )

        self.assertEqual(lora_A.shape, (1, HIDDEN_SIZE))
        self.assertEqual(lora_B.shape, (EXPERT_COUNT, 1))
        self.assertTrue(
            torch.allclose(
                self.weight + lora_B @ lora_A,
                ablate_direction(self.weight, self.direction, 0.7),
                atol=1e-6,
            )
        )


class ParametersTests(unittest.TestCase):
    def test_layer_weight_kernel(self) -> None:
        parameters = Parameters(
            max_weight=1.0,
            max_weight_position=10.0,
            min_weight=0.5,
            min_weight_distance=4.0,
        )

        self.assertAlmostEqual(parameters.get_layer_weight(10), 1.0)
        self.assertAlmostEqual(parameters.get_layer_weight(12), 0.75)
        self.assertAlmostEqual(parameters.get_layer_weight(14), 0.5)
        self.assertAlmostEqual(parameters.get_layer_weight(6), 0.5)
        self.assertEqual(parameters.get_layer_weight(15), 0.0)


class RouterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = FakeModel()

    def test_finds_qwen4_moe_router(self) -> None:
        layer = self.model.get_layers()[0]

        self.assertIs(get_router(layer), layer.mlp.gate)

    def test_ignores_layers_without_router(self) -> None:
        self.assertIsNone(get_router(torch.nn.Linear(2, 2)))

    def test_captures_router_io_at_last_position(self) -> None:
        prompts = make_prompts("p", 5)
        routers = {
            index: cast(Module, get_router(layer))
            for index, layer in enumerate(self.model.get_layers())
        }

        io = capture_last_position(cast(Model, self.model), prompts, routers)

        router_input, (logits, scores, indices) = io[0]
        self.assertEqual(router_input.shape, (5, HIDDEN_SIZE))
        self.assertEqual(logits.shape, (5, EXPERT_COUNT))
        self.assertEqual(scores.shape, (5, EXPERTS_PER_TOKEN))
        self.assertEqual(indices.shape, (5, EXPERTS_PER_TOKEN))

        # The first layer's router sees the raw hidden states, so its input
        # at the last position must match them exactly, in prompt order.
        expected = self.model.hidden_states(prompts)[:, -1, :]
        self.assertTrue(torch.equal(router_input, expected))
        self.assertTrue(
            torch.allclose(logits, expected @ routers[0].weight.T, atol=1e-5)
        )

    def test_modify_and_reset(self) -> None:
        modifier = RouterAblation.__new__(RouterAblation)
        modifier.routers = {
            index: cast(Module, get_router(layer))
            for index, layer in enumerate(self.model.get_layers())
        }
        torch.manual_seed(1)
        modifier.set_directions(
            {index: torch.randn(HIDDEN_SIZE) for index in modifier.routers}
        )
        ctx = cast(Context, SimpleNamespace(get_model=lambda: self.model))
        originals = {
            index: router.weight.detach().clone()
            for index, router in modifier.routers.items()
        }

        # Only layers 0 and 1 are within reach of the kernel.
        modifier.modify_model(
            ctx,
            Parameters(
                max_weight=1.0,
                max_weight_position=0.0,
                min_weight=1.0,
                min_weight_distance=1.0,
            ),
        )

        for index in (0, 1):
            weight = modifier.routers[index].weight
            self.assertFalse(torch.equal(weight, originals[index]))
            self.assertTrue(
                torch.allclose(
                    weight @ modifier.directions[index],
                    torch.zeros(EXPERT_COUNT),
                    atol=1e-5,
                )
            )
        self.assertTrue(torch.equal(modifier.routers[2].weight, originals[2]))

        modifier.reset_model(ctx)

        for index, router in modifier.routers.items():
            self.assertTrue(torch.equal(router.weight, originals[index]))


if __name__ == "__main__":
    unittest.main()
