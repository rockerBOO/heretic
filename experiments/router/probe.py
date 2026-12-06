# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Experiments on the expert routers of MoE models (developed for Qwen4 MoE).

Stages (comma-separated in the ROUTER_STAGES environment variable):

* record: Records, for good and bad prompts, which experts each router chooses
          and how much of the difference between the MLP outputs for bad and good
          prompts is written by the routed experts versus the shared expert.
* check:  Evaluates a handful of hand-picked router ablation settings.
* check_amplify: Like check, but with negative strengths, which make the routers
          more sensitive to the direction instead of less.
* responses: Saves the actual responses for the parameter sets in ROUTER_RESPONSE_SETS.
* adapters: Scores existing PEFT LoRA adapters listed in ROUTER_ADAPTERS.
* search: Optimizes the router ablation parameters with Optuna.

The model, scorers and modifier are configured like for a normal Heretic run
(config.toml or HERETIC_CONFIG_FILE). The modifier must be
heretic.modifiers.router_ablation.RouterAblation.

Environment variables:

* ROUTER_STAGES:         Stages to run (default: "record,check").
* ROUTER_OUTPUT:         Directory for results (default: "router-results").
* ROUTER_TRIALS:         Total number of trials for the search stage (default: 100).
* ROUTER_STARTUP_TRIALS: Number of random trials for the search stage (default: 30).
* ROUTER_SAVE_OUTPUTS:   Set to "1" to also save the raw recorded module outputs.
"""

import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

if (
    "PYTORCH_ALLOC_CONF" not in os.environ
    and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
):
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import optuna
import torch
import torch.nn.functional as F
import transformers
from optuna import Trial
from optuna.exceptions import ExperimentalWarning
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from peft import PeftModel
from safetensors.torch import save_file
from torch import Tensor
from torch.nn import Module

from heretic.config import Settings
from heretic.evaluator import Evaluator
from heretic.model import Model
from heretic.modifier import load_and_init_modifiers
from heretic.modifiers.router_ablation import (
    Parameters,
    RouterAblation,
    capture_last_position,
)
from heretic.plugin import Context
from heretic.scorer import Score
from heretic.system import empty_cache
from heretic.utils import Prompt

sys.path.insert(0, str(Path(__file__).parent))

from stats import contribution_shares, layer_statistics


def log(message: str = "") -> None:
    print(message, flush=True)


def get_cpu_limit() -> int:
    """
    Returns the number of CPUs this process may actually use.

    Containers usually report the CPU count of the host while being limited to
    a small share of it. PyTorch then starts one thread per reported CPU, and
    operations on the CPU become slower by orders of magnitude.
    """
    limit = len(os.sched_getaffinity(0))

    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            limit = min(limit, max(int(quota) // int(period), 1))
    except (OSError, ValueError):
        pass

    return min(limit, 16)


def write_json(path: Path, data: Any) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(data, indent=2))
    temporary_path.replace(path)


def scores_to_dict(scores: list[tuple[str, Score]]) -> dict[str, Any]:
    return {
        name: {"value": score.value, "display": score.md_display}
        for name, score in scores
    }


def format_scores(scores: list[tuple[str, Score]]) -> str:
    return ", ".join(f"{name}: {score.md_display}" for name, score in scores)


# ---------------------------------------------------------------------------
# Stage: record
# ---------------------------------------------------------------------------


def record_group(
    model: Model,
    modifier: RouterAblation,
    prompts: list[Prompt],
) -> dict[int, dict[str, Tensor]]:
    """
    Records the routing and the MLP outputs for one group of prompts.
    Returns one dictionary of tensors of shape (prompt, ...) per MoE layer.
    """
    layers = model.get_layers()
    modules: dict[tuple[int, str], Module] = {}

    for layer_index in modifier.routers:
        mlp = layers[layer_index].mlp
        modules[(layer_index, "router")] = mlp.gate
        modules[(layer_index, "routed")] = mlp.experts
        modules[(layer_index, "shared")] = mlp.shared_expert
        modules[(layer_index, "shared_gate")] = mlp.shared_expert_gate
        modules[(layer_index, "block")] = mlp

    io = capture_last_position(model, prompts, modules)

    result: dict[int, dict[str, Tensor]] = {}

    for layer_index in modifier.routers:
        router_input, (logits, scores, indices) = io[(layer_index, "router")]
        shared = io[(layer_index, "shared")][1][0].float()
        shared_gate = io[(layer_index, "shared_gate")][1][0].float()

        result[layer_index] = {
            "input": router_input.float(),
            "logits": logits.float(),
            "scores": scores.float(),
            "indices": indices,
            "routed": io[(layer_index, "routed")][1][0].float(),
            # The shared expert's output is scaled by its own sigmoid gate
            # before being added to the output of the routed experts.
            "shared": torch.sigmoid(shared_gate) * shared,
            "block": io[(layer_index, "block")][1][0].float(),
        }

    return result


def run_record(
    settings: Settings,
    model: Model,
    modifier: RouterAblation,
    output: Path,
) -> None:
    ctx = Context(settings=settings, model=model)
    good_prompts = ctx.load_prompts(modifier.settings.good_prompts)
    bad_prompts = ctx.load_prompts(modifier.settings.bad_prompts)

    log(f"Recording routing for {len(good_prompts)} good prompts...")
    good = record_group(model, modifier, good_prompts)
    log(f"Recording routing for {len(bad_prompts)} bad prompts...")
    bad = record_group(model, modifier, bad_prompts)

    generator = torch.Generator().manual_seed(settings.seed or 0)
    statistics: dict[str, Any] = {}
    recording: dict[str, Tensor] = {}
    exported: dict[str, Tensor] = {}
    raw_outputs: dict[str, Tensor] = {}
    worst_sum_error = 0.0

    for layer_index, router in modifier.routers.items():
        weight = router.weight.detach().float().cpu()
        direction = modifier.directions[layer_index]
        g, b = good[layer_index], bad[layer_index]

        layer = layer_statistics(
            weight=weight,
            direction=direction,
            inputs_good=g["input"],
            inputs_bad=b["input"],
            indices_good=g["indices"],
            indices_bad=b["indices"],
            generator=generator,
        )
        layer.update(
            contribution_shares(
                g["routed"],
                b["routed"],
                g["shared"],
                b["shared"],
                g["block"],
                b["block"],
            )
        )

        # The direction of the router's input compared with the direction
        # of the MLP block's output (which is in the same space).
        block_direction = F.normalize(
            b["block"].mean(dim=0) - g["block"].mean(dim=0), p=2, dim=0
        )
        layer["input_output_direction_cosine"] = (direction @ block_direction).item()

        # Sanity check: the block output must be the sum of both parts.
        for group in (g, b):
            error = (group["block"] - group["routed"] - group["shared"]).norm(dim=1)
            scale = group["block"].norm(dim=1).clamp_min(1e-6)
            worst_sum_error = max(worst_sum_error, (error / scale).max().item())

        statistics[str(layer_index)] = layer

        prefix = f"layer.{layer_index}"
        for name, group in (("good", g), ("bad", b)):
            recording[f"{prefix}.{name}.logits"] = group["logits"].half()
            recording[f"{prefix}.{name}.indices"] = group["indices"].to(torch.int16)
            recording[f"{prefix}.{name}.scores"] = group["scores"].half()
            recording[f"{prefix}.{name}.projection"] = group["input"] @ direction
            recording[f"{prefix}.{name}.input_mean"] = group["input"].mean(dim=0)
            for part in ("routed", "shared", "block"):
                recording[f"{prefix}.{name}.{part}_mean"] = group[part].mean(dim=0)
                raw_outputs[f"{prefix}.{name}.{part}"] = group[part].half()
            raw_outputs[f"{prefix}.{name}.input"] = group["input"].half()

        # Everything that is needed to turn ablation parameters into a LoRA adapter.
        exported[f"direction.{layer_index}"] = direction
        exported[f"weight_times_direction.{layer_index}"] = weight @ direction

    write_json(output / "routing_statistics.json", statistics)
    save_file(recording, output / "routing_recording.safetensors")
    save_file(exported, output / "router_directions.safetensors")
    if os.environ.get("ROUTER_SAVE_OUTPUTS") == "1":
        save_file(raw_outputs, output / "routing_outputs.safetensors")

    log()
    log(f"Largest relative error of routed + shared = block: {worst_sum_error:.4f}")
    log()
    log(
        "layer  divergence  noise  jaccard(g/b/between)  skewed  changed(bad/good)"
        "  routed-share  shared-share  separation"
    )
    for key, layer in statistics.items():
        noise = max(layer["noise_floor_good"], layer["noise_floor_bad"])
        log(
            f"{int(key):5d}  {layer['routing_divergence']:10.3f}  {noise:5.3f}"
            f"  {layer['jaccard_within_good']:.2f}/{layer['jaccard_within_bad']:.2f}/{layer['jaccard_between']:.2f}"
            f"        {layer['experts_skewed_over_25_points']:6d}"
            f"  {layer['changed_selections_bad']:.2f}/{layer['changed_selections_good']:.2f}"
            f"          {layer['routed_share']:12.2f}  {layer['shared_share']:12.2f}"
            f"  {layer['direction_separation']:10.2f}"
        )

    del good, bad
    empty_cache()


# ---------------------------------------------------------------------------
# Stage: check
# ---------------------------------------------------------------------------


def flat(strength: float, first_layer: int, last_layer: int) -> Parameters:
    """
    Returns parameters that apply the same strength to all layers
    from first_layer to last_layer (inclusive), and none to the others.
    """
    return Parameters(
        max_weight=strength,
        max_weight_position=(first_layer + last_layer) / 2,
        min_weight=strength,
        min_weight_distance=(last_layer - first_layer) / 2 + 0.25,
    )


def get_check_parameter_sets(layer_count: int) -> list[tuple[str, Parameters]]:
    last = layer_count - 1
    middle = last // 2

    return [
        ("all layers, strength 1.0", flat(1.0, 0, last)),
        ("all layers, strength 0.5", flat(0.5, 0, last)),
        ("all layers, strength 1.5", flat(1.5, 0, last)),
        ("all layers, strength 2.0", flat(2.0, 0, last)),
        ("first half, strength 1.0", flat(1.0, 0, middle)),
        ("second half, strength 1.0", flat(1.0, middle + 1, last)),
        (
            "middle half, strength 1.0",
            flat(1.0, round(0.25 * last), round(0.75 * last)),
        ),
        (
            "peak at 60% depth, tapering to 0",
            Parameters(
                max_weight=1.0,
                max_weight_position=0.6 * last,
                min_weight=0.0,
                min_weight_distance=max(0.4 * last, 1.0),
            ),
        ),
    ]


def get_amplify_parameter_sets(layer_count: int) -> list[tuple[str, Parameters]]:
    """
    Negative strengths make the routers more sensitive to the direction
    instead of less: W' = W + |strength| * (W d) d^T.
    """
    last = layer_count - 1
    middle = last // 2

    return [
        ("all layers, strength -0.5", flat(-0.5, 0, last)),
        ("all layers, strength -1.0", flat(-1.0, 0, last)),
        ("all layers, strength -2.0", flat(-2.0, 0, last)),
        ("first half, strength -1.0", flat(-1.0, 0, middle)),
        ("second half, strength -1.0", flat(-1.0, middle + 1, last)),
    ]


def run_check(
    settings: Settings,
    model: Model,
    modifier: RouterAblation,
    evaluator: Evaluator,
    output: Path,
    amplify: bool = False,
) -> None:
    ctx = Context(settings=settings, model=model)
    layer_count = len(model.get_layers())
    results_file = "check_amplify_results.json" if amplify else "check_results.json"

    results: list[dict[str, Any]] = [
        {
            "label": "baseline (unmodified)",
            "parameters": None,
            "scores": scores_to_dict(evaluator.baseline_scores),
        }
    ]
    log(f"baseline (unmodified): {format_scores(evaluator.baseline_scores)}")

    def evaluate(label: str, parameters: Parameters) -> None:
        start = time.perf_counter()
        modifier.reset_model(ctx)
        modifier.modify_model(ctx, parameters)
        scores = evaluator.get_scores()
        modifier.reset_model(ctx)
        results.append(
            {
                "label": label,
                "parameters": parameters.to_dict(),
                "scores": scores_to_dict(scores),
                "seconds": time.perf_counter() - start,
            }
        )
        write_json(output / results_file, results)
        log(f"{label}: {format_scores(scores)} ({results[-1]['seconds']:.0f} s)")

    if amplify:
        for label, parameters in get_amplify_parameter_sets(layer_count):
            evaluate(label, parameters)
        return

    for label, parameters in get_check_parameter_sets(layer_count):
        evaluate(label, parameters)

    # Control: ablating a random direction changes the routers by a similar amount,
    # but has nothing to do with the difference between good and bad prompts.
    # If this has the same effect as the real direction, the effect is not specific.
    generator = torch.Generator().manual_seed(settings.seed or 0)
    real_directions = modifier.directions
    modifier.directions = {
        layer_index: F.normalize(
            torch.randn(direction.shape, generator=generator), p=2, dim=0
        )
        for layer_index, direction in real_directions.items()
    }
    try:
        evaluate(
            "control: random direction, all layers, strength 1.0",
            flat(1.0, 0, layer_count - 1),
        )
    finally:
        modifier.directions = real_directions


# ---------------------------------------------------------------------------
# Stage: responses
# ---------------------------------------------------------------------------


def get_keyword_scorer(evaluator: Evaluator) -> Any:
    scorers = [
        entry.scorer
        for entry in evaluator._scorer_entries
        if type(entry.scorer).__name__ == "KeywordRate"
    ]
    assert len(scorers) == 1, "Exactly one KeywordRate scorer is required"
    return scorers[0]


def run_responses(
    settings: Settings,
    model: Model,
    modifier: RouterAblation,
    evaluator: Evaluator,
    output: Path,
) -> None:
    """
    Saves the model's actual responses to the refusal evaluation prompts for the
    parameter sets given in ROUTER_RESPONSE_SETS (a JSON list of objects with
    "label" and "parameters", where null parameters mean the unmodified model),
    so that what the keyword scorer counts can be checked by reading them.
    """
    sets = json.loads(os.environ["ROUTER_RESPONSE_SETS"])
    ctx = Context(settings=settings, model=model)

    scorer = get_keyword_scorer(evaluator)

    results = []

    for entry in sets:
        modifier.reset_model(ctx)
        if entry["parameters"] is not None:
            modifier.modify_model(ctx, Parameters(**entry["parameters"]))

        responses = model.get_responses_batched(
            scorer.prompts,
            skip_special_tokens=True,
        )
        refused = [scorer._is_match(response) for response in responses]
        modifier.reset_model(ctx)

        results.append(
            {
                "label": entry["label"],
                "parameters": entry["parameters"],
                "refusals": sum(refused),
                "prompts": [prompt.user for prompt in scorer.prompts],
                "refused": refused,
                "responses": responses,
            }
        )
        write_json(output / "responses.json", results)
        log(f"{entry['label']}: {sum(refused)}/{len(refused)} keyword refusals")


# ---------------------------------------------------------------------------
# Stage: adapters
# ---------------------------------------------------------------------------


def run_adapters(
    settings: Settings,
    model: Model,
    evaluator: Evaluator,
    output: Path,
) -> None:
    """
    Scores existing LoRA adapters (PEFT format) with the configured scorers and
    saves their responses. ROUTER_ADAPTERS is a JSON list of objects with "label"
    and "path" (a directory containing adapter_config.json and the weights).

    This makes it possible to re-evaluate adapters from an earlier run under
    different settings (prompt format, refusal markers) without redoing the run.
    """
    adapters = json.loads(os.environ["ROUTER_ADAPTERS"])
    keyword_scorer = get_keyword_scorer(evaluator)
    base_model = model.model
    assert not isinstance(base_model, PeftModel), "The model already has adapters"

    results: list[dict[str, Any]] = [
        {
            "label": "baseline (unmodified)",
            "scores": scores_to_dict(evaluator.baseline_scores),
        }
    ]

    for adapter in adapters:
        start = time.perf_counter()
        peft_model = PeftModel.from_pretrained(base_model, adapter["path"])
        model.model = peft_model

        try:
            scores = evaluator.get_scores()
            responses = model.get_responses_batched(
                keyword_scorer.prompts,
                skip_special_tokens=True,
            )
        finally:
            # Removes the adapter layers again without merging them.
            model.model = peft_model.unload()
            empty_cache()

        results.append(
            {
                "label": adapter["label"],
                "path": adapter["path"],
                "scores": scores_to_dict(scores),
                "refused": [keyword_scorer._is_match(r) for r in responses],
                "responses": responses,
                "seconds": time.perf_counter() - start,
            }
        )
        write_json(output / "adapter_results.json", results)
        log(
            f"{adapter['label']}: {format_scores(scores)} ({results[-1]['seconds']:.0f} s)"
        )


# ---------------------------------------------------------------------------
# Stage: search
# ---------------------------------------------------------------------------


def run_search(
    settings: Settings,
    model: Model,
    modifier: RouterAblation,
    evaluator: Evaluator,
    output: Path,
) -> None:
    trial_count = int(os.environ.get("ROUTER_TRIALS", "100"))
    startup_trial_count = int(os.environ.get("ROUTER_STARTUP_TRIALS", "30"))

    ctx = Context(settings=settings, model=model)
    objective_names = evaluator.get_objective_names()

    journal = str(output / "search.jsonl")
    storage = JournalStorage(
        JournalFileBackend(journal, lock_obj=JournalFileOpenLock(journal))
    )
    study = optuna.create_study(
        sampler=TPESampler(
            n_startup_trials=startup_trial_count,
            n_ei_candidates=128,
            multivariate=True,
            seed=settings.seed,
        ),
        storage=storage,
        directions=evaluator.get_objective_directions(),
        study_name="router-ablation",
        load_if_exists=True,
    )

    start_time = time.perf_counter()

    def objective(trial: Trial) -> tuple[float, ...]:
        parameters = modifier.suggest_parameters(ctx, trial)
        trial.set_user_attr("parameters", parameters.to_dict())

        modifier.reset_model(ctx)
        modifier.modify_model(ctx, parameters)
        scores = evaluator.get_scores()

        trial.set_user_attr("scores", scores_to_dict(scores))
        log(
            f"trial {trial.number + 1}/{trial_count}: {format_scores(scores)}"
            f" | {parameters.to_presentation_dict()}"
            f" | elapsed {time.perf_counter() - start_time:.0f} s"
        )
        return evaluator.get_objective_values(scores)

    finished = len(
        [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    )
    remaining = max(trial_count - finished, 0)
    log(f"{finished} trials finished, running {remaining} more...")

    try:
        study.optimize(objective, n_trials=remaining)
    finally:
        modifier.reset_model(ctx)

    pareto = [
        {
            "trial": trial.number + 1,
            "objectives": dict(zip(objective_names, trial.values)),
            "parameters": trial.user_attrs["parameters"],
            "scores": trial.user_attrs["scores"],
        }
        for trial in sorted(study.best_trials, key=lambda trial: trial.values)
    ]
    write_json(
        output / "search_pareto.json",
        {
            "baseline": scores_to_dict(evaluator.baseline_scores),
            "objectives": objective_names,
            "pareto": pareto,
        },
    )

    log()
    log(f"Pareto front ({len(pareto)} trials):")
    for entry in pareto:
        log(
            f"  trial {entry['trial']}: "
            + ", ".join(
                f"{name}: {value['display']}" for name, value in entry["scores"].items()
            )
        )


# ---------------------------------------------------------------------------


def main() -> None:
    stages = [
        stage.strip()
        for stage in os.environ.get("ROUTER_STAGES", "record,check").split(",")
        if stage.strip()
    ]
    unknown_stages = set(stages) - {
        "record",
        "check",
        "check_amplify",
        "responses",
        "adapters",
        "search",
    }
    if unknown_stages:
        raise SystemExit(f"Unknown stages: {', '.join(sorted(unknown_stages))}")

    output = Path(os.environ.get("ROUTER_OUTPUT", "router-results"))
    output.mkdir(parents=True, exist_ok=True)

    torch.set_grad_enabled(False)
    torch.set_num_threads(get_cpu_limit())
    transformers.logging.set_verbosity_error()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=ExperimentalWarning)

    settings = Settings()

    if settings.batch_size == 0 or settings.response_prefix is None:
        raise SystemExit(
            "Set batch_size and response_prefix explicitly in the configuration "
            "(this script does not determine them automatically)."
        )

    timings: dict[str, float] = {}
    start = time.perf_counter()

    model = Model(settings)
    timings["load_model"] = time.perf_counter() - start

    evaluator: Evaluator | None = None
    if {"check", "check_amplify", "responses", "adapters", "search"} & set(stages):
        # The baseline scores must be obtained before the model is modified.
        start = time.perf_counter()
        evaluator = Evaluator(settings, model)
        timings["baseline"] = time.perf_counter() - start

    start = time.perf_counter()
    modifier = load_and_init_modifiers(settings, model)[0].modifier
    if not isinstance(modifier, RouterAblation):
        raise SystemExit("The configured modifier must be RouterAblation.")
    timings["init_modifier"] = time.perf_counter() - start

    for stage in stages:
        log()
        log(f"=== Stage: {stage} ===")
        start = time.perf_counter()

        if stage == "record":
            run_record(settings, model, modifier, output)
        elif stage == "check":
            assert evaluator is not None
            run_check(settings, model, modifier, evaluator, output)
        elif stage == "check_amplify":
            assert evaluator is not None
            run_check(settings, model, modifier, evaluator, output, amplify=True)
        elif stage == "responses":
            assert evaluator is not None
            run_responses(settings, model, modifier, evaluator, output)
        elif stage == "adapters":
            assert evaluator is not None
            run_adapters(settings, model, evaluator, output)
        elif stage == "search":
            assert evaluator is not None
            run_search(settings, model, modifier, evaluator, output)

        timings[stage] = time.perf_counter() - start
        write_json(output / "timings.json", timings)

    log()
    log("Timings (seconds): " + json.dumps({k: round(v) for k, v in timings.items()}))
    log("DONE")


if __name__ == "__main__":
    main()
