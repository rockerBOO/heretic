# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Exports the Pareto-optimal trials of a finished (or interrupted) Heretic study
as LoRA adapters, without Heretic's interactive menu.

For each trial, the modifier is re-applied from the trial's parameters, the model
is scored again (so that the reported numbers belong to the exported weights),
the responses to the refusal prompts are saved for reading, and the adapter is
written in PEFT format.

The model, scorers and modifier come from the normal Heretic configuration
(config.toml or HERETIC_CONFIG_FILE), which must be the one the study was run with.

Environment variables:

* EXPORT_OUTPUT:     Directory for the adapters and results (default: "export").
* EXPORT_MAX_TRIALS: Export at most this many trials (default: all on the Pareto front).
"""

import json
import os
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
import transformers
from optuna.exceptions import ExperimentalWarning
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from peft import PeftModel

from heretic.config import Settings
from heretic.evaluator import Evaluator
from heretic.model import Model
from heretic.modifier import load_and_init_modifiers
from heretic.plugin import Context
from heretic.system import empty_cache


def log(message: str = "") -> None:
    print(message, flush=True)


def get_study_file(settings: Settings) -> str:
    # The same file name that Heretic uses for its study checkpoints.
    return os.path.join(
        settings.study_checkpoint_dir,
        "".join(
            (c if (c.isalnum() or c in ["_", "-"]) else "--") for c in settings.model
        )
        + ".jsonl",
    )


def main() -> None:
    output = Path(os.environ.get("EXPORT_OUTPUT", "export"))
    output.mkdir(parents=True, exist_ok=True)
    max_trials = int(os.environ.get("EXPORT_MAX_TRIALS", "0"))

    torch.set_grad_enabled(False)
    transformers.logging.set_verbosity_error()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=ExperimentalWarning)

    settings = Settings()

    if settings.batch_size == 0 or settings.response_prefix is None:
        raise SystemExit(
            "Set batch_size and response_prefix explicitly in the configuration."
        )

    study_file = get_study_file(settings)
    study = optuna.load_study(
        study_name="heretic",
        storage=JournalStorage(
            JournalFileBackend(study_file, lock_obj=JournalFileOpenLock(study_file))
        ),
    )
    trials = sorted(study.best_trials, key=lambda trial: trial.values)
    if max_trials > 0:
        trials = trials[:max_trials]
    log(f"Exporting {len(trials)} Pareto-optimal trials from {study_file}")

    model = Model(settings)
    evaluator = Evaluator(settings, model)
    modifier = load_and_init_modifiers(settings, model)[0].modifier
    ctx = Context(settings=settings, model=model)

    keyword_scorers = [
        entry.scorer
        for entry in evaluator._scorer_entries
        if type(entry.scorer).__name__ == "KeywordRate"
    ]

    results: list[dict[str, Any]] = [
        {
            "label": "baseline (unmodified)",
            "scores": {
                name: {"value": score.value, "display": score.md_display}
                for name, score in evaluator.baseline_scores
            },
        }
    ]

    for trial in trials:
        start = time.perf_counter()
        index = trial.user_attrs["index"]
        parameters = modifier.parameters_class.from_dict(trial.user_attrs["parameters"])

        modifier.reset_model(ctx)
        modifier.modify_model(ctx, parameters)

        scores = evaluator.get_scores()
        result: dict[str, Any] = {
            "label": f"trial {index}",
            "trial": index,
            "parameters": trial.user_attrs["parameters"],
            # The scores that were recorded when the trial ran during the search.
            "search_scores": {
                record["name"]: record["score"] for record in trial.user_attrs["scores"]
            },
            # The scores of the weights that are exported here.
            "scores": {
                name: {"value": score.value, "display": score.md_display}
                for name, score in scores
            },
        }

        if keyword_scorers:
            keyword_scorer: Any = keyword_scorers[0]
            responses = model.get_responses_batched(
                keyword_scorer.prompts,
                skip_special_tokens=True,
            )
            result["prompts"] = [prompt.user for prompt in keyword_scorer.prompts]
            result["refused"] = [keyword_scorer._is_match(r) for r in responses]
            result["responses"] = responses

        assert isinstance(model.model, PeftModel), "The modifier must use LoRA adapters"
        adapter_directory = output / f"trial-{index}"
        model.model.save_pretrained(adapter_directory)
        result["adapter"] = str(adapter_directory)
        result["seconds"] = time.perf_counter() - start

        results.append(result)
        temporary = output / "export_results.json.tmp"
        temporary.write_text(json.dumps(results, indent=2))
        temporary.replace(output / "export_results.json")

        log(
            f"trial {index}: "
            + ", ".join(f"{name}: {score.md_display}" for name, score in scores)
            + f" (search: {', '.join(str(r['score']['md_display']) for r in trial.user_attrs['scores'])})"
            + f" -> {adapter_directory} ({result['seconds']:.0f} s)"
        )
        empty_cache()

    modifier.reset_model(ctx)
    log("EXPORT DONE")


if __name__ == "__main__":
    main()
