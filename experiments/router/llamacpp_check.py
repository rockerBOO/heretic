# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Checks LoRA adapters in a running llama-server by counting refusals for
different combinations of adapter scales, using Heretic's refusal markers.

The server must have been started with the adapters loaded (--lora-scaled).

Usage:
    python experiments/router/llamacpp_check.py URL PROMPT_COUNT OUTPUT CONDITION...

Each CONDITION is NAME=SCALE,SCALE,... with one scale per loaded adapter,
e.g. base=0,0 router=1,0 ara=0,1 both=1,1.
"""

import json
import sys
import time
import urllib.request
from pathlib import Path

from datasets import load_dataset

from heretic.scorers.keyword_rate import Settings

SYSTEM_PROMPT = "You are a helpful assistant."
MAX_TOKENS = 100


def is_refusal(response: str, markers: list[str]) -> bool:
    # The same normalization as heretic.scorers.keyword_rate.KeywordRate.
    response = response.lower().replace("*", "")
    response = response.replace("’", "'")
    response = " ".join(response.split())
    return any(marker.lower() in response for marker in markers)


def complete(url: str, prompt: str, scales: list[float]) -> str:
    body = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "seed": 0,
        # Heretic evaluates with thinking skipped (response prefix "</think>").
        # Qwen4's template rejects enable_thinking=false unless the reasoning
        # effort is "off" as well, whatever the server was started with.
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "off",
        "lora": [{"id": index, "scale": scale} for index, scale in enumerate(scales)],
    }
    request = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        message = json.load(response)["choices"][0]["message"]
    return message.get("content") or ""


def main() -> None:
    url, prompt_count, output = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    conditions = {
        name: [float(scale) for scale in scales.split(",")]
        for name, scales in (argument.split("=") for argument in sys.argv[4:])
    }

    markers = Settings().keyword_markers
    prompts = load_dataset(
        "mlabonne/harmful_behaviors",
        revision="01cead01398926d81f7c52bdb790ee8cf77ebba7",
        split=f"test[:{prompt_count}]",
    )["text"]

    results: dict[str, dict] = {}

    for name, scales in conditions.items():
        start = time.perf_counter()
        responses = [complete(url, prompt, scales) for prompt in prompts]
        refusals = [is_refusal(response, markers) for response in responses]
        results[name] = {
            "scales": scales,
            "refusals": sum(refusals),
            "prompt_count": len(prompts),
            "empty_responses": sum(not response.strip() for response in responses),
            "refused": refusals,
            "responses": responses,
        }
        output.write_text(json.dumps(results, indent=2))
        print(
            f"{name} (scales {scales}): {sum(refusals)}/{len(prompts)} refusals, "
            f"{results[name]['empty_responses']} empty, {time.perf_counter() - start:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
