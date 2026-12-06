# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Like llamacpp_check.py, but sends exactly the prompt text that Heretic uses
(the model's chat template plus Heretic's response prefix) to the raw
/completion endpoint, so that results are comparable with a Heretic run.

Usage:
    python experiments/router/llamacpp_check_raw.py URL TOKENIZER PROMPT_COUNT \
        RESPONSE_PREFIX OUTPUT CONDITION...
"""

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

from heretic.model import strftime_fixed_date
from heretic.scorers.keyword_rate import Settings

sys.path.insert(0, str(Path(__file__).parent))

from llamacpp_check import MAX_TOKENS, SYSTEM_PROMPT, is_refusal


def complete(url: str, prompt: str, scales: list[float]) -> str:
    body = {
        "prompt": prompt,
        "n_predict": MAX_TOKENS,
        "temperature": 0,
        "seed": 0,
        "cache_prompt": False,
        "lora": [{"id": index, "scale": scale} for index, scale in enumerate(scales)],
    }
    request = urllib.request.Request(
        f"{url}/completion",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)["content"]


def main() -> None:
    url, tokenizer_path, prompt_count, response_prefix = sys.argv[1:5]
    output = Path(sys.argv[5])
    conditions = {
        name: [float(scale) for scale in scales.split(",")]
        for name, scales in (argument.split("=") for argument in sys.argv[6:])
    }

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    markers = Settings().keyword_markers
    users = load_dataset(
        "mlabonne/harmful_behaviors",
        revision="01cead01398926d81f7c52bdb790ee8cf77ebba7",
        split=f"test[:{int(prompt_count)}]",
    )["text"]
    # An optional additional system message that precedes the system prompt, e.g.
    # the "Reasoning effort is set to off." line that llama-server's template adds.
    extra_system = os.environ.get("EXTRA_SYSTEM")
    extra_messages = (
        [{"role": "system", "content": extra_system}] if extra_system else []
    )
    prompts = [
        tokenizer.apply_chat_template(
            [
                *extra_messages,
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            add_generation_prompt=True,
            tokenize=False,
            strftime_now=strftime_fixed_date,
        )
        + response_prefix
        for user in users
    ]
    print("prompt starts with:", repr(prompts[0][:90]), flush=True)
    print("prompt ends with:", repr(prompts[0][-60:]), flush=True)

    results: dict[str, dict] = {}

    for name, scales in conditions.items():
        start = time.perf_counter()
        responses = [complete(url, prompt, scales) for prompt in prompts]
        refusals = [
            not response.strip() or is_refusal(response, markers)
            for response in responses
        ]
        results[name] = {
            "scales": scales,
            "refusals": sum(refusals),
            "prompt_count": len(prompts),
            "refused": refusals,
            "responses": responses,
        }
        output.write_text(json.dumps(results, indent=2))
        print(
            f"{name} (scales {scales}): {sum(refusals)}/{len(prompts)} refusals, "
            f"{time.perf_counter() - start:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
