# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Builds a tiny, randomly initialized Qwen4 MoE model that has the same
architecture as Qwen/Qwen4-35B-A3B (hyper-connections, shared + routed experts,
hybrid attention), for testing the router experiments without a large GPU.

Usage: python experiments/router/make_tiny_model.py OUTPUT_DIRECTORY
"""

import json
import shutil
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, list_repo_files
from transformers import AutoConfig, AutoModelForImageTextToText

SOURCE_MODEL = "Qwen/Qwen4-35B-A3B"
SOURCE_COMMIT = "849378c8db0d4537b7c6731738147378729d8920"

# Small files that are needed to tokenize and process prompts.
AUXILIARY_FILES = [
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
]


def main() -> None:
    output_directory = Path(sys.argv[1])
    output_directory.mkdir(parents=True, exist_ok=True)

    config_path = hf_hub_download(SOURCE_MODEL, "config.json", revision=SOURCE_COMMIT)
    config_dict = json.loads(Path(config_path).read_text())

    text_config = config_dict["text_config"]
    text_config.update(
        hidden_size=64,
        num_hidden_layers=8,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=16,
        num_experts_per_tok=4,
        hc_lowrank=16,
        ple_embed_dim=64,
        ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=8,
        indexer_head_dim=16,
        max_position_embeddings=4096,
        dtype="float32",
    )
    text_config["rope_parameters"]["mrope_section"] = [2, 1, 1]

    config_dict["vision_config"].update(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        out_hidden_size=64,
        num_position_embeddings=16,
    )

    (output_directory / "config.json").write_text(json.dumps(config_dict, indent=2))
    config = AutoConfig.from_pretrained(output_directory)

    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_config(config)

    # Routers are zero-initialized by Transformers, which would make every prompt
    # choose the same experts. Random weights make the routing input-dependent.
    for name, parameter in model.named_parameters():
        if name.endswith("mlp.gate.weight"):
            torch.nn.init.normal_(parameter, std=0.5)

    model.save_pretrained(output_directory)

    for file in list_repo_files(SOURCE_MODEL, revision=SOURCE_COMMIT):
        if file.startswith("tokenizer-compat/") or file in AUXILIARY_FILES:
            path = hf_hub_download(SOURCE_MODEL, file, revision=SOURCE_COMMIT)
            target = output_directory / file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Saved tiny model with {parameter_count:,} parameters to {output_directory}")


if __name__ == "__main__":
    main()
