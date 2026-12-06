# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Exports a router ablation as a llama.cpp LoRA adapter (GGUF).

The adapter contains one rank-1 pair per ablated router, named after the
router tensors of the base GGUF (blk.N.ffn_gate_inp.weight).

Usage:
    python experiments/router/export_lora.py DIRECTIONS PARAMETERS OUTPUT [NAME]

* DIRECTIONS: router_directions.safetensors written by the record stage of probe.py.
* PARAMETERS: JSON file containing the ablation parameters (max_weight,
              max_weight_position, min_weight, min_weight_distance), or a JSON
              string with the same content.
* OUTPUT:     Path of the GGUF file to write.

Requires the gguf package (pip install gguf, or add llama.cpp/gguf-py to PYTHONPATH).
"""

import json
import os
import sys
from pathlib import Path

import gguf
import numpy as np
from safetensors.torch import load_file

from heretic.modifiers.router_ablation import Parameters, get_lora_factors

# The architecture name of the base GGUF. LoRA adapters must match it.
ARCHITECTURE = os.environ.get("ROUTER_GGUF_ARCHITECTURE", "qwen4exp")
ROUTER_TENSOR_NAME = "blk.{layer_index}.ffn_gate_inp.weight"


def build_adapter(
    tensors: dict,
    parameters: Parameters,
) -> dict[str, np.ndarray]:
    """
    Returns the adapter's tensors, keyed by their GGUF names.
    """
    layer_indices = sorted(
        int(name.split(".")[1]) for name in tensors if name.startswith("direction.")
    )

    adapter: dict[str, np.ndarray] = {}

    for layer_index in layer_indices:
        strength = parameters.get_layer_weight(layer_index)

        if strength == 0:
            continue

        lora_A, lora_B = get_lora_factors(
            tensors[f"weight_times_direction.{layer_index}"].float(),
            tensors[f"direction.{layer_index}"].float(),
            strength,
        )

        name = ROUTER_TENSOR_NAME.format(layer_index=layer_index)
        adapter[f"{name}.lora_a"] = lora_A.numpy().astype(np.float32)
        adapter[f"{name}.lora_b"] = lora_B.numpy().astype(np.float32)

    return adapter


def main() -> None:
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)

    directions_path, parameters_argument, output_path = sys.argv[1:4]
    name = sys.argv[4] if len(sys.argv) == 5 else "Router Ablation"

    if Path(parameters_argument).is_file():
        parameters_argument = Path(parameters_argument).read_text()
    parameters = Parameters(**json.loads(parameters_argument))

    adapter = build_adapter(load_file(directions_path), parameters)

    if not adapter:
        raise SystemExit("The parameters do not modify any router.")

    writer = gguf.GGUFWriter(output_path, arch=ARCHITECTURE)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_name(name)
    # The adapters have rank 1, so an alpha of 1 applies them at full strength.
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 1.0)

    for tensor_name, tensor in adapter.items():
        writer.add_tensor(tensor_name, tensor)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"Wrote {len(adapter) // 2} router adapters to {output_path}")


if __name__ == "__main__":
    main()
