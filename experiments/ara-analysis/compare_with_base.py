"""Compare each module's ARA update with the projection form -lambda * u u^T W,
reading only the needed base tensors from the Hub via range requests."""

import json
import re
import struct
import sys

import numpy as np
import torch
from huggingface_hub import HfFileSystem
from safetensors.torch import load_file

root, trial = sys.argv[1], sys.argv[2]
repo = "Qwen/Qwen4-35B-A3B"
fs = HfFileSystem()

shards = sorted(p for p in fs.ls(repo, detail=False) if p.endswith(".safetensors"))
index = {}
for p in shards:
    with fs.open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    for k, meta in header.items():
        if k != "__metadata__":
            index[k] = (p, 8 + n, meta)
print("shards", len(shards), "tensors", len(index))

DT = {"BF16": None, "F16": np.float16, "F32": np.float32}


def read(name):
    p, base, meta = index[name]
    a, b = meta["data_offsets"]
    with fs.open(p, "rb") as f:
        f.seek(base + a)
        raw = f.read(b - a)
    if meta["dtype"] == "BF16":
        t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
    else:
        t = torch.from_numpy(np.frombuffer(raw, dtype=DT[meta["dtype"]]).copy())
    return t.reshape(meta["shape"]).double()


sd = load_file(f"{root}/trial-{trial}/adapter_model.safetensors")
mods = {}
for k, v in sd.items():
    m = re.match(r"(.*)\.lora_([AB])\.weight$", k)
    mods.setdefault(m.group(1), {})[m.group(2)] = v.double()

print(
    "layer comp       |dW|/|W|  cos(v1,W^Tu1)  lambda1  projfit  rownorm_drift  cos(u1,prev_u1)"
)
prev = {}
for n in sorted(
    mods, key=lambda s: (int(re.search(r"layers\.(\d+)\.", s).group(1)), s)
):
    B, A = mods[n]["B"], mods[n]["A"]
    if B.abs().max() == 0 or A.abs().max() == 0:
        continue
    key = re.sub(r"^base_model\.model\.", "", n) + ".weight"
    if key not in index:
        cands = [k for k in index if k.endswith(key.split("layers.", 1)[-1])]
        if len(cands) != 1:
            print("no base match for", n, cands[:3])
            continue
        key = cands[0]
    W = read(key)
    W = W.reshape(W.shape[0], -1)
    dW = B @ A
    U, s, Vh = torch.linalg.svd(dW, full_matrices=False)
    u1, v1 = U[:, 0], Vh[0]
    w = W.T @ u1  # the input-space vector a pure ablation of u1 would use
    cos = (v1 @ w / w.norm()).item()
    lam = -(s[0] * cos / w.norm()).item()  # dW ~ -lam * u1 u1^T W
    # Best fit of dW by ablating its own top-4 output directions: -U4 U4^T W
    U4 = U[:, :4]
    P = -(U4 @ (U4.T @ W))
    projfit = ((dW * P).sum() / (dW.norm() * P.norm())).item()
    rn0 = torch.linalg.vector_norm(W, dim=1)
    rn1 = torch.linalg.vector_norm(W + dW, dim=1)
    drift = ((rn1 - rn0).abs() / rn0).mean().item()
    layer = int(re.search(r"layers\.(\d+)\.", n).group(1))
    comp = n.split(".")[-1]
    pc = abs((prev[comp] @ u1).item()) if comp in prev else float("nan")
    prev[comp] = u1
    print(
        f"L{layer:02d} {comp:9s} {dW.norm() / W.norm():8.3f} {cos:13.3f} {lam:8.3f} {projfit:8.3f} {drift:13.3f} {pc:15.3f}"
    )
