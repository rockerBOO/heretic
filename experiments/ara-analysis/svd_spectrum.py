import re
import sys
from collections import defaultdict

import torch
from safetensors.torch import load_file

root = sys.argv[1]
trials = ["14", "240", "224", "217", "232", "226"]
torch.set_printoptions(precision=3, sci_mode=False, linewidth=160)


def lowrank_svd(B, A):
    # dW = B @ A, B: (d_out, r), A: (r, d_in)
    Qb, Rb = torch.linalg.qr(B)
    Qa, Ra = torch.linalg.qr(A.T)
    u, s, vh = torch.linalg.svd(Rb @ Ra.T)
    return Qb @ u, s, Qa @ vh.T


def eff_rank(s):
    e = s**2
    return (e.sum() ** 2 / (e**2).sum()).item()


def k_for(s, frac):
    e = (s**2).cumsum(0) / (s**2).sum()
    return int((e < frac).sum().item()) + 1


glob = {}
for t in trials:
    sd = load_file(f"{root}/trial-{t}/adapter_model.safetensors")
    mods = defaultdict(dict)
    for k, v in sd.items():
        m = re.match(r"(.*)\.lora_([AB])\.weight$", k)
        mods[m.group(1)][m.group(2)] = v.double()
    if t == trials[0]:
        names = sorted(mods)
        print("modules:", len(names))
        print("examples:", names[:3], names[-3:])
        shapes = defaultdict(int)
        for n in names:
            shapes[
                (n.split(".")[-1], tuple(mods[n]["B"].shape), tuple(mods[n]["A"].shape))
            ] += 1
        print("shapes:", dict(shapes))

    rows = []
    stacked = []
    for n in sorted(mods):
        B, A = mods[n]["B"], mods[n]["A"]
        if B.abs().max() == 0 or A.abs().max() == 0:
            continue
        U, s, V = lowrank_svd(B, A)
        layer = int(re.search(r"layers\.(\d+)\.", n).group(1))
        comp = n.split(".")[-1]
        rows.append((layer, comp, n, U, s))
        stacked.append(U * s)
    layers = sorted({r[0] for r in rows})
    print(
        f"\n=== trial {t}: {len(rows)} active modules, layers {layers[0]}..{layers[-1]} ==="
    )

    bycomp = defaultdict(list)
    for layer, comp, n, U, s in rows:
        bycomp[comp].append((layer, s))
    for comp, lst in bycomp.items():
        ers = torch.tensor([eff_rank(s) for _, s in lst])
        k90 = torch.tensor([float(k_for(s, 0.9)) for _, s in lst])
        top1 = torch.tensor([(s[0] ** 2 / (s**2).sum()).item() for _, s in lst])
        fro = torch.tensor([s.norm().item() for _, s in lst])
        print(
            f"{comp:10s} n={len(lst):3d}  eff_rank mean {ers.mean():5.1f} (min {ers.min():.1f}, max {ers.max():.1f})"
            f"  k90 mean {k90.mean():5.1f}  top1 energy mean {top1.mean():.2f}  |dW|_F mean {fro.mean():.3f}"
        )
    if t == "217":
        print("per-module detail (layer comp |dW|_F eff_rank k90 top1 top5-sv):")
        for layer, comp, n, U, s in sorted(rows, key=lambda r: (r[0], r[1])):
            print(
                f"  L{layer:02d} {comp:9s} {s.norm():7.3f} {eff_rank(s):5.1f} {k_for(s, 0.9):3d} {(s[0] ** 2 / (s**2).sum()):.2f}  "
                + " ".join(f"{x:.3f}" for x in s[:5])
            )

    # Global output-space spectrum: which residual directions do all modules write to?
    M = torch.cat(stacked, dim=1)  # (d, sum r)
    Ug, sg, _ = torch.linalg.svd(M, full_matrices=False)
    d = M.shape[0]
    print(
        f"global output subspace: d={d}, stacked rank {M.shape[1]}, eff_rank {eff_rank(sg):.1f}, "
        f"k50={k_for(sg, 0.5)} k80={k_for(sg, 0.8)} k90={k_for(sg, 0.9)} k95={k_for(sg, 0.95)}"
    )
    print("  top-10 global energy fractions:", ((sg**2) / (sg**2).sum())[:10])
    # Same but with every module normalised to unit Frobenius norm (direction sharing, not magnitude).
    Mn = torch.cat([x / x.norm() for x in stacked], dim=1)
    _, sn, _ = torch.linalg.svd(Mn, full_matrices=False)
    print(
        f"  module-normalised: eff_rank {eff_rank(sn):.1f}, k50={k_for(sn, 0.5)} k80={k_for(sn, 0.8)} k90={k_for(sn, 0.9)}"
    )
    # How much of each module's update energy lies in the top-k global directions.
    for k in (1, 2, 4, 8, 16, 32):
        fr = torch.tensor(
            [((Ug[:, :k].T @ x).norm() ** 2 / x.norm() ** 2).item() for x in stacked]
        )
        print(
            f"  energy captured by top-{k:2d} global dirs: mean {fr.mean():.2f} min {fr.min():.2f}"
        )
    # Adjacent-layer alignment of top-1 output direction, same component.
    bylc = {(r[0], r[1]): r for r in rows}
    cos = []
    for (layer, comp), r in bylc.items():
        if (layer + 1, comp) in bylc:
            cos.append(abs((r[3][:, 0] @ bylc[(layer + 1, comp)][3][:, 0]).item()))
    if cos:
        c = torch.tensor(cos)
        print(
            f"  |cos| top-1 dir between adjacent layers (same comp): mean {c.mean():.2f} min {c.min():.2f} max {c.max():.2f}"
        )
    # Mean per-module subspace overlap between all module pairs (top-8 subspaces); random ~ 8/d.
    k = 8
    Us = [r[3][:, :k] for r in rows]
    ov = []
    for i in range(len(Us)):
        for j in range(i + 1, len(Us)):
            ov.append(((Us[i].T @ Us[j]).norm() ** 2 / k).item())
    ov = torch.tensor(ov)
    print(
        f"  top-{k} subspace overlap between module pairs: mean {ov.mean():.3f} (random {k / d:.4f})"
    )
    glob[t] = (Ug, sg)

print(
    "\n=== cross-trial: overlap of top-k global output subspaces (1.0 = identical) ==="
)
for k in (1, 4, 16):
    print(f"k={k}")
    print("        " + " ".join(f"{t:>6s}" for t in trials))
    for a in trials:
        line = []
        for b in trials:
            Ua, Ub = glob[a][0][:, :k], glob[b][0][:, :k]
            line.append(((Ua.T @ Ub).norm() ** 2 / k).item())
        print(f"{a:>6s}  " + " ".join(f"{x:6.2f}" for x in line))
