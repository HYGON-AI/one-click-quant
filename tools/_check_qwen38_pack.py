"""Bit-exact check of a fused_RTN Qwen3.8 pack against the reference pack.

Usage: python tools/_check_qwen38_pack.py SAVE_DIR [REF_DIR] [--layers N]
"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

save = Path(sys.argv[1])
ref = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(
    "/public/opendas/DL_DATA/llm-models/Qwen3.8-Flash-Next-Mixed-w4a8"
)
layers = None
for i, a in enumerate(sys.argv):
    if a == "--layers":
        layers = int(sys.argv[i + 1])

ref_idx = json.loads((ref / "model.safetensors.index.json").read_text())["weight_map"]
mine_idx = json.loads((save / "model.safetensors.index.json").read_text())["weight_map"]

prefixes = []
if layers is not None:
    prefixes = [f"model.language_model.layers.{i}." for i in range(layers)]


def wanted(k):
    if k in ref_idx:
        if not prefixes:
            return True
        return any(k.startswith(p) for p in prefixes) or not any(
            k.startswith(f"model.language_model.layers.{i}.") for i in range(48)
        )
    return False


expect = {k for k in ref_idx if wanted(k)}
got = set(mine_idx)
missing = sorted(expect - got)
extra = sorted(got - expect)
print(f"keys: expect={len(expect)} got={len(got)} missing={len(missing)} extra={len(extra)}")
if missing:
    print("  missing e.g.", missing[:5])
if extra:
    print("  extra e.g.", extra[:5])

handles = {}


def tensor(root, idx, k):
    f = idx[k]
    if (root, f) not in handles:
        handles[(root, f)] = safe_open(root / f, "pt")
    return handles[(root, f)].get_tensor(k)


bad = []
for i, k in enumerate(sorted(expect & got)):
    a = tensor(ref, ref_idx, k)
    b = tensor(save, mine_idx, k)
    if a.dtype != b.dtype or a.shape != b.shape:
        bad.append((k, f"dtype/shape {a.dtype}{tuple(a.shape)} vs {b.dtype}{tuple(b.shape)}"))
        continue
    av = a.view(torch.uint8) if a.dtype.is_floating_point else a
    bv = b.view(torch.uint8) if b.dtype.is_floating_point else b
    if not torch.equal(av, bv):
        d = (av.to(torch.int16) - bv.to(torch.int16)).abs()
        bad.append((k, f"maxdiff={int(d.max())} ndiff={int((d > 0).sum())}"))
    if (i + 1) % 200 == 0:
        print(f"  checked {i + 1}/{len(expect & got)}")

print(f"bit-exact keys: {len(expect & got) - len(bad)}/{len(expect & got)}")
for k, why in bad[:10]:
    print("  DIFF", k, why)
sys.exit(0 if not bad and not missing and not extra else 1)
