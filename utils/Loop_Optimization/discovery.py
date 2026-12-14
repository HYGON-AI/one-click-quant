"""Map checkpoint tensors to candidate groups before constructing any weights.

A candidate is a request to probe a format, never evidence of device support.
Optional runtime sections use the per-tensor output of runtime_inventory.observe_forward.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from .weight_inventory import inventory


_AUX = {"scale", "scale_inv", "weight_scale", "input_scale", "weight_scale_inv",
        "weight_shape", "weight_zero_point", "weight_global_scale", "bias", "bias_vl"}
_WEIGHT = {"weight", "weight_packed", "qweight", "gate_up_proj", "down_proj"}
_DRAFT = {"mtp", "dspark", "draft", "draft_model", "draft_layers", "nextn"}
_VISION = {"visual", "vision", "vision_tower", "vision_model", "aligner", "multimodal_projector"}
_LINEAR = {"aten.mm.default", "aten.bmm.default", "aten.addmm.default", "aten.linear.default"}
_LOOKUP = {"aten.embedding.default", "aten.index_select.default"}
_COMPOSITE = {"shared_expert", "shared_experts", "routed_experts", "experts", "markov_head"}


def _owner(key):
    parent, _, suffix = key.rpartition(".")
    parts = key.split(".")
    for idx, part in enumerate(parts):
        if part in _COMPOSITE:
            return ".".join(parts[:idx + 1])
    return parent if parent and suffix in _WEIGHT | _AUX else key


def _role(name, draft, shapes, operators):
    parts = name.lower().split(".")
    leaf, tags = parts[-1], set(parts)
    if leaf in {"gate", "router", "router_gate"}:
        return "router", "routing"
    if re.search(r"norm\d*$", leaf):
        return "norm", "normalization"
    if not any(len(shape) >= 2 for shape in shapes):
        return "auxiliary", "other"
    if leaf in {"experts", "routed_experts"}:
        return ("draft_experts" if draft else "routed_experts"), "grouped_gemm"
    if leaf in {"shared_expert", "shared_experts"}:
        return "shared_experts", "dense_mlp"
    if leaf == "markov_head":
        return "markov", "lookup_projection"
    if operators & _LOOKUP and operators & _LINEAR:
        return "tied", "lookup_projection"
    if operators & _LOOKUP:
        return "embedding", "lookup"
    if not operators & _LINEAR and leaf in {"embed", "embedding", "word_embeddings", "embeddings",
                                          "embed_tokens", "tok_embeddings", "wte"}:
        return "embedding", "lookup"
    if leaf in {"head", "lm_head", "output", "output_layer"}:
        return "lm_head", "linear"
    if "indexer" in tags:
        return "indexer", "linear"
    if "engram" in tags:
        return "engram", "linear"
    if tags & {"attn", "self_attn", "attention", "cross_attn"}:
        return "attention", "linear"
    return "linear", "linear"


def _runtime(records, members):
    ops, impacts = set(), set()
    seen = False
    for section in records:
        for key in members:
            if key in section:
                seen = True
                ops.update(section[key]["ops"])
                impacts.add(section[key]["impact"])
    return ops, impacts, "observed" if ops else "untriggered" if seen else "unmapped"


def discover(model, *, protected=(), runtime=None):
    """Enumerate disjoint physical groups. 4/8 denote W4A8/W8A8 except for lookups."""
    root = Path(model)
    config = json.loads((root / "config.json").read_text())
    text = config.get("text_config", config)
    quant = config.get("quantization_config", {})
    tied = text.get("tie_word_embeddings", config.get("tie_word_embeddings", False))
    inv = inventory(root, details=True)
    tensors = inv["tensors"]
    records = [runtime] if isinstance(runtime, dict) else list(runtime or ())
    for section in records:
        unknown = section.keys() - tensors.keys()
        if unknown:
            raise ValueError(f"Runtime tensor is absent from this checkpoint: {min(unknown)}")
    ownership = defaultdict(list)
    for key in tensors:
        ownership[_owner(key)].append(key)
    protected = set(protected)
    missing = protected - ownership.keys()
    if missing:
        raise ValueError(f"Unknown protection group: {min(missing)}")
    groups = []
    for name, keys in sorted(ownership.items()):
        weights = [k for k in keys if k.rsplit(".", 1)[-1] not in _AUX]
        metas = [tensors[k] for k in weights]
        shapes = sorted({tuple(m["shape"]) for m in metas})
        dtypes = sorted({m["dtype"] for m in metas})
        ops, impacts, status = _runtime(records, keys)
        tags = set(name.lower().split("."))
        draft = bool(tags & _DRAFT) or impacts == {"draft"}
        role, op = _role(name, draft, shapes, ops)
        branch = "vision" if tags & _VISION else "draft" if draft else "main"
        if len(impacts) > 1 or (role == "lm_head" and text.get("dspark_block_size") and not draft):
            branch = "shared"
        reason = None
        if name in protected:
            reason = "user"
        elif role in {"router", "norm", "auxiliary"}:
            reason = "protected_operation"
        elif role == "tied" or (tied and role in {"lm_head", "embedding"}):
            reason = "resolve_shared_storage"
        elif role == "markov" and not all(any(k.startswith(name + "." + suffix) for k in weights)
                                           for suffix in ("embed.", "head.")):
            reason = "incomplete_pair"
        elif not any(k.rsplit(".", 1)[-1] in _WEIGHT for k in weights) and not ops & (_LINEAR | _LOOKUP):
            reason = "resolve_operation"

        if reason:
            candidates, scheme = ["original"], "unchanged"
            tasks = [] if reason in {"user", "protected_operation"} else [reason]
        else:
            candidates, scheme = ["original", 4, 8], "channel_w_token_a8"
            if op == "lookup":
                candidates, scheme = ["original", 8], "row_int8"
            if op == "lookup_projection":
                candidates, scheme = ["original", 8], "row_int8+channel_w8a8"
            tasks = []
            if status != "observed":
                tasks.append("trace_" + branch)
            tasks.extend(("check_dispatch", "measure_operator", "score_gradient" if op != "lookup" else "row_error"))
            if branch in {"draft", "shared"}:
                tasks.append("draft_acceptance")
            if role == "indexer":
                tasks.append("topk_overlap")
        row = dict(name=name, role=role, op=op, branch=branch, candidates=candidates, scheme=scheme,
                   protected=bool(reason), reason=reason, tasks=tasks, count=len(weights),
                   tensor_count=len(keys), bytes=sum(tensors[k]["bytes"] for k in keys),
                   shapes=[list(s) for s in shapes], dtypes=dtypes,
                   aux_dtypes=sorted({tensors[k]["dtype"] for k in keys if k.rsplit(".", 1)[-1] in _AUX}),
                   status=status, operators=sorted(ops), sample_keys=sorted(weights)[:3])
        if role in {"routed_experts", "draft_experts"}:
            ids = {k[len(name)+1:].split(".")[0] for k in weights}
            row["expert_count"] = len(ids) if all(i.isdigit() for i in ids) else None
            if (quant.get("expert_dtype") == "fp4" and dtypes == ["I8"]
                    and row["aux_dtypes"] == ["F8_E8M0"]):
                row["encoding"] = "mxfp4"
        groups.append(row)
    return dict(model_type=config.get("model_type"), payload_bytes=inv["payload_bytes"],
                tensor_count=len(tensors), role_counts=dict(Counter(g["role"] for g in groups)),
                groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runtime", type=Path)
    args = parser.parse_args()
    records = json.loads(args.runtime.read_text()) if args.runtime else None
    result = discover(args.model, runtime=records)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(result["role_counts"])


if __name__ == "__main__":
    main()
