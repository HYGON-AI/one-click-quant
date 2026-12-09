#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""对比源模型与量化产物，打印权重覆盖汇总（客户可见，非门禁）。

与 skills/references/04-verify-eval.md §2.1 一致：
  - 默认：按角色汇总表（attn / mlp / visual / lm_head / embed / norm / other）
  - 角色汇总只计 *.weight；--detail 含 bias 等全量
  - 同源 key 若并存 weight 与 weight_packed：取 packed / 量化 dtype
  - 可选：--detail out.csv|out.json 导出全量明细
  - 只读 safetensors header，不加载张量、不依赖 torch
  - 退出码 0 = 跑通（覆盖异常打 WARN，不替代 check_artifact）

用法：
  python3 ./skills/scripts/report_quant_coverage.py \\
    --src <源模型目录> --artifact <产物目录> [--detail out.csv|out.json]

仅用 stdlib，兼容 Python >= 3.6。
"""

from __future__ import print_function

import argparse
import csv
import json
import operator
from functools import reduce
import os
import re
import struct
import sys
from collections import Counter, OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

QUANT_CONFIG_KEYS = ("quantization_config", "compression_config")

QUANT_DTYPES = frozenset(
    ["I8", "U8", "I32", "F8_E4M3", "F8_E5M2", "F8_E4M3FN", "F8_E5M2FNUZ"]
)
FLOAT_DTYPES = frozenset(["BF16", "F16", "F32", "F64"])

AUX_SUFFIXES = (
    "_scale_inv",
    "_scale",
    "_zero_point",
    "weight_shape",
    "weight_global_scale",
    "weight_scale_inv",
)

ROLE_ORDER = ("attn", "mlp", "shared_expert", "routed_expert", "visual", "lm_head",
              "markov_head", "markov_embed", "embed", "norm", "other")

# tensor name -> role（先匹配者优先）
_ROLE_RULES = (
    ("visual", ("visual", "vision_tower", "vision_model", ".vision.")),
    ("markov_head", ("markov_head.head.",)),
    ("markov_embed", ("markov_head.embed.",)),
    ("shared_expert", (".shared_expert.", ".shared_experts.")),
    ("routed_expert", (".experts.", ".routed_experts.")),
    ("lm_head", ("lm_head",)),
    ("embed", ("embed_tokens", "embedding", "wte", "tok_embeddings")),
    ("norm", ("layernorm", "layer_norm", "rms_norm", ".norm.", "final_norm")),
    ("attn", ("self_attn", ".attn.", "attention", "q_proj", "k_proj", "v_proj", "o_proj")),
    ("mlp", (".mlp.", "experts", "shared_expert", "gate_proj", "up_proj", "down_proj", "moe")),
)


def _is_aux(name):
    # type: (str) -> bool
    if name.endswith(AUX_SUFFIXES):
        return True
    # compressed-tensors / pack 辅助键
    base = name.rsplit(".", 1)[-1]
    # weight_packed 是主权重，不算 aux
    if base == "weight_packed":
        return False
    if base in (
        "weight_scale",
        "weight_zero_point",
        "input_scale",
        "output_scale",
    ):
        return True
    if base.endswith("_scale") or base.endswith("_zero_point"):
        return True
    return False


def read_header(path):
    # type: (str) -> Dict[str, dict]
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("文件过短，不是合法 safetensors")
        (n,) = struct.unpack("<Q", raw)
        if n <= 0 or n > (1 << 30):
            raise ValueError("header 长度异常: {}".format(n))
        blob = f.read(n)
    return json.loads(blob.decode("utf-8"))


def _list_shards(directory):
    # type: (str) -> Tuple[List[str], Optional[Dict[str, str]], List[str]]
    """返回 (shard 文件名列表, weight_map 或 None, warns)。"""
    warns = []  # type: List[str]
    d = os.path.abspath(directory)
    idx_path = os.path.join(d, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            idx = json.load(f)
        wm = idx.get("weight_map")
        if not isinstance(wm, dict) or not wm:
            raise ValueError("{}: weight_map 为空".format(idx_path))
        shards = sorted(set(wm.values()))
        missing = [s for s in shards if not os.path.isfile(os.path.join(d, s))]
        if missing:
            warns.append(
                "WARN: {} 缺失分片 {} 个，例: {}".format(
                    directory, len(missing), ", ".join(missing[:3])
                )
            )
            shards = [s for s in shards if s not in missing]
        return shards, wm, warns

    cands = sorted(fn for fn in os.listdir(d) if fn.endswith(".safetensors"))
    if not cands:
        raise ValueError("{}: 无 index 也无 *.safetensors".format(directory))
    if len(cands) > 1:
        warns.append(
            "WARN: {}: 多分片但缺 index，将扫描全部 *.safetensors（{} 个）".format(
                directory, len(cands)
            )
        )
    return cands, None, warns


def collect_tensors(directory, shapes=None):
    """扫描目录全部权重张量 -> {name: dtype}；跳过 aux / metadata。"""
    d = os.path.abspath(directory)
    shards, _wm, warns = _list_shards(d)
    out = OrderedDict()  # type: Dict[str, str]
    for shard in shards:
        path = os.path.join(d, shard)
        if not os.path.isfile(path):
            continue
        try:
            header = read_header(path)
        except Exception as e:  # noqa: BLE001
            warns.append("WARN: {} header 失败: {}".format(shard, e))
            continue
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if _is_aux(name):
                continue
            dtype = (meta or {}).get("dtype")
            if not dtype:
                continue
            # weight_packed 保留原名；规范化键另算
            out[name] = str(dtype)
            if shapes is not None:
                shapes[name] = meta.get("shape")
    if not out:
        warns.append("WARN: {}: 未扫到任何权重张量".format(directory))
    return out, warns


def canonical_key(name):
    # type: (str) -> str
    """对齐源/产物：weight_packed -> weight。"""
    if name.endswith(".weight_packed"):
        return name[: -len("_packed")]
    return name


def module_path(name):
    # type: (str) -> str
    """张量名 -> 模块路径（去掉末级 weight/bias/packed）。"""
    key = canonical_key(name)
    for suf in (".weight", ".bias"):
        if key.endswith(suf):
            return key[: -len(suf)]
    return key


def classify_role(name):
    # type: (str) -> str
    n = name.lower()
    if canonical_key(n) == "head.weight":
        return "lm_head"
    for role, needles in _ROLE_RULES:
        for nd in needles:
            if nd in n:
                return role
    return "other"


def precision_label(name, dtype):
    # type: (str, str) -> str
    if dtype in ("I8", "U8"):
        return "INT8"
    if dtype == "I32":
        if name.endswith("weight_packed") or "weight_packed" in name:
            return "I32-packed (bits unknown)"
        return "I32"
    if dtype.startswith("F8"):
        return "FP8"
    if dtype == "BF16":
        return "BF16"
    if dtype == "F16":
        return "FP16"
    if dtype == "F32":
        return "FP32"
    return dtype


def artifact_precision(name, dtype, stored, source_shape, source_dtype):
    label = precision_label(name, dtype)
    if dtype not in ("I8", "U8", "I32"):
        return label
    if dtype == "I32" and not name.endswith("weight_packed"):
        return label
    # Only a floating source with an aligned logical matrix supplies a known shape.
    if (source_dtype in FLOAT_DTYPES or source_dtype.startswith("F8")) and stored and source_shape:
        if stored == source_shape and dtype in ("I8", "U8"):
            return "INT8"
        if len(stored) == len(source_shape):
            changes = [(a, b) for a, b in zip(source_shape, stored) if a != b]
            if len(changes) == 1:
                logical, packed = changes[0]
                storage_bits = 32 if dtype == "I32" else 8
                for bits in (4, 8):
                    if logical > packed > 0 and logical * bits == packed * storage_bits:
                        return "INT{}-packed".format(bits)
    return "{} (bits unknown)".format(dtype)


def is_float_dtype(dtype):
    # type: (str) -> bool
    return dtype in FLOAT_DTYPES


def is_quant_dtype(dtype):
    # type: (str) -> bool
    return dtype in QUANT_DTYPES


def _quant_config(cfg):
    # type: (dict) -> Optional[dict]
    holders = [cfg, cfg.get("text_config")]
    for holder in holders:
        if not isinstance(holder, dict):
            continue
        for key in QUANT_CONFIG_KEYS:
            value = holder.get(key)
            if isinstance(value, dict):
                return value
    return None


def load_ignore_patterns(artifact_dir):
    # type: (str) -> Tuple[List[str], List[str]]
    """从产物 config 读 ignore / modules_to_not_convert。"""
    warns = []  # type: List[str]
    cfg_path = os.path.join(artifact_dir, "config.json")
    if not os.path.isfile(cfg_path):
        warns.append("WARN: 产物缺 config.json，无法标注 ignore")
        return [], warns
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception as e:  # noqa: BLE001
        warns.append("WARN: config.json 无法解析: {}".format(e))
        return [], warns
    qcfg = _quant_config(cfg) if isinstance(cfg, dict) else None
    if qcfg is None:
        warns.append("WARN: 产物无量化配置块，ignore 视为空")
        return [], warns
    ignore = qcfg.get("ignore")
    if ignore is None:
        ignore = qcfg.get("modules_to_not_convert")
    if not ignore:
        return [], warns
    if not isinstance(ignore, (list, tuple)):
        warns.append("WARN: ignore 非列表，已忽略")
        return [], warns
    return [str(x) for x in ignore], warns


def compile_ignore(patterns):
    # type: (Sequence[str]) -> List[Tuple[str, object]]
    """返回 [(kind, matcher)]；kind 为 're' 或 'exact'。"""
    compiled = []  # type: List[Tuple[str, object]]
    for pat in patterns:
        if pat.startswith("re:"):
            body = pat[3:]
            try:
                compiled.append(("re", re.compile(body)))
            except re.error:
                # 退化为子串
                compiled.append(("sub", body))
        else:
            compiled.append(("exact", pat))
    return compiled


def matches_ignore(mod_path, compiled):
    # type: (str, Sequence[Tuple[str, object]]) -> bool
    if not compiled:
        return False
    leaf = mod_path.rsplit(".", 1)[-1]
    for kind, matcher in compiled:
        if kind == "re":
            if matcher.search(mod_path) or matcher.search(leaf):
                return True
        elif kind == "sub":
            if matcher in mod_path:
                return True
        else:
            # exact：整名、末段、或以 .pattern 结尾
            if mod_path == matcher or leaf == matcher:
                return True
            if mod_path.endswith("." + matcher):
                return True
    return False


def _majority(counter):
    # type: (Counter) -> str
    if not counter:
        return "-"
    # 同票时按字母序稳定
    best = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    return best[0]


def _yn_partial(n_yes, n_total):
    # type: (int, int) -> str
    if n_total <= 0:
        return "-"
    if n_yes == 0:
        return "no"
    if n_yes == n_total:
        return "yes"
    return "partial"


def _prefer_tensor_entry(old, new):
    # type: (Optional[Tuple[str, str]], Tuple[str, str]) -> Tuple[str, str]
    """同一 canonical key 多条目时：优先 weight_packed / 量化 dtype，避免残留 BF16 覆盖 packed。"""
    if old is None:
        return new
    on, od = old
    nn, nd = new
    on_packed = on.endswith("weight_packed")
    nn_packed = nn.endswith("weight_packed")
    if nn_packed and not on_packed:
        return new
    if on_packed and not nn_packed:
        return old
    oq, nq = is_quant_dtype(od), is_quant_dtype(nd)
    of_, nf_ = is_float_dtype(od), is_float_dtype(nd)
    if nq and of_:
        return new
    if oq and nf_:
        return old
    return new


def _index_by_canonical(tensors):
    # type: (Dict[str, str]) -> Dict[str, Tuple[str, str]]
    out = OrderedDict()  # type: Dict[str, Tuple[str, str]]
    for name, dtype in tensors.items():
        key = canonical_key(name)
        prev = out.get(key)  # type: Optional[Tuple[str, str]]
        out[key] = _prefer_tensor_entry(prev, (name, dtype))
    return out


def is_primary_weight_key(key):
    # type: (str) -> bool
    """角色汇总默认只看主权重（*.weight）；bias / 其它参数进 --detail。"""
    return key.endswith(".weight")


def build_rows(src_tensors, art_tensors, compiled_ignore, src_shapes=None, art_shapes=None):
    """对齐键并生成明细行；返回 (全量 rows, 全量 by_role, 主权重 by_role)。"""
    src_by_key = _index_by_canonical(src_tensors)
    art_by_key = _index_by_canonical(art_tensors)

    keys = sorted(set(src_by_key) | set(art_by_key))
    rows = []  # type: List[dict]
    by_role = OrderedDict((r, []) for r in ROLE_ORDER)  # type: Dict[str, list]
    by_role_weight = OrderedDict((r, []) for r in ROLE_ORDER)  # type: Dict[str, list]

    for key in keys:
        src_name, src_dtype = src_by_key.get(key, (key, ""))
        art_name, art_dtype = art_by_key.get(key, (key, ""))
        # 用产物名优先分类（与落地一致）；否则用源名
        name_for_role = art_name if art_name in art_tensors else src_name
        role = classify_role(name_for_role)
        mod = module_path(name_for_role)
        ignored = matches_ignore(mod, compiled_ignore)
        src_prec = precision_label(src_name, src_dtype) if src_dtype else "-"
        shape = (src_shapes or {}).get(src_name)
        art_shape = (art_shapes or {}).get(art_name)
        art_prec = artifact_precision(art_name, art_dtype, art_shape, shape, src_dtype) if art_dtype else "-"
        still_float = (
            "yes"
            if art_dtype and is_float_dtype(art_dtype)
            else ("no" if art_dtype and is_quant_dtype(art_dtype) else "n/a")
        )
        row = {
            "key": key,
            "role": role,
            "src_name": src_name if src_dtype else "",
            "src_dtype": src_dtype or "",
            "src_precision": src_prec,
            "artifact_name": art_name if art_dtype else "",
            "artifact_dtype": art_dtype or "",
            "artifact_precision": art_prec,
            "still_float": still_float,
            "ignore": "yes" if ignored else "no",
            "only_in": (
                "both"
                if src_dtype and art_dtype
                else ("src" if src_dtype else "artifact")
            ),
        }
        row["src_shape"] = shape
        row["src_numel"] = reduce(operator.mul, shape, 1) if shape is not None else None
        rows.append(row)
        by_role.setdefault(role, []).append(row)
        if is_primary_weight_key(key):
            by_role_weight.setdefault(role, []).append(row)
    return rows, by_role, by_role_weight


def summarize_role(role, rows):
    # type: (str, List[dict]) -> Optional[dict]
    if not rows:
        return None
    src_c = Counter(r["src_precision"] for r in rows if r["src_precision"] != "-")
    art_c = Counter(
        r["artifact_precision"] for r in rows if r["artifact_precision"] != "-"
    )
    n = len(rows)
    n_float = sum(1 for r in rows if r["still_float"] == "yes")
    n_quant = sum(1 for r in rows if r["still_float"] == "no")
    n_ign = sum(1 for r in rows if r["ignore"] == "yes")
    # 实际精度：若多数量化则多数票；混合则列出 top
    if len(art_c) <= 1:
        art_show = _majority(art_c)
    else:
        parts = [
            "{}×{}".format(k, v)
            for k, v in sorted(art_c.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        ]
        art_show = "/".join(parts)
    return {
        "role": role,
        "count": n,
        "src_dtype": _majority(src_c),
        "artifact_precision": art_show or "-",
        "still_float": _yn_partial(n_float, n),
        "ignore": _yn_partial(n_ign, n),
        "n_quant": n_quant,
        "n_float": n_float,
    }


def print_summary(summaries, warns, src, artifact, n_src, n_art, n_rows):
    # type: (List[dict], List[str], str, str, int, int, int) -> None
    print("# 量化覆盖汇总（角色级）")
    print()
    print("- src: `{}`".format(src))
    print("- artifact: `{}`".format(artifact))
    print(
        "- tensors: src={}  artifact={}  aligned_rows={}".format(n_src, n_art, n_rows)
    )
    print()
    print("| 角色 | 张量数 | 原 dtype | 实际精度 | 仍浮点? | ignore? |")
    print("|------|--------|----------|----------|---------|---------|")
    for s in summaries:
        print(
            "| {} | {} | {} | {} | {} | {} |".format(
                s["role"],
                s["count"],
                s["src_dtype"],
                s["artifact_precision"],
                s["still_float"],
                s["ignore"],
            )
        )
    print()
    n_quant_total = sum(s["n_quant"] for s in summaries)
    n_float_total = sum(s["n_float"] for s in summaries)
    print(
        "合计：量化张量≈{}  仍浮点≈{}  （按对齐后的产物侧 dtype）".format(
            n_quant_total, n_float_total
        )
    )
    if n_quant_total == 0:
        warns.append(
            "WARN: 产物侧未见量化 dtype（INT8/FP8/packed）；确认是否已量化或 ignore 过宽"
        )
    for w in warns:
        print(w)


def write_detail(path, rows):
    # type: (str, List[dict]) -> None
    lower = path.lower()
    fieldnames = [
        "key",
        "role",
        "src_name",
        "src_shape",
        "src_numel",
        "src_dtype",
        "src_precision",
        "artifact_name",
        "artifact_dtype",
        "artifact_precision",
        "still_float",
        "ignore",
        "only_in",
    ]
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)
    if lower.endswith(".json"):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
            f.write("\n")
    elif lower.endswith(".csv"):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fieldnames})
    else:
        raise ValueError("--detail 须以 .csv 或 .json 结尾，得到: {}".format(path))


def verify_planned_weights(rows, plan, aliases):
    """Check storage for searched projections. Aliases map plan targets to canonical tensor keys."""
    bits = plan.get("module_bits")
    if plan.get("schema") != "one-click-quant.auto_quantize" or not isinstance(bits, dict) or not bits:
        raise ValueError("Expected AutoQuantize module_bits")
    if not isinstance(aliases, dict) or set(aliases) - set(bits):
        raise ValueError("Module map contains targets outside the plan")
    inventory = {row["key"]: row["artifact_precision"] for row in rows}
    issues = []
    for module, width in sorted(bits.items()):
        if type(width) is not int or width not in (4, 8):
            raise ValueError("Invalid weight bits: {}".format(module))
        keys = aliases.get(module, [module + ".weight"])
        if not isinstance(keys, list) or not keys or not all(isinstance(k, str) and k for k in keys):
            raise ValueError("Expected a non-empty list of canonical tensor keys for " + module)
        accepted = ("INT4-packed",) if width == 4 else ("INT8", "INT8-packed")
        for key in keys:
            found = inventory.get(key, "missing")
            if found not in accepted:
                issues.append("{} -> {}: expected W{}, found {}".format(module, key, width, found))
    return issues


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Report quant coverage (role summary; optional full detail)."
    )
    p.add_argument("--src", required=True, help="源模型 HF 目录")
    p.add_argument("--artifact", required=True, help="量化产物目录")
    p.add_argument(
        "--detail",
        default=None,
        help="可选：写出全量明细路径（.csv 或 .json）",
    )
    p.add_argument("--verify-plan", help="Check storage bit widths against an AutoQuantize plan")
    p.add_argument("--module-map", help="Optional JSON mapping plan module to canonical checkpoint keys")
    args = p.parse_args(argv)
    if args.module_map and not args.verify_plan:
        p.error("--module-map requires --verify-plan")
    return args


def main(argv=None):
    # type: (Optional[Sequence[str]]) -> int
    args = parse_args(argv)
    src = os.path.abspath(args.src)
    artifact = os.path.abspath(args.artifact)

    if not os.path.isdir(src):
        print("ERROR: --src 不是目录: {}".format(src), file=sys.stderr)
        return 2
    if not os.path.isdir(artifact):
        print("ERROR: --artifact 不是目录: {}".format(artifact), file=sys.stderr)
        return 2

    warns = []  # type: List[str]
    try:
        src_shapes = {}
        src_tensors, w1 = collect_tensors(src, src_shapes)
        art_shapes = {}
        art_tensors, w2 = collect_tensors(artifact, art_shapes)
    except ValueError as e:
        print("ERROR: {}".format(e), file=sys.stderr)
        return 2
    warns.extend(w1)
    warns.extend(w2)

    ignore_pats, w3 = load_ignore_patterns(artifact)
    warns.extend(w3)
    compiled = compile_ignore(ignore_pats)
    if ignore_pats:
        print(
            "ignore[{}]={}".format(
                len(ignore_pats), json.dumps(ignore_pats, ensure_ascii=False)
            )
        )
        print()

    rows, _by_role_all, by_role = build_rows(src_tensors, art_tensors, compiled, src_shapes, art_shapes)
    # 角色汇总默认只统计 *.weight，避免 bias 等把「仍浮点」打成 partial
    summaries = []  # type: List[dict]
    for role in ROLE_ORDER:
        s = summarize_role(role, by_role.get(role, []))
        if s:
            summaries.append(s)
    # 额外角色（若规则未覆盖）
    for role, rlist in by_role.items():
        if role not in ROLE_ORDER and rlist:
            s = summarize_role(role, rlist)
            if s:
                summaries.append(s)

    only_src = sum(1 for r in rows if r["only_in"] == "src")
    only_art = sum(1 for r in rows if r["only_in"] == "artifact")
    if only_src:
        warns.append(
            "WARN: 仅在源中出现的键 {} 个（产物可能改名/删除）".format(only_src)
        )
    if only_art:
        warns.append(
            "WARN: 仅在产物中出现的键 {} 个（新增 packed/辅助未过滤？）".format(
                only_art
            )
        )

    print_summary(
        summaries,
        warns,
        src,
        artifact,
        len(src_tensors),
        len(art_tensors),
        len(rows),
    )

    if args.detail:
        try:
            write_detail(args.detail, rows)
        except ValueError as e:
            print("ERROR: {}".format(e), file=sys.stderr)
            return 2
        print()
        print("detail: {}".format(os.path.abspath(args.detail)))

    if args.verify_plan:
        try:
            with open(args.verify_plan, encoding="utf-8") as stream:
                plan = json.load(stream)
            aliases = {}
            if args.module_map:
                with open(args.module_map, encoding="utf-8") as stream:
                    aliases = json.load(stream)
            issues = verify_planned_weights(rows, plan, aliases)
        except (OSError, ValueError) as error:
            print("ERROR: {}".format(error), file=sys.stderr)
            return 2
        if issues:
            print("Planned weight checks failed: {} (first 10)".format(len(issues)), file=sys.stderr)
            for issue in issues[:10]:
                print(issue, file=sys.stderr)
            return 2
        print("Plan weight storage matched: {} modules".format(len(plan["module_bits"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
