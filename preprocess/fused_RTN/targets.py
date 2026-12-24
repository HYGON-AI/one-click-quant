"""Module selection for fused RTN (which tensors get INT4 / INT8 / BF16).

The decision is data-free and driven by the same three inputs as the MoE-Quant
packer:

* ``--ignore``      : modules that stay BF16 (regex list, ``re:`` anchored by
                      ``re.match`` exactly like ``compressed_tensors``);
* ``--force_int8``  : modules quantised to channel-wise INT8;
* routed experts    : everything else that is a supported Linear leaf -> INT4.

``QUANTIZABLE_LEAVES`` mirrors the leaf set the SGLang ``slimquant_w4a8_marlin``
loader can wrap. A Linear leaf outside it is left BF16 and (if the user's
``--ignore`` does not already cover it) an extra ``re:`` rule is appended so the
on-disk scheme and ``quantization_config.ignore`` can never disagree.

Bare (suffix-less) weights
--------------------------
Qwen3.8-Flash-Next stores fused routed experts without a ``.weight`` suffix
(``...mlp.experts.gate_up_proj``, rank 3). Those tensors are the module weight
themselves, so the module name equals the key and the packed artifacts keep the
same key name:

    ...experts.gate_up_proj          int8 nibble  [E, N, K/2]
    ...experts.gate_up_proj.weight_scale         [E, N, 1]
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

# Leaves SlimQuant can wrap. The output head (lm_head) always stays BF16.
QUANTIZABLE_LEAVES: Set[str] = {
    "q_proj",
    "k_proj",
    "v_proj",
    "g_proj",
    "o_proj",
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    # Kimi DSA indexer query projection, kept as W8 in the reference pack.
    "wq_b",
    "f_a_proj",
    "f_b_proj",
    "b_proj",
    "g_a_proj",
    "g_b_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "routed_expert_up_proj",
    "routed_expert_down_proj",
    # Routed experts in the Kimi-K3 checkpoint (``block_sparse_moe.experts.N``).
    "w1",
    "w2",
    "w3",
    "mlp_res_proj",
    "self_attention_res_proj",
    "output_attn_res_proj",
    # Fused MoE and hybrid-attention projection leaves.
    "gate_up_proj",
    "z_proj",
    "in_proj_qkv",
    "in_proj_z",
}

# Linear leaves that are *known* to be weights but are never wrapped by the
# running kernel (kept BF16, never reported as a missing target).
NEVER_QUANTIZE_LEAVES: Set[str] = {"lm_head"}


def is_quantizable_leaf(
    leaf: str, leaves: Optional[Set[str]] = None,
    leaf_patterns: Sequence[re.Pattern] = (),
) -> bool:
    if leaf in NEVER_QUANTIZE_LEAVES:
        return False
    if leaf in set(leaves or QUANTIZABLE_LEAVES):
        return True
    return any(p.match(leaf) for p in leaf_patterns)


@dataclass(frozen=True)
class ModuleRef:
    """One quantisable tensor: module path, source key and its packing style."""

    module: str
    weight_key: str
    bare: bool = False

    @property
    def emit_key(self) -> str:
        """Key the packed int8 tensor is written under (same as the source)."""
        return self.weight_key


@dataclass
class QuantPlan:
    """Resolved per-module bit widths plus the reconciled ignore list."""

    bits: Dict[str, int] = field(default_factory=dict)  # module -> 4 / 8
    ignore: List[str] = field(default_factory=list)
    added_ignore: List[str] = field(default_factory=list)
    weight_key: Dict[str, str] = field(default_factory=dict)
    bare_modules: Set[str] = field(default_factory=set)
    # Storage dtype for selected modules: ``int8`` (default INT RTN) or ``fp8``.
    weight_dtype: str = "int8"
    # Quantizer used by each selected module.  ModelSlim Kimi recipes use SSZ
    # for W4 experts and min/max RTN for W8 modules.
    weight_methods: Dict[str, str] = field(default_factory=dict)
    ssz_steps: Dict[str, int] = field(default_factory=dict)
    ssz_keep_int4_codes: bool = False

    def bits_for(self, module: str) -> int:
        return int(self.bits.get(module, 0))

    def emit_weight_key(self, module: str) -> str:
        """Source key of a module's weight (bare fused experts keep their name)."""
        key = self.weight_key.get(module)
        if key is not None:
            return key
        return module if module in self.bare_modules else f"{module}.weight"

    def scale_key(self, module: str) -> str:
        return f"{module}.weight_scale"

    def modules_in_layer(self, prefix: str) -> Dict[str, int]:
        return {m: b for m, b in self.bits.items() if m.startswith(prefix)}

    def bucketize(self, naming) -> Dict[Optional[int], Dict[str, int]]:
        """``{layer_idx | None: {module: bits}}`` for the layer loop."""
        out: Dict[Optional[int], Dict[str, int]] = {}
        for module, bits in self.bits.items():
            out.setdefault(naming.layer_of(module), {})[module] = bits
        return out

    def counts(self) -> Dict[int, int]:
        out: Dict[int, int] = {}
        for bits in self.bits.values():
            out[bits] = out.get(bits, 0) + 1
        return dict(sorted(out.items()))

    def method_for(self, module: str) -> str:
        return self.weight_methods.get(module, "rtn")

    def ssz_step_for(self, module: str) -> int:
        return int(self.ssz_steps.get(module, 10))


def module_names_from_keys(keys: Iterable[str]) -> List[str]:
    """``...foo.weight`` -> ``...foo`` (other tensors ignored)."""
    return [ref.module for ref in module_refs_from_keys(keys)]


def module_refs_from_keys(
    keys: Iterable[str],
    *,
    leaves: Optional[Set[str]] = None,
    leaf_patterns: Sequence[re.Pattern] = (),
) -> List[ModuleRef]:
    """Resolve checkpoint keys into quantisable module references.

    ``...foo.weight`` becomes ``(module="...foo", key="...foo.weight")``.
    A bare fused-expert tensor (``...experts.gate_up_proj``) becomes
    ``(module="...experts.gate_up_proj", key=same, bare=True)``.
    Tensors whose leaf cannot be wrapped are skipped.
    """
    leaf_set = set(leaves or QUANTIZABLE_LEAVES)
    out: List[ModuleRef] = []
    for key in keys:
        if key.endswith(".weight"):
            leaf = key[: -len(".weight")].rsplit(".", 1)[-1]
            if is_quantizable_leaf(leaf, leaf_set, leaf_patterns):
                out.append(ModuleRef(key[: -len(".weight")], key, False))
            continue
        leaf = key.rsplit(".", 1)[-1]
        if not is_quantizable_leaf(leaf, leaf_set, leaf_patterns):
            continue
        # Never treat ``foo.bias`` / ``foo.weight_scale`` style keys as weights.
        if leaf.endswith((".bias", "_scale", ".scale")):
            continue
        out.append(ModuleRef(key, key, True))
    return out


def _normalize(module: str) -> str:
    """``...layers.7...experts.12.w1`` -> ``...layers.N...experts.N.w1``."""
    return ".".join("N" if part.isdigit() else part for part in module.split("."))


def _pattern_for(normalized: str) -> str:
    """Regex covering one normalized module path for any layer/expert index.

    Only whole ``N`` segments become ``\\d+``; letters inside real names (for
    example ``input_layernorm``) are escaped literally.
    """
    for marker in (".layers.N.", ".layers.N"):
        if marker in normalized:
            tail = normalized.split(marker, 1)[1]
            break
    else:
        tail = normalized
    parts = tail.split(".")
    escaped = r"\.".join(
        r"\d+" if part == "N" else re.escape(part) for part in parts
    )
    return "re:.*\\." + escaped + "$"


def build_quant_plan(
    modules: Iterable[str] | Iterable[ModuleRef],
    *,
    mq_adapter,
    user_ignore: List[str] | None,
    force_int8: List[str] | None,
    default_bits: int = 4,
    activation_bits: int = 8,
    leaves: Set[str] | None = None,
    reconcile_ignore: bool = True,
    weight_dtype: str = "int8",
    leaf_patterns: Sequence[re.Pattern] = (),
    weight_methods: Dict[int, str] | None = None,
    ssz_step: int = 10,
    protected_rules: Sequence[str] = (),
) -> QuantPlan:
    """Classify every Linear module into INT4 / INT8 / FP8 / BF16."""
    leaves = set(leaves or QUANTIZABLE_LEAVES)
    force_int8 = list(force_int8 or [])
    dtype = str(weight_dtype or "int8").lower()
    if dtype not in ("int8", "fp8"):
        raise ValueError(f"unsupported weight_dtype={weight_dtype!r}; use int8|fp8")
    methods = {int(bits): str(method).lower() for bits, method in (weight_methods or {}).items()}
    for bits, method in methods.items():
        if bits not in (4, 8) or method not in ("rtn", "ssz"):
            raise ValueError(f"unsupported weight method {bits}={method!r}; use rtn|ssz")
    if int(ssz_step) < 1:
        raise ValueError("ssz_step must be positive")
    ignore_rules = mq_adapter.resolve_ignore(
        user_ignore, False, force_int8=force_int8
    )
    # Adapter protection is part of the resolved plan.  The planner checks
    # ignore before force_int8, so a broad force rule cannot re-enable it.
    for rule in protected_rules or ():
        rule = str(rule).strip()
        if rule and rule not in ignore_rules:
            ignore_rules.append(rule)

    plan = QuantPlan(
        ignore=list(ignore_rules), weight_dtype=dtype,
        ssz_keep_int4_codes=methods.get(4) == "ssz" and getattr(mq_adapter, "ssz_keep_int4_codes", False),
    )

    refs: Dict[str, ModuleRef] = {}
    for item in modules:
        ref = item if isinstance(item, ModuleRef) else ModuleRef(str(item), f"{item}.weight")
        refs[ref.module] = ref

    # Guard: a force_int8 rule that is shadowed by ignore would silently stay
    # BF16 while the CLI claims INT8.
    for module in refs:
        if not mq_adapter.match_ignore(module, force_int8):
            continue
        if mq_adapter.match_ignore(module, ignore_rules):
            logger.warning(
                "force_int8 target %s is also matched by --ignore; it stays BF16",
                module,
            )

    bf16_linear: List[str] = []
    for module in sorted(refs):
        ref = refs[module]
        leaf = module.rsplit(".", 1)[-1]
        if not is_quantizable_leaf(leaf, leaves, leaf_patterns):
            continue
        if mq_adapter.match_ignore(module, ignore_rules):
            bf16_linear.append(module)
            continue
        # FP8: every selected module is channel-wise E4M3 (no INT4 experts).
        if dtype == "fp8":
            plan.bits[module] = 8
        # Routed experts default to INT4 (Mixed-W4A8). Override to INT8 when
        # --bits 8 or an explicit --force_int8 rule matches (pure W8A8).
        elif mq_adapter.is_routed_expert(module):
            if force_int8 and mq_adapter.match_ignore(module, force_int8):
                plan.bits[module] = 8
            elif int(default_bits) == 8:
                plan.bits[module] = 8
            else:
                plan.bits[module] = 4
        elif force_int8 and mq_adapter.match_ignore(module, force_int8):
            plan.bits[module] = 8
        else:
            plan.bits[module] = int(default_bits)
        if ref.bare:
            plan.bare_modules.add(module)
        method = methods.get(plan.bits[module], "rtn")
        if dtype == "fp8" and method == "ssz":
            raise ValueError(f"FP8 module {module} cannot use SSZ")
        plan.weight_methods[module] = method
        plan.ssz_steps[module] = int(ssz_step)

    for module in plan.bits:
        plan.weight_key[module] = refs[module].emit_key

    if activation_bits == 8:
        bad = [
            (m, b)
            for m, b in plan.bits.items()
            if b != 8 and not mq_adapter.is_routed_expert(m)
        ]
        if bad:
            preview = ", ".join(f"{m}={b}" for m, b in bad[:5])
            raise ValueError(
                "W*A8 only supports INT8 for non-routed experts; add these to "
                f"--force_int8 (or --ignore): {preview}"
                + (f" (+{len(bad) - 5} more)" if len(bad) > 5 else "")
            )

    for module, bits in plan.bits.items():
        if bits not in (4, 8):
            raise ValueError(f"unsupported bit width {bits} for {module}")

    if reconcile_ignore:
        extra, covered_bf16 = _reconcile_ignore(
            bf16_linear, plan.bits, plan.ignore, mq_adapter
        )
        plan.ignore.extend(extra)
        plan.added_ignore = list(extra)
    else:
        covered_bf16 = [
            m for m in bf16_linear if mq_adapter.match_ignore(m, plan.ignore)
        ]

    uncovered = [m for m in bf16_linear if m not in set(covered_bf16)]
    if uncovered:
        raise ValueError(
            "--ignore does not cover these BF16 Linear modules "
            f"({len(uncovered)}): {uncovered[:8]}. Add matching rules or pass "
            "--reconcile-ignore (default on)."
        )

    return plan


def _reconcile_ignore(
    bf16_linear: List[str],
    bits: Dict[str, int],
    ignore_rules: List[str],
    mq_adapter,
) -> Tuple[List[str], List[str]]:
    """Append ``re:`` rules for BF16 Linears not covered by ``ignore_rules``."""
    covered = [m for m in bf16_linear if mq_adapter.match_ignore(m, ignore_rules)]
    uncovered = [m for m in bf16_linear if not mq_adapter.match_ignore(m, ignore_rules)]
    if not uncovered:
        return [], covered

    quantized_patterns = {_normalize(m) for m in bits}
    groups: Dict[str, List[str]] = {}
    for module in uncovered:
        groups.setdefault(_normalize(module), []).append(module)

    extra: List[str] = []
    for pattern, names in sorted(groups.items()):
        if pattern in quantized_patterns:
            raise ValueError(
                f"mixed scheme for {pattern}: {len(names)} BF16 vs quantized "
                "shards share one module path; cannot express with a single "
                "ignore regex. Adjust --ignore/--force_int8."
            )
        rule = _pattern_for(pattern)
        if not mq_adapter.match_ignore(names[0], [rule]):
            raise ValueError(
                f"generated ignore rule {rule!r} does not match {names[0]!r}"
            )
        extra.append(rule)
        logger.info("ignore += %s (%s BF16 Linear module(s))", rule, len(names))
    return extra, covered


def layer_prefixes(mq_adapter, num_layers: int) -> List[str]:
    """Checkpoint prefixes for every decoder block (model-naming agnostic)."""
    return [mq_adapter.get_layer_prefix(i) for i in range(num_layers)]
