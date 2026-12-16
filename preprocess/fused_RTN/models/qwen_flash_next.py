"""Qwen Flash-Next / Qwen4 checkpoint layout, quantization rules and scheduling.

All family-specific module names, PLE/MTP options, artifact handling and
safe Flex passthrough decisions live here. Shared orchestration calls the
FusedModelPolicy hooks without knowing this model's tensor names.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch

from preprocess.fused_RTN.models.base import FusedModelPolicy
from preprocess.fused_RTN.models.config import get_config_value as _cfg_get

logger = logging.getLogger(__name__)

_QWEN4_MOE_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text"})

#: ``model_type`` values of the Qwen3.8-Flash-Next / Qwen4-MoE family (VL + text).
#: ``qwen4_moe`` (e.g. Qwen4-35B-A3B) shares the same fused-expert / PLE / MTP
#: checkpoint layout as ``qwen4_exp`` (Qwen3.8-Flash-Next).
QWEN38_MODEL_TYPES = {
    "qwen4_exp",
    "qwen4_exp_text",
    "qwen4_moe",
    "qwen4_moe_text",
}

#: Side files a Qwen3.8 runtime / tokenizer needs next to the pack.
#: ``config.json`` is deliberately absent: it is rewritten by
#: :func:`fused_RTN.finalize.write_config` with ``compression_config`` and must
#: never be overwritten by the verbatim source copy.
_QWEN38_AUX_NAMES: Tuple[str, ...] = (
    "configuration.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
    "merges.txt",
    "vocab.json",
    # Qwen4 tiktoken vocabulary (suffix .model is not in AUX_SUFFIXES).
    "tiktoken.model",
    "tokenizer.model",
    "README.md",
    "README-tokenizer.md",
    "LICENSE",
    "LICENSE.txt",
    "THIRD_PARTY_NOTICES.md",
)
_QWEN38_AUX_SUFFIXES: Tuple[str, ...] = (".py", ".jinja", ".json", ".md", ".txt")
#: Tokenizer / processor directories that must be copied recursively.
_QWEN38_AUX_DIRS: Tuple[str, ...] = (
    "tokenizer-compat",
)


class Qwen38FlashNextCheckpointAdapter(FusedModelPolicy):
    """Checkpoint adapter for Qwen3.8-Flash-Next (``qwen4_exp``).

    Layout (HF ``Qwen4ExpForConditionalGeneration``)::

        model.language_model.layers.{i}...      # decoder blocks
        model.language_model.embed_tokens
        model.language_model.hyper_connection_mixer.*
        model.visual.*                          # vision tower (verbatim)
        mtp.layers.0.*                          # MTP head (quantised like main)
        mtp.fc_embedding / fc_hidden / pre_fc_norm_*
        lm_head

    Routed experts are fused rank-3 parameters *without* a ``.weight`` suffix::

        ...mlp.experts.gate_up_proj   # [E, 2I, H]  gate = first half
        ...mlp.experts.down_proj      # [E, H, I]
    """

    name = "qwen3_8_flash_next_checkpoint"

    # fused_RTN hooks -----------------------------------------------------
    load_only_required_tensors = True
    ep_layout = "layer"
    quant_config_section = "compression_config"
    round_scale_bf16 = False
    #: the reference pack keeps the source ``config.json`` fields verbatim
    #: (no ``use_cache`` / ``ep_size`` / ``n_routed_experts`` rewriting).
    normalize_config_fields = False
    supports_expert_sharding = False
    additional_quantizable_leaf_patterns = (re.compile(r"^shard_\d+$"),)

    _ROUTED_EXPERT_RE = re.compile(
        r"(?:^|.*\.)layers\.\d+\.mlp\.experts\.(?:gate_up_proj|down_proj)$"
    )
    # Expert *projections* are stored fused; they are never materialised as
    # per-expert ``experts.{e}.{proj}.weight`` keys by this adapter.
    _PACKED_EXPERT_KEY_RE = re.compile(
        r"^(?P<head>.+\.mlp\.experts)\.(?:gate_up_proj|down_proj)$"
    )

    def __init__(self, config: Any, *, model_dir: Optional[str] = None):
        self.config = config
        text_config = getattr(config, "text_config", None)
        if text_config is None and isinstance(config, dict):
            text_config = config.get("text_config")
        self.text_config = text_config
        self.model_dir = model_dir
        self._prefix = "model.language_model."
        self._num_layers = int(_cfg_get(text_config or config, "num_hidden_layers") or 0)
        # ``mtp.layers.0.*`` is a single block that runs outside the decoder
        # stack; fused_RTN treats it as a global bucket and (optionally)
        # quantises it exactly like a decoder block.
        self._mtp_layers = int(_cfg_get(text_config or config, "mtp_num_hidden_layers") or 1)
        self._text_prefix = "mtp."
        # Qwen4-MoE (e.g. 35B-A3B): always quantize PLE key/value + MTP fc/o_proj.
        # Flash-Next (qwen4_exp) keeps the Mixed-w4a8 BF16 defaults below.
        self.include_ple_mtp = self._config_is_qwen4_moe(config)
        self.additional_quantizable_leaves: Set[str] = (
            {"key_proj", "value_proj", "fc_embedding", "fc_hidden"}
            if self.include_ple_mtp else set()
        )

    supported_recipe_options = FusedModelPolicy.supported_recipe_options

    @staticmethod
    def _config_is_qwen4_moe(config: Any) -> bool:
        model_type = _cfg_get(config, "model_type")
        text_type = _cfg_get(_cfg_get(config, "text_config"), "model_type")
        return model_type in _QWEN4_MOE_TYPES or text_type in _QWEN4_MOE_TYPES

    @classmethod
    def matches(cls, config: Any) -> bool:
        model_type = _cfg_get(config, "model_type")
        text_type = _cfg_get(_cfg_get(config, "text_config"), "model_type")
        return model_type in QWEN38_MODEL_TYPES or text_type in QWEN38_MODEL_TYPES

    def configure_fused_recipe(
        self, recipe: Dict[str, Any], *, bits: int, activation_bits: int,
        pack_format: str, weight_dtype: str,
    ) -> None:
        # Deprecated: Qwen4-MoE always includes PLE/MTP; Flash-Next never does.
        # Strip so leftover recipes do not trip unknown-option validation.
        fused = recipe.get("fused")
        if isinstance(fused, dict) and "quantize_ple_mtp" in fused:
            logger.warning(
                "fused.quantize_ple_mtp is deprecated and ignored "
                "(Qwen4-MoE always quantizes PLE/MTP; Flash-Next never does)"
            )
            recipe = {
                **recipe,
                "fused": {k: v for k, v in fused.items() if k != "quantize_ple_mtp"},
            }
        super().configure_fused_recipe(
            recipe, bits=bits, activation_bits=activation_bits,
            pack_format=pack_format, weight_dtype=weight_dtype,
        )

    def manifest_metadata(self) -> Dict[str, Any]:
        return {"include_ple_mtp": self.include_ple_mtp}

    def _ple_mtp_extra_for_plan(self, plan: Any) -> Tuple[str, ...]:
        """Advertise PLE/MTP globs only when the plan actually quantizes them.

        MoE-Quant SlimQuant packing may call ``build_compression_config`` on a
        Qwen4-MoE adapter without those modules in ``plan.bits``; advertising
        them in ``w8a8_include`` would desync metadata from BF16 tensors.
        """
        if not self.include_ple_mtp:
            return ()
        planned = getattr(plan, "bits", None) or {}
        return tuple(
            glob for glob in QWEN4_PLE_MTP_MODULES
            if any(_glob_matches(glob, module) for module in planned)
        )

    def split_preprocess_keys(
        self, keys: Sequence[str], recipe: Dict[str, Any],
        transform_names: Sequence[str], *, preprocess_adapter_name: str,
    ) -> Tuple[List[str], List[str]]:
        """Keep Flex dependencies together and detach untouched PLE ngram tables."""
        from preprocess.transforms.absorb import match_include, module_name_from_weight

        supported = {"flex_awq_ssz", "flex_smooth_quant", "flex_smooth"}
        if (preprocess_adapter_name != "qwen3_8_flash_next"
                or not set(transform_names) <= supported):
            return list(keys), []
        tables = [
            k for k in keys
            if ".ple.ple_embedding.ngram_embedding.shard_" in k and k.endswith(".weight")
        ]
        for name in transform_names:
            config_name = "flex_smooth_quant" if name == "flex_smooth" else name
            includes = (recipe.get(config_name) or {}).get("include") or []
            if any(
                match_include(k, includes) or match_include(module_name_from_weight(k), includes)
                for k in tables
            ):
                return list(keys), []
        passive = set(tables)
        return [k for k in keys if k not in passive], tables

    # -- naming ------------------------------------------------------------
    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def mtp_prefixes(self) -> List[str]:
        return [f"{self._text_prefix}layers.{i}." for i in range(self._mtp_layers)]

    def get_layer_prefix(self, block_idx: int) -> str:
        return f"{self._prefix}layers.{int(block_idx)}."

    def embedding_weight_key(self) -> str:
        return f"{self._prefix}embed_tokens.weight"

    def get_final_tensor_keys(self) -> List[str]:
        return ["lm_head.weight", f"{self._prefix}norm.weight"]

    # -- classification ----------------------------------------------------
    def is_routed_expert(self, name: str) -> bool:
        return self._ROUTED_EXPERT_RE.match(name) is not None

    @staticmethod
    def match_ignore(module_name: str, rules: Iterable[str]) -> bool:
        """Mirror ``compressed_tensors.utils.match.match_name``."""
        for rule in rules:
            if rule.startswith("re:"):
                if re.match(rule[len("re:"):], module_name) is not None:
                    return True
            elif rule == module_name:
                return True
        return False

    def default_ignore_rules(self) -> List[str]:
        """BF16 modules of the reference ``Qwen3.8-Flash-Next-Mixed-w4a8`` pack.

        Qwen4-MoE additionally quantizes PLE key/value and MTP fc / o_proj.
        """
        rules = list(QWEN38_IGNORE_RULES)
        if self.include_ple_mtp:
            rules.remove(r"re:^mtp\.fc_.*")
            rules.remove(r"re:^mtp\.layers\.\d+\.self_attn\.o_proj(?:\.|$)")
            rules[rules.index(r"re:.*self_attn\.o_proj(?:\.|$)")] = (
                r"re:^(?:language_model\.)?model\..*self_attn\.o_proj(?:\.|$)"
            )
        return rules

    def legacy_ignore_rules(self) -> List[str]:
        return list(QWEN38_LEGACY_IGNORE_RULES)

    def resolve_ignore(
        self,
        ignore: Optional[Iterable[str]] = None,
        quantize_only_experts: bool = False,
        force_int8: Optional[Iterable[str]] = None,
    ) -> List[str]:
        del force_int8
        rules: List[str] = list(self.default_ignore_rules())
        if quantize_only_experts:
            for rule in self.legacy_ignore_rules():
                if rule not in rules:
                    rules.append(rule)
        for item in ignore or []:
            item = item.strip()
            if item and item not in rules:
                rules.append(item)
        return rules

    # -- materialisation ---------------------------------------------------
    def prepare_config(self, config: Any, world_size: int) -> None:
        """Nothing to inject: the pack records ``ep_size`` in ``normalize_config``."""
        del config, world_size

    def checkpoint_keys_for_model_key(
        self,
        model_key: str,
        weight_map: Dict[str, str],
    ) -> List[str]:
        """Fused experts are their own physical key; everything else is 1:1."""
        if model_key in weight_map:
            return [model_key]
        return [model_key]

    def materialize_state_dict(
        self,
        physical_state_dict: Dict[str, torch.Tensor],
        model_keys: Iterable[str],
        dtype: torch.dtype,
        expected_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Cast to ``dtype`` verbatim (source is already BF16, no MXFP4/FP8)."""
        result: Dict[str, torch.Tensor] = {}
        for key in model_keys:
            tensor = physical_state_dict.get(key)
            if tensor is None:
                continue
            expected = (expected_shapes or {}).get(key)
            if expected is not None and tuple(tensor.shape) != tuple(expected):
                raise ValueError(
                    f"Qwen3.8 tensor {key} has shape {tuple(tensor.shape)}, "
                    f"expected {tuple(expected)}."
                )
            if tensor.dtype != dtype:
                tensor = tensor.to(dtype)
            result[key] = tensor
        return result

    # -- side files --------------------------------------------------------
    def copy_artifacts(self, source_dir: str, output_dir: str) -> None:
        """Copy tokenizer / processor / remote-code side files (never weights).

        Includes ordinary aux files (``*.py`` / ``*.json`` / …) plus Qwen4's
        ``tiktoken.model`` and the recursive ``tokenizer-compat/`` directory.
        """
        os.makedirs(output_dir, exist_ok=True)
        for name in sorted(os.listdir(source_dir)):
            src = os.path.join(source_dir, name)
            dst = os.path.join(output_dir, name)
            if os.path.isdir(src):
                if name in _QWEN38_AUX_DIRS:
                    if os.path.isdir(dst):
                        shutil.rmtree(dst)
                    shutil.copytree(src, dst)
                continue
            if not os.path.isfile(src):
                continue
            if name.endswith(".safetensors") or name.endswith(".safetensors.index.json"):
                continue
            if name in _QWEN38_AUX_NAMES or name.endswith(_QWEN38_AUX_SUFFIXES):
                shutil.copy2(src, dst)

    def adjust_config(self, cfg: Dict[str, Any]) -> None:
        """Match the reference pack's ``config.json`` exactly."""
        text_cfg = cfg.get("text_config")
        if isinstance(text_cfg, dict):
            # INT8 packs use int8 PLE; FP8 CT packs override via _ple_embedding_dtype.
            text_cfg["ple_embedding_dtype"] = getattr(
                self, "_ple_embedding_dtype", "int8"
            )

    # -- pack metadata -----------------------------------------------------
    def build_compression_config(
        self,
        plan: Any,
        *,
        activation_bits: int,
        present_modules: Optional[Iterable[str]] = None,
        pack_format: str = "slimquant",
        weight_dtype: str = "int8",
    ) -> Dict[str, Any]:
        """``compression_config`` for Mixed-W4A8 / slimquant W8A8 / CT W8A8.

        Default ``pack_format=slimquant`` mirrors the reference Mixed-w4a8
        globs (or slimquant_w8a8 when experts are INT8). With
        ``pack_format=compressed-tensors`` emit ``int-quantized`` (or
        ``float-quantized`` when ``weight_dtype=fp8``); fused experts keep bare
        source keys.
        """
        dtype = str(
            weight_dtype
            or getattr(plan, "weight_dtype", "int8")
            or "int8"
        ).lower()
        if dtype == "fp8" and str(pack_format) != "compressed-tensors":
            raise ValueError(
                "FP8 weights require --pack-format compressed-tensors "
                f"(got {pack_format!r})"
            )
        if str(pack_format) == "compressed-tensors":
            from preprocess.fused_RTN.finalize import (
                build_compressed_tensors_w8a8_config,
            )

            extra = self._ple_mtp_extra_for_plan(plan)
            # Still enforce the Flash-Next module coverage (experts as 8-bit).
            check_plan_matches_mixed_precision(
                plan, present_modules, expert_bits=8,
                extra_int8_modules=extra,
            )
            return build_compressed_tensors_w8a8_config(
                plan,
                activation_bits=activation_bits,
                weight_dtype=dtype,
            )

        if dtype == "fp8":
            raise ValueError(
                "FP8 weights are not supported with slimquant metadata; "
                "use --pack-format compressed-tensors --weight-dtype fp8"
            )
        del activation_bits  # dynamic per-token INT8 activations are implied
        expert_bits = _planned_expert_bits(plan)
        extra = self._ple_mtp_extra_for_plan(plan)
        check_plan_matches_mixed_precision(
            plan, present_modules, expert_bits=expert_bits,
            extra_int8_modules=extra,
        )
        w8_modules = list(QWEN38_W8_MODULES) + list(extra)
        if expert_bits == 8:
            experts_block = {
                "format": "int8-per-channel",
                "modules": list(QWEN38_W4_MODULES),
                "scope": "per_channel",
                "weight_bits": 8,
            }
            quant_method = "slimquant_w8a8"
        else:
            experts_block = {
                "format": "pack-int4-nibble",
                "modules": list(QWEN38_W4_MODULES),
                "scope": "per_channel",
                "weight_bits": 4,
            }
            quant_method = "slimquant_w4a8"
        return {
            "activation_scheme": "dynamic",
            "ignore": list(plan.ignore),
            "mixed_precision": {
                "experts": experts_block,
                "ngram_embedding": {
                    "format": "int8",
                    "modules": list(QWEN38_NGRAM_MODULES),
                    "scale_name": QWEN38_NGRAM_SCALE_MODULES[0],
                    "scope": "per_channel",
                    "weight_bits": 8,
                },
                "w8a8_include": {
                    "activation_bits": 8,
                    "activation_scheme": "dynamic_per_token",
                    "format": "int8-per-channel",
                    "modules": w8_modules,
                    "scope": "per_channel",
                    "weight_bits": 8,
                },
            },
            "quant_method": quant_method,
        }


# ---------------------------------------------------------------------------
# reference scheme (Qwen3.8-Flash-Next-Mixed-w4a8)
# ---------------------------------------------------------------------------
_M = "model.language_model.layers.*"
_T = "mtp.layers.*"

#: INT4 routed experts (fused rank-3, per-channel, nibble packed).
QWEN38_W4_MODULES: Tuple[str, ...] = (
    f"{_M}.mlp.experts.gate_up_proj",
    f"{_M}.mlp.experts.down_proj",
    f"{_T}.mlp.experts.gate_up_proj",
    f"{_T}.mlp.experts.down_proj",
)

#: INT8 PLE n-gram embedding shards (per-channel).
QWEN38_NGRAM_MODULES: Tuple[str, ...] = (
    f"{_M}.ple.ple_embedding.ngram_embedding.shard_*",
)
QWEN38_NGRAM_SCALE_MODULES: Tuple[str, ...] = (
    f"{_M}.ple.ple_embedding.ngram_embedding.shard_*.weight_scale",
)

#: INT8 attention / shared-expert / linear-attention projections (W8A8).
QWEN38_W8_MODULES: Tuple[str, ...] = (
    f"{_M}.self_attn.q_proj",
    f"{_M}.self_attn.k_proj",
    f"{_M}.self_attn.v_proj",
    f"{_M}.mlp.shared_expert.gate_proj",
    f"{_M}.mlp.shared_expert.up_proj",
    f"{_M}.mlp.shared_expert.down_proj",
    f"{_M}.linear_attn.in_proj_qkv",
    f"{_M}.linear_attn.in_proj_z",
    f"{_T}.self_attn.q_proj",
    f"{_T}.self_attn.k_proj",
    f"{_T}.self_attn.v_proj",
    f"{_T}.mlp.shared_expert.gate_proj",
    f"{_T}.mlp.shared_expert.up_proj",
    f"{_T}.mlp.shared_expert.down_proj",
)

# Extra INT8 Linears in Qwen4-35B-A3B-w8a8-compressed-tensors-ple-mtp.
QWEN4_PLE_MTP_MODULES: Tuple[str, ...] = (
    f"{_M}.ple.key_proj",
    f"{_M}.ple.value_proj",
    "mtp.fc_embedding",
    "mtp.fc_hidden",
    f"{_T}.self_attn.o_proj",
)

#: BF16 modules (verbatim copy of the reference pack's ``ignore``).
QWEN38_IGNORE_RULES: Tuple[str, ...] = (
    r"re:.*self_attn\.o_proj(?:\.|$)",
    r"re:.*linear_attn\.out_proj(?:\.|$)",
    r"re:.*linear_attn\.in_proj_a(?:\.|$)",
    r"re:.*linear_attn\.in_proj_b(?:\.|$)",
    r"re:.*linear_attn\.conv1d(?:\.|$)",
    r"re:.*mlp\.gate(?:\.|$)",
    r"re:.*shared_expert_gate(?:\.|$)",
    r"re:.*hyper_connection.*",
    r"re:.*indexer.*",
    r"re:.*visual.*",
    r"re:.*lm_head(?:\.|$)",
    r"re:.*embed_tokens(?:\.|$)",
    r"re:^mtp\.layers\.\d+\.self_attn\.o_proj(?:\.|$)",
    r"re:^mtp\.layers\.\d+\.mlp\.gate(?:\.|$)",
    r"re:^mtp\.layers\.\d+\.mlp\.shared_expert_gate(?:\.|$)",
    r"re:^mtp\.layers\.\d+\.self_attn\.indexer.*",
    r"re:^mtp\..*hyper_connection.*",
    r"re:^mtp\.fc_.*",
    r"re:^mtp\.pre_fc_norm_.*",
    r"re:^mtp\.layers\.\d+\.self_attn\.(q_norm|k_norm)(?:\.|$)",
)

#: ``--quantize-only-experts`` scope (legacy flag): everything else stays BF16.
QWEN38_LEGACY_IGNORE_RULES: Tuple[str, ...] = (
    r"re:.*self_attn\.(?:q|k|v)_proj$",
    r"re:.*mlp\.shared_expert\.(?:gate|up|down)_proj$",
    r"re:.*linear_attn\.in_proj_(?:qkv|z)$",
)


def _expand(module_glob: str) -> re.Pattern:
    """``model.language_model.layers.*.self_attn.q_proj`` -> anchored regex."""
    parts = []
    for chunk in module_glob.split("*"):
        parts.append(re.escape(chunk))
    return re.compile("^" + r"[^.]*".join(parts) + "$")


def _glob_matches(module_glob: str, module: str) -> bool:
    cached = _GLOB_CACHE.get(module_glob)
    if cached is None:
        cached = _expand(module_glob)
        _GLOB_CACHE[module_glob] = cached
    return cached.match(module) is not None


_GLOB_CACHE: Dict[str, re.Pattern] = {}


def _planned_expert_bits(plan: Any) -> int:
    """Return 4 or 8 for planned routed-expert modules; default 4 if none."""
    bits_seen = {
        int(bits)
        for module, bits in plan.bits.items()
        if any(_glob_matches(g, module) for g in QWEN38_W4_MODULES)
    }
    if not bits_seen:
        return 4
    if bits_seen == {8}:
        return 8
    if bits_seen == {4}:
        return 4
    raise ValueError(
        "mixed expert bit-widths in one pack are unsupported: "
        f"{sorted(bits_seen)}"
    )


def check_plan_matches_mixed_precision(
    plan: Any,
    present_modules: Optional[Iterable[str]] = None,
    *,
    expert_bits: Optional[int] = None,
    extra_int8_modules: Sequence[str] = (),
) -> None:
    """Fail if the packed bit widths disagree with ``mixed_precision`` globs."""
    if expert_bits is None:
        expert_bits = _planned_expert_bits(plan)
    w4 = set(QWEN38_W4_MODULES)
    w8 = set(QWEN38_W8_MODULES) | set(QWEN38_NGRAM_MODULES) | set(extra_int8_modules)
    # Pure W8A8: experts share the INT8 allow-list with attn/shared/ngram.
    int8_ok = set(w8) | (set(w4) if int(expert_bits) == 8 else set())
    bad: List[str] = []
    for module, bits in plan.bits.items():
        if bits == 4:
            if int(expert_bits) == 8:
                bad.append(f"{module}: INT4 not allowed in W8A8 pack")
            elif not any(_glob_matches(g, module) for g in w4):
                bad.append(f"{module}: INT4 but not in mixed_precision.experts")
        elif bits == 8:
            if not any(_glob_matches(g, module) for g in int8_ok):
                bad.append(f"{module}: INT8 but not in mixed_precision w8/ngram/experts")
        else:
            bad.append(f"{module}: unsupported bits {bits}")
    if bad:
        scheme = "W8A8" if int(expert_bits) == 8 else "Qwen3.8-Flash-Next-Mixed-w4a8"
        raise ValueError(
            f"packed scheme diverges from {scheme} "
            f"({len(bad)} module(s)): {bad[:5]}"
        )
    missing = _missing_planned_modules(plan, present_modules)
    for module in present_modules or ():
        if any(_glob_matches(g, module) for g in extra_int8_modules) and module not in plan.bits:
            missing.append(module)
    if missing:
        raise ValueError(
            f"mixed_precision advertises {len(missing)} module group(s) the plan "
            f"does not quantise: {missing[:5]}"
        )


def _missing_planned_modules(plan: Any, present_modules: Optional[Iterable[str]]) -> List[str]:
    """Reference globs that match checkpoint modules but are not quantised."""
    if not present_modules:
        return []
    planned = set(plan.bits)
    present = list(present_modules)
    missing: List[str] = []
    for group in (QWEN38_W4_MODULES, QWEN38_W8_MODULES):
        for glob in group:
            hits = [m for m in present if _glob_matches(glob, m)]
            if hits and not any(m in planned for m in hits):
                missing.append(glob)
    return missing
