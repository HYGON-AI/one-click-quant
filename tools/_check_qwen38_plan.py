"""Ad-hoc: compare the fused_RTN Qwen3.8 plan with the reference W4A8 pack."""
import json

from transformers import AutoConfig

from preprocess.fused_RTN import layer_io, targets
from preprocess.fused_RTN.model_adapters import resolve_checkpoint_adapter
from preprocess.fused_RTN.source import SafetensorsSource

MODEL = "/public/opendas/DL_DATA/llm-models/Qwen3.8-Flash-Next"
REF = "/public/opendas/DL_DATA/llm-models/Qwen3.8-Flash-Next-Mixed-w4a8"

FORCE_INT8 = [
    r"re:.*self_attn\.(?:q_proj|k_proj|v_proj)$",
    r"re:.*mlp\.shared_expert\.(?:gate|up|down)_proj$",
    r"re:.*linear_attn\.(?:in_proj_qkv|in_proj_z)$",
    r"re:.*ngram_embedding\.shard_\d+$",
]

cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
adapter = resolve_checkpoint_adapter(cfg, model_dir=MODEL)
weight_map = SafetensorsSource(MODEL).load_index()
all_keys = layer_io.logical_source_keys(weight_map)
refs = targets.module_refs_from_keys(all_keys)
plan = targets.build_quant_plan(
    refs, mq_adapter=adapter, user_ignore=None, force_int8=FORCE_INT8, activation_bits=8
)

ref_wm = json.load(open(REF + "/model.safetensors.index.json"))["weight_map"]
ref_mods = {k[: -len(".weight_scale")] for k in ref_wm if k.endswith(".weight_scale")}
ref_cfg = json.load(open(REF + "/config.json"))["compression_config"]
mp = ref_cfg["mixed_precision"]
ref_w4 = set(mp["experts"]["modules"])
ref_w8 = set(mp["w8a8_include"]["modules"])
ref_ngram = set(mp["ngram_embedding"]["modules"])

got = set(plan.bits)
print(f"plan={len(got)} ref={len(ref_mods)}")
print("missing_in_plan:", len(ref_mods - got), sorted(ref_mods - got)[:3])
print("extra_in_plan:", len(got - ref_mods), sorted(got - ref_mods)[:3])

from preprocess.fused_RTN import model_adapters as ma

w4 = {m for m, b in plan.bits.items() if b == 4}
w8 = {m for m, b in plan.bits.items() if b == 8}
ref_w4_exp = {m for m in ref_mods if any(ma._glob_matches(g, m) for g in ref_w4)}
ref_w8_exp = {m for m in ref_mods if any(ma._glob_matches(g, m) for g in ref_w8 | ref_ngram)}
print("int4 exact:", w4 == ref_w4_exp, len(w4), len(ref_w4_exp))
print("int8 exact:", w8 == ref_w8_exp, len(w8), len(ref_w8_exp))
print("ignore identical:", plan.ignore == ref_cfg["ignore"])
print("round_scale_bf16:", adapter.round_scale_bf16)
