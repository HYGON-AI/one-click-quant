### Kimi-K3-W4A8-INT4

```bash
cd /one-click-quant-main
python examples/kimi/kimi_k3_mxfp4_to_int4.py \
  --input-path /llm_models/Kimi-K3 \
  --dry-run

python examples/kimi/kimi_k3_mxfp4_to_int4.py \
  --input-path /llm_models/Kimi-K3 \
  --output-path  /llm_models/Kimi-K3-INT4

cp /llm_models/Kimi-K3/tiktoken.model \
   /llm_models/Kimi-K3-INT4/
```

在 `/llm_models/Kimi-K3-INT4/config.json` 中找到 `compression_config` 字段，替换为：

```json
"compression_config": {
  "quant_method": "slimquant_w4a8",
  "ignore": [
    "re:.*self_attn.*",
    "re:.*shared_experts.*",
    "re:.*mlp\\.(gate|up|gate_up|down)_proj.*",
    "re:.*lm_head.*",
    "re:.*vision_tower.*",
    "re:.*mm_projector.*"
  ]
},
```

---

### Kimi-K3.1-Pro-W4A8-INT4 (Phase 1: MXFP4 -> INT4)

Convert routed MoE experts (`w1/w2/w3`) from MXFP4 to nibble-packed INT4 (`weight_scale = absmax / (7.0 * 16.0)`) while keeping all non-expert layers—including the 24-layer DSA `self_attn.indexer.*` tensors—in BF16. `config.json` is automatically updated with dual-location `compression_config` (both root and `text_config`).

Single-node conversion:

```bash
python examples/kimi/kimi_k31_mxfp4_to_int4.py \
  --input-path /llm_models/Kimi-K3.1-Pro \
  --dry-run

python examples/kimi/kimi_k31_mxfp4_to_int4.py \
  --input-path /llm_models/Kimi-K3.1-Pro \
  --output-path /llm_models/Kimi-K3.1-Pro-INT4
```

Multi-node shard-sliced conversion (4 nodes × 24 shards):

```bash
# On each node (adjust --shard-start / --shard-end per node):
python examples/kimi/kimi_k31_mxfp4_to_int4.py \
  --input-path /llm_models/Kimi-K3.1-Pro \
  --output-path /llm_models/Kimi-K3.1-Pro-INT4 \
  --shard-start 0 --shard-end 24 --skip-finalize

# After all nodes finish, run once on master:
python examples/kimi/kimi_k31_mxfp4_to_int4.py \
  --input-path /llm_models/Kimi-K3.1-Pro \
  --output-path /llm_models/Kimi-K3.1-Pro-INT4 \
  --finalize-only
```

---

### Kimi-K3.1-Pro-Channel-W4A8-INT4-W8A8-INT8 (Phase 2: Zero-Staging Mixed Precision)

Quantize routed experts to W4A8-INT4 (SiTU-aware `flex_awq_ssz` + `step=10` SSZ) and 14 non-expert dense projection types to per-channel W8A8-INT8 (`flex_smooth_quant`), writing deterministic 339 shards (≤ 4 GiB each) directly without `.bf16_staging`. All 24-layer `self_attn.indexer.*` tensors and `gate.e_score_correction_bias` remain untouched.

1. Collect and audit 93-layer calibration activations against an online SGLang endpoint:

```bash
python examples/kimi/collect_acts_kimi_k31_stream.py send \
  --url http://127.0.0.1:30000 \
  --model kimi-k3.1-pro \
  --num-samples 128 --concurrency 8

python examples/kimi/collect_acts_kimi_k31_stream.py audit \
  --calib-dir /path/to/calib_acts \
  --num-layers 93 --min-rows 512
```

2. Plan 339 shards, run shard-sliced quantization (single-node or multi-node), and finalize:

```bash
# Step 1: Deterministic 339-shard plan
python examples/kimi/quantize_kimi_k31_mixed_w4a8_w8a8.py \
  --input-path /llm_models/Kimi-K3.1-Pro \
  --output-path /llm_models/Kimi-K3.1-Pro-Channel-W4A8-INT4-W8A8-INT8 \
  --plan-path ./shard_plan_339.json \
  --plan-only

# Step 2: Quantize (single node: omit --shard-start/--shard-end; multi-node: slice [0, 339))
python examples/kimi/quantize_kimi_k31_mixed_w4a8_w8a8.py \
  --input-path /llm_models/Kimi-K3.1-Pro \
  --output-path /llm_models/Kimi-K3.1-Pro-Channel-W4A8-INT4-W8A8-INT8 \
  --calib-dir /path/to/calib_acts \
  --plan-path ./shard_plan_339.json \
  --shard-start 0 --shard-end 339 -j 8

# Step 3: Finalize index, config.json, and tokenizer assets
python examples/kimi/quantize_kimi_k31_mixed_w4a8_w8a8.py \
  --input-path /llm_models/Kimi-K3.1-Pro \
  --output-path /llm_models/Kimi-K3.1-Pro-Channel-W4A8-INT4-W8A8-INT8 \
  --plan-path ./shard_plan_339.json \
  --finalize-only
```
