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

### Kimi-K3.1-Pro-W4A8-INT4

将路由专家（`w1/w2/w3`）从 MXFP4 转换为按通道对称 INT4（`weight_scale = absmax / (7.0 * 16.0)`），非专家层及 24 层 DSA `self_attn.indexer.*` 保留 BF16；脚本会自动在 `config.json` 根层级与 `text_config` 双位置写入 `compression_config`。

#### 单机转换

```bash
cd /one-click-quant-main
python examples/kimi/kimi_k31_mxfp4_to_int4.py \
  --input-path /llm_models/Kimi-K3.1-Pro \
  --dry-run

python examples/kimi/kimi_k31_mxfp4_to_int4.py \
  --input-path /llm_models/Kimi-K3.1-Pro \
  --output-path /llm_models/Kimi-K3.1-Pro-INT4
```

#### 多机分片转换（4 机 × 24 分片为例）

```bash
# 各节点按需调整 --shard-start / --shard-end
python examples/kimi/kimi_k31_mxfp4_to_int4.py \
  --input-path /llm_models/Kimi-K3.1-Pro \
  --output-path /llm_models/Kimi-K3.1-Pro-INT4 \
  --shard-start 0 --shard-end 24 --skip-finalize

# 全部节点完成后在主节点执行一次收口
python examples/kimi/kimi_k31_mxfp4_to_int4.py \
  --input-path /llm_models/Kimi-K3.1-Pro \
  --output-path /llm_models/Kimi-K3.1-Pro-INT4 \
  --finalize-only
```

---

### Kimi-K3.1-Pro-Channel-W4A8-INT4-W8A8-INT8

零暂存流式混合精度量化：路由专家采用 SiTU 感知 `flex_awq_ssz` + `step=10` SSZ INT4，14 类稠密投影采用 `flex_smooth_quant` + W8A8 INT8，直接写出 339 个 ≤4 GiB 分片（不产生 `.bf16_staging`），24 层 `self_attn.indexer.*` 与 `gate.e_score_correction_bias` 保持逐比特不变。

#### 步骤 1：采集并审计 93 层校准激活

```bash
python examples/kimi/collect_acts_kimi_k31_stream.py send \
  --url http://127.0.0.1:30000 \
  --model kimi-k3.1-pro \
  --num-samples 128 --concurrency 8

python examples/kimi/collect_acts_kimi_k31_stream.py audit \
  --calib-dir /path/to/calib_acts \
  --num-layers 93 --min-rows 512
```

#### 步骤 2：规划 339 分片、执行量化与收口

```bash
# 1. 生成确定性 339 分片计划
python examples/kimi/quantize_kimi_k31_mixed_w4a8_w8a8.py \
  --input-path /llm_models/Kimi-K3.1-Pro \
  --output-path /llm_models/Kimi-K3.1-Pro-Channel-W4A8-INT4-W8A8-INT8 \
  --plan-path ./shard_plan_339.json \
  --plan-only

# 2. 执行量化（单机可省略 --shard-start/--shard-end；多机按分片区间切分）
python examples/kimi/quantize_kimi_k31_mixed_w4a8_w8a8.py \
  --input-path /llm_models/Kimi-K3.1-Pro \
  --output-path /llm_models/Kimi-K3.1-Pro-Channel-W4A8-INT4-W8A8-INT8 \
  --calib-dir /path/to/calib_acts \
  --plan-path ./shard_plan_339.json \
  --shard-start 0 --shard-end 339 -j 8

# 3. 生成索引、config.json 并拷贝 tokenizer 等资产
python examples/kimi/quantize_kimi_k31_mixed_w4a8_w8a8.py \
  --input-path /llm_models/Kimi-K3.1-Pro \
  --output-path /llm_models/Kimi-K3.1-Pro-Channel-W4A8-INT4-W8A8-INT8 \
  --plan-path ./shard_plan_339.json \
  --finalize-only
```
