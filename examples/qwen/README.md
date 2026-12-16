### Qwen3.5-397B-A17B-CHANNEL-FP8

```bash
cd /one_click_quant
python3 templates/qwen3_5_bf16_to_channel.py --input-path /models/Qwen3.5-397B-A17B --output-path /models/Qwen3.5-397B-A17B-CHANNEL-FP8 --quant-type fp8
```

### Qwen3.5-397B-A17B-Channel-INT8-w8a8

```bash
cd /one_click_quant
python3 templates/qwen3_5_bf16_to_channel.py \
  --input-path /llm_models/qwen3.5/Qwen3.5-397B-A17B \
  --output-path /quant_models/Qwen3.5-397B-A17B-Channel-INT8-w8a8 \
  --quant-type int8
```

### Qwen3.8-Flash-Next-MXFP4

```bash
cd /one_click_quant
python3 examples/qwen/quantize_qwen3_8_flash_next_nvfp4_to_mxfp4.py \
  --input-dir /model/Qwen3.8-Flash-Next-NVFP4 \
  --output-dir /model/Qwen3.8-Flash-Next-MXFP4 \
  --mode w4a4
```

### Qwen3.8-Flash-Next W4A8 计划检查

在仓库根目录运行以下命令，对比原始模型的 RTN 量化计划与参考 SlimQuant 权重。
模块集合、位宽或排除规则不一致时，命令返回非零状态码。

```bash
python tools/_check_qwen38_plan.py \
  --model /path/to/Qwen3.8-Flash-Next \
  --ref /path/to/Qwen3.8-Flash-Next-Mixed-w4a8
```

### Qwen4-35B-A3B

推荐 Mixed-W4A8 GPTQ → compressed-tensors（路由专家 INT4；q/k/v、shared_expert、linear_attn qkv/z 为 INT8；MTP 专家 `--mtp-int4` RTN）：

```bash
cd /one_click_quant
bash examples/qwen/Qwen4-35B-A3B/run-qwen4-35b-a3b-moe-quant-w4a8-compressed-tensors.sh \
  --model /path/to/Qwen4-35B-A3B \
  --save-dir /path/to/intermediate-gptq \
  --packed-dir /path/to/Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors
```

其余 fused_RTN / SlimQuant 入口、方案对比与使用规则见 [Qwen4-35B-A3B/README.md](./Qwen4-35B-A3B/README.md)。
