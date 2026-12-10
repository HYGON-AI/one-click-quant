### Qwen4-35B-A3B

脚本目录：[Qwen4-35B-A3B/](./Qwen4-35B-A3B/)。路径通过命令行传入，无集群默认值。

**fused preprocess → RTN（一键）**

```bash
# Mixed-W4A8 slimquant（路由专家 INT4；q/k/v、shared_expert、linear_attn、ngram INT8）
bash Qwen4-35B-A3B/run-qwen4-35b-a3b-fused-rtn-w4a8-slimquant.sh \
  --model /path/to/Qwen4-35B-A3B \
  --save-dir /path/to/Qwen4-35B-A3B-w4a8-slimquant

# W8A8 slimquant / compressed-tensors INT8 / FP8（用法相同，换脚本名）
bash Qwen4-35B-A3B/run-qwen4-35b-a3b-fused-rtn-w8a8-slimquant.sh \
  --model /path/to/Qwen4-35B-A3B --save-dir /path/to/out-w8a8-slimquant
bash Qwen4-35B-A3B/run-qwen4-35b-a3b-fused-rtn-w8a8-compressed-tensors.sh \
  --model /path/to/Qwen4-35B-A3B --save-dir /path/to/out-w8a8-ct
bash Qwen4-35B-A3B/run-qwen4-35b-a3b-fused-rtn-w8a8-fp8-compressed-tensors.sh \
  --model /path/to/Qwen4-35B-A3B --save-dir /path/to/out-w8a8-fp8-ct
```

**MoE-Quant GPTQ → compressed-tensors Mixed-W4A8**

```bash
bash Qwen4-35B-A3B/run-qwen4-35b-a3b-moe-quant-w4a8-compressed-tensors.sh \
  --model /path/to/Qwen4-35B-A3B \
  --save-dir /path/to/intermediate-gptq \
  --packed-dir /path/to/Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors
```

与 slimquant W4A8 的覆盖差异：slimquant 可将 `ngram_embedding.shard_*` 打成 channel INT8；MoE-Quant GPTQ 只量化 `nn.Linear`，PLE/ngram 为 Embedding，校准阶段保持 **BF16 透传**。其余（路由专家 INT4、q/k/v / shared_expert / linear_attn qkv·z 为 INT8、MTP 专家 `--mtp-int4`）对齐。

各脚本加 `--help` 可查看全部可选参数（`--nproc`、`--recipe`、`--dataset` 等）。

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
