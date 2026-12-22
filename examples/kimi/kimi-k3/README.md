# Kimi-K3 W4A8 量化

从仓库根目录运行 [转换脚本](kimi_k3_mxfp4_to_int4.py)，先检查输入，再将 MXFP4 权重转换为 INT4。

```bash
python examples/kimi/kimi-k3/kimi_k3_mxfp4_to_int4.py \
  --input-path /llm_models/Kimi-K3 \
  --dry-run

python examples/kimi/kimi-k3/kimi_k3_mxfp4_to_int4.py \
  --input-path /llm_models/Kimi-K3 \
  --output-path /llm_models/Kimi-K3-INT4

cp /llm_models/Kimi-K3/tiktoken.model \
   /llm_models/Kimi-K3-INT4/
```

在 `/llm_models/Kimi-K3-INT4/config.json` 中更新 `compression_config` 字段，保留其他配置。

```json
{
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
  }
}
```

当原模型目录缺少 `modeling_kimi_linear.py` 时，`auto_quantize` 会从 [建模代码目录](modeling/) 加载该文件。
