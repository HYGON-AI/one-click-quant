### GLM-5.3-Channel-FP8-w8a8

```bash
  cd one-click-quant
  python3 examples/glm/quantize_glm5_3_fp8_dynamic.py \
  --model-path /models/GLM-5.3 \
  --save-dir /models/GLM-5.3-Channel-FP8-w8a8 \
  --quantize-shared-experts --quantize-first-3-layers --quantize-indexer
```

### GLM-5.3-Channel-INT4-w4a16 / GLM-5.3-Flash-Channel-INT4-w4a16

```bash
  cd one-click-quant/utils/MoE-Quant
  torchrun --nnodes=1 --nproc-per-node=8 --master_port 29501 quant.py \
    --model_name_or_path "${MODEL_PATH}" \
    --dataset_name_or_path open-thoughts \
    --num_calibration_samples 512 \
    --max_sequence_length 4096 \
    --bits 4 \
    --rel_damp 0.1 \
    --sym \
    --quantize_only_experts \
    --attn_implementation sdpa \
    --dtype bfloat16 \
    --save_dir "${SAVE_MODEL_PATH}"
  python3 pack_quantized_model.py \
    --model_name_or_path "${MODEL_PATH}" \
    --quantized_model_path "${SAVE_MODEL_PATH}" \
    --packed_model_path "${SAVE_MODEL_PATH}-packed" \
    --dtype bfloat16 \
    --activation-bits 16
```

### GLM-5.3-Channel-INT8-w8a8

```bash
  cd one-click-quant
  python3 examples/glm/quantize_glm5_3_w8a8_channel.py \
    --model-id /models/GLM-5.3 \
    --save-dir /models/GLM-5.3-Channel-INT8-w8a8 \
    --quantize-shared-experts --quantize-first-3-layers --quantize-indexer
```

### GLM-5.3-Flash-Channel-INT8-w8a8

```bash
  cd one-click-quant/utils/MoE-Quant
  torchrun --nnodes=1 --nproc-per-node=8 --master_port 29501 quant.py \
    --model_name_or_path "${MODEL_PATH}" \
    --dataset_name_or_path open-thoughts \
    --num_calibration_samples 512 \
    --max_sequence_length 4096 \
    --bits 8 \
    --rel_damp 0.1 \
    --sym \
    --quantize_only_experts \
    --attn_implementation sdpa \
    --dtype bfloat16 \
    --save_dir "${SAVE_MODEL_PATH}"
  python3 pack_quantized_model.py \
    --model_name_or_path "${MODEL_PATH}" \
    --quantized_model_path "${SAVE_MODEL_PATH}" \
    --packed_model_path "${SAVE_MODEL_PATH}-packed" \
    --dtype bfloat16 \
    --activation-bits 8
  
#  OR
  
  python quantize_glm5_3_flash_int8_channel.py \
    --input-dir /models/GLM-5.3-Flash \
    --output-dir /models/GLM-5.3-Flash-Channel-INT8-w8a8 \
    --no-mla-to-bf16 --linear-attn-int8 \
    --kda-int8-scope qkvo --indexer-int8
```

### GLM-5.3-Flash-Channel-INT4-w4a8

```bash
  cd one-click-quant
  python3 examples/glm/quantize_glm5_3_flash_int4_channel.py \
    --input-dir /models/GLM-5.3-Flash \
    --output-dir /models/GLM-5.3-Flash-Channel-INT4-w4a8 \
    --no-mla-to-bf16 --linear-attn-int8 \
    --kda-int8-scope qkvo --indexer-int8

# OR

  cd one-click-quant
  python3 examples/glm/quantize_glm5_3_flash_int4_channel.py \
    --input-dir /models/GLM-5.3-Flash \
    --output-dir /models/GLM-5.3-Flash-Channel-INT4-w4a8 \
    --no-mla-to-bf16 --linear-attn-int8 \
    --kda-int8-scope qkvo --indexer-int8 --mtp-int4
```

### GLM-5.3-Channel-INT4-w4a8

在单机 8 卡量化容器中，从仓库根目录执行。将模型和配套的 576 条校准数据路径改为实际路径。

```bash
cd utils/MoE-Quant
export MODEL_PATH=/llm-models/GLM-5.3-BF16
export DATASET=/data/calibration.jsonl
export PACKED_MODEL_PATH=/quant_models/GLM-5.3-CHANNEL-INT4-w4a8-GPTQ-Banking-HMSE-RD010-MTP-INT4

bash tests/run_glm5_3_w4a8.sh --mtp-int4
```

[量化脚本](../../utils/MoE-Quant/tests/run_glm5_3_w4a8.sh)默认使用 GPTQ + HMSE，完成后模型保存在 `$PACKED_MODEL_PATH`。宿主机可用 [Docker 启动脚本](../../utils/MoE-Quant/tests/run_glm5_3_w4a8_hmse.sh) 执行 `all <BF16目录> <校准文件> <工作目录>`。

### GLM-5.3 / GLM-5.3-Flash 混合精度 GPTQ W4A8

从仓库根目录执行，按模型选择一条命令。

```bash
cd utils/MoE-Quant
bash tests/run_glm5_3_w4a8.sh --legacy-mixed             # GLM-5.3，MTP INT8 RTN
bash tests/run_glm5_3_w4a8.sh --legacy-mixed --mtp-int4  # GLM-5.3，MTP 路由专家 INT4 RTN
bash tests/run_glm5_flash_w4a8.sh                        # GLM-5.3-Flash，MTP INT8 RTN
```

GLM-5.3-Flash 的具体量化范围见 [Flash 启动脚本](../../utils/MoE-Quant/tests/run_glm5_flash_w4a8.sh)。
