### Hy4-preview-Channel-INT4-w4a8

```bash
  cd one-click-quant
  python3 examples/hy4/quantize_hy4_preview_mixed_int4_int8.py \
    --input-dir /models/Hy4-preview \
    --output-dir /models/Hy4-preview-Channel-INT4-w4a8 \
    --int8-mlp --int8-mla --int8-indexer-wq-b --int8-indexer-wk
```

### Hy4-flash-Channel-FP8-w8a8

```bash
  python3 quantize_hy4_flash_fp8_channel.py --input-dir /models/Hy4-flash --output-dir /models/Hy4-flash-channel-fp8
```

### Hy4-flash-Channel-INT4-w4a8

```bash
  python quantize_hy4_flash_mixed_int4_int8.py \
    --input-dir /models/Hy4-flash \
    --output-dir /models/Hy4-flash-Channel-INT4-w4a8 \
    --int8-attn --int8-linear-gate --int8-dense-mlp --int8-shared-experts
```

### Hy4-Channel-FP8-w8a8

```bash
  python3 quantize_hy4_fp8_channel.py \
    --input-dir /models/Hy4 \
    --output-dir /models/Hy4-Channel-FP8-w8a8 \
    --fp8-o-proj --fp8-linear-gate --fp8-dfly

# OR

  python3 quantize_hy4_fp8_channel.py \
    --input-dir /models/Hy4 \
    --output-dir /models/Hy4-Channel-FP8-w8a8 \
    --fp8-o-proj --fp8-linear-gate --fp8-dfly \
    --fp8-mla --fp8-indexer-wq-b --fp8-mlp --fp8-indexer-wk
```

### Hy4-Channel-INT4-w4a8

```bash
  python3 quantize_hy4_mixed_int4_int8.py \
    --input-dir /models/Hy4 \
    --output-dir /models/Hy4-Channel-INT4-w4a8 \
    --int8-mlp --int8-mla --int8-o-proj --int8-dfly \
    --int8-indexer-wq-b  --int8-indexer-wk --int8-linear-gate
```

### Hy4.1-flash-Channel-INT4-w4a8（INT4 + FP8）

从仓库根目录运行。需要两份完整的本地权重，脚本不会联网或覆盖已有目录。

| 参数 | 上游模型 | 用途 |
|---|---|---|
| `--input-dir` | [Tencent-Hunyuan/Hy4.1-flash](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash) | 从 BF16 原始权重重新计算 INT4 和 FP8 |
| `--template-dir` | [Tencent-Hunyuan/Hy4.1-flash-INT4](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash-INT4) | 提供分片布局、张量名、激活配置和未量化张量 |

[量化脚本](quantize_hy41_flash_mixed_int4_fp8.py) 使用 Python、PyTorch（需支持 `torch.float8_e4m3fn`）和 NumPy，在 CPU 上直接运行，无需额外编译或准备校准数据。建议输出盘预留 210 GiB。默认并行处理 3 个分片，可通过 `--workers` 调整并发，通过 `OMP_NUM_THREADS` 控制每个分片的计算线程数。

```bash
python3 examples/hy4/quantize_hy41_flash_mixed_int4_fp8.py \
  --input-dir /models/Hy4.1-flash \
  --template-dir /models/Hy4.1-flash-INT4 \
  --output-dir /models/Hy4.1-flash-Channel-INT4-w4a8 \
  --workers 3
```

首次使用可在命令末尾加 `--check-only`，只检查模型配置、索引、张量形状和分片大小。正式转换时，脚本按行分块读取权重，保留融合专家的三维布局和模板的激活量化策略。

| 权重 | 转换方式 | 每个输出通道的 scale |
|---|---|---|
| 82 组路由专家矩阵和 4 个 DFly logit correction 矩阵 | INT4，在 9 个候选 scale 中选取平方误差最小者 | BF16 |
| 154 个 FP8 矩阵，含 DFly 独立 LM head | FP8 E4M3FN，按行绝对最大值除以 448 | FP32 |

INT4 的有符号值范围为 `[-8, 7]`，每个值加 8 后从低位到高位打包，每 8 个值占一个 INT32。DFly 独立 LM head 的来源是 BF16 主模型的 `lm_head.weight`。零行使用 scale 1。推理端需要支持融合专家和逐通道 INT4/FP8 混合精度。

输出包含模型分片、索引、配置、分词器、上游许可、`per_channel_report.json` 和 `SHA256SUMS`。报告中的相对 L2 误差衡量权重重建质量，模型精度需另行评测。

```bash
# 使用小型合成权重运行测试
python3 examples/hy4/test_hy41_flash_mixed_int4_fp8.py -v

# 在转换完成后校验输出文件
(cd /models/Hy4.1-flash-Channel-INT4-w4a8 && sha256sum -c SHA256SUMS)
```

验证所用的 ModelScope 版本为 BF16 `2ba33760b0b5e2229d2f3fbe54f72138c886ca4f` 和 INT4 `5dbfb53a7901080a094a3ff4716f8fbc78478129`，合计输出 132 个分片、2,213 个张量。
