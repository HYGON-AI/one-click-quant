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

[量化脚本](quantize_hy41_flash_mixed_int4_fp8.py) **只需 [Tencent-Hunyuan/Hy4.1-flash](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash) 的 BF16 目录**，无需下载官方 INT4 模型。脚本使用 Python、PyTorch（支持 `torch.float8_e4m3fn`）和 NumPy 在 CPU 上离线运行，无需编译或校准数据。建议为输出预留 210 GiB。

从仓库根目录执行。可先加 `--check-only` 检查输入配置、分片索引和张量布局。输出目录须为尚不存在的新目录。默认并行处理 3 个分片，单个分片的计算线程数可用 `OMP_NUM_THREADS` 设置。

```bash
python3 examples/hy4/quantize_hy41_flash_mixed_int4_fp8.py \
  --input-dir /models/Hy4.1-flash \
  --output-dir /models/Hy4.1-flash-Channel-INT4-w4a8 \
  --workers 3
```

#### 与官方 INT4 的区别

[Tencent-Hunyuan/Hy4.1-flash-INT4](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash-INT4) 使用分组 INT4 和分块 FP8。本脚本保留各模块的位宽与激活量化策略，直接用原始 BF16 权重重新计算每个输出通道的 scale。

| 权重 | 官方 INT4 模型 | 本脚本输出 |
|---|---|---|
| INT4 | 每 128 个输入元素共享一个 BF16 scale | 每个输出通道一个 BF16 scale |
| FP8 E4M3FN | 每个 128 × 128 块一个 BF16 scale | 每个输出通道一个 FP32 scale |

INT4 每行比较 9 个候选 scale，选择重建平方误差最小者。量化值范围为 `[-8, 7]`，加 8 后从低位到高位打包，每 8 个值占一个 INT32。FP8 的 scale 为该行绝对最大值除以 448。全零行使用 scale 1。融合专家保留三维布局，例如 `gate_up_proj_scale` 的形状从 `[512, 3072, 12]` 变为 `[512, 3072, 1]`。

#### 各层量化格式

层号从 0 开始。下表中的 INT4 和 FP8 权重均为静态逐通道量化，激活列为写入 `config.json` 的动态量化策略。

| 层或模块 | 权重名称 | 权重格式 | 激活量化 |
|---|---|---|---|
| 主干第 0 层 | 注意力投影、Dense MLP | BF16 | 无 |
| 主干第 1–41 层 | `self_attn.{linear_gate,o_proj,q_b_proj}` | FP8，123 个矩阵 | FP8，每 128 个元素一组 |
| 主干第 1–41 层 | `mlp.experts.{gate_up_proj,down_proj}` | INT4，82 个融合专家张量 | FP8，逐 token |
| 主干第 1–41 层 | 共享专家、路由器权重、`routed_expert_{up,down}_proj` | BF16 | 无 |
| 主干第 0–41 层、DFly 第 0–4 层 | `self_attn.{q_a_proj,kv_a_proj_with_mqa,kv_b_proj}` | BF16 | 无 |
| DFly 第 0–4 层 | `self_attn.{linear_gate,o_proj,q_b_proj}`、`mlp.{gate_proj,up_proj,down_proj}` | FP8，30 个矩阵 | FP8，逐张量 |
| DFly 独立输出头 | `model.dfly_layers.lm_head` | FP8，1 个矩阵 | FP8，每 128 个元素一组 |
| DFly Logit Correction | `{gate_proj,up_proj,down_proj,out_proj}` | INT4，4 个矩阵 | FP8，逐 token |
| 其他模块 | 主模型 `lm_head`、Embedding、ViT、Engram、Indexer、归一化及偏置等 | 保留原始 BF16、FP32 或 INT32 类型 | 无新增量化 |

脚本沿用 BF16 分片归属，从主模型 `lm_head.weight` 生成独立的 DFly FP8 输出头，保留原始 BF16 主输出头。4 个 Logit Correction 矩阵的 `weight_shape` 根据原始二维形状生成。推理端需支持上述混合精度和融合专家布局。

#### 精度验证

| 数据集 | 指标 | 上游参考（H200） | 逐通道 INT4 + FP8（BW1100） | 差值（百分点） |
|---|---|---:|---:|---:|
| GSM8K | Accuracy | 96.82% | 96.82%（1277/1319） | 0.00 |
| HumanEval | Pass@1 | 96.95% | 98.78%（162/164） | +1.83 |
| MATH-500 | Accuracy | 98.20% | 99.00%（495/500） | +0.80 |
| GPQA Diamond | Accuracy | 93.43% | 92.42%（183/198） | −1.01 |

以上为此前同一量化方案的模型评测结果，使用 vLLM 0.33.0 和 EvalScope 1.16.0。前三项采用 4 卡 TP4。GPQA Diamond 使用 8 卡 DP8/EP8 和 DFly5 标准验收，推理时路由专家激活使用 INT8。MATH-500 和 GPQA Diamond 分别按题号合并了 39 题和 4 题的复测结果。两平台的完整评测条件不完全可比，差值仅供参考。

#### 输出校验

验证所用 BF16 版本为 `2ba33760b0b5e2229d2f3fbe54f72138c886ca4f`。共输出 132 个分片、2,213 个张量，其中 240 个量化权重、240 个 scale、4 个形状张量、1,729 个原样保留的张量。输出目录包含配置、分词器、许可证、`per_channel_report.json` 和 `SHA256SUMS`。报告中的相对 L2 误差衡量权重重建质量。

```bash
python3 examples/hy4/test_hy41_flash_mixed_int4_fp8.py -v
(cd /models/Hy4.1-flash-Channel-INT4-w4a8 && sha256sum -c SHA256SUMS)
```
