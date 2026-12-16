# Qwen4-35B-A3B 量化示例

脚本目录：本目录。路径一律通过命令行传入，无集群默认路径。在**仓库根目录**执行。

公共 fused_RTN 流程与适配边界见 [fused_RTN 代码结构](../../../preprocess/fused_RTN/README.md)。
MoE-Quant GPTQ 总说明见 [MoE-Quant README](../../../utils/MoE-Quant/README.md)。

## 脚本一览

| 脚本 | 方法 | 权重数值 | 打包格式 | 适用场景 |
|---|---|---|---|---|
| `run-qwen4-35b-a3b-moe-quant-w4a8-compressed-tensors.sh` | MoE-Quant GPTQ + pack | 专家 INT4；q/k/v、shared_expert、linear_attn qkv/z INT8；MTP 专家 INT4 RTN；PLE/ngram BF16 | compressed-tensors（`pack-quantized` / `int-quantized`） | **推荐主推**：可复现 GPTQ W4A8 |
| `run-qwen4-35b-a3b-moe-quant-w4a8-slimquant.sh` | MoE-Quant GPTQ + SlimQuant pack | 同上；可选 `--ple-mtp-w8a8` 把 PLE/ngram 与 MTP 打成 INT8 RTN | slimquant_w4a8（`mixed_precision`） | 需要 SlimQuant 落盘或复用 GPTQ 中间结果 |
| `run-qwen4-35b-a3b-fused-rtn-w8a8-slimquant.sh` | fused_RTN | 选中模块全 INT8（含 PLE/MTP；先 Flex/Smooth） | slimquant_w8a8 | 一键 W8A8 SlimQuant |
| `run-qwen4-35b-a3b-fused-rtn-w8a8-compressed-tensors.sh` | fused_RTN | 选中模块全 INT8（含 PLE/MTP；先 Flex/Smooth） | compressed-tensors `int-quantized` | **一键 W8A8 CT** |
| `run-qwen4-35b-a3b-fused-rtn-w8a8-fp8-compressed-tensors.sh` | fused_RTN | 选中模块 FP8 E4M3（含 PLE/MTP；**无** Flex/Smooth） | compressed-tensors `float-quantized` | 一键 W8A8 FP8 CT |

激活声明：上述 W\*A8 入口均为 dynamic per-token INT8（FP8 权重脚本为 dynamic FP8 激活声明）。  
默认选中范围：主网+MTP 的 `mlp.experts`、`self_attn.{q,k,v}_proj`、`mlp.shared_expert.{gate,up,down}_proj`、`linear_attn.{in_proj_qkv,in_proj_z}`、layer1 `ngram_embedding.shard_*`，以及 PLE `key/value_proj`、`mtp.fc_*`、MTP `o_proj`；主网 `o_proj` / router / HC / embed / lm_head / visual 等保持 BF16。

## 使用规则

### 通用
- 设备：`HIP_VISIBLE_DEVICES` 或 `CUDA_VISIBLE_DEVICES`。
- 多机（fused_RTN）：`NNODES` / `NODE_RANK` / `MASTER_ADDR` / `MASTER_PORT`。
- 未知参数或 `--` 之后的参数会转发给底层 Python（fused_RTN 或 pack 脚本）。

### fused_RTN 三个脚本
- **必填**：`--model`、`--save-dir`。
- **W8 INT8 默认 recipe**：`preprocess/recipes/qwen4_35b_a3b.yaml`  
  （Flex AWQ + Flex Smooth；Qwen4-MoE adapter **默认**量化 PLE key/value + MTP fc/o_proj，约 **431** 个模块）。
- **FP8 默认 recipe**：`preprocess/recipes/qwen4_35b_a3b_fp8.yaml`  
  （`transforms: []`，纯 FP8 RTN；Flex 尚无 FP8 假量化网格，故关闭 preprocess）。
- 非空 `--save-dir`：底层默认拒绝覆盖。确认可清空时传入 `--overwrite-save-dir`（会经 EXTRA 转发给 `preprocess.fused_RTN`）。
- 其它常用：`--nproc`、`--recipe`、`--ep-layout`、`--layer-budget-gb`、`--max-shard-size-mb`、`--ignore`。
- dry-run 示例：命令末尾加 `-- --dry-run`。

```bash
# 默认：Flex + Smooth + PLE/MTP → compressed-tensors W8A8 INT8
bash examples/qwen/Qwen4-35B-A3B/run-qwen4-35b-a3b-fused-rtn-w8a8-compressed-tensors.sh \
  --model /path/to/Qwen4-35B-A3B \
  --save-dir /path/to/out-w8a8-ct \
  --nproc 4

# FP8：纯 RTN（无 Flex/Smooth）→ compressed-tensors float-quantized
bash examples/qwen/Qwen4-35B-A3B/run-qwen4-35b-a3b-fused-rtn-w8a8-fp8-compressed-tensors.sh \
  --model /path/to/Qwen4-35B-A3B \
  --save-dir /path/to/out-w8a8-fp8-ct \
  --nproc 4
```

### MoE-Quant 两个脚本
- **必填**：`--model`、`--save-dir`（GPTQ 中间目录）、`--packed-dir`（最终包）。
- `--save-dir` 与 `--packed-dir` 必须是**不同**目录，且不能互相包含。
- 正式跑 GPTQ+pack 时，两个输出目录须为**新目录或空目录**。
- `--pack-only`：跳过 GPTQ，复用已有中间结果（需含 `metadata.pt` 与各投影的 `quantized_weight.pt`）。
- SlimQuant 脚本额外支持：`--ple-mtp-w8a8`、`--dry-run`、`--verify-gptq`、`--log-dir`。
- CT 脚本固定 pack 时带 `--mtp-int4`。

```bash
# 推荐：GPTQ → compressed-tensors
bash examples/qwen/Qwen4-35B-A3B/run-qwen4-35b-a3b-moe-quant-w4a8-compressed-tensors.sh \
  --model /path/to/Qwen4-35B-A3B \
  --save-dir /path/to/intermediate-gptq \
  --packed-dir /path/to/Qwen4-35B-A3B-w4a8-GPTQ-compressed-tensors

# 从原始 BF16 重新量化：GPTQ → SlimQuant（中间目录与最终包均须为空）
bash examples/qwen/Qwen4-35B-A3B/run-qwen4-35b-a3b-moe-quant-w4a8-slimquant.sh \
  --model /path/to/Qwen4-35B-A3B \
  --save-dir /path/to/new-gptq-intermediate \
  --packed-dir /path/to/Qwen4-35B-A3B-w4a8-GPTQ-slimquant \
  --nproc 4 --dataset open-platypus \
  --num-calibration-samples 512 --max-sequence-length 4096

# 仅打包已有 GPTQ 中间结果（跳过校准）
bash examples/qwen/Qwen4-35B-A3B/run-qwen4-35b-a3b-moe-quant-w4a8-slimquant.sh \
  --pack-only \
  --model /path/to/Qwen4-35B-A3B \
  --save-dir /path/to/intermediate-gptq \
  --packed-dir /path/to/w4a8-slimquant
```

## 方案对比与 recipe

| 方案 | 主网专家 | MTP 专家 | PLE key/value | ngram | MTP fc / o_proj |
|---|---|---|---|---|---|
| GPTQ W4A8 CT | INT4 GPTQ | INT4 RTN | BF16 | BF16 | BF16 |
| GPTQ W4A8 SlimQuant + `--ple-mtp-w8a8` | INT4 GPTQ | INT8 RTN | INT8 | INT8 | INT8 |
| fused_RTN + **`qwen4_35b_a3b.yaml`**（W8 INT8） | INT8（先 Flex/Smooth） | INT8 | INT8 | INT8 | INT8 |
| fused_RTN + **`qwen4_35b_a3b_fp8.yaml`**（FP8） | FP8 E4M3（纯 RTN） | FP8 | FP8 | FP8 | FP8 |

### recipe 文件

| 文件 | 角色 | transforms | PLE/MTP |
|---|---|---|---|
| **`qwen4_35b_a3b.yaml`** | W8 INT8 slimquant / CT 默认 | `flex_awq_ssz` + `flex_smooth_quant` | 是（≈431；adapter 默认） |
| **`qwen4_35b_a3b_fp8.yaml`** | FP8 CT 默认（关闭 Flex/Smooth） | `[]` | 是（≈431；adapter 默认） |

Qwen4-MoE 的 PLE/MTP 扩展由 checkpoint adapter 默认开启（Flash-Next / `qwen4_exp` 仍保持 Mixed-w4a8 的 BF16 忽略集）。若要回退那 5 个模块为 BF16，用 `--ignore`。QuaRot 对 Qwen4 HC 不可用，默认不启用。
