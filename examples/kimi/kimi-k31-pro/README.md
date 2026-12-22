# Kimi-K3.1-Pro W4A8 量化

本示例沿用 `1218-01` 的在线校准设置。输入是 Kimi-K3.1-Pro 原始 MXFP4 权重。
脚本使用 [在线配方](../../../preprocess/recipes/kimi_k31_pro_online.yaml) 运行
`preprocess.fused_RTN`，在各层依次采集真实激活、搜索缩放系数、重放量化输出并打包。
默认运行 93 层，关闭 QuaRot，按专家分配到 8 张卡。

## 使用方法

在安装好项目依赖、FLA 和 Triton 的环境中，从仓库根目录执行。
参考环境使用 8 张 BW1100、PyTorch 2.11.0、Transformers 5.17.0 和 fla-core 0.6.0。
设备可见性沿用当前环境。首次量化使用新的输出目录。

```bash
bash examples/kimi/kimi-k31-pro/run_kimi-k31-pro.sh \
  --model /path/to/Kimi-K3.1-Pro \
  --save-dir /path/to/new-online-pack
```

- 检查前四层时加 `--max-layers 4`，并使用单独的输出目录。四层产物仅供验证。
- 只检查量化计划时加 `--dry-run`，可配合 `--quant-plan-out /path/to/plan.json`。
- 脚本已启用 `--resume`。中断后用原命令继续。已完成的目录会跳过计算。
  旧版 SSZ 的停止条件和当前版本不同，请勿用旧断点复现。
- 可通过 `--nproc`、`--calib-data` 和 `--calib-model-code` 自定义进程数、样本或模型代码。
  改动这些参数可能影响结果。

[校准样本](calibration/samples.jsonl) 已按原模型分词，包含 32 条 `input_ids`，
每条 1,024 个 token。每个模块最多保留 1,024 个 token 用于搜索，阶段采样预算为 2 GiB。
少量未命中专家可按配方使用权重代理。整阶段未命中真实激活将报错。

[建模代码](modeling/) 沿用参考任务使用的两个 Python 文件，保留原始版权声明及
[模型许可证](modeling/LICENSE)。脚本从原模型读取 `configuration_kimi_k3.py`，
在临时目录中组装本地 Transformers 模块，退出时清理。无需另一份量化权重。
只使用可信的本地模型代码。

## 核对量化结果

| 核对项 | 93 层参考值 |
| --- | --- |
| 路由专家权重 | 247,296 个 W4 SSZ 模块，最多 10 次迭代 |
| 其他量化投影 | 766 个 W8 RTN 模块 |
| 激活及存储 | 动态 A8，BF16 舍入 scale，SlimQuant 格式 |
| AWQ | 82,432 个不同目标，使用全量激活的绝对值均值 |
| SmoothQuant | 326 个不同目标，使用绝对值最大值 |
| 配方指纹 | `f4a0b6dc486f863b33934855983688cc51fb3b25a3aa4a7fca25a283fa29cf05` |
| 量化计划指纹 | `ab2966805894fa6696baccdb930ac08a71ff404bb6ccae867084212d5b2a553f` |
| 分词结果指纹 | `65187414b44b672e5e272ad88e5b8066524e60a3cd41b2669c3161f802443d85` |

在输出目录的 `.fused_rtn.json` 中查看 `identity.recipe`、`identity.plan` 和
`identity.online_calibration.tokenized_sha256`。检查 `preprocess_quality.json` 时，
同一 SmoothQuant 模块会在不同 rank 上重复记录，按模块名去重后再统计。
`calibration_quality.json` 包含逐层重放误差。验证逐元素一致性时还应按
`model.safetensors.index.json` 中的张量名比较权重及对应的 `weight_scale`。
