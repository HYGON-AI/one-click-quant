# Kimi-K3.1-Pro W4A8 量化

脚本读取 Kimi-K3.1-Pro 原始 MXFP4 权重和[随附的校准样本](calibration/samples.jsonl)，
通过 `preprocess.fused_RTN` 按[量化配方](../../../preprocess/recipes/kimi_k31_pro.yaml)
逐层采集真实激活、搜索缩放系数并打包为 SlimQuant W4A8。

## 使用方法

安装项目依赖、FLA 和 Triton 后，从仓库根目录执行。默认使用 8 张卡，可通过 `--nproc` 调整。
首次运行请指定新的输出目录。

```bash
bash examples/kimi/kimi-k31-pro/run_kimi-k31-pro.sh \
  --model /path/to/Kimi-K3.1-Pro \
  --save-dir /path/to/new-online-pack
```

- 检查前四层时加 `--max-layers 4`，并使用单独的输出目录。四层产物仅供验证。
- 只检查量化计划时加 `--dry-run`，可配合 `--quant-plan-out /path/to/plan.json`。
- 脚本默认启用 `--resume`。中断后用原命令续跑。配置匹配且任务已完成时，脚本会跳过量化。
