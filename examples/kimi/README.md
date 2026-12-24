# Kimi 量化示例

| 模型 | 量化方式 | 入口 |
| --- | --- | --- |
| [Kimi-K3](kimi-k3/README.md) | 将 MXFP4 权重转换为 INT4，配置 W4A8 推理 | [kimi_k3_mxfp4_to_int4.py](kimi-k3/kimi_k3_mxfp4_to_int4.py) |
| [Kimi-K3.1-Pro](kimi-k31-pro/README.md) | 使用真实激活在线校准并打包为 SlimQuant W4A8 | [run_kimi-k31-pro.sh](kimi-k31-pro/run_kimi-k31-pro.sh) |

各模型的说明文档均以仓库根目录为命令的执行目录。
