# one-click-quant

基于 llmcompressor、MoE-Quant 及模型专用转换脚本的一键量化工程，覆盖通用模型量化、单机大权重 MoE GPTQ、量化预处理、量化精度调优和模型适配。

## llmcompressor 一键量化

通过 `main.py` 执行通用量化、定制 scheme、数据集校准和 PPL 评估。

- [llmcompressor 使用说明](docs/llmcompressor.md)

快速查看命令参数：

```bash
python3 main.py --help
```

## MoE-Quant GPTQ 量化

MoE-Quant 面向单机大权重模型，支持逐层 GPTQ、专家并行以及 W4A16/W4A8 输出。

- [MoE-Quant 使用说明](utils/MoE-Quant/README.md)

## 量化预处理

预处理先生成仍为 BF16/FP16 的模型目录，再交给下游量化流程。当前支持 QuaRot、Flex Smooth 和 AWQ-SSZ 等变换，并通过 adapter 与 recipe 适配模型结构。

- [预处理模块说明](docs/preprocess.md)
- [预处理理论基础](docs/preprocess-theory.md)

## 量化精度调优

通过自动位宽分析和教师模型 KL 对比，筛选量化方案并定位精度损失来源。

- [AutoQuantize](utils/auto_quantize/README.md)：生成混合 INT4/INT8 位宽计划
- [KL 计算与快筛说明](skills/references/04-verify-eval.md#34-固定轨迹的-kl-快筛)：使用固定轨迹比较教师模型和候选模型
- [KL 计算脚本](utils/Loop_Optimization/score_trace_kl.py)

## 模型量化 Skills

Skills 提供从环境准备、模型取证、方法选择、量化执行到产物验收的操作手册和辅助脚本。

- [Skills 导航](skills/README.md)
- [Skills 主手册](skills/SKILL.md)

## examples

模型专用量化脚本和运行示例位于 `examples/`，各模型目录的 README 说明具体命令和输入输出约定。

- [DeepSeek](examples/deepseek/README.md)
- [GLM](examples/glm/README.md)
- [Hy4](examples/hy4/README.md)
- [Kimi](examples/kimi/README.md)
- [MiMo](examples/mimo/README.md)
- [MiniMax](examples/minimax/README.md)
- [Qwen](examples/qwen/README.md)
- [Step](examples/step/README.md)

## 许可证与第三方组件

本项目采用 **Apache License 2.0** 发布，完整许可证文本见 [LICENSE.txt](LICENSE.txt)。

第三方源码、第三方组件与数据资产的来源、固定版本、Copyright 和许可证信息，统一登记在 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

`examples/kimi/kimi-k3/modeling/modeling_kimi_k3.py` 与 `examples/kimi/kimi-k3/modeling/modeling_kimi_linear.py` 使用 **Kimi K3 License**，不适用本仓库的 Apache-2.0 授权。许可证全文见 [LICENSES/Kimi-K3-License.txt](LICENSES/Kimi-K3-License.txt)，适用范围和来源登记见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
