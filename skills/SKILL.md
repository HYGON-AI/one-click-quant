---
name: one-click-quant
description: >-
  one-click-quant 仓库的一键量化使用指南，覆盖量化历史适配判定、Dense/MoE/超大模型链路、
  已适配方案菜单、客户自提评估、未适配推荐、llmc/examples/MoE-Quant 三类路径、
  模型准备、量化执行、preprocess（QuaRot/AWQ/Smooth 可开条件）、scheme 扩展、
  极致量化（Loop_Optimization、Aumann–Shapley、梯度评分、目标卡算子实测）、逐层混合 W4A8/W8A8、目标服务适配、Trace、配方迭代与教师轨迹 KL 快筛、量化覆盖汇总、HumanEval 验收（pass@1 掉点门槛为普通量化 1 个百分点、极致量化 2 个百分点）、精度调优排查。
  当涉及 one-click-quant、新模型、未适配模型、已适配模型、量化方案推荐、客户自定义方案评估、
  模型量化方法推荐、method-model-map、preprocess 是否需要、main.py、llmc、examples、MoE-Quant、
  slimquant、--scheme、--alg、model_free_ptq、preprocess recipe、adapter、quant_templates.yaml、
  pack_quantized、build_mini、model_xray、torch_infer、check_artifact、check_recipe、
  report_quant_coverage、report_humaneval_delta、report_ppl_delta、mixed_precision、PPL/lm_eval、ΔPPL、ΔNLL、auto_quantize、autoquantize_plan、
  effective-bits、ModelOpt、HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES 或精度调优时使用。
---

# one-click-quant

一键量化操作手册。先判「执行 / 扩展 / 知识」，再进对应文档。
参数不清楚时读 `python3 main.py --help`（`--scheme` help 不是全集，见 `03` §1）。
文档索引见 [README.md](README.md)。

## 客户给出模型时

1. **必须先读** [00-new-model-playbook.md](references/00-new-model-playbook.md)
2. 明确目标并取证，查实际执行工程的历史配方。已有配方须匹配源结构、权重格式、目标粒度和层范围。
3. 无适用历史时依 `00` 阶段 D 评分并核对候选。评分时将执行工程传给 `--quant-root`。现有方案不足时，按 Dense / MoE 路径确定参考实现和最小扩展点（`11` / `13`）。
4. 按用户指定或确认的方案执行。需要扩展时，在任务 checkout 主动实现并先做冒烟，再全量生成权重。未适配 >500 GB 按 `00` 的超大规则。


## Agent 执行入口

使用本仓脚本完成流程。用户给了可用服务或容器时直接复用。只有镜像时，按 [01](references/01-env-docker.md) 准备环境，用实际模型和量化加载入口启动服务，再按 [04 §3.1.1](references/04-verify-eval.md#311-服务适配与冒烟) 核对模型身份、TP 和量化分发。模型加载失败时，按该节定位和适配后复跑冒烟。

- 普通量化按约定范围构建，校验产物与实际内核，做长生成检查和相对同版本原版的 EvalScope HumanEval 验收。超线先修复精度。已有同口径达标权重和证据可直接复用。
- **极致量化**。读 [Loop_Optimization](../utils/Loop_Optimization/README.md) 并从执行仓库根调用以下入口。新模型先建立已验收参考，已有权重核对证据后复用。范围内路由专家首轮默认全 W4A8，保护项和用户指定配方优先。后续以实测加权算子耗时最小化为目标，自动选择 W4A8/W8A8。Agent 生成规格、接入目标后端，默认使用本地梯度评分，可选 Aumann–Shapley。普通参考按 1 个百分点验收。动态扩大或收紧搜索范围，允许跨过参考分数，实际 KL 默认只记录。每轮保留已验收的最快权重，直到没有更快组合、达到计时下界或次数用尽。用户无需给平均位宽、权重字节预算或逐层名单。按原始教师核验全量 HumanEval，报告最优已验收权重、负载、计时覆盖及停止原因。

原始 DeepSeek-V4.1 MXFP4 在 B200 TP4 上按 [原版入口](../utils/quant_adapters/dsv41/FROM_SOURCE.md) 生成 request.yaml。用户指定 BW1000、BW1100 或 BW1300 推理时，填写 target_device，保留 device 为实际测量机器，读取 [设备精度配置](../utils/Loop_Optimization/config/target_devices.json)。主模型和草稿专家从逐通道 W4A8 开始，允许 W8A8，禁止 MXFP4 成为部署候选。用户额外禁止 INT8 权重时才指定 --target-policy w4-only。部署机和测量机不同时明确标注尚未实测部署性能。

```bash
python3 -m utils.Loop_Optimization --request "$WORK/request.yaml" --out "$WORK/raw"
```

从同目录的已验收 w4-only 参考继续时，追加 --reference-policy w4-only。汇报时分别给出普通参考、第二阶段提案轮数、真实构建数量及上限、最终交付所属阶段。没有实际构建第二阶段候选时明确说明沿用普通参考。

**新模型的极致量化由 Agent 自主适配。** 先读 [全模型热点与扩展](references/23-checkpoint-search.md#热点采集与复测)。Agent 从加载器、实际前向和目标后端生成本地 adapter 与规格，用户无需提供模块名、内核名或逐层位宽。单进程前向用 profile_workloads，多进程服务可用 profile_traces 核对各 TP rank。新模型对初测有收益的组建议设置 expansion.confirm_rounds 为 5，复测稳定后才构建整模。模型专用后端和回归测试按 [适配器目录](../utils/quant_adapters/README.md) 独立维护。优先按业务权重 × 调用次数 × 单次中位耗时汇总所有权重相关 GEMM、分组 GEMM、BMM 和查表。锁定共享与融合关系，无法归因时补绑定和 trace。对缺后端的热点先做最小适配和真实形状探测。可运行时用通用 --spec 入口开启 auto_expand 并检查 expansion.json。只有已测表达到下界时仍需检查尚未入围的热点。DSV4.1 专用 --request 输出的 hotspots.json 是扩展线索，不能把已支持组覆盖率当成全模型覆盖率。

普通量化沿用原流程。通用极致量化运行命令如下。

```bash
python3 -m utils.Loop_Optimization --spec "$WORK/loop.json" --out "$WORK/loop"
```

## 执行

1. [01-env-docker.md](references/01-env-docker.md) — 环境 / 镜像 / 依赖
2. [02-model-prep.md](references/02-model-prep.md) — 权重取证 / mini / 解包
3. [03-quant-runbook.md](references/03-quant-runbook.md) — scheme / alg
4. [04-verify-eval.md](references/04-verify-eval.md) — 契约 / dtype / 覆盖呈现 / HumanEval
5. [05-precision-debug.md](references/05-precision-debug.md) — 精度排查（工具见 `20`）
6. [06-method-model-map.md](references/06-method-model-map.md) — **模型 → 方法对照 + 匹配度列表**
7. [07-match-score-rubric.md](references/07-match-score-rubric.md) — **匹配度打分规则**（`score_rubric.yaml`）

## 扩展

- preprocess → [10-ext-preprocess.md](references/10-ext-preprocess.md)
- scheme / 模板 → [11-ext-scheme.md](references/11-ext-scheme.md)
- MoE-Quant（含仅路由专家 · 混合 W4A8 术语）→ [13-ext-moe-quant.md](references/13-ext-moe-quant.md)

## 知识

- `--analysis`（事后敏感层诊断）→ [20-analysis.md](references/20-analysis.md)
- **AutoQuantize**（新模型加载与 EP 适配、INT4/INT8 位宽计划）→ [22-auto-quantize.md](references/22-auto-quantize.md)
- 易误读边界 → [experiences.md](references/experiences.md)

## 不负责 / 去向

| 本 skill 负责 | 不负责 |
|---|---|
| 适配判定、方案菜单、新模型选型与量化工程扩展（`00`） | 执行仓库以外的上游框架维护 |
| 可执行命令与 scheme/alg 选择 | 集群调度、HF 账号、模型下载 |
| preprocess / MoE-Quant / scheme 扩展点、任务服务与 Trace | 长期推理服务运维 |
| 产物契约和 HumanEval 验收（相对约定原版基线，普通量化掉点 ≤ 1 个百分点，极致量化掉点 ≤ 2 个百分点，见 `04`） | 「可行方案」≠ 自动精度合格 |
| 量化覆盖汇总（角色表及按需明细，见 `04` §2.1） | 匹配评分阶段的权重覆盖预测 |
| AutoQuantize 计划生成 → `plan_to_scheme.py` → 普通角色方案或极致模式精确模块组（`22`） | 把 plan / Top-10 当已量化产物；跳过 scheme 转换；未注册 EP 却开 `--parallel ep` |
| 三类路径：llmc / examples / MoE-Quant；Dense·MoE·超大链路（`00`/`03`） | SlimQuant；超大走 llmc；Dense 超大强制量化 |

## 硬门禁（不满足即停）

- [ ] `--model` 真实存在且 `config.json` 可解析；用户未给则先问，**不得**编造路径
      - **必须相对路径**：`--alg model_free_ptq`（见 `03` §3）
      - 其它走 `cached_file` 的路径若报 `does not appear to have a file named`：先按 `03` §3 建相对软链
- [ ] 已完成 `00`：**已适配=有量化历史** / 未适配；未适配且 **>500 GB** 已提醒联系管理人员（坚持则按超大规则）
- [ ] 改 preprocess 前：`python3 ./skills/scripts/check_recipe.py <recipe>` 退出码 0
      （`<recipe>` = `preprocess/recipes/` 下本模型文件）；transform 须满足 `10` 可开条件
- [ ] 交付达标量化模型前，`check_artifact.py` 退出码为 0，并逐项校验请求对应的权重粒度、量化范围和保留层（`04` §1–2）。
- [ ] 量化交付必须完成 `04` §3.2，报告 HumanEval 双方通过题数、pass@1 和百分点差值。按本次量化模式的门槛判定。无可比实测结果时状态为待验证。preprocess 浮点中间产物按 `10` 校验。
- [ ] `--lm-eval` 前：`HF_DATASETS_CACHE`（默认 `./datasets`）下有本仓库 `lm_eval` 封装所需离线缓存
      （诊断流程见 `04` §3.3。此为仓库封装限制，非通用评测规范）

## 红线

- 不得跳过 `00` 适配判定（**量化历史**口径）直接开跑或凭模型名猜路径
- 已适配：不得隐瞒历史菜单；自提方案须先评估，不可行不得强制执行
- 未适配 >500 GB：不得跳过「联系管理人员」提醒；Dense 超大禁止未经适配强制套用 llmc
- 量化路径仅 llmc / examples / MoE-Quant；**禁止 SlimQuant**
- 不得为非本模型复用其它模型的 preprocess recipe；不得对不满足 `10` 条件的 transform 在不满足条件时强制启用
- 不得为绕过报错改 `absorb` / `pipeline` / `transform` / `quant_templates` 核心逻辑
- 不得伪造命令输出，或以「应该能跑」代替 exit code / 产物判定 / HumanEval 实测
- 完成产物校验和必做精度评测后，按验收结果记录达标、未达标或待验证
- 不得在失败后换未文档化命令续跑以规避
- 不得混用两套 adapter 注册表（`preprocess/adapters/` ≠ `utils/MoE-Quant/src/models/registry.py`）
- MoE-Quant W4A8：术语与推荐纪律 **只引用** [`13` §3.1](references/13-ext-moe-quant.md)（此处不复述档位名）
- 运行前提见 `01`：`main.py` 量化须 Python ≥3.10；`skills/scripts/score_quant_methods.py` 可在更低版本跑打分（不得与量化执行所用解释器混用或等同）；目录可写；站在仓库根

## 检查清单

- [ ] 已完成 `00` 取证 + 适配结论（历史）+ Dense/MoE/超大分支 + 阶段 D（匹配度列表或历史菜单）
- [ ] 用户已指定或确认具体方案，或明确授权 Agent 代选。涉及不同交付结果的方案取舍已明确。
- [ ] 模型路径和配置有效，具备同版本可比原版基线、EvalScope、HumanEval 题库、目标推理后端和隔离评分环境。先通过冒烟，再全量运行。
- [ ] 产物盘空间充足（约源权重规模）

- [ ] 量化报告已包含 `04` §2.1 的角色级覆盖汇总。按需提供全量明细路径。

## 通过 / 失败

- **达标**。最终产物校验通过，并且 `04` §3.2 的实测 **HumanEval pass@1 掉点满足该模式门槛**。
- **未达标**。实测 HumanEval pass@1 掉点超过该模式门槛，按 `00` F 或 `05` 定位并复测。
- **待验证**。评测条件缺失或执行受阻，记录候选权重和具体阻塞。
- **preprocess 通过**。命令退出码为 0，产出浮点权重且没有量化配置键（`10`）。
- 命令失败时记录命令、退出码和错误摘要，按对应分支处理。


## 快速校验

```bash
python3 ./skills/scripts/check_recipe.py preprocess/recipes/<recipe>   # ls 该目录选真实文件
python3 ./skills/scripts/check_artifact.py <产物目录> --expect-quant-method <期望值>
python3 "$QUANT_SKILL/scripts/report_quant_coverage.py" --src "$SOURCE_MODEL" --artifact "$QUANT_MODEL"
python3 tools/model_xray.py --input_dir <模型目录> --output_dir <输出目录>   # 必须显式 --output_dir
# 极致量化最终候选使用 --mode extreme；普通量化使用默认 standard
python3 "$QUANT_SKILL/scripts/report_humaneval_delta.py" --baseline-reviews "$BASELINE_EVALSCOPE_REVIEWS" --quant-reviews "$QUANT_EVALSCOPE_REVIEWS"
python3 ./skills/scripts/plan_to_scheme.py --plan <autoquantize_plan.json> --out <autoquantize_scheme.json>
python3 ./skills/scripts/score_quant_methods.py --model <HF目录> --quant-root <执行工程> [--target auto|fp8|int8|w4|w4a8]
```
`model_xray` 无非零退出码语义，读其 JSON。`<期望值>` 对照 `04` §1.1（多为 `compressed-tensors`）。AutoQuantize 普通角色方案见 `22` §6，极致模式逐模块精确目标见 §9。
`score_quant_methods`：工程匹配度；改分见 `07`；推荐阶段按 `06` 展示。
`report_quant_coverage` 在产物校验后运行（`04` §2.1），默认按角色汇总和按需导出全量明细。
