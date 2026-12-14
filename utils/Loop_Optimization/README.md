# Loop_Optimization · 极致 W4A8 混合精度量化

给定原始模型、目标设备和代表性负载，搜索满足精度要求、**已测算子加权耗时最低的已验收配方**。适用于从原始模型开始量化，也适用于从已验收的普通量化权重继续优化。

W4A8 表示权重最低可选 INT4，激活按 token 动态量化到 INT8。可部署的算子组可以选择逐输出通道 W4A8 或 W8A8。查表算子可选逐行 INT8，保护组保持指定格式。用户无需逐层指定位宽、模型体积或敏感度预算。

## 1. 运行前准备

| 由谁准备 | 需要的信息 |
|---|---|
| 用户 | 模型路径、量化目标、推理设备和 TP。若有典型输入长度、并发、业务占比或必须保护的模块，一并提供。 |
| Agent | 确认原版教师、模板和评测口径，准备参考权重、代表性请求、目标后端适配器和 `loop.json`。未给出业务分布时，记录采用的负载和权重。 |
| 运行环境 | PyTorch、NumPy、支持 `scipy.optimize.milp` 的 SciPy，以及实际加载、打包和评测所需的引擎与依赖。 |

通用入口为 `--spec`。适配器负责模型加载、运行时采集、量化打包、内核核验和评测。新模型首次接入时，先按 [Agent 接入说明](../../skills/references/23-checkpoint-search.md) 准备并验证适配器。只有原始权重时，由适配器的 `bootstrap` 动作建立参考。

## 2. 两阶段流程

| 阶段 | 主要工作 | HumanEval pass@1 验收 |
|---|---|---|
| 普通量化，精度优先 | 建立可回退的参考权重。MoE 范围内的路由专家默认全 W4A8 起步，精度不足时再对敏感组回退 W8A8。已有参考可复用同口径验收记录。 | 相对原版下降 ≤ 1 个百分点 |
| 极致量化，性能优先 | 从合格参考出发，实测算子、联合求解混合位宽、构建并验证入围配方。每轮保留最快的合格版本。 | 相对原版下降 ≤ 2 个百分点 |

两阶段都与**同一原始教师**比较。按完整 164 题的净通过题数计算，普通量化允许净减少 1 题，极致量化允许净减少 3 题。极致阶段的性能收益与当前最佳方案比较，精度容差不会逐轮累加。

### 极致阶段每轮怎么选配方

1. **发现热点。** 将 checkpoint 权重映射到运行时模块、实际算子和内核。分别采集 prefill、decode 等窗口，按形状、布局和路由分桶。融合调用只计一次。
2. **测量可用位宽。** 在目标卡用 TP 切分后的真实输入比较参考路径和候选路径，计入激活量化、必要的数据变换与后处理。核对实际内核分发，排除缺少支持的选项。开启复测时，仅保留各轮收益都达到要求的选项。
3. **评分与求解。** 默认使用梯度评分估计量化风险。混合整数线性规划（MILP）为每个可部署组选择一个精度，一轮可同时修改多个组。首轮从参考分数出发，允许探索敏感度更高但耗时更低的组合。
4. **筛选与验收。** 仅构建入围的整模配方，检查权重、内核、教师 KL 和长生成。KL 默认只记录，设置 `max_kl` 后才按阈值淘汰。通过快筛的整模候选再做完整 HumanEval，单组探测无需跑全量评测。
5. **更新下一轮。** 达标且更快时更新最佳方案，继续探索。失败时排除该组合，尝试收紧临时敏感度上限。若上限内找不到更快的组合，则重新检查剩余可行配方。

### 性能目标怎么计算

$$
\min_{x_i \in X_i} \sum_{i,p} f_p\, C_{i,p}\, T_{i,p}(x_i)
$$

其中 $i$ 是可共同定宽的算子组，$p$ 是业务窗口或形状桶。$f_p$ 为业务权重，$C_{i,p}$ 为调用次数，$T_{i,p}(x_i)$ 为该精度下单次调用的实测中位耗时。

例如，一个算子每步调用 10 次，每次节省 2 µs，则在权重为 1 的窗口中贡献 20 µs/步。比较不同配方时必须固定负载与计数口径。该指标只覆盖已测组，不能直接换算为端到端吞吐、TTFT 或 TPOT。

## 3. 配置和运行

下面是从已有参考自动发现热点的 `loop.json` 示例。路径、教师标识、设备和负载字段要替换为本次任务的实际值。教师标识由 `utils.Loop_Optimization.search_quant.checkpoint_id` 对原始权重目录计算。

```json
{
  "teacher_checkpoint": "/models/original",
  "teacher_reviews": "/eval/original/reviews.jsonl",
  "checkpoint": "/models/accepted",
  "adapter": "/work/backend.py",
  "context": {
    "teacher": "<原始权重的 checkpoint_id>",
    "hardware": "<实际测量设备>",
    "driver": "<驱动版本>",
    "engine": "<引擎版本与启动参数>",
    "tp": 4,
    "workload": "<代表性请求与负载指纹>",
    "template": "<对话模板与采样指纹>"
  },
  "objective": "operator_latency",
  "method": "gradient",
  "auto_expand": true,
  "expansion": {"confirm_rounds": 5},
  "budget": {"builds": 3}
}
```

| 场景 | 配置方法 |
|---|---|
| 从原始模型开始 | 省略 `checkpoint`，保留原始教师与评测记录，适配器须实现 `bootstrap`。 |
| 自动发现新组 | 设置 `auto_expand: true`，适配器实现 `profile_workloads` 或 `profile_traces`。示例对初测有收益的新组追加 5 轮复测，默认不追加。 |
| 已有实测表 | 通过 `measurements` 指定[计时清单](../../skills/references/23-checkpoint-search.md#实测清单)。仅搜索表内候选时设置 `auto_expand: false`。固定表模式也可选 `aumann_shapley` 评分。 |
| 限制搜索成本 | `budget.builds` 默认最多构建 3 个整模候选。`budget.probes` 单独限制探测组数。求解和微测不消耗整模构建次数。 |
| 限制部署格式 | `target_device` 可指定 BW1000、BW1100、BW1300，[设备策略](config/target_devices.json) 将低精度选项限制为 INT4、INT8。`context.hardware` 始终填写实际测量设备。 |

从仓库根目录运行。将 `WORK` 指向已准备好配置与适配器的任务目录，输出目录应位于教师和参考权重目录之外。

```bash
export WORK=/work

# 可选。已有参考权重时，先独立检查热点归因，inspect 目录须为新目录
python3 -m utils.Loop_Optimization.hotspots --spec "$WORK/loop.json" --out "$WORK/inspect"

# 完整搜索
python3 -m utils.Loop_Optimization --spec "$WORK/loop.json" --out "$WORK/loop"
```

## 4. 查看结果与恢复

先看 `$WORK/loop/result.json`。用 `checkpoint` 定位入选权重，用 `review` 核对精度，用 `reference_weighted_us` 和 `weighted_us` 比较参考与入选方案。若 `recipe` 为 `null`，本次返回参考权重。

| `reason` | 停止原因 |
|---|---|
| `fastest_accepted` | 当前候选空间内预计最快的配方已通过验收。 |
| `no_faster_recipe` | 剩余配方的预计耗时都不低于当前最佳方案。 |
| `no_more_feasible_recipes` | 现有约束下没有未试过的可行组合。 |
| `no_supported_groups` | 本轮没有可进入求解的候选组，需检查采集覆盖和后端支持。 |
| `build_budget_exhausted` | 已达到整模构建次数上限，仍可能存在未验证的组合。 |

`state.json` 保存每轮配方、敏感度上限、KL 和验收结论。自动扩展时，`hotspots.json` 记录热点与未归因调用，`expansion.json` 记录入围、排除和待补测的组。排查具体任务时查看 `tasks/` 下的请求、回执和错误记录。

中断后保持权重、规格、适配器及评测记录不变，使用同一命令和输出目录续跑。更换模型、负载、后端或测量证据时，使用新的输出目录。
