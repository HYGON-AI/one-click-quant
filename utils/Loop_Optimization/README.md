# Loop_Optimization · 极致 W4A8 混合精度搜索

当用户只说“把这个模型做 W4A8 极致量化”，Agent 以精度达标为前提，选择目标设备、固定负载和已覆盖算子范围内加权耗时最低的已验证配方。W4A8 表示最低候选位宽，允许目标组提升到 W8A8。权重逐输出通道对称量化，激活逐 token 动态 INT8。用户明确指定的保护项和固定格式优先。

[设计方案与 DeepSeek-V4.1 实验复盘](DESIGN.md) · [双阶段流程图](flow.svg) · [候选耗时与验收](comparison.svg)

## 全模型热点与自动扩展

新模型按 [HOTSPOTS.md](HOTSPOTS.md) 接入运行时前向与真实后端。通用入口支持只做采集、按累计耗时探测、自动增加可部署组及复用验收结果。未提供运行时接口的旧规格仍可按固定测量表运行。

## 新模型和专用后端的边界

- 通用入口 `--spec` 负责运行时归因、探测、稳定性复测、评分、求解和验收。新模型优先在任务目录实现适配器。使用 [采集接口](HOTSPOTS.md) 提供真实运行数据，避免沿用其他模型的层数、kernel 特征和计时。
- 需要维护某个模型的打包、服务补丁和图节点规则时，将实现与回归测试一起放在 [quant_adapters](../quant_adapters/README.md)。普通量化流程保持独立。

## 原始权重入口

[DeepSeek-V4.1 从 MXFP4 到逐通道整数专家](../quant_adapters/dsv41/FROM_SOURCE.md) 说明最小请求、可部署格式限定、证据与恢复方法。测量设备可以与最终部署目标不同。原版精度用相同模板重新测量。

部署目标 `target_device` 支持 BW1000、BW1100、BW1300，读取 [目标设备配置](config/target_devices.json)。通用 --spec 在 context.hardware 为这些设备时也自动应用。量化选项只有 INT4、INT8。测量清单的 original 参考组和 fixed_original 项需在 original_dtypes 中按组声明可保留的高精度或整数格式，防止通过 original 回退到 MXFP4。已量化参考应直接填写 4 或 8。

## 执行

在仓库根使用 PyTorch、NumPy 和提供 `scipy.optimize.milp` 的 SciPy。评分、求解与循环均由本目录实现，无需 ModelOpt。服务、权重打包及评测沿用任务的引擎和适配器。

```bash
python3 -m utils.Loop_Optimization --spec "$WORK/loop.json" --out "$WORK/loop"
```

1. **建立参考。** 确认同版本原始教师，固定设备、TP、推理引擎、模板、路由分布与代表性请求。由 Agent 枚举实际模块，按 [权重与精度验收](../../skills/references/04-verify-eval.md) 建立可回退版本。新 MoE 首轮对范围内路由专家验证全 W4A8，缺少精度时用最少必要的 W8 组修复；新模型通过 bootstrap 创建参考，已有 checkpoint 可直接复用。验收参考时要求 HumanEval 相对同版本原版下降不超过 1 个百分点。缺少有效参考时先修复，禁止将待验收产物当作回退点。
2. **发现和测量。** 用 weight_inventory、runtime_inventory 对照张量、真实调用、主模型和草稿共享关系。对未映射、未触发和融合模块按需补测。分别采 prefill、decode，用 TP 后实际形状、路由、布局、融合和动态 A8 整条路径计时。按算子比较当前参考和所有候选位宽，原始精度在参与选择时必须实测。见[实测输入格式](MEASUREMENTS.md)。无法归因的模块在报告列明，绝不把缺测路径当成零耗时。
3. **评分。** 默认用 gradient 评分，可选 aumann_shapley。固定原版和样本，使用同一布局分组，每个融合组只选一次位宽。校准样本、KL 留出样本、HumanEval 数据分开。先用小样本验证映射、数值、观测覆盖和前向可求导性。
4. **全局求解。** 从有实测的候选里一次联合选择多个组。目标为最小化 Σ(业务窗口频率 × 真实调用次数 × 该位宽重复计时的中位数)。评分决定搜索顺序，真实精度由原版对照的全量验收决定。保护项、融合绑定及缺内核处理属于候选域。平均位宽、权重体积和显存均不参与排序或限额。吞吐、TTFT、TPOT 不参与晋级。
5. **构建和迭代。** 从原版打包，核验实际位宽、scale 和内核，记录留出集教师 KL。做长生成及全量 164 题 HumanEval。以原版通过数减候选通过数计算净掉题数，普通参考最多少 1 题，极致候选最多少 3 题（2 个百分点）。首份达标后更新最快已验收权重，继续尝试尚未验证的更快组合。达到当前实测表上剩余候选的耗时下界、无更快候选、无可用组或用完构建次数后，返回最快已验收权重。若没有晋级的候选则返回参考。未覆盖的算子、跨卡重叠和调度不计入估算。
6. **交付。** result.json 记录 checkpoint、配方、参考与候选加权微秒数、覆盖组、固定项和停止原因。state.json 保存尝试顺序及拒绝原因，tasks 保留每轮请求和原始证据。同一规格和目录可恢复。修改模型、负载、后端、校准集或测量证据后使用新目录。保留原始教师与验收权重。

## 两种本地评分

- **aumann_shapley**。以教师到候选的平均逐 token KL 为损伤，令每组输出沿 y + t(Q(y) − y) 插值，各组同时移动。每种可用位宽默认取两个中点，利用 PyTorch 自动求导计算每组路径梯度积分。在同一批数据上测完整路径端点和两组互补掩码 A、B。由 D(A∪B) = D(A) + D(B) − D(A)D(B)/c 最小二乘估计共享 1/c。对弱交互取近似线性极限，约束 c 高于最大的实测端点。将负归因截到零并归一化至端点 KL，用高斯积分与不动点迭代恢复每组 b。该拟合为本仓实现，保留原始归因和端点记录以检查近似误差。大规模模型可调 path_nodes。方法参考 [NVIDIA 的饱和损伤模型](https://nvidia.github.io/Model-Optimizer/announcements/20260928-saturation-aware-autoquantize.html)。
- **gradient**。以真实的标量校准损失（如下一 token 交叉熵）反向传播，在原模型的各目标层累计 Σ[(∂L/∂y)·(Q(y)−y)]²，先逐元素相乘并平方再求和。两个位宽共用一次原始反传。同一个 batch 内的两个量化位宽复用梯度，仍需额外计算各层模拟量化输出。梯度代理分与 KL 单位不同，分别写入 gradient.json 和 aumann_shapley.json。两种方法均不更新源模型参数。

## 搜索与验收

每轮先用 MILP 在允许的位宽组合中求出尚未测过的最低加权耗时及对应配方。已经验证的组合逐一排除。梯度分数和预测 KL 都不能直接换算为 HumanEval 掉点。

1. 默认把参考的敏感度分数作为起点。如果最快配方分数更高，首次尝试两者分数的中点作为临时上限，在限额内选最快组合。
2. 通过后保留该权重并放宽至剩余最快配方的分数。失败后尝试当前最佳与失败候选的分数中点。单次失败只排除该组合，不会永久排除高分组合。
3. 临时上限下找不到更快的组合，或只剩一次机会时，尝试剩余耗时最低的组合。若其耗时已不优于当前最佳，立即结束。有限次数内只声明已验收方案中的最快结果。
4. 显式给出 max_proxy（梯度）或 epsilon（Aumann–Shapley）时，按用户指定的固定上限求解。后者约束预测 KL，0 ≤ ε < c 时等价于 Σb ≤ −log1p(−ε/c)，ε ≥ c 时预测约束不生效。两个字段不能跨方法混用。留出 KL 默认作为诊断证据，只有显式 max_kl 才触发淘汰。三个字段均可省略。

state.json 的 reference_score、history[].search_limit 和 history[].frontier_us 记录参考分数、当轮使用的搜索上限和当轮剩余最低耗时。历史 reviews 与权重需保留。旧固定上限流程的运行目录不跨版本续跑。

## Agent 生成的 loop.json

用户提供模型和量化意图，部署约束与业务负载沿用已确认条件。Agent 负责生成下列规格和任务适配器。未给业务分布时说明所用样本与窗口权重。builds 是可选的实验次数上限，默认 3，和模型体积无关。目标任务省略 objective 即进入 operator_latency。

```json
{
  "teacher_checkpoint": "/models/original",
  "teacher_reviews": "/eval/original/reviews.jsonl",
  "checkpoint": "/models/accepted",
  "adapter": "/work/backend.py",
  "measurements": "/work/measurements.json",
  "context": {
    "teacher": "<原始教师 checkpoint_id>",
    "hardware": "<实际设备名>", "driver": "<驱动版本>", "engine": "<引擎提交与运行参数>",
    "tp": 4, "workload": "<输入请求和形状分布指纹>", "template": "<模板与采样指纹>"
  },
  "method": "gradient",
  "protected_groups": [],
  "budget": {"builds": 3}
}
```

使用 `from utils.Loop_Optimization.search_quant import checkpoint_id` 计算本机 checkpoint 身份；输入权重按不可变目录使用。把校准集指纹和适配器依赖版本纳入规格。新模型可省略 checkpoint，自动采集可省略 measurements。旧规格使用的显式 size、latency、throughput 入口见[兼容说明](LEGACY.md)。

## 适配器契约

Agent 在任务目录为实际模型准备可信 Python 文件。引擎特有的权重读取、融合映射、打包、内核检查和评测由它执行。普通线性模型可按下面模版实现校准，load_model、batches 和 valid_logits 由实际模型提供。valid_logits 应返回有效位置的浮点 logits，排除 padding，拼接分片词表后按 token 对齐。多卡或自定义 MoE 应返回全局可微路径及正确聚合的梯度。已打包的低位权重应先按源模型加载器解码。

```python
from utils.Loop_Optimization.saturation import linear_forward

def calibration(rows, spec, work):
    model = load_model(spec["teacher_checkpoint"]).eval()
    modules = [row["groups"] if row["allowed"] else [] for row in rows]
    return linear_forward(model, modules, valid_logits), batches(spec)

def gradient_calibration(rows, spec, work):
    model = load_model(spec["teacher_checkpoint"]).eval()
    modules = [row["groups"] if row["allowed"] else [] for row in rows]
    return model, modules, batches(spec), scalar_loss
```

calibration 返回 forward(batch, formats, gates) 和批次迭代器。formats 的每项是 4、8 或 "original"，按 rows 顺序传入；gates 是每组一个插值系数，须在同一计算图内使用。梯度模式的 scalar_loss(model,batch) 返回标量张量。普通 Linear 辅助函数模拟对称逐通道 INT4/INT8 与逐 token A8；当真实引擎舍入、分组、融合行为有差异时用与实际打包一致的可微实现。

对可加的子图损失，适配器可提供 gradient_chunks(rows,spec,work)，逐次 yield (全局组下标列表, gradient_calibration 的四元组)。按组累加每批评分与观测次数。记录每批子图、路由覆盖与局部损失定义，局部探针分数只用于排序。需要跨子图反传的损失应保留完整计算图。

另提供 execute(action, request, spec, work)，每个动作独立目录，支持中断重试。通过 search_command_adapter.execute 可复用既有 argv 工具。每轮原始请求、结果、错误记录放在 work 中。若按旧式脚本路径启动，请保留仓库的 skills 与 utils 两个目录及其相对位置。

| 动作 | 返回值和检查 |
|---|---|
| bootstrap | 仅新模型需要。读取 teacher_checkpoint，建立量化参考，返回 checkpoint 的绝对路径。 |
| prepare | 仅未给实测清单时需要。绑定实际 checkpoint_id 及目标设备，返回 measurements 文件的绝对路径。 |
| build | 使用请求中的 assignment、逐模块 config_groups 和原始教师权重重打包；original 保持源格式。返回独立、不可变的 checkpoint 目录。 |
| screen | 按 candidate 路径核验产物和目标卡分发。返回 checkpoint_id（即 candidate_id）、context、从产物核验的 assignment、artifact_ok、dispatch_ok 和同口径 kl（nat/token）。若已执行长生成检查，可返回布尔值 long_generation_ok。检查失败时跳过该候选的全量评测，记录 long_generation_failed 并继续求解。基础设施异常仍须报错，不能伪装成质量不达标。 |
| validate | 按请求 mode 核验参考（standard）与入围权重（extreme）。返回 checkpoint_id、context、dispatch_ok、long_generation_ok 和 reviews（完整 EvalScope HumanEval JSONL 路径）。可复用严格匹配的验收记录。 |

运行回归测试使用 `python3 -m unittest utils.Loop_Optimization.test_operator_loop`。其中微型模型执行真实前向和梯度计算，测试中的算子时间、打包回执和任务分数为固定样例。
