# 极致量化接入说明

从仓库根运行 [Loop_Optimization](../../utils/Loop_Optimization/README.md)。使用 PyTorch、NumPy 和支持 `scipy.optimize.milp` 的 SciPy。普通量化与极致量化均按[原版精度与产物验收](04-verify-eval.md)核对结果。

1. 新模型先建立普通参考。范围内路由专家从逐通道 W4A8 开始，精度不达标时再按敏感度回退。已有权重先核实教师、模板、加载后端和同口径验收记录。
2. 在[热点采集与复测](#热点采集与复测)中实测候选。固定表模式按[实测清单](#实测清单)准备数据。测量机与部署设备不同，须说明目标卡性能待验证。BW1000、BW1100、BW1300 按[设备配置](../../utils/Loop_Optimization/config/target_devices.json)限定低精度为 INT4 和 INT8。
3. 每个可部署组选择一个精度。MILP 最小化各组在各窗口的业务权重 × 调用次数 × 单次中位耗时之和，融合调用只计一次。动态敏感度预算允许超过普通参考分数。只有入围整模候选需要完整 HumanEval 验收。
4. 复用同一规格和输出目录可续跑。换模型、采集口径或后端时另建目录。遇到基础设施故障先修复，不能记为精度损失。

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

使用 `from utils.Loop_Optimization.search_quant import checkpoint_id` 计算本机 checkpoint 身份；输入权重按不可变目录使用。把校准集指纹和适配器依赖版本纳入规格。新模型可省略 checkpoint，自动采集可省略 measurements。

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
| prepare | 仅关闭自动扩展且未给实测清单时需要。绑定实际 checkpoint_id 及目标设备，返回 measurements 文件的绝对路径。 |
| build | 使用请求中的 assignment、逐模块 config_groups 和原始教师权重重打包；original 保持源格式。返回独立、不可变的 checkpoint 目录。 |
| screen | 按 candidate 路径核验产物和目标卡分发。返回 checkpoint_id（即 candidate_id）、context、从产物核验的 assignment、artifact_ok、dispatch_ok 和同口径 kl（nat/token）。若已执行长生成检查，可返回布尔值 long_generation_ok。检查失败时跳过该候选的全量评测，记录 long_generation_failed 并继续求解。基础设施异常仍须报错，不能伪装成质量不达标。 |
| validate | 按请求 mode 核验参考（standard）与入围权重（extreme）。返回 checkpoint_id、context、dispatch_ok、long_generation_ok 和 reviews（完整 EvalScope HumanEval JSONL 路径）。可复用严格匹配的验收记录。 |

## 热点采集与复测

### Agent 如何接入新模型

1. 从已有加载器取得参考权重的实际模型和代表性输入。检查 TP 分片、融合与别名。复用原有 bootstrap、build、screen、validate 和梯度校准接口。用户无需提供模块列表。新模型没有适配器时，由 Agent 在任务目录撰写并验证，不要改造普通量化流程。
2. 在本地受信适配器中实现 profile_workloads。多进程服务也可改用下文的 profile_traces。为每个实际业务窗口生成一个字典，包含 name、weight、model 和无参数的 run。先完成预热，model 设为 eval。可填 impact 为 main 或 draft。TP 下传入一个代表性 rank 的模型和真实切分后的输入，避免把多个 rank 当成重复业务。多卡差异需在后端单独核验。
3. 先运行一次独立采集。这个命令只需要规格里的 checkpoint 和 adapter 以及适配器自己的加载参数。输出目录须为新目录。检查真实调用、形状、归因失败及未触发分支。
4. 为已支持算子注册 operator_paths 或实现 probe_operator。Agent 应从目标引擎找打包、加载与分发实现，优先复用同类层的后端。缺失时先适配一个真实形状，验证加载、数值与内核，再扩展到全部形状。禁止用估算或空壳实现代替设备测量。
5. 在通用规格设置 auto_expand 为 true，使用完整的验收、梯度、任务上下文和评测记录。已实现 profile_workloads 或 profile_traces 的适配器默认开启。可同时提供 measurements 作为已覆盖组，未提供时完全从运行时发现。旧版固定表适配器保留原行为。自动扩展使用梯度校准。
6. 读取结果和待办。对高耗时未映射组检查模型调用栈及参数重排，为后端补 bindings 或 kinds，增加缺失负载。对可实现的缺失内核补适配，换新输出目录重跑。保护组、缺失内核和没有耗时证据的组不作为加速收益。按用户预算统计累计构建次数。

```bash
python3 -m utils.Loop_Optimization.hotspots --spec "$WORK/loop.json" --out "$WORK/inspect"
python3 -m utils.Loop_Optimization --spec "$WORK/loop.json" --out "$WORK/loop"
```

### 采集与归因

以下是适配器接口示意。load_rank 和 representative_inputs 由 Agent 使用当前模型的真实代码实现。业务权重取实际负载频率。用户没有业务分布时采用一个明确标注的代表性窗口并设权重为 1。

```python
def profile_workloads(checkpoint, spec):
    model = load_rank(checkpoint, spec).eval()
    for name, weight, batch in representative_inputs(spec):
        def run(batch=batch):
            return model(**batch)
        run()
        yield dict(name=name, weight=weight, model=model, run=run)
```

按参数名、唯一且形状匹配的前后缀或加载器提供的 bindings 连接 checkpoint 与运行参数。bindings 是从运行时参数名到物理键列表的字典。按设备与 storage 地址关联权重的实际消费者，记录模块调用栈位置、ATen 算子、输入形状和 stride，按 profiler 关联的设备事件取 kernel。kinds 可将自定义 dispatcher 算子名映射到 gemm、grouped_gemm、bmm 或 lookup。动态 QK/PV、无法确定归属的多权重调用、缺少时序证据的调用不会自动晋级。对于跨组融合的调用，应由后端合并为单个物理 bundle 并提供原有 measurements 证据。

按窗口和物理形状分别统计。对组 i 的所有桶累加 weight × calls × median_us。热点排序采用参考前向实际计时。多 kernel 调用按一次算子调用收集各 kernel 耗时之和，不把 kernel 个数重复乘进调用次数。设备侧不使用 CPU 发射耗时补缺。基于 eager 的前向仅适用于实际经过 dispatcher 的路径。图回放、编译融合、自定义通信或离线权重换址需要独立的加载与图节点证据。

### 服务进程和多卡 trace

同一进程先做纯 CPU profiling 可能导致后续 CUDA 采集为空。请在独立 GPU 进程启动设备采集，并检查设备事件。服务在独立 worker 运行时，可由适配器实现 `profile_traces(checkpoint, spec)`。若两个采集接口都存在，优先用这个接口。适配器负责确认模型身份、采集窗口和加载器行为。工具按实际标注与发射关系关联内核，无需预先列出模型层名。

同步加载器在遍历原始键时立即调用参数的 `weight_loader`，可用以下方式收集映射。退出上下文时恢复参数回调。异步、预读或重排加载必须使用后端自己的映射证据。

```python
from utils.Loop_Optimization.runtime_trace import loader_bindings

with loader_bindings(model) as (stream, links):
    model.load_weights(stream(weights))
bindings = {name: sorted(keys) for name, keys in links.items()}
```

对实际调用使用 `torch.profiler.record_function("OCQ/" + tag)`。每个 tag 应唯一标识模块、操作、输入形状与布局。每个窗口返回下列结构，rank 为整数。示例中的 load_worker_metadata 由适配器实现，从上述绑定和运行记录生成每个 tag 的元数据。

```python
def profile_traces(checkpoint, spec):
    ranks = {}
    for rank in range(spec["context"]["tp"]):
        path, metadata = load_worker_metadata(checkpoint, spec, rank)
        ranks[rank] = {"trace": path, "bindings": metadata}
    yield {"name": "decode", "weight": 1.0, "impact": "main", "ranks": ranks}
```

- trace 接受 Chrome trace JSON 或 gzip 文件，单个 rank 一个文件。bindings 按 tag 索引，每条提供 keys、module、operator、kind、shapes、strides、device。keys 对应 checkpoint 物理键。没有参数时传空列表。kind 取 gemm、grouped_gemm、bmm 或 lookup。缺少证据的融合组仍须补测。
- 从同一进程、线程的最内层标注找到 runtime 或 driver 发射，再由 correlation 关联 GPU 内核。多个内核只计一次调用。缺少计时不补零。无法识别图回放内部节点时，先由后端提供图节点证据。
- 对称 TP 负载需有全部 rank，按物理键、模块和操作类型核对调用次数。每个 rank 保留本地形状和设备，以窗口权重除以 TP 后累计，得到各 rank 工作量的平均值。此值不代表多卡关键路径时延。非对称专家并行需另行提供合适的归因和聚合方式。

### 算子探测和决策

每个热点产生一次请求，包含 checkpoint_id、target、group、hotspot 和 profile_digest。hotspot.cases 为同组所有已观测形状与业务窗口。按累计耗时从大到小探测。适配器可选择以下接口之一。

- operator_paths(request, case, spec, work) 返回 reference、loadable 和 paths。reference 是 original、4 或 8。paths 是位宽到二元组 (无参执行函数, 计算内核名判定函数) 的字典。输入、布局和设备应与 case 一致，计时包含在线激活量化及必要还原。使用当前设备流，异步多流需自建同步计时。内置微测预热三次、采集实际分发、重复计时取中位数。无法实现时返回 loadable 为 false 和 reason。
- execute 的 probe_operator 动作可自行提供测量。响应须原样返回 checkpoint_id、target、group，提供 reference、dispatch_ok、loadable 和 measurements。以 case.id 和位宽字符串逐层索引，叶子包含 kernel、compute_kernels 和至少两次 samples_us。所有窗口都要覆盖，每个位宽需可区分的计算内核。没有可用路径时返回身份、status 为 unsupported 以及 reason。可实现 adapt_operator(request, spec, work) 接收原因，尝试一次后端适配并返回同格式证据。

对每组只保留覆盖所有形状的选项。以同口径微测参考耗时减最快实测耗时作为收益。收益严格大于 expansion.min_gain_us 才入围，默认 0。纯查表采用逐行 INT8，复合查表投影须成对部署。build 请求中的 special_schemes 单列查表路径，不能对 token ID 做激活量化。通用梯度支持普通 Linear 和 Embedding。融合、BMM、专家组由适配器提供梯度子图，核对映射后才校准。

budget.probes 限制探测组数，默认扫描所有可探测组。budget.builds 限制整模构建，默认 3。expansion.repeats 默认 20。默认联合搜索所有有收益的新组，显式设置 expansion.batch 可分批开放。未开放组固定为参考精度，各轮使用相同分母。当前表无更快解或最快候选达标时继续开放下一批，最后一次构建前开放全部已验证组。MILP 可对新增组保留参考位宽。敏感度和 KL 用于筛选，只有整模入围组合才进入原有验收流程。最终结果限定在已测量、已验收范围内。

### 构建前复测

新模型建议设置 `"expansion": {"confirm_rounds": 5, "repeats": 101}`。repeats 控制内置计时器每种实现的样本数。confirm_rounds 仅用于有初始收益的新组，默认 0 以兼容已有规格。自定义适配器必须对含 confirmation_round 的请求独立计时，不能复用首轮结果。

每个位宽在初测及全部复测中都要超过 min_gain_us，且计算内核保持一致。仅将稳定选项和参考路径送入求解器，采用复测各轮加权耗时的中位数。无稳定收益记为 unstable_gain，计算内核切换记为 adapt_backend。复测证据写到 expansion.json 的 replicates_us，首项为初测。预算按探测组数和整模构建次数分别计算。复测不构建模型，也不运行 HumanEval。

### 输出

- profile_windows.json 保存运行时绑定和调用证据。hotspots.json 保存排序、各形状耗时、未归因调用和未触发组。
- expansion.json 记录已测、受保护、无收益、适配失败、预算待补和已入围组。state.json 中 waves 记录每次开放的组数和求解耗时估计。result.json 保留最快已验收权重和覆盖边界。

## 搜索与验收

每轮先用 MILP 在允许的位宽组合中求出尚未测过的最低加权耗时及对应配方。已经验证的组合逐一排除。梯度分数和预测 KL 都不能直接换算为 HumanEval 掉点。

1. 默认把参考的敏感度分数作为起点。如果最快配方分数更高，首次尝试两者分数的中点作为临时上限，在限额内选最快组合。
2. 通过后保留该权重并放宽至剩余最快配方的分数。失败后尝试当前最佳与失败候选的分数中点。单次失败只排除该组合，不会永久排除高分组合。
3. 临时上限下找不到更快的组合，或只剩一次机会时，尝试剩余耗时最低的组合。若其耗时已不优于当前最佳，立即结束。有限次数内只声明已验收方案中的最快结果。
4. 显式给出 max_proxy（梯度）或 epsilon（Aumann–Shapley）时，按用户指定的固定上限求解。后者约束预测 KL，0 ≤ ε < c 时等价于 Σb ≤ −log1p(−ε/c)，ε ≥ c 时预测约束不生效。两个字段不能跨方法混用。留出 KL 默认作为诊断证据，只有显式 max_kl 才触发淘汰。三个字段均可省略。

state.json 的 reference_score、history[].search_limit 和 history[].frontier_us 记录参考分数、当轮使用的搜索上限和当轮剩余最低耗时。历史 reviews 与权重需保留。旧固定上限流程的运行目录不跨版本续跑。

## 实测清单

**取热点与调用次数。** 按 [04 §3.1.1](04-verify-eval.md#311-服务适配与冒烟) 确认目标服务。在相同模型、并行配置和固定业务负载上用目标引擎的 PyTorch Profiler 预热后采集，导出单 rank Chrome Trace。分别采 prefill 和 decode 窗口，或依据原始时间戳给出各窗口边界。已有符合求解器契约的 profile 时可以直接导入。

```bash
python3 -m utils.Loop_Optimization.profile_kernel_trace --trace "$WORK/prefill-rank0.json.gz" \
  --rank 0 --out "$WORK/prefill-profile.json"
```

还未采集时可传 `--capture "$WORK/trace-command.json"`。命令对象格式见 [04 §3.1.1](04-verify-eval.md#311-服务适配与冒烟)，由 Agent 按实际引擎填写，执行预热、开启 Profiler、发送固定负载、停止 Profiler 并生成 `--trace` 指向的文件。也可将采集命令放进临时服务的 `run`。`--start-us` 和 `--end-us` 可截取 trace 内的观测窗口。输出记录原始 trace 指纹、rank、设备内核调用次数、截断次数和 `device_us`（设备事件耗时之和，可能含并行重叠）。原始导入按设备和内核名聚合，`attribution_status` 为 `unlinked`，需要 runtime hook 或调用链证据才能用于后续求解。

先测累计设备耗时高或逻辑 FLOPs 高的投影。用实际调用链将 key 映射到 校准和打包使用的完整组名。M/N/K 取 TP 后本 rank 的实际形状，MoE 取路由命中的专家和实际 token 数。各 phase 取代表性 rank，prefill/decode 按业务频率加权。对每次物理调用列出内部所有 GEMM 的 [M,N,K]（batch/grouped 按实际矩阵计），逻辑 FLOPs 为 `calls × Σ2MNK`。同一融合调用需要共同定宽的组放进一个 bundle。单 key 聚合了不同层时，有归因证据才可按调用数拆分。无法归因的组保留在原精度，并标出覆盖缺口。

**在目标设备跑算子。** 已量化参考只比较 4 和 8 时，必须包含 reference 指定的路径及拟搜索的路径，可省略未参与选择的 original。未量化或受保护的原始模块仍需 original 的实测值。 按相同本地 shape、stride、并行方式、输入/输出 dtype、路由分布、epilogue 比较原精度、逐通道 W4A8/W8A8。包括运行时动态 A8、scale 和必要的在线变换。预先完成离线权重打包；先核实算子数值及实际分发。优先运行绑定的 LightOp / hipBLASLt / rocBLAS 或引擎已有 benchmark。需调用引擎层时，Agent 在任务 checkout 为其已有推理入口写薄适配器，在目标容器中运行以下命令。客户只需给模型、目标环境和业务负载。适配器由实际模型/后端决定。

```bash
PYTHONPATH="$WORK${PYTHONPATH:+:$PYTHONPATH}" python3 -m utils.Loop_Optimization.bench_gemm_paths --case "$WORK/case.json" \
  --adapter task_bench:prepare --out "$WORK/case-timing.json"
```

`task_bench:prepare(case, precision)` 放在 `$WORK/task_bench.py` 中。工厂加载/准备一次权重、输入及路由，返回零参数函数，一次调用对应一整个已映射算子。CUDA API 在 DTK PyTorch 上使用；函数在当前设备和 stream 完成工作，辅助 stream 须先 join。本入口测单 rank 本地算子；跨 rank 同步/通信留给服务实测。case 的 hardware 字段使用 `torch.cuda.get_device_name()` 实际返回值。case JSON 提供 `target`（下例五项）、`layout_id`（含权重/激活格式、stride、融合及路由标识）、`gemms` 及 `expected_kernels`。后者按 `original`、`4`、`8` 列出从实际引擎确认的特异内核正则，第一条匹配实际 GEMM 主内核，其余覆盖独立 A8 或必要的融合内核。核名无法分辨精度时，须进一步取证，本入口只对分发可区分的路径做性能求解。缺乏支持的位宽省略。脚本先预热，单独检查 profiler 分发，再在关闭 profiler 的情况下用设备事件重复计时。已有 benchmark 可直接转换为相同 JSON 契约，保留原始日志引用：`target, layout_id, gemms, measurements`，同时存实际设备名 `device`。每条 measurement 含捕获的内核列表 `kernel`、其中的 GEMM 主内核列表 `compute_kernels` 和重复测量的 `samples_us`。

**把读到的证据交给整数规划。** 下例是 `measurements.json` 的字段示意。路径相对于该文件，哈希来自对应文件的原始字节，window 指向归一化后的 profile 输出。一个 window 只选一个代表 rank，可为另一 phase 添加独立 window。`weight` 表示每个业务周期内该观测窗口的重复次数。使用相同样本权重，使不同长度窗口可比。

```json
{
  "checkpoint_id": "<已验收参考的 checkpoint_id>",
  "target": {"hardware":"<卡型>", "engine":"<引擎及提交>", "driver":"<DTK及驱动>", "tp":4, "workload":"<固定负载指纹>"},
  "windows": {"prefill":{"profile":"prefill-profile.json","sha256":"<profile SHA256>","rank":0,"weight":1}},
  "bundles": [{"groups":["<实际模块或融合组名>"],"reference":4,"allowed_bits":[4,8],"cases":[
    {"window":"prefill","key":"<operators[].key>","layout_id":"<同 bench>",
     "physical_callsite":"<组/phase/形状桶>", "mapping_log":"anchors.json", "mapping_sha256":"<映射文件 SHA256>",
     "gemms":[[128,4096,2048]],"bench":"case-timing.json","sha256":"<bench SHA256>"}
  ]}]
}
```

`anchors.json` 由 Agent 对照 trace 关联 ID、框架 callsite 和运行时层名生成。以唯一 physical_callsite 为键，每项包含 `profile_sha256, rank, anchor_key, groups, calls, events_per_call, evidence`。选每次逻辑调用恰好出现一次的 GEMM 主事件作锚，`events_per_call=1`，`calls` 是已核实的物理调用数。分阶段/形状分别建桶，不再把同次动态 A8 等辅助事件算作另一整条路径。evidence 写关联材料位置。Prof 缺少 matched 标记时，只有独立运行时 hook 或调用计数证据完成了对应才填 `independent_mapping: true`，无法验证的留在原生方案。
