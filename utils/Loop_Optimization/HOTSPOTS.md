# 全模型热点、权重归因和自动扩展

## Agent 如何接入新模型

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

## 采集与归因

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

## 服务进程和多卡 trace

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

## 算子探测和决策

每个热点产生一次请求，包含 checkpoint_id、target、group、hotspot 和 profile_digest。hotspot.cases 为同组所有已观测形状与业务窗口。按累计耗时从大到小探测。适配器可选择以下接口之一。

- operator_paths(request, case, spec, work) 返回 reference、loadable 和 paths。reference 是 original、4 或 8。paths 是位宽到二元组 (无参执行函数, 计算内核名判定函数) 的字典。输入、布局和设备应与 case 一致，计时包含在线激活量化及必要还原。使用当前设备流，异步多流需自建同步计时。内置微测预热三次、采集实际分发、重复计时取中位数。无法实现时返回 loadable 为 false 和 reason。
- execute 的 probe_operator 动作可自行提供测量。响应须原样返回 checkpoint_id、target、group，提供 reference、dispatch_ok、loadable 和 measurements。以 case.id 和位宽字符串逐层索引，叶子包含 kernel、compute_kernels 和至少两次 samples_us。所有窗口都要覆盖，每个位宽需可区分的计算内核。没有可用路径时返回身份、status 为 unsupported 以及 reason。可实现 adapt_operator(request, spec, work) 接收原因，尝试一次后端适配并返回同格式证据。

对每组只保留覆盖所有形状的选项。以同口径微测参考耗时减最快实测耗时作为收益。收益严格大于 expansion.min_gain_us 才入围，默认 0。纯查表采用逐行 INT8，复合查表投影须成对部署。build 请求中的 special_schemes 单列查表路径，不能对 token ID 做激活量化。通用梯度支持普通 Linear 和 Embedding。融合、BMM、专家组由适配器提供梯度子图，核对映射后才校准。

budget.probes 限制探测组数，默认扫描所有可探测组。budget.builds 限制整模构建，默认 3。expansion.repeats 默认 20。默认联合搜索所有有收益的新组，显式设置 expansion.batch 可分批开放。未开放组固定为参考精度，各轮使用相同分母。当前表无更快解或最快候选达标时继续开放下一批，最后一次构建前开放全部已验证组。MILP 可对新增组保留参考位宽。敏感度和 KL 用于筛选，只有整模入围组合才进入原有验收流程。最终结果限定在已测量、已验收范围内。

## 构建前复测

新模型建议设置 `"expansion": {"confirm_rounds": 5, "repeats": 101}`。repeats 控制内置计时器每种实现的样本数。confirm_rounds 仅用于有初始收益的新组，默认 0 以兼容已有规格。自定义适配器必须对含 confirmation_round 的请求独立计时，不能复用首轮结果。

每个位宽在初测及全部复测中都要超过 min_gain_us，且计算内核保持一致。仅将稳定选项和参考路径送入求解器，采用复测各轮加权耗时的中位数。无稳定收益记为 unstable_gain，计算内核切换记为 adapt_backend。复测证据写到 expansion.json 的 replicates_us，首项为初测。预算按探测组数和整模构建次数分别计算。复测不构建模型，也不运行 HumanEval。

## 输出

- profile_windows.json 保存运行时绑定和调用证据。hotspots.json 保存排序、各形状耗时、未归因调用和未触发组。
- expansion.json 记录已测、受保护、无收益、适配失败、预算待补和已入围组。state.json 中 waves 记录每次开放的组数和求解耗时估计。result.json 保留最快已验收权重和覆盖边界。
- DSV4.1 专用 --request 会在策略目录输出 hotspots.json，按当前参考 trace 排名并列出未支持组和 rank 0 未识别的图节点。节点统计只作适配线索，不计入 MILP。该专用后端仍须先具备相应的打包、加载与图归因支持。新增后端可通过通用 --spec 接入。B200 的结果无法证明 BW 设备上的实际性能。
