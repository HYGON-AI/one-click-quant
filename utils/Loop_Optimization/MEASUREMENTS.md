# 目标卡实测与 measurements.json

**取热点与调用次数。** 按 [04 §3.1.1](../../skills/references/04-verify-eval.md#311-服务适配与冒烟) 确认目标服务。在相同模型、并行配置和固定业务负载上用目标引擎的 PyTorch Profiler 预热后采集，导出单 rank Chrome Trace。分别采 prefill 和 decode 窗口，或依据原始时间戳给出各窗口边界。已有符合求解器契约的 profile 时可以直接导入。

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
