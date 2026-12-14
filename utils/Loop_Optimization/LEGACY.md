# 旧规格复现

以下内容仅供已有 effective_bits、旧版热点排序或逐组 search 规格复现实验。新任务从 [Loop_Optimization](README.md) 进入。下文涉及相对路径时，从仓库根运行，QUANT_SKILL 指向仓库内的 skills 目录。

## 9. 极致量化（逐通道 W4A8/W8A8）

1. **建立可比参考。** 极致量化包含 MoE 路由专家时，除用户明确指定混合位宽或保护项外，首轮将目标范围内的全部路由专家固定为逐输出通道 INT4 权重、逐 token 动态 INT8 激活。由模型适配器枚举所有层及专家投影的确切名称（包括物理融合组），检查覆盖数并扣除用户保护项，将不重复的模块名数组保存为 `routed-targets.json`。直接生成配置：
   ```bash
   python3 skills/scripts/plan_to_scheme.py --routed-w4-targets "$WORK/routed-targets.json" --out "$WORK/routed-w4a8.json"
   ```
   按 §9 第 4 步打包，核对目标命中率、实际落盘位宽和 GPU 分发。报告目标组的 W4/W8 数量及保护例外。融合布局、缺少 GPU 内核、加载或映射错误按工程问题处理。

   **继续已有混合 checkpoint** 时，保留其余模块作为对照，先查有无同源、同范围、同后端的全 W4A8 实测。缺证据就从原始权重重打包遗留 W8 路由组，独立验证全 W4A8 候选；已有可比结果可复用。全 W4A8 达标后固定该专家配方，继续其他热点。只有确认精度越过预设门槛，排除模板、输出截断及运行时分发异常后，才对路由专家启动敏感度分析或 AutoQuantize。按融合组比较 W4 → W8 的恢复收益和新增载荷，逐步放开有证据的最少候选组，用固定教师轨迹 KL 快筛，并对最终候选按当前模式做全量任务验收。记录触发回退的实测、回退组及复测结果。草稿专属改动另按第 5 步检查投机指标。

   对其他目标按用户约定的模块范围和粒度构建固定配方，核对落盘格式、TP 和实际内核，完成长生成与同版本原版的全量 EvalScope HumanEval 验收（见 `04` §3.2）。可复用同口径且证据完整的达标产物。精度未达标时先修复精度；通过后保留该权重和证据作为回退点。固定原版教师、目标设备、负载和预算。沿用用户指定的目标，默认优先实际权重体积。未给预算时，达标参考之外最多再构建三个不同候选，分配给最有机会的热点、草稿和组合复验。
2. **整模盘点，仅为热点安排实验。** 对达标参考执行 `python3 skills/scripts/weight_inventory.py "$REFERENCE" > "$WORK/weight-bytes.json"`。按实际张量字节占整模的比例排序，含 scale 和打包填充，绑定到同一存储的权重只计一次。工具按角色初分，结合 `report_quant_coverage.py --src "$SOURCE_MODEL" --artifact "$REFERENCE" --detail "$WORK/coverage.json"`、header 的 data_offsets 和加载映射，将粗粒度角色和 other 细分到可独立部署的模块组。主模型与独立草稿分别盘点。保护项和非 GEMM 项也计入体积分母。
   有代表性负载时，在**实际目标设备**按 §10 将 prefill/decode 的物理 GEMM 调用归因，按业务频率加权的累计耗时生成第二张榜。只给榜首热点按 TP 后的真实形状微测候选内核。对两榜前列取并集并去重，在预算内按预计可省字节或可省耗时选少数组；分别记录排名、预计收益、实测依据和入选理由。无可归因 Trace 时按体积推进并标记速度待测。其余组沿用参考格式，在覆盖表记录原因，热点耗尽即停止。
   记录归因后的组表（JSON 对象，键为去重的物理组名）。每组含 `payload_bytes`、`eligible`，有映射证据时填写 `weighted_gemm_us`；两榜靠前的组再填写预计净节省的 `saved_bytes` 或同形状实测推算的 `saved_us`。有代理分时另填 `bits_current` 与 `proxy_scores`，同一次运行即按 §10.1 输出 `omega` / `tau` / `lambda` 表。`omega` 的分母是全部组（含保护项与非 GEMM），`tau` 的分母只含已归因到设备时间的组，未归因的组留空而不计零。同一融合调用仅计一次。未知值省略，负收益如实保留。运行 `python3 skills/scripts/shortlist_hotspots.py "$WORK/groups.json" --top "$RANK_DEPTH" --budget "$BUILD_BUDGET" --objective size`（速度用 `latency`）。首次可只取两张榜找微测对象；补上收益再执行，只有目标收益为正的热点进入 selected。top 是每张榜的取数深度，budget 是本轮可用于主模型的剩余构建名额。
3. **先降一档，再决定是否继续。** 用户允许扩围时，只对入围的融合/绑定组开放精确目标；保留用户硬保护、非目标权重和未开放的源 ignore。新增 BF16/FP8 线性投影先试逐通道 W8A8（动态逐 token INT8 激活）。FP8 转 INT8 同为 8 位，先核实载荷或内核收益。W8 入围并验证精度后，有进一步收益才试 W4A8。每轮只改一项。固定 W8 的一组直接生成精确配方；可选 W4/W8 时才对开放组运行 AutoQuantize，遵守融合约束和用户位宽预算。路由专家的混搜遵循第 1 步的精度回退条件；4.2 bit 是混搜预算示例，固定全 W4A8 首轮不调用位宽求解器。位宽预算仅对声明的搜索范围计算；固定 W8 实验单列并核对整模预算。复用同位宽计划。未覆盖的专家先补校准，仍不足则保留参考。记录工具提交、目标路径及每组原格式、可选位宽和实际位宽。组间取舍按 §10.1 的 `λ` 排序，敏感度预算按 §10.2 取默认值。

4. **按完整模块表构建。** 使用 AutoQuantize 时，在分析环境先用 `utils.auto_quantize.api.load_plan(path)` 校验成本、分组、形状元数据，按 §6 核对模型身份。极致模式运行下方转换，执行依据为 `module_bits`。输出只含明确命名的 W4/W8 目标和实际激活配置，保留同角色中的逐层例外。通用 Linear 且名称一致时，将该 JSON 作为 `GPTQModifier(config_groups=groups, ignore=protected)` 的 config_groups 输入既有 oneshot 校准与打包链。特殊 MoE/TP 路径按实际物理权重别名翻译到可用 packer，映射表逐项对账。用户要求独立于 examples 时，使用仓库通用入口，在 adapter 或打包层补齐缺失映射。无法表达某组时在任务 checkout 扩展 packer 或保留参考方案并注明。每个目标必须恰好命中，核对 pack 后位宽、scale、保护层及真实运行时分发。可用下方 `--verify-plan` 对账搜索范围内的落盘位宽，非零退出时定位缺失或冲突。名称不一致时按已核实映射传 `--module-map`，JSON 值是实际张量的规范化键列表（例如 `{"lm_head":["head.weight"]}`）。源精度、布局或别名使脚本无法推断时，用后端 packer、原始形状和 scale 取证，仍无法证明则保留待验证状态。该对账只验证存储，A8 分发另行取证。角色级多数票与 Top-10 摘要只用于解释。
5. **另验 DSpark 草稿 MoE。** 检查独立草稿 checkpoint 或内嵌 MTP 的结构、键和实际加载器。发现草稿专家时，固定主模型与其他草稿模块，构建逐通道 W4A8 草稿专家候选；预测头、查表和路由器单列。默认 MTP 排除须在任务 adapter 内按实际专家名开放，保持同级保护生效。启用投机解码，用真实请求验证草稿专家命中、动态 A8 与 TP 后内核。对照同一主模型配原草稿，在相同并发、草稿长度与负载下记录接受率、平均接受长度及无 profiler 服务吞吐。独立草稿的筛选以这些实测为准，主模型 KL 无法衡量草稿接受率。缺少草稿、无专家、未触发和缺后端支持分别记录；用户要求草稿量化交付时，待验证部分不能计为完成。
6. **筛选、组合与交付。** 主模型使用 `04` §3.4 的扩围模式，在固定教师留出轨迹上复测 KL，有目标收益且在预设容差内才入围。保留原始达标参考，避免多轮筛选累积掉点。合并入围变更后重新检查分片、实际位宽和内核，做长生成与相对同版本原版的全量 HumanEval（使用 `report_humaneval_delta.py --mode extreme`，相对原版的 pass@1 掉点 ≤ 2 个百分点）。另外相对达标参考比较整模实际载荷，或同负载关闭 profiler 的服务性能；含草稿时重新验证投机指标。达标且有收益才交付新版本。热点或预算耗尽时，交付符合约定的已验收最优权重，列出未试、保留及待适配项和原因。

```bash
python3 "$QUANT_SKILL/scripts/plan_to_scheme.py" --exact-targets \
  --plan "$WORK/autoquantize_plan.json" --out "$WORK/exact_groups.json"
# 使用 exact_groups 完成真实打包后
python3 "$QUANT_SKILL/scripts/report_quant_coverage.py" --src "$SOURCE_MODEL" \
  --artifact "$CANDIDATE" --verify-plan "$WORK/autoquantize_plan.json"
```

## 10. 用目标设备实测细化原生 ILP

AutoQuantize 已调用 ModelOpt 的全局 ILP。在本仓的 `utils/auto_quantize/api.py` 和 `ep.py` 中，每组候选提供梯度扰动分数，成本为 `weight_elements × bits / 16`。EP 先汇总各 rank，再求一次全局解。保留此结果为参考方案。普通 W4A8 或只需按平均位宽分配的任务直接用原生入口。极致模式有目标硬件、匹配的后端计时入口和代表性负载时，由 Agent 完成下面的取数和比较。缺测时记录覆盖范围，继续用原生计划做可执行的工作。

原生 ILP 在大小预算内尽量降低敏感度代理。速度目标另外根据实际形状与位宽测量，因为 W4 内核的拆包、布局转换和融合方式会改变耗时，同一层在 prefill 与 decode 下也可有不同结果。如果 W8 实测更快，且改用 W8 后仍符合位宽及敏感度约束，速度求解可选 W8。两份计划可能相同，此时复用同一产物。

### 10.1 位宽预算与影子价格

决策单元是 AutoQuantize 的 group，不是张量。DSV4.1 历史校准按层建立 40 个路由专家组。

每个组记三个数：体积占比 `ω`（`weight_inventory` 的真实字节，含 scale 与打包填充）、耗时占比 `τ`（业务 batch 下真实 trace 的设备时间）、敏感度分 `σ(x)`（本组的代理分）。`x` 为位宽，`x_cur` 为当前已验收位宽。

```text
min   Σ τ_i · ρ_i(x_i)          ρ_i(x) = t_i(x) / t_i(x_cur)
s.t.  Σ ω_i · m_i(x_i) ≤ B      m_i(x) = b_i(x) / b_i(x_cur)
      Σ σ_i(x_i) ≤ S
      融合组同值；锁定行保持原位宽；x_i ∈ allowed_i
```

- `B = 1` 表示体积不变：任何升级都要由别处的降级支付。交付配方即此语义——专家 W4 省下的体积换 38–39 层、LM head、Markov 的 W8。
- 目标是减小体积时取 `B < 1`，或用 `--objective size` 的字典序：先最小载荷，再最小耗时。
- `ρ` 默认取 `m`（耗时正比于载荷）。`ω`、`τ`、`σ` 均来自已有产物，默认求解不需要新的设备测量。

**读出影子价格。** 每组的边际交换率：

```text
λ_i = [σ_i(4) − σ_i(8)] / [ω_i · (m_i(8) − m_i(4))]
    ≈ Δσ_i · bits_ref / (4 · ω_i)      仅当载荷正比于位数时用于口算
```

`λ` 是「多花一个整模体积单位换回多少敏感度」。该比值用于启发式排序。

`shortlist_hotspots.py` 的 `shadow_prices` 段直接输出这张表：组表每行补上 `bits_current` 与 `proxy_scores`（键为 `"4"` / `"8"`，取 `autoquantize_plan.json` 的本组代理分），即按 `λ` 降序列出 `omega`、`tau`、`lambda`。载荷比默认按位数正比折算并标记 `payload_model: "proportional"`；给出 `payload_bytes_current` 与 `payload_bytes_by_bits` 时改用真实字节，标记 `measured`。有实测 `rho`（`{"4":…, "8":…}`）时附 `veto_upgrade`。缺代理分的行 `lambda` 为 `null` 并排在末尾，不参与排序。

- `λ` 大：升 W8 划算。
- `λ` 小：锁 W4——不敏感，或体积太贵。升位宽的载荷变化按该组占整模的比例折算。
- 已是 8 位的行反向读：先降 `λ` 最小的。
- `ρ_i(8) > ρ_i(4)` 时旧排序表标记 veto_upgrade。

**先算收益上限再决定要不要测。** 某组在加权成本中的占比与其可压缩比例的乘积就是这一轮的天花板。低于 `min_gain` 的组直接出局，不微测、不构建。

### 10.2 敏感度预算 S

`σ` 是组级梯度扰动代理分，不是 KL，不是 pass@1。该约束只表达一件事：新配方在代理分上不差于当前已验收配方。用户不设置这个值，由工具默认导出。

| 情况 | 取值 | 附加条件 |
|---|---|---|
| 默认 | `S₀ = Σ σ_i(x_cur)`，当前配方总分 | 无 |
| 需要更激进的体积 | `1.05–1.1 S₀` | 同时要求整模 KL 不升、HumanEval 不掉 |
| 没有代理分（他人的 checkpoint 续搜） | 不设 `S` | 改为逐组 KL 快筛，每轮只改一组 |

- `S` 只在同一次校准内有效。`calibration-samples` / `seq-length` 变化后 `σ` 的绝对量随之改变，必须重算 `S₀`，不得跨设置搬用。
- `S` 是预算不是精度证明。验收仍看教师 KL 与全量 HumanEval；放宽后 KL 上升即判失败。
- 可选防失控：单组 `σ_i` 不超过 `S` 的 20%。
- 求解器内成本为 `weight_elements × bits / 8`，不含 scale 与打包填充。报告中的 `ω`、体积收益和最终结论用 `weight_inventory` 的真实字节，不用求解器成本代替。

**实测只用来改写先验。** 多数轮次只需要 `ρ` 一个比值，不必做完整的多档计时。没有实测时按 §10.1 的 `λ` 表定序并构建候选；`solve_gemm_bits.py` 只在入围组的两种位宽都有实测、且融合组全覆盖时使用。实测方向与 `ρ = m` 的先验相反时，先怀疑实现（拆包、独立 A8 内核、tile 选择），再怀疑位宽。

求解器在 CPU 使用 SciPy 的 `optimize.milp`。每个 bundle 一个二元变量（0=W4A8，1=W8A8）。只允许在所有已列负载下实测有实现、且所有融合组均支持的位宽；原精度作耗时对照，保护层保持源精度。未纳入本轮实测的组沿用原生分配，校准不确定组锁住原分配。保持原平均位宽预算，默认全模型搜索组的加和敏感度上限取原生分配的实际分数，即 §10.2 的 `S₀`。同一份校准允许用 `--max-proxy` 放宽代理预算生成另一候选；放宽时须同时要求整模 KL 不升、全量 HumanEval 不掉，记录该取舍，最终精度门槛不变。

目标 `latency` 最小化 `Σ(业务权重 × 实测调用数 × 该位宽的中位耗时)`。时间相同时优先把逻辑 FLOPs 更多的调用放在低位宽。客户优先体积时用 `size` 先最小化搜索权重载荷，再按实测时间和 FLOPs 打破平局。FLOPs 指导选测与同分取舍；时间项已经包含 M/N/K 的影响，不再乘一次 FLOPs。报告列原精度和所选位宽的加权算子耗时、覆盖组、逻辑 FLOPs、代理预算与实际值、计划指纹。保护层与未测组不计入算子耗时估算。若与原生方案相同则复用其产物；无可行解时列冲突约束。新分配仍须按 §9 打包对账、目标后端 KL/长生成、HumanEval 验收。性能目标用原精度、原生计划与新候选的同负载无 Prof 服务 benchmark 核对吞吐、TTFT、TPOT。

# 从已有量化 checkpoint 继续极致量化

已有可加载的权重时，Agent 使用 `quant_agent.py search`。先固定原始教师、当前权重、设备、服务版本、TP、模板、请求集、采样参数、草稿开关和预算。原始教师可以是模型原生发布的量化格式。沿用用户授权的容器、服务和存储位置。

```bash
python3 "$QUANT_SKILL/scripts/quant_agent.py" search --spec "$WORK/search.json" --out "$WORK/search"
```

同一条命令可恢复。输出目录放在权重目录外。入口使用可信本地规格。下面的路径和预算是填写示例，阈值由用户目标、负载及实测噪声决定。

```json
{
  "checkpoint": "/models/accepted",
  "teacher_checkpoint": "/models/original",
  "teacher_reviews": "/eval/original/reviews.jsonl",
  "adapter": "/quant/skills/scripts/search_command_adapter.py",
  "commands": {
    "discover": ["/work/backend", "discover"],
    "inspect": ["/work/backend", "inspect"],
    "probe": ["/work/backend", "probe"],
    "build": ["/work/backend", "build"],
    "screen": ["/work/backend", "screen"],
    "validate": ["/work/backend", "validate"]
  },
  "context": {"teacher": "<checkpoint_id>", "device": "<设备和驱动>", "engine": "<版本、后端、草稿配置>", "tp": 4, "template": "<模板指纹>", "workload": "<数据、采样、轨迹与形状分布指纹>"},
  "budget": {"probes": 24, "builds": 4},
  "objective": "size",
  "min_gain": 1048576,
  "max_regression": {"kl": 0.005, "acceptance": 0.005, "accepted_per_verify": 0.01, "throughput": 0.5},
  "protected_keys": []
}
```

在 scripts 导入路径中用 `from search_quant import checkpoint_id`，对原始教师目录调用该函数填写 context.teacher。它用本机路径、分片 inode、长度和修改时间等识别不可变 checkpoint。跨机器复制需重新建立验收上下文。teacher_reviews 须来自此教师的同一评测协议。已有当前权重的验收材料可用 reference_evidence 指向 validate 返回结构的 JSON。登记权重及上下文都匹配时复用。主搜索比较当前最佳与候选，最终 pass@1 始终对照原始教师。

## 后端接入与模块发现

Agent 先查找当前引擎已有的加载、打包、探针及评测调用。命令适配器给各程序追加三个参数：请求 JSON 路径、规格 JSON 路径和任务工作目录。机器上没有现成适配器时，Agent 先在任务目录实现目标引擎的这些动作，并用一次最小真实请求核验权重映射、计时与后端 dispatch。用户只需给出模型、目标、负载和预算，无需手工列热点名称。有多套实现时分别登记；查表可登记逐行反量化与融合实现，线性层登记逐通道实现，探索融合前后均须核对真实形状。标准输出只写一个结果 JSON，诊断写标准错误。程序须对同一任务目录支持中断重试，build 产物写入独立目录。使用已有 round/service 或引擎原生工具时由适配器解析原始产物并保留日志。仓库不提供各模型各硬件的生产打包器。

对于可在 PyTorch 观察的执行路径，可以通过本地 Python 适配器提供 `load_workload(checkpoint, spec, work)`，依次返回 `(model, forward_callable, "main" 或 "draft", bindings)`。bindings 把运行时参数或 buffer 名映射到一个或多个物理权重键，包括融合投影、打包权重与 scale。执行代表性输入触发线性、查表和各类路由分支，自动记录消费权重的运算、输入形状、调用数、物理字节及共享关系。相同物理键只计一次。主、草稿分别采集。设备侧封装、分布式 fused MoE 等不可见分支用 trace 和加载器映射补充。可选的 describe(groups,tensors,spec,work) 返回增强后的发现结果；标准算子的实现表也可直接放 spec.implementations。外部引擎走 discover 接口，返回相同格式。

| 动作 | 请求及需要返回的证据 |
| --- | --- |
| discover | 返回 groups 和 implementations。每个物理键恰好属于一组。组含 keys、operation、impacts、status，可带 weighted_us、weight_bits、current_implementation。对照加载器区分 packed INT4、INT8 与 scale；仅看存储 dtype 无法区分打包位宽。已知路由专家标为 routed_expert。 |
| inspect | 针对未映射、未触发、缺实现或影响范围未知的组，补一段目标负载 trace、启用相应草稿分支或按调用点细分。返回更新后的完整 groups/implementations，或返回 reason 说明仍缺什么。保护与排除需记录依据。 |
| probe | 请求含 group、keys、implementation、baseline_id。用目标设备和代表性形状比较当前实现与候选。返回 supported、objective 和 cases，每项含 shape、weight、kernels、baseline 与 candidate 样本数组。按形状中位数和调用权重加权求和；单一已汇总负载可直接返回 baseline、candidate、kernels、shapes。不可用时返回 supported=false 及 reason。 |
| build | 用真实打包/加载器只改选定组并生成新的不可变权重目录，返回 checkpoint。原 checkpoint 和共享别名必须可用。 |
| screen | 返回配对 baseline_id、candidate_id、context、dispatch_ok 和 baseline/candidate 的指标字典。主路径需要固定教师轨迹 KL；草稿路径固定主模型和解码参数，测 acceptance、accepted_per_verify、无 profiler 的 throughput；涉及两者则全测。性能目标另含相应 latency 或 throughput。 |
| validate | 启动实际引擎确认 dispatch、长生成并测全量 HumanEval。返回 checkpoint_id、context、dispatch_ok、long_generation_ok、reviews（EvalScope pass@1 逐题 JSONL 绝对路径）。验证教师与候选的 164 个题目 ID 和元数据一致。 |

实现表每项含 id、operation、device、source_dtypes 和 weight_bits，路由专家还须填写 activation_bits。可分别注册逐通道线性、逐行查表、融合专家等实现。source_dtypes 应覆盖该组所有物理张量的存储类型。可识别的当前实现由 current_implementation 标记。先以运算、源格式和设备筛选，再用真实 shape 和实际 dispatch 验证布局、精度与可用性。保存各实现名称、基线内核、候选内核、耗时和失败原因。延迟比较建议覆盖 prefill、decode 和实际批量，记录激活量化、打包填充及反量化的开销。路由专家沿用固定全 W4A8 优先规则；混精实验需要用户指定或同协议全 W4A8 精度失败的记录。

## 决策与交付

- 初始权重必须先通过验收。每个暂时胜出的候选都重新做盘点；廉价 inspect/probe 共用 probes 预算，整模构建单列 builds 预算。以大小为目标时用实际 safetensors 全部张量载荷（含 scale）；延迟与吞吐目标在同一固定负载下复测。min_gain 使用字节、约定的延迟单位或 tok/s 的绝对差，须有严格正收益。
- 快筛只淘汰或暂时晋级。保留上一个正式通过的权重，直到候选组合通过长生成、实际后端和全量 HumanEval。极致模式允许相对原始教师最多下降 2 个百分点。最终失败时退回上一层候选，并在剩余预算内继续；逐级回退到已验收版。
- 只有候选耗尽、剩余已测收益低于目标，或相应预算耗尽才结束。当前权重通过 HumanEval 后仍会继续处理预算内的正收益候选和缺证据项。未触发又探测无果的组标记 unresolved，报告原因。预算先耗尽时要说明剩余候选，discovery_complete=false 表示该权重尚未盘点。
- result.json 给出可交付权重和停止原因。state.json 保存候选链、剩余预算所需计数、逐组状态与历史。tasks 下保存每步请求、结果和失败信息。恢复时核对规格、适配器、教师和起始权重身份。复制权重、修改规格或更换后端后使用新的输出目录。原始 trace、KL、生成结果与 benchmark 日志由各适配器保存在对应任务目录。
