# 模型方案入口：先判适配 → 已适配可选 / 客户自提评估 / 未适配新模型流程

> **何时用**：客户给出 HF 模型目录，要量化、要方案、或不确定是否已适配。
> **权威**：能力以仓库代码 + [`../README.md`](../README.md) 为准；命令细节见 `02`/`03`/`10`–`13`。
> **本阶段产出**：工程可行结论 + 推荐路径；精度是否合格以 `04` §3.2（**HumanEval pass@1 满足当前模式门槛**）为准。普通量化为 1 个百分点，极致量化最终候选为 2 个百分点。

## 本文件专属规则

仓库级硬门禁 / 红线 / 通过标准以 [`SKILL.md`](../SKILL.md) 为准（此处不重复）。本文件只补流程专属条：

1. **必须先读**客户真实模型目录（`config.json` + 权重索引/分片），禁止只凭模型名猜。
2. **必须先判定「已适配 / 未适配」**（定义见阶段 S），再分支；不得跳过判定直接开跑。
3. 具体方案须经用户指定或确认后开跑量化（跳过确认仅当用户明确声明，见 `SKILL` 检查清单）。
4. 「可行」= 当前仓库**已有入口或文档化可适配路径**；不要列理论上的任意 PTQ。
5. 规模门禁 / 超大 / F 升级 → 本文；MoE W4A8 术语 → **只引** `13` §3.1；transform → `10`；精度 → `04` §3.2；首选方案排序 → D + `score_quant_methods`。

## 总流程

```text
① 明确目标和取证（A，含规模）→ ② 判适配（S）
        ├─ 已适配 → 历史菜单（T）→ 自提则评估（U）
        └─ 未适配 → 规模门禁（Z）→ 评分并核对目标，缺入口时选扩展点（D）
        → ③ 确认产物要求、算法和执行或扩展方案
        → ④ 直接量化，或实现扩展并通过冒烟后全量（E）
        → ⑤ 产物校验 → 必做同版本原版基线对比 → HumanEval pass@1 满足当前模式门槛 才交付达标权重
             工程失败或精度未通过时按 E/F 定位并复测
```

初始方案及所需扩展在 D 决定。F 用于已选方案执行失败或实测未达标后的升级。

---

## 阶段 A：取证

先记录源模型和修订、目标权重与激活的格式和粒度、目标模块和浮点保留范围、指定算法、推理后端（若有）、执行环境和输出目录。MoE W4A8 的量化范围按 `13` §3.1 确认。GPTQ 等需校准的方案同时明确校准数据和预算。验收基线用同版本、同结构的约定原版，记录实际格式与身份。原生 MXFP4/FP8 可按原版口径验收；明确要求相对 BF16 时须提供同版本 BF16。

| 来源 | 提取 |
|------|------|
| `<model>/config.json` | `model_type`、`architectures`、规模字段、MoE/MLA/MTP/VL 线索（含嵌套 `text_config`） |
| 权重 index 或代表性分片头 | 键名、形状、dtype、分片布局、`weight_scale_inv` / `weight_packed` / per-expert / fused experts |
| 磁盘占用 | 模型目录总大小（`du -sb` 或等价）；用于 500 GB / 超大门禁 |
| `tools/model_xray.py --output_dir <非模型目录>` | dtype/shape；**禁止**把 xray JSON 写进模型目录 |
| 实际执行工程 `quant_root` | 历史方案和当前分支，`examples/<family>/`、`quant_templates.yaml`、MoE-Quant registry、adapter 和运行脚本 |

对照源配置中的 `modules_to_not_convert`、`quantization_config.ignore` 等已有保留设置，以及用户要求、所选后端和参考配方。把规则映射到实际模块名和权重索引，核对命中范围。已有低比特 checkpoint 的保留设置须结合其原量化范围解释。显式 `llmc_oneshot --ignore` 会替换默认表，传参前核对并保留仍适用的默认项。

结构标签（打勾）：权重 `bf16_fp16`/`block_fp8`/`mxfp4`/`already_quantized`；拓扑 `dense`/`moe`/`mla`/`linear_attn`/`mtp`/`vl`；expert `per_expert_2d`/`fused_3d`/`unknown`；规模 `≤500GB` / `>500GB`；仓库 `has_quant_history`/`has_preprocess`/`has_moe_quant`/`has_scheme_yaml`/`has_examples`/`none`。

取证摘要须含：路径、架构、**dense/moe**、规模（约 GB）、权重形态、是否有量化历史及命中证据。

---

## 阶段 S：是否「已适配量化」

**定义（本 skill 唯一口径）**：

| 结论 | 含义 |
|------|------|
| **已适配量化** | 仓库内存在**可写出具体路径/文件名**的量化历史（见下）；证据须点名本模型或客户确认的同结构变体 |
| **未适配量化** | 无上述可复现历史 |

**量化历史**证据（满足任一条即可；输出时必须抄出路径）：

- `examples/<family>/` 下脚本或 README **点名**该模型（或客户书面确认可用的同 `architectures` + 同专家/层布局变体）
- MoE-Quant `tests/run_*` / 文档化 runbook **点名**该模型且可复跑
- 仓库内该模型的量化产物说明、scheme/配方快照、或已合并的定制转换链路记录

**不算**量化历史：仅「通用可试」（`FP8_DYNAMIC` / `W8A8` / `model_free_ptq`）；仅有 preprocess recipe；仅族名相近（如都叫 Qwen）但脚本未点名、客户未确认变体。

能力辅助证据（adapter / YAML / registry）用于**菜单怎么写**，**不能单独**把模型判成已适配。  
历史候选须覆盖本次的模型结构、源权重格式、目标位宽与粒度、激活和层范围，以及用户已指定的算法和产物格式。历史记录只覆盖其实际验证过的规格，近亲脚本可作为扩展参考。

「同结构变体」默认**不算**已适配，除非客户确认变体范围，或历史文件已写明覆盖该变体。

```bash
# 历史与能力对照（以实际文件为准）
ls examples/
find examples -iname '*<model_hint>*' | head
ls utils/MoE-Quant/tests/run_* 2>/dev/null | head
ls preprocess/recipes/
```

输出：`适配结论：已适配量化（历史：…）| 未适配量化`。

---

## 阶段 Z：未适配规模门禁（≤500 GB）

仅对 **未适配量化** 生效：

1. 模型目录 **≤ 500 GB**：可按阶段 F 的 Dense/MoE 默认链路推进。
2. 模型目录 **> 500 GB**：
   - **必须先提醒**：请客户优先联系 one-click-quant 管理人员。
   - 客户书面/明确坚持继续 → 按 **超大模型** 规则（下文）处理，**不得**再走普通 Dense·llmc 路径。

> **500 GB** 是本 skill / 本仓库流程门禁（与 `score_rubric.yaml` 的 `gates.dense_ultra_gb` 对齐），不是物理定律；对外说明时写清「本流程规则」。

---

## 超大模型量化规则

适用：未适配且目录 **>500 GB**，且客户在提醒后仍要求量化；或管理人员明确按超大受理。

1. **禁止 llmc**（`main.py` / llmcompressor / `model_free_ptq` 通用路径）。
2. **Dense 超大：本流程不支持**。拓扑为 dense 时明确告知；禁止未经适配强制套用 llmc；不得将 Dense 误按 MoE 路径处理。
3. **MoE 超大：阶段 D 确认首选方案后，失败/精度不达标再按 F2 升级**（preprocess / MoE-Quant / analysis）。

---

## 阶段 F：Dense / MoE 默认量化链路（未适配或无历史菜单时）

> 已适配时优先复用历史菜单（T）；下列为**未适配**或历史不可用时的**条件升级**（默认停在第①档（初始方案），不是必跑完整升级序列）。
> 首选方案已在阶段 D 由客户确认（历史菜单、兼容的打分候选或扩展路径）；本阶段只处理**失败或精度不达标后的升级**。
> 同档修复（如 VL 改 `--alg gptq`、OOM 加 sequential）仍属第①档（初始方案）。工程成功后再做 `04` §3.2；HumanEval pass@1 掉点超过当前模式门槛 或硬失败才升级。精度升级档须客户同意时间预算。`05` 只引用本文，不另立升级序列。

### F1. Dense 大模型

```text
① 已确认的匹配度 Top / 菜单方案开跑（含同档修复：gptq / sequential / offload）
    ├─ 工程成功 → 04 §3.2
    │     ├─ HumanEval pass@1 满足当前模式门槛 → 结束
    │     └─ 不达标 →（客户同意精度升级）② QuaRot（须 10 条件；Dense 不默认开 AWQ/Smooth）
    │           → 再量化 → 04
    │                 └─ 仍不达标 → ③ --analysis 回退 → 再量化 / 叫停
    └─ OOM/硬失败且同档修复无效
          → ② AutoQuantize → plan_to_scheme → 落地 examples 风格脚本 → 量化 → 04
                └─ 不达标 → 同上 QuaRot / analysis（客户同意）
```

要点：

- 未 OOM / 未硬失败前不得跳到 AutoQuantize；同档修复不算下一档。
- AutoQuantize 只出 plan/scheme（`22`），**必须**落到可执行脚本后再量化。
- Dense 精度升级 preprocess **仅 QuaRot**（条件见 `10`）。

### F2. MoE 大模型

极致 MoE 先核验目标路由专家全 W4A8 参考，再调用 [Loop_Optimization](../../utils/Loop_Optimization/README.md) 按目标算子计时联合选位宽。下列通用选型用于其他 MoE 任务。

下面是未指定 GPTQ 时的常见升级路径。用户明确要求校准 GPTQ 时，初始方案按 D 直接评估并按 E 复用或扩展 MoE-Quant。

```text
① 已确认的匹配度 Top：examples 强命中 → 脚本；否则多为 AutoQuantize 落地脚本（一步）
    → 04 §3.2
         ├─ HumanEval pass@1 满足当前模式门槛 → 结束
         └─ 不达标（客户同意）→ ② preprocess（按 10 条件选 QuaRot / AWQ / Smooth）
              → 再量化 → 04
                   └─ 仍不达标 → ③ MoE-Quant（registry 命中）→ 04
                        └─ 仍不达标 → ④ --analysis 回退 / 叫停
```

要点：

- 无 examples 强命中时，禁止进行无效检索后转入 AutoQuantize；首选方案以阶段 D 确认结果为准。
- preprocess 的 transform **按条件自适应**（`10`），不是固定全开。
- MoE-Quant 可用于适用历史、已确认的 GPTQ 要求或精度升级。执行前核实实际 adapter 与打包能力。

---

## 阶段 T：已适配 — 菜单

只列历史记录对应的路径 + 仍适用的辅助入口。每条写清：方案名、是否 preprocess、命令骨架、预期 `quant_method`、限制（相对路径、MoE 档位见 `13` 等）。

客户选编号 → 确认后进 `02`/`03`；自提 → U；既不选也不提 → 追问一次后停。

---

## 阶段 U：自提方案评估

逐条结论：

1. 目标格式是否支持（MoE W4A8 档位见 `13` §3.1）；是否落在三类路径之一（禁止 SlimQuant）
2. 是否匹配当前结构（MoE / fused / FP8 / 相对路径等）及规模门禁
3. 有无入口；无则「小改」（ignore/recipe/YAML/examples）还是「大改」（新 adapter/新脚本）
4. 是否建议 preprocess（条件见 `10`；Dense 精度升级优先 QuaRot）
5. 相对已适配菜单的差异与风险

三态：**可行（直接跑）** / **可行（需小改）** / **不可行**（回流菜单或给替代）。确认前不执行。

---

## 阶段 B：路径 ID 词典（辅助词典；排序以 D 打分为准）

对菜单/打分结果里出现的路径写清语义。**推荐次序以 `score_quant_methods` / 历史菜单为准**，本表不规定「MoE 优先 examples」等固定次序。无命中证据则不得列入推荐。须服从超大门禁与 F 升级条件。

| ID | 路径 | 列入条件 | 要点 |
|----|------|----------|------|
| L1 | llmc（`main.py` scheme / ptq / model_free_ptq） | Dense；非超大 | 打分常落于此；OOM/硬失败再按 F1 降级 |
| E1 | `examples/<family>/` 脚本 | 强命中近亲脚本；或 AQ 落地后的脚本 | 非统一 `main.py`；弱族名命中不得作为首选方案 |
| A0 | AutoQuantize → `plan_to_scheme` → 再写脚本 | 能分析或已有 EP；再量化 | 只出 plan；见 `22` |
| Me | MoE-Quant **仅路由专家 W4A8** | MoE；`--quantize_only_experts` | 见 `13` §3.1 |
| M3 | MoE-Quant **混合 W4A8** | MoE；force_int8 或固定配方 | 见 `13` §3.1 |
| M1 | MoE-Quant W4A16 | MoE；F2 或历史菜单 | 见 `13` |
| M2 | MoE-Quant W8A8（`--bits 8`） | MoE；工程可做 | **不是**「纯/裸 W4A8」；见 `13` |
| G3 | `--scheme FP8_TO_BF16` | block FP8 等 | 解包，非量化 |
| P→Q | preprocess 后再走 L1/E1/M* | 满足 `10` 对应 transform 条件 | Dense 精度升级优先 quarot |

> **SlimQuant** 不列入。MoE W4A8 术语与推荐纪律 **只引用** [`13` §3.1](13-ext-moe-quant.md)，此处不复述。

---

## 阶段 C：是否 preprocess

先查 `10` 的 **可开条件**；不满足则标「不可开该 transform」，禁止在不满足条件时强制启用。

| 信号 | 倾向 |
|------|------|
| Dense：llmc/脚本后 HumanEval pass@1 掉点超过当前模式门槛，且 QuaRot 条件满足 | **建议 quarot** |
| MoE：脚本后 HumanEval pass@1 掉点超过当前模式门槛 | 按条件在 quarot / AWQ / Smooth 中自适应选择 |
| 已有同模型/客户确认变体的 preprocess（`has_preprocess`）且 `10` 条件仍满足 | **建议**复用该 recipe（须先 `check_recipe`） |
| 只要快速试通、尚未量化 | 可选 / 先不建议 |
| 已量化或只要解包（G3） | 不建议 |
| 条件不满足（见 `10`） | **跳过该 transform**，改其它精度升级档 |

输出一句：**建议 | 可选 | 不建议 | 有限** + 拟用 transform + 理由 + recipe 状态（须可执行，禁止使用无法验收的程度副词）。

---

## 阶段 D：主推荐（按匹配度列出供客户选）

本阶段给出供确认的执行或扩展方案。

1. 已适配时优先列出本次可复用的历史方案（T）。历史规格和本次请求不同的条目可用作适配参考。
2. 无可复用历史时，先应用规模门禁（Z），再读 [06 方法对照](06-method-model-map.md) 并运行评分。把用户明确指定的位宽、粒度、层范围、算法和部署后端当作执行条件。逐项核对候选实际产物，只对符合这些条件的已有候选按分排序。评分器的目标加分和文件名命中仅提供线索。

```bash
python3 <Pilot量化Skill>/scripts/score_quant_methods.py --model <HF目录> --quant-root <执行工程> --target <auto|fp8|int8|w4|w4a8>
```

3. **Dense** 先查本模型和同布局变体的 examples 与模板。仅有同族脚本时，参考其层选择、保留规则和张量布局。如果通用后端可表达目标，从加载、recipe、模板或 `ignore` 补最小缺口（`11`）。确需逐张量转换、特殊布局或打包时，参照结构与格式最接近的 examples 扩展脚本，复用已有转换和打包逻辑。
4. **MoE** 同时查 examples 和 MoE-Quant 的已验证运行入口。核对独立或 fused 专家、routed/shared experts、attention 的位宽，以及量化到 pack 的映射。RTN 仅缺层映射、保留规则或打包时，扩展原转换逻辑。目标需要数据集校准的 GPTQ 时，优先核对 MoE-Quant adapter、位宽范围和 pack 能力。有适用 adapter 时复用并补运行配方。缺少模型支持时，借鉴同布局 adapter，补识别、checkpoint key 映射、逐层位宽/ignore、校准和打包契约并注册（`13`）。
5. 给出匹配的历史或通用入口，或写清扩展方案的参考脚本、差异、改动点和验证方式。说明后端、层范围、保留层、校准数据、资源和输出格式。只有一条符合要求时，说明该路径及依据。未经实际验证的能力标为待冒烟。

用户已经指定具体方案、或在菜单中确认后，按 E 继续。具体代码实现和工作目录由 Agent 在任务范围内决定。若需要改变用户已指定的交付要求，先确认变更。

---

## 阶段 E：确认之后

1. 扩展任务在基于实际执行版本的可写任务分支或 checkout 实施。按需修改 `one-click-quant` 的 recipe、模板、转换脚本、MoE-Quant adapter、registry 或运行入口。模型差异优先放进扩展点。涉及共享代码时，限定到该缺口并验证已有路径。preprocess 先运行 `check_recipe.py`。
2. 新入口先用代表性层或同结构 mini 冒烟，确认加载、模块命中、校准（如需要）、量化位宽与粒度、保留层和打包。目标范围包含不同层布局时，覆盖相关布局。冒烟通过后按 `01` → `02` → `03` 全量运行，MoE-Quant 按 `13` 完成 quant 和 pack。
3. 对最终候选执行 `check_artifact.py`，再对照请求检查目标模块、量化权重的 dtype 和布局、scale 形状、保留层及配置。记录模型版本、实际代码版本、配方入口和可复跑命令。
4. 按 `04` §2.1 生成角色级量化覆盖汇总并纳入报告。逐权重明细按需导出。
5. 按 `04` §3.2 完成同口径原版基线对比。产物校验通过且 **HumanEval pass@1 满足当前模式门槛** 才交付达标权重。超线按 F 或 `05` 处理并复测。评测受阻时保留候选和阻塞原因，状态为待验证。

---

## 与其它文档

| 文档 | 职责 |
|------|------|
| **`00`（本文）** | 总流程；适配；Z/超大；**D 选定首选方案**；**F 升级**；菜单/自提 |
| **`06`** | 强制打分展示 + scheme 语义 + 导航快照 |
| **`07`** | 打分开发文档（改分 / key / 冒烟） |
| `02`/`03` | 确认后的准备与命令（不另行规定首选方案优先级） |
| `10` | preprocess + transform 可开条件 |
| `11`/`13` | scheme 扩展；**MoE W4A8 术语唯一正文** |
| `04`/`05` | 产物契约、覆盖呈现（§2.1）、HumanEval 验收、精度排查 |
| `20`/`22` | `--analysis` / AutoQuantize |
| `SKILL` | 仓库级硬门禁 / 红线 / 通过标准 |
