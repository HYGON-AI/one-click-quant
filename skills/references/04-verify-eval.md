# 阶段4 产物校验与评测

> 顺序为**产物契约 → 张量 dtype → 量化覆盖呈现（§2.1）→ 多候选 KL 快筛（§3.4）→ 入围产物 HumanEval 验收**。产物校验通过后做评测。
> 验收要求为相对约定原版基线的 HumanEval `pass@1` 掉点，普通量化 **≤ 1 个百分点**，极致量化最终候选 **≤ 2 个百分点**（§3.2）。定位掉点用 `--analysis`（`20` / `05`）。

## 1. 产物契约（目录级）

产物契约按下面四条逐项看。**只有前两条是硬门禁**，后两条按方案而定：

- `config.json`：含量化配置块，键名与内容见下节
- **权重文件二选一**，不要只认 index：
  - 多分片：`model.safetensors.index.json` + `weight_map` 里列出的**每个分片都真实存在**
  - 单分片（小模型常见，<10GB 规模）：**只有 `model.safetensors`，没有 index.json**
- tokenizer 相关文件（`tokenizer.json` / `tokenizer_config.json` / `special_tokens_map.json` 等）：
  **随源模型一起复制**，源头没有则产物也没有 —— 这种缺失不算量化失败，但下游加载会受影响，需要单独补
- llmcompressor 路径还会写 `recipe.yaml`（量化配方快照）；自定义脚本可能写 `QUANTIZATION_DONE.txt`

### 1.1 配置键与 `quant_method` 必须对得上

| 产出路径 | 配置键 | 需要核对 |
|---|---|---|
| llmcompressor（`FP8_DYNAMIC` / `W8A8` / `W4A16` / `--scheme W4A8` 等） | 通常是 `quantization_config` | compressed-tensors；`--scheme W4A8` 是 llmc 配方名，**不是** `13` 的「仅路由专家/混合」档位 |
| MoE-Quant 打包产物 | 通常是 `quantization_config` | `quant_method: compressed-tensors`；混合 W4A8 常见 `group_int4` + `group_int8`；仅路由专家则非 expert 仍为 bf16 |
| `examples/` 下手写转换脚本 | **多为 `quantization_config`**；部分脚本（如 kimi mxfp4、部分 qwen 混合精度脚本）用 `compression_config` | 各脚本自定，**以脚本实现为准**，不要按本条推断 |
| 含 `mixed_precision` 的混合精度产物 | 常为 `compression_config`（可能同时复制进 `text_config`） | `mixed_precision.{experts,w8a8_include}` 等；若双写则两处应一致；`quant_method` **以脚本写出为准** |

只看"有没有这个键"不够：**键对了但 `quant_method` 不对，说明走了另一条路线**。以本表 + 当次方案预期核对。

> **配置键名本身不是判据**：`quantization_config` 与 `compression_config` 在流通的产物里都能见到
> （不同 alg / 不同 `examples/` 脚本写不同的键）。校验脚本因此两个键都接受，但必须打印并核对 `quant_method`。

> **不要因为缺少 `model.safetensors.index.json` 就判定产物失败**：权重能装进单个分片时
> `save_pretrained` 只写 `model.safetensors`，不生成索引。按 index 判断会把正常产物误判成坏的。

`QUANTIZATION_DONE.txt` **不是 PTQ 判据**：它只由 `examples/` 下少数模型专属转换脚本写出（内含 stats JSON），
`main.py` 的任何 PTQ 主链路都不产出该文件。哪些脚本会写，以 `grep -rl QUANTIZATION_DONE --include=*.py .` 的实际结果为准，
不要记忆这份名单。

手工校验（把产物目录作为参数传进去，兼容单分片与多分片）：

```bash
python3 - "<产物目录>" <<'PY'
import glob, json, os, sys

d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json")))
has_q = "quantization_config" in cfg or "compression_config" in cfg
qkey = "quantization_config" if "quantization_config" in cfg else "compression_config"

idx_path = os.path.join(d, "model.safetensors.index.json")
if os.path.exists(idx_path):
    wm = json.load(open(idx_path))["weight_map"]
    missing = sorted({s for s in wm.values() if not os.path.exists(os.path.join(d, s))})
    print("layout: sharded  tensors=%d shards=%d missing=%s"
          % (len(wm), len(set(wm.values())), missing))
else:
    single = glob.glob(os.path.join(d, "model*.safetensors"))
    files = [os.path.basename(x) for x in single]
    missing = [] if single else ["NO WEIGHT FILE"]
    print("layout: single   files=%s missing=%s" % (files, missing))

print("quant config:", qkey if has_q else "MISSING",
      "| quant_method =", cfg.get(qkey, {}).get("quant_method") if has_q else None,
      "| format =", cfg.get(qkey, {}).get("format") if has_q else None)
print("tokenizer:", os.path.exists(os.path.join(d, "tokenizer.json")))
print("recipe.yaml:", os.path.exists(os.path.join(d, "recipe.yaml")))
PY
```

输出示例（单分片产物）：

```text
layout: single   files=['model.safetensors'] missing=[]
quant config: quantization_config | quant_method = <本方案应有的值> | format = None
tokenizer: True
recipe.yaml: True
```

判读：`missing` 必须为空；`quant_method` 必须与方案对应（对照 1.1 的表）。
部分路径即使只有一个分片也会写 `model.safetensors.index.json`，此时会打印 `layout: sharded ... shards=1`，属正常。

**优先直接跑校验脚本**（等价于上面这段手工检查，另加分片存在性与 dtype 抽样）：

```bash
python3 ./skills/scripts/check_artifact.py <产物目录> --expect-quant-method <期望值>
```

上面的 heredoc 只在脚本不可用时用；`--expect-quant-method` 省略则只报告实际值不比对。

> **适用范围（L5/C2）**：`check_artifact.py` 只用于**量化产物**
> （`main.py` PTQ / MoE-Quant 打包 / `examples/` 量化脚本的最终档）。
> 下列情况**不要**跑它当门禁：
> - `--alg preprocess` 浮点目录（无量化配置块 → 必然 FAIL；判据见 `10-ext-preprocess.md`）
> - 只改了 `config.json`、权重未变的中间手术步（先按该脚本 README 约定验）
> - 尚未写完分片的半成品目录

## 2. 张量 dtype（结构级）

```bash
python3 tools/model_xray.py --input_dir <产物目录> --output_dir <xray输出目录>
```

逐条核对**方案预期**，而不是"看起来像就行"。不同方案的落盘形态差别很大，**别用一套键名去套所有方案**：

| 方案 | 权重键名 | 权重 dtype | scale 键名 | scale dtype |
|---|---|---|---|---|
| `FP8_DYNAMIC` | `...weight` | `float8_e4m3fn` | `...weight_scale` | bf16 `[N,1]` |
| `W8A8`（per-channel INT8） | `...weight` | `int8` | `...weight_scale` | bf16 |
| `MoE-Quant` / WNA16（pack-quantized） | `...weight_packed` | **int32**（8×int4 装进 1 个 int32） | `...weight_scale` | bf16 |
| `MoE-Quant` 混合 W4A8（`group_int4`+`group_int8`） | INT4 层 `weight_packed`；INT8 层 `weight` | int32 / int8 | 配对 `weight_scale` | 多为 bf16 |
| **`mixed_precision` 混合精度** | 同一产物里**多套并存**（按分组） | 逐类核对 | 按类配对 | 按类 |

> 若配置是 `compression_config.mixed_precision.{experts, w8a8_include}` 等分组结构，
> **不能**用「全模型一个 dtype」的眼光看；分组语义与层范围以写出该产物的脚本 / README 为准。

落盘形态示例（**shape 仅示意**，以本产物 xray 为准）：

```text
# FP8_DYNAMIC / W8A8：...weight 为 fp8/int8 + ...weight_scale；ignore 层仍为 bf16
# MoE-Quant pack-quantized：...weight_packed (int32) + ...weight_scale；未量化层 bf16
```

判据：

- 该量化的层：权重 dtype 是 int8 / fp8 / int32-packed，且**必有配对 scale**
- 不该量化的层（`modules_to_not_convert` / `ignore` / `targets` 之外，以及本次配方保护的 norm、embedding 或输出头）：仍是 bf16
- 不存在残留 `weight_scale_inv`（block FP8 源格式痕迹，说明解包没做干净）
- MoE 的 K 维是否减半：int8 packed → K/2；int32 packed → K/8；纯 INT8 → K 不变。**用 `weight_shape` 或已知 `intermediate_size` 交叉验证**
- fused 3D int8 + scale 若出现在产物里，按三条不变式验收即可，并以该路径文档/脚本为准，不要凭键名形态猜路线

判据不一致 → 回阶段3 查 ignore 列表与 `targets`，不要在错的产物上做评测。

### 2.1 量化覆盖呈现（客户可见，非门禁）

> **时机**：量化产物已写出，且 `check_artifact`（§1）已通过之后。
> **目的**：让客户知道**哪些权重做了量化**，以及原精度 / 实际精度。
> **边界**：不属于 `score_quant_methods`（匹配度不出覆盖表）；**不并入** `check_artifact`（契约脚本保持精简，覆盖另脚本）。
> **不适用**：`--alg preprocess` 浮点产物（无量化结果，见 `10`）。

两层输出：

1. **默认（贴给客户）**：按角色/模块汇总表
   角色示例：`attn` / `mlp` / `visual` / `lm_head` / `embed` / `norm` / `other`
   列：角色、张量数、原 dtype（多数票）、实际 dtype/精度、是否仍浮点、是否命中 ignore
2. **按需**：全量明细 CSV/JSON（逐 weight 名），仅排查/对账时导出；**不当**默认主视图

```bash
python3 "$QUANT_SKILL/scripts/report_quant_coverage.py" \
  --src "$SOURCE_MODEL" --artifact "$QUANT_MODEL"
```

- 不加 `--detail`：只打角色汇总（stdout / Markdown 表；**仅计 `*.weight`**，避免 bias 等干扰「仍浮点」）
- 加 `--detail`：额外写出全量明细（含 bias 等）；路径告知客户即可，勿把上千行贴进主报告
- 同源模块若并存 `weight` 与 `weight_packed`：以 packed / 量化 dtype 为准（避免残留 BF16 误报）
- 脚本约定：只读 safetensors header，不加载权重；退出码 0 = 跑通（覆盖异常用 WARN 行，**不**替代 `check_artifact` 门禁）

Agent 纪律：

- 向客户默认只贴**角色汇总表**；全量明细仅在客户明确要求「逐层对账」时给文件路径
- **覆盖呈现 ≠ 精度合格**；按 §3.2 判定 HumanEval pass@1 掉点
- 「某角色仍为 BF16」常见于默认 ignore（如 `visual.*` / `lm_head` / `embed_tokens`），不等于量化失败（见 `experiences` E-18）

汇总表示例（可原样贴给客户）：

```text
# 量化覆盖汇总（角色级）
| 角色 | 张量数 | 原 dtype | 实际精度 | 仍浮点? | ignore? |
|------|--------|----------|----------|---------|---------|
| attn | … | BF16 | INT8 / … | no/partial | … |
| mlp | … | … | … | … | … |
| visual | … | BF16 | BF16 | yes | yes（常见） |
| lm_head | … | BF16 | BF16 | yes | yes（常见） |
| embed | … | … | … | … | … |
```

## 3. 量化推理与精度验收

### 3.1 回退路径：`utils/torch_infer.py`

vLLM 不可用 / 只想看生成是否退化时，用纯 PyTorch 反量化推理：

```bash
python3 -m utils.torch_infer --model <产物目录>
python3 -m utils.torch_infer --model <产物目录> --prompt "你好,1+1等于几" --max-tokens 64
python3 -m utils.torch_infer --model <产物目录> --no-dispatch
```

- `--prompt` 逗号分隔多个 prompt；不传则跑内置中英测试集
- `--no-dispatch`：`compressed-tensors` 的 `dispatch_model` 报错时使用
- `--dtype` / `--device` 可覆盖（CPU 可跑，但慢）

已知问题（遇到时**不得直接判定产物损坏**，须先核对下列情形）：

- 部分 W8A16 / `compressed-tensors` 产物的 `config_groups.*.input_activations` 为 `null` 时，
  `_print_model_info` 会 `AttributeError: 'NoneType' object has no attribute 'get'`
  （`utils/torch_infer.py`）。这是工具打印配置时的空指针，不是权重损坏；可换 GPU/`--lm-eval`，
  或等上游修（`a = gcfg.get(...) or {}`）
- 在**非目标加速器**或纯 CPU 上回退路径偶发乱码输出：**乱码 ≠ 量化失败**。
  先用 `check_artifact` + `model_xray` 核对契约与 dtype，再在目标加速器上复跑或改看 PPL

报告中记录实际使用的推理路径。快速生成冒烟完成后，再按 §3.2 验收。

#### 3.1.1 服务适配与冒烟

先读源模型 `config.json` 的 `architectures` / `model_type`，核对 `quantization_config`、目标后端的加载器与 TP 切分。已有健康服务可直接复用。有容器时使用容器里的框架和卡，有镜像时按 [01](01-env-docker.md) 准备容器。模型或权重格式加载失败时，对照当前引擎的模型注册、权重映射、scale、TP 布局和 A8 kernel 分发定位。需要开发时在任务 checkout 做最小适配，用实际 checkpoint 启动并复跑短生成，保留适配版本和日志。

```bash
python3 "$QUANT_SKILL/scripts/quant_agent.py" service --spec "$WORK/service-spec.json" --out "$WORK/service-smoke"
```

`service-spec.json` 由 Agent 按实际环境填写。命令字段统一为 `{"argv":["可执行程序","参数"],"cwd":"工作目录","timeout_seconds":600}`，`cwd` 和超时可省略。使用实际 argv，可包一层容器命令或任务脚本。

| 字段 | 取值 |
|---|---|
| `engine`, `endpoint` | `vllm` 或 `sglang`，以及服务基地址，如 `http://127.0.0.1:8000` |
| `served_model`, `model_path` | vLLM `/v1/models` 中的 `id` 和 `root`。SGLang 的 `served_model` 填 `/get_model_info` 中的 `model_path` |
| `tp`, `runtime_log` | 实际 TP 值。复用服务时提供该实例对应的日志，脚本读取 `tensor_parallel_size` 或 `tp_size` |
| `kernel_pattern` | 匹配实际分发记录的正则。验证量化推理时填写，BF16 可省略。需要请求才触发记录时提供 `warmup` |
| `start`, `startup_timeout_seconds` | 可选前台启动命令及就绪超时。端口拒绝连接才启动。启动命令需响应退出信号并负责自己的子进程或容器生命周期 |
| `warmup`, `run` | 可选命令。在核对身份后先发 warmup、再核对 TP/内核记录，然后可运行短生成、EvalScope 等任务 |

运行中只复用与预期身份一致的服务。临时启动的实例在命令退出时结束，已运行的服务留给原调用者管理。输出 `service.json`，连同启动、warmup 和请求日志作为证据。需要再使用临时服务时，将后续任务放进 `run`，或在迭代的候选配置中填写 `service`。使用本地 vLLM 进程内 KL 时由评分脚本直接加载模型，单独核验实际量化分发。

### 3.2 HumanEval pass@1 验收

量化交付必须完成 **OpenAI HumanEval 全量 164 题**，和同版本、同结构的原版模型做配对比较。每题生成一条补全，通过该题全部单测即计为通过。以基线 pass@1 减去候选 pass@1 计算绝对百分点差，使用原始题数判定。普通量化（standard）允许下降 1 个百分点，即全量 164 题最多净少通过 1 题。极致量化最终候选（extreme）允许下降 2 个百分点，即最多净少通过 3 题，少通过 4 题即超线。持平或提升均通过。[HumanEval 官方评测说明](https://github.com/openai/human-eval#usage)

1. 完成 §1–2 产物校验。分别用目标推理引擎加载原版和候选权重，提供 OpenAI 兼容的 Chat Completions 接口。冻结两侧模型身份、tokenizer、推理引擎版本、并行配置、聊天模板和思考模式，动态 A8 须核验实际内核。
2. 用 **EvalScope 原生 `humaneval`** 生成答案和运行官方单测。两侧使用同一 EvalScope 版本、`openai_humaneval` 题集快照、生成配置和判分沙箱。每题只生成一次，正式验收不截取题集。模型代码在无网络、非特权、受资源限制的 CPU 沙箱中执行。以下示例使用支持 `--sandbox` 的 EvalScope 1.13.0，API URL 为服务的 `/v1` 根地址。 [EvalScope HumanEval](https://evalscope.readthedocs.io/en/v1.13.0/benchmarks/humaneval.html) · [EvalScope Docker 沙箱](https://evalscope.readthedocs.io/en/v1.13.0/user_guides/sandbox.html)
3. 保留两次运行的配置、预测、逐题 reviews 和官方报告。确认两份报告均完成 164 题且无执行错误，再用本仓 `report_humaneval_delta.py` 从原生 `reviews/<model_id>/humaneval_openai_humaneval.jsonl` 汇总双方通过题数和掉点。升级评测工具或更改配置时重跑 BF16 和候选。

若高并发判分出现成批超时，保留已生成的答案，检查 CPU 沙箱资源。可在相同题库、解码配置和单题超时下，用 EvalScope 的 `--use-cache <原运行目录> --rerun-review --eval-batch-size 1` 重新判分。报告注明实际判分并发和超时题数。 [EvalScope 缓存与重判参数](https://evalscope.readthedocs.io/en/v1.13.0/get_started/parameters.html)

```bash
run_humaneval() {
  evalscope eval --eval-type openai_api --model "$1" --api-url "$2" \
    --api-key "${EVALSCOPE_API_KEY:-EMPTY}" --datasets humaneval --dataset-dir "$HUMANEVAL_DATASET_DIR" \
    --dataset-args '{"humaneval":{"subset_list":["openai_humaneval"],"few_shot_num":0,"shuffle":false}}' \
    --generation-config '{"temperature":0.0,"top_p":1.0,"max_tokens":4096,"seed":42}' \
    --sandbox '{"enabled":true,"engine":"docker","default_config":{"network_enabled":false,"privileged":false,"memory_limit":"512m","cpu_limit":1}}' \
    --work-dir "$3"
}
run_humaneval "$BASELINE_MODEL_ID" "$BASELINE_API_URL" "$WORK/evalscope/baseline"
run_humaneval "$QUANT_MODEL_ID" "$QUANT_API_URL" "$WORK/evalscope/quant"

# 使用各次 EvalScope 日志中记录的实际 reviews 路径；极致量化最终候选设置 QUANT_MODE=extreme
python3 "$QUANT_SKILL/scripts/report_humaneval_delta.py" \
  --mode "${QUANT_MODE:-standard}" --baseline-reviews "$BASELINE_EVALSCOPE_REVIEWS" --quant-reviews "$QUANT_EVALSCOPE_REVIEWS"
```

退出码 0 表示通过精度门槛，1 表示掉点超线，2 表示缺失题目或输入无效。超线按 `00` F 或 `05` 定位并用同口径复测。题库、后端或隔离判分受阻时标为待验证。报告保留量化覆盖角色汇总、生成设定、逐题结果、超时、数据版本及对应的产物路径。

### 3.3 WikiText PPL 诊断

需要分析语言模型误差时，可在两侧以同一口径补测 WikiText。执行工程的 `main.py --lm-eval` 封装通常固定为 vLLM + WikiText + batch 1，并要求 `HF_DATASETS_CACHE` 已有相应离线缓存。以实际执行版本为准。

```bash
python3 "$QUANT_SKILL/scripts/report_ppl_delta.py" --baseline-ppl "$PPL_B" --quant-ppl "$PPL_Q"
```

记录 PPL、ΔPPL 和 ΔNLL 时注明对应候选和评测条件。量化交付的精度结论统一取自 §3.2。

### 3.4 固定轨迹的 KL 快筛

多候选搜索中，先对每个真实打包产物测输出分布，再让入围产物跑 §3.2。单个指定配方可直接验收。使用与 PTQ 校准、选层诊断及最终 HumanEval 分开的代表性提示，让同版本原版教师生成一次回答。用生成时的原始 prompt ID 和输出 ID 拼接成 JSONL，每条形如 `{"token_ids":[18,21,37,41],"score_start":2}`，这里从下标 2 的第一个回答 token 开始评分。保留模板、特殊 token 和完整上下文。避免从生成文本重新分词。锁定轨迹哈希、教师权重指纹、词表及 ID 映射、软件版本、TP、长度和原始 logprobs 设置。TEACHER_REVISION 使用固定快照提交或已校验的分片 SHA256 清单摘要。PROTOCOL_HASH 取 tokenizer 文件哈希、模板、引擎版本、设备/TP 和运行参数清单的 SHA256。SGLang 对照服务配置取值，并锁定版本和模型路径，评分期间禁止热切换。不同候选复用同一份轨迹与缓存。

在目标海光推理环境中执行。下面的两个服务也可在同一卡上先后启动。对 vLLM 可将两处 `--endpoint URL` 换成 `--vllm --engine-options '{"tensor_parallel_size":4}'`（TP 按现场替换），直接加载各自的模型。Python ≥ 3.10。

```bash
KL="$QUANT_SKILL/scripts/score_trace_kl.py"
common=(--traces "$TRACES" --cache "$TEACHER_CACHE" --teacher-model "$TEACHER_MODEL" --teacher-id "$TEACHER_REVISION" --protocol-id "$PROTOCOL_HASH")
python3 "$KL" teacher "${common[@]}" --endpoint "$TEACHER_URL" --served-model "$TEACHER_MODEL"
python3 "$KL" score   "${common[@]}" --endpoint "$QUANT_URL" --served-model "$CANDIDATE"
```

按教师强制方式在同一前缀预测下一个 token。默认取教师概率最高的 128 个 ID，候选查询这些 ID 的原始 logprob，剩余词表合为一桶。尾桶设置 `1e-7` 的数值下限并重新归一化。每个位置计算 `Σ p × (log p − log q)`，对全部有效回答 token 等权平均，单位 nat/token。数值越低，候选在这批前缀上越接近教师。只比较同协议的结果，无通用 KL 及格线。教师自比应接近 0，先用短轨迹核对位置、服务身份和分布再批量评分。

SGLang 需支持输入 top-logprobs 和指定 ID 的输入 logprobs；按 `--block-size` 分块查询。支持 `prompt_logprob_token_ids` 的 vLLM 版本可在一次 prefill 中直接收集每个位置的教师 ID。旧版自动走兼容路径（插件有接口但未实现时可显式传 `--vllm-compat`），首次取候选前 K 个，缺失的教师 ID 以相同前缀追加该 ID，批量读取其真实 prompt logprob；可调大 `--probe-k` 减少补查，若缺失 ID 多，兼容路径的实际耗时可能明显增加。固定原始概率、关闭影响概率的 logits 处理器，测量实际 token 数及耗时。端点不返回所需概率、候选跑到浮点回退或无可比教师时，记下阻塞。对普通配方仍可直接做同口径 HumanEval；极致搜索缺少目标后端证据则标为待验证。

在 KL 与客户目标的非劣候选上，用另一小组固定提示自由生成长答案，记录重复、截断、不能结束和输出退化，再对入围模型跑全量 HumanEval。主模型上的 KL 覆盖主模型 logits；草稿模块另测真实推测解码路径。报告注明缓存指纹、K、计分 token 数、KL、耗时、长生成检查及最终任务分数。[QDA 的候选评价与长生成检查](https://arxiv.org/html/2611.23388v1#S4.SS2)

#### 逐轮改配方与选优

极致量化走 [Loop_Optimization](../../utils/Loop_Optimization/README.md)，按目标负载加权算子耗时和精度验收选优。下面的 round 接口用于独立对照与旧实验复现。

按任务目标选择一项变化，例如保留层、权重量化算法、校准回答来源、裁剪或 scale。复用原来的 KL 轨迹与教师缓存。校准答复对比可用下一节的配对工具。

```bash
python3 "$QUANT_SKILL/scripts/quant_agent.py" round --spec "$WORK/round-01.json" --out "$WORK/round-01"
```

Agent 将本轮参数写成 JSON，并保存实际配方及数据路径。命令对象沿用 §3.1.1。

| 字段 | 取值 |
|---|---|
| `incumbent`, `candidate` | 各含 `artifact`（权重绝对路径）、`served_model`、`recipe`（同一组顶层字段，只改一项）和 `score` 命令（argv 中显式包含 `served_model`）。复用服务或临时启服务时附上各自的 `service` 对象 |
| `build`, `check` | 候选的构建和检查命令，都在 argv 中指定同一个新产物路径。`check` 调用 `check_artifact.py`，按本轮范围结合 `report_quant_coverage.py` 对账 |
| `repeats`, `min_kl_gain` | 两侧评分次数（默认各 2 次），以及更换参考方案所需的最小 KL 改善（默认 0 nat/token） |

`score` 复用本节的 `score_trace_kl.py score`。SGLang 可用 `service` 和 `--endpoint` 配合。vLLM 进程内评分用 `--vllm`，`served_model` 填权重目录，此时省略 `service`。已有其他目标服务的评分器可复用同一 JSON 输出契约，记录实际后端配置。单个候选只需要一次构建，评分重复使用同一产物。必须匹配教师缓存、轨迹、评分口径与模型身份。默认精度修复模式下，新候选最差一次 KL 仍比参考最好一次低，且差值超过 `min_kl_gain`，才替换参考。`result.json` 记录改动、所有 KL 值、赢家与评分口径，配套目录含构建、检查、服务和逐次评分日志。失败时沿用已有参考。按用户预算迭代，清理前先保存证据。最终交付仍按 §3.2 验收。

**热点扩围模式。** 在 round JSON 中单列 `"expansion": {"objective": "payload_bytes", "max_kl_regression": 0.001}`。示例容差单位为 nat/token；在实验前按同配置重复测量波动与任务要求确定容差。与 `min_kl_gain` 二选一。脚本比较两侧真实 checkpoint 的张量载荷。候选最差 KL ≤ 参考最好 KL + 容差，且载荷严格减少，才入围。

速度目标改用 `latency_ms`（越低越好）或 `throughput_tokens_s`（越高越好）。两侧各提供 `measure` 命令，argv 含对应 served_model，在相同负载上关闭 profiler 并重复测量。命令标准输出一个 JSON 对象，例如 `{"served_model":"candidate-id","metric":"latency_ms","value":14.2,"protocol":"<负载与测量配置指纹>"}`，保存原始 benchmark 日志。两侧协议须相同，metric 使用同一种统计量。入围结果只用于安排正式验收；组合后仍按原版验收精度、按已达标普通参考复核收益。历史草稿实验见[兼容说明](../../utils/Loop_Optimization/LEGACY.md)。

### 配对校准原始回答和 BF16 回答

比较校准语料时，先用目标 tokenizer 准备训练侧的 JSONL。每行提供非空的 `prompt` 和 `original` token ID 数组。同一前缀用于原始回答和 BF16 生成回答，校准提示不进入 KL 留出或 HumanEval。

```bash
python3 "$QUANT_SKILL/scripts/pair_calibration_answers.py" \
  --input "$CALIBRATION_TOKENS" --output "$PAIRED_CALIBRATION" \
  --endpoint "$BF16_COMPLETIONS_BASE_URL" --served-model "$BF16_MODEL" \
  --teacher-id "$BF16_REVISION"
```

服务使用支持返回原始 token ID 的 vLLM completions 接口。输出 `pairs` 中每条记录包含 `prompt`、`original`、`bf16`。两种回答裁到同一 token 长度，底层量化适配器分别拼接前缀和各自回答。保留输入与输出指纹、教师版本和 token 预算。调整校准回答来源时沿用同一配方、位宽和层范围。

### 迭代候选清理

用户授权清理后，先保存每轮配方、结果及保留决定，并结束淘汰候选的服务。按任务维护的实际路径显式传入已淘汰的权重和部署视图。当前最优、在跑或待验收的候选及下一轮复用的目录都加入保留名单。每项均可重复传入。保留日志和校准记录。

```bash
python3 "$QUANT_SKILL/scripts/prune_quant_candidates.py" --workspace "$RUN_DIR" \
  --candidate-root "$CANDIDATE_ROOT" --candidate-root "$VIEW_ROOT" \
  --keep "$BEST_MODEL" --keep "$BEST_VIEW" \
  --discard "$RETIRED_MODEL" --discard "$RETIRED_VIEW" > "$CLEANUP_LOG"
```

脚本校验所有淘汰路径后再删除，仅处理候选根目录的直接子目录或部署软链接。保留权重与其部署视图引用的路径受保护。可以用 `--dry-run` 查看计划，重复执行时记录已不存在的目录。清理失败时保留当前最优并报告未清理的路径。

## 4. 评测对比基线的纪律

- 基线使用同版本、同结构、同层数的约定原版。原生 MXFP4/FP8 报告注明实际格式，明确要求 BF16 对照时使用真实同版本 BF16。mini 冒烟只能比较自己的同结构基线。
- 复用历史基线时，核对模型、题库、prompt、采样、后端和评分设置一致。评测路径改变后，重新跑两侧。
