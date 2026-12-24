# 预处理、校准与精度验收

## 通用子图与数值契约

AWQ-SSZ 和 SmoothQuant 共用 `transforms.subgraph.Subgraph` 图描述。适配器
通过 `build_norm_linear_map`、`build_linear_pairs`、`resolve_up_down` 和
`build_ov_pairs` 声明依赖，当前统一支持 `norm-linear`、`linear-linear`、
`up-down`、`ov`、`non-fusion` 五类图。`non-fusion` 需要在线执行器提供
`ctx.extras['nonfusion_scale_sink']`，离线静态导出会明确报错，避免把不可表达的
输入补偿写成错误的权重。

Kimi-K3.1-Pro 在线配方沿用 `kv_a_layernorm -> kv_b_proj` 的 NormLinear 映射。
只有显式选中 `kv_b_proj -> o_proj` 的 OV 配对时，才跳过对应的 NormLinear 映射，
避免重复补偿。默认配方不对 KDA 的 `f_a_proj -> f_b_proj` 额外做 LinearLinear 平滑。

`QuantSpec` 是搜索、重放和最终 pack 的单一数值定义：SSZ/RTN 返回的 code 与存储
scale 成对生成，INT4 的存储 scale 仍包含 nibble 的 `/16` 约定，INT8 QDQ 使用
`[-127, 127]`。通用 parity 测试位于 `preprocess/tests/test_subgraph_parity.py`；
应在带项目 PyTorch 环境中运行 `python -m pytest preprocess/tests/test_subgraph_parity.py`。

`fused_RTN` 继续负责逐层加载、变换和打包。Flex 搜索使用最终量化计划中的
INT4/INT8/FP8、scale 舍入策略和浮点保留范围，并直接应用评估过的 scale。
`flex_awq_ssz` 使用 per-channel SSZ 的迭代 scale 更新。最终打包器通过
`weight_quantization` 配置选择 SSZ 或 RTN，搜索与落盘保持同一组 code/scale。

例如 Kimi 的 W4A8 配置使用 `4: ssz`、`8: rtn`，`ssz_step: 10`。通用默认值是
`abs_max`。Kimi-K3.1-Pro 在线配方用同一份 `abs_mean` 统计搜索和吸收 AWQ scale，
Smooth 使用 `abs_max`。搜索误差相同时保留首个最小值，包含未缩放的基线。
显式设置 `search_statistic` 可以单独指定 AWQ 的候选搜索统计。
Kimi-K3.1-Pro 的 W4 SSZ 在当前分块的所有通道都不再改善或达到迭代上限时停止。
它保留用 FP32 scale 选出的 INT4 编码。
启用 `--round-scale-bf16` 时只舍入 scale，搜索、重放和打包均使用这对编码与 scale。

## 三种运行方式

原有 recipe 的 `use_calib_acts: false` 保留无数据快速路径。产物旁的
`preprocess_quality.json` 会明确标记 `weight_proxy`。它记录本次执行的搜索误差、
单位 scale 基线、候选参数及跳过原因，不代表整模型任务精度。

启用真实校准：

```yaml
flex_awq_ssz:
  include: ["language_model.model.layers.*.block_sparse_moe.experts.*.w3"]
  use_calib_acts: true
  min_calib_tokens: 8
  calib_missing: skip
  scale_statistic: abs_mean
  search_step: 0.05
  max_search_tokens: 0   # 0 means all retained samples
```

`calib_missing` 支持 `error`（默认）、`skip`、显式的 `proxy`。Kimi 在线 recipe 对稀疏路由专家使用 `proxy`，`skip` 保留原有 scale，
随后仍按量化计划打包；它不是把该专家保留为 BF16。低覆盖专家和跳过项需要纳入验收。
只提供 channel_max/均值向量不足以评估重建误差，真实校准模式会拒绝此类缓存。
`abs_mean` 与 `abs_max` 均支持，统计与误差评估分别使用完整采样统计及有界真实样本。
有完整统计时，`min_calib_tokens` 检查实际有效 token 数；误差搜索还必须有非空保留样本。
实际覆盖数和保留数分列报告，应给搜索保留足够样本，而非仅增加统计 token 数。

### 量化过程中自动逐层采集

显式增加 `--calib-data /path/to/calibration.jsonl`，启用在线校准。这里“在线”指量化进程内采集，
不表示线上推理服务。该选项会将本次 recipe 的 Flex 阶段设置为 `use_calib_acts: true`；
不传此选项时，`use_calib_acts: true` 的 recipe 必须提供 `--act-stats`；
`use_calib_acts: false` 的 recipe 仍可走无数据 proxy 路径。`--calib-data` 与 `--act-stats` 互斥。
CLI 支持 `text`、`messages`、`input_ids`，也兼容 `inputs_pretokenized`；逐个样本前向，
`--calib-max-samples` 是样本总数，microbatch 固定为 1。

```bash
bash examples/kimi/kimi-k31-pro/run_kimi-k31-pro.sh \
  --model /path/to/Kimi-K3.1-Pro \
  --save-dir /path/to/new-online-pack
```

该[复现脚本](../examples/kimi/kimi-k31-pro/README.md)使用 32 条 1,024 token 的原始校准样本，
默认从源模型和示例目录组装运行时代码，并设置完整的 BF16 保留规则和 W8 指定规则。

`--calib-model-code` 对 Kimi 指向包含 `modeling_kimi_linear.py`、`modeling_kimi_k3.py` 和
`configuration_kimi_k3.py` 的目录；也兼容已有 `KIMI_K31_CODE_DIR`。必须与实际 checkpoint
版本一致，不能拿 K3 模型类替代 K3.1。运行环境需有该模型代码依赖的 FLA/Triton。
`--calib-trust-remote-code` 授权 tokenizer 的自定义代码；模型执行代码来自显式选择的本地目录。

实际执行顺序：

```text
真实样本 -> embedding -> CPU 首层输入
每层：加载浮点权重 -> 同输入浮点参考
     -> 每个 Flex 阶段重新前向采集 -> 搜索/吸收 -> 同步活模型权重
     -> 最终计划下的 RTN QDQ 重放 -> 数值检查
     -> 输出及其对应状态 offload -> 打包 -> 提交恢复状态 -> 释放当前层
```

每次前向都从独立复制的当前层输入和状态开始；下一层使用 **量化重放输出及同次执行的状态**。
因此后层输入包含前层量化误差，逐层参考误差的比较基准是相同的量化前缀输入。
RTN/SSZ 重放使用最终 INT4/INT8/FP8 权重编码、scale 舍入和相应动态激活量化数学，
按行分块计算 Linear，不替换最终应落盘的浮点权重。它是浮点 QDQ 模拟，尚未调用部署内核。

可配置 `--calib-max-nrmse` 对每个样本的层输出设门槛；不配置时仍检查有限性并记录误差。
`calibration_quality.json` 包含各层/阶段模块的实际 token 数、保留样本数、搜索及跳过记录、
逐样本数值指标、加载/构造/参考/采集/变换/重放/打包的显存峰值和耗时。
这里 KL/top-1 是 hidden 通道的诊断指标，不是词表准确率或任务分数。
浮点参考来自源 checkpoint 的解包；源为 MXFP4 时，它不是未量化训练权重的 BF16 原本。
该报告在恢复时保留已经提交层的记录；`preprocess_quality.json` 仍仅列本次执行的搜索。

各变换声明需要的输入：AWQ 采集 down 输入，NormLinear Smooth 采集同输入组的一个代表，
LinearLinear/OV 采集目标输入。按这些观测目标的通道宽度预留公平样本额度，避免先执行的专家
占满预算；`max_tokens` 是上限，实际 capacity 会受字节预算约束，报告中逐模块列出。
函数式观测器在自动模式下需先用 `collector.register(name, width)` 注册，再执行采集。
采样缓存有字节上限，统计向量另计。跨层输入及 AttnRes 状态保存在 CPU，
不累计保存所有层内部激活。当前层全部必要权重仍须装入本 rank；
`--layer-budget-gb` 检查解包后的浮点大小，单 rank Kimi 全专家需要调高默认预算，
例如 `--layer-budget-gb 80`。96 GB 不是框架硬编码，长序列 Attention 的工作区仍可能成为瓶颈。

当前 Kimi 实例已验证 K3.1-Pro 的文本 prefill、无 decode cache 的 KDA/MLA/DSA、AttnRes、
单 rank 和专家 EP。其他 K3 版本必须提供对应 runtime 并完成兼容性验证，不承诺自动通用。
EP 中各 rank 使用相同样本，计算本地专家并合并结果，公共分支复制；
不沿用互不依赖的按层并行。当前明确拒绝 `--ep-layout layer`、全局 QuaRot 和
`fused.flex_on_globals`；局部 QuaRot 可与自动采集组合。专家流式前向尚未实现。
低覆盖专家仍遵守 `calib_missing`；默认报错，显式 `skip` 不会保留该专家为 BF16。

`--resume` 在提交分片时同时保存下一层输入/状态，并校验状态文件摘要。
身份校验包含实际 tokenized 输入、采样设置、recipe、计划、源文件和模型代码。
恢复必须从连续层边界开始；EP 各 rank 的已提交层边界必须一致，否则明确拒绝恢复，
需要新输出目录重跑。暂不自动修复 rank 间不一致的提交边界。

### 通用编排、模型适配和未来后端

| 位置 | 职责 |
|---|---|
| `preprocess/online/engine.py` | 阶段采集、独立状态重放、质量检查、CPU 输入/状态管理 |
| `preprocess/online/base.py` | `LayerBatch`、模型注册接口、量化后端契约 |
| `preprocess/online/data.py` | JSONL 文本/token 输入与输入身份摘要 |
| `preprocess/online/kimi.py` | 当前层构造、embedding、mask/位置、KDA/AttnRes、真实路由及 EP |
| `preprocess/fused_RTN/replay.py` | 可执行的 RTN Linear QDQ 后端 |
| `preprocess/fused_RTN/online.py` | RTN 加载/打包/恢复与通用编排的衔接 |

新增模型通过 `register_model_adapter(name, factory)` 注册，然后用 `--calib-adapter name` 选择。
适配器实现 `prepare_inputs`、`build_layer`、`forward`，按需扩展观测、权重绑定和 ownership；
不能把模型名称分支加进通用循环。状态目前用 Tensor/dict/list/tuple/标量表达，
不支持直接保存不透明可变 cache 对象。函数式专家可调用 `collector.observe(name, value, mask=...)`，
mask 由模型适配器负责与路由后的 token 对应；当前 RTN 执行后端的量化目标要求可绑定的 `nn.Linear`。
三维 fused expert 的执行适配需要后续模型 runner 提供，不能仅靠现有权重变换支持推断已支持前向。

未来 `preprocess + fused_MOE-Quant` 可复用 `OnlineCalibration` 与 `LayerReplay`，实现自己的
`QuantizationBackend.prepare(layer, replay)` 和 `execution(layer, prefix)`，并提供打包桥接。
`prepare` 能使用完整、可重复遍历的输入流安装观测器和额外前向，不受 Flex reservoir 样本上限限制。
本次没有引入 GPTQ/Hessian，也没有接入 MoE-Quant 量化主循环。

后续仍需：GPTQ 后端及桥接、更多模型 runner、多模态/decode/MTP 输入状态适配、
fused 算子的量化执行、专家流式前向、EP 不一致边界恢复、真实部署后端整模型精度验收。
SSZ 和 Kimi 全局 QuaRot 不属于本次新增能力。

## 采集缓存

先用与最终量化相同的参数导出计划（`--quant-plan-out` 只用于 `--dry-run`）：

```bash
python -m preprocess.fused_RTN \
  --model /path/to/source --save-dir /path/to/pack \
  --preprocess-recipe /path/to/recipe.yaml \
  --bits 8 \
  --dry-run --quant-plan-out /path/to/plan.json
```

能整体载入设备的浮点 Hugging Face 文本模型可使用 CLI：

```bash
python -m preprocess.collect_acts \
  --model /path/to/float-checkpoint \
  --source-model /path/to/source \
  --data /path/to/calibration.jsonl \
  --recipe /path/to/recipe.yaml --quant-plan /path/to/plan.json \
  --output /path/to/acts --device cuda:0 \
  --max-samples 32 --max-length 2048 --max-tokens 512
```

JSONL 支持 `text`、`messages` 或 `input_ids`。仅本地模型代码需要执行时加
`--trust-remote-code`。`--source-model` 用于浮点 staging 与最终源 checkpoint 路径不同的情况。
此 CLI 会在活模型上应用变换以采集下一阶段的真实输入，不导出量化权重。

两阶段预处理使用 `--alg preprocess --act-stats /path/to/acts` 读取缓存。
当原始权重为 MXFP4 时，采集时的 `--source-model` 和预处理时的 `--model` 都应指向原始权重。
单卡和多卡预处理均用原始权重的指纹校验缓存。请让源模型、输出目录和临时文件目录彼此独立，避免相互嵌套。

随后给原来的 fused 命令增加 `--act-stats /path/to/acts`，并将相应 recipe 设置为真实校准。
缓存按变换前缀命名，例如 `source.pt`、`quarot.pt`、`quarot+flex_awq_ssz.pt`。
校准与最终量化的变换顺序、量化计划和源文件版本必须匹配；新增变换后应重新采集。
无需在运行时重新根据抽样数据推导不同的 scale。

对于 Kimi 等大模型，优先使用上面的 fused 自动路径。以下离线采集 CLI 的整模型加载不适用，
也可使用外部逐层 runner 和
`ActivationCollector`/`collect_inputs` API，逐层加载与前向，不需要把整模型放入显存：

```python
from preprocess.collect_acts import ActivationCollector, collect_inputs

collector = ActivationCollector(max_tokens=512, max_bytes=256 * 1024**2)
collect_inputs(
    block, calibration_batches, collector,
    prefix="language_model.model.layers.3",
    forward=lambda module, batch: layer_forward(module, batch),
)
collector.save(
    cache_dir / "layer-3" / "quarot.pt",
    transforms=["quarot"], quant_specs=quant_specs,
)
```

`layer_forward` 由模型 runner 提供，负责 token id、mask、位置、图像和 KDA/AttnRes 状态。
每阶段需重放与当前变换一致的模型；不能复用已经被前向原地修改的 decode 状态。
目录中可同时使用 `layer-N/<stage>.pt`，fused 优先加载当前层文件，内存最多缓存两个阶段文件。
采集器限制保留的样本字节数，另有逐模块 channel 统计及小块工作内存；统计包含未被 reservoir
保留的 token。通过 `include` 控制采集范围，大模型应按层释放采集器。
对于函数式 fused experts，模型 runner 应直接调用
`collector.observe("<down_module>::expert:0", intermediate)`，分别记录真实路由后的专家输入。
常规 `nn.Linear` 自动安装 hooks；未执行的专家不会伪造样本。

`collect_stages` API 可对可驻留模型采集整个 recipe 的连续阶段，允许传入自定义 `forward`；
多模态张量与模型状态应通过 Python API 和模型专属 runner 提供。
本模块不替代模型本身的空模型构造、权重解包与层间状态编排。

## 子图与旋转能力

| 模型/子图 | 支持情况 |
|---|---|
| Norm→Linear | 所有必要消费者一同补偿，包含 BF16 分支；Kimi DSA 的 q_a norm 包含 indexer.wq_b |
| UpDown / fused gate-up | AWQ 使用最终 SSZ/RTN 计划；fused gate 半部保持不变 |
| Kimi KDA f_a→f_b、低秩 g_a→g_b | LinearLinear Smooth；全秩 gate 不构造 g_a/g_b 配对 |
| Kimi MLA、DeepSeek MLA KV→O | 显式 OV Smooth，只改变每头 value 行，key 部分保持不变 |
| Kimi KDA gated o_norm→o_proj | 不构造 OV 配对 |
| Qwen HC | 保留专用 tied 规则；真实 HC 校准及量化 wide 消费者需要模型专属子图 runner |
| Kimi 全局 QuaRot | 继续拒绝，需完整媒体/残差/状态与部署适配 |
| 连续 Linear 的局部 QuaRot | 可离线吸收，无新增推理算子；Kimi KDA 配对可使用 |

Smooth 默认处理 NormLinear、已声明的 LinearLinear。新增 OV 可显式配置：

```yaml
flex_smooth_quant:
  enable_subgraph_type: [norm-linear, linear-linear, ov]
  include:
    - language_model.model.layers.*.self_attn.kv_b_proj
    - language_model.model.layers.*.self_attn.f_a_proj
    - language_model.model.layers.*.self_attn.g_a_proj
```

OV seed 优先采用 OV 映射，不把该 seed 同时解释成 KV norm 平滑。
`exclude` 排除整个配对，避免只补偿一端。

局部旋转显式开启：

```yaml
transforms: [quarot, flex_awq_ssz, flex_smooth_quant]
quarot:
  local_only: true
  block_size: 32
  seed: 1234
```

当前由 adapter 的 `build_linear_pairs()` 声明无非线性、无其他读者的连续线性层。
局部旋转不融合全局 norm，不旋转残差/embedding；`--no-quarot` 会将其一起禁用。
普通 block Hadamard 权重乘法可按小块执行，结果与稠密矩阵路径回归比较；全局旋转矩阵
仍保留显式表示，尚未做到所有模式的隐式 FWHT。

## 数值验收

结构验证 `verify_packed` 另外检查 scale 形状、有限正值和 FP8 有限值，但不会自动证明任务精度。
对前向结果使用 `compare_outputs`、`QualityGate`、`evaluate_models`，可检查归一化误差、KL、
最大绝对误差和 top-1 一致率。阈值由模型与业务决定，门槛在每个 batch 上分别检查。

也可验收由实际推理后端导出的 logits：

```bash
python -m preprocess.quality \
  --reference /path/to/reference-logits.pt \
  --candidate /path/to/backend-logits.pt \
  --output /path/to/quality.json \
  --max-nrmse 0.01 --max-kl 0.01 --min-top1 0.99
```

这些数字仅为命令示例。参考与候选需使用相同输入、mask、位置和生成阶段；API 支持 token mask。
合入模型 recipe 前仍需独立数据集上的 PPL、任务集、长上下文、多模态、prefill/decode 和 MTP 验收。
未加入自动后端启动或整模型 PPL 调度。

## 回归与 HCU smoke

```bash
python -m pytest preprocess/tests preprocess/fused_RTN/tests -q
HIP_VISIBLE_DEVICES=0 python -m preprocess.tests.smoke_hcu \
  --model /path/to/Kimi-K3.1-Pro --output /tmp/preprocess-hcu-smoke.json
```

HCU smoke 验证 INT4/INT8/FP8 的搜索/pack 一致性，以及真实 DSA 权重和 KDA 局部旋转的
BF16 等价误差；使用合成激活，不代表整模型任务精度。
搜索数学版本已升级，旧数学版本生成的断点会拒绝继续使用，避免新旧参数混合。
`preprocess_quality.json` 的恢复运行报告只包含本次实际执行的搜索。

自动采集还提供显式前向 smoke：

```bash
HIP_VISIBLE_DEVICES=0 python -m preprocess.tests.smoke_online_kimi \
  --model /path/to/Kimi-K3.1-Pro --model-code /path/to/compatible-kimi-runtime \
  --data /path/to/real-text.jsonl --output /tmp/online-mini-check \
  --mini --local-quarot --layers 13 --length 32
```

`--mini` 使用随机小权重和真实文本，验证 KDA、DSA 和 AttnRes 边界的控制流程。
去掉 `--mini` 才使用真实 checkpoint 权重，会读取并打包指定前缀的全部专家，IO 与磁盘开销较大。
`--allocator-budget-gb` 可为验证进程限制 PyTorch 显存分配；它不是物理显存占用的完整度量。
`--max-layers`/smoke 前缀产物不能作为完整模型部署。正式验收仍需独立数据与真实推理后端。
