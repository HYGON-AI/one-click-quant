# fused_RTN 代码结构

`fused_RTN` 在一遍流程中按层加载权重，执行 preprocess 变换、RTN/SSZ，并直接写出
最终量化 checkpoint。公共流程和模型规则按以下边界组织：

```text
preprocess/
├── transforms/                  # 通用变换算法及缩放吸收
├── adapters/                    # 各架构的 UpDown / NormLinear / QuaRot 映射
├── recipes/                     # 模型及实验参数，保留现有路径
└── fused_RTN/
    ├── cli.py                   # 公共 CLI
    ├── quant_loop.py            # 公共加载、变换、RTN/SSZ、释放与并行调度
    ├── layer_flex.py            # 公共 Flex 执行器
    ├── layer_quarot.py          # 公共逐层旋转执行器
    ├── rtn.py                   # 公共 INT4/INT8/FP8 数值量化及打包
    ├── targets.py               # 公共量化计划，接受模型提供的额外叶名称/规则
    ├── layer_io.py / source.py  # 公共 checkpoint 读取
    ├── writer.py / finalize.py  # 公共分片写出、合并和元数据生成
    ├── verify.py                # 公共产物检查
    ├── models/
    │   ├── base.py              # 模型策略接口和保守默认实现
    │   ├── config.py            # 通用 HF / JSON 配置加载
    │   ├── registry.py          # 本地 adapter 注册及 MoE-Quant 回退
    │   └── qwen_flash_next.py   # Qwen Flash-Next/Qwen4 的全部 checkpoint 规则
    ├── model_adapters.py        # 旧导入路径的兼容入口
    └── tests/
        ├── test_model_policy.py # 公共接口与非 Qwen 小模型的流水线测试
        └── test_qwen4_w8a8.py   # Qwen 量化范围及融合数值测试
```

## 模型规则放在哪里

`models/qwen_flash_next.py` 集中管理该模型家族的层前缀、fused experts 布局、
INT4/INT8/BF16 规则、ngram embedding 识别、PLE/MTP 范围、压缩配置与
tokenizer 附属文件复制。只有该策略知道哪些 ngram 表可安全绕过 Flex。
Qwen4-MoE（`qwen4_moe`）默认量化 PLE key/value 与 MTP fc/o_proj；Flash-Next（`qwen4_exp`）仍按 Mixed-w4a8 忽略集。

公共调度器只调用 `FusedModelPolicy` 的接口：

| 接口/属性 | 用途 |
|---|---|
| `configure_fused_recipe(...)` | 解释和校验模型特有的 recipe 参数 |
| `additional_quantizable_leaves` | 声明额外的可量化权重叶名称 |
| `additional_quantizable_leaf_patterns` | 声明模型特有的叶名称匹配规则 |
| `protected_module_rules` | 声明必须保持源 dtype 的模块规则；优先级高于 `--force_int8` |
| `split_preprocess_keys(...)` | 返回必须共同变换的权重和可独立量化的权重 |
| `manifest_metadata()` | 提供模型专属的 dry-run / manifest 字段 |

没有专用策略的 MoE-Quant adapter 使用默认策略：不增加量化目标、不拆分变换
依赖、不添加模型专属元数据。模型不支持的 `fused` 参数会在量化前报错。
公共的 `flex_on_globals` 参数继续控制是否对全局/MTP bucket 执行 Flex。

命令行还可以用 `--protect 're:...,...'` 增加硬保护规则。保护规则会写入最终
quantization config 的 `ignore`，并在模块选择时先于 `--force_int8` 判断，防止脚本
里的宽泛匹配意外量化残差混合器、共享 head 或 router。模型 adapter 的
`protected_module_rules` 与命令行规则都会生效。

## 接入其他模型

1. 优先复用 `utils/MoE-Quant/src/models/` 已有的权重加载 adapter。若 checkpoint
   布局或压缩格式有额外要求，在 `fused_RTN/models/<family>.py` 中实现本地
   adapter，并在 `models/registry.py` 的 `LOCAL_ADAPTERS` 注册。
2. 需要 fused 特有能力时继承 `FusedModelPolicy`，通过接口声明规则，避免把模型
   名称、tensor 路径或专属开关加进 `quant_loop.py`。
3. 要执行预处理，还需在 `preprocess/adapters/<family>.py` 中提供正确的变换配对，
   并注册到 `preprocess/adapters/__init__.py`。权重加载与变换映射是两种不同职责。
4. 新增 recipe，先检查 dry-run，再用小权重验证变换等价性、整数/浮点保留范围、
   scale 形状及配置，最后进行实际推理和精度评测。

拆分变换依赖必须由模型策略明确声明。默认不会因为某个 tensor 很大就跳过它的
预处理，也不能把一个依赖组强行按内存预算拆散。

现有命令、recipe 路径和 `model_adapters` 的主要导入接口保留。
Qwen4 W8A8 的运行命令见 [Qwen 示例](../../examples/qwen/README.md)。

CPU 回归测试：

```bash
python -m unittest discover -s preprocess/fused_RTN/tests -v
```

## 中断后续跑

从首次启动起加上 `--resume`，中断后在共享盘上用相同命令重新启动。首次运行可使用空目录。
`--resume` 和 `--overwrite-save-dir` 互斥。普通模式生成的半成品没有进度记录，无法直接续跑。

- 每个 rank 独立提交全局权重或完整的一层，分片落盘后原子更新 `rank_N/progress.json`。
  `done` 中数字为已完成的层号，从 0 开始。各 rank 进度可以不同。
- 重启时检查源权重索引、文件大小和修改时间、配置、有效 recipe、量化计划、并行布局及进程数。
  变更这些设置需使用新的输出目录。已提交的分片会检查文件属性和 safetensors 头。
  只重算未提交的部分。保持运行代码和依赖版本一致。
- 同一输出目录由 rank 0 加写锁。合并阶段使用硬链接保留已提交的分片，
  文件系统须支持文件锁和同一文件系统内的硬链接。逐层提交会增加分片数量。
- 默认通过完整性检查后，`.fused_rtn.json` 的 `complete` 变为 `true`，随后清理 rank 临时目录。
  合并或校验中断也可以重跑同一命令。若指定 `--no-verify`，完成标记不代表已校验。
  `--max-layers` 仅适用于调试，不能将部分产物当作完整模型。

启动命令和校准参数见 [Kimi-K3.1-Pro 量化示例](../../examples/kimi/kimi-k31-pro/README.md)。

## 校准与数值验收

搜索现在直接使用最终量化计划的位宽、算法、scale 舍入与 FP8/INT 配置，应用评估过的确切尺度。
`flex_awq_ssz` 使用 per-channel SSZ 迭代更新，Smooth 的激活统计仍独立使用 absmax。
支持分阶段真实激活缓存、校准缺失策略、共享 Norm 的 EP 尺度同步及数值报告。
采集、可用子图、局部旋转、验收命令和当前限制见 [预处理指南](../README.md)。
数学版本升级后不能续用旧数学版本的断点；需要新建输出目录。
## 自动逐层真实校准

原命令增加 `--calib-data calibration.jsonl` 即启用量化进程内采集；它会覆盖本次 Flex
的 `use_calib_acts` 为 true，与 `--act-stats` 互斥。已启用真实激活的 recipe
必须提供其中一个校准来源；仅 `use_calib_acts: false` 的 recipe 可无数据运行。
每个变换阶段重新前向采集，并将最终 RTN/SSZ QDQ 输出和对应状态传给下一层。
汇总全部处理层和 rank 后，每个启用真实激活的 Flex 阶段都必须至少有一次搜索用到真实样本。
单个专家缺少样本时仍按 `calib_missing` 处理。若整个阶段没有搜索记录，请检查
`include`、子图类型和层范围。Kimi-K3.1-Pro 的第 0 层没有路由专家，使用默认在线配方
做小规模验证时，至少要包含第 1 层（`--max-layers 2`）。

通用编排位于 `preprocess/online/`，Kimi 是首个执行适配实例；RTN 后端只模拟量化数学，
不调用 GPTQ 或部署内核。当前 Kimi 实例已验证 K3.1-Pro 文本 prefill、单 rank/专家 EP、
KDA/MLA/DSA 和 AttnRes；其他版本需提供兼容 runtime 并另行验证。
独立按层并行、全局 QuaRot、多模态/decode/MTP、函数式 fused 量化执行和专家流式前向尚未接入。

`--calib-max-samples` 控制总样本数，逐样本执行；`--calib-max-length` 控制序列长度；
`--calib-max-tokens` / `--calib-max-bytes` 控制每阶段保留激活预算。
`--calib-max-nrmse` 是可选的逐样本层输出门槛。
`--resume` 原子提交下一层输入/状态；EP 已提交层边界不一致时拒绝恢复。
产物增加 `calibration_quality.json`，记录阶段覆盖率、搜索、数值误差及显存峰值。

完整用法、接口边界和未来 `fused_MOE-Quant` 接入说明见 [preprocess README](../README.md)。
