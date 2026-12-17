# fused_RTN 代码结构

`fused_RTN` 在一遍流程中按层加载权重，执行 preprocess 变换、RTN，并直接写出
最终量化 checkpoint。公共流程和模型规则按以下边界组织：

```text
preprocess/
├── transforms/                  # 通用变换算法及缩放吸收
├── adapters/                    # 各架构的 UpDown / NormLinear / QuaRot 映射
├── recipes/                     # 模型及实验参数，保留现有路径
└── fused_RTN/
    ├── cli.py                   # 公共 CLI
    ├── quant_loop.py            # 公共加载、变换、RTN、释放与并行调度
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
| `split_preprocess_keys(...)` | 返回必须共同变换的权重和可独立量化的权重 |
| `manifest_metadata()` | 提供模型专属的 dry-run / manifest 字段 |

没有专用策略的 MoE-Quant adapter 使用默认策略：不增加量化目标、不拆分变换
依赖、不添加模型专属元数据。模型不支持的 `fused` 参数会在量化前报错。
公共的 `flex_on_globals` 参数继续控制是否对全局/MTP bucket 执行 Flex。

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
