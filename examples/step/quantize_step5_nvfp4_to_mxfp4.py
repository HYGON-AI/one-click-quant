# SPDX-License-Identifier: Apache-2.0
"""
Step-5-Preview NVFP4 (ModelOpt 0.47) -> MXFP4 (compressed-tensors) 转换脚本

默认: 层 3-87 的融合路由专家 `model.layers.N.moe.{gate,up,down}_proj` (NVFP4, 3D [E, N, K/2]):
  源:  <p>.weight          uint8    (E, N, K/2)  E2M1 打包, 低 4 位 = 偶数下标元素
       <p>.weight_scale    fp8 e4m3 (E, N, K/16)
       <p>.weight_scale_2  fp32     (E,)
       <p>.input_scale     fp32     (E,)
  目标: <p>.weight_packed  uint8    (E, N, K/2)
       <p>.weight_scale    uint8    (E, N, K/32)  E8M0 = 无偏指数 + 127
  weight_scale_2 / input_scale 丢弃。

可选开关:
  --quant-tail-experts  层 88-90 的 BF16 融合专家 -> MXFP4 (同上输出格式)
  --quant-mtp           MTP 层 92-94 的 dense MLP (gate/up/down_proj, BF16 2D) -> MXFP4
                        (实测这三层没有 MoE 专家, 只有 dense MLP)
  --attn-fp8            q/k/v/g/o_proj (BF16) -> FP8-E4M3 channelwise (per-output-channel, 对称),
                        <p>.weight (F8_E4M3 (N,K)) + <p>.weight_scale (F32 (N,1)), 反量化 = w * scale
                        落盘约定仿照 quantize_deepseek_v4_1_flash_mixed_int4_int8.py 的 INT8 channelwise
                        (weight + weight_scale fp32 (N,1), config 组显式 format, 动态 per-token 激活)。
                        注意: 该参考脚本只读取 FP8 (源为块缩放 + 裸 .scale), 从不写 FP8 权重,
                        所以 FP8 这一档是按其 INT8 约定类推, 不是已验证格式。
                        MTP 层的 attention 仅在同时开 --quant-mtp 时处理。
                        DSA 层 (带 sparse_indexer 的 23 层: 3,7,...,91) 的 q/k/v/g_proj 不量化, 只量化 o_proj:
                        vLLM 在这些层把 q/k/v/g/sparse_indexer_* 融合成 qkv_indexer_proj, 源码硬性要求其不可量化
                        (Step5FusedQKVIndexerLinear), 且 compressed-tensors 要求融合层各分片同进同出。
                        非 DSA 层的 qkvg_proj 可量化, g_proj 必须与 q/k/v 同量化。
                        sparse_indexer_* / ssmax_s / norm 始终不动。

其余张量原样透传。

MXFP4 公式 (对齐已验证的 quantize_qwen3_8_flash_next_nvfp4_to_mxfp4.py, 即 vLLM mxfp4_quantize):
    amax'     = (bits(amax) + 0x200000) & 0x7F800000         # 尾数 >= 1.75 进位
    scale_exp = clamp(floor(log2(amax')) - 2, -127, 127)
    code      = E2M1 round-to-nearest-even(v / 2^scale_exp), 饱和 +-6
NVFP4 反量化: value = e2m1(nibble) * weight_scale * weight_scale_2

这是二次量化 (NVFP4 -> FP32 -> MXFP4), 无 BF16 原值时无法避免。误差统计常开, 结束时按类别打印
rel_MSE / SQNR: 它是 MXFP4 相对 NVFP4 反量化值的**额外**误差, 不是相对原始 BF16 的总误差。

config: MXFP4 组声明 W4A4 (动态 MXFP4 激活; 仅 config, 不影响权重字节, 运行时实际计算由 vLLM 后端决定)。
targets 匹配的是 vLLM 合成名 `{RoutedExperts 前缀}.0.{gate|up|down}_proj` (见 build_compression_config)。

并行 (与 quantize_deepseek_v4_1_flash_mixed_int4_int8.py 的 --device/--gpu-ids/--workers 一致):
  --device auto (默认: 有 GPU 就用, 否则 CPU) / cpu / cuda; --gpu-ids 指定用哪几张卡 (默认全部可见 GPU);
  --workers 默认 min(GPU 数, 待转分片数), 以分片为单位 spawn 多进程, 每个任务绑定一张 GPU。
  共享机器上务必显式 --gpu-ids (例如 vLLM 服务占着 0-3 时用 --gpu-ids 4,5,6,7)。
  每个 worker 在内存里攒完整个输出分片 (约 4 GB), 并行度受主机内存约束。

全量转换结束后做输出校验 (verify_output, 只读 index 与 safetensors 头, 不读张量数据): 目标键集合与源 index
逐一对账 (含丢弃/改名), 转换模块的 dtype/形状, 以及没有残留 weight_scale_2 / input_scale。
校验只依赖产物, 不依赖转换时的计数器, 所以断点续跑 (跳过已有分片) 同样适用。

已验证 (容器内真实 vLLM 0.34 + 真实权重切片):
  - targets/ignore 对合成名的匹配 (CompressedTensorsConfig.get_scheme_dict), 且走 W4A4 MXFP4 MoE 分支;
  - NVFP4 反量化与 vLLM dequantize_to_dtype 一致 (最大差 1.5e-8); E8M0 scale 与 vLLM mxfp4_quantize
    逐位一致, E2M1 码仅差 +0/-0 符号位 (数值相等)。
!! 待云端验证:
  1. 转换产物能否被 vLLM/SGLang 真正加载: 融合 3D 专家 weight_packed/weight_scale 的 TP 分片、
     Cutlass MXFP4 内核在 TP=4 下的形状对齐、swiglustep 限幅 7.0 在该路径是否生效。
  2. attention FP8 的 compressed-tensors config 组 (float-quantized, channel 权重 + 动态 per-token FP8 激活)
     以及 vLLM 对融合层的 partial-ignore 约束 (已在真实 vLLM should_ignore_layer 下验证 ignore 规则不报错;
     非 DSA 层 qkvg_proj 的 FP8 权重/scale 实际加载与精度尚未验证)。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import time
from dataclasses import dataclass

import torch
from safetensors.torch import safe_open, save_file

FP4_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
NVFP4_GROUP = 16
MXFP4_GROUP = 32
MX_ELEM_OFFSET = 2  # floor(log2(6.0))
E4M3_MAX = 448.0
EXPERT_CHUNK = 8  # 每次处理的专家数, 控制显存

RE_NVFP4 = re.compile(r"^(model\.layers\.\d+\.moe\.(?:gate|up|down)_proj)\.(weight|weight_scale|weight_scale_2|input_scale)$")
SCALE_LEAVES = ("weight_scale", "weight_scale_2", "input_scale")
RE_TAIL = re.compile(r"^model\.layers\.(88|89|90)\.moe\.(gate|up|down)_proj\.weight$")
RE_MTP_MLP = re.compile(r"^model\.layers\.(92|93|94)\.mlp\.(gate|up|down)_proj\.weight$")
RE_ATTN = re.compile(r"^model\.layers\.(\d+)\.self_attn\.(q|k|v|o|g)_proj\.weight$")
RE_DSA = re.compile(r"^model\.layers\.(\d+)\.self_attn\.sparse_indexer_q\.weight$")


def detect_dsa_layers(names):
    """带稀疏索引器的层 (DSA 层)。vLLM 在这些层把 q/k/v/g/sparse_indexer_* 融合成 qkv_indexer_proj, 且硬性要求不可量化。"""
    return frozenset(int(m.group(1)) for k in names if (m := RE_DSA.match(k)))

EXPECTED_NVFP4_MODULES = 85 * 3  # 层 3-87 x (gate, up, down); 与源 index 不符时只告警


@dataclass(frozen=True)
class ConvOptions:
    """三个可选开关 (可 pickle, 供 spawn 多进程 worker 使用)。"""

    quant_tail_experts: bool = False
    quant_mtp: bool = False
    attn_fp8: bool = False
    dsa_layers: frozenset = frozenset()   # 由 detect_dsa_layers(源 weight_map) 得到; attn_fp8 时这些层的 q/k/v/g 不量化


_TABLE_CACHE: dict[torch.device, torch.Tensor] = {}


def _table_on(device):
    if device not in _TABLE_CACHE:
        _TABLE_CACHE[device] = FP4_TABLE.to(device)
    return _TABLE_CACHE[device]


def record(errs, cat, ref, dq):
    """累计 [误差平方和, 参考能量]。errs 由各分片/进程各自持有, 由调用方合并 (spawn 多进程下不能共享全局)。"""
    s = errs.setdefault(cat, [0.0, 0.0])
    s[0] += float(((ref - dq) ** 2).sum())
    s[1] += float((ref ** 2).sum())


# --------------------------------------------------------------------------- #
# 编解码 (支持任意前导维度, 最后一维为 K)
# --------------------------------------------------------------------------- #

def unpack_fp4_nibbles(packed):
    """uint8 (..., K/2) -> 码值 int64 (..., K); 低 4 位为偶数下标元素。"""
    assert packed.dtype == torch.uint8, f"expect uint8, got {packed.dtype}"
    return torch.stack([packed & 0x0F, (packed >> 4) & 0x0F], dim=-1).flatten(-2).long()


def dequant_nvfp4(packed, weight_scale, weight_scale_2):
    """(E,N,K/2) U8, (E,N,K/16) E4M3, (E,) fp32 -> FP32 (E,N,K)。"""
    values = _table_on(packed.device)[unpack_fp4_nibbles(packed)]
    E, N, K = values.shape
    assert weight_scale.shape == (E, N, K // NVFP4_GROUP), (tuple(weight_scale.shape), (E, N, K // NVFP4_GROUP))
    scale = weight_scale.float().repeat_interleave(NVFP4_GROUP, dim=-1)
    return values * scale * weight_scale_2.float().reshape(E, 1, 1)


def compute_e8m0_exponent(amax):
    """amax fp32 -> 无偏 scale 指数 (int32), 钳位 [-127, 127]。amax==0 -> -127。"""
    bits = amax.float().contiguous().view(torch.int32)
    rounded = (bits + 0x200000) & 0x7F800000
    return (((rounded >> 23) - 127) - MX_ELEM_OFFSET).clamp(-127, 127)


def float_to_e2m1_codes(x):
    """FP32 (已除以 scale) -> E2M1 4-bit 码 (uint8, 含符号位), RNE, 饱和到 6。"""
    a = x.abs().clamp(max=6.0)
    code = (
        (a > 0.25).to(torch.uint8) + (a >= 0.75).to(torch.uint8)
        + (a > 1.25).to(torch.uint8) + (a >= 1.75).to(torch.uint8)
        + (a > 2.5).to(torch.uint8) + (a >= 3.5).to(torch.uint8)
        + (a > 5.0).to(torch.uint8)
    )
    return code | ((x < 0).to(torch.uint8) << 3)


def quantize_mxfp4(w):
    """FP32 (..., K) -> (weight_packed uint8 (..., K/2), weight_scale uint8 (..., K/32))。"""
    *lead, K = w.shape
    assert K % MXFP4_GROUP == 0, f"K={K} not divisible by {MXFP4_GROUP}"
    wg = w.float().reshape(*lead, K // MXFP4_GROUP, MXFP4_GROUP)
    exp = compute_e8m0_exponent(wg.abs().amax(dim=-1))
    inv_scale = torch.pow(2.0, (-exp).float()).unsqueeze(-1)
    codes = float_to_e2m1_codes(wg * inv_scale).reshape(*lead, K)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    return packed, (exp + 127).to(torch.uint8)


def dequant_mxfp4(packed, e8m0):
    values = _table_on(packed.device)[unpack_fp4_nibbles(packed)]
    scale = torch.pow(2.0, e8m0.float() - 127.0).repeat_interleave(MXFP4_GROUP, dim=-1)
    return values * scale


def quantize_fp8_channelwise(w):
    """BF16 (N,K) -> (F8_E4M3 (N,K), scale F32 (N,1), 反量化值 FP32)。
    与参考脚本 quantize_int8_channelwise 同构: scale = abs_max / qmax, clamp(min=1e-12)。"""
    assert w.ndim == 2, f"expect 2D tensor, got {tuple(w.shape)}"
    wf = w.float()
    scale = (wf.abs().amax(dim=1, keepdim=True) / E4M3_MAX).clamp(min=1e-12)
    w8 = (wf / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return w8, scale.float().contiguous(), w8.float() * scale


# --------------------------------------------------------------------------- #
# 分片转换
# --------------------------------------------------------------------------- #

def plan_action(name, dtype, args):
    # 先判层 88-90 的 BF16 专家: 其张量名 (moe.*_proj.weight) 同样命中 RE_NVFP4, 不能让后者先返回
    if args.quant_tail_experts and RE_TAIL.match(name) and dtype == "BF16":
        return "bf16_expert"
    m = RE_NVFP4.match(name)
    if m:
        return "drop" if m.group(2) in SCALE_LEAVES else ("nvfp4" if dtype == "U8" else "copy")
    if args.quant_mtp and RE_MTP_MLP.match(name) and dtype == "BF16":
        return "mtp_mlp"
    m = RE_ATTN.match(name)
    if m and args.attn_fp8 and dtype == "BF16" and (int(m.group(1)) <= 91 or args.quant_mtp):
        # DSA 层的 qkv_indexer_proj 不可量化 (vLLM Step5FusedQKVIndexerLinear 会直接报错), 故 q/k/v/g 保持 BF16;
        # o_proj 是独立的 RowParallelLinear, 照常量化。非 DSA 层的 qkvg_proj 允许量化, 但 g_proj 必须与 q/k/v 同量化。
        if m.group(2) != "o" and int(m.group(1)) in getattr(args, "dsa_layers", frozenset()):
            return "copy"
        return "attn_fp8"
    return "copy"


def _mx_chunks(sl, device, cat, errs, deq_fn=None):
    """对 3D 切片按专家分块量化, 返回 (packed, scale) CPU 张量。"""
    E, N, Kdim = sl.get_shape()
    K = Kdim * 2 if deq_fn else Kdim
    packed = torch.empty(E, N, K // 2, dtype=torch.uint8)
    scale = torch.empty(E, N, K // MXFP4_GROUP, dtype=torch.uint8)
    for e0 in range(0, E, EXPERT_CHUNK):
        e1 = min(E, e0 + EXPERT_CHUNK)
        ref = deq_fn(e0, e1) if deq_fn else sl[e0:e1].to(device).float()
        p, sc = quantize_mxfp4(ref)
        record(errs, cat, ref, dequant_mxfp4(p, sc))
        packed[e0:e1], scale[e0:e1] = p.cpu(), sc.cpu()
    return packed, scale


def convert_shard(src_path, dst_path, args, device):
    """转换一个分片, 返回本分片的误差统计 {类别: [误差平方和, 参考能量]}。args 只需 quant_* / attn_fp8 三个属性。"""
    errs: dict[str, list[float]] = {}
    with safe_open(src_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        actions = {k: plan_action(k, f.get_slice(k).get_dtype(), args) for k in keys}
        if all(a == "copy" for a in actions.values()):
            # 先拷到 .tmp 再 replace: 直接 copyfile 中断会留下被截断的分片, 而续跑逻辑会把它当成已完成而跳过
            tmp = dst_path + ".tmp"
            shutil.copyfile(src_path, tmp)
            os.replace(tmp, dst_path)
            return errs
        out = {}
        for k in keys:
            act = actions[k]
            if act == "drop":
                continue
            if act == "copy":
                out[k] = f.get_tensor(k)
                continue
            base = k[: -len(".weight")]
            if act == "nvfp4":
                sl, ssl = f.get_slice(k), f.get_slice(base + ".weight_scale")
                g2 = f.get_tensor(base + ".weight_scale_2").to(device)
                if ssl.get_dtype() != "F8_E4M3" or tuple(g2.shape) != (sl.get_shape()[0],):
                    raise TypeError(f"{base}: scale dtype/shape 异常 {ssl.get_dtype()} {tuple(g2.shape)}")
                fn = lambda a, b: dequant_nvfp4(sl[a:b].to(device), ssl[a:b].to(device), g2[a:b])
                out[base + ".weight_packed"], out[base + ".weight_scale"] = _mx_chunks(sl, device, "NVFP4->MXFP4 experts(3-87)", errs, fn)
            elif act == "bf16_expert":
                out[base + ".weight_packed"], out[base + ".weight_scale"] = _mx_chunks(f.get_slice(k), device, "BF16->MXFP4 experts(88-90)", errs)
            elif act == "mtp_mlp":
                ref = f.get_tensor(k).to(device).float()
                p, sc = quantize_mxfp4(ref)
                record(errs, "BF16->MXFP4 MTP dense mlp", ref, dequant_mxfp4(p, sc))
                out[base + ".weight_packed"], out[base + ".weight_scale"] = p.cpu(), sc.cpu()
            elif act == "attn_fp8":
                w = f.get_tensor(k).to(device)
                w8, s, dq = quantize_fp8_channelwise(w)
                record(errs, "BF16->FP8 channelwise attention", w.float(), dq)
                out[k], out[base + ".weight_scale"] = w8.cpu(), s.cpu()
    tmp = dst_path + ".tmp"
    save_file(out, tmp, metadata={"format": "pt"})
    os.replace(tmp, dst_path)
    return errs


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #

def build_compression_config(args):
    # vLLM 的 CompressedTensorsMoEMethod.get_moe_method 用 f"{layer_name}.0.{gate|up|down}_proj" 合成名字去匹配 targets,
    # 运行时 layer_name 形如 model.layers.N.moe.experts[.routed_experts], 所以目标必须以 *_proj 结尾 (不是以 moe.experts 结尾)。
    # 已用容器内真实 vLLM (CompressedTensorsConfig.get_scheme_dict) 验证: 旧写法 `\.moe\.(experts|...)$` 对合成名一律返回 None。
    mx_targets = [r"re:.*\.moe\.experts\..*(?:gate|up|down)_proj$"]
    if args.quant_mtp:
        mx_targets.append(r"re:.*layers\.(?:92|93|94)\.mlp\.(?:gate|up|down)_proj$")
    groups = {
        "group_mxfp4": {
            "targets": mx_targets,
            "weights": {"dynamic": False, "num_bits": 4, "type": "float", "strategy": "group",
                        "group_size": 32, "symmetric": True, "scale_dtype": "torch.uint8", "zp_dtype": None},
            # 声明 W4A4 (动态 MXFP4 激活)。vLLM 0.34 的 get_moe_method 只看 weights 是否 MXFP4, 实际 W4A4/W4A16 由后端决定
            # (B200 上 CutlassExpertsMxfp4 即 W4A4); 此处仅让 config 与实际计算一致, 不影响权重字节。
            "input_activations": {"dynamic": True, "num_bits": 4, "type": "float", "strategy": "group",
                                  "group_size": 32, "symmetric": True, "scale_dtype": "torch.uint8", "zp_dtype": None},
            "format": "mxfp4-pack-quantized",
        }
    }
    ignore = [
        "lm_head", r"re:.*embed_tokens$", r"re:.*norm.*", r"re:.*\.moe\.gate$", r"re:.*share_expert.*",
        # 注意: Step5 把 q/k/v(/g_proj/sparse_indexer_*) 融合成 qkvg_proj / qkv_indexer_proj, vLLM 要求融合层的所有分片
        # 同进同出 (should_ignore_layer 的 partial-ignore 报错), 所以不量化注意力时必须整个 self_attn 都 ignore。
        # --attn-fp8 时: DSA 层 (qkv_indexer_proj, 源码硬性禁止量化) 的 q/k/v/g 全部 ignore, 非 DSA 层 q/k/v/g/o 全量化。
        r"re:.*sparse_indexer.*", r"re:.*layers\.(?:0|1|2|91)\.mlp\..*",
        r"re:.*eh_proj.*", r"re:.*shared_head.*", r"re:.*vision_model.*", r"re:.*vit_large_projector.*",
    ]
    if not args.attn_fp8:
        ignore.append(r"re:.*self_attn\..*")
    else:
        dsa = sorted(getattr(args, "dsa_layers", ()))
        if dsa:   # DSA 层 q/k/v/g 全部 ignore (融合层各分片必须同进同出); o_proj 不在其中, 照常量化
            ignore.append(r"re:.*layers\.(?:%s)\.self_attn\.(?:q|k|v|g)_proj$" % "|".join(map(str, dsa)))
    if not args.quant_tail_experts:
        ignore.append(r"re:.*layers\.(?:88|89|90)\.moe\..*")
    if not args.quant_mtp:
        ignore.append(r"re:.*layers\.(?:92|93|94)\..*")
    if args.attn_fp8:
        groups["group_fp8_attn"] = {
            "targets": [r"re:.*self_attn\.(?:q|k|v|o|g)_proj$"],
            "weights": {"actorder": None, "block_structure": None, "dynamic": False, "group_size": -1,
                        "num_bits": 8, "observer": "minmax", "observer_kwargs": {},
                        "strategy": "channel", "symmetric": True, "type": "float"},
            # 动态 per-token 对称激活, 写法与参考脚本 _int8_input_activations_arg 一致 (dynamic 时 observer=None)
            "input_activations": {"actorder": None, "block_structure": None, "dynamic": True, "group_size": None,
                                  "num_bits": 8, "observer": None, "observer_kwargs": {},
                                  "strategy": "token", "symmetric": True, "type": "float"},
            "output_activations": None,
            "format": "float-quantized",
        }
    return {"config_groups": groups, "format": "mixed-precision", "ignore": ignore,
            "kv_cache_scheme": None, "quant_method": "compressed-tensors", "quantization_status": "compressed"}


def write_config(src, dst, args):
    cfg = json.load(open(os.path.join(src, "config.json"), encoding="utf-8"))
    qc = cfg.pop("quantization_config", None)
    if not qc or qc.get("quant_method") != "modelopt":
        raise ValueError(f"源 config 不是 ModelOpt 量化: {None if not qc else qc.get('quant_method')}")
    cfg["quantization_config"] = build_compression_config(args)
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)


def rebuild_index(src, dst, shards):
    sizes = {"F32": 4, "BF16": 2, "F16": 2, "U8": 1, "F8_E4M3": 1}
    index = json.load(open(os.path.join(src, "model.safetensors.index.json"), encoding="utf-8"))
    wm, total = {}, 0
    for s in shards:
        with safe_open(os.path.join(dst, s), framework="pt", device="cpu") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                n = 1
                for d in sl.get_shape():
                    n *= d
                total += n * sizes[sl.get_dtype()]
                wm[k] = s
    index["weight_map"] = dict(sorted(wm.items()))
    index["metadata"] = {**index.get("metadata", {}), "total_size": total}
    json.dump(index, open(os.path.join(dst, "model.safetensors.index.json"), "w", encoding="utf-8"), indent=2)


def copy_others(src, dst):
    skip = {"hf_quant_config.json", "model.safetensors.index.json", "config.json", "SHA256SUMS"}
    for e in sorted(os.listdir(src)):
        if e in skip or e.endswith(".safetensors"):
            continue
        s, d = os.path.join(src, e), os.path.join(dst, e)
        shutil.copytree(s, d, dirs_exist_ok=True) if os.path.isdir(s) else shutil.copyfile(s, d)


# --------------------------------------------------------------------------- #
# 自检 (CPU, 小张量)
# --------------------------------------------------------------------------- #

def _ref_quantize_nvfp4(w):
    """按 ModelOpt 公式造 NVFP4 (E,N,K) 张量, 仅供自检。"""
    E, N, K = w.shape
    ws2 = w.abs().amax(dim=(1, 2)) / (6.0 * E4M3_MAX)
    blk = w.view(E, N, K // 16, 16)
    bs = (blk.abs().amax(-1) / (6.0 * ws2.view(E, 1, 1))).clamp(min=2**-9, max=E4M3_MAX).to(torch.float8_e4m3fn)
    codes = float_to_e2m1_codes(blk / (bs.float().unsqueeze(-1) * ws2.view(E, 1, 1, 1))).view(E, N, K)
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous(), bs, ws2


def _self_check():
    vals = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    assert torch.equal(float_to_e2m1_codes(vals), torch.arange(8, dtype=torch.uint8))
    assert torch.equal(float_to_e2m1_codes(-vals[1:]), torch.arange(1, 8, dtype=torch.uint8) | 8)
    assert float_to_e2m1_codes(torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 100.0])).tolist() == [0, 2, 2, 4, 4, 6, 6, 7]
    got = compute_e8m0_exponent(torch.tensor([6.0, 7.0, 1.74, 1.75, 0.0, 1e-45])).tolist()
    assert got == [0, 1, -2, -1, -127, -127], got
    torch.manual_seed(0)
    w = torch.randn(3, 16, 128)  # 3D (融合专家)
    p, e = quantize_mxfp4(w)
    assert p.shape == (3, 16, 64) and e.shape == (3, 16, 4) and e.dtype == torch.uint8
    rec = dequant_mxfp4(p, e)
    assert ((rec - w) ** 2).mean() / (w ** 2).mean() < 0.05
    assert torch.equal(dequant_mxfp4(*quantize_mxfp4(rec)), rec), "MXFP4 grid must be a fixed point"
    w = torch.randn(2, 64, 256) * 0.02
    p4, bs, ws2 = _ref_quantize_nvfp4(w)
    deq = dequant_nvfp4(p4, bs, ws2)
    e1 = ((deq - w) ** 2).sum() / (w ** 2).sum()
    mx, ex = quantize_mxfp4(deq)
    e2 = ((dequant_mxfp4(mx, ex) - w) ** 2).sum() / (w ** 2).sum()
    assert e1 < 0.02 and e2 < 0.06 and e2 >= e1 * 0.9, (float(e1), float(e2))
    wf = torch.randn(64, 384)
    w8, s, dq = quantize_fp8_channelwise(wf)
    assert w8.dtype == torch.float8_e4m3fn and s.shape == (64, 1) and s.dtype == torch.float32
    assert ((dq - wf) ** 2).sum() / (wf ** 2).sum() < 1e-2
    z8, zs, _ = quantize_fp8_channelwise(torch.zeros(2, 4))
    assert torch.isfinite(zs).all() and z8.float().abs().max() == 0
    for n, a in [("model.layers.7.moe.down_proj.weight_scale_2", "drop"), ("model.layers.7.moe.gate.weight", None),
                 ("model.layers.7.share_expert.up_proj.weight", None)]:
        assert (RE_NVFP4.match(n) is not None) == (a is not None), n
    # plan_action: 层 88-90 的 BF16 专家只有开关打开时才量化 (回归: 曾被 RE_NVFP4 抢先判为 copy)
    from types import SimpleNamespace as NS
    off = NS(quant_tail_experts=False, quant_mtp=False, attn_fp8=False)
    on = NS(quant_tail_experts=True, quant_mtp=True, attn_fp8=True)
    tail, nv = "model.layers.88.moe.gate_proj.weight", "model.layers.7.moe.gate_proj.weight"
    assert plan_action(tail, "BF16", off) == "copy" and plan_action(tail, "BF16", on) == "bf16_expert"
    assert plan_action(nv, "U8", off) == "nvfp4" and plan_action(nv, "U8", on) == "nvfp4"
    assert plan_action("model.layers.7.moe.gate_proj.weight_scale", "F8_E4M3", off) == "drop"
    assert plan_action("model.layers.92.mlp.up_proj.weight", "BF16", on) == "mtp_mlp"
    assert plan_action("model.layers.92.mlp.up_proj.weight", "BF16", off) == "copy"
    assert plan_action("model.layers.5.self_attn.q_proj.weight", "BF16", on) == "attn_fp8"
    assert plan_action("model.layers.5.self_attn.g_proj.weight", "BF16", on) == "attn_fp8"   # 非 DSA 层: g 随 q/k/v 一起量化
    dsa_on = NS(quant_tail_experts=True, quant_mtp=True, attn_fp8=True, dsa_layers=frozenset({7}))
    for sh in ("q", "k", "v", "g"):
        assert plan_action(f"model.layers.7.self_attn.{sh}_proj.weight", "BF16", dsa_on) == "copy", sh   # DSA 层不量化
    assert plan_action("model.layers.7.self_attn.o_proj.weight", "BF16", dsa_on) == "attn_fp8"
    assert plan_action("model.layers.7.self_attn.sparse_indexer_q.weight", "BF16", dsa_on) == "copy"
    assert plan_action("model.layers.92.self_attn.q_proj.weight", "BF16", NS(quant_tail_experts=0, quant_mtp=False, attn_fp8=True)) == "copy"
    assert plan_action("model.layers.92.self_attn.q_proj.weight", "BF16", on) == "attn_fp8"
    # config: mx target 命中融合名与拆分名, 不命中 router / shared expert; fp8 target 不命中 g_proj
    cfg = build_compression_config(on)["config_groups"]
    mt = [t[3:] for t in cfg["group_mxfp4"]["targets"]]
    hit = lambda pats, n: any(re.match(p, n) for p in pats)
    # vLLM 合成的匹配名: {RoutedExperts 前缀}.0.{gate|up|down}_proj (前缀带不带 routed_experts / model. 都要命中)
    for n in ("model.layers.7.moe.experts.routed_experts.0.gate_proj", "model.layers.7.moe.experts.0.down_proj",
              "layers.87.moe.experts.routed_experts.0.up_proj", "model.layers.3.moe.experts.routed_experts.0.down_proj",
              "model.layers.88.moe.experts.routed_experts.0.gate_proj", "model.layers.93.mlp.down_proj"):
        assert hit(mt, n), n
    for n in ("model.layers.7.moe.gate", "model.layers.7.moe.experts", "model.layers.7.share_expert.up_proj",
              "model.layers.7.moe.gate_proj", "model.layers.7.self_attn.q_proj"):
        assert not hit(mt, n), n
    # 层 88-90 在默认 (不量化尾部专家) 时必须被 ignore 命中, 开启开关后不得被 ignore
    ign = [t[3:] for t in build_compression_config(off)["ignore"] if t.startswith("re:")]
    ign_on = [t[3:] for t in build_compression_config(on)["ignore"] if t.startswith("re:")]
    tail_name = "model.layers.88.moe.experts.routed_experts.0.gate_proj"
    assert hit(ign, tail_name) and not hit(ign_on, tail_name)
    assert not hit(ign, "model.layers.87.moe.experts.routed_experts.0.gate_proj")
    # 融合层 qkv_indexer_proj 的所有分片必须同进同出 (vLLM should_ignore_layer 的 partial-ignore 约束):
    # 不开 attn_fp8 时, q/k/v/o/g/sparse_indexer_* 全部被 ignore
    for sh in ("q_proj", "k_proj", "v_proj", "o_proj", "g_proj", "sparse_indexer_q", "sparse_indexer_k", "sparse_indexer_z"):
        assert hit(ign, f"model.layers.3.self_attn.{sh}"), sh
    # 声明 W4A4: 4 bit float group32 动态
    ia = build_compression_config(off)["config_groups"]["group_mxfp4"]["input_activations"]
    assert ia["num_bits"] == 4 and ia["type"] == "float" and ia["group_size"] == 32 and ia["dynamic"] is True
    ft = [t[3:] for t in cfg["group_fp8_attn"]["targets"]]
    assert hit(ft, "model.layers.7.self_attn.o_proj") and hit(ft, "model.layers.7.self_attn.g_proj")
    # attn_fp8 + DSA: DSA 层 q/k/v/g/sparse_indexer 全 ignore, o_proj 不 ignore; 非 DSA 层 q/k/v/g 都不 ignore
    ign_d = [t[3:] for t in build_compression_config(dsa_on)["ignore"] if t.startswith("re:")]
    for sh in ("q_proj", "k_proj", "v_proj", "g_proj", "sparse_indexer_q", "sparse_indexer_k", "sparse_indexer_z"):
        assert hit(ign_d, f"model.layers.7.self_attn.{sh}"), sh
    assert not hit(ign_d, "model.layers.7.self_attn.o_proj")
    for sh in ("q_proj", "k_proj", "v_proj", "g_proj", "o_proj"):
        assert not hit(ign_d, f"model.layers.5.self_attn.{sh}"), sh
    _self_check_e2e()


# --------------------------------------------------------------------------- #
# 设备解析 + 多 GPU 并行 (与 quantize_deepseek_v4_1_flash_mixed_int4_int8.py 的 --device/--gpu-ids/--workers 一致)
# --------------------------------------------------------------------------- #

def _resolve_devices(device_kind, gpu_ids, workers, num_files):
    """-> (devices, effective_workers)。effective_workers<=1: 主进程顺序执行; >1: spawn 进程池。

    workers 默认 min(GPU 数, 待转分片数); 显式给更大值时, 多个进程会共用同一张卡。"""
    cuda_ok = torch.cuda.is_available()
    if device_kind == "cpu" or (device_kind == "auto" and not cuda_ok):
        return [torch.device("cpu")], 1
    if not cuda_ok:
        raise RuntimeError("--device cuda specified but torch.cuda.is_available() == False")
    n = torch.cuda.device_count()
    try:
        ids = [int(x) for x in gpu_ids.split(",") if x.strip()] if gpu_ids else list(range(n))
    except ValueError as e:
        raise RuntimeError(f"invalid --gpu-ids {gpu_ids!r}: {e}") from e
    if not ids or any(not 0 <= i < n for i in ids):
        raise RuntimeError(f"invalid --gpu-ids {ids} (visible device_count={n})")
    devices = [torch.device(f"cuda:{i}") for i in ids]
    eff = min(len(devices), max(1, num_files)) if workers is None else min(max(1, workers), max(1, num_files))
    return devices, eff


def _worker_convert_shard(task):
    """spawn worker 入口 (必须是模块顶层函数以便 pickle): 绑定一张 GPU, 转换一个分片, 返回 (分片名, 耗时, 误差统计)。"""
    src_path, dst_path, opts, gpu_id, num_threads = task
    torch.set_num_threads(max(1, num_threads))
    torch.cuda.set_device(gpu_id)
    t0 = time.time()
    errs = convert_shard(src_path, dst_path, opts, torch.device(f"cuda:{gpu_id}"))
    return os.path.basename(dst_path), time.time() - t0, errs


def _merge_errs(total, part):
    for cat, (e, r) in part.items():
        t = total.setdefault(cat, [0.0, 0.0])
        t[0] += e
        t[1] += r


# --------------------------------------------------------------------------- #
# 输出校验 (只读 index 与 safetensors 头, 不读张量数据)
# --------------------------------------------------------------------------- #

def _read_header(path):
    """safetensors 头: 8 字节小端长度 + JSON。-> {key: {dtype, shape, data_offsets}}"""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


def _load_weight_map(d):
    with open(os.path.join(d, "model.safetensors.index.json"), encoding="utf-8") as f:
        return json.load(f)["weight_map"]


def verify_output(src, dst, opts, expected_modules=EXPECTED_NVFP4_MODULES):
    """全量转换后校验产物, 不一致即 raise RuntimeError。返回统计字典。

    只依赖源/目标 index 与分片头, 不依赖转换时的计数器, 因此断点续跑 (跳过已有分片) 同样适用。
      1. 目标键集合 == 由源 index 与开关推出的期望集合 (转换模块: .weight 消失, 出现 weight_packed + weight_scale;
         weight_scale_2 / input_scale 全部消失; 其余键原样保留; attn_fp8 额外多 weight_scale)
      2. 转换模块的 weight_packed / weight_scale 在同一分片, 均为 U8, 形状 = 源形状 (K -> K/2, K/32)
      3. attn_fp8: weight 为 F8_E4M3 且形状不变, weight_scale 为 F32 (N, 1)
    """
    swm, dwm = _load_weight_map(src), _load_weight_map(dst)
    hdrs: dict[str, dict] = {}

    def info(root, shard, key):
        path = os.path.join(root, shard)
        if path not in hdrs:
            hdrs[path] = _read_header(path)
        h = hdrs[path][key]
        return h["dtype"], tuple(h["shape"])

    def strip(k):
        return k[: -len(".weight")]

    def src_info(p):
        return info(src, swm[p + ".weight"], p + ".weight")

    # 源里的 NVFP4 模块 = 带 weight_scale_2 的 moe.*_proj (层 88-90 的 BF16 专家没有 scale, 不在其中)
    nv = sorted({m.group(1) for k in swm for m in [RE_NVFP4.match(k)] if m and m.group(2) == "weight_scale_2"})
    tail = sorted(strip(k) for k in swm if opts.quant_tail_experts and RE_TAIL.match(k))
    tail = [p for p in tail if src_info(p)[0] == "BF16"]
    mtp = sorted(strip(k) for k in swm if opts.quant_mtp and RE_MTP_MLP.match(k))
    mtp = [p for p in mtp if src_info(p)[0] == "BF16"]
    attn = []
    if opts.attn_fp8:
        for k in sorted(swm):
            if plan_action(k, info(src, swm[k], k)[0], opts) == "attn_fp8":
                attn.append(strip(k))
    mx = nv + tail + mtp
    if len(nv) != expected_modules:
        print(f"[warn] 源里 NVFP4 专家模块 {len(nv)} 个, 与预期 {expected_modules} 不符, 请确认输入")

    # 1. 键集合对账
    exp = set(swm)
    for p in nv:
        exp -= {p + s for s in (".weight", ".weight_scale", ".weight_scale_2", ".input_scale")}
    for p in tail + mtp:
        exp.discard(p + ".weight")
    for p in mx:
        exp |= {p + ".weight_packed", p + ".weight_scale"}
    for p in attn:
        exp.add(p + ".weight_scale")
    got = set(dwm)
    missing, extra = sorted(exp - got), sorted(got - exp)
    if missing or extra:
        raise RuntimeError(
            f"输出键集合与期望不符: 缺少 {len(missing)} 个 (例 {missing[:3]}), 多出 {len(extra)} 个 (例 {extra[:3]})"
        )

    # 2. 转换模块的分片 / dtype / 形状
    for p in mx:
        s_pk, s_sc = dwm[p + ".weight_packed"], dwm[p + ".weight_scale"]
        if s_pk != s_sc:
            raise RuntimeError(f"{p}: weight_packed ({s_pk}) 与 weight_scale ({s_sc}) 不在同一分片")
        sd, sshape = src_info(p)
        k_full = sshape[-1] * 2 if sd == "U8" else sshape[-1]
        want_pk = ("U8", (*sshape[:-1], k_full // 2))
        want_sc = ("U8", (*sshape[:-1], k_full // MXFP4_GROUP))
        have_pk, have_sc = info(dst, s_pk, p + ".weight_packed"), info(dst, s_sc, p + ".weight_scale")
        if have_pk != want_pk or have_sc != want_sc:
            raise RuntimeError(f"{p}: 期望 packed={want_pk} scale={want_sc}, 实际 packed={have_pk} scale={have_sc}")

    # 3. attention FP8
    for p in attn:
        _, sshape = src_info(p)
        w = info(dst, dwm[p + ".weight"], p + ".weight")
        s = info(dst, dwm[p + ".weight_scale"], p + ".weight_scale")
        if w != ("F8_E4M3", sshape) or s != ("F32", (sshape[0], 1)):
            raise RuntimeError(f"{p}: 期望 F8_E4M3 {sshape} + F32 {(sshape[0], 1)}, 实际 {w} / {s}")

    return {"nvfp4_to_mxfp4": len(nv), "tail_experts_mxfp4": len(tail), "mtp_dense_mxfp4": len(mtp),
            "attn_fp8": len(attn), "src_tensors": len(swm), "dst_tensors": len(dwm)}


def _self_check_e2e():
    """CPU 端到端冒烟: 迷你 NVFP4 checkpoint -> convert_shard -> rebuild_index -> verify_output;
    再破坏 index 确认校验会报错; 同时覆盖 "整分片原样拷贝" 分支与全部可选开关。"""
    import tempfile

    assert _resolve_devices("cpu", None, None, 5) == ([torch.device("cpu")], 1)
    torch.manual_seed(1)
    E, N, K = 2, 4, 64
    t: dict[str, torch.Tensor] = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        p4, bs, ws2 = _ref_quantize_nvfp4(torch.randn(E, N, K) * 0.02)
        pre = f"model.layers.3.moe.{proj}"
        t.update({pre + ".weight": p4, pre + ".weight_scale": bs,
                  pre + ".weight_scale_2": ws2.float(), pre + ".input_scale": torch.full((E,), 0.01)})
    t["model.layers.88.moe.gate_proj.weight"] = (torch.randn(E, N, K) * 0.02).bfloat16()   # 尾部 BF16 专家
    t["model.layers.92.mlp.up_proj.weight"] = torch.randn(8, K).bfloat16()                  # MTP dense MLP
    t["model.layers.5.self_attn.q_proj.weight"] = torch.randn(8, 32).bfloat16()
    t["model.layers.92.self_attn.q_proj.weight"] = torch.randn(8, 32).bfloat16()
    t["model.layers.5.self_attn.g_proj.weight"] = torch.randn(4, 32).bfloat16()               # 非 DSA 层: 量化
    t["model.layers.7.self_attn.q_proj.weight"] = torch.randn(8, 32).bfloat16()               # DSA 层 (有 sparse_indexer_q): 不量化
    t["model.layers.7.self_attn.sparse_indexer_q.weight"] = torch.randn(8, 32).bfloat16()
    t["model.layers.7.self_attn.o_proj.weight"] = torch.randn(32, 8).bfloat16()               # DSA 层 o_proj: 量化
    t["model.layers.3.moe.gate.weight"] = torch.randn(E, 8).bfloat16()                      # router: 必须透传
    shards = {"a.safetensors": t, "b.safetensors": {"model.norm.weight": torch.ones(8)}}    # b: 全透传分片

    def run(td, tag, opts):
        d = os.path.join(td, tag)
        os.makedirs(d)
        for name, tensors in shards.items():
            convert_shard(os.path.join(td, "src", name), os.path.join(d, name), opts, torch.device("cpu"))
        rebuild_index(os.path.join(td, "src"), d, list(shards))
        return d

    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, "src"))
        wm = {}
        for name, tensors in shards.items():
            save_file(tensors, os.path.join(td, "src", name), metadata={"format": "pt"})
            wm.update({k: name for k in tensors})
        with open(os.path.join(td, "src", "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {}, "weight_map": wm}, f)
        src = os.path.join(td, "src")

        d0 = run(td, "default", ConvOptions())
        s0 = verify_output(src, d0, ConvOptions(), expected_modules=3)
        assert s0["nvfp4_to_mxfp4"] == 3 and s0["tail_experts_mxfp4"] == 0 and s0["attn_fp8"] == 0, s0
        assert "model.layers.88.moe.gate_proj.weight" in _load_weight_map(d0)         # 默认不动尾部专家
        assert not any(k.endswith(("weight_scale_2", "input_scale")) for k in _load_weight_map(d0))

        allopts = ConvOptions(quant_tail_experts=True, quant_mtp=True, attn_fp8=True, dsa_layers=detect_dsa_layers(wm))
        assert allopts.dsa_layers == {7}
        d1 = run(td, "all", allopts)
        s1 = verify_output(src, d1, allopts, expected_modules=3)
        assert (s1["tail_experts_mxfp4"], s1["mtp_dense_mxfp4"], s1["attn_fp8"]) == (1, 1, 4), s1   # l5.q, l5.g, l92.q, l7.o

        # 校验必须能抓到破坏: 少一个键 / 多一个残留 scale / 开关与产物不匹配
        idx_path = os.path.join(d0, "model.safetensors.index.json")
        good = open(idx_path, encoding="utf-8").read()
        for mutate in (lambda m: m.pop("model.layers.3.moe.gate_proj.weight_packed"),
                       lambda m: m.__setitem__("model.layers.3.moe.up_proj.input_scale", "a.safetensors")):
            idx = json.loads(good)
            mutate(idx["weight_map"])
            open(idx_path, "w", encoding="utf-8").write(json.dumps(idx))
            try:
                verify_output(src, d0, ConvOptions(), expected_modules=3)
            except RuntimeError:
                pass
            else:
                raise AssertionError("verify_output 没有发现被破坏的 index")
        open(idx_path, "w", encoding="utf-8").write(good)
        try:
            verify_output(src, d0, allopts, expected_modules=3)   # 产物是默认开关生成的, 却按全开校验
        except RuntimeError:
            pass
        else:
            raise AssertionError("verify_output 没有发现开关与产物不一致")


class _HelpFmt(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """--help 显示默认值, 同时保留 docstring 的原始排版。

    默认值为 None 的参数 (--gpu-ids / --workers / --shards) 与必填参数不追加 "(default: None)":
    它们的实际默认行为已写在各自的 help 文字里 (例如 "默认全部可见 GPU")。"""

    def _get_help_string(self, action):
        if action.default is None or action.required:
            return action.help
        return super()._get_help_string(action)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=_HelpFmt)
    ap.add_argument("--src", required=True, help="NVFP4 checkpoint 目录")
    ap.add_argument("--dst", required=True, help="输出目录 (需不同于 src)")
    ap.add_argument("--quant-tail-experts", action="store_true", help="层 88-90 BF16 专家也量化为 MXFP4")
    ap.add_argument("--quant-mtp", action="store_true", help="MTP 层 92-94 的 dense MLP 量化为 MXFP4")
    ap.add_argument("--attn-fp8", action="store_true", help="q/k/v/o_proj 量化为 FP8-E4M3 (channelwise 权重 + 动态 per-token 激活, 即 FP8_DYNAMIC)")
    ap.add_argument("--shards", default=None, help="只处理指定分片, 逗号分隔 (冒烟用, 不写完整 index, 不做全量校验); 默认处理全部分片")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="计算设备: auto (有 GPU 用 GPU, 否则 CPU) / cpu / cuda (没有 GPU 则报错)")
    ap.add_argument("--gpu-ids", default=None,
                    help="逗号分隔的 CUDA 设备号, 如 '4,5,6,7'; 默认全部可见 GPU。共享机器上请显式指定, 避开被服务占用的卡")
    ap.add_argument("--workers", type=int, default=None,
                    help="并行进程数 (按分片分配, 每个任务绑定一张 GPU); 默认 min(GPU 数, 待转分片数); "
                         "大于 GPU 数时多个进程共用一张卡; CPU 模式忽略。每个 worker 约占 4 GB 主机内存")
    ap.add_argument("--num-threads", type=int, default=8, help="torch CPU 线程数 (多进程时为每个 worker)")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已存在输出分片 (默认跳过以便断点续跑)")
    args = ap.parse_args()
    if os.path.abspath(args.src) == os.path.abspath(args.dst):
        raise ValueError("src and dst must be different")

    torch.set_num_threads(args.num_threads)
    _self_check()
    os.makedirs(args.dst, exist_ok=True)
    idx = json.load(open(os.path.join(args.src, "model.safetensors.index.json"), encoding="utf-8"))
    opts = ConvOptions(quant_tail_experts=args.quant_tail_experts, quant_mtp=args.quant_mtp, attn_fp8=args.attn_fp8,
                       dsa_layers=detect_dsa_layers(idx["weight_map"]))
    shards = sorted(set(idx["weight_map"].values()))
    if args.shards:
        want = set(args.shards.split(","))
        shards = [s for s in shards if s in want]

    todo = []
    for sh in shards:
        if os.path.exists(os.path.join(args.dst, sh)) and not args.overwrite:
            print(f"[skip] {sh} 已存在 (误差统计不含此分片)", flush=True)
        else:
            todo.append(sh)
    devices, workers = _resolve_devices(args.device, args.gpu_ids, args.workers, len(todo))
    print(f"{len(shards)} shards ({len(todo)} 待转), devices={[str(d) for d in devices]}, workers={workers}, "
          f"opts: tail={opts.quant_tail_experts} mtp={opts.quant_mtp} attn_fp8={opts.attn_fp8} dsa_layers={len(opts.dsa_layers)}", flush=True)

    total_errs: dict[str, list[float]] = {}
    if workers <= 1:
        for n, sh in enumerate(todo, 1):
            t0 = time.time()
            _merge_errs(total_errs, convert_shard(os.path.join(args.src, sh), os.path.join(args.dst, sh), opts, devices[0]))
            print(f"[{n}/{len(todo)}] {sh} {time.time() - t0:.1f}s", flush=True)
    else:
        import torch.multiprocessing as mp

        tasks = [(os.path.join(args.src, sh), os.path.join(args.dst, sh), opts,
                  devices[i % len(devices)].index, args.num_threads) for i, sh in enumerate(todo)]
        with mp.get_context("spawn").Pool(processes=workers) as pool:
            for n, (name, secs, errs) in enumerate(pool.imap_unordered(_worker_convert_shard, tasks), 1):
                _merge_errs(total_errs, errs)
                print(f"[{n}/{len(todo)}] {name} {secs:.1f}s", flush=True)

    write_config(args.src, args.dst, opts)
    copy_others(args.src, args.dst)
    if args.shards is None:
        rebuild_index(args.src, args.dst, shards)
        summary = verify_output(args.src, args.dst, opts)
        print("\n== 输出校验通过 ==", json.dumps(summary, ensure_ascii=False), flush=True)
    print("\n== 量化误差 (相对各自参考值; 仅含本次处理的分片) ==")
    for cat, (e, r) in total_errs.items():
        print(f"{cat:34s} rel_MSE={e / max(r, 1e-30):.4e}  SQNR={10 * torch.log10(torch.tensor(r / max(e, 1e-30))).item():6.2f} dB")
    print(f"Done -> {args.dst}。SHA256SUMS 与 hf_quant_config.json 已不适用, 未复制。")


if __name__ == "__main__":
    main()
