# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
r"""
GLM-5.4 原始 MXFP8 checkpoint -> compressed-tensors W8A8 / W4A8。

沿用 quantize_glm5_1119_int4_channel.py 的 per-output-channel RTN。所有带
weight_scale_inv 的线性层默认使用 INT8 权重、动态 per-token INT8 激活。
--int4-backbone-experts 和 --int4-mtp-experts 独立将各自范围内的 routed
experts 切换为打包的 INT4 权重。Attention、shared experts、dense MLP 和
indexer 投影仍用 INT8。原 checkpoint 中未量化的张量按原 dtype 复制。

输入为 E4M3 权重和 UINT8 UE8M0 scale，每个输出行的每 32 个输入元素
共享一个 scale。先按 2 ** (scale_code - 127) 解码并反量化到 BF16，再沿用
原脚本的 INT8 scale 和 INT4 打包方式。保留 GLM Loop 的运行时层名规则，
以及源 config 中的 index_share_for_mtp_iteration 等模型配置。

全量转换示例（主干和 MTP routed experts 都使用 INT4）：
  python3 quantize_glm54_int4_channel.py \
      --output-dir /path/to/GLM-5.4-Channel-INT4 \
      --int4-backbone-experts --int4-mtp-experts

--dry-run 仅检查输入配置和分片元数据并统计转换范围。
--only-files 可限制至指定分片，输出不含 config、索引及附属文件。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import tempfile
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, BooleanOptionalAction
from dataclasses import dataclass
from pathlib import Path
from queue import Empty

import torch
import torch.multiprocessing as mp
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm import tqdm

try:
    from compressed_tensors.compressors import pack_to_int32 as _ct_pack_to_int32
except ImportError:
    def _ct_pack_to_int32(value: torch.Tensor, num_bits: int) -> torch.Tensor:
        """compressed_tensors.pack_to_int32 的位级等价实现 (packed_dim=1, num_bits<=8)。"""
        if value.dtype is not torch.int8:
            raise ValueError("Tensor must be quantized to torch.int8 before packing")
        per_lane = 32 // num_bits
        if value.shape[-1] % per_lane != 0:
            raise ValueError(f"last dim must be divisible by {per_lane}, got {tuple(value.shape)}")
        lanes = (value.to(torch.int32) + (1 << (num_bits - 1))).view(*value.shape[:-1], -1, per_lane)
        shifts = torch.arange(per_lane, device=value.device, dtype=torch.int32) * num_bits
        return (lanes << shifts).sum(dim=-1).to(torch.int32)

INT4_BITS = 4
INT4_QMAX = 7.0
INT8_QMAX = 127.0
DEFAULT_INPUT_DIR = "/data/opendas/DL_DATA/llm-models/GLM-5.4"
MX_BLOCK = 32
E8M0_BIAS = 127
SCALE_INV_SUFFIX = ".weight_scale_inv"

# routed expert 的 checkpoint 权重名; 层号用于区分主干 / MTP。
_EXPERT_WEIGHT_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)\.weight$"
)
# config 里的 INT4 target 正则(匹配 vLLM 运行时模块名, 见模块 docstring)。
BACKBONE_INT4_TARGET = r"re:.*\.layers\.\d+\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)$"
MTP_INT4_TARGET = r"re:.*\.layers\.\d+\.mtp_block\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)$"

# 与 quantize_glm5_1119_fp8_channel.py 的 IGNORE 完全一致(18 条)。
IGNORE = [
    "lm_head",
    r"re:^model\.(language_model\.)?embed_tokens$",
    r"re:^model\.(language_model\.)?norm$",
    r"re:^model\.visual\..*",
    r"re:^loop_region_gate_.*",
    r"re:.*\.input_layernorm$",
    r"re:.*\.post_attention_layernorm$",
    r"re:.*\.self_attn\.q_a_layernorm$",
    r"re:.*\.self_attn\.kv_a_layernorm$",
    r"re:.*\.mlp\.gate$",
    r"re:.*\.mlp\.gate\.e_score_correction_bias$",
    r"re:.*\.self_attn\.indexer\.weights_proj$",
    r"re:.*\.self_attn\.indexer\.k_norm$",
    r"re:.*\.self_attn\.indexers_proj$",
    r"re:.*\.eh_proj$",
    r"re:.*\.enorm$",
    r"re:.*\.hnorm$",
    r"re:.*\.shared_head\.norm$",
]


@dataclass(frozen=True)
class Opts:
    num_hidden_layers: int
    num_mtp_layers: int
    int4_backbone_experts: bool = False
    int4_mtp_experts: bool = False


def load_opts(input_dir: str, int4_backbone: bool, int4_mtp: bool) -> Opts:
    with open(os.path.join(input_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    quant = cfg.get("quantization_config", {})
    expected = {
        "quant_method": "mxfp8", "fmt": "e4m3",
        "scale_fmt": "ue8m0", "weight_block_size": [1, MX_BLOCK],
    }
    actual = {key: quant.get(key) for key in expected}
    if cfg.get("model_type") != "glm_loop" or actual != expected:
        raise ValueError(f"需要 GLM Loop MXFP8 checkpoint: 预期 {expected}，实际 {actual}")
    text = cfg["text_config"]
    n_mtp = int(text.get("num_nextn_predict_layers", 0))
    if int4_mtp and n_mtp == 0:
        raise ValueError("--int4-mtp-experts 但 config.json 的 num_nextn_predict_layers=0")
    return Opts(int(text["num_hidden_layers"]), n_mtp, int4_backbone, int4_mtp)


def is_int4_target(name: str, opts: Opts) -> bool:
    """checkpoint 张量名 -> 该权重是否要写成 INT4。只看名字和开关。"""
    m = _EXPERT_WEIGHT_RE.search(name)
    if m is None:
        return False
    is_mtp = int(m.group(1)) >= opts.num_hidden_layers
    return opts.int4_mtp_experts if is_mtp else opts.int4_backbone_experts


# --------------------------------------------------------------------------- #
# compressed-tensors 配置
# --------------------------------------------------------------------------- #

def _int4_weights() -> dict:
    """与 quantize_glm5_1119_int4_channel.py 的 _weights(4) 一致(该写法已在 vLLM 加载过)。"""
    return {
        "actorder": None, "block_structure": None, "dynamic": False,
        "group_size": -1, "num_bits": 4, "observer": "minmax",
        "observer_kwargs": {}, "strategy": "channel", "symmetric": True, "type": "int",
    }


def _int8_token_activations() -> dict:
    return {
        "dynamic": True, "group_size": None, "num_bits": 8,
        "observer": "minmax", "observer_kwargs": {},
        "strategy": "token", "symmetric": True, "type": "int",
    }


def build_quantization_config(opts: Opts) -> dict:
    """默认: compressed-tensors W8A8 预设(int8 channel 权重 + int8 动态 token 激活);
    打开 INT4 开关后在其前面增加 group_int4(pack-quantized, W4A8)。"""
    groups: dict[str, dict] = {}
    int4_targets = []
    if opts.int4_backbone_experts:
        int4_targets.append(BACKBONE_INT4_TARGET)
    if opts.int4_mtp_experts:
        int4_targets.append(MTP_INT4_TARGET)
    if int4_targets:
        groups["group_int4"] = {
            "format": "pack-quantized",
            "input_activations": _int8_token_activations(),
            "output_activations": None,
            "targets": int4_targets,
            "weights": _int4_weights(),
        }
    groups["W8A8"] = {
        "format": "int-quantized",
        "input_activations": {
            "dynamic": True, "group_size": None, "num_bits": 8,
            "strategy": "token", "symmetric": True, "type": "int",
        },
        "output_activations": None,
        "targets": ["Linear"],
        "weights": {
            "dynamic": False, "group_size": None, "num_bits": 8,
            "strategy": "channel", "symmetric": True, "type": "int",
        },
    }
    return {
        "config_groups": groups,
        "format": "pack-quantized" if int4_targets else "int-quantized",
        "global_compression_ratio": None,
        "ignore": IGNORE,
        "kv_cache_scheme": None,
        "moe_sparsity_config": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "transform_config": {},
        "version": "0.20.1",
    }


# --------------------------------------------------------------------------- #
# 自检
# --------------------------------------------------------------------------- #

def self_check_pack() -> None:
    """pack 位布局与 compressed-tensors 规范一致: q=[-8,-1,0,1,7,-8,7,0] -> 0x8F0F9870。"""
    q = torch.tensor([[-8, -1, 0, 1, 7, -8, 7, 0]], dtype=torch.int8)
    got = int(_ct_pack_to_int32(q, INT4_BITS).item())
    assert got == -1894803344, f"pack self-check failed: got={got}"


def _re_match(name: str, rules: list[str]) -> bool:
    return any(re.match(r[3:], name) if r.startswith("re:") else r == name for r in rules)


def self_check_config(opts: Opts) -> None:
    """模拟 vLLM 的解析: 先 ignore, 再按层名正则, 最后按类名 Linear 兜底; 断言每类模块
    按 config 解析出的精度 == 本脚本实际写盘的精度。vLLM 运行时模块名: 主干为
    language_model.model.layers.N.xxx, MTP 为 model.layers.N.mtp_block.xxx(多一段 mtp_block)。"""
    qc = build_quantization_config(opts)

    def resolve(runtime_name: str) -> str | None:
        if _re_match(runtime_name, qc["ignore"]):
            return None
        for gname, g in qc["config_groups"].items():
            if _re_match(runtime_name, [t for t in g["targets"] if t != "Linear"]):
                return gname
        for gname, g in qc["config_groups"].items():
            if "Linear" in g["targets"]:
                return gname
        return None

    def expect(runtime_name: str, group: str | None) -> None:
        got = resolve(runtime_name)
        if got != group:
            raise AssertionError(f"config 自检失败: {runtime_name} 期望 {group}, 实际解析为 {got}")

    n = opts.num_hidden_layers
    bb_group = "group_int4" if opts.int4_backbone_experts else "W8A8"
    mtp_group = "group_int4" if opts.int4_mtp_experts else "W8A8"
    # 层号包含 GlmLoop 有效槽位范围(0-105)内的任意值, 验证正则不依赖具体层号。
    for layer in (3, 26, 40, 77, 82, 105):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            expect(f"language_model.model.layers.{layer}.mlp.experts.7.{proj}", bb_group)
    for layer in range(n, n + max(1, opts.num_mtp_layers)):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            expect(f"model.layers.{layer}.mtp_block.mlp.experts.7.{proj}", mtp_group)
    # 其余量化模块始终是 INT8 (Linear 兜底)
    for base in ("language_model.model.layers.1", "language_model.model.layers.40"):
        for mod in ("self_attn.q_a_proj", "self_attn.q_b_proj", "self_attn.kv_a_proj_with_mqa",
                    "self_attn.kv_b_proj", "self_attn.o_proj", "self_attn.indexer.wk",
                    "self_attn.indexer.wq_b", "mlp.shared_experts.gate_proj",
                    "mlp.shared_experts.down_proj"):
            expect(f"{base}.{mod}", "W8A8")
    expect("language_model.model.layers.1.mlp.gate_proj", "W8A8")
    expect(f"model.layers.{n}.mtp_block.self_attn.o_proj", "W8A8")
    expect(f"model.layers.{n}.mtp_block.mlp.shared_experts.up_proj", "W8A8")
    # 保持 BF16 的模块
    for mod in ("mlp.gate", "self_attn.indexer.weights_proj", "input_layernorm",
                "self_attn.q_a_layernorm"):
        expect(f"language_model.model.layers.40.{mod}", None)
    expect(f"model.layers.{n}.eh_proj", None)
    expect("model.visual.blocks.0.attn.proj", None)
    expect("lm_head", None)

    # 写盘侧(is_int4_target)必须与 config 解析一致
    ck = "model.language_model.layers.{}.mlp.experts.7.{}.weight"
    for layer in (3, 40, 77, n, n + max(1, opts.num_mtp_layers) - 1):
        runtime_group = (
            mtp_group if layer >= n else bb_group
        )
        for proj in ("gate_proj", "up_proj", "down_proj"):
            wrote_int4 = is_int4_target(ck.format(layer, proj), opts)
            if wrote_int4 != (runtime_group == "group_int4"):
                raise AssertionError(f"写盘与 config 不一致: layer {layer} {proj} wrote_int4={wrote_int4}")
    for name in ("model.language_model.layers.3.mlp.shared_experts.gate_proj.weight",
                 "model.language_model.layers.3.self_attn.o_proj.weight",
                 "model.language_model.layers.1.mlp.gate_proj.weight"):
        if is_int4_target(name, opts):
            raise AssertionError(f"{name} 不应是 INT4")
    print("自检通过: config 解析结果与写盘精度一致 "
          f"(主干 experts={bb_group}, MTP experts={mtp_group}, 其余量化模块=W8A8)")


# --------------------------------------------------------------------------- #
# 量化
# --------------------------------------------------------------------------- #

def dequant_mxfp8(w: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """每行按 32 个元素一组，以 UE8M0 缩放 E4M3 权重。"""
    if w.dtype != torch.float8_e4m3fn or w.ndim != 2:
        raise ValueError(f"需要二维 E4M3 权重，实际 {w.dtype} {tuple(w.shape)}")
    n, k = w.shape
    if k % MX_BLOCK or scale_inv.dtype != torch.uint8 or scale_inv.shape != (n, k // MX_BLOCK):
        raise ValueError(f"MXFP8 scale 与权重 {tuple(w.shape)} 不匹配: {scale_inv.dtype} {tuple(scale_inv.shape)}")
    scale = torch.exp2(scale_inv.float() - E8M0_BIAS)
    grouped = w.float().reshape(n, k // MX_BLOCK, MX_BLOCK)
    dequantized = (grouped * scale.unsqueeze(-1)).reshape(n, k).to(torch.bfloat16)
    # UE8M0 的 0xff 为保留值。非法 scale、E4M3 NaN 或 BF16 溢出均拒绝转换。
    if not torch.isfinite(dequantized).all().item():
        raise ValueError("MXFP8 反量化得到非有限值")
    return dequantized


def quantize_int8_channelwise(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """w: (N, K) bf16 -> (int8 (N, K), fp32 scale (N, 1))。"""
    wf = w.float()
    amax = wf.abs().amax(dim=1, keepdim=True)
    scale = (amax / INT8_QMAX).clamp(min=1e-12)
    q = torch.round(wf / scale).clamp(-INT8_QMAX, INT8_QMAX).to(torch.int8)
    return q, scale


def quantize_int4_channelwise_packed(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """对称 INT4 per-output-channel + int32 pack:
    (packed int32 (N, K/8), shape int32 (2,)=[N,K], bf16 scale (N, 1))。"""
    wf = w.float()
    n, k = wf.shape
    if k % 8:
        raise ValueError(f"INT4 打包要求 K 能被 8 整除, 得到 K={k}")
    scale = (wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / INT4_QMAX).to(torch.bfloat16)
    q = torch.round(wf / scale.float()).clamp(-8, 7).to(torch.int8)
    packed = _ct_pack_to_int32(q, INT4_BITS)
    return packed.contiguous(), torch.tensor([n, k], dtype=torch.int32), scale.contiguous()


def convert_one_file(src: str, dst: str, device: str, opts: Opts) -> dict:
    stats = {"int4": 0, "int8": 0, "kept": 0, "scales_dropped": 0}
    out: dict[str, torch.Tensor] = {}
    with safe_open(src, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        keyset = set(keys)
        for name in keys:
            if name.endswith(SCALE_INV_SUFFIX):
                if name[: -len(SCALE_INV_SUFFIX)] + ".weight" not in keyset:
                    raise RuntimeError(f"{name} 对应的 weight 不在同一个 shard")
                stats["scales_dropped"] += 1
                continue
            t = f.get_tensor(name)
            if name.endswith(".weight") and (name[: -len(".weight")] + SCALE_INV_SUFFIX) in keyset:
                si = f.get_tensor(name[: -len(".weight")] + SCALE_INV_SUFFIX)
                try:
                    w = dequant_mxfp8(t.to(device), si.to(device))
                except ValueError as exc:
                    raise ValueError(f"{src}: {name}: {exc}") from exc
                prefix = name[: -len(".weight")]
                if is_int4_target(name, opts):
                    packed, shape, scale = quantize_int4_channelwise_packed(w)
                    out[prefix + ".weight_packed"] = packed.cpu().contiguous()
                    out[prefix + ".weight_shape"] = shape
                    out[prefix + ".weight_scale"] = scale.cpu().contiguous()
                    stats["int4"] += 1
                else:
                    q, scale = quantize_int8_channelwise(w)
                    out[name] = q.cpu().contiguous()
                    out[prefix + ".weight_scale"] = scale.cpu().contiguous()
                    stats["int8"] += 1
            else:
                if is_int4_target(name, opts):
                    raise RuntimeError(f"{name} 被判定为 INT4 目标, 但源里没有 weight_scale_inv")
                out[name] = t
                stats["kept"] += 1
    save_file(out, dst, metadata={"format": "pt"})
    return stats


def worker(device: str, files: list[str], out_dir: str, q, opts: Opts) -> None:
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    for src in files:
        dst = os.path.join(out_dir, os.path.basename(src))
        q.put((os.path.basename(src), convert_one_file(src, dst, device, opts)))


def scan_stats(files: list[str], opts: Opts, weight_map: dict[str, set[str]]) -> dict:
    """仅读取分片头，检查所有 MXFP8 权重和对应的 scale。"""
    n_scale_inv = n_total = n_int4 = 0
    for path in files:
        shard = os.path.basename(path)
        with safe_open(path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if weight_map and keys != weight_map[shard]:
                raise ValueError(f"{shard} 的张量列表和源索引不一致")
            n_total += len(keys)
            for name in keys:
                if not name.endswith(SCALE_INV_SUFFIX):
                    if name.endswith(".weight") and (
                        is_int4_target(name, opts) or f.get_slice(name).get_dtype() == "F8_E4M3"
                    ) and name.removesuffix(".weight") + SCALE_INV_SUFFIX not in keys:
                        raise ValueError(f"{shard}: {name} 缺少同分片的 weight_scale_inv")
                    continue
                weight_name = name.removesuffix(SCALE_INV_SUFFIX) + ".weight"
                if weight_name not in keys:
                    raise ValueError(f"{shard}: {name} 缺少同分片的 {weight_name}")
                weight = f.get_slice(weight_name)
                scale = f.get_slice(name)
                shape = weight.get_shape()
                if weight.get_dtype() != "F8_E4M3" or len(shape) != 2 or shape[1] % MX_BLOCK:
                    raise ValueError(f"{shard}: {weight_name} 不是合法的 MXFP8 矩阵")
                if scale.get_dtype() != "U8" or scale.get_shape() != [shape[0], shape[1] // MX_BLOCK]:
                    raise ValueError(f"{shard}: {name} 的 dtype 或 shape 与 {weight_name} 不匹配")
                n_scale_inv += 1
                n_int4 += is_int4_target(weight_name, opts)
    return {"tensors": n_total, "to_quantize": n_scale_inv, "int4": n_int4, "int8": n_scale_inv - n_int4}


def source_shards(input_dir: Path) -> tuple[list[Path], dict[str, set[str]]]:
    files = sorted(input_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"{input_dir} 下没有 safetensors")
    index = input_dir / "model.safetensors.index.json"
    by_shard: dict[str, set[str]] = {}
    if index.is_file():
        weights = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        for name, shard in weights.items():
            by_shard.setdefault(shard, set()).add(name)
        if set(by_shard) != {p.name for p in files}:
            raise ValueError("源索引与 safetensors 分片列表不一致")
    return files, by_shard


def write_config(input_dir: str, output_dir: str, opts: Opts) -> None:
    with open(os.path.join(input_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    for key in list(cfg.keys()):
        if key != "quantization_config" and isinstance(cfg[key], dict):
            cfg[key].pop("quantization_config", None)  # 清理嵌套旧配置
    cfg["quantization_config"] = build_quantization_config(opts)
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def write_index(output_dir: Path) -> None:
    weight_map, total = {}, 0
    for path in sorted(output_dir.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in weight_map:
                    raise ValueError(f"{path.name}: 输出张量 {k} 重复")
                weight_map[k] = path.name
        with path.open("rb") as f:
            header_size, = struct.unpack("<Q", f.read(8))
        total += path.stat().st_size - header_size - 8
    with (output_dir / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)


def convert_shards(files: list[str], output_dir: Path, devices: list[str], opts: Opts) -> None:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = []
    total = {"int4": 0, "int8": 0, "kept": 0, "scales_dropped": 0}
    try:
        for i, device in enumerate(devices):
            process = ctx.Process(target=worker, args=(device, files[i::len(devices)], str(output_dir), q, opts))
            process.start()
            procs.append(process)
        with tqdm(total=len(files), desc="convert") as progress:
            while progress.n < len(files):
                try:
                    _, stats = q.get(timeout=1)
                except Empty:
                    if any(p.exitcode not in (None, 0) for p in procs):
                        raise RuntimeError(f"量化 worker 异常退出: {[p.exitcode for p in procs]}")
                    if all(p.exitcode is not None for p in procs):
                        raise RuntimeError("量化 worker 已退出，但没有返回全部分片结果")
                    continue
                for key in total:
                    total[key] += stats[key]
                progress.update()
        for process in procs:
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(f"量化 worker 异常退出: {process.exitcode}")
    finally:
        for process in procs:
            if process.is_alive():
                process.terminate()
            process.join()
        q.close()
    print("转换统计:", total)
    if total["int4"] + total["int8"] != total["scales_dropped"]:
        raise RuntimeError(f"量化权重数与移除的 scale 数不一致: {total}")


def main() -> None:
    ap = ArgumentParser(description=__doc__.split("\n")[1], formatter_class=ArgumentDefaultsHelpFormatter)
    ap.add_argument("--input-dir", type=Path, default=Path(DEFAULT_INPUT_DIR))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--int4-backbone-experts", action=BooleanOptionalAction, default=False,
                    help="主干 routed experts 量化为 INT4 (W4A8)，默认 INT8")
    ap.add_argument("--int4-mtp-experts", action=BooleanOptionalAction, default=False,
                    help="MTP routed experts 量化为 INT4 (W4A8)，默认 INT8")
    ap.add_argument("--devices", default="cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7",
                    help="逗号分隔，每个设备一个进程，可写 cpu")
    ap.add_argument("--only-files", default="", help="逗号分隔的 shard 文件名，供冒烟测试")
    ap.add_argument("--dry-run", action="store_true", help="仅检查配置和分片头，不写输出")
    args = ap.parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    if input_dir == output_dir:
        ap.error("input-dir 与 output-dir 不能相同")
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    if not devices:
        ap.error("--devices 至少指定一个设备")

    opts = load_opts(input_dir, args.int4_backbone_experts, args.int4_mtp_experts)
    self_check_pack()
    self_check_config(opts)
    files, by_shard = source_shards(input_dir)
    smoke = bool(args.only_files.strip())
    if smoke:
        wanted = {name.strip() for name in args.only_files.split(",") if name.strip()}
        if not wanted or wanted - {p.name for p in files}:
            ap.error(f"--only-files 包含不存在的分片: {sorted(wanted - {p.name for p in files})}")
        files = [p for p in files if p.name in wanted]
    file_paths = [str(p) for p in files]
    print(f"输入: {input_dir}，分片数: {len(files)}")
    print("扫描结果:", scan_stats(file_paths, opts, by_shard))
    if args.dry_run:
        return

    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"输出目录须为空: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # 临时目录和输出位置使用同一文件系统。全部写成功后再发布 checkpoint。
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temp_dir:
        staged = Path(temp_dir) / output_dir.name
        staged.mkdir()
        convert_shards(file_paths, staged, devices[:len(files)], opts)
        if smoke:
            print("冒烟模式: 不写 config / index / 附属文件")
        else:
            write_config(input_dir, staged, opts)
            write_index(staged)
            for path in input_dir.iterdir():
                if path.name in {"config.json", "model.safetensors.index.json"}:
                    continue
                if path.is_file() and path.suffix != ".safetensors":
                    shutil.copy2(path, staged / path.name)
        staged.replace(output_dir)
    print("完成:", output_dir)


if __name__ == "__main__":
    main()
