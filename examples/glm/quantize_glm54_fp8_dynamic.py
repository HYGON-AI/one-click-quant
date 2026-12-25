# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
r"""
GLM-5.4 MXFP8 -> compressed-tensors FP8_DYNAMIC (FP8 Channel-wise)。

源权重为 E4M3，UE8M0 scale 按 [1,32] 分块。逐个矩阵还原为 BF16，
再按输出通道重新量化为 E4M3，保存 FP32 weight_scale [N,1]。
激活按 token 动态量化。默认量化第 3 层起的 Attention 与所有 routed
experts（包括 MTP）。前 3 层、shared experts、indexer 分别可选。
未启用的 MXFP8 投影保存为 BF16，其余张量原样复制。

python3 quantize_glm54_fp8_dynamic.py --output-dir /models/GLM-5.4-FP8-Channel
"""
from __future__ import annotations

import json
import os
import re
import shutil
import struct
import tempfile
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, Namespace
from dataclasses import dataclass
from pathlib import Path
from queue import Empty

import torch
import torch.multiprocessing as mp
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm import tqdm

DEFAULT_INPUT_DIR = "/data/opendas/DL_DATA/llm-models/GLM-5.4"
MX_BLOCK = 32
E8M0_BIAS = 127
SCALE_INV_SUFFIX = ".weight_scale_inv"

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
ATTENTION = r"(?:q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)"
MLP = r"(?:gate_proj|up_proj|down_proj)"
IGNORE = [
    "lm_head",
    r"re:^model\.(language_model\.)?embed_tokens$",
    r"re:^model\.(language_model\.)?norm$",
    r"re:^model\.visual\..*",
    r"re:^loop_region_gate_.*",
    r"re:.*\.loop_damp_gates\..*",
    r"re:.*\.input_layernorm$",
    r"re:.*\.post_attention_layernorm$",
    r"re:.*\.self_attn\.q_a_layernorm$",
    r"re:.*\.self_attn\.kv_a_layernorm$",
    r"re:.*\.mlp\.gate$",
    r"re:.*\.mlp\.gate\.e_score_correction_bias$",
    r"re:.*\.self_attn\.indexer\.weights_proj$",
    r"re:.*\.self_attn\.indexer\.wk_weights_proj$",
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
    ignore: tuple[str, ...]


def load_opts(input_dir: Path, args: Namespace) -> Opts:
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
    if text.get("first_k_dense_replace") != 3:
        raise ValueError("GLM-5.4 应有 3 个 dense 层")
    ignore = list(IGNORE)
    if not args.quantize_first_3_layers:
        # vLLM 将 q_a 与 kv_a 融合，gate 与 up 融合。两端须使用相同精度。
        ignore.extend([
            rf"re:.*\.layers\.[012]\.self_attn\.(?:{ATTENTION}|fused_qkv_a_proj)$",
            rf"re:.*\.layers\.[012]\.mlp\.(?:{MLP}|gate_up_proj)$",
        ])
    if not args.quantize_shared_experts:
        ignore.append(rf"re:.*\.mlp\.shared_experts\.(?:{MLP}|gate_up_proj)$")
    if not args.quantize_indexer:
        ignore.append(r"re:.*\.self_attn\.indexer\.(?:wk|wq_b)$")
    return Opts(int(text["num_hidden_layers"]), n_mtp, tuple(ignore))


def is_ignored(module: str, opts: Opts) -> bool:
    return any(re.match(rule[3:], module) if rule.startswith("re:") else rule == module
               for rule in opts.ignore)


def build_quantization_config(opts: Opts) -> dict:
    from compressed_tensors.quantization import QuantizationConfig, preset_name_to_scheme

    scheme = preset_name_to_scheme("FP8_DYNAMIC", ["Linear"])
    config = QuantizationConfig(
        config_groups={"group_0": scheme},
        format="float-quantized",
        quantization_status="compressed",
        ignore=list(opts.ignore),
    )
    return config.model_dump(mode="json")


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


def quantize_fp8_channelwise(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """对每个输出通道独立做对称 E4M3 量化。全零行使用单位 scale。"""
    wf = w.float()
    scale = wf.abs().amax(dim=1, keepdim=True) / FP8_MAX
    scale.masked_fill_(scale == 0, 1.0)
    q = (wf / scale).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale


def convert_one_file(src: str, dst: str, device: str, opts: Opts) -> dict:
    stats = {"fp8": 0, "bf16": 0, "kept": 0}
    out: dict[str, torch.Tensor] = {}
    with safe_open(src, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for name in sorted(keys):
            if name.endswith(SCALE_INV_SUFFIX):
                continue
            weight = f.get_tensor(name)
            module = name.removesuffix(".weight")
            scale_name = module + SCALE_INV_SUFFIX
            if not name.endswith(".weight") or scale_name not in keys:
                out[name] = weight
                stats["kept"] += 1
                continue
            try:
                w = dequant_mxfp8(weight.to(device), f.get_tensor(scale_name).to(device))
            except ValueError as exc:
                raise ValueError(f"{src}: {name}: {exc}") from exc
            if is_ignored(module, opts):
                out[name] = w.cpu()
                stats["bf16"] += 1
            else:
                q, scale = quantize_fp8_channelwise(w)
                out[name] = q.cpu()
                out[module + ".weight_scale"] = scale.cpu()
                stats["fp8"] += 1
    save_file(out, dst, metadata={"format": "pt"})
    return stats


def worker(device: str, files: list[str], out_dir: str, q, opts: Opts) -> None:
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    for src in files:
        dst = os.path.join(out_dir, os.path.basename(src))
        q.put((os.path.basename(src), convert_one_file(src, dst, device, opts)))


def scan_stats(files: list[str], opts: Opts, weight_map: dict[str, set[str]]) -> dict:
    """检查所有输入分片的索引、张量类型及 scale 形状，预估输出字节数。"""
    stats = {"fp8": 0, "bf16": 0, "kept": 0, "bytes": 0}
    for path in files:
        shard = os.path.basename(path)
        with safe_open(path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if weight_map and keys != weight_map[shard]:
                raise ValueError(f"{shard} 的张量列表和源索引不一致")
            stats["bytes"] += os.path.getsize(path)
            for name in keys:
                if not name.endswith(SCALE_INV_SUFFIX):
                    if f.get_slice(name).get_dtype() == "F8_E4M3" and (
                        not name.endswith(".weight") or
                        name.removesuffix(".weight") + SCALE_INV_SUFFIX not in keys
                    ):
                        raise ValueError(f"{shard}: {name} 缺少同分片的 weight_scale_inv")
                    if name.removesuffix(".weight") + SCALE_INV_SUFFIX not in keys:
                        stats["kept"] += 1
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
                module = name.removesuffix(SCALE_INV_SUFFIX)
                match = re.fullmatch(
                    rf"model\.language_model\.layers\.(\d+)\."
                    rf"(?:self_attn\.(?:{ATTENTION}|indexer\.(?:wk|wq_b))"
                    rf"|mlp\.(?:(?:shared_experts|experts\.\d+)\.)?{MLP})", module
                )
                if not match or int(match[1]) >= opts.num_hidden_layers + opts.num_mtp_layers:
                    raise ValueError(f"未识别的 MXFP8 模块: {module}")
                n, k = shape
                stats["bytes"] -= n * (k // MX_BLOCK)
                if is_ignored(module, opts):
                    stats["bf16"] += 1
                    stats["bytes"] += n * k
                else:
                    stats["fp8"] += 1
                    stats["bytes"] += n * 4
    return stats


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


def convert_shards(files: list[str], output_dir: Path, devices: list[str], opts: Opts) -> dict:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = []
    total = {"fp8": 0, "bf16": 0, "kept": 0}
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
    return total


def main() -> None:
    ap = ArgumentParser(description=__doc__.split("\n")[1], formatter_class=ArgumentDefaultsHelpFormatter)
    ap.add_argument("--input-dir", "--model-path", type=Path, default=Path(DEFAULT_INPUT_DIR))
    ap.add_argument("--output-dir", "--save-dir", type=Path, required=True)
    ap.add_argument("--quantize-first-3-layers", action="store_true",
                    help="量化第 0–2 层的 Attention 和 dense MLP")
    ap.add_argument("--quantize-shared-experts", action="store_true",
                    help="量化主干和 MTP 的 shared experts")
    ap.add_argument("--quantize-indexer", action="store_true",
                    help="量化 indexer 的 wk 和 wq_b，wk 在 vLLM 中融合为 BF16")
    ap.add_argument("--devices", default="cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7",
                    help="逗号分隔，每个设备一个进程，可写 cpu")
    ap.add_argument("--only-files", default="", help="逗号分隔的 shard 文件名，供冒烟测试")
    ap.add_argument("--dry-run", action="store_true", help="仅检查配置和分片头，不写输出")
    args = ap.parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.is_relative_to(input_dir):
        ap.error("输出目录不能位于输入目录内")
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    if len(set(devices)) != len(devices):
        ap.error("--devices 包含重复设备")
    if not devices:
        ap.error("--devices 至少指定一个设备")

    opts = load_opts(input_dir, args)
    files, by_shard = source_shards(input_dir)
    smoke = bool(args.only_files.strip())
    if smoke:
        wanted = {name.strip() for name in args.only_files.split(",") if name.strip()}
        if not wanted or wanted - {p.name for p in files}:
            ap.error(f"--only-files 包含不存在的分片: {sorted(wanted - {p.name for p in files})}")
        files = [p for p in files if p.name in wanted]
    file_paths = [str(p) for p in files]
    print(f"输入: {input_dir}，分片数: {len(files)}")
    expected = scan_stats(file_paths, opts, by_shard)
    print("扫描结果:", expected)
    if args.dry_run:
        return

    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"输出目录须为空: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output_dir.parent).free
    if free < expected["bytes"] + 256 * 1024**2:
        raise OSError(f"输出磁盘空间不足: 可用 {free} 字节，预计需要 {expected['bytes']} 字节及附属文件")
    # 临时目录和输出位置使用同一文件系统。全部写成功后再发布 checkpoint。
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temp_dir:
        staged = Path(temp_dir) / output_dir.name
        staged.mkdir()
        if not smoke:
            write_config(input_dir, staged, opts)
        actual = convert_shards(file_paths, staged, devices[:len(files)], opts)
        if any(actual[key] != expected[key] for key in actual):
            raise RuntimeError(f"转换统计与预检不符: {actual} != {expected}")
        if smoke:
            print("冒烟模式: 不写 config / index / 附属文件")
        else:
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
