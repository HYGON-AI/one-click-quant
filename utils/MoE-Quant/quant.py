# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import os
import gc
import argparse
from dataclasses import dataclass

from tqdm import tqdm
import torch
import torch.distributed as dist
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoTokenizer

try:
    import wandb
    wandb_enabled = True
except:
    wandb_enabled = False


from src import dist_utils, data_utils, model_utils, quant_utils, loading_utils, gptq
from src.models import get_model_adapter


def parse_args():
    parser = argparse.ArgumentParser()
    # Model params
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="The name or path to the DeepSeek model",
    )
    # Data params
    parser.add_argument(
        "--dataset_name_or_path",
        type=str,
        required=True,
        help="The name or path to calibration dataset",
    )
    parser.add_argument("--num_calibration_samples", default=128, type=int, help="Number of samples for calibration.")
    parser.add_argument("--max_sequence_length", default=8192, type=int, help="Calibration sequence length.")
    # Quantization params
    parser.add_argument(
        "--bits",
        type=int,
        default=4,
        choices=[4, 8],
        help="Quantization bitwidth. Each adapter re-validates the bit widths it supports.",
    )
    parser.add_argument(
        "--group_size",
        type=int,
        default=None,
        help=(
            "Weight quantization granularity. Omit this option for channel-wise "
            "quantization (one scale per output channel); specify a positive "
            "integer to quantize groups of that many input columns. The value "
            "must divide each quantized layer's input dimension."
        ),
    )
    parser.add_argument("--sym", action="store_true", help="Whether to use symmetric quantization")
    parser.add_argument("--rel_damp", type=float, default=1e-2)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--quantization_scale", type=str, default="absmax", choices=["absmax", "mse", "hmse"])
    parser.add_argument("--router_weighted", action="store_true",
                        help="GLM-5.3 expert Hessians use post-routing contribution weights.")
    parser.add_argument("--calibration_token_ids", action="store_true",
                        help="Read pretokenized calibration-only JSONL, without truncation.")
    parser.add_argument("--pilot_last_layer", type=int,
                        help="Stop after a partial calibration. Never publish complete metadata.")
    parser.add_argument("--quantization_order", type=str, default="default", choices=["default", "activation"])
    parser.add_argument(
        "--quantize_only_experts",
        default=False,
        action="store_true",
        help="Legacy scope switch: quantize only routed (non-shared) experts.",
    )
    parser.add_argument(
        "--ignore",
        type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
        default=None,
        metavar="PATTERN[,PATTERN...]",
        help=(
            "Comma-separated module names or 're:<regex>' patterns excluded from "
            "quantization, appended to the adapter's structural defaults."
        ),
    )
    parser.add_argument(
        "--force_int8",
        type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
        default=None,
        metavar="PATTERN[,PATTERN...]",
        help=(
            "Comma-separated module names or 're:<regex>' patterns (same syntax as "
            "--ignore) GPTQ-quantized to INT8 regardless of --bits; every other "
            "non-ignored Linear uses --bits. --ignore still wins over --force_int8."
        ),
    )
    # Save params
    parser.add_argument("--save_dir", type=str, default=None, help="where to save quantized model.")
    # Logging params
    parser.add_argument("--log_wandb", default=False, action="store_true", help="Log to W&B")
    parser.add_argument("--log_error", default=False, action="store_true", help="Whether to log relative L2 error")
    # Misc params
    parser.add_argument("--offload_activations", action="store_true", help="whether to offload activations to CPU.")
    parser.add_argument("--tie_gptq_handles", action="store_true", help="whether to reuse hessian between gate and up projections.")
    parser.add_argument("--resume", action="store_true", help="whether to resume quantization from latest checkpoint.")
    parser.add_argument("--seed", default=0, type=int, help="Random seed.")
    parser.add_argument(
        "--dtype", default="float16", type=str, choices=["float16", "bfloat16"], help="Torch dtype used."
    )
    parser.add_argument(
        "--attn_implementation",
        "--attn-implementation",
        dest="attn_implementation",
        type=str,
        default="flash_attention_2",
        metavar="BACKEND",
        help=(
            "Attention backend passed to Transformers; examples are "
            "flash_attention_2, eager, and sdpa."
        ),
    )
    return parser.parse_args()


def get_resume_block_idx(save_dir: os.PathLike, adapter) -> int:
    resume_block_idx = 0
    if os.path.exists(save_dir):
        for layer_name in os.listdir(save_dir):
            if not os.path.isdir(os.path.join(save_dir, layer_name)):
                continue
            block_idx = adapter.get_block_index_from_layer_name(layer_name)
            resume_block_idx = max(resume_block_idx, block_idx)
    return resume_block_idx


@dataclass
class RuntimeContext:
    world_size: int
    rank: int
    device: str
    offload_device: str | None
    dtype: torch.dtype


@dataclass
class ModelContext:
    config: object
    adapter: object
    model: object
    tokenizer: object


@dataclass
class CheckpointContext:
    weight_dir: str
    param_buffer: dict
    weight_map: dict | None = None
    loaded_shards: set | None = None


@dataclass
class CalibrationContext:
    dataset: list
    num_seq_per_rank: int
    inputs: list
    position_ids: list
    block_states: list


def initialize_runtime(args):
    if dist.is_available() and all(var in os.environ for var in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")):
        dist.init_process_group(backend="nccl", init_method="env://")
    world_size = dist_utils.get_world_size()
    rank = dist_utils.get_rank()
    if args.group_size is None:
        dist_utils.print_on_main("[INFO] weight quantization strategy=channel-wise (one scale per output channel)")
    else:
        dist_utils.print_on_main(f"[INFO] weight quantization strategy=group-wise, group_size={args.group_size}")
    device = f"cuda:{rank}"
    torch.set_grad_enabled(False)
    torch.cuda.set_device(device)
    offload_device = "cpu" if args.offload_activations else None
    dtype = getattr(torch, args.dtype)
    # Init W&B logger
    if args.log_wandb and dist_utils.is_main():
        assert wandb_enabled, "wandb not installed. try `pip install wandb`"
        wandb.init(config=args)
    return RuntimeContext(world_size, rank, device, offload_device, dtype)


def build_model_context(args, runtime):
    config = AutoConfig.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")
    adapter = get_model_adapter(config)
    print(f"[INFO] model adapter={adapter.name}")
    adapter.validate_quantization_args(args)
    if getattr(args, "router_weighted", False) or getattr(args, "quantization_scale", "") == "hmse":
        expert_only = args.quantize_only_experts and not args.force_int8
        mixed = not args.quantize_only_experts and args.ignore and args.force_int8
        if (adapter.name != "glm_moe_dsa" or not (expert_only or mixed) or args.bits != 4
                or args.group_size is not None or not args.sym
                or args.tie_gptq_handles or args.resume):
            raise ValueError("Router weighting/HMSE requires fresh GLM-5.3 symmetric channel W4 experts "
                             "with either expert-only scope or explicit --ignore and --force_int8.")
    if getattr(args, "pilot_last_layer", None) is not None:
        if not 0 <= args.pilot_last_layer < config.num_hidden_layers or args.resume:
            raise ValueError("Bad pilot range or resume request")
        if not args.save_dir or (os.path.isdir(args.save_dir) and os.listdir(args.save_dir)):
            raise ValueError("Pilot requires a separate empty output directory")
    adapter.prepare_config(config, runtime.world_size)
    with init_empty_weights():
        model = adapter.build_empty_model(config, runtime.dtype, attn_implementation=args.attn_implementation).eval()
        model.config.use_cache = False
        adapter.prepare_model(model, config, runtime.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    return ModelContext(config, adapter, model, tokenizer)


def prepare_calibration_context(args, runtime, model_context):
    print("[INFO] Preparing calibration dataset...")
    if getattr(args, "calibration_token_ids", False):
        dataset = data_utils.load_token_traces(args.dataset_name_or_path, args.num_calibration_samples,
                                              args.max_sequence_length, model_context.config.vocab_size)
        if len(dataset) % runtime.world_size:
            raise ValueError("Uneven calibration shards")
    else:
        dataset = data_utils.prepare_calibration_dataset(
            args.dataset_name_or_path, model_context.tokenizer, args.max_sequence_length,
            args.num_calibration_samples, args.seed
        )
    print(f"[INFO] Calibration dataset prepared, {len(dataset)} sequences.")
    num_seq_per_rank = len(dataset) // runtime.world_size
    dataset = dataset[runtime.rank * num_seq_per_rank : (runtime.rank + 1) * num_seq_per_rank]
    dist_utils.barrier(device_ids=[runtime.rank])
    return CalibrationContext(dataset, num_seq_per_rank, [], [], [])


def prepare_checkpoint_context(args, runtime, model_context):
    checkpoint = CheckpointContext(args.model_name_or_path, {})
    if dist_utils.is_main():
        checkpoint.weight_map = loading_utils.load_safetensors_weight_map(checkpoint.weight_dir)
        checkpoint.loaded_shards = set()
        loaded = loading_utils.ensure_model_params_loaded(
            checkpoint.weight_dir, checkpoint.param_buffer,
            [model_context.adapter.embedding_weight_key()], checkpoint.weight_map,
            model_context.adapter, checkpoint.loaded_shards,
        )
        dist_utils.print_on_main(f"Loaded embedding parameter from shards: {loaded}")
    dist_utils.barrier(device_ids=[runtime.rank])
    return checkpoint


def initialize_embeddings(args, runtime, model_context, calibration, checkpoint):
    adapter = model_context.adapter
    embedding_module = adapter.get_embedding_module(model_context.model)
    embedding_module.to_empty(device=runtime.device)
    if dist_utils.is_main():
        embedding_state_dict = loading_utils.materialize_model_state_dict(
            checkpoint.param_buffer,
            [adapter.embedding_weight_key()],
            checkpoint.weight_map,
            adapter,
            runtime.dtype,
            expected_shapes={adapter.embedding_weight_key(): tuple(embedding_module.weight.shape)},
        )
        embedding_module.weight.data = embedding_state_dict[adapter.embedding_weight_key()].to(
            device=runtime.device, dtype=runtime.dtype
        )
    if dist_utils.is_dist_available_and_initialized():
        dist_utils.broadcast_parameters(embedding_module)
    for i in range(calibration.num_seq_per_rank):
        seq_length = calibration.dataset[i].shape[1]
        calibration.inputs.append(
            embedding_module(calibration.dataset[i].to(runtime.device)).to(runtime.offload_device)
        )
        calibration.position_ids.append(
            torch.arange(0, seq_length, dtype=torch.long, device=runtime.device).unsqueeze(0)
        )
    embedding_module.to(device="meta")
    checkpoint.param_buffer.pop(adapter.embedding_weight_key(), None)
    checkpoint.param_buffer.pop(adapter.embedding_weight_key() + "_scale_inv", None)
    calibration.block_states = [
        adapter.create_block_state(calibration.inputs[i], calibration.position_ids[i])
        for i in range(calibration.num_seq_per_rank)
    ]


def layer_scale_method(args, adapter, name):
    """Restrict router weighting and the signed 4-bit HMSE grid to routed experts."""
    method = args.quantization_scale
    if method != "hmse" and not getattr(args, "router_weighted", False):
        return method
    routed = adapter.is_routed_expert(name)
    bits = adapter.resolve_layer_bits(name, args.bits, args.force_int8)
    if bits != (4 if routed else 8):
        raise ValueError(f"Expected W4 routed experts and W8 other quantized layers, got W{bits} for {name}")
    return "absmax" if method == "hmse" and not routed else method


def collect(block, block_idx, model, args, adapter, ignore_rules, inputs, position_ids, block_states, device, rank):
    # Candidates come from the live module tree; normalise their names at once so
    # the ignore matcher, the output directories and the packer all agree.
    module_prefix = adapter.get_module_prefix(block_idx)
    layers = model_utils.select_layers(model, module_prefix, ".*", model_utils.LINEAR_LAYERS)
    handles = {}
    hooks = {}

    def update_handle_hook(name):
        def _hook(module, inp, out):
            if getattr(args, "router_weighted", False) and adapter.is_routed_expert(name):
                routing = getattr(module, "_calibration_route", None)
                if routing is None:
                    raise RuntimeError(f"Missing expert routing weights for {name}")
                handles[name].update(inp[0], routing)
            else:
                handles[name].update(inp[0])

        return _hook

    for module_name, layer in layers.items():
        layer_name = adapter.to_checkpoint_name(module_name, block_idx)
        if adapter.match_ignore(layer_name, ignore_rules):
            continue
        tied_gptq_handle = None
        if args.tie_gptq_handles:
            tied_layer_name = adapter.get_tied_gptq_source(layer_name)
            if tied_layer_name is not None:
                if tied_layer_name not in handles:
                    raise KeyError(
                        f"Cannot tie GPTQ handle {layer_name!r}: source "
                        f"{tied_layer_name!r} has not been created."
                    )
                tied_gptq_handle = handles[tied_layer_name]
        handles[layer_name] = gptq.GPTQ(
            layer, args.group_size, args.sym, args.rel_damp, args.block_size,
            args.quantization_order, layer_scale_method(args, adapter, layer_name),
            # Hessian all-reduce follows the structural predicate, never the
            # ignore rules: only routed experts are rank-local under EP.
            is_distributed=not adapter.is_routed_expert(layer_name),
            tied_gptq_handle=tied_gptq_handle,
        )
        if tied_gptq_handle is None:
            hooks[layer_name] = layer.register_forward_hook(update_handle_hook(layer_name))

    for i in range(len(inputs)):
        adapter.forward_block(
            block, inputs[i].to(device), position_ids[i],
            adapter.move_block_state(block_states[i], device),
        )
    for hook in hooks.values():
        hook.remove()
    dist_utils.barrier(device_ids=[rank])
    return handles, hooks


def quantize(handle, bits):
    qweight, scale, zero = handle.quantize(bits)
    dequantized_weight = quant_utils.dequantize_linear_weight(qweight, scale, zero)
    assert torch.isfinite(dequantized_weight).all().item(), "weight is broken after quantization."
    return qweight, scale, zero, dequantized_weight


def propagate(block, adapter, inputs, position_ids, block_states, device, offload_device):
    for i in range(len(inputs)):
        next_inputs, next_state = adapter.forward_block(
            block, inputs[i].to(device), position_ids[i],
            adapter.move_block_state(block_states[i], device),
        )
        inputs[i] = next_inputs.to(offload_device)
        block_states[i] = adapter.move_block_state(next_state, offload_device)
        assert torch.isfinite(inputs[i]).all().item(), "NaN of inf encountered."


def release(block, prefix, checkpoint, runtime):
    block.to(device="meta")
    if dist_utils.is_main():
        for key in list(checkpoint.param_buffer):
            if key.startswith(prefix):
                checkpoint.param_buffer.pop(key, None)
    torch.cuda.empty_cache()
    gc.collect()


def save_quantization_metadata(args, ignore_rules, adapter=None):
    if args.save_dir and dist_utils.is_main():
        metadata = {
            "bits": args.bits,
            "group_size": args.group_size,
            "sym": args.sym,
            "complete": True,
            # Fully resolved; the packer replays this into quantization_config.ignore.
            "ignore": list(ignore_rules),
            # Layers matching these patterns were GPTQ-quantized to INT8.
            "force_int8": list(args.force_int8 or []),
            "quantize_only_experts": args.quantize_only_experts,
        }
        if getattr(args, "router_weighted", False) or getattr(args, "quantization_scale", "") == "hmse":
            metadata.update(router_weighted=args.router_weighted, clip=args.quantization_scale)
            if args.force_int8:
                metadata.update(non_expert_clip="absmax" if args.quantization_scale == "hmse"
                                else args.quantization_scale, rel_damp=args.rel_damp)
        if adapter is not None:
            metadata.update(adapter.quantization_metadata())
        os.makedirs(args.save_dir, exist_ok=True)
        temporary_path = os.path.join(args.save_dir, "metadata.pt.tmp")
        torch.save(metadata, temporary_path)
        os.replace(temporary_path, os.path.join(args.save_dir, "metadata.pt"))


def cleanup_runtime():
    if dist_utils.is_dist_available_and_initialized():
        dist.destroy_process_group()


def run(args):
    runtime = initialize_runtime(args)
    model_context = build_model_context(args, runtime)
    calibration = prepare_calibration_context(args, runtime, model_context)
    checkpoint = prepare_checkpoint_context(args, runtime, model_context)
    return process(args, runtime, model_context, calibration, checkpoint)


def prepare_block_keys(block_idx, block, prefix, world_size, checkpoint, adapter):
    rank_block_keys = [k for k in block.state_dict()]
    if dist_utils.is_main():
        block_keys_with_prefix = [f"{prefix}{k}" for k in rank_block_keys]
        other_ranks_keys = []
        for i in range(1, world_size):
            other_rank_keys = [None for _ in rank_block_keys]
            dist.recv_object_list(other_rank_keys, src=i)
            block_keys_with_prefix.extend([f"{prefix}{k}" for k in other_rank_keys])
            other_ranks_keys.append(other_rank_keys)
        block_keys_with_prefix = set(block_keys_with_prefix)
    else:
        block_keys_with_prefix = []
        other_ranks_keys = []
        dist.send_object_list(rank_block_keys, dst=0)

    has_routed_experts = adapter.has_routed_experts(rank_block_keys)

    if dist_utils.is_main():
        loaded = loading_utils.ensure_model_params_loaded(
            checkpoint.weight_dir,
            checkpoint.param_buffer,
            block_keys_with_prefix,
            checkpoint.weight_map,
            adapter,
            checkpoint.loaded_shards,
        )
        if loaded:
            dist_utils.print_on_main(f"Loaded block {block_idx} parameters from shards: {loaded}")

    return rank_block_keys, block_keys_with_prefix, other_ranks_keys, has_routed_experts


def load_dense_block(block, prefix, block_keys_with_prefix, checkpoint, adapter, dtype):
    if dist_utils.is_main():
        expected_shapes = {
            f"{prefix}{key}": tuple(tensor.shape)
            for key, tensor in block.state_dict().items()
        }
        materialized_block = loading_utils.materialize_model_state_dict(
            checkpoint.param_buffer,
            block_keys_with_prefix,
            checkpoint.weight_map,
            adapter,
            dtype,
            expected_shapes=expected_shapes,
        )
        block_state_dict = {
            key[len(prefix):]: tensor
            for key, tensor in materialized_block.items()
            if key.startswith(prefix)
        }
        block.load_state_dict(block_state_dict)
        del materialized_block, block_state_dict
    if dist_utils.is_dist_available_and_initialized():
        dist_utils.broadcast_parameters(block)


def load_moe_block(
    block, prefix, rank_block_keys, other_ranks_keys, checkpoint, adapter, dtype, device
):
    if dist_utils.is_main():
        rank_key_sets = [rank_block_keys] + other_ranks_keys
        for target_rank, target_keys in enumerate(rank_key_sets):
            target_model_keys = [f"{prefix}{key}" for key in target_keys]
            expected_shapes = None
            if target_rank == 0:
                expected_shapes = {
                    f"{prefix}{key}": tuple(tensor.shape)
                    for key, tensor in block.state_dict().items()
                }
            materialized_rank = loading_utils.materialize_model_state_dict(
                checkpoint.param_buffer,
                target_model_keys,
                checkpoint.weight_map,
                adapter,
                dtype,
                expected_shapes=expected_shapes,
            )
            rank_state_dict = {
                key[len(prefix):]: tensor
                for key, tensor in materialized_rank.items()
            }
            if target_rank == 0:
                block.load_state_dict(rank_state_dict)
            else:
                local_state_dict = block.state_dict()
                for key in target_keys:
                    tensor = rank_state_dict[key]
                    target_tensor = local_state_dict.get(key)
                    if target_tensor is not None and tensor.shape != target_tensor.shape:
                        raise RuntimeError(
                            f"Shape mismatch for {key}: "
                            f"send={tuple(tensor.shape)}, "
                            f"recv={tuple(target_tensor.shape)}"
                        )
                    send_dtype = tensor.dtype if target_tensor is None else target_tensor.dtype
                    dist.send(tensor.to(device=device, dtype=send_dtype), dst=target_rank)
                del local_state_dict
            del materialized_rank, rank_state_dict
            gc.collect()
    else:
        rank_state_dict = block.state_dict()
        for key in rank_state_dict:
            dist.recv(rank_state_dict[key], src=0)
        block.load_state_dict(rank_state_dict)
        del rank_state_dict


def quantize_shared_handle(handle_name, handle, args, bits):
    dist_utils.print_on_main(f"Quantizing layer {handle_name} (bits={bits})")
    qweight, scale, zero, dequantized_weight = quantize(handle=handle, bits=bits)

    if args.log_error:
        if handle.has_hessian_issues():
            dist_utils.print_on_main(
                "An issue occured on Hessian computation. Output error cannot be estimated."
            )
        else:
            relative_mse = quant_utils.get_relative_mse_error(
                dequantized_weight.float(), handle.layer.weight.float(), handle.H
            )
            dist_utils.print_on_main(f"Relative error: {relative_mse.item():.2e}")
            if args.log_wandb and dist_utils.is_main():
                wandb.log({f"relative_error/{handle_name}": relative_mse.item()}, step=0)

    if args.save_dir and dist_utils.is_main():
        os.makedirs(os.path.join(args.save_dir, handle_name), exist_ok=True)
        torch.save(
            {"qweight": qweight, "scale": scale, "zero": zero, "bits": bits},
            os.path.join(args.save_dir, handle_name, "quantized_weight.pt"),
        )
    handle.layer.weight.data = dequantized_weight
    handle.reset()
    return (
        handle.issue_zero_samples,
        handle.issue_nan_hessian,
        handle.issue_non_invertible,
    )


def quantize_expert_handle(handle_name, handle, args, bits):
    message = f"Quantizing layer {handle_name} (bits={bits})\n"
    qweight, scale, zero, dequantized_weight = quantize(handle, bits)
    message += f"Tokens collected: {handle.tokens_collected}.\n"

    if args.log_error:
        if handle.has_hessian_issues():
            message += "Hessian issue. Output error cannot be estimated.\n"
        else:
            relative_mse = quant_utils.get_relative_mse_error(
                dequantized_weight.float(), handle.layer.weight.float(), handle.H
            )
            message += f"Relative error: {relative_mse.item():.2e}\n"
            if args.log_wandb and dist_utils.is_main():
                wandb.log({f"relative_error/{handle_name}": relative_mse.item()}, step=0)

    if args.save_dir:
        os.makedirs(os.path.join(args.save_dir, handle_name), exist_ok=True)
        torch.save(
            {"qweight": qweight, "scale": scale, "zero": zero, "bits": bits},
            os.path.join(args.save_dir, handle_name, "quantized_weight.pt"),
        )
    handle.layer.weight.data = dequantized_weight
    handle.reset()
    return message, handle.issue_zero_samples, handle.issue_nan_hessian, handle.issue_non_invertible


def process(args, runtime=None, model_context=None, calibration=None, checkpoint=None):
    if runtime is None:
        runtime = initialize_runtime(args)
    if model_context is None:
        model_context = build_model_context(args, runtime)
    if calibration is None:
        calibration = prepare_calibration_context(args, runtime, model_context)
    if checkpoint is None:
        checkpoint = prepare_checkpoint_context(args, runtime, model_context)
    world_size = runtime.world_size
    rank = runtime.rank
    device = runtime.device
    offload_device = runtime.offload_device
    dtype = runtime.dtype
    adapter = model_context.adapter
    model = model_context.model
    ignore_rules = adapter.resolve_ignore(
        args.ignore, args.quantize_only_experts, force_int8=args.force_int8
    )
    dist_utils.print_on_main(
        f"[INFO] quantization scope: {len(ignore_rules)} ignore rule(s), "
        "every other Linear becomes a GPTQ target"
    )
    for rule in ignore_rules:
        dist_utils.print_on_main(f"        ignore: {rule}")
    for rule in args.force_int8 or []:
        dist_utils.print_on_main(f"        force_int8: {rule}")
    inputs = calibration.inputs
    position_ids = calibration.position_ids
    resume_block_idx = get_resume_block_idx(args.save_dir, adapter) if args.resume else 0
    initialize_embeddings(args, runtime, model_context, calibration, checkpoint)
    block_states = calibration.block_states

    transformer_layers = adapter.get_transformer_layers(model)
    for block_idx, block in tqdm(
        enumerate(transformer_layers), desc="Processing transformer blocks", total=len(transformer_layers)
    ):
        prefix = adapter.get_layer_prefix(block_idx)
        # Collect state dict keys from all processes
        rank_block_keys, block_keys_with_prefix, other_ranks_keys, has_routed_experts = prepare_block_keys(
            block_idx, block, prefix, world_size, checkpoint, adapter
        )

        # Put block onto GPU
        block.to_empty(device=device)

        # Dense blocks are replicated on all ranks. MoE blocks may contain rank-local experts.
        if not has_routed_experts:
            load_dense_block(block, prefix, block_keys_with_prefix, checkpoint, adapter, dtype)
        # Materialize one rank at a time so packed experts are never all expanded on rank 0.
        else:
            load_moe_block(
                block,
                prefix,
                rank_block_keys,
                other_ranks_keys,
                checkpoint,
                adapter,
                dtype,
                device,
            )
        # Clear memory before calibration
        torch.cuda.empty_cache()
        gc.collect()

        if block_idx >= resume_block_idx:
            # Collect GPTQ Hessian statistics for the current block.
            handles, hooks = collect(
                block, block_idx, model, args, adapter, ignore_rules,
                inputs, position_ids, block_states, device, rank
            )
            shared_handles = {k: v for k, v in handles.items() if not adapter.is_routed_expert(k)}
            expert_handles = {k: v for k, v in handles.items() if k not in shared_handles}

            # Quantized shared handles first
            num_issue_zero_samples = 0
            num_issue_nan_hessian = 0
            num_issue_non_invertible = 0
            for handle_name, handle in shared_handles.items():
                issue_zero_samples, issue_nan_hessian, issue_non_invertible = quantize_shared_handle(
                    handle_name, handle, args,
                    adapter.resolve_layer_bits(handle_name, args.bits, args.force_int8),
                )
                num_issue_zero_samples += issue_zero_samples
                num_issue_nan_hessian += issue_nan_hessian
                num_issue_non_invertible += issue_non_invertible

            dist_utils.print_on_main("-" * 10)
            dist_utils.print_on_main(f"GPTQ calibration issues for shared modules:")
            dist_utils.print_on_main(f"Zero Hessian: {num_issue_zero_samples}")
            dist_utils.print_on_main(f"Non-invertible: {num_issue_non_invertible}")
            dist_utils.print_on_main(f"NaN Hessian: {num_issue_nan_hessian}")
            dist_utils.print_on_main("-" * 10)

            # Quantize experts
            num_issue_zero_samples = 0
            num_issue_nan_hessian = 0
            num_issue_non_invertible = 0
            if len(expert_handles) > 0:
                dist_utils.print_on_main(f"Processing experts")

                expert_messages = None
                if dist_utils.is_main():
                    expert_messages = [None for _ in range(world_size)]
                rank_expert_message = ""

                for handle_name, handle in expert_handles.items():
                    message, issue_zero_samples, issue_nan_hessian, issue_non_invertible = quantize_expert_handle(
                        handle_name, handle, args,
                        adapter.resolve_layer_bits(handle_name, args.bits, args.force_int8),
                    )
                    rank_expert_message += message
                    num_issue_zero_samples += issue_zero_samples
                    num_issue_nan_hessian += issue_nan_hessian
                    num_issue_non_invertible += issue_non_invertible

                dist_utils.barrier(device_ids=[rank])

                if dist_utils.is_dist_available_and_initialized():
                    dist.gather_object(rank_expert_message, expert_messages)
                    if dist_utils.is_main():
                        for expert_message in expert_messages:
                            dist_utils.print_on_main(expert_message)
                else:
                    dist_utils.print_on_main(rank_expert_message)

                # TODO sync data from other processes
                dist_utils.print_on_main("-" * 10)
                dist_utils.print_on_main(f"GPTQ calibration issues for expert modules:")
                dist_utils.print_on_main(f"Zero Hessian: {num_issue_zero_samples}")
                dist_utils.print_on_main(f"Non-invertible: {num_issue_non_invertible}")
                dist_utils.print_on_main(f"NaN Hessian: {num_issue_nan_hessian}")
                dist_utils.print_on_main("-" * 10)

            del handles
            del shared_handles
            del expert_handles
            del hooks
            torch.cuda.empty_cache()
            gc.collect()
        else:
            dist_utils.print_on_main(f"Block {block_idx} is already quantized. Skipping quantization.")

        propagate(block, adapter, inputs, position_ids, block_states, device, offload_device)

        release(block, prefix, checkpoint, runtime)
        if block_idx == getattr(args, "pilot_last_layer", None):
            dist_utils.barrier(device_ids=[rank])
            cleanup_runtime()
            return

    adapter.quantize_output_head(model, args, runtime, inputs, checkpoint.weight_dir, quantize_shared_handle)
    dist_utils.barrier(device_ids=[rank])
    save_quantization_metadata(args, ignore_rules, adapter)
    cleanup_runtime()


def main():
    return run(parse_args())


if __name__ == "__main__":
    main()
