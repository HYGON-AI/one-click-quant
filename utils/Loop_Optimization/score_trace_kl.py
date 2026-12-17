#!/usr/bin/env python3
"""Score fixed next-token positions using SGLang or a local vLLM engine."""
import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
        return checksum.hexdigest()


def request_json(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def sglang_positions(endpoint, tokens, start, **params):
    # SGLang places an unscored slot first, including when logprob_start_len > 0.
    offset = start - 1
    result = request_json(endpoint + "/generate", {
        "input_ids": tokens, "sampling_params": {"temperature": 1, "max_new_tokens": 1},
        "return_logprob": True, "logprob_start_len": offset, **params,
    })["meta_info"]
    actual = [entry[1] for entry in result["input_token_logprobs"]]
    if actual != tokens[offset:]:
        raise ValueError("Serving endpoint returned different token IDs or positions")
    field = "input_top_logprobs" if "top_logprobs_num" in params else "input_token_ids_logprobs"
    rows = result[field]
    if len(rows) != len(actual):
        raise ValueError("Incomplete prompt distribution rows")
    for entries in rows[1:]:
        values = {entry[1]: entry[0] for entry in entries}
        if (len(values) != len(entries) or not values
                or any(type(i) is not int or i < 0 or not math.isfinite(v) or v > 0
                       for i, v in values.items())):
            raise ValueError("Invalid log probabilities or repeated token IDs")
        yield values


def vllm_reader(args):
    from vllm import LLM, SamplingParams

    options = json.loads(args.engine_options)
    options.setdefault("max_logprobs", max(args.top_k, args.probe_k))
    if options.get("logprobs_mode", "raw_logprobs") != "raw_logprobs":
        raise ValueError("KL requires raw log probabilities")
    engine = LLM(model=args.served_model, **options)
    has_sparse = "prompt_logprob_token_ids" in getattr(SamplingParams, "__struct_fields__", ())

    def run(prompts, k):
        params = SamplingParams(temperature=1, max_tokens=1, prompt_logprobs=k, detokenize=False)
        outputs = engine.generate([{"prompt_token_ids": ids} for ids in prompts],
                                  sampling_params=params, use_tqdm=False)
        if len(outputs) != len(prompts):
            raise ValueError("Incomplete vLLM output batch")
        for ids, out in zip(prompts, outputs):
            if list(out.prompt_token_ids) != ids or len(out.prompt_logprobs) != len(ids):
                raise ValueError("vLLM prompt positions or tokens changed")
            yield out.prompt_logprobs

    def read(tokens, start, reference=None):
        if reference is not None and has_sparse and not args.vllm_compat:
            ids = [[i for i, _ in row] for row in reference]
            params = SamplingParams(temperature=1, max_tokens=1, detokenize=False,
                                    prompt_logprob_start=start - 1, prompt_logprob_token_ids=ids)
            output, = engine.generate([{"prompt_token_ids": tokens}], sampling_params=params,
                                      use_tqdm=False)
            matrix = getattr(output, "prompt_token_id_logprobs", None)
            if matrix is None or list(output.prompt_token_ids) != tokens:
                raise ValueError("Missing or misaligned sparse prompt scores; check the HCU plugin or use --vllm-compat")
            for token_ids, logprobs in zip(ids, matrix, strict=True):
                yield dict(zip(token_ids, map(float, logprobs), strict=True))
            return
        k = args.top_k if reference is None else args.probe_k
        rows = next(run([tokens], k))[start:]
        if reference is None:
            for row in rows:
                # vLLM may also return the actual next token outside the top K.
                yield {i: v.logprob for i, v in sorted(row.items(),
                       key=lambda item: (-item[1].logprob, item[0]))[:k]}
            return
        selected = [{} for _ in rows]
        missing = []
        for j, (row, pairs) in enumerate(zip(rows, reference, strict=True)):
            for i, _ in pairs:
                if i in row:
                    selected[j][i] = row[i].logprob
                else:
                    missing.append((j, i))
        # An observed prompt token's raw logprob is returned even with prompt_logprobs=0.
        # Appending token i scores i under the same prefix, without changing that prefix.
        for n in range(0, len(missing), 32):
            batch = missing[n:n + 32]
            prompts = [tokens[:start + j] + [i] for j, i in batch]
            for (j, i), result in zip(batch, run(prompts, 0), strict=True):
                selected[j][i] = result[-1][i].logprob
        yield from selected

    return read


def serving_reader(args):
    if args.endpoint is None:
        return vllm_reader(args)
    endpoint = args.endpoint.rstrip("/")
    if request_json(endpoint + "/get_model_info")["model_path"] != args.served_model:
        raise ValueError("endpoint model_path differs from --served-model")

    def read(tokens, start, reference=None):
        if reference is None:
            yield from sglang_positions(endpoint, tokens, start, top_logprobs_num=args.top_k)
        else:
            union = sorted({i for row in reference for i, _ in row})
            rows = sglang_positions(endpoint, tokens, start, token_ids_logprob=union)
            for pairs, row in zip(reference, rows, strict=True):
                yield {i: row[i] for i, _ in pairs}

    return read


def traces(stream):
    count = 0
    for line in stream:
        record = json.loads(line)
        tokens = record["token_ids"]
        start = record["score_start"]
        if (not isinstance(tokens, list) or any(type(t) is not int or t < 0 for t in tokens)
                or type(start) is not int or not 1 <= start < len(tokens)):
            raise ValueError("Expected token_ids and a valid first completion position score_start")
        count += 1
        yield tokens, start
    if not count:
        raise ValueError("Empty trace set")


def cache_teacher(args, header, read):
    with tempfile.NamedTemporaryFile(mode="w", dir=args.cache.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(json.dumps(header) + "\n")
            with args.traces.open() as stream:
                for tokens, start in traces(stream):
                    rows = []
                    for top in read(tokens, start):
                        if len(top) != args.top_k:
                            raise ValueError("Incomplete teacher top-K (check server limit/vocabulary)")
                        pooled_distribution(list(top.values()))
                        rows.append(list(top.items()))
                    if len(rows) != len(tokens) - start:
                        raise ValueError("Incomplete teacher trace")
                    out.write(json.dumps(rows, separators=(",", ":")) + "\n")
            out.flush()
            os.link(temp, args.cache)  # Publish only complete caches, never replace another run.
        finally:
            temp.unlink()


def pooled_distribution(log_probs):
    if any(not math.isfinite(v) or v > 0 for v in log_probs):
        raise ValueError("Non-finite or positive log probability")
    mass = math.fsum(math.exp(v) for v in log_probs)
    if mass > 1.00001:
        raise ValueError("Selected token probabilities sum to more than one")
    # Roundoff in returned FP32 logprobs matters when the selected IDs cover almost all mass.
    tail = max(1e-7, 1.0 - mass)
    normalizer = math.log(mass + tail)
    return [v - normalizer for v in [*log_probs, math.log(tail)]]


def score(args, header, read):
    total = count = n_traces = 0
    checksum = hashlib.sha256()
    with args.traces.open() as source, args.cache.open("rb") as cache:
        first = cache.readline()
        if json.loads(first) != header:
            raise ValueError("Teacher cache mismatch: check traces, protocol, teacher and top-K")
        checksum.update(first)
        for tokens, start in traces(source):
            line = cache.readline()
            checksum.update(line)
            teacher = json.loads(line)
            if len(teacher) != len(tokens) - start:
                raise ValueError("Teacher cache position count mismatch")
            # Native vLLM returns all prompt positions in one prefill.
            step = args.block_size if args.endpoint else len(teacher)
            for j in range(0, len(teacher), step):
                block = teacher[j:j + step]
                end = start + j + len(block)
                candidate = read(tokens[:end], start + j, block)
                for reference, actual in zip(block, candidate, strict=True):
                    ids = [token for token, _ in reference]
                    if len(set(ids)) != args.top_k or len(ids) != args.top_k or set(actual) != set(ids):
                        raise ValueError("Teacher/candidate token support is incomplete")
                    p = pooled_distribution([lp for _, lp in reference])
                    q = pooled_distribution([actual[i] for i in ids])
                    total += math.fsum(math.exp(x) * (x - y) for x, y in zip(p, q))
                    count += 1
            n_traces += 1
        if cache.readline():
            raise ValueError("Extra teacher cache records")
    return {**header, "candidate": args.served_model, "metric": "pooled_forward_kl_nats_per_token",
            "mean_kl": max(0.0, total / count), "tokens": count, "traces": n_traces,
            "teacher_cache_sha256": checksum.hexdigest(),
            "scoring": {"block_size": args.block_size, "probe_k": args.probe_k, "vllm_compat": args.vllm_compat}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["teacher", "score"])
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--endpoint", help="SGLang base URL")
    backend.add_argument("--vllm", action="store_true", help="Load served-model with vllm.LLM")
    parser.add_argument("--vllm-compat", action="store_true", help="Use top-K plus exact prompt-token re-scoring")
    parser.add_argument("--engine-options", default="{}", help="vLLM LLM kwargs as JSON")
    parser.add_argument("--probe-k", type=int, default=None, help="vLLM candidate top K before exact re-scoring")
    parser.add_argument("--served-model", required=True, help="Deployed SGLang model_path or local vLLM checkpoint")
    parser.add_argument("--teacher-model", required=True, help="Exact model path expected for the teacher")
    parser.add_argument("--teacher-id", required=True, help="Frozen teacher checkpoint identity")
    parser.add_argument("--protocol-id", required=True, help="Tokenizer revision, runtime, TP and settings fingerprint")
    parser.add_argument("--traces", required=True, type=Path, help="JSONL with token_ids and score_start")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=16, help="Candidate positions per request")
    args = parser.parse_args()
    if args.top_k < 1 or args.block_size < 1:
        parser.error("top-k and block-size must be positive")
    if args.probe_k is None:
        args.probe_k = args.top_k
    if args.probe_k < 1:
        parser.error("probe-k must be positive")
    if args.action == "teacher" and args.cache.exists():
        parser.error("teacher cache already exists")
    if args.action == "teacher" and args.served_model != args.teacher_model:
        parser.error("loaded teacher must match --teacher-model")
    header = {"version": 1, "teacher": args.teacher_id, "protocol": args.protocol_id,
              "teacher_model": args.teacher_model, "backend": "sglang" if args.endpoint else "vllm",
              "traces_sha256": digest(args.traces), "top_k": args.top_k}
    if args.vllm:
        # Quantized checkpoint selection may require a different loader.
        options = json.loads(args.engine_options)
        header["engine_options"] = {k: v for k, v in options.items()
                                    if k not in ("quantization", "load_format", "max_logprobs")}
    if args.action == "score":
        with args.cache.open() as cache:
            if json.loads(cache.readline()) != header:
                parser.error("cache does not match requested teacher, traces or protocol")
    read = serving_reader(args)
    if args.action == "teacher":
        cache_teacher(args, header, read)
    else:
        print(json.dumps(score(args, header, read), allow_nan=False))


if __name__ == "__main__":
    main()
