#!/usr/bin/env python3
"""Build token-matched original and BF16-generated calibration pairs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .score_trace_kl import digest, request_json


def token_ids(ids):
    return isinstance(ids, list) and bool(ids) and all(type(token) is int and token >= 0 for token in ids)


def paired_answers(examples, generate, *, max_answer_tokens=128, batch_size=16):
    """Reuse each prefix and truncate both answers to their shared length."""
    if min(batch_size, max_answer_tokens) < 1:
        raise ValueError("Answer token limit and batch size must be positive")
    if not examples or any(not token_ids(prompt) or not token_ids(answer) for prompt, answer in examples):
        raise ValueError("Calibration inputs must contain nonempty prompt and original token IDs")
    rows = []
    for offset in range(0, len(examples), batch_size):
        batch = examples[offset:offset + batch_size]
        choices = generate([prompt for prompt, _ in batch], max_answer_tokens)
        if (not isinstance(choices, list) or len(choices) != len(batch)
                or any(not isinstance(choice, dict) or type(choice.get("index")) is not int for choice in choices)):
            raise ValueError("Teacher returned an incomplete or invalid batch")
        choices = sorted(choices, key=lambda choice: choice["index"])
        for index, ((prompt, original), choice) in enumerate(zip(batch, choices)):
            bf16 = choice.get("token_ids")
            if choice["index"] != index or choice.get("prompt_token_ids") != prompt or not token_ids(bf16):
                raise ValueError("Teacher returned different prompt IDs or no usable answer")
            length = min(len(original), len(bf16), max_answer_tokens)
            rows.append({"prompt": prompt, "original": original[:length], "bf16": bf16[:length]})
    return {
        "summary": {"pairs": len(rows), "prompt_tokens": sum(len(row["prompt"]) for row in rows),
                    "answer_tokens_per_recipe": sum(len(row["bf16"]) for row in rows)},
        "pairs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL rows with prompt and original token IDs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True, help="vLLM OpenAI API base URL ending in /v1")
    parser.add_argument("--served-model", required=True)
    parser.add_argument("--teacher-id", required=True, help="BF16 checkpoint revision or fingerprint")
    parser.add_argument("--max-answer-tokens", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if os.path.lexists(args.output):
        parser.error("output already exists")
    snapshot = args.input.read_bytes()
    examples = []
    for line in snapshot.splitlines():
        if line.strip():
            row = json.loads(line)
            examples.append((row["prompt"], row["original"]))

    def generate(prompts, limit):
        result = request_json(args.endpoint.rstrip("/") + "/completions", {
            "model": args.served_model, "prompt": prompts, "max_tokens": limit,
            "temperature": 0, "seed": args.seed, "return_token_ids": True,
        })
        if result["model"] != args.served_model:
            raise ValueError("Unexpected BF16 serving model")
        return result["choices"]

    result = paired_answers(examples, generate, max_answer_tokens=args.max_answer_tokens,
                            batch_size=args.batch_size)
    result["summary"].update(teacher_id=args.teacher_id, served_model=args.served_model,
                             input_sha256=hashlib.sha256(snapshot).hexdigest(), seed=args.seed,
                             max_answer_tokens=args.max_answer_tokens, batch_size=args.batch_size)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(result) + "\n")
        os.link(temporary, args.output)
    finally:
        if temporary is not None:
            temporary.unlink()
    print(json.dumps({**result["summary"], "output_sha256": digest(args.output)}))


if __name__ == "__main__":
    main()
