"""Build complete no-thinking GLM-5.3 tool-use calibration trajectories from Nemotron JSONL ranges."""
import argparse
import collections
import hashlib
import json
import random
import statistics
from pathlib import Path

from transformers import AutoTokenizer

def sha(data):
    return hashlib.sha256(data).hexdigest()


def convert(r, ver, tok):
    uid = r["uuid"] if ver == 4 else r["metadata"]["uuid"]
    messages, tools = r["messages"], r["tools"]
    if not uid or not tools or messages[-1]["role"] != "assistant" or not messages[-1].get("content"):
        raise ValueError("incomplete")
    names = {t["function"]["name"] for t in tools}
    pending = {}
    calls = users = 0
    for m in messages:
        role = m["role"]
        if role == "tool":
            name = pending.pop(m["tool_call_id"], None)
            if not name or (m.get("name") and name != m["name"]) or not m.get("content"):
                raise ValueError("bad_result")
            continue
        if pending or role not in ("system", "user", "assistant"):
            raise ValueError("bad_order")
        if role == "user":
            users += 1
        if role == "assistant":
            m.pop("reasoning_content", None)
            for c in m.get("tool_calls") or []:
                f = c["function"]
                if isinstance(f["arguments"], str):
                    f["arguments"] = json.loads(f["arguments"])
                if not isinstance(f["arguments"], dict) or f["name"] not in names or c["id"] in pending:
                    raise ValueError("bad_call")
                pending[c["id"]] = f["name"]
                calls += 1
    if pending or calls < 2 or not users:
        raise ValueError("too_few_calls")
    text = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=False, tokenize=False)
    if text.count("<tool_response>") < calls or text.count("<tool_call>") < calls + 1:
        raise ValueError("missing_tools")
    if any(x in text.lower() for x in ("banking_knowledge", "tau3_bench", "tau2-bench", "tau-bench")):
        raise ValueError("benchmark_reference")
    ids = tok.encode(text, add_special_tokens=False)
    last = tok.convert_tokens_to_ids("<|assistant|>")
    start = len(ids) - ids[::-1].index(last)
    return dict(id=f"calibration-v{ver}-{uid}", turn=users, split="calibration", calls=calls,
                score_start=start, token_ids=ids), sha(text.encode())


def collect(src, ver, tok, final=False):
    counts = collections.Counter()
    rows = []
    seen = set()
    if final:
        from glm53_final_calibration import read_parts
        parts = read_parts(src, ver)
    else:
        parts = ((p, p.read_bytes()) for p in sorted((src/"chunks").glob(f"v{ver}-*.part")))
    for part, data in parts:
        lines = data.split(b"\n")
        for i, raw in enumerate(lines[:-1]):
            if i == 0 and part.stem != f"v{ver}-00":
                continue
            try:
                row, key = convert(json.loads(raw), ver, tok)
            except (ValueError, TypeError, KeyError) as e:
                counts[str(e)[:48]] += 1
                continue
            if row["id"] in seen or key in seen:
                counts["duplicate"] += 1
                continue
            seen.update((key, row["id"]))
            row["source"] = [part.name, i]
            rows.append(row)
    print("v", ver, "reject", counts.most_common(8), "accepted", len(rows), flush=True)
    for n in (4096, 8192, 12288, 16384, 24576, 32768):
        fit = [x for x in rows if len(x["token_ids"]) <= n]
        print(n, len(fit), "multi_user", sum(x["turn"] >= 2 for x in fit), flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/work"))
    p.add_argument("--model", type=Path, default=Path("/bf16"))
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--knowledge", type=int, default=256)
    p.add_argument("--final", action="store_true", help="Download missing Nemotron files and build the 576-row calibration.")
    p.add_argument("--offline", action="store_true", help="Use local data only, never download.")
    args = p.parse_args()
    if args.final:
        from glm53_final_calibration import SOURCES, FINAL_SHA, ensure_sources, prefixes
        if args.length != 8192 or args.knowledge != 256:
            p.error("--final requires --length 8192 and --knowledge 256")
    src, dest = args.root/"source", args.root/"data"
    dest.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    assert tok.chat_template == (args.model/"chat_template.jinja").read_text()
    if args.final:
        ensure_sources(src, offline=args.offline)
    rng = random.Random(53)
    buckets = [[] for _ in range(8)]
    stats = {"limit":args.length, "seed":53, "reasoning_content":False,
             "hashes":{f:sha((args.model/f).read_bytes()) for f in
                       ("tokenizer.json","tokenizer_config.json","chat_template.jinja")}}
    assert 0 < args.knowledge < 512 and args.knowledge % 8 == 0
    pools = {v:collect(src,v,tok,args.final) for v in (4,2)}
    for ver, size, name in [(4,args.knowledge,"knowledge_agent"),(2,512-args.knowledge,"interactive_agent")]:
        fit = [x for x in pools[ver] if len(x["token_ids"]) <= args.length]
        rng.shuffle(fit)
        fit.sort(key=lambda r:r["turn"] < 2)
        if len(fit) < size:
            raise ValueError(f"v{ver} only {len(fit)} eligible trajectories for {size} requested")
        keep = sorted(fit[:size], key=lambda r:len(r["token_ids"]))
        for i in range(0,size,8):
            group = keep[i:i+8]
            rng.shuffle(group)
            for bucket, row in zip(buckets, group):
                bucket.append(row)
        sizes = [len(x["token_ids"]) for x in keep]
        stats[name] = dict(version=ver, revision=(SOURCES[ver][1] if args.final else
                           json.loads((src/f"v{ver}.json").read_text())["sha"]),
                           count=size, tokens=sum(sizes), median=statistics.median(sizes),
                           min=min(sizes), max=max(sizes), multi_user=sum(x["turn"]>=2 for x in keep),
                           calls=sum(x["calls"] for x in keep))
    tmp = dest/"calibration.tmp"
    with tmp.open("w") as out:
        for bucket in buckets:
            rng.shuffle(bucket)
            for row in bucket:
                print(json.dumps(row,separators=(",",":")), file=out)
        if args.final:
            for row in prefixes(args.model):
                print(json.dumps(row, separators=(",", ":")), file=out)
            stats["fixed_prefixes"] = 64
    if args.final and sha(tmp.read_bytes()) != FINAL_SHA:
        raise ValueError("Calibration hash mismatch. Check dataset revisions, BF16 tokenizer and chat template.")
    from src.data_utils import load_token_traces
    count = 576 if args.final else 512
    traces = load_token_traces(tmp, count, args.length, json.loads((args.model/"config.json").read_text())["vocab_size"])
    stats["rank_tokens"] = [sum(x.numel() for x in traces[i:i+count//8]) for i in range(0,count,count//8)]
    stats["sha256"] = sha(tmp.read_bytes())
    print(json.dumps(stats,indent=2))
    tmp.replace(dest/"calibration.jsonl")
    (dest/"stats.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__ == "__main__":
    main()
