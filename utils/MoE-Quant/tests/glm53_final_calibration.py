"""Download and sample the pinned Nemotron sources for GLM-5.3 final."""
import hashlib
import os
import time
from pathlib import Path

import requests
from filelock import FileLock

# nvidia/Nemotron-SFT-Agentic-v{version}, data/{subset}.jsonl, revision, bytes, ranges
SOURCES = {
    4: ("knowledge_agent", "18b60c5a9925a85b6c45a6b6ca53e57a18701a51", 8188427258, 19),
    2: ("interactive_agent", "7c804833427f633ccd53b582dbf02525fd680f78", 6321319053, 9),
}
# SHA-256 of the full JSONL files (Hugging Face LFS object IDs).
SOURCE_SHA = {
    4: "d61de107071159124ee0c776e0ad52e342347816fc25bdb5e890edf6165c7c68",
    2: "71a9adaad0dc4b316803f12f33e6aace8f3ec7d83679196f907d6ad32d61298f",
}
FINAL_SHA = "5e78c69541a5d7db1db78b087b57b664930c3941f1b43e713a1ef120e1c3a340"


def verify_source(path, size, expected):
    if path.stat().st_size != size:
        raise ValueError(f"Wrong size for {path}. Expected {size} bytes.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Check the dataset revision.")


def download_source(url, path, size, expected):
    """Only publish a complete, verified file. Keep partial transfers for the next run."""
    partial = path.with_name(path.name + ".part")
    for attempt in range(4):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset >= size:
            break
        headers = {"Accept-Encoding": "identity", "Range": f"bytes={offset}-"}
        print(f"Downloading {path.name} from byte {offset} of {size}", flush=True)
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    if response.headers.get("Content-Range") != f"bytes {offset}-{size-1}/{size}":
                        raise ValueError(f"Unexpected Content-Range for {path.name}")
                elif response.status_code != 200 or offset:
                    raise ValueError(f"Server did not honor the range for {partial}")
                with partial.open("ab") as out:
                    next_report = offset + 256 * 1024**2
                    for block in response.iter_content(1024**2):
                        if out.tell() + len(block) > size:
                            raise ValueError(f"Unexpected response size for {path.name}")
                        out.write(block)
                        if out.tell() >= next_report:
                            next_report += 256 * 1024**2
                            print(f"{path.name} {out.tell() / size:.1%}", flush=True)
            if partial.stat().st_size == size:
                break
            raise requests.ConnectionError("Incomplete response")
        except requests.RequestException as exc:
            if attempt == 3:
                raise RuntimeError(f"Download failed for {path.name}. Rerun to resume {partial}.") from exc
            print(f"Retrying {path.name} after {type(exc).__name__}", flush=True)
            time.sleep(2 ** attempt)
    try:
        verify_source(partial, size, expected)
    except ValueError:
        # A corrupted partial file cannot be resumed safely.
        partial.unlink()
        raise
    partial.replace(path)


def ensure_sources(src, offline=False):
    offline = offline or os.getenv("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "TRUE", "YES"}
    for ver, (subset, revision, size, _) in SOURCES.items():
        path = src / f"{subset}.jsonl"
        if path.exists():
            verify_source(path, size, SOURCE_SHA[ver])
            continue
        if offline:
            raise FileNotFoundError(f"Offline mode requires {path} at revision {revision}")
        src.mkdir(parents=True, exist_ok=True)
        url = (f"https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v{ver}"
               f"/resolve/{revision}/data/{path.name}")
        with FileLock(str(path) + ".lock"):
            if path.exists():
                verify_source(path, size, SOURCE_SHA[ver])
            else:
                download_source(url, path, size, SOURCE_SHA[ver])
        print(f"Verified {path}", flush=True)


def read_parts(src, ver):
    """Reproduce the byte ranges and source names used by the original sampler."""
    subset, revision, size, count = SOURCES[ver]
    path = src / f"{subset}.jsonl"
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Expected {path} from nvidia/Nemotron-SFT-Agentic-v{ver} at {revision}")
    with path.open("rb") as stream:
        for i in range(count):
            stream.seek(int(size * ((i * 0.618033988749895) % 1)))
            yield Path(f"v{ver}-{i:02d}.part"), stream.read(4 * 1024**2)


TEMPLATES = {
'policy':[
'Reward points expire after {a} days. The points were issued {b} days ago. Explain whether they have expired.',
'A plan requires at least {b} paid invoices. The client has {a} paid and two pending. Is the client eligible?',
'A courier can reroute parcels only before dispatch. Tracking shows dispatched. The customer has {b} parcels. What is allowed?',
'Free delivery applies above {a} dollars after discounts. Order total is {b} dollars and the voucher is 5 dollars. Explain eligibility.'],
'tool':[
'Output only a JSON call. Use search_item(code) or return_item(code,reason). The buyer wants details for SKU K{a}{b}.',
'Extract start_hour and duration_minutes into JSON. The meeting begins at {h}:00 and lasts {a} minutes.',
'Choose list_tickets, close_ticket or ask_user. The user wants one of their {a} tickets closed but gave no ID. Explain.',
'Return JSON with currency, total and count. A receipt lists {b} units at {a} euros each.'],
'comparison':[
'Storage costs {a} dollars monthly or {b} dollars per quarter. Compare annual totals for a full year.',
'A coupon saves {b}% up to {a} dollars. A purchase costs 150 dollars. Calculate the discount.',
'An invoice for {a} was followed by a partial payment of {h}. Compute the remaining amount.',
'Two train routes take {a} and {b} minutes. The first also has a 9 minute wait. Which is faster?'],
'general':[
'Write a short Python function to keep integers between {a} and {b} inclusive, regardless of which bound is larger.',
'Explain in one sentence what HTTP status 4{h} might mean when reading a server log. Do not guess an unknown code.',
'请用一句话概括这段话。仓库收到{a}件货品，发出{b}件，原本有充足库存。',
'Translate into English: 预计周五下午{h}点送达，包裹编号为Q{a}{b}。']}


def prefixes(model):
    """The original 16 synthetic tasks with four fixed sets of values."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    i = 0
    for a, b, h in [(16, 42, 11), (35, 18, 13), (20, 20, 10), (52, 54, 12)]:
        for items in TEMPLATES.values():
            for line in items:
                prompt = line.format(a=a, b=b, h=h)
                text = ("[gMASK]<sop><|system|>Answer clearly. Use the provided facts.<|user|>"
                        + prompt + "<|assistant|><think></think>")
                ids = tok.encode(text, add_special_tokens=False).ids
                yield dict(id=f"calibration-banking-{i:04d}", turn=0, split="calibration",
                           calls=0, score_start=max(1, len(ids)-1), token_ids=ids,
                           source="banking_fixed_prefix")
                i += 1
