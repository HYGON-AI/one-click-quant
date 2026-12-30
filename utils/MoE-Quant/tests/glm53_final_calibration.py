"""Data selection for GLM-5.3 final. Supply the two original JSONL files locally."""
from pathlib import Path

from tokenizers import Tokenizer

# nvidia/Nemotron-SFT-Agentic-v{version}, data/{subset}.jsonl, revision, bytes, ranges
SOURCES = {
    4: ("knowledge_agent", "18b60c5a9925a85b6c45a6b6ca53e57a18701a51", 8188427258, 19),
    2: ("interactive_agent", "7c804833427f633ccd53b582dbf02525fd680f78", 6321319053, 9),
}
FINAL_SHA = "5e78c69541a5d7db1db78b087b57b664930c3941f1b43e713a1ef120e1c3a340"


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
