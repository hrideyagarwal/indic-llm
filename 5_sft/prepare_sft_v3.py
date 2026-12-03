"""v3 data = v2 data + every English->Hindi translation pair also in the reverse direction (Hindi->English).
Fixes v2 answering Hindi->English requests in Hindi (all of its translation training went English->Hindi).
Reversed pairs that match any FLORES test/dev sentence are removed (leakage check).
Run from 5_sft:  python prepare_sft_v3.py"""
import json, random, re
from collections import Counter
from huggingface_hub import hf_hub_download

random.seed(42)
U, A = "<|user|>\n", "<|assistant|>\n"
HIEN = "Translate the following Hindi sentence into English."     # same wording as the evaluation


def key(s):
    return re.sub(r"\W+", "", str(s).lower())[:200]


blocked = set()
for d in ("en_hi", "hi_en"):
    for split in ("test", "dev"):
        path = hf_hub_download("google/IndicGenBench_flores_in", f"flores_{d}_{split}.json", repo_type="dataset")
        for ex in json.load(open(path, encoding="utf-8"))["examples"]:
            blocked |= {key(ex["source"]), key(ex["target"])}
print(f"Blocked FLORES sentences: {len(blocked):,}")

rows = [json.loads(l) for l in open("sft_train_v2.jsonl", encoding="utf-8")]
rev, stats = [], Counter()
for r in rows:
    lines = r["prompt"].split("\n")
    if r["source"] == "nmt_extra":            # <|user|> / instruction / "" / अंग्रेज़ी: src / हिंदी: / <|assistant|>
        src = next((l[len("अंग्रेज़ी: "):] for l in lines if l.startswith("अंग्रेज़ी: ")), None)
    elif r["source"] == "nmt-seed":           # <|user|> / instruction / src / <|assistant|>
        src = lines[2] if len(lines) > 2 else None
    else:
        continue
    hi, en = r["completion"].strip(), (src or "").strip()
    if not hi or not en:
        stats[r["source"] + " (could not parse)"] += 1
        continue
    if key(hi) in blocked or key(en) in blocked:
        stats[r["source"] + " (leak removed)"] += 1
        continue
    rev.append({"prompt": U + f"{HIEN}\n\nHindi: {hi}\nEnglish:\n" + A, "completion": en, "source": r["source"] + "_rev"})

train = rows + rev
random.shuffle(train)
with open("sft_train_v3.jsonl", "w", encoding="utf-8") as f:
    for r in train:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
lines = [f"v2 examples: {len(rows):,} | reversed (Hindi->English) added: {len(rev):,} {dict(Counter(r['source'] for r in rev))}",
         f"TOTAL: {len(train):,} | optimiser steps (16 per step): {-(-len(train) // 16):,}",
         "Skipped: " + (", ".join(f"{k}: {v}" for k, v in stats.items()) or "none")]
for s in ("nmt_extra_rev", "nmt-seed_rev"):
    ex = next((r for r in rev if r["source"] == s), None)
    if ex:
        lines.append(f"\n--- example [{s}] ---\n{ex['prompt']}{ex['completion']}")
text = "\n".join(lines)
print(text)
open("sft_v3_data_report.txt", "w", encoding="utf-8").write(text + "\n")
