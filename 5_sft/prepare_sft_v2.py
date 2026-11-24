"""Builds sft_train_v2.jsonl = the original instruction mix + task-aware examples from the
official IndicGenBench TRAIN splits (summaries, XQuAD, XorQA) + extra English->Hindi translation pairs.
Anything that also appears in an IndicGenBench test or dev set is removed (leakage check).
Run from the 5_sft folder:  python prepare_sft_v2.py"""
import json, os, random, re
from collections import Counter
from datasets import load_dataset
from huggingface_hub import hf_hub_download

random.seed(42)
T = os.environ.get("HF_TOKEN")
U, A = "<|user|>\n", "<|assistant|>\n"
MAX_CHARS = 2800                 # prompt + answer, keeps examples under ~1,024 tokens
LIMIT = {"igb_crosssum": 3000, "igb_xquad": 3000, "igb_xorqa": 3000, "nmt_extra": 10000}
REPEAT = 5      # the IndicGenBench train splits are tiny (~100 per task), so each task example is repeated

# The same instructions the evaluation uses (eval_igb.py), without its solved example
SUM = "नीचे दिए गए अंग्रेज़ी लेख का सारांश हिंदी में एक-दो वाक्यों में लिखिए।"
TRN = "नीचे दिए गए अंग्रेज़ी वाक्य का हिंदी में अनुवाद कीजिए।"
XQ = "नीचे दिए गए अनुच्छेद के आधार पर प्रश्न का संक्षिप्त उत्तर दीजिए। केवल उत्तर लिखिए।"
XO = "नीचे अंग्रेज़ी में एक अनुच्छेद और हिंदी में एक प्रश्न दिया गया है। प्रश्न का संक्षिप्त उत्तर हिंदी में दीजिए। केवल उत्तर लिखिए।"


def one_line(s, limit=None):
    s = " ".join(str(s).split())
    return s[:limit] if limit else s


def key(s):
    """Normalised text used for the leakage check."""
    return re.sub(r"\W+", "", str(s).lower())[:200]


def igb(repo, fname):
    return json.load(open(hf_hub_download(repo, fname, repo_type="dataset"), encoding="utf-8"))["examples"]


REPOS = {"crosssum": ("google/IndicGenBench_crosssum_in", "crosssum_english-hi_{}.json"),
         "xquad": ("google/IndicGenBench_xquad_in", "xquad_hi_{}.json"),
         "xorqa": ("google/IndicGenBench_xorqa_in", "xorqa_hi_{}.json"),
         "flores": ("google/IndicGenBench_flores_in", "flores_en_hi_{}.json")}

# 1. Everything in the test and dev sets, so none of it can enter training
blocked = set()
for task, (repo, pat) in REPOS.items():
    for split in ("test", "dev"):
        for ex in igb(repo, pat.format(split)):
            if task == "crosssum":
                blocked |= {key(ex["text"]), key(ex["summary"])}
            elif task == "flores":
                blocked |= {key(ex["source"]), key(ex["target"])}
            else:
                blocked.add(key(ex["question"]))
print(f"Blocked texts from test/dev sets: {len(blocked):,}")

new, stats = [], Counter()


def add(source, prompt, answer):
    if not answer or len(prompt) + len(answer) > MAX_CHARS:
        stats[source + " (too long/empty)"] += 1
        return
    new.append({"prompt": prompt, "completion": answer, "source": source})


# 2. Summaries: English article -> 1-2 sentence Hindi summary
rows = igb(*[REPOS["crosssum"][0], REPOS["crosssum"][1].format("train")])
random.shuffle(rows)
kept = 0
for ex in rows:
    if kept >= LIMIT["igb_crosssum"]:
        break
    if key(ex["text"]) in blocked or key(ex["summary"]) in blocked:
        stats["igb_crosssum (leak removed)"] += 1
        continue
    before = len(new)
    add("igb_crosssum", U + f"{SUM}\n\nलेख: {one_line(ex['text'], 1800)}\nसारांश:\n" + A, one_line(ex["summary"]))
    kept += len(new) - before

# 3. Reading comprehension (Hindi passage, Hindi question, short answer)
for task, head, ans_key, limit in [("xquad", XQ, "answers", LIMIT["igb_xquad"]),
                                   ("xorqa", XO, "translated_answers", LIMIT["igb_xorqa"])]:
    rows = igb(REPOS[task][0], REPOS[task][1].format("train"))
    random.shuffle(rows)
    kept = 0
    for ex in rows:
        if kept >= limit:
            break
        answers = [a["text"] for a in ex.get(ans_key, []) if a.get("text")]
        if not answers:
            stats[f"igb_{task} (no answer)"] += 1
            continue
        if key(ex["question"]) in blocked:
            stats[f"igb_{task} (leak removed)"] += 1
            continue
        ctx = one_line(ex["context"])
        if len(ctx) > 2200:
            stats[f"igb_{task} (passage too long)"] += 1
            continue
        before = len(new)
        add(f"igb_{task}", U + f"{head}\n\nअनुच्छेद: {ctx}\nप्रश्न: {one_line(ex['question'])}\nउत्तर:\n" + A, answers[0])
        kept += len(new) - before

# 4. More English -> Hindi translation pairs (IndicInstruct nmt-seed), skipping the ones already used
old = [json.loads(l) for f in ("sft_train.jsonl", "sft_eval.jsonl") for l in open(f, encoding="utf-8")]
used = {key(r["prompt"].split("\n")[2]) for r in old if r.get("source") == "nmt-seed" and len(r["prompt"].split("\n")) > 2}
ds = load_dataset("ai4bharat/indic-instruct-data-v0.1", "nmt-seed", split="hi", token=T)
rows = [ex for ex in ds if ex.get("input_language") == "English"]
random.shuffle(rows)
kept = 0
for ex in rows:
    if kept >= LIMIT["nmt_extra"]:
        break
    src, tgt = one_line(ex["input_text"]), one_line(ex["output_text"])
    if key(src) in used:
        stats["nmt_extra (already in v1)"] += 1
        continue
    if key(src) in blocked or key(tgt) in blocked:
        stats["nmt_extra (leak removed)"] += 1
        continue
    before = len(new)
    add("nmt_extra", U + f"{TRN}\n\nअंग्रेज़ी: {src}\nहिंदी:\n" + A, tgt)
    kept += len(new) - before

# 5. Repeat the small task sets, then mix with the original training set
new = [r for r in new for _ in range(REPEAT if r["source"].startswith("igb_") else 1)]
old_train = [json.loads(l) for l in open("sft_train.jsonl", encoding="utf-8")]
train = old_train + new
random.shuffle(train)
with open("sft_train_v2.jsonl", "w", encoding="utf-8") as f:
    for r in train:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

lines = [f"Original examples: {len(old_train):,}"]
for s, n in sorted(Counter(r["source"] for r in new).items()):
    lines.append(f"  + {s:<14} {n:>6,}")
lines.append(f"New examples (task sets x{REPEAT}): {len(new):,} | TOTAL: {len(train):,} | optimiser steps (16 per step): {-(-len(train) // 16):,}")
lines.append("Skipped: " + ", ".join(f"{k}: {v}" for k, v in sorted(stats.items())))
for s in ["igb_crosssum", "igb_xquad", "igb_xorqa", "nmt_extra"]:
    ex = next((r for r in new if r["source"] == s), None)
    if ex:
        lines.append(f"\n--- example [{s}] ---\n{ex['prompt'][-300:]}{ex['completion'][:200]}")
text = "\n".join(lines)
print(text)
open("sft_v2_data_report.txt", "w", encoding="utf-8").write(text + "\n")
