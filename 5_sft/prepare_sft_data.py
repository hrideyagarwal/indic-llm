import os, json, random
from datasets import load_dataset

NAME = "ai4bharat/indic-instruct-data-v0.1"
T = os.environ.get("HF_TOKEN")
OUT_DIR = "5_sft"
MAX_CHARS = 2400          # keeps each example under ~1,024 tokens
random.seed(42)

# subset: (how many to keep, minimum chrF++ of the back-translation)
PLAN = {
    "anudesh":  (None, None),   # all of it: native Hindi, not translated
    "dolly":    (5000, 70),
    "oasst1":   (4000, 70),
    "lm_sys":   (4000, 60),
    "hh-rlhf":  (1500, 70),
    "flan_v2":  (1500, 70),
    "wikihow":  (1500, None),
    "nmt-seed": (1000, None),
}
U, A = "<|user|>\n", "<|assistant|>\n"

def from_messages(msgs):
    msgs = [m for m in msgs if (m.get("content") or "").strip()]
    if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
        return None
    prompt = ""
    for m in msgs[:-1]:
        prompt += (U if m["role"] == "user" else A) + m["content"].strip() + "\n"
    return prompt + A, msgs[-1]["content"].strip()

def convert(name, ex):
    if name == "dolly":
        q = ex["instruction"].strip()
        if (ex.get("context") or "").strip():
            q += "\n\n" + ex["context"].strip()
        return U + q + "\n" + A, ex["response"].strip()
    if name == "flan_v2":
        return U + ex["inputs"].strip() + "\n" + A, ex["targets"].strip()
    if name == "nmt-seed":
        return (U + "निम्नलिखित अंग्रेज़ी वाक्य का हिंदी में अनुवाद कीजिए:\n" + ex["input_text"].strip() + "\n" + A,
                ex["output_text"].strip())
    return from_messages(ex["messages"])

train, evals, stats = [], [], []
for name, (n, min_q) in PLAN.items():
    ds = load_dataset(NAME, name, split="hi", token=T)
    rows = []
    for ex in ds:
        if min_q is not None:
            q = (ex.get("quality_metrics") or {}).get("chrF++")
            if q is None or q < min_q:
                continue
        if name == "nmt-seed" and ex.get("input_language") != "English":
            continue
        pc = convert(name, ex)
        if not pc or not pc[1] or len(pc[0]) + len(pc[1]) > MAX_CHARS:
            continue
        rows.append({"prompt": pc[0], "completion": pc[1], "source": name})
    passed = len(rows)
    random.shuffle(rows)
    keep = rows if n is None else rows[:n]
    k = min(30, max(1, len(keep) // 100))      # hold out ~1% per subset for testing
    evals += keep[:k]
    train += keep[k:]
    stats.append((name, len(ds), passed, len(keep) - k, k))

random.shuffle(train)
for fname, data in (("sft_train.jsonl", train), ("sft_eval.jsonl", evals)):
    with open(os.path.join(OUT_DIR, fname), "w", encoding="utf-8") as f:
        for r in data:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"{'Subset':<10}{'Available':>11}{'Passed filters':>16}{'Train':>8}{'Held out':>10}")
for s in stats:
    print(f"{s[0]:<10}{s[1]:>11}{s[2]:>16}{s[3]:>8}{s[4]:>10}")
print(f"\nTOTAL train: {len(train)} | held out: {len(evals)}")
print("\nExample:\n", train[0]["prompt"] + train[0]["completion"][:300])
