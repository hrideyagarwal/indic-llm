"""Part 3: splits the v2 data into two ablations, each = original 23,331 examples + one half of the new data.
  sft_train_trans.jsonl : + the 10,000 extra English->Hindi translation pairs only
  sft_train_task.jsonl  : + the IndicGenBench task examples (x5) only
Run from 5_sft:  python make_ablation_data.py"""
import json
from collections import Counter

rows = [json.loads(l) for l in open("sft_train_v2.jsonl", encoding="utf-8")]
splits = {"sft_train_trans.jsonl": [r for r in rows if not r["source"].startswith("igb_")],
          "sft_train_task.jsonl": [r for r in rows if r["source"] != "nmt_extra"]}
for name, data in splits.items():
    with open(name, "w", encoding="utf-8") as f:
        for r in data:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    new = Counter(r["source"] for r in data if r["source"].startswith("igb_") or r["source"] == "nmt_extra")
    print(f"{name}: {len(data):,} examples ({-(-len(data) // 16):,} steps) | new parts: {dict(new)}")
