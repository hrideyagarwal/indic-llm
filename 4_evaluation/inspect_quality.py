import os, json
from datasets import load_dataset
NAME = "ai4bharat/indic-instruct-data-v0.1"
T = os.environ.get("HF_TOKEN")
def short(x, n=300):
    return json.dumps(x, ensure_ascii=False, default=str)[:n]
for c in ["dolly", "flan_v2", "oasst1", "hh-rlhf", "lm_sys", "anudesh", "wikihow"]:
    ds = load_dataset(NAME, c, split="hi", token=T)
    ex = ds[0]
    print(f"\n===== {c} =====")
    if "quality_metrics" in ex:
        print("quality_metrics:", short(ex["quality_metrics"], 500))
    if "messages" in ex and ex["messages"]:
        print("num messages:", len(ex["messages"]))
        print("message keys:", list(ex["messages"][0].keys()))
        print("roles:", [m.get("role") for m in ex["messages"]][:6])
