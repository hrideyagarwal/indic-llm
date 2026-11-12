import json
from huggingface_hub import hf_hub_download

for repo, fname in [("google/IndicGenBench_xorqa_in", "xorqa_hi_test.json"),
                    ("google/IndicGenBench_crosssum_in", "crosssum_english-hi_test.json")]:
    print("\n==========", fname, "==========")
    try:
        path = hf_hub_download(repo, fname, repo_type="dataset")
    except Exception as e:
        print("ERROR:", repr(e)[:300])
        continue
    ex = json.load(open(path, encoding="utf-8"))["examples"]
    print("examples:", len(ex))
    for k, v in ex[0].items():
        print(f"  [{k}] ->", json.dumps(v, ensure_ascii=False)[:160])
