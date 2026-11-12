import json
from huggingface_hub import list_repo_files, hf_hub_download

for task in ["xquad_in", "crosssum_in", "flores_in", "xorqa_in"]:
    repo = "google/IndicGenBench_" + task
    print("\n==========", repo, "==========")
    try:
        files = list_repo_files(repo, repo_type="dataset")
    except Exception as e:
        print("ERROR listing:", repr(e)[:300])
        continue
    hi = [f for f in files if "_hi_" in f or "_hi." in f]
    print("total files:", len(files), "| Hindi files:", hi)
    pick = [f for f in hi if "test" in f] or hi
    if not pick:
        print("first 15 files:", files[:15])
        continue
    path = hf_hub_download(repo, pick[0], repo_type="dataset")
    raw = open(path, encoding="utf-8").read()
    try:
        data = json.loads(raw)
    except Exception:
        data = [json.loads(l) for l in raw.splitlines() if l.strip()]
    print("file:", pick[0], "| top-level type:", type(data).__name__)
    if isinstance(data, dict):
        print("top-level keys:", list(data.keys()))
        for k, v in data.items():
            if isinstance(v, list) and v:
                data = v
                break
    print("examples:", len(data))
    print("first example:", json.dumps(data[0], ensure_ascii=False)[:700])
