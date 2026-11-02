import os
from datasets import get_dataset_config_names, load_dataset
NAME = "ai4bharat/indic-instruct-data-v0.1"
configs = get_dataset_config_names(NAME, token=os.environ.get("HF_TOKEN"))
print("Subsets:", configs)
for c in configs:
    try:
        ds = load_dataset(NAME, c, token=os.environ.get("HF_TOKEN"))
        splits = {k: len(v) for k, v in ds.items()}
        print(f"\n== {c} == splits: {splits}")
        hi = ds["hi"] if "hi" in ds else None
        if hi is not None:
            print("columns:", hi.column_names)
            print("example:", str(hi[0])[:400])
    except Exception as e:
        print(f"\n== {c} == could not load: {type(e).__name__}: {str(e)[:200]}")
