import json, os, shutil, torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

SRC, DST = "aligned_llama3_hindi", "plain_avg_llama3_hindi"
ORIG = "meta-llama/Meta-Llama-3-8B"
OLD_VOCAB = 128256
token = os.environ.get("HF_TOKEN")

orig_tok = AutoTokenizer.from_pretrained(ORIG, token=token)
new_tok = AutoTokenizer.from_pretrained("../1_tokenizer/modified_tokenizer")

# Original LLaMA-3 embedding tables (already in the download cache)
orig_index = json.load(open(hf_hub_download(ORIG, "model.safetensors.index.json", token=token)))["weight_map"]
orig = {}
for name in ["model.embed_tokens.weight", "lm_head.weight"]:
    with safe_open(hf_hub_download(ORIG, orig_index[name], token=token), "pt") as f:
        orig[name] = f.get_tensor(name).float()
    print("loaded original", name, tuple(orig[name].shape))

# Sub-pieces of every new token under the original tokenizer
pieces = {}
for i in range(OLD_VOCAB, len(new_tok)):
    ids = orig_tok.encode(new_tok.decode([i]), add_special_tokens=False)
    if ids:
        pieces[i] = ids
print(f"new tokens: {len(new_tok) - OLD_VOCAB} | decomposed: {len(pieces)}")

os.makedirs(DST, exist_ok=True)
weight_map = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]
targets = {k: v for k, v in weight_map.items() if k.endswith("embed_tokens.weight") or k.endswith("lm_head.weight")}
assert len(targets) == 2, "expected exactly two embedding tables"

for f in sorted(os.listdir(SRC)):
    src, dst = os.path.join(SRC, f), os.path.join(DST, f)
    if f in targets.values():
        tensors = load_file(src)
        for name in [k for k, v in targets.items() if v == f]:
            table = orig["lm_head.weight" if name.endswith("lm_head.weight") else "model.embed_tokens.weight"]
            w = tensors[name].clone()
            assert w.shape[0] == len(new_tok), f"{name} has {w.shape[0]} rows, tokenizer has {len(new_tok)}"
            cos, n_ours, n_plain = [], [], []
            for i, ids in pieces.items():
                plain = table[ids].mean(dim=0)
                ours = w[i].float()
                cos.append(torch.nn.functional.cosine_similarity(plain, ours, dim=0).item())
                n_ours.append(ours.norm().item())
                n_plain.append(plain.norm().item())
                w[i] = plain.to(w.dtype)
            mean_cos = sum(cos) / len(cos)
            print(f"{name}: direction match with ours (cosine) mean {mean_cos:.4f}, min {min(cos):.4f}")
            print(f"   mean norm  ours {sum(n_ours)/len(n_ours):.4f} | plain average {sum(n_plain)/len(n_plain):.4f}"
                  f" | original tokens {table.norm(dim=1).mean().item():.4f}")
            assert mean_cos > 0.98, "plain averages do not point the same way as ours: stop and report this"
            tensors[name] = w
        save_file(tensors, dst, metadata={"format": "pt"})
        print("rewrote", f)
    else:
        shutil.copy2(src, dst)
        print("copied ", f)
print("Done:", DST)
