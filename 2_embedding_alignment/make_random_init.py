import json, os, shutil, torch
from safetensors.torch import load_file, save_file

SRC, DST = "aligned_llama3_hindi", "random_init_llama3_hindi"
OLD_VOCAB = 128256          # original LLaMA-3 vocabulary size; rows after this are our new Hindi tokens
STD = 0.02                  # the standard random initialisation used by the transformers library

os.makedirs(DST, exist_ok=True)
weight_map = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]
targets = {k: v for k, v in weight_map.items() if k.endswith("embed_tokens.weight") or k.endswith("lm_head.weight")}
print("Tables to re-initialise:", targets)
assert len(targets) == 2, "expected exactly two embedding tables"

torch.manual_seed(42)
for f in sorted(os.listdir(SRC)):
    src, dst = os.path.join(SRC, f), os.path.join(DST, f)
    if f in targets.values():
        tensors = load_file(src)
        for name in [k for k, v in targets.items() if v == f]:
            w = tensors[name].clone()
            n = w.shape[0] - OLD_VOCAB
            before = w[OLD_VOCAB:].float().norm(dim=1).mean().item()
            w[OLD_VOCAB:] = (torch.randn(n, w.shape[1]) * STD).to(w.dtype)
            after = w[OLD_VOCAB:].float().norm(dim=1).mean().item()
            old = w[:OLD_VOCAB].float().norm(dim=1).mean().item()
            tensors[name] = w
            print(f"{name}: {n} new rows | mean norm ours {before:.4f} -> random {after:.4f} | original tokens {old:.4f}")
        save_file(tensors, dst, metadata={"format": "pt"})
        print("rewrote", f)
    else:
        shutil.copy2(src, dst)
        print("copied ", f)
print("Done:", DST)
