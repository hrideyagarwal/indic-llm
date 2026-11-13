import json, os
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

orig = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B", token=os.environ.get("HF_TOKEN"))
new = AutoTokenizer.from_pretrained("../1_tokenizer/modified_tokenizer")
count = lambda tok, s: len(tok.encode(s, add_special_tokens=False))

out = [f"Vocabulary: original {len(orig):,} -> expanded {len(new):,}"]
for split in ["test", "dev"]:
    path = hf_hub_download("google/IndicGenBench_flores_in", f"flores_en_hi_{split}.json", repo_type="dataset")
    ex = json.load(open(path, encoding="utf-8"))["examples"]
    hi, en = [e["target"] for e in ex], [e["source"] for e in ex]
    words = sum(len(s.split()) for s in hi)
    o = [count(orig, s) for s in hi]
    n = [count(new, s) for s in hi]
    better = sum(a > b for a, b in zip(o, n))
    worse = sum(a < b for a, b in zip(o, n))
    en_o, en_n = sum(count(orig, s) for s in en), sum(count(new, s) for s in en)
    out += [
        f"\n=== Flores-In Hindi, {split} split: {len(hi):,} sentences, {words:,} words ===",
        f"  Hindi tokens      : original {sum(o):,} -> expanded {sum(n):,}   ({100 * (1 - sum(n) / sum(o)):.1f}% fewer)",
        f"  Tokens per word   : original {sum(o) / words:.3f} -> expanded {sum(n) / words:.3f}",
        f"  Sentences         : {better:,} shorter, {len(hi) - better - worse:,} unchanged, {worse:,} longer",
        f"  English tokens    : original {en_o:,} -> expanded {en_n:,}   (should be identical)",
    ]
text = "\n".join(out)
print(text)
open("flores_fertility.txt", "w", encoding="utf-8").write(text + "\n")
