"""Scores the initialisation study on held-out text (same texts as eval_cpt_compare.py).
Usage: python eval_init_study.py          (skips anything already scored, so it can be rerun)"""
import ast, gc, json, math, os, re, statistics
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from eval_cpt_compare_loaders import held_out_hindi, held_out_english, bpc

INITS = {"random": "../2_embedding_alignment/random_init_llama3_hindi",
         "plain":  "../2_embedding_alignment/plain_avg_llama3_hindi",
         "ours":   "../2_embedding_alignment/aligned_llama3_hindi"}
LABEL = {"random": "Random", "plain": "Plain average (FVT)", "ours": "Ours (rescaled)"}
SEEDS = [42, 1, 2]
TRAIN = "../3_training"
RESULTS = "init_study_results.json"
BNB = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)


def train_loss(init, seed, last=5):
    """Mean training loss over the last few logged points (each point = 10 steps)."""
    path = os.path.join(TRAIN, f"cpt_init_{init}_s{seed}.log")
    if not os.path.exists(path):
        return None
    losses = []
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.search(r"\{'loss'.*?\}", line)
        if m:
            try:
                losses.append(float(ast.literal_eval(m.group(0))["loss"]))
            except Exception:
                pass
    return round(sum(losses[-last:]) / len(losses[-last:]), 4) if len(losses) >= last else None


def score(base_dir, adapter, hi, en, tok):
    base = AutoModelForCausalLM.from_pretrained(base_dir, quantization_config=BNB, device_map="auto")
    m = PeftModel.from_pretrained(base, adapter) if adapter else base
    m.eval()
    out = bpc(m, tok, hi), bpc(m, tok, en)
    del m, base
    gc.collect(); torch.cuda.empty_cache()
    return out


def fmt(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    return f"{statistics.mean(xs):.4f} ± {statistics.stdev(xs):.4f}" if len(xs) > 1 else f"{xs[0]:.4f}"


def report(res):
    lines = ["Held-out bits per character (lower is better); mean ± std over seeds",
             f"{'Start':<22}{'Hindi, step 0':>16}{'Hindi, step 300':>22}{'English, step 300':>22}{'train loss 250-300':>22}{'runs':>6}"]
    for init in INITS:
        runs = [res.get(f"{init}_s{s}") for s in SEEDS]
        runs = [r for r in runs if r]
        s0 = res.get(f"{init}_step0", {})
        lines.append(f"{LABEL[init]:<22}{(str(s0['hindi']) if s0 else '-'):>16}"
                     f"{fmt([r['hindi'] for r in runs]):>22}{fmt([r['english'] for r in runs]):>22}"
                     f"{fmt([r['loss'] for r in runs]):>22}{len(runs):>6}")
    lines.append("\nSame-seed differences in held-out Hindi (negative = first one is better):")
    for a, b in [("ours", "plain"), ("ours", "random"), ("plain", "random")]:
        d = [round(res[f"{a}_s{s}"]["hindi"] - res[f"{b}_s{s}"]["hindi"], 4)
             for s in SEEDS if f"{a}_s{s}" in res and f"{b}_s{s}" in res]
        if d:
            lines.append(f"  {LABEL[a]} - {LABEL[b]}: {d}  mean {statistics.mean(d):+.4f}"
                         f"  ({sum(x < 0 for x in d)} of {len(d)} seeds favour {LABEL[a]})")
    text = "\n".join(lines)
    print("\n" + text)
    open("init_study_results.txt", "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    res = json.load(open(RESULTS, encoding="utf-8")) if os.path.exists(RESULTS) else {}
    hi, en = held_out_hindi(), held_out_english()
    tok = AutoTokenizer.from_pretrained("../1_tokenizer/modified_tokenizer")
    jobs = [(f"{i}_step0", INITS[i], None, None, None) for i in INITS]
    jobs += [(f"{i}_s{s}", INITS[i], os.path.join(TRAIN, f"cpt_init_{i}_s{s}"), i, s) for s in SEEDS for i in INITS]
    for key, base_dir, adapter, init, seed in jobs:
        if key in res:
            continue
        if adapter and not os.path.exists(os.path.join(adapter, "adapter_model.safetensors")):
            print(f"[{key}] not trained yet, skipping")
            continue
        h, e = score(base_dir, adapter, hi, en, tok)
        res[key] = {"hindi": h, "english": e, "loss": train_loss(init, seed) if init else None}
        json.dump(res, open(RESULTS, "w", encoding="utf-8"), indent=1)
        print(f"[{key}] Hindi {h} | English {e} | train loss {res[key]['loss']}")
    report(res)
