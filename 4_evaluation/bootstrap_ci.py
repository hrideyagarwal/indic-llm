import json, os, random
import sacrebleu
from sacrebleu.metrics import CHRF
from eval_igb import token_f1

MODELS = [("ours", "Ours"), ("llama3", "LLaMA-3 8B"), ("airavata", "Airavata"), ("openhathi", "OpenHathi")]
TASKS = [("crosssum", "ChrF"), ("flores", "ChrF"), ("xquad", "Token-F1"), ("xorqa", "Token-F1")]
B = 1000                      # bootstrap resamples
rng = random.Random(0)
chrf = CHRF()

res = {}
for name, _ in MODELS:
    path = os.path.join("igb_results", f"igb_{name}.json")
    if os.path.exists(path):
        res[name] = json.load(open(path, encoding="utf-8"))


def scorer(task, metric, samples):
    """Returns a function that scores any list of example indices."""
    preds = [s["pred"] for s in samples]
    refs = [s["refs"] for s in samples]
    if metric == "Token-F1":
        per = [100 * max(token_f1(p, r) for r in rs) for p, rs in zip(preds, refs)]
        return lambda idx: sum(per[i] for i in idx) / len(idx)
    stats = chrf._extract_corpus_statistics(preds, [[r[0] for r in refs]])
    def f(idx):
        total = [sum(col) for col in zip(*(stats[i] for i in idx))]
        return chrf._compute_score_from_stats(total).score
    return f


def ci(xs):
    xs = sorted(xs)
    return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]


out = []
for task, metric in TASKS:
    have = [(n, lab) for n, lab in MODELS if n in res and task in res[n]]
    if not have:
        continue
    n_ex = len(res[have[0][0]][task]["samples"])
    ref0 = [s["refs"] for s in res[have[0][0]][task]["samples"]]
    for n, _ in have:
        assert [s["refs"] for s in res[n][task]["samples"]] == ref0, f"{n} was scored on different examples for {task}"
    fs = {n: scorer(task, metric, res[n][task]["samples"]) for n, _ in have}
    full = list(range(n_ex))
    draws = [[rng.randrange(n_ex) for _ in range(n_ex)] for _ in range(B)]
    boot = {n: [fs[n](d) for d in draws] for n, _ in have}
    out.append(f"\n=== {task} ({metric}, n={n_ex}) ===")
    for n, lab in have:
        lo, hi = ci(boot[n])
        out.append(f"  {lab:<12} {fs[n](full):6.2f}   95% CI [{lo:6.2f}, {hi:6.2f}]")
    if "ours" in boot:
        for n, lab in have:
            if n == "ours":
                continue
            diff = [a - b for a, b in zip(boot["ours"], boot[n])]
            lo, hi = ci(diff)
            verdict = "ours better" if lo > 0 else ("ours worse" if hi < 0 else "no clear difference")
            out.append(f"  Ours - {lab:<12} {fs['ours'](full) - fs[n](full):+6.2f}   95% CI [{lo:+6.2f}, {hi:+6.2f}]   -> {verdict}")
text = "\n".join(out)
print(text)
open("igb_confidence.txt", "w", encoding="utf-8").write(text + "\n")
