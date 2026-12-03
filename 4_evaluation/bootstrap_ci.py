import json, os, random
import sacrebleu
from sacrebleu.metrics import CHRF
from eval_igb import token_f1

MODELS = [("ours_v3", "Ours v3"), ("ours_v2", "Ours v2"), ("v2_trans", "Trans-only"), ("v2_task", "Task-only"), ("ours", "Ours"), ("llama3", "LLaMA-3 8B"), ("airavata", "Airavata"), ("openhathi", "OpenHathi")]
TASKS = [("crosssum", "ChrF"), ("flores", "ChrF"), ("flores_hien", "ChrF"), ("xquad", "Token-F1"), ("xorqa", "Token-F1")]
import sys; SUFFIX = sys.argv[1] if len(sys.argv) > 1 else ""; B = 1000                      # bootstrap resamples
rng = random.Random(0)
chrf = CHRF()

res = {}
for name, _ in MODELS:
    path = os.path.join("igb_results", f"igb_{name}{SUFFIX}.json")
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
    for me, me_lab in [("ours_v3", "Ours v3"), ("ours_v2", "Ours v2"), ("ours", "Ours")]:
        if me not in boot:
            continue
        for n, lab in have:
            if n == me or n in ("v2_trans", "v2_task") or (me != "ours_v3" and n == "ours_v3") or (me == "ours" and n == "ours_v2"):
                continue
            diff = [a - b for a, b in zip(boot[me], boot[n])]
            lo, hi = ci(diff)
            verdict = "better" if lo > 0 else ("worse" if hi < 0 else "no clear difference")
            out.append(f"  {me_lab} - {lab:<12} {fs[me](full) - fs[n](full):+6.2f}   95% CI [{lo:+6.2f}, {hi:+6.2f}]   -> {me_lab} {verdict}" if verdict != "no clear difference" else
                       f"  {me_lab} - {lab:<12} {fs[me](full) - fs[n](full):+6.2f}   95% CI [{lo:+6.2f}, {hi:+6.2f}]   -> no clear difference")
    for a, c in [("v2_trans", "ours"), ("v2_task", "ours"), ("ours_v2", "v2_trans"), ("ours_v2", "v2_task")]:
        if a in boot and c in boot:
            la, lc = dict(MODELS)[a], dict(MODELS)[c]
            diff = [x - y for x, y in zip(boot[a], boot[c])]
            lo, hi = ci(diff)
            verdict = f"{la} better" if lo > 0 else (f"{la} worse" if hi < 0 else "no clear difference")
            out.append(f"  [ablation] {la} - {lc:<10} {fs[a](full) - fs[c](full):+6.2f}   95% CI [{lo:+6.2f}, {hi:+6.2f}]   -> {verdict}")
text = "\n".join(out)
print(text)
open(f"igb_confidence{SUFFIX}.txt", "w", encoding="utf-8").write(text + "\n")
