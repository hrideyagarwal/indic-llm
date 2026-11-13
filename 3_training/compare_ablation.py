import ast, re

def read(path):
    rows = []
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.search(r"\{'loss'.*?\}", line)
        if m:
            try:
                d = ast.literal_eval(m.group(0))
                rows.append((float(d["loss"]), float(d["mean_token_accuracy"])))
            except Exception:
                pass
    return rows

ours, rand = read("cpt_log.txt")[:30], read("cpt_ablation_log.txt")[:30]
lines = [f"{'step':>5} {'ours loss':>10} {'random loss':>12} {'gap':>7} {'ours acc':>9} {'random acc':>11}"]
for i, (o, r) in enumerate(zip(ours, rand)):
    lines.append(f"{(i + 1) * 10:>5} {o[0]:>10.3f} {r[0]:>12.3f} {r[0] - o[0]:>+7.3f} {o[1]:>9.3f} {r[1]:>11.3f}")
n = min(len(ours), len(rand))
if n:
    lines.append(f"\nmean loss over first {n * 10} steps: ours {sum(o[0] for o in ours[:n]) / n:.3f} | random {sum(r[0] for r in rand[:n]) / n:.3f}")
    k = min(5, n)
    lines.append(f"mean loss over last {k * 10} of those steps: ours {sum(o[0] for o in ours[n - k:n]) / k:.3f} | random {sum(r[0] for r in rand[n - k:n]) / k:.3f}")
text = "\n".join(lines)
print(text)
open("ablation_results.txt", "w", encoding="utf-8").write(text + "\n")
