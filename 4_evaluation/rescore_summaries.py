import json, os, re
import sacrebleu

MODELS = [("ours", "Ours (tokenizer + CPT + SFT)"), ("llama3", "Original LLaMA-3 8B"),
          ("airavata", "Airavata"), ("openhathi", "OpenHathi (base)")]


def first_two(text):
    """Keep only the first two sentences (the prompt asked for a one- or two-sentence summary)."""
    parts = [p for p in re.split(r"(?<=[\u0964.!?])\s+", text.strip()) if p]
    return " ".join(parts[:2])


lines = [f"{'Model':<30}{'ChrF as generated':>19}{'ChrF first 2 sent.':>20}{'avg chars':>11}{'after cut':>11}{'ref chars':>11}"]
for name, label in MODELS:
    path = os.path.join("igb_results", f"igb_{name}.json")
    if not os.path.exists(path):
        continue
    samples = json.load(open(path, encoding="utf-8"))["crosssum"]["samples"]
    preds = [s["pred"] for s in samples]
    refs = [s["refs"][0] for s in samples]
    cut = [first_two(p) for p in preds]
    full = sacrebleu.corpus_chrf(preds, [refs]).score
    short = sacrebleu.corpus_chrf(cut, [refs]).score
    avg = lambda xs: sum(len(x) for x in xs) / len(xs)
    lines.append(f"{label:<30}{full:>19.2f}{short:>20.2f}{avg(preds):>11.0f}{avg(cut):>11.0f}{avg(refs):>11.0f}")
text = "\n".join(lines)
print(text)
open("igb_summary_rescore.txt", "w", encoding="utf-8").write(text + "\n")
