"""IndicGenBench (Hindi) evaluation.
Usage:  python eval_igb.py ours|llama3|airavata [N]     (N = examples per task, default 200)
        python eval_igb.py report
"""
import sys, os, json, random, string, collections

N_DEFAULT = 200
SEED = 42
OUT_DIR = "igb_results"

MODELS = {
    "ours":     {"label": "Ours (tokenizer + CPT + SFT)", "base": "../2_embedding_alignment/aligned_llama3_hindi",
                 "tok": "../1_tokenizer/modified_tokenizer", "adapter": "../5_sft/sft_output", "chat": True},
    "llama3":   {"label": "Original LLaMA-3 8B", "base": "meta-llama/Meta-Llama-3-8B",
                 "tok": "meta-llama/Meta-Llama-3-8B", "adapter": None, "chat": False},
    "airavata": {"label": "Airavata", "base": "ai4bharat/Airavata",
                 "tok": "ai4bharat/Airavata", "adapter": None, "chat": True},
    "ours_v2":  {"label": "Ours v2 (task-aware SFT)", "base": "../2_embedding_alignment/aligned_llama3_hindi",
                 "tok": "../1_tokenizer/modified_tokenizer", "adapter": "../5_sft/sft_output_v2", "chat": True},
    "ours_v3":  {"label": "Ours v3 (+ Hindi->English pairs)", "base": "../2_embedding_alignment/aligned_llama3_hindi",
                 "tok": "../1_tokenizer/modified_tokenizer", "adapter": "../5_sft/sft_output_v3", "chat": True},
    "v2_trans": {"label": "Ablation: + translation only", "base": "../2_embedding_alignment/aligned_llama3_hindi",
                 "tok": "../1_tokenizer/modified_tokenizer", "adapter": "../5_sft/sft_output_trans", "chat": True},
    "v2_task":  {"label": "Ablation: + task examples only", "base": "../2_embedding_alignment/aligned_llama3_hindi",
                 "tok": "../1_tokenizer/modified_tokenizer", "adapter": "../5_sft/sft_output_task", "chat": True},
    "openhathi": {"label": "OpenHathi (base)", "base": "sarvamai/OpenHathi-7B-Hi-v0.1-Base",
                  "tok": "sarvamai/OpenHathi-7B-Hi-v0.1-Base", "adapter": None, "chat": False},
}

TASKS = {
    "crosssum": {"repo": "google/IndicGenBench_crosssum_in", "file": "crosssum_english-hi_{}.json", "metric": "ChrF", "max_new": 200},
    "flores":   {"repo": "google/IndicGenBench_flores_in",   "file": "flores_en_hi_{}.json",        "metric": "ChrF", "max_new": 200},
    "flores_hien": {"repo": "google/IndicGenBench_flores_in", "file": "flores_hi_en_{}.json",       "metric": "ChrF", "max_new": 150},
    "xquad":    {"repo": "google/IndicGenBench_xquad_in",    "file": "xquad_hi_{}.json",            "metric": "Token-F1", "max_new": 40},
    "xorqa":    {"repo": "google/IndicGenBench_xorqa_in",    "file": "xorqa_hi_{}.json",            "metric": "Token-F1", "max_new": 40},
}


def one_line(s, limit=None):
    s = " ".join(str(s).split())
    return s[:limit] if limit else s


def load_examples(task, split):
    from huggingface_hub import hf_hub_download
    t = TASKS[task]
    path = hf_hub_download(t["repo"], t["file"].format(split), repo_type="dataset")
    return json.load(open(path, encoding="utf-8"))["examples"]


def qa_refs(task, ex):
    key = "translated_answers" if task == "xorqa" else "answers"
    refs = [a["text"] for a in ex.get(key, []) if a.get("text")]
    if not refs:
        refs = [a["text"] for a in ex.get("answers", []) if a.get("text")]
    return refs


def build(task, ex, demo):
    """Returns (prompt body, list of reference answers). demo = one solved example from the dev split."""
    if task == "crosssum":
        body = ("नीचे दिए गए अंग्रेज़ी लेख का सारांश हिंदी में एक-दो वाक्यों में लिखिए।\n\n"
                f"लेख: {one_line(demo['text'], 1200)}\nसारांश: {one_line(demo['summary'])}\n\n"
                f"लेख: {one_line(ex['text'], 3000)}\nसारांश:")
        return body, [one_line(ex["summary"])]
    if task == "flores_hien":
        hi = lambda s: any("\u0900" <= ch <= "\u097F" for ch in s)
        if not hi(ex["source"]):                      # make sure "source" is the Hindi side
            ex = {"source": ex["target"], "target": ex["source"]}
        if not hi(demo["source"]):
            demo = {"source": demo["target"], "target": demo["source"]}
        body = ("Translate the following Hindi sentence into English.\n\n"
                f"Hindi: {one_line(demo['source'])}\nEnglish: {one_line(demo['target'])}\n\n"
                f"Hindi: {one_line(ex['source'])}\nEnglish:")
        return body, [one_line(ex["target"])]
    if task == "flores":
        body = ("नीचे दिए गए अंग्रेज़ी वाक्य का हिंदी में अनुवाद कीजिए।\n\n"
                f"अंग्रेज़ी: {one_line(demo['source'])}\nहिंदी: {one_line(demo['target'])}\n\n"
                f"अंग्रेज़ी: {one_line(ex['source'])}\nहिंदी:")
        return body, [one_line(ex["target"])]
    if task == "xquad":
        head = "नीचे दिए गए अनुच्छेद के आधार पर प्रश्न का संक्षिप्त उत्तर दीजिए। केवल उत्तर लिखिए।"
    else:
        head = "नीचे अंग्रेज़ी में एक अनुच्छेद और हिंदी में एक प्रश्न दिया गया है। प्रश्न का संक्षिप्त उत्तर हिंदी में दीजिए। केवल उत्तर लिखिए।"
    body = (head + "\n\n"
            f"अनुच्छेद: {one_line(demo['context'], 1500)}\nप्रश्न: {one_line(demo['question'])}\nउत्तर: {qa_refs(task, demo)[0]}\n\n"
            f"अनुच्छेद: {one_line(ex['context'], 3000)}\nप्रश्न: {one_line(ex['question'])}\nउत्तर:")
    return body, qa_refs(task, ex)


def pick_demo(task, dev):
    """A fixed, short solved example from the dev split (same one for every model)."""
    pool = dev[:50]
    if task in ("xquad", "xorqa"):
        pool = [e for e in pool if qa_refs(task, e)]
        return min(pool, key=lambda e: len(e["context"]))
    if task == "crosssum":
        return min(pool, key=lambda e: len(e["text"]))
    return pool[0]


PUNCT = set(string.punctuation) | set("।॥“”‘’…–—")


def norm_tokens(s):
    s = "".join(" " if ch in PUNCT else ch for ch in s.lower())
    return s.split()


def token_f1(pred, ref):
    p, r = norm_tokens(pred), norm_tokens(ref)
    if not p or not r:
        return float(p == r)
    n = sum((collections.Counter(p) & collections.Counter(r)).values())
    if n == 0:
        return 0.0
    pr, rc = n / len(p), n / len(r)
    return 2 * pr * rc / (pr + rc)


def score(task, preds, refs):
    if TASKS[task]["metric"] == "ChrF":
        import sacrebleu
        return round(sacrebleu.corpus_chrf(preds, [[r[0] for r in refs]]).score, 2)
    return round(100 * sum(max(token_f1(p, r) for r in rs) for p, rs in zip(preds, refs)) / len(preds), 2)


def out_path(name, n):
    return os.path.join(OUT_DIR, f"igb_{name}.json" if n == N_DEFAULT else f"igb_{name}_n{n}.json")


def run(name, n):
    import torch
    from tqdm import tqdm
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              StoppingCriteria, StoppingCriteriaList)
    cfg = MODELS[name]
    os.makedirs(OUT_DIR, exist_ok=True)
    path = out_path(name, n)
    results = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}

    # Build every prompt first, so a data problem shows up before the model is loaded.
    jobs = {}
    for task in TASKS:
        if task in results:
            print(f"[{task}] already done, skipping")
            continue
        test, dev = load_examples(task, "test"), load_examples(task, "dev")
        demo = pick_demo(task, dev)
        if task in ("xquad", "xorqa"):
            test = [e for e in test if qa_refs(task, e)]
        idx = random.Random(SEED).sample(range(len(test)), min(n, len(test)))
        jobs[task] = [build(task, test[i], demo) for i in idx]
        print(f"[{task}] {len(jobs[task])} examples ready")
    if not jobs:
        print("Nothing left to run.")
        return

    token = os.environ.get("HF_TOKEN")
    tok = AutoTokenizer.from_pretrained(cfg["tok"], token=token)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(cfg["base"], quantization_config=bnb,
                                                 device_map={"": 0}, token=token)
    if cfg["adapter"]:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, cfg["adapter"])
    model.eval()
    pad_id = tok.eos_token_id

    class StopOnNewline(StoppingCriteria):
        def __init__(self, start):
            self.start = start

        def __call__(self, input_ids, scores, **kwargs):
            text = tok.decode(input_ids[0][self.start:], skip_special_tokens=True)
            done = "\n" in text.lstrip()
            return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)

    for task, items in jobs.items():
        preds, refs, n_tokens = [], [], 0
        for body, ref in tqdm(items, desc=f"{name}/{task}"):
            prompt = f"<|user|>\n{body}\n<|assistant|>\n" if cfg["chat"] else body
            ids = tok(prompt, return_tensors="pt").to(model.device)
            start = ids["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(**ids, max_new_tokens=TASKS[task]["max_new"], do_sample=False,
                                     pad_token_id=pad_id,
                                     stopping_criteria=StoppingCriteriaList([StopOnNewline(start)]))
            n_tokens += gen.shape[1] - start
            text = tok.decode(gen[0][start:], skip_special_tokens=True).strip()
            preds.append(text.split("\n")[0].strip() if text else "")
            refs.append(ref)
        results[task] = {"metric": TASKS[task]["metric"], "score": score(task, preds, refs), "n": len(preds),
                         "avg_new_tokens": round(n_tokens / len(preds), 1),
                         "samples": [{"pred": p, "refs": r} for p, r in zip(preds, refs)]}
        json.dump(results, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"\n[{task}] {TASKS[task]['metric']} = {results[task]['score']}  (n={len(preds)})")
        for s in results[task]["samples"][:2]:
            print("   PRED:", s["pred"][:200])
            print("   REF :", s["refs"][0][:200])
    print("\nSaved:", path)


def report():
    lines = [f"{'Model':<32}" + "".join(f"{t + ' (' + TASKS[t]['metric'] + ')':>20}" for t in TASKS)]
    for name, cfg in MODELS.items():
        path = out_path(name, N_DEFAULT)
        if not os.path.exists(path):
            continue
        res = json.load(open(path, encoding="utf-8"))
        lines.append(f"{cfg['label']:<32}" + "".join(f"{res[t]['score'] if t in res else '-':>20}" for t in TASKS))
    text = "\n".join(lines)
    print(text)
    open("igb_results.txt", "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "report":
        report()
    elif arg in MODELS:
        run(arg, int(sys.argv[2]) if len(sys.argv) > 2 else N_DEFAULT)
    else:
        print(__doc__)
