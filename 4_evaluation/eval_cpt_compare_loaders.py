import math, torch
from datasets import load_dataset

N_TEXTS, N_CHARS = 200, 800


def held_out_hindi():
    ds = load_dataset("ai4bharat/sangraha", "verified", split="hin", streaming=True)
    out = []
    for i, ex in enumerate(ds):
        if i < 50000:
            continue
        t = ex["text"].strip()
        if len(t) >= N_CHARS:
            out.append(t[:N_CHARS])
        if len(out) >= N_TEXTS:
            break
    return out


def held_out_english():
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    return [x["text"].strip()[:N_CHARS] for x in ds if len(x["text"].strip()) >= N_CHARS][:N_TEXTS]


@torch.no_grad()
def bpc(model, tok, texts):
    nll = 0.0; nchar = 0
    for t in texts:
        enc = tok(t, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
        n = enc["input_ids"].shape[1] - 1
        nll += model(**enc, labels=enc["input_ids"]).loss.item() * n; nchar += len(t)
    return round(nll / nchar / math.log(2), 4)
