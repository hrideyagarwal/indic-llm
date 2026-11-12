import os, math, gc, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

ALIGNED = "../2_embedding_alignment/aligned_llama3_hindi"
TOK_NEW = "../1_tokenizer/modified_tokenizer"
CANDIDATES = {"CPT 37% (1,500 steps)": "../3_training/cpt_output_1500",
              "CPT 100% (4,044 steps)": "../3_training/cpt_output"}
N_TEXTS, N_CHARS = 200, 800
BNB = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
OUT = open("eval_cpt_compare.txt", "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.write(s + "\n"); OUT.flush()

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

@torch.no_grad()
def generate(model, tok, prompt):
    enc = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=60, do_sample=False, repetition_penalty=1.2,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0], skip_special_tokens=True)

hi, en = held_out_hindi(), held_out_english()
tok = AutoTokenizer.from_pretrained(TOK_NEW)
log("Earlier results for reference: original LLaMA-3 Hindi 1.0706 / English 0.8022\n")
rows = []
for name, path in CANDIDATES.items():
    base = AutoModelForCausalLM.from_pretrained(ALIGNED, quantization_config=BNB, device_map="auto")
    m = PeftModel.from_pretrained(base, path); m.eval()
    h, e = bpc(m, tok, hi), bpc(m, tok, en)
    rows.append((name, h, e)); log(f"== {name}: Hindi {h} | English {e}")
    for p in ["भारत की राजधानी नई दिल्ली है और", "किसानों के लिए सरकार ने"]:
        log("   >", generate(m, tok, p))
    del m, base; gc.collect(); torch.cuda.empty_cache()

log("\n========= COMPARISON (bits per character, lower is better) =========")
log(f"{'Model':<28}{'Hindi':>10}{'English':>10}")
log(f"{'Original LLaMA-3':<28}{1.0706:>10}{0.8022:>10}")
for r in rows:
    log(f"{r[0]:<28}{r[1]:>10}{r[2]:>10}")
OUT.close()
