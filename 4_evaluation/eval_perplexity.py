import os, math, gc, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_ID = "meta-llama/Meta-Llama-3-8B"
ALIGNED = "../2_embedding_alignment/aligned_llama3_hindi"
TOK_NEW = "../1_tokenizer/modified_tokenizer"
CPT_DIR = "../3_training/cpt_output"
TOKEN = os.environ.get("HF_TOKEN")
N_TEXTS, N_CHARS = 200, 800
BNB = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
OUT = open("eval_results.txt", "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.write(s + "\n"); OUT.flush()

def held_out_hindi():
    ds = load_dataset("ai4bharat/sangraha", "verified", split="hin", streaming=True)
    out = []
    for i, ex in enumerate(ds):
        if i < 50000:            # first 50,000 documents were used for training
            continue
        t = ex["text"].strip()
        if len(t) >= N_CHARS:
            out.append(t[:N_CHARS])
        if len(out) >= N_TEXTS:
            break
    return out

def held_out_english():
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    out = [x["text"].strip()[:N_CHARS] for x in ds if len(x["text"].strip()) >= N_CHARS]
    return out[:N_TEXTS]

@torch.no_grad()
def score(model, tok, texts):
    nll = 0.0; ntok = 0; nchar = 0
    for t in texts:
        enc = tok(t, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
        n = enc["input_ids"].shape[1] - 1
        loss = model(**enc, labels=enc["input_ids"]).loss.item()
        nll += loss * n; ntok += n; nchar += len(t)
    return {"bits_per_char": round(nll / nchar / math.log(2), 4),
            "tokens_per_text": round(ntok / len(texts), 1),
            "per_token_ppl": round(math.exp(nll / ntok), 2)}

@torch.no_grad()
def generate(model, tok, prompt):
    enc = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=60, do_sample=False, repetition_penalty=1.2,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0], skip_special_tokens=True)

PROMPTS = ["भारत की राजधानी नई दिल्ली है और", "किसानों के लिए सरकार ने", "स्वास्थ्य के लिए सबसे जरूरी है कि",
           "The capital of France is"]

log("Loading held-out data...")
hi, en = held_out_hindi(), held_out_english()
log(f"Hindi texts: {len(hi)} | English texts: {len(en)} | {N_CHARS} characters each\n")

results = {}
log("== Model A: original LLaMA-3 ==")
tok = AutoTokenizer.from_pretrained(BASE_ID, token=TOKEN)
m = AutoModelForCausalLM.from_pretrained(BASE_ID, quantization_config=BNB, device_map="auto", token=TOKEN)
results["A"] = (score(m, tok, hi), score(m, tok, en)); log(results["A"])
for p in PROMPTS[:2]: log("  A>", generate(m, tok, p))
del m; gc.collect(); torch.cuda.empty_cache()

log("\n== Model B: expanded tokenizer + aligned embeddings (no training) ==")
tok = AutoTokenizer.from_pretrained(TOK_NEW)
m = AutoModelForCausalLM.from_pretrained(ALIGNED, quantization_config=BNB, device_map="auto")
results["B"] = (score(m, tok, hi), score(m, tok, en)); log(results["B"])

log("\n== Model C: after continued pre-training ==")
m = PeftModel.from_pretrained(m, CPT_DIR); m.eval()
results["C"] = (score(m, tok, hi), score(m, tok, en)); log(results["C"])
for p in PROMPTS: log("  C>", generate(m, tok, p))

log("\n================ SUMMARY (bits per character, lower is better) ================")
log(f"{'Model':<45}{'Hindi':>10}{'English':>10}{'Hindi tokens/text':>20}")
names = {"A": "A  Original LLaMA-3", "B": "B  Expanded tokenizer, no training", "C": "C  After continued pre-training"}
for k in "ABC":
    h, e = results[k]
    log(f"{names[k]:<45}{h['bits_per_char']:>10}{e['bits_per_char']:>10}{h['tokens_per_text']:>20}")
OUT.close()
