import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE = "../2_embedding_alignment/aligned_llama3_hindi"
TOK = "../1_tokenizer/modified_tokenizer"
SFT = "./sft_output"

tok = AutoTokenizer.from_pretrained(TOK)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={"": 0})
model = PeftModel.from_pretrained(model, SFT, torch_device="cpu")
model.eval()

def wrap(p):
    return p if "<|assistant|>" in p else "<|user|>\n" + p.strip() + "\n<|assistant|>\n"

tests, seen = [], set()
for line in open("sft_eval.jsonl", encoding="utf-8"):
    ex = json.loads(line)
    src = ex.get("source", "?")
    if src not in seen and len(ex["prompt"]) < 600:
        seen.add(src)
        tests.append((src, ex["prompt"], ex["completion"]))
    if len(tests) == 6:
        break
tests.append(("mine", "भारत की राजधानी क्या है?", ""))
tests.append(("mine", "स्वस्थ रहने के तीन उपाय बताइए।", ""))

out = open("sft_samples.txt", "w", encoding="utf-8")
for src, prompt, ref in tests:
    ids = tok(wrap(prompt), return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**ids, max_new_tokens=200, do_sample=False,
                             repetition_penalty=1.1, pad_token_id=tok.eos_token_id)
    ans = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    block = f"\n===== [{src}] =====\nPROMPT: {prompt.strip()[:400]}\nMODEL : {ans}\n"
    if ref:
        block += f"REF   : {ref.strip()[:300]}\n"
    print(block)
    out.write(block)
out.close()
print("Saved to sft_samples.txt")
