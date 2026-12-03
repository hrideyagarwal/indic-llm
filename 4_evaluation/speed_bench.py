"""Speed benchmark: does the 13% token saving make Hindi faster in practice?
A. Reading (prefill): time to process 200 held-out Hindi texts (800 characters each).
B. Writing (generation): time to write exactly 128 new tokens after 50 Hindi prompts, measured as
   Hindi characters produced per second.
Models: the original LLaMA-3 (original tokenizer) vs our aligned model (expanded tokenizer), both WITHOUT
adapters so that only the tokenizer differs, plus Ours v2 (with its adapter) as it is actually used.
All in 4-bit, greedy decoding, same GPU. Run from 4_evaluation:  python speed_bench.py"""
import gc, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from eval_cpt_compare_loaders import held_out_hindi

T = os.environ.get("HF_TOKEN")
BNB = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
MODELS = [("Original LLaMA-3", "meta-llama/Meta-Llama-3-8B", "meta-llama/Meta-Llama-3-8B", None),
          ("Ours, no adapter (tokenizer only)", "../2_embedding_alignment/aligned_llama3_hindi", "../1_tokenizer/modified_tokenizer", None),
          ("Ours v2 (with adapter)", "../2_embedding_alignment/aligned_llama3_hindi", "../1_tokenizer/modified_tokenizer", "../5_sft/sft_output_v2")]
import sys
if len(sys.argv) > 1 and sys.argv[1] == "merged":      # python speed_bench.py merged
    MODELS = [MODELS[0], ("Ours v2 (merged)", "../merged_v2", "../merged_v2", None)]
SUFFIX = "_merged" if len(sys.argv) > 1 and sys.argv[1] == "merged" else ""
N_GEN, NEW_TOKENS, PROMPT_CHARS = 50, 128, 200


def sync():
    torch.cuda.synchronize()


def devanagari_chars(s):
    return sum(1 for ch in s if "ऀ" <= ch <= "ॿ")


@torch.no_grad()
def bench(label, base, tok_dir, adapter, texts):
    tok = AutoTokenizer.from_pretrained(tok_dir, token=T)
    model = AutoModelForCausalLM.from_pretrained(base, quantization_config=BNB, device_map={"": 0}, token=T)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    # warm-up
    w = tok(texts[0], return_tensors="pt").to(model.device)
    model(**w); model.generate(**w, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id); sync()

    # A. reading
    n_tok, t_read = 0, 0.0
    for t in texts:
        enc = tok(t, return_tensors="pt").to(model.device)
        sync(); t0 = time.perf_counter()
        model(**enc)
        sync(); t_read += time.perf_counter() - t0
        n_tok += enc["input_ids"].shape[1]
    chars = sum(len(t) for t in texts)

    # B. writing: exactly NEW_TOKENS tokens per prompt
    gen_chars, gen_dev, t_gen = 0, 0, 0.0
    for t in texts[:N_GEN]:
        enc = tok(t[:PROMPT_CHARS], return_tensors="pt").to(model.device)
        sync(); t0 = time.perf_counter()
        out = model.generate(**enc, max_new_tokens=NEW_TOKENS, min_new_tokens=NEW_TOKENS, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        sync(); t_gen += time.perf_counter() - t0
        text = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        gen_chars += len(text); gen_dev += devanagari_chars(text)
    r = {"model": label,
         "read_tokens_per_text": round(n_tok / len(texts), 1),
         "read_ms_per_text": round(1000 * t_read / len(texts), 1),
         "read_chars_per_sec": round(chars / t_read),
         "gen_tokens_per_sec": round(N_GEN * NEW_TOKENS / t_gen, 1),
         "gen_chars_per_token": round(gen_chars / (N_GEN * NEW_TOKENS), 2),
         "gen_hindi_share": round(gen_dev / max(1, gen_chars), 2),
         "gen_chars_per_sec": round(gen_chars / t_gen, 1)}
    print(r)
    del model; gc.collect(); torch.cuda.empty_cache()
    return r


if __name__ == "__main__":
    texts = held_out_hindi()
    rows = [bench(*m, texts) for m in MODELS]
    base = rows[0]
    lines = [f"Same {len(texts)} held-out Hindi texts ({len(texts[0])} chars each); generation: {N_GEN} prompts x {NEW_TOKENS} new tokens; 4-bit, greedy, one GPU",
             f"{'Model':<36}{'tokens/text':>12}{'read ms/text':>14}{'read chars/s':>14}{'gen tokens/s':>14}{'gen chars/token':>17}{'gen chars/s':>13}{'Hindi share':>13}"]
    for r in rows:
        lines.append(f"{r['model']:<36}{r['read_tokens_per_text']:>12}{r['read_ms_per_text']:>14}{r['read_chars_per_sec']:>14}"
                     f"{r['gen_tokens_per_sec']:>14}{r['gen_chars_per_token']:>17}{r['gen_chars_per_sec']:>13}{r['gen_hindi_share']:>13}")
    lines.append("\nRelative to the original LLaMA-3:")
    for r in rows[1:]:
        lines.append(f"  {r['model']}: tokens per text {100 * (r['read_tokens_per_text'] / base['read_tokens_per_text'] - 1):+.1f}% | "
                     f"reading speed {100 * (r['read_chars_per_sec'] / base['read_chars_per_sec'] - 1):+.1f}% | "
                     f"writing speed (chars/s) {100 * (r['gen_chars_per_sec'] / base['gen_chars_per_sec'] - 1):+.1f}%")
    text = "\n".join(lines)
    print("\n" + text)
    open(f"speed_results{SUFFIX}.txt", "w", encoding="utf-8").write(text + "\n")
    json.dump(rows, open(f"speed_results{SUFFIX}.json", "w", encoding="utf-8"), indent=1)
