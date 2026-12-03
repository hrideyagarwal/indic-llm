import os
from transformers import AutoTokenizer
import numpy as np

# ── CONFIG ────────────────────────────────────────────────
MODEL_ID = "meta-llama/Meta-Llama-3-8B"
HF_TOKEN = os.environ.get("HF_TOKEN")  # set in your shell; never write a token in code
# ──────────────────────────────────────────────────────────

# Sample Hindi sentences covering different domains
HINDI_SAMPLES = [
    "भारत सरकार ने नई शिक्षा नीति लागू की है।",
    "आज मौसम बहुत अच्छा है और धूप खिली हुई है।",
    "किसानों को उचित मूल्य मिलना चाहिए।",
    "स्वास्थ्य सेवाओं में सुधार की आवश्यकता है।",
    "विज्ञान और प्रौद्योगिकी के क्षेत्र में भारत आगे बढ़ रहा है।",
    "बच्चों की शिक्षा पर विशेष ध्यान देना जरूरी है।",
    "न्यायपालिका स्वतंत्र और निष्पक्ष होनी चाहिए।",
    "पर्यावरण संरक्षण आज की सबसे बड़ी चुनौती है।",
    "रेलवे ने यात्रियों के लिए नई सुविधाएं शुरू की हैं।",
    "डिजिटल भारत अभियान तेजी से आगे बढ़ रहा है।",
]

def count_words(text):
    return len(text.split())

def measure_fertility(tokenizer, samples):
    results = []
    for sentence in samples:
        words = count_words(sentence)
        tokens = tokenizer.encode(sentence, add_special_tokens=False)
        token_count = len(tokens)
        fertility = token_count / words
        results.append({
            "sentence": sentence,
            "words": words,
            "tokens": token_count,
            "fertility": round(fertility, 2)
        })
    return results

def main():
    print(f"Loading tokenizer from {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
    print(f"Vocabulary size: {tokenizer.vocab_size}\n")

    print("Measuring fertility on Hindi sentences...\n")
    results = measure_fertility(tokenizer, HINDI_SAMPLES)

    print(f"{'Sentence':<55} {'Words':>6} {'Tokens':>7} {'Fertility':>10}")
    print("-" * 82)
    for r in results:
        print(f"{r['sentence'][:52]:<55} {r['words']:>6} {r['tokens']:>7} {r['fertility']:>10}")

    avg_fertility = np.mean([r["fertility"] for r in results])
    avg_tokens = np.mean([r["tokens"] for r in results])
    avg_words = np.mean([r["words"] for r in results])

    print("-" * 82)
    print(f"{'AVERAGE':<55} {avg_words:>6.1f} {avg_tokens:>7.1f} {avg_fertility:>10.2f}")
    print(f"\nBaseline Hindi fertility (LLaMA default): {avg_fertility:.2f} tokens/word")
    print("English benchmark fertility: ~1.50 tokens/word")
    print(f"Overhead vs English: {((avg_fertility - 1.5) / 1.5 * 100):.1f}% more tokens")

if __name__ == "__main__":
    main()