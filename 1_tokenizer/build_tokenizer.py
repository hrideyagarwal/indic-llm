from transformers import AutoTokenizer
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import os

HF_TOKEN = os.environ["HF_TOKEN"]
MODEL_ID = "meta-llama/Meta-Llama-3-8B"
CORPUS = "1_tokenizer/hindi_corpus_tokenizer.txt"
OUTPUT_DIR = "1_tokenizer/modified_tokenizer"

print("Step 1: Loading original LLaMA tokenizer...")
llama_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
original_vocab = llama_tokenizer.get_vocab()
print(f"LLaMA vocab size: {len(original_vocab)}")

print("\nStep 2: Training fresh BPE on Hindi corpus...")
tokenizer = Tokenizer(BPE(unk_token="<unk>"))
tokenizer.pre_tokenizer = Whitespace()
trainer = BpeTrainer(
    vocab_size=5000,
    min_frequency=5,
    special_tokens=["<unk>", "<s>", "</s>", "<pad>"],
    show_progress=True
)
tokenizer.train([CORPUS], trainer)
hindi_vocab = tokenizer.get_vocab()
print(f"Hindi BPE vocab size: {len(hindi_vocab)}")

print("\nStep 3: Finding Hindi tokens not in LLaMA vocab...")
def is_devanagari(token):
    return any('\u0900' <= c <= '\u097F' for c in token)

new_tokens = [
    token for token in hindi_vocab
    if token not in original_vocab
    and is_devanagari(token)
    and len(token) >= 2
]
# Sort by length descending — longer tokens = better merges
new_tokens = sorted(new_tokens, key=lambda t: (-len(t), hindi_vocab[t]))  # longest first, then most frequent
print(f"New Devanagari tokens to add: {len(new_tokens)}")
print(f"Sample (longest first): {new_tokens[:10]}")

print(f"\nStep 4: Adding top {min(2000, len(new_tokens))} tokens to LLaMA tokenizer...")
added = llama_tokenizer.add_tokens(new_tokens[:2000])
print(f"Successfully added: {added}")
print(f"New vocab size: {len(llama_tokenizer)}")

print(f"\nStep 5: Saving to {OUTPUT_DIR}...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
llama_tokenizer.save_pretrained(OUTPUT_DIR)

print("\n── Fertility check ──")
original_check = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
test_sentences = [
    "भारत सरकार ने नई शिक्षा नीति लागू की है।",
    "किसानों को उचित मूल्य मिलना चाहिए।",
    "स्वास्थ्य सेवाओं में सुधार की आवश्यकता है।",
    "डिजिटल भारत अभियान तेजी से आगे बढ़ रहा है।",
    "न्यायपालिका स्वतंत्र और निष्पक्ष होनी चाहिए।",
]

print(f"{'Sentence':<45} {'Before':>7} {'After':>7} {'Δ':>8}")
print("-" * 72)
total_b, total_a = 0, 0
for s in test_sentences:
    words = len(s.split())
    b = round(len(original_check.encode(s, add_special_tokens=False)) / words, 2)
    a = round(len(llama_tokenizer.encode(s, add_special_tokens=False)) / words, 2)
    delta = round(((b - a) / b) * 100, 1)
    total_b += b
    total_a += a
    print(f"{s[:42]:<45} {b:>7} {a:>7} {delta:>7}%")

print("-" * 72)
print(f"Average fertility improvement: {round(((total_b-total_a)/total_b)*100,1)}%")