def is_clean_hindi(text):
    dev = sum(1 for c in text if '\u0900' <= c <= '\u097F')
    total = len(text.strip())
    if total == 0 or len(text.strip()) < 30:
        return False
    if sum(1 for c in text if '\u2500' <= c <= '\u257F' or '\u0080' <= c <= '\u009F') > 0:
        return False
    return dev / total >= 0.6
with open("1_tokenizer/hindi_corpus_clean.txt", encoding="utf-8") as f:
    lines = f.readlines()
clean = [l.strip() for l in lines if is_clean_hindi(l.strip())]
with open("1_tokenizer/hindi_corpus_tokenizer.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(clean[:50000]))
print("Clean lines:", len(clean), "| saved:", min(len(clean), 50000))
