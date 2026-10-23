from datasets import load_dataset
ds = load_dataset("ai4bharat/sangraha", "verified", split="hin", streaming=True)
count = 0
with open("1_tokenizer/hindi_corpus_clean.txt", "w", encoding="utf-8") as f:
    for example in ds:
        f.write(example["text"] + "\n")
        count += 1
        if count >= 50000:
            break
print("Done:", count, "documents saved")
