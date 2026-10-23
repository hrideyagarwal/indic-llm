import os
import random
from datasets import load_dataset

def prepare_corpus():
    print("Starting dataset preparation...")
    
    # 1. Load local clean Hindi data
    hindi_file_path = "../1_tokenizer/hindi_corpus_clean.txt"
    if not os.path.exists(hindi_file_path):
        print(f"Error: Could not find {hindi_file_path}. Make sure you are inside 3_training.")
        return
        
    with open(hindi_file_path, "r", encoding="utf-8") as f:
        hindi_lines = [line.strip() for line in f if len(line.strip()) > 20]
        
    print(f"Loaded {len(hindi_lines)} clean Hindi sentences.")
    
    # 2. Download English data (WikiText) with explicit creator namespace
    target_english_count = int(len(hindi_lines) * 0.33) 
    print(f"Fetching {target_english_count} English sentences from Hugging Face...")
    
    eng_dataset = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    eng_lines = [item["text"].strip() for item in eng_dataset if len(item["text"].strip()) > 30]
    
    # Sample exact count for the ~75/25 split
    random.seed(42)
    eng_lines = random.sample(eng_lines, target_english_count)
    print(f"Loaded {len(eng_lines)} English sentences.")
    
    # 3. Combine and Shuffle
    mixed_corpus = hindi_lines + eng_lines
    random.seed(42)
    random.shuffle(mixed_corpus)
    
    # 4. Save output
    output_file = "cpt_mixed_corpus.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        for line in mixed_corpus:
            f.write(line + "\n")
            
    print(f"Successfully saved {len(mixed_corpus)} mixed sentences to '{output_file}'.")

if __name__ == "__main__":
    prepare_corpus()