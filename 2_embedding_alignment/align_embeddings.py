import os
import torch
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# Hardcode your token here
HF_TOKEN = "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"

# Automatically authenticate your session
login(token=HF_TOKEN)

def align_new_embeddings():
    print("Loading Base LLaMA-3 and Tokenizers...")
    base_model_name = "meta-llama/Meta-Llama-3-8B"
    
    # 1. Load the Original Tokenizer
    orig_tokenizer = AutoTokenizer.from_pretrained(
        base_model_name, 
        token=HF_TOKEN
    )
    
    # 2. Load your Modified Tokenizer
    new_tokenizer = AutoTokenizer.from_pretrained(
        "../1_tokenizer/modified_tokenizer/", 
        fix_mistral_regex=True
    )
    
   # 3. Load Model with Authentication (Shifted to CPU)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name, 
        torch_dtype=torch.bfloat16, 
        device_map="cpu", # Force CPU to bypass the 15GB VRAM limit
        token=HF_TOKEN
    )
    
    # Disable mean_resizing because we are writing our own custom vectors anyway.
    # This prevents the massive float32 memory spike.
    model.resize_token_embeddings(len(new_tokenizer), mean_resizing=False)

    # Get references to the embedding matrices
    input_embeddings = model.get_input_embeddings().weight.data
    output_embeddings = model.get_output_embeddings().weight.data
    
    # Identify the new tokens
    orig_vocab = orig_tokenizer.get_vocab()
    new_vocab = new_tokenizer.get_vocab()
    added_tokens = [tok for tok in new_vocab.keys() if tok not in orig_vocab]
    
    print(f"Found {len(added_tokens)} newly added Hindi tokens. Aligning vectors...")
    
    aligned_count = 0
    # 4. Perform Subword Composition Averaging
    for token in tqdm(added_tokens):
        new_id = new_tokenizer.convert_tokens_to_ids(token)
        
        # See how the original LLaMA-3 tokenized this Hindi word (the fragmented IDs)
        # add_special_tokens=False is critical to avoid averaging the <s> token!
        orig_fragment_ids = orig_tokenizer.encode(token, add_special_tokens=False)
        
        if len(orig_fragment_ids) > 0:
            # Gather the input and output vectors for the original fragments
            orig_input_vecs = input_embeddings[orig_fragment_ids]
            orig_output_vecs = output_embeddings[orig_fragment_ids]
            
            # Compute the mean across the sequence length dimension
            mean_input_vec = torch.mean(orig_input_vecs, dim=0)
            mean_output_vec = torch.mean(orig_output_vecs, dim=0)
            
            # Target norm (based on our verification of 'the')
            target_norm = 0.4296
            
            # Rescale the vectors to prevent shrinkage
            input_norm = torch.norm(mean_input_vec)
            if input_norm > 0:
                mean_input_vec = (mean_input_vec / input_norm) * target_norm
                
            output_norm = torch.norm(mean_output_vec)
            if output_norm > 0:
                mean_output_vec = (mean_output_vec / output_norm) * target_norm
            
            # Assign the calculated and scaled mean to the new token's index
            input_embeddings[new_id] = mean_input_vec
            output_embeddings[new_id] = mean_output_vec
            
            aligned_count += 1
            
    print(f"Successfully aligned {aligned_count}/{len(added_tokens)} tokens.")
    
    # 5. Save the aligned model
    print("Saving aligned model...")
    model.save_pretrained("./aligned_llama3_hindi")
    new_tokenizer.save_pretrained("./aligned_llama3_hindi")
    print("Done! Model is ready for CPT.")

if __name__ == "__main__":
    align_new_embeddings()