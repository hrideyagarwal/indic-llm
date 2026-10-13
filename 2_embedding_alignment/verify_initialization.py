import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def verify():
    print("Loading aligned model on CPU to verify norms...")
    # Load your freshly aligned model
    model_path = "./aligned_llama3_hindi"
    # Load the tokenizer from its original folder, including the regex fix
    tokenizer = AutoTokenizer.from_pretrained(
        "../1_tokenizer/modified_tokenizer/", 
        fix_mistral_regex=True
    )
    
    # Load on CPU to prevent CUDA Out of Memory errors
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        torch_dtype=torch.bfloat16, 
        device_map="cpu"
    )
    
    embed_weights = model.get_input_embeddings().weight.data
    
    # 1. Test against a standard English token baseline
    the_id = tokenizer.convert_tokens_to_ids("the")
    the_norm = torch.norm(embed_weights[the_id].float()).item()
    print(f"\nBaseline Token: 'the' | ID: {the_id} | L2 Norm: {the_norm:.4f}")
    
    # 2. Test some of your newly added Hindi tokens
    # (Replace these with actual words your teammate added if these aren't in there)
    test_words = ["सकती", "भारत", "और"] 
    
    for word in test_words:
        if word in tokenizer.get_vocab():
            token_id = tokenizer.convert_tokens_to_ids(word)
            vector = embed_weights[token_id]
            
            # Check L2 Norm (casting to float32 just for the norm calculation)
            l2_norm = torch.norm(vector.float()).item()
            print(f"New Token: '{word}' | ID: {token_id} | L2 Norm: {l2_norm:.4f}")
            
            # The check
            if abs(l2_norm - the_norm) < (the_norm * 0.3): # Within 30% difference
                print("   ✅ Vector norm is stable and within safe limits.")
            else:
                print("   ⚠️ Warning: Vector norm has shrunk/deviated significantly.")
        else:
            print(f"Token '{word}' not found in vocabulary.")

if __name__ == "__main__":
    verify()