"""Merges the Ours v2 adapter into the aligned base model, so it runs at full speed with no adapter overhead.
Runs on the GPU in bf16 (~20 GB of the 24 GB card, little normal memory, a few minutes), saves ~16 GB to merged_v2/.
The GPU must be free (no training or evaluation running).
Run from the project root:  python merge_adapter.py"""
import shutil, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "2_embedding_alignment/aligned_llama3_hindi"
ADAPTER = "5_sft/sft_output_v2"
OUT = "merged_v2"

print("Loading base model on the GPU (bf16)...")
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True)
print("Applying and merging the adapter...")
model = PeftModel.from_pretrained(model, ADAPTER)
model = model.merge_and_unload()
print("Saving...")
model.save_pretrained(OUT, max_shard_size="2GB", safe_serialization=True)
AutoTokenizer.from_pretrained("1_tokenizer/modified_tokenizer").save_pretrained(OUT)
print(f"Done: {OUT}")
