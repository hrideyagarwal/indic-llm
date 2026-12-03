import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# ── CONFIG ────────────────────────────────────────────────
ALIGNED_MODEL_DIR = "../2_embedding_alignment/aligned_llama3_hindi"
TOKENIZER_DIR = "../1_tokenizer/modified_tokenizer"
CPT_DIR = "../3_training/cpt_output"       # the CPT model we continue from (set after comparison)
import sys
# Optional: python sft_train_v2.py <train file> <output folder>   (used for the Part 3 ablations)
TRAIN_FILE = sys.argv[1] if len(sys.argv) > 2 else "sft_train_v2.jsonl"      # original mix + task-aware examples
OUTPUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "./sft_output_v2"

MAX_STEPS = 0               # 0 = exactly one pass over the data (worked out below); 20 = speed test
MAX_LENGTH = 1024
BATCH_SIZE = 1
GRAD_ACCUMULATION = 16    # 16 examples per optimiser step
LEARNING_RATE = 1e-4      # lower than CPT: we are refining, not teaching a language
SAVE_STEPS = 100
# ──────────────────────────────────────────────────────────

USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
COMPUTE_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16


def find_last_checkpoint(output_dir):
    if not os.path.isdir(output_dir):
        return None
    ckpts = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")
             and os.path.exists(os.path.join(output_dir, d, "trainer_state.json"))]   # skip half-written ones
    if not ckpts:
        return None
    return os.path.join(output_dir, max(ckpts, key=lambda d: int(d.split("-")[1])))


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | precision: {'bf16' if USE_BF16 else 'fp16'}")
    print(f"Continuing from CPT model: {CPT_DIR}")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=COMPUTE_DTYPE, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(ALIGNED_MODEL_DIR, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = PeftModel.from_pretrained(model, CPT_DIR, is_trainable=True)   # keep training the CPT adapters
    model.print_trainable_parameters()

    dataset = load_dataset("json", data_files=TRAIN_FILE, split="train").remove_columns(["source"])
    print(f"Training examples: {len(dataset):,}")
    steps = MAX_STEPS if MAX_STEPS > 0 else -(-len(dataset) // (BATCH_SIZE * GRAD_ACCUMULATION))
    print(f"Optimiser steps: {steps:,}")

    args = SFTConfig(
        output_dir=OUTPUT_DIR,
        max_steps=steps,
        num_train_epochs=1,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, steps // 10),           # same rule as the first SFT run
        optim="paged_adamw_8bit",
        bf16=USE_BF16,
        fp16=not USE_BF16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1 if steps <= 50 else 10,
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        report_to="none",
        max_length=MAX_LENGTH,
        packing=False,
        completion_only_loss=True,     # learn only from the assistant's answers
    )

    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=dataset, args=args)

    last = find_last_checkpoint(OUTPUT_DIR)
    if last:
        print(f"Resuming from {last}")
    trainer.train(resume_from_checkpoint=last)

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("SFT complete.")


if __name__ == "__main__":
    main()
