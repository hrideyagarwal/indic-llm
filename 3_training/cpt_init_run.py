import os
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
import sys
from transformers import TrainerCallback, set_seed

# Usage: python cpt_init_run.py random|plain|ours SEED
INIT_DIRS = {
    "random": "../2_embedding_alignment/random_init_llama3_hindi",   # new rows: N(0, 0.02)
    "plain":  "../2_embedding_alignment/plain_avg_llama3_hindi",     # new rows: plain average of sub-pieces (FVT)
    "ours":   "../2_embedding_alignment/aligned_llama3_hindi",       # new rows: average, rescaled to typical norm
}
INIT, SEED = sys.argv[1], int(sys.argv[2])
assert INIT in INIT_DIRS, f"INIT must be one of {list(INIT_DIRS)}"
STOP_AT = 300   # same schedule as the full 4,044-step run, but stop after 300 steps


class StopAt(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= STOP_AT:
            control.should_training_stop = True

# ── CONFIG ────────────────────────────────────────────────
ALIGNED_MODEL_DIR = INIT_DIRS[INIT]
TOKENIZER_DIR = "../1_tokenizer/modified_tokenizer"
CORPUS_PATH = "./cpt_mixed_corpus.txt"   # 75% Hindi / 25% English — prevents English forgetting
OUTPUT_DIR = f"./cpt_init_{INIT}_s{SEED}"
HF_TOKEN = os.environ.get("HF_TOKEN")    # set with: export HF_TOKEN=your_token

MAX_SEQ_LENGTH = 512
MAX_STEPS = 4044            # 20 = speed test. Set the real value after measuring s/it
BATCH_SIZE = 1            # 1 sequence per step on the GPU
GRAD_ACCUMULATION = 32    # effective batch = 32 sequences = 16,384 tokens per step
LEARNING_RATE = 2e-4
LORA_RANK = 32
LORA_ALPHA = 64
SAVE_STEPS = 100          # checkpoint often so a crash doesn't waste credits
# ──────────────────────────────────────────────────────────

# bf16 needs an Ampere-or-newer GPU (L4, A10G, A100). T4 only supports fp16.
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
COMPUTE_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16


def load_corpus(path):
    """Read the mixed corpus, drop very short lines, wrap as a HF Dataset."""
    with open(path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if len(l.strip()) > 20]
    return Dataset.from_dict({"text": lines})


def find_last_checkpoint(output_dir):
    """Return the newest checkpoint folder, or None, so a crashed run can resume."""
    if not os.path.isdir(output_dir):
        return None
    ckpts = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
    if not ckpts:
        return None
    newest = max(ckpts, key=lambda d: int(d.split("-")[1]))
    return os.path.join(output_dir, newest)


def main():
    set_seed(SEED)   # fixes LoRA initialisation
    print(f'INIT={INIT} SEED={SEED} model={ALIGNED_MODEL_DIR}')
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    print(f"GPU: {gpu} | precision: {'bf16' if USE_BF16 else 'fp16'}")
    if not USE_BF16:
        print("WARNING: this GPU has no bf16. fp16 with unfrozen embeddings can produce NaN loss.")

    print("\nStep 1: Loading modified tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    tokenizer.pad_token = tokenizer.eos_token   # LLaMA-3 has no pad token; reuse EOS
    tokenizer.padding_side = "right"
    print(f"Vocab size: {len(tokenizer)}")

    print("\nStep 2: Loading aligned model in 4-bit (QLoRA)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,                  # store frozen weights in 4-bit → ~5GB instead of ~16GB
        bnb_4bit_quant_type="nf4",          # NormalFloat4, the QLoRA paper's format
        bnb_4bit_compute_dtype=COMPUTE_DTYPE,
        bnb_4bit_use_double_quant=True,     # also quantize the quantization constants
    )
    model = AutoModelForCausalLM.from_pretrained(
        ALIGNED_MODEL_DIR,
        quantization_config=bnb_config,
        device_map="auto",
        token=HF_TOKEN,
    )
    model = prepare_model_for_kbit_training(model)

    print("\nStep 3: Applying LoRA adapters + unfreezing embeddings...")
    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=[                    # LoRA on every linear projection
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        modules_to_save=["embed_tokens", "lm_head"],  # fully train these so the 2,000 new Hindi rows learn
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print("\nStep 4: Loading mixed CPT corpus...")
    dataset = load_corpus(CORPUS_PATH)
    print(f"Training lines: {len(dataset):,}")

    print("\nStep 5: Setting up training...")
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        max_steps=MAX_STEPS,                # hard cap so training can't burn all credits
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_steps=min(100, max(1, MAX_STEPS // 10)),  # short warmup for short runs
        optim="paged_adamw_8bit",           # 8-bit optimizer states → ~4x less memory for 1B params
        bf16=USE_BF16,
        fp16=not USE_BF16,
        gradient_checkpointing=True,        # recompute activations instead of storing them
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1 if MAX_STEPS <= 50 else 10,
        save_steps=SAVE_STEPS,
        save_total_limit=2,                 # keep only the 2 newest checkpoints on disk
        report_to="none",
        seed=SEED,
        data_seed=SEED,             # data order depends on the seed
        max_length=MAX_SEQ_LENGTH,
        dataset_text_field="text",
        packing=True,                       # concatenate short lines into full 512-token blocks
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=training_args,
        callbacks=[StopAt()],
    )

    print("\nStep 6: Starting QLoRA continued pre-training...")
    last_ckpt = find_last_checkpoint(OUTPUT_DIR)
    if last_ckpt:
        print(f"Resuming from {last_ckpt}")
    trainer.train(resume_from_checkpoint=last_ckpt)

    print("\nStep 7: Saving trained model...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Continued pre-training complete — ready for instruction tuning.")


if __name__ == "__main__":
    main()