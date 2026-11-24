src = open("continued_pretraining.py", encoding="utf-8-sig").read()


def swap(text, old, new):
    assert text.count(old) == 1, f"expected exactly one match for {old!r}, found {text.count(old)}"
    return text.replace(old, new)


HEADER = """from trl import SFTTrainer, SFTConfig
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
"""

assert "MAX_STEPS = 4044" in src, "MAX_STEPS must stay 4044 so the learning-rate schedule matches the original run"
src = swap(src, "from trl import SFTTrainer, SFTConfig\n", HEADER)
src = swap(src, 'ALIGNED_MODEL_DIR = "../2_embedding_alignment/aligned_llama3_hindi"', "ALIGNED_MODEL_DIR = INIT_DIRS[INIT]")
src = swap(src, 'OUTPUT_DIR = "./cpt_output"', 'OUTPUT_DIR = f"./cpt_init_{INIT}_s{SEED}"')
src = swap(src, "def main():\n", "def main():\n    set_seed(SEED)   # fixes LoRA initialisation\n    print(f'INIT={INIT} SEED={SEED} model={ALIGNED_MODEL_DIR}')\n")
src = swap(src, '        report_to="none",\n', '        report_to="none",\n        seed=SEED,\n        data_seed=SEED,             # data order depends on the seed\n')
src = swap(src, "        args=training_args,\n", "        args=training_args,\n        callbacks=[StopAt()],\n")
open("cpt_init_run.py", "w", encoding="utf-8").write(src)
print("Wrote cpt_init_run.py")
