import re

src = open("continued_pretraining.py", encoding="utf-8-sig").read()

# Fix the token line (in the original script as well): read the HF_TOKEN variable, never a literal token.
fixed, n = re.subn(r'os\.environ\.get\("hf_[A-Za-z0-9]+"\)', 'os.environ.get("HF_TOKEN")', src)
print("token line fixed:", n)
if n:
    open("continued_pretraining.py", "w", encoding="utf-8").write(fixed)
src = fixed


def swap(text, old, new):
    assert text.count(old) == 1, f"expected exactly one match for {old!r}, found {text.count(old)}"
    return text.replace(old, new)


CALLBACK = '''from trl import SFTTrainer, SFTConfig
from transformers import TrainerCallback

STOP_AT = 300   # same schedule as the full 4,044-step run, but stop after 300 steps


class StopAt(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= STOP_AT:
            control.should_training_stop = True
'''

assert "MAX_STEPS = 4044" in src, "MAX_STEPS must stay 4044 so the learning-rate schedule matches the original run"
src = swap(src, 'ALIGNED_MODEL_DIR = "../2_embedding_alignment/aligned_llama3_hindi"',
           'ALIGNED_MODEL_DIR = "../2_embedding_alignment/random_init_llama3_hindi"')
src = swap(src, 'OUTPUT_DIR = "./cpt_output"', 'OUTPUT_DIR = "./cpt_ablation_random"')
src = swap(src, "from trl import SFTTrainer, SFTConfig\n", CALLBACK)
src = swap(src, "        args=training_args,\n", "        args=training_args,\n        callbacks=[StopAt()],\n")
open("cpt_ablation.py", "w", encoding="utf-8").write(src)
print("Wrote cpt_ablation.py")
