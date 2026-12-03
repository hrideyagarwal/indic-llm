"""Backs up the trained adapters and tokenizer to a PRIVATE Hugging Face repo.
Needs a Write token in this window only:  $env:HF_TOKEN = "..."   (never commit the token)
Run from the project root:  python upload_models.py            (everything)
                            python upload_models.py sft_v3     (only the named folders)"""
import os, sys
from huggingface_hub import HfApi

token = os.environ.get("HF_TOKEN")
assert token, 'Set a Write token first:  $env:HF_TOKEN = "..."'
api = HfApi(token=token)
user = api.whoami()["name"]
repo = f"{user}/indic-llm-models"
api.create_repo(repo, private=True, exist_ok=True)
print(f"Uploading to private repo {repo}")

README = """# Indic LLM: trained adapters (private backup)

LLaMA-3 8B adapted to Hindi. Code: github.com/hrideyagarwal/indic-llm

| Folder | What it is |
|---|---|
| sft_v3/ | FINAL model: v2 data + 10,990 Hindi-to-English pairs (45,821 examples); fixes off-target hi->en |
| sft_v2/ | Task-aware instruction tuning (34,831 examples) on top of cpt_full |
| sft_v1/ | First instruction-tuned model (23,331 examples) |
| cpt_full/ | Continued pre-training on the full 66M-token Hindi/English corpus (4,044 steps) |
| tokenizer/ | LLaMA-3 tokenizer + 2,000 Devanagari tokens (130,256 total) |

Each adapter is a PEFT LoRA adapter that also stores the full embedding and output layers.
To use one: rebuild the aligned base model with 2_embedding_alignment/align_embeddings.py from the
original meta-llama/Meta-Llama-3-8B, then load it with PeftModel.from_pretrained(base, "<folder>").
"""
api.upload_file(path_or_fileobj=README.encode("utf-8"), path_in_repo="README.md", repo_id=repo)

FOLDERS = [("1_tokenizer/modified_tokenizer", "tokenizer"),
           ("5_sft/sft_output_v3", "sft_v3"),
           ("5_sft/sft_output_v2", "sft_v2"),
           ("5_sft/sft_output", "sft_v1"),
           ("3_training/cpt_output", "cpt_full")]
wanted = set(sys.argv[1:])
for local, remote in FOLDERS:
    if wanted and remote not in wanted:
        continue
    print(f"  {local}  ->  {remote}/ ...")
    api.upload_folder(folder_path=local, path_in_repo=remote, repo_id=repo,
                      ignore_patterns=["checkpoint-*", "training_args.bin", "README.md"])   # PEFT's own README has a local path that HF rejects

print("\nFiles now in the repo:")
info = api.model_info(repo, files_metadata=True)
total = 0
for f in sorted(info.siblings, key=lambda s: s.rfilename):
    size = f.size or 0
    total += size
    print(f"  {f.rfilename:<45} {size / 1e9:6.2f} GB")
print(f"Total: {total / 1e9:.2f} GB  ->  https://huggingface.co/{repo}")
