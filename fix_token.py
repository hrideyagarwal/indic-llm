import re
p = "2_embedding_alignment/align_embeddings.py"
s = open(p, encoding="utf-8").read()
s = re.sub(r'^HF_TOKEN = .*$', 'HF_TOKEN = os.environ["HF_TOKEN"]', s, flags=re.M)
open(p, "w", encoding="utf-8").write(s)
print([l for l in s.splitlines() if l.startswith("HF_TOKEN")])
