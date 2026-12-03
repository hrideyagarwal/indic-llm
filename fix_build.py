import re
p = "1_tokenizer/build_tokenizer.py"
s = open(p, encoding="utf-8").read()
s = re.sub(r'^HF_TOKEN = .*$', 'HF_TOKEN = os.environ["HF_TOKEN"]', s, flags=re.M)
s = re.sub(r'^CORPUS = .*$', 'CORPUS = "1_tokenizer/hindi_corpus_tokenizer.txt"', s, flags=re.M)
open(p, "w", encoding="utf-8").write(s)
print([l for l in s.splitlines() if l.startswith(("HF_TOKEN", "CORPUS", "import os"))])
