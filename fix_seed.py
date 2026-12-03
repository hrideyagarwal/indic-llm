p = "3_training/prepare_cpt_corpus.py"
s = open(p, encoding="utf-8").read()
old = "eng_lines = random.sample(eng_lines, target_english_count)"
if "random.seed(42)\n    " + old not in s:
    s = s.replace(old, "random.seed(42)\n    " + old, 1)
open(p, "w", encoding="utf-8").write(s)
print("seed set before sampling:", ("random.seed(42)\n    " + old) in s)
