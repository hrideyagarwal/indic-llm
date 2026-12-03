import re
p = "1_tokenizer/build_tokenizer.py"
s = open(p, encoding="utf-8").read()
s, n = re.subn(r'^(\s*)new_tokens = sorted\(new_tokens.*$',
               r'\1new_tokens = sorted(new_tokens, key=lambda t: (-len(t), hindi_vocab[t]))  # longest first, then most frequent',
               s, flags=re.M)
s = s.replace("Adding top {min(500, len(new_tokens))} tokens", "Adding top {min(2000, len(new_tokens))} tokens")
open(p, "w", encoding="utf-8").write(s)
print("sort lines fixed:", n)
print([l.strip() for l in s.splitlines() if "new_tokens = sorted" in l])
