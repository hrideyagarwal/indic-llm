import re
p = "3_training/continued_pretraining.py"
s = open(p, encoding="utf-8").read()
s, n = re.subn(r'^MAX_STEPS = \d+', 'MAX_STEPS = 20', s, flags=re.M)
open(p, "w", encoding="utf-8").write(s)
print("MAX_STEPS lines set:", n)
for key in ("MAX_STEPS =", "USE_BF16 =", "optim=", "HF_TOKEN ="):
    print([l.strip() for l in s.splitlines() if key in l][:1])
