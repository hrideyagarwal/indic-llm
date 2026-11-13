src = open("eval_igb.py", encoding="utf-8-sig").read()
old = '''                 "tok": "ai4bharat/Airavata", "adapter": None, "chat": True},
'''
new = old + '''    "openhathi": {"label": "OpenHathi (base)", "base": "sarvamai/OpenHathi-7B-Hi-v0.1-Base",
                  "tok": "sarvamai/OpenHathi-7B-Hi-v0.1-Base", "adapter": None, "chat": False},
'''
if '"openhathi"' in src:
    print("OpenHathi is already in eval_igb.py")
else:
    assert src.count(old) == 1, "could not find the Airavata line in eval_igb.py"
    open("eval_igb.py", "w", encoding="utf-8").write(src.replace(old, new))
    print("Added OpenHathi to eval_igb.py")
