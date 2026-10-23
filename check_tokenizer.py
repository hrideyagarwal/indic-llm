import os
from transformers import AutoTokenizer
orig = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B", token=os.environ["HF_TOKEN"])
new = AutoTokenizer.from_pretrained("1_tokenizer/modified_tokenizer")
print("Original vocab:", len(orig), "| New vocab:", len(new), "| Added:", len(new) - len(orig))
tests = [
    "भारत सरकार ने नई शिक्षा नीति लागू की है।",
    "किसानों को उचित मूल्य मिलना चाहिए।",
    "स्वास्थ्य सेवाओं में सुधार की आवश्यकता है।",
    "डिजिटल भारत अभियान तेजी से आगे बढ़ रहा है।",
    "न्यायपालिका स्वतंत्र और निष्पक्ष होनी चाहिए।",
]
tb = ta = 0
for i, s in enumerate(tests, 1):
    w = len(s.split())
    b = round(len(orig.encode(s, add_special_tokens=False)) / w, 2)
    a = round(len(new.encode(s, add_special_tokens=False)) / w, 2)
    tb += b; ta += a
    print(f"S{i}: before {b}  after {a}  reduction {round((b - a) / b * 100, 1)}%")
print(f"MEAN: before {round(tb / 5, 2)}  after {round(ta / 5, 2)}  reduction {round((tb - ta) / tb * 100, 1)}%")
