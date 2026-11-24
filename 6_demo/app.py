import json, re, threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from urllib.parse import quote
from urllib.request import urlopen

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer
from peft import PeftModel

BASE = "../2_embedding_alignment/aligned_llama3_hindi"
TOK = "../1_tokenizer/modified_tokenizer"
SFT = "../5_sft/sft_output"

print("Loading the model (1-2 minutes)...")
tok = AutoTokenizer.from_pretrained(TOK)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={"": 0})
model = PeftModel.from_pretrained(model, SFT)
model.eval()


def stream_answer(prompt):
    """Yields the answer piece by piece as the model writes it."""
    ids = tok(prompt, return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(**ids, streamer=streamer, max_new_tokens=300, do_sample=False,
                  repetition_penalty=1.1, pad_token_id=tok.eos_token_id)
    threading.Thread(target=lambda: model.generate(**kwargs), daemon=True).start()
    for piece in streamer:
        yield piece


DEVANAGARI = re.compile(r"[\u0900-\u097F]")
LATIN_WORD = re.compile(r"[A-Za-z]+")


@lru_cache(maxsize=4096)
def roman_word_to_hindi(word):
    """One Roman-letter word -> Devanagari, using Google Input Tools (needs internet). None if it fails."""
    url = ("https://inputtools.google.com/request?itc=hi-t-i0-und&num=1&cp=0&cs=1&ie=utf-8&oe=utf-8&text="
           + quote(word))
    try:
        data = json.load(urlopen(url, timeout=4))
        return data[1][0][1][0]
    except Exception:
        return None


def roman_to_hindi(text):
    """Returns (converted text, True if at least one word was converted)."""
    words = sorted(set(LATIN_WORD.findall(text)))
    if not words:
        return text, False
    with ThreadPoolExecutor(max_workers=8) as pool:
        table = dict(zip(words, pool.map(lambda w: roman_word_to_hindi(w.lower()), words)))
    if not any(table.values()):
        return text, False
    return LATIN_WORD.sub(lambda m: table.get(m.group(0)) or m.group(0), text), True


def reply(message, history, roman_mode):
    message = message.strip()
    note = ""
    if roman_mode and not DEVANAGARI.search(message):
        converted, ok = roman_to_hindi(message)
        if ok:
            note = f"<span class='heard'>आपका संदेश: {converted}</span>\n\n"
            message = converted
        else:
            note = "<span class='heard'>Could not convert to Devanagari (no internet?), so the message was sent as typed.</span>\n\n"
    answer = ""
    yield note + "…"
    for piece in stream_answer(f"<|user|>\n{message}\n<|assistant|>\n"):
        answer += piece
        yield note + answer.strip()


CSS = """
.gradio-container { max-width: 980px !important; margin: 0 auto !important; }
#hero { padding: 28px 4px 6px; }
#hero .mark { font-size: 44px; font-weight: 700; line-height: 1.1; letter-spacing: -0.5px; }
#hero .mark span { color: var(--color-accent); }
#hero .sub { font-size: 16px; opacity: 0.75; margin-top: 8px; }
#facts { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 14px 0 6px; }
#facts .fact { border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 14px 16px;
               background: var(--background-fill-secondary); }
#facts .num { font-size: 26px; font-weight: 700; color: var(--color-accent); line-height: 1.1; }
#facts .lab { font-size: 13px; opacity: 0.8; margin-top: 4px; }
.heard { font-size: 13px; opacity: 0.7; }
#try { font-size: 13px; opacity: 0.7; margin: 10px 2px 0; }
#chips { gap: 8px; flex-wrap: wrap; }
#chips .chip { flex: 0 1 auto !important; min-width: 0 !important; width: auto !important; border-radius: 999px !important;
               font-weight: 500 !important; padding: 6px 14px !important; }
#roman, #roman > * { border: none !important; background: var(--background-fill-primary) !important; box-shadow: none !important; }
#note { font-size: 12.5px; opacity: 0.65; text-align: center; margin-top: 4px; }
footer { display: none !important; }
@media (max-width: 640px) { #facts { grid-template-columns: 1fr; } #hero .mark { font-size: 34px; } }
"""

HERO = """
<div id="hero">
  <div class="mark">इंडिक <span>LLM</span></div>
  <div class="sub">A Hindi assistant built on LLaMA-3 8B, adapted to the Devanagari script.</div>
</div>
<div id="facts">
  <div class="fact"><div class="num">13%</div><div class="lab">fewer tokens for Hindi text than the original LLaMA-3</div></div>
  <div class="fact"><div class="num">4.5%</div><div class="lab">better prediction of unseen Hindi text, with no loss in English</div></div>
  <div class="fact"><div class="num">1 GPU</div><div class="lab">tokenizer, pre-training and instruction tuning on a single 24 GB card</div></div>
</div>
"""

theme = gr.themes.Soft(
    primary_hue="teal", neutral_hue="stone", radius_size="lg",
    font=[gr.themes.GoogleFont("Noto Sans Devanagari"), "Nirmala UI", "system-ui", "sans-serif"],
)

EXAMPLES = [("bharat ki rajdhani kya hai?", True),
            ("swasth rehne ke teen upay bataiye", True),
            ("भारत में मानसून कब आता है?", True),
            ("Translate into Hindi: The weather is very pleasant today.", False)]

with gr.Blocks(title="Indic LLM") as demo:
    gr.HTML(HERO)
    roman = gr.Checkbox(value=True, render=False, elem_id="roman",
                        label="Roman typing: write Hindi in English letters, for example \"aap kaise hain\"",
                        info="Untick this to send English text exactly as typed.")
    box = gr.Textbox(placeholder="bharat ki rajdhani kya hai?   /   भारत की राजधानी क्या है?",
                     show_label=False, submit_btn=True, stop_btn=True, scale=7, render=False)
    gr.ChatInterface(
        fn=reply,
        additional_inputs=[roman],
        additional_inputs_accordion=gr.Accordion("Typing options", open=True, render=False),
        chatbot=gr.Chatbot(height=420, show_label=False,
                           placeholder="<div style='text-align:center'><b>नमस्ते!</b> हिंदी में कुछ भी पूछिए।<br>"
                                       "Ask anything, in Devanagari or in Roman letters.</div>"),
        textbox=box,
    )
    gr.HTML("<div id='try'>Try one of these</div>")
    with gr.Row(elem_id="chips"):
        for text, flag in EXAMPLES:
            gr.Button(text, size="sm", elem_classes="chip").click(
                lambda t=text, f=flag: (t, f), outputs=[box, roman])
    gr.HTML("<div id='note'>Research demo. Each message is answered on its own, and the model can state wrong facts. "
            "Roman typing is converted by an outside service (Google Input Tools), not by the model.</div>")

try:
    demo.launch(inbrowser=True, theme=theme, css=CSS)      # Gradio 6
except TypeError:
    demo.launch(inbrowser=True)                            # older Gradio: default look
