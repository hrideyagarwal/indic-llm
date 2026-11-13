import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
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


def reply(message, history):
    prompt = f"<|user|>\n{message.strip()}\n<|assistant|>\n"
    ids = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**ids, max_new_tokens=300, do_sample=False,
                             repetition_penalty=1.1, pad_token_id=tok.eos_token_id)
    return tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


demo = gr.ChatInterface(
    fn=reply,
    title="Indic LLM: Hindi assistant",
    description="LLaMA-3 8B with a Hindi-expanded tokenizer, continued pre-training and instruction tuning. "
                "Each message is answered on its own; earlier messages are not remembered.",
    examples=["भारत की राजधानी क्या है?", "स्वस्थ रहने के तीन उपाय बताइए।",
              "इस वाक्य का हिंदी में अनुवाद कीजिए: The weather is very pleasant today."],
)
demo.launch(inbrowser=True)
