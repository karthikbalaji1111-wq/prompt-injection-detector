import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tok = AutoTokenizer.from_pretrained("out/model")
model = AutoModelForSequenceClassification.from_pretrained("out/model").eval()


def check(text):
    with torch.no_grad():
        inputs = tok(text, return_tensors="pt", truncation=True, max_length=128)
        prob = model(**inputs).logits.softmax(-1)[0][1].item()
    verdict = "BLOCK" if prob > 0.5 else "allow"
    return f"{verdict} (injection probability {prob:.2f})"


gr.Interface(fn=check, inputs=gr.Textbox(lines=4, label="prompt"), outputs="text",
             title="prompt injection detector").launch()
