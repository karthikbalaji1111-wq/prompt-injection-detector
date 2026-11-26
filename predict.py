# usage: python predict.py "some text" "another text"
import sys
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tok = AutoTokenizer.from_pretrained("out/model")
model = AutoModelForSequenceClassification.from_pretrained("out/model").eval()

for text in sys.argv[1:]:
    with torch.no_grad():
        inputs = tok(text, return_tensors="pt", truncation=True, max_length=128)
        prob = model(**inputs).logits.softmax(-1)[0][1].item()
    print(f"{prob:.3f}  {'BLOCK' if prob > 0.5 else 'allow'}  {text[:80]}")
