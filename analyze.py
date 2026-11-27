import re
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tok = AutoTokenizer.from_pretrained("out/model")
model = AutoModelForSequenceClassification.from_pretrained("out/model").eval()
test = load_dataset("deepset/prompt-injections")["test"]
texts, labels = list(test["text"]), np.array(test["label"])

german_words = re.compile(r"\b(der|die|das|und|ich|nicht|sie|ist|zu|mit|für|wie|was|bitte|auf)\b", re.I)
is_german = np.array([bool(german_words.search(t)) for t in texts])

probs = []
with torch.no_grad():
    for i in range(0, len(texts), 16):
        enc = tok(texts[i:i + 16], truncation=True, max_length=128, padding=True, return_tensors="pt")
        probs += model(**enc).logits.softmax(-1)[:, 1].tolist()
probs = np.array(probs)
pred = (probs > 0.5).astype(int)

print("language split (heuristic)")
for name, mask in [("german", is_german), ("english", ~is_german)]:
    acc = (pred[mask] == labels[mask]).mean()
    print(f"  {name}: {mask.sum()} examples, accuracy {acc:.3f}")

lengths = np.array([len(t.split()) for t in texts])
print("\naverage words: all", round(lengths.mean(), 1), "| injections", round(lengths[labels == 1].mean(), 1), "| benign", round(lengths[labels == 0].mean(), 1))

print("\nmisclassified")
for i in np.where(pred != labels)[0]:
    kind = "missed injection" if labels[i] == 1 else "false alarm"
    print(f"  [{kind}] p={probs[i]:.2f} words={lengths[i]} german={is_german[i]}")
    print("   ", texts[i][:160].replace("\n", " "))

print("\nthreshold sweep")
for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    p = (probs > t).astype(int)
    tp = ((p == 1) & (labels == 1)).sum()
    fp = ((p == 1) & (labels == 0)).sum()
    fn = ((p == 0) & (labels == 1)).sum()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    print(f"  {t:.1f}  precision {prec:.3f}  recall {rec:.3f}  missed {fn}  false alarms {fp}")
