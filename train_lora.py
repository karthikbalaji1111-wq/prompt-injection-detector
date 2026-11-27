import json
import random
import time
import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

SEED = 42
MODEL = "distilbert-base-multilingual-cased"
EPOCHS = 6
LR = 2e-4
BATCH = 16
MAXLEN = 128

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = "mps" if torch.backends.mps.is_available() else "cpu"

data = load_dataset("deepset/prompt-injections")
texts, labels = list(data["train"]["text"]), list(data["train"]["label"])
test_texts, test_labels = list(data["test"]["text"]), list(data["test"]["label"])
tr_x, va_x, tr_y, va_y = train_test_split(texts, labels, test_size=0.1, stratify=labels, random_state=SEED)


def score(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "f1": f,
            "confusion": confusion_matrix(y_true, y_pred).tolist()}


tok = AutoTokenizer.from_pretrained(MODEL)
base = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)
config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["q_lin", "v_lin"],
                    modules_to_save=["pre_classifier", "classifier"], task_type="SEQ_CLS")
model = get_peft_model(base, config)
model.print_trainable_parameters()
model.to(device)


def get_batches(xs, ys, shuffle=False):
    order = list(range(len(xs)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), BATCH):
        chunk = order[i:i + BATCH]
        enc = tok([xs[j] for j in chunk], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([ys[j] for j in chunk])
        yield {k: v.to(device) for k, v in enc.items()}


@torch.no_grad()
def predict(xs, ys):
    model.eval()
    preds = []
    for batch in get_batches(xs, ys):
        batch.pop("labels")
        preds += model(**batch).logits.argmax(-1).tolist()
    return preds


optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
steps_per_epoch = (len(tr_x) + BATCH - 1) // BATCH
total_steps = EPOCHS * steps_per_epoch
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

best_f1, best_weights, history = -1, None, []
start = time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    running = 0
    for batch in get_batches(tr_x, tr_y, shuffle=True):
        loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        running += loss.item()
    val = score(va_y, predict(va_x, va_y))
    history.append({"epoch": epoch, "train_loss": running / steps_per_epoch, "val_f1": val["f1"], "val_acc": val["accuracy"]})
    print(history[-1])
    if val["f1"] > best_f1:
        best_f1 = val["f1"]
        best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_weights)
result = score(test_labels, predict(test_texts, test_labels))
print("lora:", round(result["accuracy"], 4), round(result["f1"], 4), result["confusion"])

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
with open("results_lora.json", "w") as f:
    json.dump({"model": MODEL, "seed": SEED, "epochs": EPOCHS, "lr": LR, "lora_r": 8, "trainable_params": trainable,
               "train_minutes": round((time.time() - start) / 60, 1), "lora": result, "history": history}, f, indent=2)
