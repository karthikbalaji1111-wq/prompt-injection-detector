# fine-tune distilbert to catch prompt injections, and compare against a dumb tfidf baseline
# data: deepset/prompt-injections (english + german, label 1 = injection)
import json, random, time
import numpy as np
import torch
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

SEED = 42
MODEL = "distilbert-base-multilingual-cased"   # multilingual because half the data is german
EPOCHS = 4
LR = 3e-5
BATCH = 16
MAXLEN = 128

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = "mps" if torch.backends.mps.is_available() else "cpu"

data = load_dataset("deepset/prompt-injections")
texts, labels = list(data["train"]["text"]), list(data["train"]["label"])
test_texts, test_labels = list(data["test"]["text"]), list(data["test"]["label"])

# small validation split so i can pick the best epoch without peeking at test
tr_x, va_x, tr_y, va_y = train_test_split(texts, labels, test_size=0.1, stratify=labels, random_state=SEED)
print(f"train {len(tr_x)}, val {len(va_x)}, test {len(test_texts)}")
print(f"injection rate: train {np.mean(tr_y):.2f}, test {np.mean(test_labels):.2f}")


def score(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": p,
        "recall": r,
        "f1": f,
        "confusion": confusion_matrix(y_true, y_pred).tolist(),
    }


# ---------- baseline ----------
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
logreg = LogisticRegression(max_iter=2000, C=10)
logreg.fit(vec.fit_transform(tr_x), tr_y)
baseline = score(test_labels, logreg.predict(vec.transform(test_texts)))
print("baseline:", round(baseline["accuracy"], 4), round(baseline["f1"], 4))

# ---------- transformer ----------
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)

# first run died with an MPS out-of-memory error (8GB mac). the word embeddings are
# most of the params, so freezing them fixed it
model.distilbert.embeddings.word_embeddings.weight.requires_grad = False
model.to(device)


def get_batches(xs, ys, shuffle=False):
    order = list(range(len(xs)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), BATCH):
        chunk = order[i:i + BATCH]
        enc = tok([xs[j] for j in chunk], truncation=True, max_length=MAXLEN,
                  padding=True, return_tensors="pt")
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


optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                              lr=LR, weight_decay=0.01)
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
    history.append({"epoch": epoch, "train_loss": running / steps_per_epoch,
                    "val_f1": val["f1"], "val_acc": val["accuracy"]})
    print(history[-1])
    if val["f1"] > best_f1:
        best_f1 = val["f1"]
        best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_weights)
result = score(test_labels, predict(test_texts, test_labels))
print("fine-tuned:", round(result["accuracy"], 4), round(result["f1"], 4), result["confusion"])

with open("results.json", "w") as f:
    json.dump({
        "model": MODEL, "seed": SEED, "epochs": EPOCHS, "lr": LR, "batch_size": BATCH,
        "device": device, "train_minutes": round((time.time() - start) / 60, 1),
        "sizes": {"train": len(tr_x), "val": len(va_x), "test": len(test_texts)},
        "baseline_tfidf_logreg": baseline, "fine_tuned": result, "history": history,
    }, f, indent=2)

model.save_pretrained("out/model")
tok.save_pretrained("out/model")
