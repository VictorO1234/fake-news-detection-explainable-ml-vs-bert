from pathlib import Path
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ---------------- Paths ----------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "fake_news.csv"
DISTIL_DIR = PROJECT_DIR / "models" / "best"   # folder copied from Colab

# ---------------- Load dataset ----------------
df = pd.read_csv(DATA_PATH)

df = df.rename(columns={c: c.strip().lower() for c in df.columns})
if "text" not in df.columns or "label" not in df.columns:
    raise ValueError(f"Dataset must contain 'text' and 'label'. Found: {df.columns.tolist()}")

df["text"] = df["text"].astype(str).fillna("")
df["label"] = df["label"].astype(str).str.upper().str.strip()
df = df[df["label"].isin(["REAL", "FAKE"])].reset_index(drop=True)

# IMPORTANT: match the label encoding you used in your LR evaluation
label2id = {"REAL": 0, "FAKE": 1}

y = df["label"].map(label2id).astype(int).values
X = df["text"].values

# Same 80/20 split and seed as dissertation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n==============================")
print("DATASET SUMMARY")
print("==============================")
print("Total rows:", len(df))
print("Train rows:", len(X_train), "Test rows:", len(X_test))
print("Test REAL:", int((y_test == 0).sum()), "Test FAKE:", int((y_test == 1).sum()))

# ---------------- Load DistilBERT ----------------
if not DISTIL_DIR.exists():
    raise FileNotFoundError(f"DistilBERT folder not found: {DISTIL_DIR}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(DISTIL_DIR, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(DISTIL_DIR, local_files_only=True)
model.to(device)
model.eval()
print("\nLoaded DistilBERT + tokenizer from:", DISTIL_DIR)
print("Running on device:", device)

# ---------------- Predict ----------------
batch_size = 64
all_preds = []

with torch.no_grad():
    for i in range(0, len(X_test), batch_size):
        if i % (batch_size * 20) == 0:  # prints every ~320 samples (if batch=16)
            print(f"Processed {i}/{len(X_test)} test samples...", flush=True)

        batch_texts = list(X_test[i:i+batch_size])
        enc = tokenizer(
            batch_texts,
            truncation=True,
            padding=True,
            max_length=256,
            return_tensors="pt"
        ).to(device)

        logits = model(**enc).logits
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.append(preds)

y_pred = np.concatenate(all_preds)

print("\n==============================")
print("DISTILBERT — TEST SET")
print("==============================")
print(classification_report(
    y_test,
    y_pred,
    target_names=["REAL", "FAKE"],
    digits=4
))

print("\nDone.")
