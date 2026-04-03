import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- Paths (edit if needed) ----------------
PROJECT_DIR = Path(__file__).resolve().parent

DATA_PATH = PROJECT_DIR / "data" / "fake_news.csv"
MODEL_PATH = PROJECT_DIR / "models" / "fake_news_model.pkl"
VECT_PATH  = PROJECT_DIR / "models" / "vectorizer.pkl"
DISTIL_DIR = PROJECT_DIR / "models" / "best"  # your saved DistilBERT folder

# ---------------- Load dataset ----------------
df = pd.read_csv(DATA_PATH)

# Expect columns: text, label
df = df.rename(columns={c: c.strip().lower() for c in df.columns})
if "text" not in df.columns or "label" not in df.columns:
    raise ValueError(f"Dataset must contain 'text' and 'label'. Found: {df.columns.tolist()}")

df["text"] = df["text"].astype(str).fillna("")
df["label"] = df["label"].astype(str).str.upper().str.strip()
df = df[df["label"].isin(["REAL", "FAKE"])].reset_index(drop=True)

# Encode labels: REAL=0, FAKE=1
label2id = {"REAL": 0, "FAKE": 1}
y = df["label"].map(label2id).astype(int).values
X = df["text"].values

# Same split as training (80/20) with reproducibility
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n==============================")
print("DATASET SUMMARY")
print("==============================")
print("Total rows:", len(df))
print("Train rows:", len(X_train), "Test rows:", len(X_test))
print("Test REAL:", int((y_test == 0).sum()), "Test FAKE:", int((y_test == 1).sum()))

# ---------------- Logistic Regression evaluation ----------------
print("\n==============================")
print("LOGISTIC REGRESSION (TF-IDF) — TEST SET")
print("==============================")

lr_model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECT_PATH)

X_test_vec = vectorizer.transform(X_test)
y_pred_lr = lr_model.predict(X_test_vec)

# If LR outputs strings ("REAL"/"FAKE"), convert to ints to match y_test
if isinstance(y_pred_lr[0], str):
    y_pred_lr = np.array([label2id[s.upper().strip()] for s in y_pred_lr])

print(classification_report(
    y_test, y_pred_lr,
    labels=[0, 1],
    target_names=["REAL", "FAKE"],
    digits=4
))

# Confusion matrix for LR
cm_lr = confusion_matrix(y_test, y_pred_lr, labels=[0, 1])

plt.figure(figsize=(4, 3))
sns.heatmap(
    cm_lr,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["REAL", "FAKE"],
    yticklabels=["REAL", "FAKE"]
)
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.title("Logistic Regression Confusion Matrix (ISOT Test Set)")
plt.tight_layout()
plt.show()

# ---------------- DistilBERT evaluation (if available) ----------------
print("\n==============================")
print("DISTILBERT — TEST SET")
print("==============================")

if not DISTIL_DIR.exists():
    print(f"DistilBERT directory not found at: {DISTIL_DIR}")
    print("Skipping DistilBERT evaluation.")
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(DISTIL_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(DISTIL_DIR, local_files_only=True)
    model.to(device)
    model.eval()

    batch_size = 16
    all_preds = []

    with torch.no_grad():
        for i in range(0, len(X_test), batch_size):
            if i % 640 == 0:
                print(f"Processed {i}/{len(X_test)} test samples...")

            batch_texts = list(X_test[i:i + batch_size])
            enc = tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=256,
                return_tensors="pt"
            )
            enc = {k: v.to(device) for k, v in enc.items()}

            logits = model(**enc).logits
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.append(preds)

    y_pred_bert = np.concatenate(all_preds)

    print(classification_report(
        y_test, y_pred_bert,
        labels=[0, 1],
        target_names=["REAL", "FAKE"],
        digits=4
    ))

    # Confusion matrix for DistilBERT
    cm_bert = confusion_matrix(y_test, y_pred_bert, labels=[0, 1])

    plt.figure(figsize=(4, 3))
    sns.heatmap(
        cm_bert,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=["REAL", "FAKE"],
        yticklabels=["REAL", "FAKE"]
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("DistilBERT Confusion Matrix (ISOT Test Set)")
    plt.tight_layout()
    plt.show()

print("\nDone.")
