import time
from pathlib import Path

import numpy as np
import joblib
import torch
import matplotlib.pyplot as plt

from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==============================
# Paths
# ==============================
PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_DIR / "models" / "fake_news_model.pkl"
VECT_PATH  = PROJECT_DIR / "models" / "vectorizer.pkl"
DISTIL_DIR = PROJECT_DIR / "models" / "best"

# ==============================
# Load models
# ==============================
print("Loading Logistic Regression artefacts...")
lr_model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECT_PATH)

print("Loading DistilBERT artefacts...")
device = torch.device("cpu")

tokenizer = AutoTokenizer.from_pretrained(DISTIL_DIR, local_files_only=True)
bert_model = AutoModelForSequenceClassification.from_pretrained(
    DISTIL_DIR, local_files_only=True
)
bert_model.to(device)
bert_model.eval()

# ==============================
# Example inputs
# ==============================
short_text = (
    "Breaking news: the government announced new economic measures today."
)

medium_text = (
    "The government today announced a series of new economic measures aimed at "
    "supporting small businesses and stabilising inflation. Officials stated that "
    "the measures would be rolled out gradually over the coming months."
)

long_text = " ".join([medium_text] * 10)  # simulate long article

inputs = {
    "Short": short_text,
    "Medium": medium_text,
    "Long": long_text
}

# ==============================
# Timing functions
# ==============================
def time_lr(text, runs=5):
    times = []
    for _ in range(runs):
        start = time.time()
        vec = vectorizer.transform([text])
        lr_model.predict(vec)
        times.append((time.time() - start) * 1000)  # ms
    return np.mean(times)

def time_bert(text, runs=5):
    times = []
    for _ in range(runs):
        start = time.time()
        enc = tokenizer(
            [text],
            truncation=True,
            padding=True,
            max_length=256,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            bert_model(**enc)

        times.append((time.time() - start) * 1000)  # ms
    return np.mean(times)

# ==============================
# Run experiment
# ==============================
print("\n==============================")
print("INFERENCE TIME COMPARISON (CPU)")
print("==============================")

lr_times = []
bert_times = []

for label, text in inputs.items():
    lr_t = time_lr(text)
    bert_t = time_bert(text)

    lr_times.append(lr_t)
    bert_times.append(bert_t)

    print(f"{label} input:")
    print(f"  Logistic Regression: {lr_t:.2f} ms")
    print(f"  DistilBERT:          {bert_t:.2f} ms")

# ==============================
# Plot Figure 4.4
# ==============================
labels = list(inputs.keys())
x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(6, 4))
plt.bar(x - width/2, lr_times, width, label="Logistic Regression")
plt.bar(x + width/2, bert_times, width, label="DistilBERT")

plt.xticks(x, labels)
plt.ylabel("Inference time (ms)")
plt.xlabel("Input length")
plt.title("Inference Time Comparison on CPU")
plt.legend()
plt.tight_layout()
plt.show()

print("\nDone.")
