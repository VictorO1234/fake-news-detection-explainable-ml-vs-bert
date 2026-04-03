# app.py — Fake News Detection (TF-IDF + Logistic Regression) vs DistilBERT + LIME
from lime.lime_text import LimeTextExplainer
from pathlib import Path
import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import nltk
from wordcloud import WordCloud, STOPWORDS
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import time

# ---------------- Helpers ----------------
def probs_table(prob_real, prob_fake, labels=("REAL", "FAKE")):
    """Small, clean probability table."""
    return pd.DataFrame({"Class": [labels[0], labels[1]], "Probability": [prob_real, prob_fake]})


def format_label_chip(label: str):
    """Visual chip for label."""
    return "✅ REAL" if str(label).upper() == "REAL" else "⚠️ FAKE"


# ---------------- Page setup ----------------
st.set_page_config(page_title="Fake News Detection", page_icon="📰", layout="centered")

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

# ---------------- Paths ----------------
BASE = Path(__file__).parent
DATA_COMBINED = BASE / "data" / "fake_news.csv"
DATA_FAKE = BASE / "data" / "Fake.csv"
DATA_TRUE = BASE / "data" / "True.csv"
MODEL_PATH = BASE / "models" / "fake_news_model.pkl"
VECT_PATH = BASE / "models" / "vectorizer.pkl"
METRICS_PATH = BASE / "models" / "metrics.json"

# ---------------- DistilBERT local model ----------------
DISTILBERT_LOCAL_DIR = BASE / "models" / "best"

@st.cache_resource
def load_distilbert():
    """Load DistilBERT model + tokenizer from local folder."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = DISTILBERT_LOCAL_DIR.resolve()

    if not model_path.exists():
        st.error(f"❌ DistilBERT model folder not found: {model_path}")
        return None, None, device, ["FAKE", "REAL"]

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(str(model_path), local_files_only=True)
        model.to(device)
        model.eval()

        # Try to read label order from config
        id2label = getattr(model.config, "id2label", None)
        if id2label:
            # keys might be ints or strings; normalize sort
            keys = sorted(id2label.keys(), key=lambda k: int(k))
            labels = [id2label[k] for k in keys]
        else:
            labels = ["FAKE", "REAL"]

        return tokenizer, model, device, labels

    except Exception as e:
        st.error(f"⚠️ Error loading DistilBERT model: {e}")
        return None, None, device, ["FAKE", "REAL"]


# Load DistilBERT once and reuse globally
tokenizer_bert, model_bert, device_bert, labels_bert = load_distilbert()

# LIME explainer must match the probability column order returned by distilbert_predict_proba
explainer_distilbert = LimeTextExplainer(class_names=labels_bert)


def distilbert_predict_proba(texts):
    """
    Wrapper so LIME can call DistilBERT for a batch of texts.
    Returns: np.array shape (n_samples, n_classes) aligned to labels_bert
    """
    if tokenizer_bert is None or model_bert is None:
        return np.zeros((len(texts), 2), dtype=float)

    enc = tokenizer_bert(
        list(texts),
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors="pt",
    )
    enc = {k: v.to(device_bert) for k, v in enc.items()}

    with torch.no_grad():
        logits = model_bert(**enc).logits
        probs = torch.nn.functional.softmax(logits, dim=-1)

    return probs.detach().cpu().numpy()


TEMPERATURE = 2.5  # higher => less "100%" looking

def predict_distilbert(text: str):
    """Single-text prediction for DistilBERT with temperature-scaled probabilities."""
    if tokenizer_bert is None or model_bert is None:
        return "Model not loaded", 0.0, 0.0, 0.0

    enc = tokenizer_bert(
        text or "",
        truncation=True,
        padding="max_length",
        max_length=256,
        return_tensors="pt",
    )
    enc = {k: v.to(device_bert) for k, v in enc.items()}

    with torch.no_grad():
        logits = model_bert(**enc).logits  # [1, num_labels]
        logits = logits / TEMPERATURE
        probs = torch.nn.functional.softmax(logits, dim=-1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    pred_label = labels_bert[pred_idx]

    prob_map = {labels_bert[i]: float(probs[i]) for i in range(len(labels_bert))}
    prob_real = prob_map.get("REAL", 0.0)
    prob_fake = prob_map.get("FAKE", 0.0)
    conf = float(max(prob_real, prob_fake))

    return pred_label, conf, prob_real, prob_fake


# ---------------- TF-IDF model ----------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    vect = joblib.load(VECT_PATH)
    return model, vect

model, vectorizer = load_artifacts()

# ---------------- Dataset loading ----------------
@st.cache_data(show_spinner=True)
def load_dataset():
    if DATA_COMBINED.exists():
        df = pd.read_csv(DATA_COMBINED)
    elif DATA_FAKE.exists() and DATA_TRUE.exists():
        df_fake = pd.read_csv(DATA_FAKE).assign(label="FAKE")
        df_true = pd.read_csv(DATA_TRUE).assign(label="REAL")

        def ensure_text(df_):
            if "text" not in df_.columns:
                for cand in ["title", "content", "article", "body"]:
                    if cand in df_.columns:
                        df_ = df_.rename(columns={cand: "text"})
                        break
            return df_

        df_fake = ensure_text(df_fake)
        df_true = ensure_text(df_true)

        # normalize column names before selecting
        df_fake.columns = [c.strip().lower() for c in df_fake.columns]
        df_true.columns = [c.strip().lower() for c in df_true.columns]

        df = pd.concat(
            [df_fake[["text", "label"]], df_true[["text", "label"]]],
            ignore_index=True
        )
    else:
        return None

    # normalize columns
    df.columns = [c.strip().lower() for c in df.columns]

    if "text" not in df.columns:
        candidates = [c for c in df.columns if c not in {"label", "labels", "class", "target"}]
        if candidates:
            df = df.rename(columns={candidates[0]: "text"})
    if "label" not in df.columns:
        for cand in ["labels", "class", "target"]:
            if cand in df.columns:
                df = df.rename(columns={cand: "label"})
                break

    keep = [c for c in ["text", "label"] if c in df.columns]
    return df[keep].dropna().reset_index(drop=True)

df = load_dataset()

# ---------------- Linear model explanation ----------------
def explain_text_linear(text, model, vectorizer, top_k=10):
    """
    Token contributions = tfidf_value * coef(token).
    NOTE: direction depends on model.classes_ ordering.
    """
    X = vectorizer.transform([text])
    if not hasattr(model, "coef_"):
        return {"error": "Model has no coef_. Use a linear model."}

    coefs = model.coef_.ravel()
    X_csr = X.tocsr()
    indices = X_csr.indices
    data = X_csr.data

    feat_names = vectorizer.get_feature_names_out()
    tokens = feat_names[indices]
    contribs = data * coefs[indices]

    contrib_df = (
        pd.DataFrame({"token": tokens, "contribution": contribs})
        .sort_values("contribution", ascending=False)
        .reset_index(drop=True)
    )

    prob = float(model.predict_proba(X)[0].max())

    # Determine which class positive weights push toward
    # In scikit binary LR: positive coef => classes_[1]
    pos_class = str(model.classes_[1]) if hasattr(model, "classes_") and len(model.classes_) > 1 else "CLASS_1"
    neg_class = str(model.classes_[0]) if hasattr(model, "classes_") and len(model.classes_) > 0 else "CLASS_0"

    return {
        "top_pos": contrib_df.head(top_k),
        "top_neg": contrib_df.tail(top_k).iloc[::-1].reset_index(drop=True),
        "prob": prob,
        "pos_class": pos_class,
        "neg_class": neg_class,
    }


def get_global_feature_importance(model, vectorizer, top_k=20):
    """Return top-k tokens pushing towards each class based on LR coefficients."""
    if not hasattr(model, "coef_") or not hasattr(model, "classes_"):
        return None, None, None, None

    coefs = model.coef_.ravel()
    feat_names = vectorizer.get_feature_names_out()
    wdf = pd.DataFrame({"token": feat_names, "weight": coefs})

    # Positive weights push towards classes_[1], negative towards classes_[0]
    df_pos = wdf.sort_values("weight", ascending=False).head(top_k)
    df_neg = wdf.sort_values("weight", ascending=True).head(top_k)

    pos_class = str(model.classes_[1])
    neg_class = str(model.classes_[0])
    return df_pos, df_neg, pos_class, neg_class


# ---------------- Streamlit UI ----------------
st.title("📰 Fake News Detection App")
st.write("Compare a **linear model (TF-IDF + Logistic Regression)** with a **contextual DistilBERT transformer**.")

with st.sidebar:
    st.header("⚙️ Model Settings")
    model_choice = st.radio(
        "Select model to explain:",
        ["Logistic Regression (TF-IDF)", "DistilBERT (Transformer)"],
        index=0
    )

# Metrics (optional)
if METRICS_PATH.exists():
    st.caption("📈 Model metrics")
    try:
        st.json(json.loads(METRICS_PATH.read_text(encoding="utf-8")))
    except Exception:
        pass

user_input = st.text_area("Enter news article text:", height=180)

# ---------------- Side-by-side model comparison ----------------
st.subheader("Side-by-side model comparison")
predict_clicked = st.button("Predict", type="primary", key="predict_btn")

if predict_clicked:
    if not user_input.strip():
        st.warning("Please enter some text before predicting.")
    else:
        col_lr, col_bert = st.columns(2)

        # --- Logistic Regression ---
        with col_lr:
            start_lr = time.time()

            X = vectorizer.transform([user_input])
            probs_lr = model.predict_proba(X)[0]
            classes_lr = list(model.classes_)
            prob_map_lr = dict(zip(classes_lr, probs_lr))

            prob_real_lr = float(prob_map_lr.get("REAL", 0.0))
            prob_fake_lr = float(prob_map_lr.get("FAKE", 0.0))

            pred_lr = "REAL" if prob_real_lr >= prob_fake_lr else "FAKE"
            conf_lr = max(prob_real_lr, prob_fake_lr)
            elapsed_lr = (time.time() - start_lr) * 1000

            st.markdown("### Logistic Regression (TF-IDF)")
            m1, m2, m3 = st.columns(3)
            m1.metric("Prediction", format_label_chip(pred_lr))
            m2.metric("Confidence", f"{conf_lr:.2%}")
            m3.metric("Time (ms)", f"{elapsed_lr:.1f}")

            st.dataframe(probs_table(prob_real_lr, prob_fake_lr), hide_index=True)
            st.caption("⚠️ Confidence = max class probability (not overall accuracy).")

        # --- DistilBERT ---
        with col_bert:
            start_bert = time.time()
            label_bert, conf_bert, prob_real_bert, prob_fake_bert = predict_distilbert(user_input)
            elapsed_bert = (time.time() - start_bert) * 1000

            st.markdown("### DistilBERT (Transformer)")
            m1, m2, m3 = st.columns(3)
            m1.metric("Prediction", format_label_chip(label_bert))
            m2.metric("Confidence", f"{conf_bert:.2%}")
            m3.metric("Time (ms)", f"{elapsed_bert:.1f}")

            st.dataframe(probs_table(prob_real_bert, prob_fake_bert), hide_index=True)
            st.caption("⚠️ Confidence = max class probability (not overall accuracy).")


# ---------------- Explanations ----------------
# Logistic Regression explanation
if model_choice.startswith("Logistic") and st.button("Explain prediction", type="secondary", key="explain_lr"):
    if not user_input.strip():
        st.info("Enter text first.")
    else:
        exp = explain_text_linear(user_input, model, vectorizer, top_k=10)
        if "error" in exp:
            st.warning(exp["error"])
        else:
            # Map headings to correct class direction
            pos_class = exp.get("pos_class", "CLASS_1")
            neg_class = exp.get("neg_class", "CLASS_0")

            col1, col2 = st.columns(2)
            with col1:
                st.subheader(f"Top words → {pos_class.upper()}")
                st.dataframe(exp["top_pos"])
            with col2:
                st.subheader(f"Top words → {neg_class.upper()}")
                st.dataframe(exp["top_neg"])

# DistilBERT explanation (LIME)
if model_choice.startswith("DistilBERT") and st.button("Explain prediction", type="secondary", key="explain_bert"):
    if not user_input.strip():
        st.info("Enter text first.")
    elif tokenizer_bert is None or model_bert is None:
        st.warning("DistilBERT model could not be loaded for explanation.")
    else:
        with st.spinner("Generating LIME explanation for DistilBERT..."):
            exp = explainer_distilbert.explain_instance(
                user_input,
                distilbert_predict_proba,
                num_features=10,
                num_samples=500
            )
        st.subheader("LIME explanation (DistilBERT)")
        fig = exp.as_pyplot_figure()
        st.pyplot(fig)


# ---------------- Dataset display ----------------
st.subheader("🧾 Dataset examples")

if df is None:
    st.info("Dataset not found — add fake_news.csv or Fake.csv + True.csv to /data/")
else:
    lab = df["label"].astype(str).str.upper()
    ex_n = st.slider("How many examples per class?", 1, 10, 3, key="ex_per_class")

    t1, t2 = st.tabs(["FAKE", "REAL"])

    with t1:
        m = lab.eq("FAKE")
        if m.any():
            st.dataframe(df[m].sample(min(ex_n, int(m.sum())), random_state=42))
        else:
            st.info("No FAKE rows found.")

    with t2:
        m = lab.eq("REAL")
        if m.any():
            st.dataframe(df[m].sample(min(ex_n, int(m.sum())), random_state=42))
        else:
            st.info("No REAL rows found.")


# ---------------- Global feature importance (Logistic Regression) ----------------
st.subheader("📊 Global feature importance (Logistic Regression)")
df_pos, df_neg, pos_class, neg_class = get_global_feature_importance(model, vectorizer, top_k=20)

if df_pos is None:
    st.info("Global feature importance is only available for linear models with coefficients.")
else:
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.caption(f"Top words → {pos_class.upper()}")
        st.dataframe(df_pos.reset_index(drop=True))
    with col_g2:
        st.caption(f"Top words → {neg_class.upper()}")
        st.dataframe(df_neg.reset_index(drop=True))


# ---------------- Sidebar Insights ----------------
with st.sidebar:
    st.header("📊 Dataset Insights")
    if df is not None and "label" in df.columns:
        counts = df["label"].astype(str).str.upper().value_counts().rename_axis("label").to_frame("count")
        st.bar_chart(counts)
        st.write(f"Total articles: {len(df)}")

        st.write("### Wordclouds")
        fake_texts = df[df["label"].astype(str).str.upper() == "FAKE"]["text"].dropna()
        real_texts = df[df["label"].astype(str).str.upper() == "REAL"]["text"].dropna()

        @st.cache_data
        def make_wc_image(texts: pd.Series):
            if texts is None or texts.empty:
                return None
            wc = WordCloud(
                width=800,
                height=400,
                background_color="white",
                stopwords=STOPWORDS
            ).generate(" ".join(map(str, texts.tolist())))
            return wc.to_array()

        c1, c2 = st.columns(2)
        with c1:
            st.caption("Fake news wordcloud")
            img = make_wc_image(fake_texts)
            if img is not None:
                st.image(img, width="stretch")
        with c2:
            st.caption("Real news wordcloud")
            img = make_wc_image(real_texts)
            if img is not None:
                st.image(img, width="stretch")
    else:
        st.info("No dataset loaded.")
