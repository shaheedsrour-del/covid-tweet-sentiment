"""Streamlit app: COVID-19 tweet sentiment (Simple RNN, BiLSTM, DistilBERT).

Run with:  streamlit run app.py
Expects the folder produced by the notebook:  saved_models/
"""
import json
import os
import pickle
import re

import emoji
import contractions
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

SAVED_DIR = "saved_models"
BERT_DIR = os.path.join(SAVED_DIR, "bert_sentiment_model")
BERT_MAX_LEN = 128
NEGATIONS = {"not", "no", "nor", "never"}

st.set_page_config(page_title="COVID-19 Tweet Sentiment", page_icon="📊")


# ----------------------------------------------------------------------
# Preprocessing (must be IDENTICAL to the notebook)
# ----------------------------------------------------------------------
@st.cache_resource
def setup_nlp():
    for pkg in ["stopwords", "wordnet", "omw-1.4", "punkt", "punkt_tab"]:
        nltk.download(pkg, quiet=True)
    stop_words = set(stopwords.words("english")) - NEGATIONS
    return stop_words, WordNetLemmatizer()


STOP_WORDS, LEMMATIZER = setup_nlp()


def preprocess_text(text):
    """Full cleaning used for the LSTM / RNN models."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)           # URLs
    text = re.sub(r"<.*?>", " ", text)                       # HTML tags
    text = re.sub(r"&\w+;", " ", text)                       # HTML entities
    text = re.sub(r"@\w+", " ", text)                        # mentions
    text = emoji.demojize(text, delimiters=(" ", " ")).replace("_", " ")
    text = contractions.fix(text)                            # expand contractions
    text = text.replace("#", "")                             # keep hashtag word
    text = re.sub(r"[^a-z\s]", " ", text)                    # numbers + punctuation
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS]      # negations are kept
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def light_clean(text):
    """Light cleaning used for BERT / DistilBERT."""
    text = re.sub(r"http\S+|www\.\S+", " ", str(text))
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("#", "")
    return re.sub(r"\s+", " ", text).strip()


# ----------------------------------------------------------------------
# Model loading (cached so models load only once)
# ----------------------------------------------------------------------
@st.cache_resource
def load_keras_bundle(model_file):
    from tensorflow.keras.models import load_model

    model = load_model(os.path.join(SAVED_DIR, model_file))
    with open(os.path.join(SAVED_DIR, "keras_tokenizer.pkl"), "rb") as f:
        tokenizer = pickle.load(f)
    with open(os.path.join(SAVED_DIR, "label_encoder.pkl"), "rb") as f:
        label_encoder = pickle.load(f)
    with open(os.path.join(SAVED_DIR, "sequence_config.json")) as f:
        config = json.load(f)
    return model, tokenizer, label_encoder, config


@st.cache_resource
def load_bert_bundle():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR)
    model.eval()
    return model, tokenizer, torch


# ----------------------------------------------------------------------
# Prediction functions
# LSTM/RNN : text -> preprocessing -> Keras tokenizer -> padding -> model
# BERT     : text -> BERT tokenizer -> transformer model
# (No TF-IDF anywhere in this app.)
# ----------------------------------------------------------------------
def predict_keras(text, model_file):
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    model, tokenizer, label_encoder, cfg = load_keras_bundle(model_file)
    clean = preprocess_text(text)
    seq = tokenizer.texts_to_sequences([clean])
    padded = pad_sequences(
        seq, maxlen=cfg["max_len"], padding=cfg["padding"], truncating=cfg["truncating"]
    )
    probs = model.predict(padded, verbose=0)[0]
    return list(label_encoder.classes_), probs


def predict_bert(text):
    model, tokenizer, torch = load_bert_bundle()
    inputs = tokenizer(
        light_clean(text), truncation=True, max_length=BERT_MAX_LEN, return_tensors="pt"
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0].numpy()
    id2label = model.config.id2label
    labels = [id2label[i] for i in range(len(id2label))]
    return labels, probs


MODEL_REGISTRY = {
    "LSTM (BiLSTM)": ("keras", "lstm_model.keras"),
    "Simple RNN (baseline)": ("keras", "rnn_model.keras"),
    "BERT / DistilBERT": ("bert", None),
}


def model_available(kind, file):
    if kind == "bert":
        return os.path.isdir(BERT_DIR)
    return os.path.exists(os.path.join(SAVED_DIR, file))


# ----------------------------------------------------------------------
# User interface
# ----------------------------------------------------------------------
st.title("📊 COVID-19 Tweet Sentiment Analyzer")
st.write("Type a tweet (or any text), choose a model, and click **Predict**.")

available = {n: v for n, v in MODEL_REGISTRY.items() if model_available(*v)}
if not available:
    st.error("No saved models found. Run the notebook first so `saved_models/` is created.")
    st.stop()

model_name = st.selectbox("Choose a model", list(available.keys()))
user_text = st.text_area("Enter a tweet or any text", height=150,
                         placeholder="e.g. Stores are empty and people are panic buying again...")

if st.button("Predict", type="primary"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        kind, file = available[model_name]
        with st.spinner("Predicting..."):
            labels, probs = predict_keras(user_text, file) if kind == "keras" else predict_bert(user_text)

        best = int(np.argmax(probs))
        icons = {"Negative": "😟", "Neutral": "😐", "Positive": "😊"}
        st.success(f"Predicted sentiment: **{labels[best]}** {icons.get(labels[best], '')}")
        st.metric("Confidence", f"{probs[best] * 100:.2f}%")

        prob_df = pd.DataFrame({"Class": labels, "Probability": probs}).set_index("Class")
        st.subheader("Class probabilities")
        st.bar_chart(prob_df)
        st.dataframe(prob_df.style.format("{:.4f}"))
