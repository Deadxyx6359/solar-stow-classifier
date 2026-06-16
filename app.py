"""Part B — Streamlit app for the solar panel stow/operate classifier.

Loads the six models trained and saved by notebooks/project1_notebook.ipynb
(never retrains). Run from the project root with:

    streamlit run app.py

Features: typed/pasted text or PDF/Word upload, model picker, prediction with
confidence and a short reason, word-level explanation of what drove the
prediction, basic text statistics, a side-by-side comparison of all six models,
and a downloadable summary report.
"""

import json
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Shared with the notebook so preprocessing here is byte-identical to training.
from text_utils import linguistic_features, tokenize

APP_DIR = Path(__file__).parent
MODELS_DIR = APP_DIR / "models"

CLASSICAL = ["SVM", "Decision Tree", "AdaBoost"]          # sklearn pipelines (raw text in)
NEURAL = ["FFNN", "LSTM", "CNN"]                          # Keras models (need vectorizing here)
MODEL_NAMES = CLASSICAL + NEURAL

st.set_page_config(page_title="Solar Panel Stow/Operate", page_icon="☀️", layout="wide")


# --------------------------------------------------------------------------- #
# Artifact loading — cached so models load once per server, not once per click
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading the six trained models (first run takes a few seconds)…")
def load_artifacts() -> dict:
    import keras  # imported lazily so the page shell renders before TensorFlow spins up

    artifacts = {
        "models": {
            "SVM": joblib.load(MODELS_DIR / "svm.joblib"),
            "Decision Tree": joblib.load(MODELS_DIR / "decision_tree.joblib"),
            "AdaBoost": joblib.load(MODELS_DIR / "adaboost.joblib"),
            "FFNN": keras.models.load_model(MODELS_DIR / "ffnn.keras"),
            "LSTM": keras.models.load_model(MODELS_DIR / "lstm.keras"),
            "CNN": keras.models.load_model(MODELS_DIR / "cnn.keras"),
        },
        # The FFNN consumes TF-IDF vectors; this is the exact vectorizer it trained on.
        "tfidf": joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib"),
        # The LSTM/CNN consume padded integer sequences; same word->id map as training.
        "seq": json.loads((MODELS_DIR / "sequence_config.json").read_text(encoding="utf-8")),
        # Test-set results computed in the notebook — displayed, never recomputed.
        "metrics": json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8")),
    }
    return artifacts


A = load_artifacts()


# --------------------------------------------------------------------------- #
# Prediction helpers — one uniform interface: texts in, P(stow) out
# --------------------------------------------------------------------------- #
def to_sequence(text: str) -> list[int]:
    """Tokens -> integer ids, padded/truncated to the training MAX_LEN (id 1 = unknown)."""
    word_index, max_len = A["seq"]["word_index"], A["seq"]["max_len"]
    ids = [word_index.get(tok, 1) for tok in tokenize(text)][:max_len]
    return ids + [0] * (max_len - len(ids))


def p_stow(model_name: str, texts: list[str]) -> np.ndarray:
    """P(stow) for a batch of texts from any of the six models."""
    model = A["models"][model_name]
    if model_name in CLASSICAL:
        proba = model.predict_proba(texts)
        return proba[:, list(model.classes_).index("stow")]  # column by name, not position
    if model_name == "FFNN":
        X = A["tfidf"].transform(texts).toarray().astype("float32")
    else:  # LSTM / CNN
        X = np.array([to_sequence(t) for t in texts], dtype="int32")
    return model.predict(X, verbose=0).ravel()  # sigmoid output IS P(stow): stow was 1


def word_influences(model_name: str, text: str) -> pd.DataFrame:
    """Leave-one-word-out explanation: remove each distinct word, watch P(stow) move.

    influence > 0 means the word was pushing the prediction toward STOW;
    influence < 0 means it was pushing toward OPERATE. Model-agnostic, so the
    same explanation works for the SVM and the LSTM alike.
    """
    tokens = tokenize(text)
    distinct = list(dict.fromkeys(tokens))  # preserve first-seen order
    if not distinct:
        return pd.DataFrame(columns=["word", "influence"])
    base = float(p_stow(model_name, [text])[0])
    variants = [" ".join(t for t in tokens if t != word) for word in distinct]
    p_without = p_stow(model_name, variants)  # one batched call — fast even for the LSTM
    return pd.DataFrame({"word": distinct, "influence": base - p_without})


def extract_text(uploaded_file) -> str:
    """Pull plain text out of an uploaded PDF or Word document."""
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        import pypdf
        reader = pypdf.PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if name.endswith(".docx"):
        import docx
        document = docx.Document(uploaded_file)
        return "\n".join(p.text for p in document.paragraphs).strip()
    return ""


def build_report(text: str, primary: str, results: pd.DataFrame,
                 influences: pd.DataFrame, stats: dict, agree_n: int) -> str:
    """Markdown summary the user can download and keep."""
    top = influences.reindex(influences["influence"].abs().sort_values(ascending=False).index)
    lines = [
        "# Solar Panel Stow/Operate — Analysis Report",
        f"_Generated {datetime.now():%Y-%m-%d %H:%M}_",
        "",
        "## Input",
        f"> {text.strip()}",
        "",
        f"## Primary model: {primary}",
        f"**Decision: {results.loc[primary, 'verdict'].upper()}** "
        f"(confidence {results.loc[primary, 'confidence']:.0%})",
        "",
        "Top word influences (leave-one-out, + pushes toward stow):",
        "",
        "| word | influence on P(stow) |",
        "|---|---|",
        *[f"| {r.word} | {r.influence:+.3f} |" for r in top.head(8).itertuples()],
        "",
        "## All six models",
        "",
        "| model | verdict | P(stow) | confidence |",
        "|---|---|---|---|",
        *[f"| {name} | {row['verdict']} | {row['p_stow']:.3f} | {row['confidence']:.0%} |"
          for name, row in results.iterrows()],
        "",
        f"**Agreement: {agree_n} of 6 models share the majority verdict.** "
        "(On held-out test data, unanimous verdicts were 96% accurate; 3–3 splits only 35%.)",
        "",
        "## Text statistics",
        f"- Words: {stats['token_count']}",
        f"- Sentences: {stats['sentence_count']} "
        f"(avg length {stats['avg_sentence_length']:.1f} words)",
        f"- Vocabulary richness (distinct/total words): {stats['type_token_ratio']:.2f}",
        f"- Punctuation marks: {stats['punctuation_count']}",
        "",
        "---",
        "_Models trained in project1_notebook.ipynb; decision rule: stow if P(stow) ≥ 0.5._",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Sidebar — model picker and context
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Settings")
    primary_model = st.selectbox(
        "Primary model", MODEL_NAMES, index=MODEL_NAMES.index("FFNN"),
        help="FFNN scored best on the held-out test set (89.8% accuracy).")
    st.divider()
    st.markdown(
        "**How it decides:** every model outputs P(stow) — the probability the "
        "weather calls for protecting the panel — and predicts **stow** when "
        "P(stow) ≥ 0.5.\n\n"
        "**Training data:** 1,450 short, casual weather descriptions. Long or "
        "technical documents will still run, but the models are at their best "
        "on one-liners like the training data.")

# --------------------------------------------------------------------------- #
# Input — typed text, or a PDF/Word upload that fills the text box
# --------------------------------------------------------------------------- #
st.title("☀️ Solar Panel Stow/Operate Classifier")
st.caption("Describe the weather in plain language — six trained models decide whether "
           "a solar panel should **stow** (protect itself) or keep **operating**.")

uploaded = st.file_uploader("Optional: upload a PDF or Word document instead of typing",
                            type=["pdf", "docx"])
if uploaded is not None and st.session_state.get("_last_upload") != uploaded.name:
    extracted = extract_text(uploaded)
    if extracted:
        # Cap very long documents; the models read vocabulary, not 50 pages of layout.
        st.session_state["weather_text"] = extracted[:4000]
        st.session_state["_last_upload"] = uploaded.name
    else:
        st.warning("Couldn't find any text in that file.")

text = st.text_area(
    "Weather description", key="weather_text", height=110,
    placeholder="e.g.  golf-ball sized hail is hammering the roof right now")

if not text or not text.strip():
    st.info("Type a weather description above (or upload a document) to get a decision.")
    st.stop()

if not tokenize(text):
    st.warning("No readable words found in the input — try plain text.")
    st.stop()

# --------------------------------------------------------------------------- #
# Run all six models once; everything below reads from this table
# --------------------------------------------------------------------------- #
rows = {}
for name in MODEL_NAMES:
    p = float(p_stow(name, [text])[0])
    rows[name] = {"p_stow": p,
                  "verdict": "stow" if p >= 0.5 else "operate",
                  "confidence": max(p, 1.0 - p)}
results = pd.DataFrame(rows).T

stow_votes = int((results["verdict"] == "stow").sum())
majority_verdict = "stow" if stow_votes >= 3 else "operate"   # 3–3 ties default to stow
agree_n = max(stow_votes, 6 - stow_votes)

stats = linguistic_features(text)
influences = word_influences(primary_model, text)

# --------------------------------------------------------------------------- #
# Results — primary prediction, explanation, text stats
# --------------------------------------------------------------------------- #
left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader(f"Decision — {primary_model}")
    verdict = results.loc[primary_model, "verdict"]
    confidence = results.loc[primary_model, "confidence"]

    top = influences.reindex(influences["influence"].abs().sort_values(ascending=False).index)
    driver_words = ", ".join(f"“{w}”" for w in top.head(3)["word"]) or "—"

    if verdict == "stow":
        st.error(f"### 🛡️ STOW — protect the panel\n"
                 f"**{confidence:.0%} confident.** Driven mainly by {driver_words}. "
                 f"{agree_n} of 6 models reach the same verdict.")
    else:
        st.success(f"### ☀️ OPERATE — keep generating\n"
                   f"**{confidence:.0%} confident.** Driven mainly by {driver_words}. "
                   f"{agree_n} of 6 models reach the same verdict.")
    st.progress(confidence, text=f"confidence {confidence:.0%}")

    st.subheader("What drove this prediction?")
    show = top.head(8).iloc[::-1]  # biggest influence at the top of the bar chart
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(show) + 0.8))
    colors = ["tab:red" if v > 0 else "tab:green" for v in show["influence"]]
    ax.barh(show["word"], show["influence"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("change in P(stow) when the word is removed")
    ax.set_title("red → pushed toward stow   |   green → pushed toward operate", fontsize=9)
    st.pyplot(fig, clear_figure=True)
    st.caption("Leave-one-out measurement: each word is removed and the stow probability "
               "re-computed. Words the models never saw in training have no influence.")

with right:
    st.subheader("Text statistics")
    c1, c2 = st.columns(2)
    c1.metric("Words", stats["token_count"])
    c2.metric("Sentences", stats["sentence_count"])
    c1.metric("Avg sentence length", f"{stats['avg_sentence_length']:.1f} words")
    c2.metric("Vocabulary richness", f"{stats['type_token_ratio']:.2f}",
              help="Distinct words ÷ total words — 1.0 means no word is repeated.")

    st.subheader("Model agreement")
    if agree_n == 6:
        st.info(f"✅ **Unanimous** — all six models say **{majority_verdict}**. On test "
                "data, unanimous verdicts were 96% accurate.")
    elif agree_n >= 4:
        st.info(f"ℹ️ **{agree_n} of 6** models say **{majority_verdict}**.")
    else:
        st.warning("⚠️ **Models split 3–3** — a genuinely borderline case (majority "
                   "defaults to stow, the cautious choice). On test data, split "
                   "verdicts were right only ~35% of the time — treat with care.")

# --------------------------------------------------------------------------- #
# Side-by-side comparison of all six models
# --------------------------------------------------------------------------- #
st.subheader("All six models, side by side")
display = results.copy()
display["P(stow)"] = display["p_stow"].map("{:.3f}".format)
display["confidence"] = display["confidence"].map("{:.0%}".format)
display["verdict"] = display["verdict"].map(lambda v: "🛡️ stow" if v == "stow" else "☀️ operate")
st.dataframe(display[["verdict", "P(stow)", "confidence"]], width="stretch")

with st.expander("How these models scored on the held-out test set (640 unseen scenarios)"):
    m = A["metrics"]
    st.dataframe(pd.DataFrame(m["test_metrics"]).set_index("model").round(3),
                 width="stretch")
    st.markdown("**Accuracy by difficulty tier** (clear → implied → borderline):")
    st.dataframe(pd.DataFrame(m["per_tier_accuracy"])
                 .reindex(["clear", "implied", "borderline"]).round(3),
                 width="stretch")
    st.caption("Tiers label how ambiguous each test description is. All six models "
               "fall off identically: easy cases are near-perfect, genuinely "
               "ambiguous ones hover near 55–73%.")

# --------------------------------------------------------------------------- #
# Downloadable report
# --------------------------------------------------------------------------- #
report = build_report(text, primary_model, results, influences, stats, agree_n)
st.download_button("⬇️ Download summary report (Markdown)", data=report,
                   file_name=f"stow_report_{datetime.now():%Y%m%d_%H%M}.md",
                   mime="text/markdown")
