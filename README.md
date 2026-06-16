# Solar Panel Stow/Operate — Weather Text Classifier

Binary text classification with a solar-panel theme: the user describes the weather in
casual language, and six trained models decide whether a solar panel should **stow**
(protect itself from damaging weather) or **operate** (keep generating). Output is the
decision, a confidence score, and a short reason.

**Part A** is a Jupyter notebook (exploration → features → six models → evaluation).
**Part B** is a Streamlit app that loads the trained models — no retraining.

## Results at a glance (held-out test set, 640 unseen scenarios)

| Model | Accuracy | F1 (macro) | ROC AUC |
|---|---|---|---|
| FFNN | **0.898** | **0.896** | 0.959 |
| SVM | 0.886 | 0.882 | 0.958 |
| AdaBoost | 0.861 | 0.855 | 0.933 |
| CNN | 0.852 | 0.842 | 0.954 |
| Decision Tree | 0.822 | 0.819 | 0.818 |
| LSTM | 0.809 | 0.792 | 0.924 |

The test set is deliberately stacked with hard cases (78% are "implied" or
"borderline" difficulty). Two findings worth more than the headline numbers: every
model's accuracy falls monotonically with case difficulty (e.g. FFNN: 97% on clear
cases → 91% implied → 71% borderline), and **model agreement predicts correctness** —
when all six models vote the same way they are 96.2% accurate; when they split 3–3
they are right only 34.5% of the time.

## Quick start (≈ 5–8 minutes)

Prerequisites: **Python 3.12** (3.13/3.14 lack stable TensorFlow wheels) and ~2 GB of
disk for the environment.

```powershell
# 1. From the project folder, create a virtual environment.
#    IMPORTANT on Windows: create it at a SHORT path (not inside OneDrive or deep
#    folders) — JupyterLab's files exceed Windows' 260-character path limit otherwise.
py -3.12 -m venv $env:USERPROFILE\.venvs\solar312
& $env:USERPROFILE\.venvs\solar312\Scripts\Activate.ps1

# 2. Install pinned dependencies (~3-5 min; TensorFlow is the big one).
pip install -r requirements.txt

# 3. Run the app — works immediately, the trained models ship in models/.
streamlit run app.py

# 4. (Optional) Re-run the full notebook. First run downloads GloVe (~130 MB,
#    one time, cached in .cache/), then trains everything in ~5 minutes.
jupyter lab notebooks/project1_notebook.ipynb
```

The notebook is fully reproducible: fixed seeds throughout, runs top-to-bottom with
*Kernel → Restart & Run All*, and finishes by saving every artifact the app loads.

## Folder structure

```
project/
├── app.py                          # Part B: Streamlit app
├── text_utils.py                   # tokenizer + linguistic features shared by
│                                   #   notebook and app (see "pickle" note below)
├── requirements.txt                # exact pinned versions
├── README.md
├── models/                         # everything the app loads
│   ├── svm.joblib, decision_tree.joblib, adaboost.joblib   (sklearn pipelines)
│   ├── ffnn.keras, lstm.keras, cnn.keras                   (Keras models)
│   ├── tfidf_vectorizer.joblib     # the shared TF-IDF vectorizer
│   ├── glove_filtered.npz          # GloVe vectors filtered to our vocabulary
│   ├── sequence_config.json        # word→id map + padding length for LSTM/CNN
│   └── metrics.json                # test-set results, displayed by the app
├── data/
│   ├── training_data/train.csv     # 1,450 rows — all training happens here
│   └── test_data/test.csv          # 640 rows — evaluated exactly once
└── notebooks/
    └── project1_notebook.ipynb     # Part A, four sections
```

## Design decisions

**The split is grouped by scenario, and everything respects that.** All paraphrases of
one situation share a `scenario_id`, and every scenario lives entirely in train or
entirely in test. The notebook never merges or re-splits the files — and the same
discipline extends *inside* training: all cross-validation uses `StratifiedGroupKFold`
grouped by `scenario_id`, so no model is ever validated on a paraphrase of a sentence
it trained on. The notebook asserts the split's integrity on every run.

**The `tier` column never touches a model.** It labels how hard each case is
(clear / implied / borderline) and is used only to break down results — real user
input wouldn't come with a difficulty rating.

**One tokenizer for everything, in an importable module.** TF-IDF, embeddings,
linguistic features, and the neural nets all share `text_utils.tokenize`. It lives in
a module (not just the notebook) because the saved vectorizer pickles a *reference*
to its tokenizer — a notebook-defined function would break the moment the app tried
to load it. The notebook proves the module matches its teaching copy with an assert.

**Feature choices were measured, not assumed.** Section 2 judges TF-IDF, mean-pooled
GloVe embeddings, and 11 hand-crafted linguistic features with the same neutral
classifier on identical grouped CV folds. TF-IDF won (0.847 macro F1 vs 0.776 GloVe,
0.641 linguistic), so the classical models and FFNN ride TF-IDF while the LSTM/CNN
get GloVe-initialised sequences — word order is the one thing TF-IDF can't see.

**stow = 1, and errors are asymmetric on purpose.** A false stow costs some
generation; a false operate risks the panel. The models err toward stow (the SVM
baseline catches 95% of true stow cases vs 81% of operate cases), and the app's
majority vote breaks 3–3 ties toward stow.

**The test set was touched exactly once.** Every tuning decision came from training
data; Section 4 is the single pass over test.csv.

## How each model was tuned

Classical models: `GridSearchCV`, scenario-grouped stratified 5-fold CV, macro-F1
selection. Neural nets: manual search over one scenario-grouped 80/20 split with
early stopping (patience 5), seeds reset per candidate; final models retrain on all
1,450 rows for the best epoch count found. A shared TF-IDF configuration
(unigrams+bigrams, min_df=2 — chosen by its own small grouped-CV grid) feeds every
TF-IDF model.

| Model | Search space | Best configuration | Selection F1 | Test accuracy |
|---|---|---|---|---|
| SVM | C ∈ {0.1, 1, 10} × kernel ∈ {linear, rbf} | C=1, linear | 0.859 | 0.886 |
| Decision Tree | depth ∈ {5, 10, 20, ∞} × min leaf ∈ {1, 3, 5} | unlimited depth, leaf 1 | 0.758 | 0.822 |
| AdaBoost | estimators ∈ {100, 200, 400} × lr ∈ {0.5, 1.0} | 400 stumps, lr 1.0 | 0.813 | 0.861 |
| FFNN | hidden ∈ {64, 128} × dropout ∈ {0.2, 0.5} × lr ∈ {1e-3, 3e-4} | 64, 0.2, 1e-3 (7 epochs) | 0.773 | 0.898 |
| LSTM | units ∈ {32, 64} × dropout ∈ {0.2, 0.5} × emb ∈ {frozen, trainable} | 64, 0.5, trainable (3 epochs) | 0.671 | 0.809 |
| CNN | filters ∈ {64, 128} × kernel ∈ {3, 5} × emb ∈ {frozen, trainable} | 64, k=3, trainable (3 epochs) | 0.692 | 0.852 |

(Selection scores use two different protocols — grouped CV vs a single grouped split —
so compare within groups, not across; the test column is the apples-to-apples one.)

## The app (Part B)

`streamlit run app.py` gives you: typed/pasted input or PDF/Word upload, a model
picker (defaults to the FFNN), the decision with confidence and a short reason, a
leave-one-word-out explanation chart showing which words pushed toward stow vs
operate, text statistics, a side-by-side table of all six models with an agreement
banner (wired to the test-set evidence: unanimity ≈ 96% accurate, 3–3 splits ≈ 35%),
the full test-set scoreboard in an expander, and a downloadable Markdown report.

## Honest notes & known quirks

- **AdaBoost's confidence hovers near 50%** even on obvious cases (its verdicts are
  fine). Boosted stumps are known to produce poorly calibrated probabilities — visible
  in the app, called out here so it isn't mistaken for a bug.
- **`SVC(probability=True)` is deprecated** in scikit-learn 1.9 (removal in 1.11);
  with pinned versions this is cosmetic. The modern equivalent is
  `CalibratedClassifierCV(SVC(), ensemble=False)`.
- **The LSTM finishing last is a data-size result, not an architecture verdict** —
  with 1,450 training one-liners, sequence models overfit within ~3 epochs.
- **Cross-validation scores run above test scores by design**: the test set carries a
  much higher share of hard cases than train (78% vs 52% implied+borderline).

## AI assistance

Per the course AI policy, this project was built interactively with Claude Code
(Anthropic). The full conversation history is included in `ai_transcript.md`
(readable) and `ai_transcript.jsonl` (raw log).
