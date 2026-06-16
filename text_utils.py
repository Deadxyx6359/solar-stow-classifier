"""Shared text preprocessing for the notebook AND the Streamlit app.

The TF-IDF vectorizer saved in models/ stores a *reference* to its tokenizer
function, and pickle records that reference as "module.function". A function
defined inside the notebook would be recorded as "__main__.tokenize" and break
when any other program (the Streamlit app) loads the vectorizer. This module is
the importable home for those functions; the notebook asserts they behave
identically to the versions it defines for teaching purposes.
"""

import re

import numpy as np

# Matches either a word (optionally with one internal apostrophe: "it's") or a
# run of digits ("60" in "60 mph gusts"). Everything else is a separator.
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, normalize curly apostrophes, return word/number tokens."""
    text = text.lower().replace("’", "'")  # curly -> straight apostrophe
    return TOKEN_RE.findall(text)


def linguistic_features(text: str) -> dict:
    """Style/structure measurements — used for analysis and the app's text stats."""
    tokens = tokenize(text)
    n_tokens = len(tokens)
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    letters = [c for c in text if c.isalpha()]
    return {
        # length & structure
        "token_count": n_tokens,
        "char_count": len(text),
        "avg_word_length": float(np.mean([len(t) for t in tokens])) if tokens else 0.0,
        "sentence_count": len(sentences),
        "avg_sentence_length": n_tokens / max(len(sentences), 1),
        # vocabulary richness: share of distinct words (1.0 = nothing repeated)
        "type_token_ratio": len(set(tokens)) / max(n_tokens, 1),
        # style: punctuation & emphasis
        "punctuation_count": sum(not c.isalnum() and not c.isspace() for c in text),
        "exclamation_count": text.count("!"),
        "question_count": text.count("?"),
        "digit_count": sum(c.isdigit() for c in text),
        "uppercase_ratio": sum(c.isupper() for c in letters) / max(len(letters), 1),
    }
