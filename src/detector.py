"""
Core plagiarism detection module.
Methods: TF-IDF cosine similarity, Jaccard, N-gram fingerprinting,
         Semantic similarity (sentence-transformers).
"""

import re
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

STOP_WORDS = set(stopwords.words("english"))


def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS]
    return " ".join(tokens)


def tfidf_similarity(text1: str, text2: str) -> float:
    """Cosine similarity using TF-IDF vectors."""
    vec = TfidfVectorizer()
    tfidf = vec.fit_transform([preprocess(text1), preprocess(text2)])
    return float(cosine_similarity(tfidf[0], tfidf[1])[0][0])


def jaccard_similarity(text1: str, text2: str) -> float:
    """Word-level Jaccard similarity."""
    s1 = set(preprocess(text1).split())
    s2 = set(preprocess(text2).split())
    if not s1 and not s2:
        return 1.0
    return len(s1 & s2) / len(s1 | s2)


def ngram_fingerprint(text: str, n: int = 5) -> set:
    """Character-level n-gram fingerprint."""
    text = preprocess(text).replace(" ", "")
    return {text[i:i+n] for i in range(len(text) - n + 1)}


def ngram_similarity(text1: str, text2: str, n: int = 5) -> float:
    """Similarity based on shared n-gram fingerprints."""
    f1 = ngram_fingerprint(text1, n)
    f2 = ngram_fingerprint(text2, n)
    if not f1 and not f2:
        return 1.0
    return len(f1 & f2) / len(f1 | f2)


def semantic_similarity(text1: str, text2: str,
                         model_name: str = "all-MiniLM-L6-v2") -> float:
    """Semantic similarity using sentence-transformers."""
    model = SentenceTransformer(model_name)
    emb = model.encode([text1, text2])
    return float(cosine_similarity([emb[0]], [emb[1]])[0][0])


def detect(text1: str, text2: str, weights: dict = None) -> dict:
    """
    Run all detection methods and return a combined score.

    Args:
        text1, text2 : documents to compare
        weights      : dict with keys tfidf, jaccard, ngram, semantic
                       (values should sum to 1.0)

    Returns:
        dict with individual scores, combined score, and verdict
    """
    if weights is None:
        weights = {"tfidf": 0.30, "jaccard": 0.20,
                   "ngram": 0.20, "semantic": 0.30}

    scores = {
        "tfidf":    round(tfidf_similarity(text1, text2), 4),
        "jaccard":  round(jaccard_similarity(text1, text2), 4),
        "ngram":    round(ngram_similarity(text1, text2), 4),
        "semantic": round(semantic_similarity(text1, text2), 4),
    }
    combined = sum(scores[k] * weights[k] for k in weights)
    scores["combined"] = round(combined, 4)
    scores["verdict"] = (
        "🔴 High plagiarism"   if combined > 0.75 else
        "🟡 Moderate overlap"  if combined > 0.45 else
        "🟢 Low similarity"
    )
    return scores


def highlight_diff(text1: str, text2: str) -> str:
    """Return an HTML diff highlighting matching/changed segments."""
    return difflib.HtmlDiff().make_table(
        text1.splitlines(), text2.splitlines(),
        fromdesc="Document A", todesc="Document B"
    )
