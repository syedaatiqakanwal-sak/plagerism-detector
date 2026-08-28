"""
Plagiarism Detector - Environment Setup Script (Windows)
Run with: python "setup_plagiarism_env.py"
"""

import subprocess
import sys
import os
from pathlib import Path

PROJECT_NAME = "plagiarism-detector"
KERNEL_NAME  = "plagiarism_detector"
KERNEL_DISPLAY = "Plagiarism Detector"

# Project lives next to this script
BASE_DIR  = Path(__file__).parent.resolve()
VENV_DIR  = BASE_DIR / "venv"
PYTHON    = str(VENV_DIR / "Scripts" / "python.exe")
PIP       = str(VENV_DIR / "Scripts" / "pip.exe")

def run(cmd, **kwargs):
    print(f"  >> {' '.join(str(c) for c in cmd)}")
    subprocess.run(cmd, check=True, **kwargs)

def section(title):
    print(f"\n{'='*50}")
    print(f"  {title}")
    print('='*50)

# ── Step 1: Create venv ──────────────────────────────
section("Step 1/5 — Creating virtual environment")
if VENV_DIR.exists():
    print(f"  venv already exists at {VENV_DIR}, skipping creation.")
else:
    run([sys.executable, "-m", "venv", str(VENV_DIR)])
    print(f"  Created: {VENV_DIR}")

# ── Step 2: Upgrade pip ──────────────────────────────
section("Step 2/5 — Upgrading pip")
run([PYTHON, "-m", "pip", "install", "--upgrade", "pip", "--quiet"])

# ── Step 3: Install packages ─────────────────────────
section("Step 3/5 — Installing dependencies (may take a few minutes)")

packages = [
    "notebook",
    "ipykernel",
    "numpy",
    "pandas",
    "scikit-learn",
    "nltk",
    "spacy",
    "transformers",
    "sentence-transformers",
    "torch",
    "tqdm",
    "matplotlib",
    "seaborn",
    "python-docx",
    "PyMuPDF",
    "requests",
    "chardet",
]

run([PYTHON, "-m", "pip", "install", "--quiet"] + packages)

# Download NLTK data
section("  Downloading NLTK corpora")
nltk_script = (
    "import nltk; "
    "nltk.download('punkt', quiet=True); "
    "nltk.download('punkt_tab', quiet=True); "
    "nltk.download('stopwords', quiet=True); "
    "nltk.download('wordnet', quiet=True); "
    "nltk.download('averaged_perceptron_tagger', quiet=True); "
    "print('  NLTK data downloaded.')"
)
run([PYTHON, "-c", nltk_script])

# Download spaCy model
section("  Downloading spaCy English model")
run([PYTHON, "-m", "spacy", "download", "en_core_web_sm"])

# ── Step 4: Register Jupyter kernel ──────────────────
section("Step 4/5 — Registering Jupyter kernel")
run([
    PYTHON, "-m", "ipykernel", "install", "--user",
    "--name", KERNEL_NAME,
    "--display-name", KERNEL_DISPLAY,
])

# ── Step 5: Create project structure ─────────────────
section("Step 5/5 — Creating project folder structure")

dirs = [
    BASE_DIR / "notebooks",
    BASE_DIR / "src",
    BASE_DIR / "data" / "samples",
    BASE_DIR / "data" / "uploads",
    BASE_DIR / "data" / "results",
    BASE_DIR / "models",
    BASE_DIR / "tests",
]
for d in dirs:
    d.mkdir(parents=True, exist_ok=True)
    print(f"  Created: {d}")

# ── src/detector.py ───────────────────────────────────
detector_code = '''"""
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
    text = re.sub(r"[^a-z0-9\\s]", " ", text)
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
'''

(BASE_DIR / "src" / "__init__.py").write_text("# Plagiarism Detector package\n", encoding="utf-8")
(BASE_DIR / "src" / "detector.py").write_text(detector_code, encoding="utf-8")
print(f"  Created: {BASE_DIR / 'src' / 'detector.py'}")

# ── Starter notebook ──────────────────────────────────
notebook_json = '''{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": ["# Plagiarism Detector — Starter Notebook\\n",
               "**Kernel:** Plagiarism Detector\\n\\n",
               "Run the cells below to test the detector."]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import sys, os\\n",
    "sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), 'src'))\\n",
    "from detector import detect, highlight_diff\\n",
    "\\n",
    "doc_a = \\"Artificial intelligence is transforming the way we work and live.\\"\\n",
    "doc_b = \\"AI is changing how people do their jobs and daily lives.\\"\\n",
    "\\n",
    "result = detect(doc_a, doc_b)\\n",
    "for k, v in result.items():\\n",
    "    print(f\\"{k:12s}: {v}\\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from IPython.display import HTML\\n",
    "HTML(highlight_diff(doc_a, doc_b))"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Plagiarism Detector",
   "language": "python",
   "name": "plagiarism_detector"
  },
  "language_info": {"name": "python", "version": "3.x"}
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
'''
(BASE_DIR / "notebooks" / "01_starter.ipynb").write_text(notebook_json, encoding="utf-8")
print(f"  Created: {BASE_DIR / 'notebooks' / '01_starter.ipynb'}")

# ── Done ──────────────────────────────────────────────
print(f"""
{'='*50}
  ✅  Setup complete!
{'='*50}

  Kernel name  : {KERNEL_NAME}
  Display name : {KERNEL_DISPLAY}
  Project dir  : {BASE_DIR}
  venv         : {VENV_DIR}

  Next steps:
    1. Open VS Code / Jupyter in this folder
    2. Open notebooks/01_starter.ipynb
    3. Select kernel → "{KERNEL_DISPLAY}"
    4. Run the cells!

  To activate venv manually in PowerShell:
    .\\venv\\Scripts\\Activate.ps1
{'='*50}
""")