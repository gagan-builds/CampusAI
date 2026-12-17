"""
preprocessing.py - Natural Language Preprocessing using NLTK.

Cleans and normalizes user queries while preserving negations and
important domain terms (courses, campus abbreviations, question intent).
"""

import re
from pathlib import Path
from typing import Dict, List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from config import Config

NLTK_LOCAL_DIR = Config.MODELS_DIR / "nltk_data"
if str(NLTK_LOCAL_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_LOCAL_DIR))

_NLTK_CHECKED = False

# Negation and intent words that must never be stripped as stopwords
PRESERVED_WORDS = {
    "no",
    "not",
    "nor",
    "never",
    "neither",
    "none",
    "nothing",
    "nowhere",
    "cannot",
    "without",
    "what",
    "which",
    "when",
    "where",
    "who",
    "whom",
    "whose",
    "why",
    "how",
    "it",
    "its",
    "this",
    "that",
    "they",
    "their",
    "about",
    "after",
    "before",
    "during",
    "between",
    "under",
    "above",
    "below",
    "more",
    "less",
    "only",
    "all",
    "any",
    "both",
    "each",
    "few",
    "most",
    "other",
    "some",
}

CONTRACTIONS = {
    r"\bwhat's\b": "what is",
    r"\bwhere's\b": "where is",
    r"\bwhen's\b": "when is",
    r"\bwho's\b": "who is",
    r"\bhow's\b": "how is",
    r"\bit's\b": "it is",
    r"\bthat's\b": "that is",
    r"\bthere's\b": "there is",
    r"\bcan't\b": "cannot",
    r"\bwon't\b": "will not",
    r"\bdon't\b": "do not",
    r"\bdoesn't\b": "does not",
    r"\bdidn't\b": "did not",
    r"\bisn't\b": "is not",
    r"\baren't\b": "are not",
    r"\bwasn't\b": "was not",
    r"\bweren't\b": "were not",
    r"\bhaven't\b": "have not",
    r"\bhasn't\b": "has not",
    r"\bshouldn't\b": "should not",
    r"\bcouldn't\b": "could not",
    r"\bwouldn't\b": "would not",
    r"\bi'm\b": "i am",
    r"\bi've\b": "i have",
    r"\bi'd\b": "i would",
    r"\byou're\b": "you are",
}

DOMAIN_NORMALIZATIONS = {
    r"\bb\.?\s*tech\b": "btech",
    r"\bm\.?\s*tech\b": "mtech",
    r"\bb\.?\s*e\b": "be",
    r"\bb\.?\s*b\.?\s*a\b": "bba",
    r"\bm\.?\s*b\.?\s*a\b": "mba",
    r"\bb\.?\s*c\.?\s*a\b": "bca",
    r"\bm\.?\s*c\.?\s*a\b": "mca",
    r"\bwi-?fi\b": "wifi",
    r"\b10\+2\b": "12th",
}


def ensure_nltk_resources(force_local_dir: bool = False) -> None:
    """Ensure required NLTK corpora and tokenizers are available locally."""
    global _NLTK_CHECKED
    if _NLTK_CHECKED and not force_local_dir:
        return
    _NLTK_CHECKED = True

    NLTK_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    resources = [
        (["tokenizers/punkt", "tokenizers/punkt.zip"], "punkt"),
        (["tokenizers/punkt_tab", "tokenizers/punkt_tab.zip"], "punkt_tab"),
        (["corpora/stopwords", "corpora/stopwords.zip"], "stopwords"),
        (["corpora/wordnet", "corpora/wordnet.zip"], "wordnet"),
        (["corpora/omw-1.4", "corpora/omw-1.4.zip"], "omw-1.4"),
    ]
    search_paths = [str(NLTK_LOCAL_DIR)] if force_local_dir else None
    for paths, package in resources:
        found = False
        for p in paths:
            try:
                nltk.data.find(p, paths=search_paths)
                found = True
                break
            except LookupError:
                continue
        if not found:
            try:
                nltk.download(
                    package,
                    download_dir=str(NLTK_LOCAL_DIR),
                    quiet=True,
                )
            except Exception:
                # Offline fallback is handled gracefully inside TextPreprocessor
                pass


class TextPreprocessor:
    """Preprocesses text queries using NLTK tokenization, stopword filtering, and lemmatization."""

    def __init__(self):
        ensure_nltk_resources()
        try:
            english_stops = set(stopwords.words("english"))
        except LookupError:
            english_stops = {
                "a", "an", "the", "and", "or", "is", "are", "was", "were",
                "am", "be", "been", "being", "in", "on", "at", "to", "for",
                "of", "by", "with", "from", "as", "into", "me", "my", "you",
                "your", "please", "kindly", "hey", "hi", "hello",
            }
        self.stop_words = english_stops - PRESERVED_WORDS

        try:
            self.lemmatizer = WordNetLemmatizer()
            # Test lemmatizer availability
            self.lemmatizer.lemmatize("courses")
            self._has_wordnet = True
        except LookupError:
            self.lemmatizer = None
            self._has_wordnet = False

    def normalize_sentence(self, text: str) -> str:
        """
        Clean and standardize text while keeping natural sentence structure
        and negations intact for transformer embeddings.
        """
        if not text:
            return ""

        cleaned = text.strip().lower()

        for pattern, replacement in CONTRACTIONS.items():
            cleaned = re.sub(pattern, replacement, cleaned)

        for pattern, replacement in DOMAIN_NORMALIZATIONS.items():
            cleaned = re.sub(pattern, replacement, cleaned)

        # Keep letters, digits, spaces, and basic question/decimal punctuation
        cleaned = re.sub(r"[^a-z0-9\s\?\.\-]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def tokenize_and_lemmatize(self, normalized_text: str) -> List[str]:
        """Tokenize text with NLTK, filter non-essential stopwords, and lemmatize."""
        if not normalized_text:
            return []

        try:
            raw_tokens = word_tokenize(normalized_text)
        except LookupError:
            raw_tokens = re.findall(r"[a-z0-9]+", normalized_text)

        processed_tokens: List[str] = []
        for token in raw_tokens:
            token = re.sub(r"[^a-z0-9]", "", token)
            if not token:
                continue
            if token in self.stop_words and token not in PRESERVED_WORDS:
                continue
            if self._has_wordnet and self.lemmatizer is not None:
                lemma = self.lemmatizer.lemmatize(token)
            else:
                lemma = token
            processed_tokens.append(lemma)

        return processed_tokens

    def preprocess(self, text: str) -> Dict[str, object]:
        """Run full preprocessing pipeline and return normalized text and tokens."""
        normalized = self.normalize_sentence(text)
        tokens = self.tokenize_and_lemmatize(normalized)
        negation_terms = {"no", "not", "nor", "never", "neither", "cannot", "without"}
        has_negation = any(tok in negation_terms for tok in tokens)

        return {
            "original": text,
            "normalized": normalized,
            "tokens": tokens,
            "keywords_text": " ".join(tokens),
            "has_negation": has_negation,
        }
