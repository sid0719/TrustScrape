"""
tagging.py
----------
Automatic topic tagging for scraped content.

Primary  : KeyBERT (transformer-based keyword extraction)
Fallback : TF-IDF via scikit-learn (no model download required)

Usage:
    from utils.tagging import extract_topic_tags
    tags = extract_topic_tags("Some article text here...")
"""

from __future__ import annotations
import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ── Stop-words (lightweight, no NLTK download required) ───────────────────────

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "was", "are", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "this", "that",
    "these", "those", "it", "its", "as", "if", "so", "then", "than",
    "their", "they", "them", "he", "she", "we", "you", "i", "me", "my",
    "your", "our", "us", "not", "no", "nor", "also", "both", "either",
    "each", "every", "all", "any", "few", "more", "most", "other",
    "some", "such", "only", "own", "same", "just", "because", "while",
    "although", "however", "therefore", "thus", "hence",
}

# ── KeyBERT extraction (preferred) ────────────────────────────────────────────

def _keybert_tags(text: str, top_n: int = 10) -> Optional[list[str]]:
    """
    Extract keywords using KeyBERT.
    Returns None if KeyBERT is not installed.
    """
    try:
        from keybert import KeyBERT
        model = KeyBERT()
        keywords = model.extract_keywords(
            text,
            keyphrase_ngram_range=(1, 2),
            stop_words="english",
            top_n=top_n,
            use_mmr=True,
            diversity=0.5,
        )
        return [kw for kw, _score in keywords]
    except ImportError:
        return None
    except Exception as exc:
        logger.warning(f"[tagging] KeyBERT failed: {exc}")
        return None

# ── TF-IDF fallback ───────────────────────────────────────────────────────────

def _tfidf_tags(text: str, top_n: int = 10) -> list[str]:
    """
    Lightweight TF-IDF keyword extraction using scikit-learn.
    Works on a single document by treating sentences as the corpus.
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        import numpy as np

        sentences = [s.strip() for s in re.split(r"[.!?\n]+", text) if len(s.strip()) > 10]
        if len(sentences) < 2:
            sentences = [text]

        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_features=200,
        )
        tfidf_matrix = vectorizer.fit_transform(sentences)
        scores       = tfidf_matrix.sum(axis=0).A1
        vocab        = vectorizer.get_feature_names_out()
        ranked       = sorted(zip(scores, vocab), reverse=True)

        tags = []
        for _score, phrase in ranked:
            words = phrase.split()
            if not any(w in STOP_WORDS for w in words):
                tags.append(phrase)
            if len(tags) >= top_n:
                break
        return tags

    except ImportError:
        logger.warning("[tagging] scikit-learn not installed — falling back to regex extraction")
        return _regex_tags(text, top_n)
    except Exception as exc:
        logger.warning(f"[tagging] TF-IDF failed: {exc}")
        return _regex_tags(text, top_n)


def _regex_tags(text: str, top_n: int = 10) -> list[str]:
    """
    Ultra-simple frequency-based keyword extraction. 
    No external dependencies.
    """
    from collections import Counter
    tokens = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())
    filtered = [t for t in tokens if t not in STOP_WORDS]
    return [word for word, _count in Counter(filtered).most_common(top_n)]

# ── Merge and deduplicate tags ─────────────────────────────────────────────────

def _clean_tag(tag: str) -> str:
    """Normalise a tag: strip whitespace, title-case, remove punctuation."""
    tag = re.sub(r"[^\w\s-]", "", tag).strip()
    return tag.title()


def _deduplicate(tags: list[str]) -> list[str]:
    seen, result = set(), []
    for tag in tags:
        norm = tag.lower()
        if norm not in seen:
            seen.add(norm)
            result.append(tag)
    return result

# ── Public API ─────────────────────────────────────────────────────────────────

def extract_topic_tags(
    text          : str,
    top_n         : int        = 10,
    extra_keywords: list[str]  = None,
) -> list[str]:
    """
    Extract topic tags from content text.

    Strategy:
        1. Try KeyBERT (best quality).
        2. Fall back to TF-IDF if KeyBERT unavailable.
        3. Fall back to regex frequency extraction.
        4. Merge with any extra_keywords provided (e.g. MeSH terms, API tags).

    Args:
        text           : Raw content to tag.
        top_n          : Maximum number of auto-generated tags.
        extra_keywords : Additional known keywords to include (e.g. MeSH terms).

    Returns:
        List of clean, deduplicated topic tags.
    """
    if not text or not text.strip():
        return extra_keywords[:top_n] if extra_keywords else []

    # Truncate very long texts for performance
    truncated = text[:5000] if len(text) > 5000 else text

    # Try extraction methods in order
    tags = _keybert_tags(truncated, top_n) or _tfidf_tags(truncated, top_n)

    # Merge with extra keywords
    if extra_keywords:
        tags = tags + [k for k in extra_keywords if k]

    # Clean and deduplicate
    tags = [_clean_tag(t) for t in tags if t]
    tags = _deduplicate(tags)

    return tags[:top_n]
