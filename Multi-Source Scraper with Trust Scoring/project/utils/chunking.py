"""
chunking.py
-----------
Content chunking utilities for splitting long text into manageable pieces.

Strategies available:
    paragraph   : Split on double newlines (default)
    sentence    : Split on sentence boundaries
    fixed       : Fixed-size word windows with overlap
    semantic    : Sentence-transformer based (requires sentence-transformers)

Usage:
    from utils.chunking import chunk_text
    chunks = chunk_text(text)
"""

from __future__ import annotations
import re
import logging
from typing import Literal

logger = logging.getLogger(__name__)

ChunkStrategy = Literal["paragraph", "sentence", "fixed", "auto"]

# ── Constants ─────────────────────────────────────────────────────────────────

MIN_CHUNK_CHARS = 40        # discard chunks shorter than this
MAX_CHUNK_WORDS = 200       # fixed chunking window size
OVERLAP_WORDS   = 30        # overlap for fixed chunking

# ── Cleaning helpers ──────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    """Remove excessive whitespace and normalise line endings."""
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _is_valid_chunk(chunk: str) -> bool:
    """Filter out chunks that are too short or essentially empty."""
    stripped = chunk.strip()
    return len(stripped) >= MIN_CHUNK_CHARS and not re.fullmatch(r"[\W\d]+", stripped)

# ── Strategy implementations ──────────────────────────────────────────────────

def _paragraph_chunks(text: str) -> list[str]:
    """Split on double newlines (paragraph boundaries)."""
    raw = re.split(r"\n{2,}", text)
    return [c.strip() for c in raw if _is_valid_chunk(c)]


def _sentence_chunks(text: str, max_sentences: int = 5) -> list[str]:
    """
    Group sentences into chunks of up to `max_sentences` each.
    Useful when paragraphs are absent (e.g. YouTube transcripts).
    """
    # Basic sentence splitter — handles abbreviations poorly but sufficient here
    sentence_pattern = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
    sentences = sentence_pattern.split(text)

    chunks, current = [], []
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        current.append(sent)
        if len(current) >= max_sentences:
            chunk = " ".join(current)
            if _is_valid_chunk(chunk):
                chunks.append(chunk)
            current = []

    if current:
        chunk = " ".join(current)
        if _is_valid_chunk(chunk):
            chunks.append(chunk)

    return chunks


def _fixed_chunks(text: str, window: int = MAX_CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """
    Fixed-size sliding window chunking with word-level overlap.
    Guarantees no chunk is larger than `window` words.
    """
    words = text.split()
    if len(words) <= window:
        return [text.strip()] if _is_valid_chunk(text) else []

    chunks, start = [], 0
    while start < len(words):
        end   = min(start + window, len(words))
        chunk = " ".join(words[start:end])
        if _is_valid_chunk(chunk):
            chunks.append(chunk)
        if end == len(words):
            break
        start = end - overlap

    return chunks


def _auto_strategy(text: str) -> list[str]:
    """
    Choose the best strategy based on text characteristics:
    - If double newlines present → paragraph
    - If text is very long without breaks → fixed
    - Otherwise → sentence
    """
    if "\n\n" in text and len(_paragraph_chunks(text)) > 1:
        return _paragraph_chunks(text)

    word_count = len(text.split())
    if word_count > MAX_CHUNK_WORDS * 2:
        return _fixed_chunks(text)

    sentence_chunks = _sentence_chunks(text)
    return sentence_chunks if sentence_chunks else [text.strip()]

# ── Public API ─────────────────────────────────────────────────────────────────

def chunk_text(
    text      : str,
    strategy  : ChunkStrategy = "auto",
    max_chunks: int            = 50,
) -> list[str]:
    """
    Split text into content chunks for downstream processing.

    Args:
        text       : Raw text to chunk.
        strategy   : One of "auto", "paragraph", "sentence", "fixed".
        max_chunks : Hard limit on returned chunks (prevents memory issues).

    Returns:
        List of non-empty string chunks.

    Edge cases handled:
        - Empty / whitespace-only text → []
        - Very short text (< MIN_CHUNK_CHARS) → single-item list
        - Extremely long text → fixed window ensures bounded chunk size
    """
    if not text or not text.strip():
        return []

    text = _clean(text)

    if len(text) < MIN_CHUNK_CHARS:
        return [text]

    strategy_map = {
        "auto"      : _auto_strategy,
        "paragraph" : _paragraph_chunks,
        "sentence"  : _sentence_chunks,
        "fixed"     : _fixed_chunks,
    }
    fn = strategy_map.get(strategy, _auto_strategy)

    try:
        chunks = fn(text)
    except Exception as exc:
        logger.warning(f"[chunking] Strategy '{strategy}' failed: {exc}. Falling back to fixed.")
        chunks = _fixed_chunks(text)

    # Final cleanup
    chunks = [c.strip() for c in chunks if _is_valid_chunk(c)]
    return chunks[:max_chunks]


def chunk_summary(chunks: list[str]) -> dict:
    """Return basic stats about a chunk list (for debugging / logging)."""
    if not chunks:
        return {"count": 0, "avg_words": 0, "total_words": 0}
    word_counts = [len(c.split()) for c in chunks]
    return {
        "count"      : len(chunks),
        "avg_words"  : round(sum(word_counts) / len(word_counts), 1),
        "total_words": sum(word_counts),
        "min_words"  : min(word_counts),
        "max_words"  : max(word_counts),
    }
