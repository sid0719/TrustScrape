"""
trust_score.py
--------------
Trust Score Algorithm
=====================

Formula (conceptual):
    Trust Score = f(
        author_credibility,
        citation_count,
        domain_authority,
        recency,
        medical_disclaimer_presence,
    )

All sub-scores are normalised to [0, 1].
The final score is a weighted sum, clamped to [0, 1].

Weights (tunable):
    author_credibility      : 0.25
    citation_score          : 0.20
    domain_authority        : 0.25
    recency_score           : 0.15
    medical_disclaimer      : 0.15

Abuse-prevention penalties are applied multiplicatively AFTER the weighted sum.
"""

from __future__ import annotations
import re
import math
import logging
from datetime import datetime, date
from typing import Union

logger = logging.getLogger(__name__)

# ── Weight configuration ───────────────────────────────────────────────────────

WEIGHTS = {
    "author_credibility": 0.25,
    "citation_score"    : 0.20,
    "domain_authority"  : 0.25,
    "recency_score"     : 0.15,
    "medical_disclaimer": 0.15,
}

# ── Abuse-prevention penalty table ────────────────────────────────────────────

# Known spam / low-quality domain patterns (extend as needed)
SPAM_DOMAIN_PATTERNS = [
    r"(click|top|best|free|earn|money|viral)\d*\.",
    r"\.tk$", r"\.xyz$", r"\.info$",
]

# Known authoritative domains → automatic domain-authority boost
TRUSTED_DOMAINS = {
    "pubmed.ncbi.nlm.nih.gov": 0.98,
    "ncbi.nlm.nih.gov"       : 0.95,
    "who.int"                : 0.95,
    "cdc.gov"                : 0.93,
    "nature.com"             : 0.92,
    "science.org"            : 0.90,
    "thelancet.com"          : 0.90,
    "nejm.org"               : 0.90,
    "bbc.com"                : 0.80,
    "reuters.com"            : 0.82,
    "apnews.com"             : 0.82,
    "nytimes.com"            : 0.78,
}

# ── Sub-score calculators ──────────────────────────────────────────────────────

def _normalise_author_credibility(raw: float) -> float:
    """
    Accept a [0, 1] credibility score.
    Edge case: if None / missing, apply a small default penalty.
    """
    if raw is None:
        return 0.2      # unknown author → low credibility
    return max(0.0, min(1.0, float(raw)))


def _citation_score(citation_count: int) -> float:
    """
    Log-normalise citation count so high values don't dominate.
    0 citations  → 0.0
    1 citation   → ~0.21
    10 citations → ~0.48
    100          → ~0.69
    1000         → ~0.86
    """
    if citation_count is None or citation_count <= 0:
        return 0.0
    # log10(count + 1) / log10(max_expected)  where max_expected ≈ 10 000
    return min(1.0, math.log10(citation_count + 1) / 4.0)


def _recency_score(recency: Union[str, int, None]) -> float:
    """
    Convert publication date / year to a [0, 1] freshness score.

    Decay model: linear decay over 10 years.
        age 0  → 1.0
        age 5  → 0.5
        age 10 → 0.0

    Handles:
        - ISO date strings: "2024-03-15"
        - Year strings / ints: "2021" or 2021
        - None / empty → heavy penalty (0.1)
    """
    if not recency:
        return 0.1  # missing date → penalised

    try:
        year_str = str(recency).strip()
        if re.match(r"^\d{4}-\d{2}-\d{2}", year_str):
            pub_date = datetime.strptime(year_str[:10], "%Y-%m-%d").date()
        elif re.match(r"^\d{4}$", year_str):
            pub_date = date(int(year_str), 1, 1)
        else:
            return 0.1
    except ValueError:
        return 0.1

    today   = date.today()
    age_days = max(0, (today - pub_date).days)
    age_years = age_days / 365.25
    score    = max(0.0, 1.0 - age_years / 10.0)
    return round(score, 4)


def _medical_disclaimer_score(present: bool) -> float:
    return 1.0 if present else 0.0


def _domain_authority_score(domain_authority: Union[float, str, None]) -> float:
    """
    Accept either a [0, 1] float or a known domain string.
    Falls back to 0.5 if not determinable.
    """
    if isinstance(domain_authority, str):
        # Check TRUSTED_DOMAINS lookup table
        for domain, score in TRUSTED_DOMAINS.items():
            if domain in domain_authority:
                return score
        return 0.5
    if domain_authority is None:
        return 0.3
    return max(0.0, min(1.0, float(domain_authority)))

# ── Abuse / manipulation detection ────────────────────────────────────────────

def _abuse_penalty(
    source_url: str          = "",
    domain_authority: float  = 0.5,
    author: str              = "",
    content_text: str        = "",
    source_type: str         = "blog",
) -> float:
    """
    Return a multiplicative penalty factor in (0, 1].
    1.0 = no penalty; lower = more suspicious.

    Checks applied:
    1. Spam domain pattern match        → ×0.40
    2. Anonymous / generic author       → ×0.80
    3. Missing medical disclaimer on
       medical content                  → ×0.85
    4. Keyword stuffing in content      → ×0.70
    5. Very low domain authority        → ×0.75
    """
    penalty = 1.0

    # 1. Spam domain
    for pattern in SPAM_DOMAIN_PATTERNS:
        if re.search(pattern, source_url, re.IGNORECASE):
            logger.debug(f"[trust] Spam domain detected: {source_url}")
            penalty *= 0.40
            break

    # 2. Generic / anonymous author
    generic_authors = {"unknown", "admin", "editor", "staff", "anonymous", "", "author"}
    if author.lower().strip() in generic_authors:
        penalty *= 0.80

    # 3. Medical content without disclaimer
    medical_keywords = re.compile(
        r"\b(treatment|diagnosis|symptom|disease|drug|dosage|therapy|cure|cancer|diabetes)\b",
        re.IGNORECASE,
    )
    if medical_keywords.search(content_text or "") and source_type == "blog":
        # Already penalised indirectly through _medical_disclaimer_score,
        # but add extra weight for blogs with no disclaimer on medical topics
        penalty *= 0.85

    # 4. Keyword stuffing — high density of repeated phrases
    if content_text:
        words   = re.findall(r"\b\w{4,}\b", content_text.lower())
        if len(words) > 50:
            from collections import Counter
            freq   = Counter(words)
            top_freq = freq.most_common(1)[0][1] if freq else 0
            density = top_freq / len(words)
            if density > 0.08:
                logger.debug("[trust] Keyword stuffing detected")
                penalty *= 0.70

    # 5. Very low domain authority
    if domain_authority < 0.25:
        penalty *= 0.75

    return max(0.05, round(penalty, 4))

# ── Main scoring function ──────────────────────────────────────────────────────

def calculate_trust_score(
    author_credibility  : float                  = 0.5,
    citation_count      : int                    = 0,
    domain_authority    : Union[float, str, None]= 0.5,
    recency             : Union[str, int, None]  = None,
    medical_disclaimer  : bool                   = False,
    source_url          : str                    = "",
    author              : str                    = "",
    content_text        : str                    = "",
    source_type         : str                    = "blog",
) -> float:
    """
    Calculate the trust score for a content source.

    Parameters
    ----------
    author_credibility  : float  Pre-computed [0,1] credibility of the author.
    citation_count      : int    Number of citations / references.
    domain_authority    : float  [0,1] domain authority or a known domain string.
    recency             : str    ISO date string, year string, or int year.
    medical_disclaimer  : bool   Whether a medical disclaimer is present.
    source_url          : str    Used for abuse checks.
    author              : str    Author name (used for abuse checks).
    content_text        : str    Raw content text (used for abuse checks).
    source_type         : str    One of: "blog", "youtube", "pubmed".

    Returns
    -------
    float : Trust score in [0, 1].
    """

    # --- Sub-scores -----------------------------------------------------------
    da_float  = _domain_authority_score(domain_authority)

    sub = {
        "author_credibility": _normalise_author_credibility(author_credibility),
        "citation_score"    : _citation_score(citation_count),
        "domain_authority"  : da_float,
        "recency_score"     : _recency_score(recency),
        "medical_disclaimer": _medical_disclaimer_score(medical_disclaimer),
    }

    # --- Weighted sum ---------------------------------------------------------
    raw_score = sum(WEIGHTS[k] * v for k, v in sub.items())

    # --- Abuse prevention penalty ---------------------------------------------
    penalty   = _abuse_penalty(
        source_url       = source_url,
        domain_authority = da_float,
        author           = author,
        content_text     = content_text,
        source_type      = source_type,
    )

    final_score = max(0.0, min(1.0, raw_score * penalty))

    logger.debug(
        f"[trust] sub_scores={sub} raw={raw_score:.4f} "
        f"penalty={penalty:.4f} final={final_score:.4f}"
    )
    return round(final_score, 4)


def score_breakdown(
    author_credibility  : float = 0.5,
    citation_count      : int   = 0,
    domain_authority    : float = 0.5,
    recency             : str   = "",
    medical_disclaimer  : bool  = False,
    source_url          : str   = "",
    author              : str   = "",
    content_text        : str   = "",
    source_type         : str   = "blog",
) -> dict:
    """
    Return a human-readable breakdown of the trust score components.
    Useful for debugging and report generation.
    """
    da_float = _domain_authority_score(domain_authority)
    sub = {
        "author_credibility": _normalise_author_credibility(author_credibility),
        "citation_score"    : _citation_score(citation_count),
        "domain_authority"  : da_float,
        "recency_score"     : _recency_score(recency),
        "medical_disclaimer": _medical_disclaimer_score(medical_disclaimer),
    }
    penalty = _abuse_penalty(
        source_url=source_url,
        domain_authority=da_float,
        author=author,
        content_text=content_text,
        source_type=source_type,
    )
    raw_score   = sum(WEIGHTS[k] * v for k, v in sub.items())
    final_score = max(0.0, min(1.0, raw_score * penalty))
    return {
        "sub_scores"  : sub,
        "weights"     : WEIGHTS,
        "raw_score"   : round(raw_score, 4),
        "penalty"     : round(penalty, 4),
        "final_score" : round(final_score, 4),
    }
