"""
tests/test_all.py
-----------------
Unit tests for the multi-source scraping pipeline.

Run:
    pytest tests/ -v --tb=short
    pytest tests/ -v --cov=. --cov-report=term-missing
"""

import sys
import os
import pytest
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

# ══════════════════════════════════════════════════════════════════════════════
# utils/chunking.py
# ══════════════════════════════════════════════════════════════════════════════

from utils.chunking import chunk_text, chunk_summary


class TestChunking:

    def test_empty_text_returns_empty_list(self):
        assert chunk_text("") == []
        assert chunk_text("   ") == []

    def test_short_text_returns_single_chunk(self):
        text   = "This is a short sentence with enough characters."
        chunks = chunk_text(text)
        assert isinstance(chunks, list)
        assert len(chunks) == 1

    def test_paragraph_split(self):
        text   = "Paragraph one with enough content and words.\n\nParagraph two has more detailed text here to read."
        chunks = chunk_text(text, strategy="paragraph")
        assert len(chunks) >= 1

    def test_fixed_chunking_respects_word_limit(self):
        words  = " ".join(["word"] * 600)
        chunks = chunk_text(words, strategy="fixed")
        for chunk in chunks:
            assert len(chunk.split()) <= 220   # window + small buffer

    def test_sentence_chunking(self):
        text   = "First sentence here. Second sentence here. Third one too. Fourth here. Fifth done."
        chunks = chunk_text(text, strategy="sentence")
        assert len(chunks) >= 1

    def test_max_chunks_limit(self):
        text   = "\n\n".join([f"Paragraph {i} with enough text content." for i in range(100)])
        chunks = chunk_text(text, max_chunks=10)
        assert len(chunks) <= 10

    def test_chunk_summary(self):
        chunks  = ["Hello world", "Another sentence here with words"]
        summary = chunk_summary(chunks)
        assert summary["count"] == 2
        assert "avg_words" in summary
        assert "total_words" in summary

    def test_auto_strategy_chooses_paragraph_for_newline_text(self):
        text = (
            "Paragraph one contains enough words to pass the minimum character threshold.\n\n"
            "Paragraph two also has enough text content to be a valid standalone chunk.\n\n"
            "Paragraph three is the final one and it also has enough content here."
        )
        chunks = chunk_text(text, strategy="auto")
        assert len(chunks) >= 2


# ══════════════════════════════════════════════════════════════════════════════
# utils/tagging.py
# ══════════════════════════════════════════════════════════════════════════════

from utils.tagging import extract_topic_tags


class TestTagging:

    def test_empty_text_returns_empty(self):
        assert extract_topic_tags("") == []

    def test_returns_list(self):
        tags = extract_topic_tags("Machine learning and artificial intelligence in healthcare.")
        assert isinstance(tags, list)

    def test_respects_top_n(self):
        text = " ".join(["artificial intelligence machine learning data science"] * 20)
        tags = extract_topic_tags(text, top_n=3)
        assert len(tags) <= 3

    def test_extra_keywords_merged(self):
        tags = extract_topic_tags("Some text about medicine.", extra_keywords=["Oncology", "Cancer"])
        lower_tags = [t.lower() for t in tags]
        assert any("oncology" in t or "cancer" in t for t in lower_tags)

    def test_deduplication(self):
        text = "machine learning machine learning machine learning data data data"
        tags = extract_topic_tags(text, top_n=10)
        lower = [t.lower() for t in tags]
        assert len(lower) == len(set(lower))


# ══════════════════════════════════════════════════════════════════════════════
# scoring/trust_score.py
# ══════════════════════════════════════════════════════════════════════════════

from scoring.trust_score import calculate_trust_score, score_breakdown


class TestTrustScore:

    def test_score_in_valid_range(self):
        score = calculate_trust_score()
        assert 0.0 <= score <= 1.0

    def test_high_credibility_pubmed(self):
        score = calculate_trust_score(
            author_credibility = 0.95,
            citation_count     = 500,
            domain_authority   = 0.98,
            recency            = "2024-01-01",
            medical_disclaimer = True,
            source_type        = "pubmed",
        )
        assert score > 0.7, f"Expected high score for PubMed, got {score}"

    def test_low_credibility_spam_blog(self):
        score = calculate_trust_score(
            author_credibility = 0.1,
            citation_count     = 0,
            domain_authority   = 0.05,
            recency            = "2010-01-01",
            medical_disclaimer = False,
            source_url         = "https://earnmoney999.tk/blog",
            author             = "unknown",
            source_type        = "blog",
        )
        assert score < 0.35, f"Expected low score for spam blog, got {score}"

    def test_missing_date_penalised(self):
        score_no_date = calculate_trust_score(recency=None)
        score_recent  = calculate_trust_score(recency="2024-06-01")
        assert score_recent > score_no_date

    def test_medical_disclaimer_improves_score(self):
        base   = calculate_trust_score(medical_disclaimer=False)
        with_d = calculate_trust_score(medical_disclaimer=True)
        assert with_d > base

    def test_citation_count_improves_score(self):
        low  = calculate_trust_score(citation_count=0)
        high = calculate_trust_score(citation_count=1000)
        assert high > low

    def test_score_breakdown_structure(self):
        bd = score_breakdown(
            author_credibility = 0.7,
            citation_count     = 10,
            domain_authority   = 0.6,
            recency            = "2023-09-15",
            medical_disclaimer = True,
        )
        assert "sub_scores" in bd
        assert "weights" in bd
        assert "raw_score" in bd
        assert "penalty" in bd
        assert "final_score" in bd
        assert 0.0 <= bd["final_score"] <= 1.0

    def test_spam_domain_penalty_applied(self):
        clean = calculate_trust_score(
            source_url       = "https://nature.com/article/123",
            domain_authority = 0.92,
            author           = "Jane Smith",
        )
        spam  = calculate_trust_score(
            source_url       = "https://clickbait999.tk/post",
            domain_authority = 0.1,
            author           = "unknown",
        )
        assert clean > spam

    def test_anonymous_author_penalty(self):
        named   = calculate_trust_score(author="Jane Smith")
        anon    = calculate_trust_score(author="unknown")
        assert named > anon

    def test_multiple_authors_average(self):
        """
        Edge case: when multiple authors are present the caller should pass
        the average credibility. Verify the score still falls in [0, 1].
        """
        avg_credibility = (0.9 + 0.7 + 0.5) / 3
        score = calculate_trust_score(author_credibility=avg_credibility)
        assert 0.0 <= score <= 1.0

    def test_very_old_article_recency_penalty(self):
        old    = calculate_trust_score(recency="2005-01-01")
        recent = calculate_trust_score(recency="2024-01-01")
        assert recent > old

    def test_all_zero_inputs(self):
        score = calculate_trust_score(
            author_credibility = 0.0,
            citation_count     = 0,
            domain_authority   = 0.0,
            recency            = None,
            medical_disclaimer = False,
        )
        assert score >= 0.0

    def test_all_perfect_inputs(self):
        score = calculate_trust_score(
            author_credibility = 1.0,
            citation_count     = 10000,
            domain_authority   = 1.0,
            recency            = "2025-01-01",
            medical_disclaimer = True,
        )
        assert score <= 1.0


# ══════════════════════════════════════════════════════════════════════════════
# Scraper helpers (unit-testable without network calls)
# ══════════════════════════════════════════════════════════════════════════════

from scraper.blog_scraper    import _extract_domain, _has_medical_disclaimer
from scraper.youtube_scraper import _extract_video_id
from scraper.pubmed_scraper  import _extract_pmid


class TestBlogHelpers:

    def test_extract_domain(self):
        assert _extract_domain("https://www.example.com/path/page") == "example.com"
        assert _extract_domain("https://sub.domain.org/") == "sub.domain.org"

    def test_medical_disclaimer_detected(self):
        text = "This article is for informational purposes only. Consult a doctor."
        assert _has_medical_disclaimer(text) is True

    def test_no_medical_disclaimer(self):
        text = "This is a blog post about technology and software."
        assert _has_medical_disclaimer(text) is False


class TestYouTubeHelpers:

    def test_standard_watch_url(self):
        assert _extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_short_url(self):
        assert _extract_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_embed_url(self):
        assert _extract_video_id("https://www.youtube.com/embed/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_invalid_url(self):
        assert _extract_video_id("https://example.com/notayoutube") is None


class TestPubMedHelpers:

    def test_full_url(self):
        assert _extract_pmid("https://pubmed.ncbi.nlm.nih.gov/37952861/") == "37952861"

    def test_old_url_format(self):
        assert _extract_pmid("https://www.ncbi.nlm.nih.gov/pubmed/12345678") == "12345678"

    def test_raw_pmid(self):
        assert _extract_pmid("12345678") == "12345678"

    def test_invalid_input(self):
        assert _extract_pmid("not-a-pmid") is None
