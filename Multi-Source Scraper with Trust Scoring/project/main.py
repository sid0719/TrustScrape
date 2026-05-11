"""
main.py
-------
Multi-Source Data Scraping Pipeline — Orchestrator

Usage:
    # Run with default sample URLs
    python main.py

    # Run with custom URLs (edit SOURCES below or pass via CLI)
    python main.py --blogs url1 url2 url3 \
                   --youtube url1 url2 \
                   --pubmed pmid_or_url

    # Run a trust score breakdown for a single record
    python main.py --score-only
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from datetime import datetime

# ── Setup path so sub-packages resolve correctly ───────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from scraper.blog_scraper    import scrape_blogs
from scraper.youtube_scraper import scrape_youtube_videos
from scraper.pubmed_scraper  import scrape_pubmed_articles
from scoring.trust_score     import score_breakdown

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt = "%H:%M:%S",
)
logger = logging.getLogger("main")

OUTPUT_DIR = Path(__file__).parent / "output"

# ── Default sample sources (edit these) ───────────────────────────────────────

DEFAULT_SOURCES = {
    "blogs": [
        "https://towardsdatascience.com/a-beginners-guide-to-web-scraping-with-python-97294aabdf4e",
        "https://realpython.com/beautiful-soup-web-scraper-python/",
        "https://www.dataquest.io/blog/web-scraping-python-using-beautiful-soup/",
    ],
    "youtube": [
        "https://www.youtube.com/watch?v=XVv6mJpFOb0",   # Web Scraping with Python
        "https://www.youtube.com/watch?v=ng2o98k983k",   # Python Requests Tutorial
    ],
    "pubmed": [
        "https://pubmed.ncbi.nlm.nih.gov/37952861/",     # Example PMID
    ],
}

# ── Helpers ────────────────────────────────────────────────────────────────────

def _save_json(data: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    logger.info(f"Saved {len(data)} record(s) → {path}")


def _print_summary(records: list[dict], source_type: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {source_type.upper()} — {len(records)} record(s)")
    print(f"{'='*60}")
    for rec in records:
        print(f"  ✓ {rec.get('title', rec.get('source_url', ''))[:70]}")
        print(f"    Author      : {rec.get('author', 'N/A')}")
        print(f"    Published   : {rec.get('published_date', 'N/A')}")
        print(f"    Trust Score : {rec.get('trust_score', 'N/A')}")
        print(f"    Tags        : {', '.join(rec.get('topic_tags', [])[:5])}")
        print(f"    Chunks      : {len(rec.get('content_chunks', []))}")
        print()

# ── Pipeline ───────────────────────────────────────────────────────────────────

def run_pipeline(sources: dict) -> dict[str, list[dict]]:
    """
    Run the full scraping pipeline across all source types.

    Returns:
        Dict with keys "blogs", "youtube", "pubmed", each containing
        a list of structured records.
    """
    results = {}

    # ── Blogs ──────────────────────────────────────────────────────────────────
    if sources.get("blogs"):
        logger.info(f"Scraping {len(sources['blogs'])} blog(s)…")
        blogs = scrape_blogs(sources["blogs"])
        results["blogs"] = blogs
        _save_json(blogs, OUTPUT_DIR / "blogs.json")
        _print_summary(blogs, "blogs")

    # ── YouTube ────────────────────────────────────────────────────────────────
    if sources.get("youtube"):
        logger.info(f"Scraping {len(sources['youtube'])} YouTube video(s)…")
        videos = scrape_youtube_videos(sources["youtube"])
        results["youtube"] = videos
        _save_json(videos, OUTPUT_DIR / "youtube.json")
        _print_summary(videos, "youtube")

    # ── PubMed ─────────────────────────────────────────────────────────────────
    if sources.get("pubmed"):
        logger.info(f"Scraping {len(sources['pubmed'])} PubMed article(s)…")
        articles = scrape_pubmed_articles(sources["pubmed"])
        results["pubmed"] = articles
        _save_json(articles, OUTPUT_DIR / "pubmed.json")
        _print_summary(articles, "pubmed")

    # ── Consolidated output ────────────────────────────────────────────────────
    all_records = []
    for records in results.values():
        all_records.extend(records)

    consolidated = {
        "generated_at"  : datetime.utcnow().isoformat() + "Z",
        "total_records" : len(all_records),
        "sources"       : results,
    }
    _save_json([consolidated], OUTPUT_DIR / "scraped_data.json")

    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE — {len(all_records)} total records")
    print(f"  Output directory: {OUTPUT_DIR.resolve()}")
    print(f"{'='*60}\n")

    return results

# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-source scraping pipeline with trust scoring."
    )
    parser.add_argument(
        "--blogs", nargs="+", metavar="URL",
        help="Blog post URLs to scrape (default: sample set)",
    )
    parser.add_argument(
        "--youtube", nargs="+", metavar="URL",
        help="YouTube video URLs to scrape (default: sample set)",
    )
    parser.add_argument(
        "--pubmed", nargs="+", metavar="URL_OR_PMID",
        help="PubMed URLs or PMIDs to scrape (default: sample set)",
    )
    parser.add_argument(
        "--score-only", action="store_true",
        help="Print a sample trust score breakdown and exit.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.score_only:
        breakdown = score_breakdown(
            author_credibility = 0.75,
            citation_count     = 42,
            domain_authority   = 0.68,
            recency            = "2024-06-01",
            medical_disclaimer = True,
            source_url         = "https://example.com/article",
            author             = "Jane Smith",
            source_type        = "blog",
        )
        print(json.dumps(breakdown, indent=2))
        sys.exit(0)

    sources = {
        "blogs"  : args.blogs   or DEFAULT_SOURCES["blogs"],
        "youtube": args.youtube or DEFAULT_SOURCES["youtube"],
        "pubmed" : args.pubmed  or DEFAULT_SOURCES["pubmed"],
    }

    run_pipeline(sources)
