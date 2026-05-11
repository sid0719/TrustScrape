"""
blog_scraper.py
---------------
Scrapes structured content from blog post URLs.
Uses requests + BeautifulSoup for HTML parsing and newspaper3k as a fallback.
"""

import requests
from bs4 import BeautifulSoup
from datetime import datetime
import re
import logging
from typing import Optional
from utils.tagging import extract_topic_tags
from utils.chunking import chunk_text
from scoring.trust_score import calculate_trust_score

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# ── Helpers ────────────────────────────────────────────────────────────────────

def _get_soup(url: str) -> Optional[BeautifulSoup]:
    """Fetch a page and return a BeautifulSoup object, or None on failure."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        return BeautifulSoup(resp.text, "html.parser")
    except Exception as exc:
        logger.error(f"[blog] Failed to fetch {url}: {exc}")
        return None


def _extract_author(soup: BeautifulSoup) -> str:
    """Try multiple common meta / markup patterns to find the author."""
    # 1. JSON-LD structured data
    for script in soup.find_all("script", {"type": "application/ld+json"}):
        try:
            import json
            data = json.loads(script.string or "")
            if isinstance(data, list):
                data = data[0]
            author = data.get("author")
            if isinstance(author, dict):
                return author.get("name", "Unknown")
            if isinstance(author, str) and author:
                return author
        except Exception:
            pass

    # 2. Common meta tags
    for attr in [
        {"name": "author"},
        {"property": "article:author"},
        {"name": "twitter:creator"},
    ]:
        tag = soup.find("meta", attr)
        if tag and tag.get("content"):
            return tag["content"].strip()

    # 3. Common HTML patterns
    for selector in [
        "span.author", "a.author", "p.author",
        '[class*="author"]', '[rel="author"]',
        "span.byline", "div.byline",
    ]:
        tag = soup.select_one(selector)
        if tag:
            text = tag.get_text(strip=True)
            if text:
                return re.sub(r"^(by|author[:\s])", "", text, flags=re.IGNORECASE).strip()

    return "Unknown"


def _extract_date(soup: BeautifulSoup) -> str:
    """Extract publication date, returning ISO-formatted string or empty string."""
    # 1. <time> element
    time_tag = soup.find("time")
    if time_tag:
        dt = time_tag.get("datetime") or time_tag.get_text(strip=True)
        if dt:
            return dt[:10]   # keep YYYY-MM-DD

    # 2. Meta tags
    for attr in [
        {"property": "article:published_time"},
        {"name": "pubdate"},
        {"name": "date"},
        {"itemprop": "datePublished"},
    ]:
        tag = soup.find("meta", attr)
        if tag and tag.get("content"):
            return tag["content"][:10]

    return ""


def _extract_title(soup: BeautifulSoup) -> str:
    og = soup.find("meta", {"property": "og:title"})
    if og and og.get("content"):
        return og["content"].strip()
    title_tag = soup.find("title")
    return title_tag.get_text(strip=True) if title_tag else "Untitled"


def _extract_body_text(soup: BeautifulSoup) -> str:
    """
    Remove boilerplate (nav, footer, ads, scripts, styles) then return
    the clean body text of the article.
    """
    for tag in soup(["script", "style", "nav", "footer", "header",
                     "aside", "form", "noscript", "iframe", "advertisement"]):
        tag.decompose()

    # Prefer common article containers
    for selector in ["article", "main", '[class*="post-content"]',
                     '[class*="article-body"]', '[class*="entry-content"]']:
        container = soup.select_one(selector)
        if container:
            return container.get_text(separator="\n", strip=True)

    return soup.get_text(separator="\n", strip=True)


def _detect_language(text: str) -> str:
    """Lightweight language detection without heavy dependencies."""
    try:
        from langdetect import detect
        return detect(text[:500])
    except Exception:
        return "en"


def _extract_domain(url: str) -> str:
    match = re.search(r"https?://(?:www\.)?([^/]+)", url)
    return match.group(1) if match else url


def _has_medical_disclaimer(text: str) -> bool:
    patterns = [
        r"not medical advice",
        r"consult (a|your) (doctor|physician|healthcare)",
        r"medical disclaimer",
        r"for informational purposes only",
    ]
    lower = text.lower()
    return any(re.search(p, lower) for p in patterns)

# ── Public API ─────────────────────────────────────────────────────────────────

def scrape_blog(url: str) -> Optional[dict]:
    """
    Scrape a single blog post URL and return a structured JSON-ready dict.

    Returns None if the page cannot be fetched.
    """
    logger.info(f"[blog] Scraping: {url}")
    soup = _get_soup(url)
    if soup is None:
        return None

    title       = _extract_title(soup)
    author      = _extract_author(soup)
    pub_date    = _extract_date(soup)
    body_text   = _extract_body_text(soup)
    language    = _detect_language(body_text)
    topic_tags  = extract_topic_tags(f"{title} {body_text}")
    chunks      = chunk_text(body_text)
    domain      = _extract_domain(url)
    has_disclaimer = _has_medical_disclaimer(body_text)

    trust_score = calculate_trust_score(
        author_credibility  = 0.5 if author != "Unknown" else 0.2,
        citation_count      = 0,          # blogs rarely expose this
        domain_authority    = 0.5,        # neutral default; override with Moz/Ahrefs API
        recency             = pub_date,
        medical_disclaimer  = has_disclaimer,
        source_type         = "blog",
    )

    return {
        "source_url"     : url,
        "source_type"    : "blog",
        "title"          : title,
        "author"         : author,
        "published_date" : pub_date,
        "language"       : language,
        "region"         : "",            # not reliably extractable from HTML
        "topic_tags"     : topic_tags,
        "trust_score"    : round(trust_score, 4),
        "content_chunks" : chunks,
    }


def scrape_blogs(urls: list[str]) -> list[dict]:
    """Scrape a list of blog URLs and return a list of structured records."""
    results = []
    for url in urls:
        record = scrape_blog(url)
        if record:
            results.append(record)
        else:
            logger.warning(f"[blog] Skipped (failed): {url}")
    return results
