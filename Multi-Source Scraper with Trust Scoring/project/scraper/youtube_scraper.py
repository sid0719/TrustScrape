"""
youtube_scraper.py
------------------
Scrapes structured content from YouTube video URLs.

Requires:
    YOUTUBE_API_KEY environment variable (YouTube Data API v3)
    pip install youtube-transcript-api google-api-python-client

Transcript is fetched with youtube-transcript-api (no API key needed).
Metadata (channel, publish date, description, tags) uses the YouTube Data API v3.
"""

import os
import re
import logging
from typing import Optional
from utils.tagging import extract_topic_tags
from utils.chunking import chunk_text
from scoring.trust_score import calculate_trust_score

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Helpers ────────────────────────────────────────────────────────────────────

def _extract_video_id(url: str) -> Optional[str]:
    """Extract YouTube video ID from various URL formats."""
    patterns = [
        r"(?:v=|youtu\.be/|embed/|shorts/)([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def _fetch_metadata(video_id: str) -> dict:
    """
    Fetch video metadata from the YouTube Data API v3.
    Returns an empty dict if the API key is missing or the request fails.
    """
    api_key = os.getenv("YOUTUBE_API_KEY", "")
    if not api_key:
        logger.warning("[youtube] YOUTUBE_API_KEY not set — metadata unavailable.")
        return {}

    try:
        from googleapiclient.discovery import build
        youtube = build("youtube", "v3", developerKey=api_key)
        response = (
            youtube.videos()
            .list(part="snippet,statistics", id=video_id)
            .execute()
        )
        items = response.get("items", [])
        if not items:
            return {}
        snippet    = items[0].get("snippet", {})
        statistics = items[0].get("statistics", {})
        return {
            "title"        : snippet.get("title", "Untitled"),
            "channel"      : snippet.get("channelTitle", "Unknown"),
            "published_at" : snippet.get("publishedAt", "")[:10],
            "description"  : snippet.get("description", ""),
            "tags"         : snippet.get("tags", []),
            "view_count"   : int(statistics.get("viewCount", 0)),
            "like_count"   : int(statistics.get("likeCount", 0)),
            "comment_count": int(statistics.get("commentCount", 0)),
        }
    except Exception as exc:
        logger.error(f"[youtube] Metadata fetch failed for {video_id}: {exc}")
        return {}


def _fetch_transcript(video_id: str) -> str:
    """
    Fetch the auto-generated or manual transcript for a YouTube video.
    Returns empty string if unavailable.
    """
    try:
        from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=["en", "en-US"])
        return " ".join(segment["text"] for segment in transcript_list)
    except Exception as exc:
        logger.warning(f"[youtube] Transcript unavailable for {video_id}: {exc}")
        return ""


def _detect_language(text: str) -> str:
    try:
        from langdetect import detect
        return detect(text[:500])
    except Exception:
        return "en"


def _has_medical_disclaimer(text: str) -> bool:
    patterns = [
        r"not medical advice",
        r"consult (a|your) (doctor|physician)",
        r"medical disclaimer",
        r"for informational purposes only",
    ]
    lower = text.lower()
    return any(re.search(p, lower) for p in patterns)


def _estimate_domain_authority(channel: str, view_count: int) -> float:
    """
    Heuristic channel authority score based on view count.
    Replace with a real authority database for production use.
    """
    if view_count > 1_000_000:
        return 0.85
    if view_count > 100_000:
        return 0.65
    if view_count > 10_000:
        return 0.45
    return 0.25

# ── Public API ─────────────────────────────────────────────────────────────────

def scrape_youtube(url: str) -> Optional[dict]:
    """
    Scrape a single YouTube video and return a structured JSON-ready dict.
    Returns None if the video ID cannot be extracted.
    """
    logger.info(f"[youtube] Scraping: {url}")

    video_id = _extract_video_id(url)
    if not video_id:
        logger.error(f"[youtube] Cannot extract video ID from: {url}")
        return None

    meta       = _fetch_metadata(video_id)
    transcript = _fetch_transcript(video_id)

    title       = meta.get("title", "Untitled")
    channel     = meta.get("channel", "Unknown")
    pub_date    = meta.get("published_at", "")
    description = meta.get("description", "")
    view_count  = meta.get("view_count", 0)
    api_tags    = meta.get("tags", [])

    # Combine description + transcript for tagging / chunking
    full_text   = f"{title}\n{description}\n{transcript}".strip()
    language    = _detect_language(full_text or description)
    topic_tags  = extract_topic_tags(full_text) if full_text else api_tags[:10]
    chunks      = chunk_text(transcript) if transcript else [description]

    domain_auth = _estimate_domain_authority(channel, view_count)
    has_disclaimer = _has_medical_disclaimer(full_text)

    trust_score = calculate_trust_score(
        author_credibility  = 0.6 if channel != "Unknown" else 0.2,
        citation_count      = 0,
        domain_authority    = domain_auth,
        recency             = pub_date,
        medical_disclaimer  = has_disclaimer,
        source_type         = "youtube",
    )

    return {
        "source_url"     : url,
        "source_type"    : "youtube",
        "title"          : title,
        "author"         : channel,
        "published_date" : pub_date,
        "language"       : language,
        "region"         : "",
        "topic_tags"     : topic_tags,
        "trust_score"    : round(trust_score, 4),
        "content_chunks" : chunks,
        # Extra YouTube-specific metadata
        "view_count"     : view_count,
        "like_count"     : meta.get("like_count", 0),
        "has_transcript" : bool(transcript),
    }


def scrape_youtube_videos(urls: list[str]) -> list[dict]:
    """Scrape a list of YouTube URLs and return structured records."""
    results = []
    for url in urls:
        record = scrape_youtube(url)
        if record:
            results.append(record)
        else:
            logger.warning(f"[youtube] Skipped (failed): {url}")
    return results
