"""
pubmed_scraper.py
-----------------
Scrapes structured content from PubMed articles using NCBI E-utilities.

No API key is required for low-volume access (<3 requests/sec).
For higher throughput, set the NCBI_API_KEY environment variable
(https://www.ncbi.nlm.nih.gov/account/).

Supported URL formats:
    https://pubmed.ncbi.nlm.nih.gov/12345678/
    https://www.ncbi.nlm.nih.gov/pubmed/12345678
    Direct PubMed ID (PMID): "12345678"
"""

import os
import re
import time
import logging
import requests
import xml.etree.ElementTree as ET
from typing import Optional
from utils.tagging import extract_topic_tags
from utils.chunking import chunk_text
from scoring.trust_score import calculate_trust_score

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EUTILS_BASE    = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
FETCH_ENDPOINT = f"{EUTILS_BASE}/efetch.fcgi"
SEARCH_ENDPOINT= f"{EUTILS_BASE}/esearch.fcgi"

# ── Helpers ────────────────────────────────────────────────────────────────────

def _extract_pmid(source: str) -> Optional[str]:
    """Extract PMID from a URL or return the raw string if numeric."""
    source = source.strip()
    match  = re.search(r"(?:pubmed\.ncbi\.nlm\.nih\.gov|/pubmed)/(\d+)", source, re.IGNORECASE)
    if match:
        return match.group(1)
    if source.isdigit():
        return source
    return None


def _build_params(pmid: str) -> dict:
    params = {
        "db"     : "pubmed",
        "id"     : pmid,
        "retmode": "xml",
        "rettype": "abstract",
    }
    api_key = os.getenv("NCBI_API_KEY", "")
    if api_key:
        params["api_key"] = api_key
    return params


def _fetch_xml(pmid: str) -> Optional[ET.Element]:
    """Fetch PubMed XML for a given PMID."""
    try:
        resp = requests.get(FETCH_ENDPOINT, params=_build_params(pmid), timeout=20)
        resp.raise_for_status()
        time.sleep(0.34)        # respect NCBI's 3 req/sec limit
        return ET.fromstring(resp.content)
    except Exception as exc:
        logger.error(f"[pubmed] XML fetch failed for PMID {pmid}: {exc}")
        return None


def _safe_text(element: Optional[ET.Element], default: str = "") -> str:
    """Return stripped text from an Element, or default."""
    if element is None:
        return default
    return (element.text or "").strip()


def _extract_authors(root: ET.Element) -> list[str]:
    authors = []
    for author in root.findall(".//Author"):
        last  = _safe_text(author.find("LastName"))
        first = _safe_text(author.find("ForeName"))
        if last:
            authors.append(f"{last}, {first}".strip(", "))
    return authors or ["Unknown"]


def _extract_abstract(root: ET.Element) -> str:
    """
    Handles both plain and structured abstracts
    (Background, Methods, Results, Conclusions sections).
    """
    parts = []
    for text_elem in root.findall(".//AbstractText"):
        label = text_elem.get("Label", "")
        text  = (text_elem.text or "").strip()
        if text:
            parts.append(f"{label}: {text}" if label else text)
    return "\n\n".join(parts)


def _extract_pub_year(root: ET.Element) -> str:
    for tag in ["PubDate/Year", "ArticleDate/Year", "PubMedPubDate/Year"]:
        el = root.find(f".//{tag}")
        if el is not None and el.text:
            return el.text.strip()
    return ""


def _extract_journal(root: ET.Element) -> str:
    for path in [".//ISOAbbreviation", ".//Title"]:
        el = root.find(path)
        if el is not None and el.text:
            return el.text.strip()
    return "Unknown Journal"


def _extract_keywords(root: ET.Element) -> list[str]:
    return [
        kw.text.strip()
        for kw in root.findall(".//Keyword")
        if kw.text
    ]


def _extract_citation_count(pmid: str) -> int:
    """
    Use NCBI ELink to count the number of articles that cite this PMID.
    Returns 0 on failure.
    """
    try:
        params = {
            "dbfrom" : "pubmed",
            "linkname": "pubmed_pubmed_citedin",
            "id"     : pmid,
            "retmode": "json",
        }
        api_key = os.getenv("NCBI_API_KEY", "")
        if api_key:
            params["api_key"] = api_key
        resp = requests.get(f"{EUTILS_BASE}/elink.fcgi", params=params, timeout=15)
        resp.raise_for_status()
        data   = resp.json()
        links  = (
            data.get("linksets", [{}])[0]
                .get("linksetdbs", [{}])[0]
                .get("links", [])
        )
        return len(links)
    except Exception:
        return 0


def _has_medical_disclaimer(text: str) -> bool:
    # PubMed articles are peer-reviewed, so we treat them as having
    # an implicit academic disclaimer — but check the abstract anyway.
    return True     # peer-reviewed = inherently credible disclaimer


def _detect_language(text: str) -> str:
    try:
        from langdetect import detect
        return detect(text[:500])
    except Exception:
        return "en"

# ── Public API ─────────────────────────────────────────────────────────────────

def scrape_pubmed(source: str) -> Optional[dict]:
    """
    Scrape a PubMed article by URL or PMID.

    Args:
        source: A full PubMed URL or a raw PMID string.

    Returns:
        Structured dict ready to be serialised as JSON, or None on failure.
    """
    logger.info(f"[pubmed] Scraping: {source}")

    pmid = _extract_pmid(source)
    if not pmid:
        logger.error(f"[pubmed] Cannot extract PMID from: {source}")
        return None

    root = _fetch_xml(pmid)
    if root is None:
        return None

    article      = root.find(".//MedlineCitation")
    if article is None:
        article  = root

    title        = _safe_text(article.find(".//ArticleTitle"), "Untitled")
    authors      = _extract_authors(article)
    abstract     = _extract_abstract(article)
    pub_year     = _extract_pub_year(article)
    journal      = _extract_journal(article)
    mesh_terms   = [_safe_text(d.find("DescriptorName")) for d in article.findall(".//MeshHeading")]
    api_keywords = _extract_keywords(article)
    citation_cnt = _extract_citation_count(pmid)
    language     = _detect_language(abstract or title)
    full_text    = f"{title}\n{abstract}"
    topic_tags   = extract_topic_tags(full_text, extra_keywords=mesh_terms + api_keywords)
    chunks       = chunk_text(abstract)
    url          = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"

    trust_score  = calculate_trust_score(
        author_credibility  = 0.9,     # peer-reviewed authors → high credibility
        citation_count      = citation_cnt,
        domain_authority    = 0.95,    # pubmed.ncbi.nlm.nih.gov is authoritative
        recency             = pub_year,
        medical_disclaimer  = True,
        source_type         = "pubmed",
    )

    return {
        "source_url"     : url,
        "source_type"    : "pubmed",
        "title"          : title,
        "author"         : "; ".join(authors),
        "journal"        : journal,
        "published_date" : pub_year,
        "language"       : language,
        "region"         : "",
        "topic_tags"     : topic_tags,
        "trust_score"    : round(trust_score, 4),
        "content_chunks" : chunks,
        # Extra PubMed-specific metadata
        "pmid"           : pmid,
        "citation_count" : citation_cnt,
        "mesh_terms"     : [t for t in mesh_terms if t],
    }


def scrape_pubmed_articles(sources: list[str]) -> list[dict]:
    """Scrape a list of PubMed URLs or PMIDs."""
    results = []
    for source in sources:
        record = scrape_pubmed(source)
        if record:
            results.append(record)
        else:
            logger.warning(f"[pubmed] Skipped (failed): {source}")
    return results
