# Multi-Source Data Scraping & Trust Scoring Pipeline

> **Assignment objective:** Design and implement a multi-source data scraping pipeline and a content trust scoring system that collects structured information from multiple content platforms and evaluates the reliability of each source using a defined scoring algorithm.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Features](#features)
- [Tools & Libraries](#tools--libraries)
- [Setup & Installation](#setup--installation)
- [Configuration](#configuration)
- [Running the Pipeline](#running-the-pipeline)
- [Trust Score Algorithm](#trust-score-algorithm)
- [Output Format](#output-format)
- [Limitations](#limitations)
- [Running Tests](#running-tests)

---

## Project Structure

```
project/
├── scraper/
│   ├── blog_scraper.py        # Blog post scraper (BeautifulSoup)
│   ├── youtube_scraper.py     # YouTube scraper (Data API v3 + transcript)
│   └── pubmed_scraper.py      # PubMed scraper (NCBI E-utilities)
├── scoring/
│   └── trust_score.py         # Trust Score algorithm + abuse prevention
├── utils/
│   ├── tagging.py             # Automatic topic tagging (KeyBERT / TF-IDF)
│   └── chunking.py            # Content chunking (paragraph / sentence / fixed)
├── tests/
│   └── test_all.py            # Full unit test suite (pytest)
├── output/
│   ├── blogs.json             # Scraped blog records
│   ├── youtube.json           # Scraped YouTube records
│   ├── pubmed.json            # Scraped PubMed records
│   └── scraped_data.json      # Consolidated output (all sources)
├── main.py                    # Pipeline orchestrator + CLI
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Features

| Feature | Details |
|---|---|
| **Multi-source scraping** | Blogs (HTML), YouTube (API + transcripts), PubMed (E-utilities XML) |
| **Metadata extraction** | Author, publish date, title, description, abstract, journal |
| **Language detection** | `langdetect` library, automatic |
| **Topic tagging** | KeyBERT (transformer) → TF-IDF → regex fallback |
| **Content chunking** | Auto-selects paragraph / sentence / fixed-window strategy |
| **Trust scoring** | Weighted formula with 5 credibility factors |
| **Abuse prevention** | Spam domain detection, keyword stuffing, anonymous author penalty |
| **CLI interface** | Pass custom URLs directly from the command line |
| **Unit tests** | 30+ tests covering all modules |

---

## Tools & Libraries

| Library | Purpose |
|---|---|
| `requests` | HTTP fetching |
| `beautifulsoup4` + `lxml` | HTML parsing for blogs |
| `langdetect` | Automatic language detection |
| `youtube-transcript-api` | YouTube transcript fetching (no API key needed) |
| `google-api-python-client` | YouTube Data API v3 for metadata |
| `keybert` | Transformer-based keyword extraction |
| `scikit-learn` | TF-IDF fallback for topic tagging |
| `pytest` | Unit testing |

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/data-scraping-pipeline.git
cd data-scraping-pipeline
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Configuration

Set environment variables before running:

```bash
# Required for YouTube metadata (video title, publish date, description)
export YOUTUBE_API_KEY="your_youtube_data_api_v3_key"

# Optional — increases NCBI request rate limit from 3/sec to 10/sec
export NCBI_API_KEY="your_ncbi_api_key"
```

> **YouTube API key:** Get one free from [Google Cloud Console](https://console.cloud.google.com/) → Enable "YouTube Data API v3".
>
> **NCBI API key:** Register at [NCBI Account](https://www.ncbi.nlm.nih.gov/account/) — optional for low-volume use.

---

## Running the Pipeline

### Default run (uses built-in sample URLs)

```bash
python main.py
```

### Custom URLs via CLI

```bash
python main.py \
  --blogs https://example.com/post1 https://example.com/post2 https://example.com/post3 \
  --youtube https://www.youtube.com/watch?v=VIDEO_ID_1 https://www.youtube.com/watch?v=VIDEO_ID_2 \
  --pubmed https://pubmed.ncbi.nlm.nih.gov/37952861/ 
```

### Trust score breakdown (debug mode)

```bash
python main.py --score-only
```

Output files are written to `output/` automatically.

---

## Trust Score Algorithm

### Formula

```
Trust Score = [
    0.25 × author_credibility  +
    0.20 × citation_score      +
    0.25 × domain_authority    +
    0.15 × recency_score       +
    0.15 × medical_disclaimer
] × abuse_penalty
```

Final score is clamped to **[0.0 – 1.0]**.

### Sub-score descriptions

| Factor | Calculation |
|---|---|
| `author_credibility` | Pre-computed [0,1]; 0.2 for unknown authors |
| `citation_score` | Log-normalised: `log10(count + 1) / 4` |
| `domain_authority` | [0,1] float or automatic lookup for known authoritative domains |
| `recency_score` | Linear decay: age 0 → 1.0, age 10 years → 0.0 |
| `medical_disclaimer` | 1.0 if present, 0.0 otherwise |

### Abuse Prevention

| Abuse Vector | Detection | Penalty |
|---|---|---|
| Spam domains | Regex patterns (`.tk`, `.xyz`, `clickbait*`) | ×0.40 |
| Anonymous authors | Author name matches generic terms | ×0.80 |
| Keyword stuffing | Top-word density > 8% | ×0.70 |
| Medical content without disclaimer | Medical keywords + blog + no disclaimer | ×0.85 |
| Very low domain authority | DA < 0.25 | ×0.75 |

### Edge Cases

| Scenario | Handling |
|---|---|
| Missing author | Default credibility = 0.2 |
| Missing publish date | Recency score = 0.1 (heavy penalty) |
| Multiple authors | Caller passes average credibility |
| Non-English content | `langdetect` auto-detects; score unaffected |
| Transcript unavailable (YouTube) | Falls back to description-only chunks |
| Long articles | Fixed-window chunking with 30-word overlap |

---

## Output Format

Each scraped record follows this schema:

```json
{
  "source_url"     : "https://example.com/article",
  "source_type"    : "blog",
  "title"          : "Article Title",
  "author"         : "Jane Smith",
  "published_date" : "2024-03-15",
  "language"       : "en",
  "region"         : "",
  "topic_tags"     : ["Machine Learning", "Data Science", "Python"],
  "trust_score"    : 0.7341,
  "content_chunks" : [
    "First paragraph of the article...",
    "Second paragraph continues here..."
  ]
}
```

---

## Limitations

1. **Blog scraping** depends heavily on site structure. Sites using JavaScript-heavy rendering (SPAs) may require Playwright/Selenium for full content extraction.
2. **YouTube transcript** availability varies — some videos have no captions.
3. **Domain authority** is approximated; for production use, integrate the [Moz API](https://moz.com/products/api) or [Ahrefs API](https://ahrefs.com/api).
4. **Author credibility** is a heuristic proxy; a production system should cross-reference with author databases (ORCID, Google Scholar).
5. **NCBI citation counts** use the `citedin` link type, which may under-count compared to Scopus/Web of Science.
6. **Rate limiting** — respect robots.txt and platform terms of service when scaling.

---

## Running Tests

```bash
pytest tests/ -v
```

With coverage report:

```bash
pytest tests/ -v --cov=. --cov-report=term-missing
```

---

## Pushing to GitHub

```bash
git init
git add .
git commit -m "feat: initial multi-source scraping pipeline with trust scoring"
git branch -M main
git remote add origin https://github.com/<your-username>/data-scraping-pipeline.git
git push -u origin main
```
