#!/usr/bin/env python3
"""
Build a local searchable index of MedlinePlus health topics.

Usage:
    python scripts/build_medline_index.py [--xml PATH] [--out PATH]

Steps:
  1. Download (or load) the latest MedlinePlus topics XML (~10-20 MB).
  2. Parse each <health-topic>: id, title, url, plain-text summary, aliases, groups.
  3. Build a BM25 retrieval index over the summary text.
  4. Pickle the parsed docs + index to data/medline_index.pkl.

The agent's `condition_suggest` tool loads this pickle at startup.
"""

from __future__ import annotations

import argparse
import html
import logging
import pickle
import re
import sys
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from pathlib import Path

import requests
from rank_bm25 import BM25Okapi

logger = logging.getLogger("build_medline_index")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_XML = DEFAULT_DATA_DIR / "mplus_topics_latest.xml"
DEFAULT_INDEX = DEFAULT_DATA_DIR / "medline_index.pkl"

# MedlinePlus posts a weekly file at this URL pattern (dated each release day).
# We try a window of recent dates until we get a 200.
_URL_TEMPLATE = "https://medlineplus.gov/xml/mplus_topics_{date}.xml"


# ----------------------------- download -------------------------------------

def download_latest_xml(out_path: Path, lookback_days: int = 30) -> Path:
    """Try recent dates until we hit a published file. Saves to out_path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    today = date.today()
    for i in range(lookback_days):
        d = today - timedelta(days=i)
        url = _URL_TEMPLATE.format(date=d.isoformat())
        try:
            r = requests.get(url, timeout=60, stream=True)
            if r.status_code == 200:
                logger.info(f"Downloading {url}")
                with out_path.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=64 * 1024):
                        if chunk:
                            f.write(chunk)
                logger.info(f"Saved to {out_path} ({out_path.stat().st_size:,} bytes)")
                return out_path
        except requests.RequestException:
            continue
    raise RuntimeError(
        f"Could not find a MedlinePlus XML file within the last {lookback_days} days.\n"
        f"Manually download from https://medlineplus.gov/xml.html and place at:\n"
        f"  {out_path}"
    )


# ----------------------------- parse ----------------------------------------

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def _strip_html(s: str) -> str:
    """Crude HTML stripper good enough for MedlinePlus summary blocks."""
    if not s:
        return ""
    s = html.unescape(s)
    s = _HTML_TAG_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def parse_topics(xml_path: Path) -> list[dict]:
    """
    Parse the MedlinePlus topics XML into a list of doc dicts. Each doc:
        {id, title, url, summary, aliases (list), groups (list), search_text}
    """
    logger.info(f"Parsing {xml_path}")
    tree = ET.parse(xml_path)
    root = tree.getroot()
    docs: list[dict] = []

    for topic in root.iter("health-topic"):
        lang = topic.attrib.get("language", "English")
        if lang != "English":
            continue
        title = topic.attrib.get("title", "").strip()
        url = topic.attrib.get("url", "").strip()
        tid = topic.attrib.get("id", "").strip()
        if not title:
            continue

        # Full summary: HTML text describing the topic, often mentions symptoms.
        summary_el = topic.find("full-summary")
        summary = _strip_html(summary_el.text if summary_el is not None else "")

        aliases = [a.text.strip() for a in topic.findall("also-called")
                   if a is not None and a.text]
        groups = [g.text.strip() for g in topic.findall("group")
                  if g is not None and g.text]

        # Combined text for BM25 — title + aliases get extra weight via repetition.
        search_text = " ".join([
            title, title,                # ×2 weight on title
            " ".join(aliases),
            summary,
            " ".join(groups),
        ])

        docs.append({
            "id": tid,
            "title": title,
            "url": url,
            "summary": summary[:1000],   # cap length stored
            "aliases": aliases,
            "groups": groups,
            "search_text": search_text,
        })

    logger.info(f"Parsed {len(docs):,} English topics")
    return docs


# ----------------------------- index ----------------------------------------

_TOKEN_RE = re.compile(r"[a-z][a-z'-]*[a-z]|[a-z]")  # ≥1-char lowercase tokens


def tokenize(text: str) -> list[str]:
    """Lowercase + alpha-only tokenization. Cheap and good enough for BM25."""
    return _TOKEN_RE.findall(text.lower())


def build_index(docs: list[dict]) -> BM25Okapi:
    logger.info("Tokenizing and building BM25 index")
    corpus = [tokenize(d["search_text"]) for d in docs]
    return BM25Okapi(corpus)


def save_index(docs: list[dict], bm25: BM25Okapi, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump({"docs": docs, "bm25": bm25}, f)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    logger.info(f"Wrote index to {out_path} ({size_mb:.1f} MB)")


# ----------------------------- main -----------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML,
                        help="Path to MedlinePlus topics XML (downloaded if missing).")
    parser.add_argument("--out", type=Path, default=DEFAULT_INDEX,
                        help="Output path for the pickled index.")
    args = parser.parse_args()

    if not args.xml.exists():
        download_latest_xml(args.xml)
    else:
        logger.info(f"Using existing XML at {args.xml}")

    docs = parse_topics(args.xml)
    bm25 = build_index(docs)
    save_index(docs, bm25, args.out)

    # Quick smoke test
    from_query = "dry cough one week no fever"
    scores = bm25.get_scores(tokenize(from_query))
    top = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)[:5]
    print(f"\nSmoke test for query: {from_query!r}")
    for score, doc in top:
        print(f"  {score:6.2f}  {doc['title']}  ({doc['url']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
