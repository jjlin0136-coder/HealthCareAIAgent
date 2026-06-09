"""
MedlinePlus topic retrieval.

Loads the prebuilt index (see scripts/build_medline_index.py) and exposes a
simple `retrieve(query, top_k)` API. The agent's `condition_suggest` tool
uses this to surface NIH-vetted topic pages that match a patient's symptoms.

The index is loaded lazily on first use and cached as a module-level
singleton — subsequent calls are cheap.
"""

from __future__ import annotations

import logging
import os
import pickle
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Default index location. Override with MEDLINE_INDEX_PATH env var if needed.
_DEFAULT_INDEX = Path(
    os.environ.get(
        "MEDLINE_INDEX_PATH",
        Path(__file__).resolve().parent.parent.parent / "data" / "medline_index.pkl",
    )
)

_TOKEN_RE = re.compile(r"[a-z][a-z'-]*[a-z]|[a-z]")


def _tokenize(text: str) -> list[str]:
    """Must match the tokenizer used at build time (scripts/build_medline_index.py)."""
    return _TOKEN_RE.findall(text.lower())


class MedlineRetriever:
    """BM25 retriever over the prebuilt MedlinePlus topic index."""

    def __init__(self, index_path: Path | None = None):
        self.index_path = index_path or _DEFAULT_INDEX
        self._docs: list[dict] | None = None
        self._bm25: Any = None  # rank_bm25.BM25Okapi, imported lazily

    def _ensure_loaded(self) -> None:
        if self._docs is not None:
            return
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"MedlinePlus index not found at {self.index_path}. "
                "Run: `python scripts/build_medline_index.py` once to build it."
            )
        logger.info(f"[MEDLINE] loading index from {self.index_path}")
        with self.index_path.open("rb") as f:
            payload = pickle.load(f)
        self._docs = payload["docs"]
        self._bm25 = payload["bm25"]
        logger.info(f"[MEDLINE] loaded {len(self._docs):,} topics")

    # Topics that BM25 ranks too aggressively because their summary text
    # mentions a long list of overlapping symptoms (fatigue, pain, sleep
    # issues, brain fog, ...). Each entry maps a topic-title substring
    # (lowercased) to the set of query tokens that MUST be present for the
    # topic to survive the post-rank filter. Without any of those tokens
    # in the query, the topic is dropped — it's almost certainly being
    # returned on a noise match.
    _OVER_FIRING_REQUIRED_TOKENS: dict[str, set[str]] = {
        # ME/CFS dominates any fatigue-adjacent query. Only keep when the
        # user actually describes post-exertional malaise / unrefreshing
        # sleep / a long-standing fatigue picture.
        "myalgic": {"chronic", "fatigue", "post-exertional", "exertional",
                    "months", "years", "unrefreshing", "cfs"},
        "chronic fatigue syndrome": {"chronic", "fatigue", "post-exertional",
                                     "exertional", "months", "years",
                                     "unrefreshing", "cfs"},
    }


    def retrieve(self, query: str, top_k: int = 5,
                 chief_complaint: str | None = None) -> list[dict]:
        """
        Return the top_k MedlinePlus topics matching `query`, ranked by BM25
        and re-ranked by a lightweight title-match boost.

        We pull 4*top_k BM25 candidates, then add a small bonus to candidates
        whose TITLE contains tokens from the chief complaint (or, failing
        that, the first ~3 tokens of the query). This pushes topics whose
        title actually names the symptom above generic-listing pages where
        the symptom only appears deep in the summary.

        Each result: {title, url, summary, score, aliases, groups}.
        """
        self._ensure_loaded()
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)

        # 1. Pull a larger candidate set so the re-rank has room to work.
        cand_k = max(top_k * 4, 20)
        cand_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:cand_k]

        # 2. Title-match boost. Use the chief complaint if provided, else the
        # first few query tokens. We compare on tokens (not raw substring) so
        # 'headaches' still matches a title containing 'headache'.
        focus_tokens = set(
            _tokenize(chief_complaint) if chief_complaint else tokens[:3]
        )

        # Precompute the reference 'top_base' OUTSIDE the key function — the
        # in-place list.sort() mutates the list during sorting, so reading
        # cand_idx[0] from inside the key would see inconsistent state.
        top_base = float(scores[cand_idx[0]]) if cand_idx else 1.0
        if top_base == 0.0:
            top_base = 1.0

        def boosted_score(i: int) -> float:
            base = float(scores[i])
            title_tokens = set(_tokenize(self._docs[i]["title"]))
            overlap = len(focus_tokens & title_tokens)
            # Each focus token that lands in the title is worth ~15% of the
            # max base score in the candidate window — enough to lift a
            # near-tied competitor without overwhelming strong BM25 signal.
            return base + overlap * 0.15 * top_base

        cand_idx.sort(key=boosted_score, reverse=True)

        # Drop topics that are on the over-firing list UNLESS the query
        # contains at least one of the topic's required tokens. This
        # specifically suppresses ME/CFS from any fatigue-adjacent query
        # where the user hasn't described the chronic / post-exertional
        # pattern that actually distinguishes it.
        query_tokens = set(tokens)
        def _is_over_firing_noise(doc_idx: int) -> bool:
            title_low = self._docs[doc_idx]["title"].lower()
            for needle, required in self._OVER_FIRING_REQUIRED_TOKENS.items():
                if needle in title_low and not (query_tokens & required):
                    return True
            return False
        cand_idx = [i for i in cand_idx if not _is_over_firing_noise(i)]

        results = []
        for i in cand_idx[:top_k]:
            d = self._docs[i]
            results.append({
                "title": d["title"],
                "url": d["url"],
                "summary": d["summary"][:400],
                "score": round(float(scores[i]), 2),
                "boosted_score": round(boosted_score(i), 2),
                "aliases": d.get("aliases", []),
                "groups": d.get("groups", []),
            })
        return results


# Module-level singleton so the index is loaded once per process.
_retriever: MedlineRetriever | None = None


def get_retriever() -> MedlineRetriever:
    global _retriever
    if _retriever is None:
        _retriever = MedlineRetriever()
    return _retriever
