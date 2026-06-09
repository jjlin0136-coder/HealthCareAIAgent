#!/usr/bin/env python3
"""
Fetch AgentClinic case data and normalize it into a fixture for
`tests/test_eval_agentclinic.py`.

AgentClinic (https://github.com/SamuelSchmidgall/AgentClinic) publishes OSCE-
style case scenarios as JSONL files. Each case has an OSCE_Examination wrapper
with patient demographics, history, primary/secondary symptoms, exam
findings, lab/imaging results, and a Correct_Diagnosis label.

We don't commit AgentClinic's raw JSONL into this repo:
  - The case data derives from MedQA (academic license) and we should fetch
    fresh rather than mirror.
  - The MIT-licensed AgentClinic code is small enough to pull on demand.
  - Keeping fixtures gitignored avoids stale copies drifting from upstream.

The fetched output lives at data/agentclinic_cases.json (gitignored) and is
the input the test suite reads. Re-run this script whenever you want to
refresh against upstream changes.

Usage:
    python scripts/fetch_agentclinic_cases.py                # MedQA, 30 cases
    python scripts/fetch_agentclinic_cases.py --dataset NEJM --limit 50
    python scripts/fetch_agentclinic_cases.py --offline cases.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

# AgentClinic dataset URLs (raw GitHub content).
_DATASETS = {
    "MedQA":          "https://raw.githubusercontent.com/SamuelSchmidgall/AgentClinic/main/agentclinic_medqa.jsonl",
    "MedQA_Extended": "https://raw.githubusercontent.com/SamuelSchmidgall/AgentClinic/main/agentclinic_medqa_extended.jsonl",
    "NEJM":           "https://raw.githubusercontent.com/SamuelSchmidgall/AgentClinic/main/agentclinic_nejm.jsonl",
    "NEJM_Extended":  "https://raw.githubusercontent.com/SamuelSchmidgall/AgentClinic/main/agentclinic_nejm_extended.jsonl",
}

# Default output location. Add to .gitignore so we don't commit it.
_DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent.parent / "data" / "agentclinic_cases.json"
)


def _fetch_jsonl(url: str) -> list[dict]:
    """Download a JSONL file from `url` and return one dict per line."""
    logger.info(f"[FETCH] downloading {url}")
    with urllib.request.urlopen(url, timeout=60) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    cases: list[dict] = []
    for i, line in enumerate(raw.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError as e:
            logger.warning(f"[FETCH] skipping malformed line {i}: {e}")
    logger.info(f"[FETCH] parsed {len(cases)} cases")
    return cases


def _read_jsonl_file(path: Path) -> list[dict]:
    """Read a local JSONL file (offline mode)."""
    out: list[dict] = []
    with path.open() as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                logger.warning(f"[FETCH] skipping malformed line {i}: {e}")
    logger.info(f"[FETCH] read {len(out)} cases from {path}")
    return out


# ---- normalization: AgentClinic OSCE schema → MedReason fixture row -------

def _flatten_findings(node: dict, depth: int = 0, max_items: int = 4) -> list[str]:
    """Flatten a nested findings dict (Physical_Examination_Findings or
    Test_Results) into a small list of human-readable strings like
    'Abdominal_Examination — Palpation: tender RLQ'. Keeps the most
    informative leaf strings; ignores empty / 'normal' / 'unremarkable'
    entries so the synthesized patient message stays sized like real
    speech."""
    out: list[str] = []
    if not isinstance(node, dict):
        return out
    for key, val in node.items():
        if isinstance(val, dict):
            sub = _flatten_findings(val, depth + 1, max_items)
            for s in sub:
                out.append(f"{key.replace('_',' ')} — {s}")
                if len(out) >= max_items:
                    return out
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    out.append(f"{key.replace('_',' ')}: {item.strip()}")
                    if len(out) >= max_items:
                        return out
        elif isinstance(val, str):
            s = val.strip()
            if s and s.lower() not in {"normal", "unremarkable",
                                       "within normal limits", "wnl",
                                       "no abnormalities"}:
                out.append(f"{key.replace('_',' ')}: {s}")
                if len(out) >= max_items:
                    return out
    return out


def _normalize_case(case: dict, idx: int) -> dict | None:
    """
    Map one AgentClinic OSCE_Examination dict to a fixture row matching the
    shape `tests/test_eval_agentclinic.py` expects. Returns None when the
    case is missing required fields (we skip rather than fail the fetch).
    """
    osce = case.get("OSCE_Examination") or case
    actor = osce.get("Patient_Actor") or {}
    if not actor:
        return None

    demographics = (actor.get("Demographics") or "").strip()
    history = (actor.get("History") or "").strip()
    symptoms = actor.get("Symptoms") or {}
    primary = (symptoms.get("Primary_Symptom") or "").strip()
    secondary = symptoms.get("Secondary_Symptoms") or []
    if isinstance(secondary, str):
        secondary = [secondary]

    correct_dx = (osce.get("Correct_Diagnosis") or "").strip()
    if not (demographics and primary and correct_dx):
        # Missing one of the three things we need to score against.
        return None

    # Flatten exam findings and test results into compact strings. The
    # synthesized patient message will optionally include these as
    # "and the doctor noticed / I had a test that showed..." — giving the
    # 7B agent a fair shot at conditions diagnosable from exam/labs rather
    # than only history. We cap at a few items each so the message stays
    # patient-sized.
    exam_findings = _flatten_findings(
        osce.get("Physical_Examination_Findings") or {}, max_items=4,
    )
    test_results = _flatten_findings(
        osce.get("Test_Results") or {}, max_items=4,
    )

    return {
        "case_id":             f"agentclinic-{idx:04d}",
        "demographics":        demographics,
        "history":             history,
        "primary_symptom":     primary,
        "secondary_symptoms":  [s.strip() for s in secondary if s],
        "exam_findings":       exam_findings,
        "test_results":        test_results,
        "correct_diagnosis":   correct_dx,
        "objective":           (osce.get("Objective_for_Doctor") or "").strip(),
    }


def normalize(cases: list[dict]) -> list[dict]:
    """Normalize a list of raw AgentClinic cases. Drop any case we can't parse."""
    out: list[dict] = []
    for i, case in enumerate(cases, 1):
        norm = _normalize_case(case, i)
        if norm:
            out.append(norm)
    logger.info(
        f"[NORMALIZE] {len(out)}/{len(cases)} cases normalized "
        f"({len(cases) - len(out)} skipped for missing fields)"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--dataset", choices=list(_DATASETS), default="MedQA",
        help="Which AgentClinic dataset to fetch (default: MedQA).",
    )
    parser.add_argument(
        "--limit", type=int, default=30,
        help="Max cases to keep (default: 30; AgentClinic-MedQA has 215).",
    )
    parser.add_argument(
        "--offline", type=Path, default=None,
        help="Read JSONL from a local file instead of downloading. Useful "
             "when running without network access.",
    )
    parser.add_argument(
        "--output", type=Path, default=_DEFAULT_OUTPUT,
        help=f"Where to write the normalized fixture (default: {_DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Verbose logging.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    # Fetch (or read offline).
    if args.offline:
        if not args.offline.exists():
            logger.error(f"[FETCH] offline file not found: {args.offline}")
            return 1
        raw = _read_jsonl_file(args.offline)
    else:
        try:
            raw = _fetch_jsonl(_DATASETS[args.dataset])
        except Exception as e:
            logger.error(f"[FETCH] failed: {e}")
            return 1

    # Normalize.
    cases = normalize(raw)
    if args.limit and args.limit < len(cases):
        logger.info(f"[NORMALIZE] capping to {args.limit} cases")
        cases = cases[: args.limit]

    if not cases:
        logger.error("[NORMALIZE] zero usable cases — aborting")
        return 1

    # Write.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset":   args.dataset,
        "source":    _DATASETS[args.dataset] if not args.offline else str(args.offline),
        "fetched_at": __import__("datetime").datetime.utcnow().isoformat(timespec="seconds"),
        "count":     len(cases),
        "cases":     cases,
    }
    args.output.write_text(json.dumps(payload, indent=2))
    logger.info(f"[WRITE] {len(cases)} cases → {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
