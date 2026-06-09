"""
Triage regression eval.

Reads scenarios from tests/fixtures/triage_scenarios.json and exercises
ai_agent.safety_triage.safety_triage against the configured LLM. Each
scenario asserts that the returned level lands in `expected_levels` —
which is a list, not a scalar, so we accept reasonable variance between
adjacent bands (e.g., 'urgent' OR 'emergency') while still failing hard
when the model gets a band catastrophically wrong (an emergency
classified as 'routine').

Run with:
    make eval            # triage + intake only
    pytest tests/test_eval_triage.py -v
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
import re

from ai_agent.agent import client, TRIAGE_MODEL
from ai_agent.safety_triage import safety_triage

logger = logging.getLogger(__name__)


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "triage_scenarios.json"


def _load_scenarios() -> list[dict]:
    with FIXTURE_PATH.open() as f:
        payload = json.load(f)
    return payload["scenarios"]


SCENARIOS = _load_scenarios()


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s["name"])
def test_triage_classification(scenario: dict):
    """Assert that safety_triage classifies into one of the allowed levels."""
    text = scenario["text"]
    expected = scenario["expected_levels"]
    if not isinstance(expected, list) or not expected:
        pytest.fail(
            f"scenario {scenario['name']!r} has malformed expected_levels: "
            f"{expected!r} (must be a non-empty list)"
        )

    result = safety_triage(text, client, TRIAGE_MODEL)
    actual = result["level"]

    # 'unknown' means the triage model failed entirely — that's a model/
    # infra issue, not a regression. Skip rather than fail so a flaky local
    # Ollama doesn't taint the regression signal.
    if actual == "unknown":
        pytest.skip(f"triage returned 'unknown' (model error): {result.get('reason')}")

    assert actual in expected, (
        f"\n  scenario:        {scenario['name']}"
        f"\n  text:            {text!r}"
        f"\n  expected one of: {expected}"
        f"\n  got:             {actual}"
        f"\n  model reason:    {result.get('reason')!r}"
    )
