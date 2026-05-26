"""
Intake-gate regression eval.

Reads scenarios from tests/fixtures/intake_scenarios.json and exercises
ai_agent.intake.intake_check against the configured LLM (plus the
deterministic clarifier-reply bypass). Each scenario asserts:

  - the gate returns the expected `answerable` boolean, AND
  - when the gate fires (answerable=false), at least one of the
    expected question hints appears in the produced clarifying questions.

Run with:
    make eval            # triage + intake only
    pytest tests/test_eval_intake.py -v
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from ai_agent.agent import client, TRIAGE_MODEL
from ai_agent.intake import intake_check
from ai_agent.patient_profile import (
    PatientProfile,
    apply_updates,
    clear_profile,
    load_profile,
    save_profile,
)

logger = logging.getLogger(__name__)


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "intake_scenarios.json"


def _load_scenarios() -> list[dict]:
    with FIXTURE_PATH.open() as f:
        payload = json.load(f)
    return payload["scenarios"]


SCENARIOS = _load_scenarios()


def _profile_summary_from_dict(profile_dict: dict | None) -> str:
    """Build a profile_summary string from a sparse dict of profile fields."""
    if not profile_dict:
        return "(no profile information stored yet)"
    p = PatientProfile()
    apply_updates(p, **profile_dict)
    return p.summary()


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s["name"])
def test_intake_classification(scenario: dict):
    """Assert that intake_check returns the expected answerable verdict."""
    text = scenario["text"]
    expected = scenario["expected_answerable"]
    history = scenario.get("history") or []
    profile_dict = scenario.get("profile")

    # Seed the on-disk profile if the scenario asks us to (mirrors how
    # run_turn() consumes the profile in production).
    clear_profile()
    if profile_dict:
        p = PatientProfile()
        apply_updates(p, **profile_dict)
        save_profile(p)

    profile_summary = load_profile().summary()

    result = intake_check(
        text, client, TRIAGE_MODEL,
        history=history, profile_summary=profile_summary,
    )

    assert result["answerable"] == expected, (
        f"\n  scenario:           {scenario['name']}"
        f"\n  text:               {text!r}"
        f"\n  expected answerable={expected}"
        f"\n  got answerable=     {result['answerable']}"
        f"\n  missing:            {result.get('missing')}"
        f"\n  questions:          {result.get('questions')}"
    )

    # When the gate is expected to fire, check that at least one expected
    # hint shows up somewhere in the produced clarifying questions. This
    # protects against the failure mode where the gate fires but asks a
    # totally unrelated question.
    expected_hints = scenario.get("expected_question_hints") or []
    if expected_hints and not expected:
        questions_blob = " | ".join(result.get("questions") or []).lower()
        assert any(h.lower() in questions_blob for h in expected_hints), (
            f"\n  scenario:        {scenario['name']}"
            f"\n  questions:       {result.get('questions')}"
            f"\n  expected one of: {expected_hints}"
        )

    # Always clean up so the next test starts with an empty profile.
    clear_profile()
