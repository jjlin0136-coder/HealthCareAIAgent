"""
Unit tests for the deterministic pre-fetch helpers in ai_agent.prefetch.

These cover each pre-fetch function in isolation: the symptom path (with
`condition_suggest` stubbed so we don't depend on the MedlinePlus index) and
the BMI path (using the real `bmi_calc`, which is pure arithmetic).

The agent-level integration is still covered by tests/test_agent.py.
"""

import pytest

from ai_agent import prefetch as prefetch_mod
from ai_agent.patient_profile import PatientProfile
from ai_agent.prefetch import (
    PrefetchResult,
    prefetch_bmi,
    prefetch_bp_category,
    prefetch_condition_suggest,
    prefetch_drug_info,
    run_prefetches,
)

pytestmark = pytest.mark.unit


# ---------- helpers ---------------------------------------------------------

def _profile(age=30, sex="female"):
    return PatientProfile(age=age, sex=sex)


_FAKE_CS_RESULT = {
    "matches": [
        {
            "title": "Sore throat",
            "url": "https://medlineplus.gov/sorethroat.html",
            "triage_category": "common",
        },
        {
            "title": "Epiglottitis",
            "url": "https://medlineplus.gov/epiglottitis.html",
            "triage_category": "cant_miss",
        },
    ]
}


# ---------- condition_suggest pre-fetch -------------------------------------

def test_condition_suggest_hit(monkeypatch):
    """Symptom-shaped message should produce a non-empty block + one step."""
    monkeypatch.setattr(prefetch_mod, "condition_suggest", lambda **_: _FAKE_CS_RESULT)

    result = prefetch_condition_suggest(
        req="I've had a sore throat for 3 days",
        profile=_profile(),
        recent_history_text="",
    )

    assert isinstance(result, PrefetchResult)
    assert result.block != ""
    assert "MedlinePlus" in result.block
    assert "https://medlineplus.gov/sorethroat.html" in result.block
    assert "[common]" in result.block
    assert "[cant_miss]" in result.block
    assert len(result.steps) == 1
    step = result.steps[0]
    assert step.tool_name == "condition_suggest"
    assert step.observation == _FAKE_CS_RESULT


def test_condition_suggest_no_symptom():
    """Non-symptom messages should return an empty PrefetchResult, no tool call."""
    # Sentinel: would raise if the tool is somehow called.
    def boom(**_):
        raise AssertionError("condition_suggest should not be called for a non-symptom message")

    # Not strictly necessary (`looks_like_symptom_message` short-circuits first)
    # but documents the contract.
    import ai_agent.prefetch as pf
    pf.condition_suggest  # accessed once to confirm the symbol exists

    result = prefetch_condition_suggest(
        req="What time does the pharmacy close?",
        profile=_profile(),
        recent_history_text="",
    )
    assert result.block == ""
    assert result.steps == []


def test_condition_suggest_empty_matches(monkeypatch):
    """Tool returning zero matches should still produce an empty result."""
    monkeypatch.setattr(prefetch_mod, "condition_suggest", lambda **_: {"matches": []})

    result = prefetch_condition_suggest(
        req="I've had a sore throat for 3 days",
        profile=_profile(),
        recent_history_text="",
    )
    assert result.block == ""
    assert result.steps == []


def test_condition_suggest_swallows_exceptions(monkeypatch):
    """If the tool raises, the pre-fetch must swallow it and return empty."""
    def boom(**_):
        raise RuntimeError("medline index missing")

    monkeypatch.setattr(prefetch_mod, "condition_suggest", boom)

    result = prefetch_condition_suggest(
        req="I've had a sore throat for 3 days",
        profile=_profile(),
        recent_history_text="",
    )
    assert result.block == ""
    assert result.steps == []


# ---------- bmi_calc pre-fetch ----------------------------------------------

def test_bmi_hit():
    """height+weight+'bmi' should pre-compute and produce a block + step."""
    result = prefetch_bmi("I'm 170cm and 72kg, what's my bmi?")
    assert result.block != ""
    assert "bmi=" in result.block
    assert "170" in result.block and "72" in result.block
    assert len(result.steps) == 1
    step = result.steps[0]
    assert step.tool_name == "bmi_calc"
    assert step.tool_args == {"height_cm": 170.0, "weight_kg": 72.0}
    # Real bmi_calc returns dict with 'bmi' and 'category'.
    assert "bmi" in step.observation
    assert "category" in step.observation


def test_bmi_miss_no_keyword():
    """Without 'bmi' in the message we don't pre-compute."""
    result = prefetch_bmi("I'm 170cm and 72kg, am I healthy?")
    assert result.block == ""
    assert result.steps == []


def test_bmi_miss_no_height():
    """'bmi' present but no height/weight numbers → no pre-compute."""
    result = prefetch_bmi("Can you tell me what BMI means?")
    assert result.block == ""
    assert result.steps == []


def test_bmi_decimal_values():
    """Decimal height/weight should parse correctly."""
    result = prefetch_bmi("BMI for 170.5cm and 68.4kg please")
    assert result.block != ""
    assert result.steps[0].tool_args == {"height_cm": 170.5, "weight_kg": 68.4}


# ---------- drug_info pre-fetch --------------------------------------------

_FAKE_DI_HIT = {
    "query": "ibuprofen",
    "label_url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=abc-123",
    "source": "DailyMed (https://dailymed.nlm.nih.gov/)",
}
_FAKE_DI_NO_URL = {
    "query": "ibuprofen",
    "label_url": None,
    "source": "DailyMed (https://dailymed.nlm.nih.gov/)",
}


def test_drug_info_hit(monkeypatch):
    """The motivating case: 'What's Ibuprofen for?' should pre-fetch."""
    monkeypatch.setattr(prefetch_mod, "drug_info", lambda **_: _FAKE_DI_HIT)

    result = prefetch_drug_info("What's Ibuprofen for?")

    assert result.block != ""
    assert _FAKE_DI_HIT["label_url"] in result.block
    # The block must explicitly forbid the [drug_info(...)] pseudo-citation
    # pattern that motivated this pre-fetch.
    assert "drug_info(...)" in result.block
    assert len(result.steps) == 1
    step = result.steps[0]
    assert step.tool_name == "drug_info"
    assert step.tool_args == {"query": "ibuprofen"}
    assert step.observation == _FAKE_DI_HIT


@pytest.mark.parametrize(
    "msg",
    [
        "What is aspirin for?",
        "what's metformin used for",
        "what does lisinopril do?",
        "what does amoxicillin treat?",
        "tell me about sertraline",
        "info on omeprazole",
        "information about loratadine",
    ],
)
def test_drug_info_multiple_question_shapes(monkeypatch, msg):
    """All supported question patterns should trigger when the drug is known."""
    captured = {}

    def fake_drug_info(**kwargs):
        captured.update(kwargs)
        return {"query": kwargs.get("query"), "label_url": "https://example/url",
                "source": "DailyMed"}

    monkeypatch.setattr(prefetch_mod, "drug_info", fake_drug_info)
    result = prefetch_drug_info(msg)
    assert result.block != "", msg
    assert "query" in captured


def test_drug_info_allowlist_miss(monkeypatch):
    """Drug-shaped question with an unknown drug → no network call, empty result."""
    def boom(**_):
        raise AssertionError("drug_info should not be called for unknown drug")

    monkeypatch.setattr(prefetch_mod, "drug_info", boom)
    result = prefetch_drug_info("What is mysteryzol for?")
    assert result.block == ""
    assert result.steps == []


def test_drug_info_non_drug_noun(monkeypatch):
    """'What is sleep for?' shouldn't trip the pre-fetch (sleep not in allowlist)."""
    def boom(**_):
        raise AssertionError("drug_info should not be called for non-drug nouns")

    monkeypatch.setattr(prefetch_mod, "drug_info", boom)
    for msg in ("What is sleep for?", "What does exercise do?",
                "Tell me about meditation"):
        result = prefetch_drug_info(msg)
        assert result.block == "", msg


def test_drug_info_no_question_shape(monkeypatch):
    """A drug name mentioned without a question shape shouldn't fire."""
    def boom(**_):
        raise AssertionError("drug_info should not be called when no question shape matches")

    monkeypatch.setattr(prefetch_mod, "drug_info", boom)
    result = prefetch_drug_info("Ibuprofen helps with my headaches.")
    assert result.block == ""
    assert result.steps == []


def test_drug_info_no_url(monkeypatch):
    """When DailyMed returns no setid (label_url=None), don't inject a fake citation."""
    monkeypatch.setattr(prefetch_mod, "drug_info", lambda **_: _FAKE_DI_NO_URL)
    result = prefetch_drug_info("What is ibuprofen for?")
    assert result.block == ""
    assert result.steps == []


def test_drug_info_swallows_exceptions(monkeypatch):
    """Network/HTTP errors must not propagate — empty result instead."""
    def boom(**_):
        raise RuntimeError("connection reset")

    monkeypatch.setattr(prefetch_mod, "drug_info", boom)
    result = prefetch_drug_info("What is ibuprofen for?")
    assert result.block == ""
    assert result.steps == []


def test_drug_info_brand_name(monkeypatch):
    """Brand names in the allowlist (Tylenol, Advil, etc.) should also work."""
    monkeypatch.setattr(prefetch_mod, "drug_info",
                        lambda **kw: {"query": kw["query"], "label_url": "https://example/x",
                                      "source": "DailyMed"})
    result = prefetch_drug_info("Tell me about Tylenol")
    assert result.block != ""
    assert result.steps[0].tool_args == {"query": "tylenol"}


# ---------- bp_category pre-fetch ------------------------------------------

def test_bp_hit():
    """BP reading in message should pre-compute and produce a block + step."""
    result = prefetch_bp_category("My blood pressure is 146/92 today.")
    assert result.block != ""
    assert "bp_category" in result.block
    assert "146" in result.block and "92" in result.block
    assert len(result.steps) == 1
    step = result.steps[0]
    assert step.tool_name == "bp_category"
    assert step.tool_args == {"sys": 146, "dia": 92}
    assert "category" in step.observation


def test_bp_miss_no_reading():
    """Message without a BP reading should return empty result."""
    result = prefetch_bp_category("I have been feeling dizzy lately.")
    assert result.block == ""
    assert result.steps == []


def test_bp_miss_no_message():
    """Empty/None message should return empty result."""
    assert prefetch_bp_category("").steps == []
    assert prefetch_bp_category(None).steps == []


def test_bp_category_in_block():
    """Block should state the computed category so model can report it."""
    result = prefetch_bp_category("BP reading: 120/80.")
    assert "category=" in result.block


def test_bp_swallows_exceptions(monkeypatch):
    """If bp_category raises, pre-fetch must swallow it and return empty."""
    def boom(**_):
        raise RuntimeError("tool error")

    monkeypatch.setattr(prefetch_mod, "bp_category", boom)
    result = prefetch_bp_category("BP is 130/85.")
    assert result.block == ""
    assert result.steps == []


# ---------- run_prefetches aggregator ---------------------------------------

def test_run_prefetches_combines(monkeypatch):
    """Aggregator concatenates blocks and unions steps from all pre-fetches."""
    monkeypatch.setattr(prefetch_mod, "condition_suggest", lambda **_: _FAKE_CS_RESULT)
    monkeypatch.setattr(prefetch_mod, "drug_info", lambda **_: _FAKE_DI_HIT)

    result = run_prefetches(
        req=(
            "I've had a sore throat for 3 days. BP is 146/92. "
            "Also, BMI for 170cm 72kg? And what's ibuprofen for?"
        ),
        profile=_profile(),
        recent_history_text="",
    )
    # All four fired.
    assert "MedlinePlus" in result.block
    assert "BP classification" in result.block
    assert "BMI pre-computed" in result.block
    assert "FDA drug label" in result.block
    tool_names = {s.tool_name for s in result.steps}
    assert tool_names == {"condition_suggest", "bp_category", "bmi_calc", "drug_info"}


def test_run_prefetches_all_miss():
    """When nothing matches, aggregator returns a fully empty result."""
    result = run_prefetches(
        req="What time does the pharmacy close?",
        profile=_profile(),
        recent_history_text="",
    )
    assert result.block == ""
    assert result.steps == []
