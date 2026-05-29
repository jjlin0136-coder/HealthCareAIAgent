"""
Unit tests for the deterministic extractors in ai_agent.intake.

These cover the LLM-free helpers — `_extract_age_from_message`,
`_extract_sex_from_message`, `_extract_height_from_message`,
`_extract_weight_from_message`, and the `extract_demographics_from_message`
aggregator — that backstop the model-side `update_patient_profile` rule for
facts small models tend to skip persisting.

The full LLM-based intake-gate behavior is covered in test_eval_intake.py.
"""

import pytest

from ai_agent.intake import (
    _extract_age_from_message,
    _extract_height_from_message,
    _extract_sex_from_message,
    _extract_weight_from_message,
    extract_demographics_from_message,
)

pytestmark = pytest.mark.unit


# ---------- age ------------------------------------------------------------

@pytest.mark.parametrize(
    "text,expected",
    [
        ("I'm 35 years old", 35),
        ("I am 62, male", 62),
        ("I'm a 35 year old woman", 35),
        ("35 yo female", 35),
        ("age 50", 50),
        ("age: 27", 27),
        ("I'm 5 years old", 5),
    ],
)
def test_extract_age_hits(text, expected):
    assert _extract_age_from_message(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "I have 35 unread emails",  # no age phrasing
        "what is the dose?",
        "I'm 200 years old",  # out of range
    ],
)
def test_extract_age_misses(text):
    assert _extract_age_from_message(text) is None


# ---------- sex ------------------------------------------------------------

@pytest.mark.parametrize(
    "text,expected",
    [
        ("I'm female", "female"),
        ("I am a man", "male"),
        ("35 yo woman", "female"),
        ("teenage boy with cough", "male"),
    ],
)
def test_extract_sex_hits(text, expected):
    assert _extract_sex_from_message(text) == expected


def test_extract_sex_miss():
    assert _extract_sex_from_message("just a headache for two days") is None


# ---------- height ---------------------------------------------------------

@pytest.mark.parametrize(
    "text,expected",
    [
        ("I'm 155cm and 45kg", 155.0),
        ("height 170 cm", 170.0),
        ("170.5cm tall", 170.5),
        ("I am 180cm", 180.0),
    ],
)
def test_extract_height_hits(text, expected):
    assert _extract_height_from_message(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "I'm 170 pounds",                       # imperial — out of scope
        "the tumor is 0.5 cm",                  # under range guard
        "the lab measured a 500cm specimen",    # over range guard
        "what does BMI mean?",                  # no number+unit
    ],
)
def test_extract_height_misses(text):
    assert _extract_height_from_message(text) is None


# ---------- weight ---------------------------------------------------------

@pytest.mark.parametrize(
    "text,expected",
    [
        ("I'm 155cm and 45kg", 45.0),
        ("I weigh 60 kg", 60.0),
        ("60.5kg", 60.5),
        ("weight: 72 kg", 72.0),
    ],
)
def test_extract_weight_hits(text, expected):
    assert _extract_weight_from_message(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "150 lbs",                  # imperial — out of scope
        "I have 35 unread emails",  # no kg unit
    ],
)
def test_extract_weight_misses(text):
    assert _extract_weight_from_message(text) is None


# ---------- aggregator ----------------------------------------------------

def test_extract_demographics_all_four():
    """The motivating case: height+weight should now be included alongside age+sex."""
    text = "I'm a 35 year old woman, 155cm and 45kg"
    out = extract_demographics_from_message(text)
    assert out == {"age": 35, "sex": "female", "height_cm": 155.0, "weight_kg": 45.0}


def test_extract_demographics_height_weight_only():
    """The exact failure case from the bug report."""
    text = "I'm 155cm and 45kg. What's my BMI?"
    out = extract_demographics_from_message(text)
    assert out == {"height_cm": 155.0, "weight_kg": 45.0}


def test_extract_demographics_age_sex_only():
    """Backwards compat: age/sex-only message still works the same."""
    text = "I'm a 35 years old woman. What screenings should I get?"
    out = extract_demographics_from_message(text)
    assert out == {"age": 35, "sex": "female"}


def test_extract_demographics_empty():
    """No facts → empty dict (sparse, safe to splat into apply_updates)."""
    out = extract_demographics_from_message("when does the pharmacy close?")
    assert out == {}


# ---------- red-flag screening (fourth intake category) --------------------
# Unit tests for `redflag_screen` and the `_apply_redflag_override` wiring
# that forces the intake gate to ask anaphylaxis / stroke / ACS / acute-
# abdomen screening questions on high-stakes chief complaints — even when
# the message already contains duration, severity, and demographics.

from ai_agent.intake import (
    REDFLAG_SCREENS,
    _apply_redflag_override,
    redflag_screen,
)


def test_redflag_screen_no_keyword_returns_empty():
    """Messages with no high-stakes chief complaint pass through unchanged."""
    assert redflag_screen("I'm wondering about my next flu shot.") == []
    assert redflag_screen("What is GERD?") == []
    assert redflag_screen("") == []


def test_redflag_screen_hives_returns_anaphylaxis_questions():
    """Hives triggers the anaphylaxis precursor screen."""
    qs = redflag_screen("My son has hives all over his arms.")
    assert qs
    assert any("swelling" in q.lower() for q in qs)
    assert any("breathing" in q.lower() or "throat" in q.lower() for q in qs)


def test_redflag_screen_filters_questions_user_already_addressed():
    """If the user wrote 'no facial swelling, breathing is fine,' those
    red-flag questions are dropped — they're already answered."""
    qs = redflag_screen(
        "I have hives. No facial swelling and breathing is fine."
    )
    # Both swelling and breathing questions should be filtered; only the
    # third (dizziness/fainting/vomiting) should remain.
    assert qs
    assert not any("swelling" in q.lower() for q in qs)
    assert not any("breathing" in q.lower() or "wheezing" in q.lower() for q in qs)


def test_redflag_screen_caps_at_three():
    """Even when multiple keywords match (chest pain + dizziness),
    total questions stay capped at 3 — highest-yield wins."""
    qs = redflag_screen("I have chest pain and dizziness with shortness of breath.")
    assert len(qs) <= 3


def test_redflag_screen_works_in_third_person():
    """The screen fires regardless of speaker — 'my son has hives' triggers
    the same anaphylaxis screen as 'I have hives'."""
    a = redflag_screen("I have hives.")
    b = redflag_screen("My son has hives.")
    assert a == b
    assert a  # both produce questions


def test_redflag_screen_headache_screen():
    qs = redflag_screen("I have a severe headache that started suddenly.")
    # 'suddenly' rules out the sudden-onset question; remaining should
    # ask about worst-ever and neuro symptoms.
    assert qs
    assert any(("worst" in q.lower() or "different" in q.lower()) for q in qs)


def test_redflag_screen_abdominal_pain():
    qs = redflag_screen("I have abdominal pain for the past day, moderate severity.")
    assert qs
    assert any("sudden" in q.lower() or "blood" in q.lower() or "fever" in q.lower() for q in qs)


def test_redflag_screens_table_well_formed():
    """Every entry in REDFLAG_SCREENS has the right shape — a list of
    (question, [rule_out_substrings]) tuples — so the screen function can
    iterate without runtime errors."""
    for keyword, entries in REDFLAG_SCREENS.items():
        assert isinstance(keyword, str) and keyword.strip()
        assert isinstance(entries, list) and entries
        for tup in entries:
            assert isinstance(tup, tuple) and len(tup) == 2
            q, rule_outs = tup
            assert isinstance(q, str) and q.strip().endswith("?")
            assert isinstance(rule_outs, list)
            assert all(isinstance(r, str) for r in rule_outs)


# ---------- _apply_redflag_override wiring ---------------------------------

def test_redflag_override_promotes_answerable_true_to_false():
    """When the LLM/bypass said the message was answerable but the red-flag
    screen fires, the override flips answerable to False and injects the
    screening questions."""
    base = {"answerable": True, "missing": [], "questions": []}
    out = _apply_redflag_override(base, "My son has hives.")
    assert out["answerable"] is False
    assert out["questions"]
    assert "red_flag_screen" in out["missing"]


def test_redflag_override_no_op_when_no_keyword():
    """Non-high-stakes messages pass through the override unchanged."""
    base = {"answerable": True, "missing": [], "questions": []}
    out = _apply_redflag_override(base, "What is GERD?")
    assert out == base


def test_redflag_override_prepends_to_existing_questions():
    """When the LLM already produced questions and the red-flag screen
    fires, red-flag questions come FIRST and the total stays capped at 3."""
    base = {
        "answerable": False,
        "missing": ["duration"],
        "questions": ["How long has this been going on?"],
    }
    out = _apply_redflag_override(base, "My son has hives.")
    assert out["questions"][0] != "How long has this been going on?"
    # Red-flag question should appear before the LLM's question.
    assert len(out["questions"]) <= 3
    assert "red_flag_screen" in out["missing"]
    assert "duration" in out["missing"]
