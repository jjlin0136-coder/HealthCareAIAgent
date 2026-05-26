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
