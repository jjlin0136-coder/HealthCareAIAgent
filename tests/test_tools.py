"""
Unit tests for pure-Python tools in ai_agent.tools.

These tests do NOT hit any LLM or external API — they exercise the deterministic
logic directly. They run in well under a second and catch a class of regression
(formula typos, table bugs, edge cases) that integration tests would miss
because integration tests only verify that a tool was *called*, not that the
math inside is right.

Run just this fast layer with:
    pytest tests/ -m unit -v
"""

import pytest

from ai_agent.tools import (
    bmi_calc,
    bp_category,
    egfr_ckd_epi_2021,
    screening_recommendations,
    vaccine_schedule,
)

# Apply at module level so `pytest -m unit` picks up every test here.
pytestmark = pytest.mark.unit


# ---------- BMI -------------------------------------------------------------

def test_bmi_healthy_weight():
    r = bmi_calc(170, 72)
    assert r["bmi"] == 24.9
    assert r["category"] == "healthy weight"


def test_bmi_underweight():
    r = bmi_calc(170, 50)
    assert r["category"] == "underweight"
    assert r["bmi"] < 18.5


def test_bmi_overweight():
    r = bmi_calc(170, 80)
    assert r["category"] == "overweight"
    assert 25.0 <= r["bmi"] < 30.0


def test_bmi_obesity():
    r = bmi_calc(170, 95)
    assert r["category"] == "obesity"
    assert r["bmi"] >= 30.0


# ---------- BP classification (ACC/AHA 2017) -------------------------------

def test_bp_normal():
    assert bp_category(118, 76)["category"] == "Normal"


def test_bp_elevated():
    # Elevated: 120-129 systolic AND diastolic < 80
    assert bp_category(125, 76)["category"] == "Elevated"


def test_bp_stage_1():
    assert bp_category(135, 85)["category"] == "Hypertension stage 1"


def test_bp_stage_2():
    assert bp_category(146, 92)["category"] == "Hypertension stage 2"


def test_bp_hypertensive_crisis():
    assert bp_category(185, 125)["category"].startswith("Hypertensive crisis")


def test_bp_invalid_values():
    assert "error" in bp_category(0, 80)
    assert "error" in bp_category(120, -1)


# ---------- eGFR (CKD-EPI 2021) -------------------------------------------

def test_egfr_normal_male():
    r = egfr_ckd_epi_2021(1.0, 40, "male")
    assert r["ckd_stage"].startswith("G1")     # >= 90
    assert 90 <= r["egfr_ml_min_1_73m2"] <= 110


def test_egfr_reduced_function_male():
    # Higher creatinine + older age should put us into G2 or worse
    r = egfr_ckd_epi_2021(1.3, 62, "male")
    assert r["egfr_ml_min_1_73m2"] < 90
    assert r["ckd_stage"].startswith(("G2", "G3"))


def test_egfr_invalid_sex():
    assert "error" in egfr_ckd_epi_2021(1.0, 40, "other")


def test_egfr_rejects_pediatric():
    # Adult-only equation; the wrapper should refuse age < 18
    assert "error" in egfr_ckd_epi_2021(1.0, 10, "male")


def test_egfr_rejects_nonpositive_creatinine():
    assert "error" in egfr_ckd_epi_2021(0, 40, "male")


# ---------- Vaccine schedule (CDC adult snapshot) -------------------------

def test_vaccine_schedule_adult_includes_baseline():
    names = [v["vaccine"] for v in vaccine_schedule(27)["recommendations"]]
    assert any("Influenza" in n for n in names)
    assert any("Tdap" in n for n in names or "Td " in n for n in names) or \
        any("Tdap" in n for n in names)


def test_vaccine_schedule_senior_adds_pneumococcal_and_zoster():
    names = [v["vaccine"] for v in vaccine_schedule(70)["recommendations"]]
    assert any("Pneumococcal" in n for n in names)
    assert any("Zoster" in n for n in names)


def test_vaccine_schedule_rejects_pediatric():
    assert "error" in vaccine_schedule(10)


# ---------- Screening recommendations (USPSTF Grade A/B snapshot) --------

def test_screening_female_45_includes_breast_and_colorectal():
    names = [r["screening"]
             for r in screening_recommendations(45, "female")["recommendations"]]
    assert any("Breast" in n for n in names)
    assert any("Colorectal" in n for n in names)


def test_screening_male_45_excludes_breast_and_cervical():
    names = [r["screening"]
             for r in screening_recommendations(45, "male")["recommendations"]]
    assert not any("Breast" in n for n in names)
    assert not any("Cervical" in n for n in names)


def test_screening_aaa_only_male_65_to_75():
    male_65 = [r["screening"]
               for r in screening_recommendations(65, "male")["recommendations"]]
    male_80 = [r["screening"]
               for r in screening_recommendations(80, "male")["recommendations"]]
    female_65 = [r["screening"]
                 for r in screening_recommendations(65, "female")["recommendations"]]
    assert any("aneurysm" in n.lower() for n in male_65)
    assert not any("aneurysm" in n.lower() for n in male_80)   # outside the 65-75 window
    assert not any("aneurysm" in n.lower() for n in female_65)  # male-only


def test_screening_invalid_sex():
    assert "error" in screening_recommendations(50, "other")
