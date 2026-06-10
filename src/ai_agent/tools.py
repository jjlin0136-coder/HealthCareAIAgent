"""
Callable tools the agent can invoke during the ReAct loop.

Each function exposes a typed signature and a Google-style docstring so the
schema converter in `react.py` can auto-build an OpenAI tool spec, complete
with per-parameter descriptions. The list of tools registered with the agent
lives in `query.TOOLS`.

Categories:
  - Calculators (pure Python): bmi_calc, bp_category, egfr_ckd_epi_2021
  - External APIs: drug_info (DailyMed), drug_interactions (openFDA),
                   npi_search (CMS NPI Registry),
                   clinical_trials_search (ClinicalTrials.gov v2)
  - Curated knowledge: vaccine_schedule (CDC 2025 adult snapshot),
                       screening_recommendations (USPSTF Grade A/B summary)
  - Retrieval: condition_suggest (MedlinePlus BM25 retrieval)
  - Stateful: update_patient_profile (persists demographics / meds / allergies)

All tools return JSON-serializable dicts. External-API tools wrap exceptions
into an {"error": ...} response so a single tool failure can't crash the
agent's reasoning loop.
"""

import glob
import json
import logging
from datetime import datetime
from pathlib import Path

import requests

from ai_agent.medline import get_retriever
from ai_agent.patient_profile import apply_updates, load_profile, save_profile

logger = logging.getLogger(__name__)


_USPSTF_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def _latest_uspstf_file() -> Path | None:
    """
    Return the most recent data/uspstf-YYYY-MM-DD.json file by lexical sort
    (which matches chronological order for ISO date suffixes). Returns None
    if no versioned file exists — callers fall back to the hardcoded
    snapshot in that case.
    """
    pattern = str(_USPSTF_DATA_DIR / "uspstf-*.json")
    files = sorted(glob.glob(pattern))
    return Path(files[-1]) if files else None


# Cached versioned data. We re-resolve on first call (cheap) and cache so
# repeated screening calls in one process don't touch disk repeatedly.
_USPSTF_CACHE: dict | None = None


def _load_uspstf_data() -> dict | None:
    """Load the most recent versioned USPSTF JSON file, cached."""
    global _USPSTF_CACHE
    if _USPSTF_CACHE is not None:
        return _USPSTF_CACHE
    path = _latest_uspstf_file()
    if path is None:
        logger.info("[TOOL] no versioned USPSTF file found; falling back to inline snapshot")
        return None
    try:
        with path.open() as f:
            _USPSTF_CACHE = json.load(f)
        logger.info(f"[TOOL] loaded USPSTF data from {path.name} "
                    f"(last_verified={_USPSTF_CACHE.get('last_verified')!r})")
        return _USPSTF_CACHE
    except Exception as e:
        logger.warning(f"[TOOL] failed to load {path}: {e}; falling back to inline snapshot")
        return None


# Vital kinds we accept and the canonical unit for each. We don't lock the
# user out of other units — the tool stores whatever the caller passes — but
# the canonical list is what we suggest in the docstring and use to flag
# obvious typos in `_canonicalize_vital_kind`.
_VITAL_KINDS_TO_UNIT = {
    "blood_pressure": "mmHg",   # e.g. "146/92"
    "heart_rate": "bpm",
    "weight": "kg",
    "height": "cm",
    "temperature": "C",
    "blood_glucose": "mg/dL",
    "spo2": "%",
    "respiratory_rate": "breaths/min",
}


def _canonicalize_vital_kind(kind: str) -> str:
    """Map common aliases to canonical kind names. Returns input unchanged if unknown."""
    k = (kind or "").strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "bp": "blood_pressure",
        "systolic": "blood_pressure",
        "diastolic": "blood_pressure",
        "hr": "heart_rate",
        "pulse": "heart_rate",
        "temp": "temperature",
        "glucose": "blood_glucose",
        "sugar": "blood_glucose",
        "blood_sugar": "blood_glucose",
        "oxygen": "spo2",
        "o2": "spo2",
        "rr": "respiratory_rate",
    }
    return aliases.get(k, k)


def bmi_calc(height_cm: float, weight_kg: float):
    """
    Compute BMI given height_cm and weight_kg.

    Args:
        height_cm: height in cm
        weight_kg: Weight in kg
    """
    h = height_cm/100.0
    val = weight_kg/(h*h)
    cat = "underweight" if val<18.5 else "healthy weight" if val<25 else "overweight" if val<30 else "obesity"
    return {"bmi": round(val,1), "category": cat}

def drug_info(query: str):
    """
    Look up the FDA-approved DailyMed label URL for a drug by name.

    Args:
        query: Generic or brand drug name (e.g., 'ibuprofen', 'lisinopril').

    Returns:
        dict with the query and the DailyMed drug-info URL (or None if not found).
    """
    try:
        r = requests.get(
            "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json",
            params={"pagesize": 1, "search": query},
            timeout=15,
        )
        logger.info(f"[TOOL] drug_info({query}) -> HTTP {r.status_code}")
        url = None
        if r.ok and r.json().get("data"):
            sid = r.json()["data"][0]["setid"]
            url = f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={sid}"
        return {"query": query, "label_url": url,
                "source": "DailyMed (https://dailymed.nlm.nih.gov/)"}
    except Exception as e:
        return {"query": query, "error": str(e)}

def npi_search(postal_code: str='', specialty: str='', limit: int = 5):
    """
    Search US healthcare providers using the NPI Registry by postal code and/or specialty.

    Each result includes verifiable URLs constructed from the returned data:
      - `nppes_url`: NPPES Registry lookup for that NPI number (canonical).
      - `maps_url`: Google Maps directions URL built from the address.
    These are the ONLY URLs the agent should surface for a provider. There
    are no per-provider 'website' or 'profile' fields — do NOT invent any.

    Parameters
    ----------
    postal_code : str, 5-digit ZIP code (e.g., 10001)
    specialty : str, Provider specialty/taxonomy description (e.g., 'pediatrics').
    limit : int, Max results to return.
    """
    from urllib.parse import quote_plus

    params = {"version": "2.1", "limit": limit}
    if postal_code: params["postal_code"] = postal_code
    if specialty: params["taxonomy_description"] = specialty
    logger.info(f"[TOOL] npi_search params: {params}")

    try:
        r = requests.get("https://npiregistry.cms.hhs.gov/api/", params=params, timeout=20)
        r.raise_for_status()
        data = r.json().get("results") or []
    except Exception as e:
        logger.warning(f"[TOOL] npi_search failed: {e}")
        return {"error": str(e), "providers": [], "count": 0}
    providers = []
    for p in data:
        basic = p.get("basic", {})
        addr = (p.get("addresses") or [{}])[0]
        name = (
            f"{basic.get('first_name','')} {basic.get('last_name','')}".strip()
            or basic.get("organization_name")
        )
        address = (
            f"{addr.get('address_1','')}, {addr.get('city','')}, "
            f"{addr.get('state','')} {addr.get('postal_code','')}"
        ).strip(", ").strip()
        npi = p.get("number")

        # Canonical NPI Registry lookup. This URL takes a query string for
        # the registry search form — not a stable per-provider page, but
        # the result is reproducible and tells the user the NPI is real.
        nppes_url = (
            f"https://npiregistry.cms.hhs.gov/search?term={npi}"
            if npi else None
        )
        # Google Maps directions URL is always valid for any address string.
        maps_url = (
            f"https://www.google.com/maps/search/?api=1&query={quote_plus(address)}"
            if address and address != "," else None
        )

        providers.append({
            "npi": npi,
            "name": name,
            "specialty": (p.get("taxonomies") or [{}])[0].get("desc"),
            "phone": addr.get("telephone_number"),
            "address": address,
            "nppes_url": nppes_url,
            "maps_url": maps_url,
        })
    return {
        "count": len(providers),
        "providers": providers,
        "url_policy": (
            "Use ONLY the urls returned in each provider entry "
            "(nppes_url, maps_url). Do NOT invent 'Provider Profile' or "
            "personal websites for any provider — they are not in the data."
        ),
    }

def bp_category(sys: int, dia: int):
    """
    Classify adult blood pressure per ACC/AHA 2017 using systolic and diastolic mmHg.

    Args:
        sys: Systolic mmHg (e.g., 128).
        dia: Diastolic mmHg (e.g., 82).
    """
    if sys <= 0 or dia <= 0: return {"error": "invalid values"}
    if sys >= 180 or dia >= 120: cat = "Hypertensive crisis (seek care)"
    elif sys >= 140 or dia >= 90: cat = "Hypertension stage 2"
    elif 130 <= sys <= 139 or 80 <= dia <= 89: cat = "Hypertension stage 1"
    elif sys < 120 and dia < 80: cat = "Normal"
    else: cat = "Elevated"
    return {"systolic": sys, "diastolic": dia, "category": cat}


def egfr_ckd_epi_2021(creatinine_mg_dl: float, age: int, sex: str):
    """
    Estimate glomerular filtration rate (eGFR) using the race-free
    CKD-EPI 2021 equation. Adults only (>= 18 years).

    Args:
        creatinine_mg_dl: Serum creatinine in mg/dL (e.g., 1.1).
        age: Age in years (>= 18).
        sex: 'male' or 'female'.

    Returns:
        dict with eGFR in mL/min/1.73 m^2, CKD stage, the equation used,
        and echoed inputs.
    """
    s = (sex or "").strip().lower()
    if s not in ("male", "female"):
        return {"error": "sex must be 'male' or 'female'"}
    if creatinine_mg_dl <= 0 or age < 18:
        return {"error": "invalid inputs (need adult age >= 18 and positive creatinine)"}

    if s == "female":
        kappa, alpha, sex_factor = 0.7, -0.241, 1.012
    else:
        kappa, alpha, sex_factor = 0.9, -0.302, 1.0

    scr_k = creatinine_mg_dl / kappa
    egfr = (142
            * (min(scr_k, 1) ** alpha)
            * (max(scr_k, 1) ** -1.200)
            * (0.9938 ** age)
            * sex_factor)

    if egfr >= 90:   stage = "G1 (normal or high)"
    elif egfr >= 60: stage = "G2 (mildly decreased)"
    elif egfr >= 45: stage = "G3a (mild-to-moderate)"
    elif egfr >= 30: stage = "G3b (moderate-to-severe)"
    elif egfr >= 15: stage = "G4 (severely decreased)"
    else:            stage = "G5 (kidney failure)"

    return {
        "egfr_ml_min_1_73m2": round(egfr, 1),
        "ckd_stage": stage,
        "equation": "CKD-EPI 2021 (race-free)",
        "inputs": {"creatinine_mg_dl": creatinine_mg_dl, "age": age, "sex": s},
        "source": "https://www.kidney.org/professionals/kdoqi/gfr_calculator",
    }


def drug_interactions(drug: str):
    """
    Look up the FDA-approved label's 'Drug Interactions' section for a single drug
    via the openFDA drug label API. NOTE: this returns the interaction text from
    that one drug's label only — it is NOT a pairwise drug-drug interaction check.
    For a true pairwise check, call this for each drug and compare results manually.

    Args:
        drug: Generic or brand name (e.g., 'ibuprofen', 'warfarin').

    Returns:
        dict with drug name, interactions text (trimmed to 2000 chars),
        and the openFDA source URL.
    """
    try:
        r = requests.get(
            "https://api.fda.gov/drug/label.json",
            params={
                "search": f"openfda.generic_name:{drug} OR openfda.brand_name:{drug}",
                "limit": 1,
            },
            timeout=20,
        )
        logger.info(f"[TOOL] drug_interactions({drug}) -> HTTP {r.status_code}")
        if not r.ok or not r.json().get("results"):
            return {
                "drug": drug,
                "interactions": None,
                "note": "No openFDA label found; check spelling or try the generic name.",
            }
        result = r.json()["results"][0]
        text_list = (result.get("drug_interactions")
                     or result.get("drug_interactions_table")
                     or ["No drug-interactions section found in this label."])
        joined = "\n".join(text_list)
        snippet = joined[:2000] + ("…[truncated]" if len(joined) > 2000 else "")
        return {
            "drug": drug,
            "interactions": snippet,
            "source": "openFDA drug label (https://open.fda.gov/apis/drug/label/)",
        }
    except Exception as e:
        return {"drug": drug, "error": str(e)}


def clinical_trials_search(condition: str, location: str = "",
                           status: str = "RECRUITING", limit: int = 5):
    """
    Search ClinicalTrials.gov (v2 API) for studies matching a condition,
    optionally filtered by location and recruitment status.

    Args:
        condition: Disease or condition (e.g., 'type 2 diabetes').
        location: Optional free-text location (city, state, or country).
        status: Recruitment status — one of RECRUITING, ACTIVE_NOT_RECRUITING,
                COMPLETED, ENROLLING_BY_INVITATION, NOT_YET_RECRUITING.
                Defaults to RECRUITING.
        limit: Max trials to return (1-20).

    Returns:
        dict with condition, count, and a list of trial summaries
        (NCT id, title, status, first 3 locations, link).
    """
    try:
        params = {
            "query.cond": condition,
            "filter.overallStatus": status,
            "pageSize": max(1, min(limit, 20)),
            "format": "json",
        }
        if location:
            params["query.locn"] = location
        r = requests.get("https://clinicaltrials.gov/api/v2/studies",
                         params=params, timeout=20)
        logger.info(f"[TOOL] clinical_trials_search({condition}) -> HTTP {r.status_code}")
        r.raise_for_status()
        studies = r.json().get("studies", [])
        out = []
        for s in studies:
            proto = s.get("protocolSection", {})
            ident = proto.get("identificationModule", {})
            nct = ident.get("nctId")
            locs_raw = (proto.get("contactsLocationsModule", {}) or {}).get("locations") or []
            locs = [
                ", ".join(filter(None, [l.get("city"), l.get("state"), l.get("country")]))
                for l in locs_raw[:3]
            ]
            out.append({
                "nct_id": nct,
                "title": ident.get("briefTitle"),
                "status": proto.get("statusModule", {}).get("overallStatus"),
                "locations": locs,
                "url": f"https://clinicaltrials.gov/study/{nct}" if nct else None,
            })
        return {"condition": condition, "count": len(out), "trials": out}
    except Exception as e:
        return {"condition": condition, "error": str(e)}


# CDC Adult Immunization Schedule — simplified snapshot of 2025 recommendations.
# Source: https://www.cdc.gov/vaccines/hcp/imz-schedules/adult-age.html
# Hardcoded because the CDC does not publish a public REST API for this schedule.
_ADULT_VACCINES = [
    {"name": "COVID-19", "min_age": 18, "max_age": 999,
     "note": "Stay up to date per latest CDC guidance."},
    {"name": "Influenza (flu)", "min_age": 18, "max_age": 999,
     "note": "Annual vaccination."},
    {"name": "Tdap / Td booster", "min_age": 18, "max_age": 999,
     "note": "Td or Tdap every 10 years; one Tdap dose if not received as adult."},
    {"name": "MMR", "min_age": 18, "max_age": 999,
     "note": "1–2 doses if no evidence of immunity."},
    {"name": "Varicella", "min_age": 18, "max_age": 999,
     "note": "2 doses if no evidence of immunity."},
    {"name": "HPV", "min_age": 18, "max_age": 26,
     "note": "Through age 26 if not previously vaccinated; shared decision 27–45."},
    {"name": "Zoster (Shingrix)", "min_age": 50, "max_age": 999,
     "note": "2 doses."},
    {"name": "Pneumococcal (PCV20 or PCV15+PPSV23)", "min_age": 65, "max_age": 999,
     "note": "Also recommended 19–64 with risk conditions."},
    {"name": "RSV", "min_age": 75, "max_age": 999,
     "note": "Also 60–74 with risk factors (shared clinical decision)."},
    {"name": "Hepatitis B", "min_age": 18, "max_age": 59,
     "note": "All adults 19–59; >=60 only if risk factors."},
]


def vaccine_schedule(age: int, sex: str = "any"):
    """
    Look up routine adult vaccines recommended at a given age per the CDC
    Adult Immunization Schedule (2025 snapshot). Adults only (>= 18).

    Args:
        age: Adult age in years.
        sex: 'male', 'female', or 'any' (currently informational only).

    Returns:
        dict with age, list of recommended vaccines, CDC source URL,
        and a disclaimer.
    """
    if age < 18:
        return {"error": "This tool covers the adult schedule (18+). "
                         "For pediatrics see the CDC child & adolescent schedule."}
    recs = [v for v in _ADULT_VACCINES if v["min_age"] <= age <= v["max_age"]]
    return {
        "age": age,
        "recommendations": [{"vaccine": v["name"], "note": v["note"]} for v in recs],
        "source": "CDC Adult Immunization Schedule "
                  "(https://www.cdc.gov/vaccines/hcp/imz-schedules/adult-age.html)",
        "disclaimer": "Snapshot of 2025 schedule. Confirm with your clinician "
                      "and the latest CDC page.",
    }


# USPSTF Grade A/B screening recommendations — simplified summary for common adult cases.
# Source: https://www.uspreventiveservicestaskforce.org/uspstf/recommendation-topics
_SCREENINGS = [
    {"name": "Colorectal cancer", "min_age": 45, "max_age": 75, "sex": "any",
     "note": "Stool-based test yearly, or colonoscopy every 10 years."},
    {"name": "Breast cancer (mammography)", "min_age": 40, "max_age": 74, "sex": "female",
     "note": "Biennial mammography."},
    {"name": "Cervical cancer", "min_age": 21, "max_age": 65, "sex": "female",
     "note": "Pap every 3 yr (21–29); Pap + HPV co-test every 5 yr (30–65)."},
    {"name": "Lung cancer (low-dose CT)", "min_age": 50, "max_age": 80, "sex": "any",
     "note": "Annual LDCT if 20+ pack-year smoking and currently smoke or quit within 15 yr."},
    {"name": "Abdominal aortic aneurysm (one-time ultrasound)",
     "min_age": 65, "max_age": 75, "sex": "male",
     "note": "One-time screening for men who ever smoked."},
    {"name": "Hypertension", "min_age": 18, "max_age": 999, "sex": "any",
     "note": "Screen all adults; BP at clinic visits."},
    {"name": "Type 2 diabetes / prediabetes", "min_age": 35, "max_age": 70, "sex": "any",
     "note": "Screen overweight/obese adults; repeat every 3 years if normal."},
    {"name": "Hepatitis C", "min_age": 18, "max_age": 79, "sex": "any",
     "note": "One-time screening for all adults."},
    {"name": "Depression", "min_age": 18, "max_age": 999, "sex": "any",
     "note": "Screen all adults with adequate follow-up systems in place."},
    {"name": "Osteoporosis (DEXA)", "min_age": 65, "max_age": 999, "sex": "female",
     "note": "Earlier in women with elevated fracture risk."},
]


def screening_recommendations(age: int, sex: str):
    """
    Return USPSTF Grade A/B preventive-screening recommendations applicable at a
    given adult age and sex.

    Reads from the most recent versioned data file at data/uspstf-*.json
    (run `make uspstf-index` to refresh). Falls back to the inline snapshot
    if no versioned file is present.

    Args:
        age: Age in years.
        sex: 'male' or 'female'.

    Returns:
        dict with age, sex, list of applicable screenings (each with name,
        grade, note), source URL, and the data file's last_verified date.
    """
    s = (sex or "").strip().lower()
    if s not in ("male", "female"):
        return {"error": "sex must be 'male' or 'female'"}

    data = _load_uspstf_data()
    if data and "screenings" in data:
        screenings = data["screenings"]
        last_verified = data.get("last_verified", "unknown")
        source = data.get("source", "USPSTF")
    else:
        screenings = _SCREENINGS
        last_verified = "inline snapshot (no versioned data file present)"
        source = "USPSTF inline snapshot"

    out = []
    for r in screenings:
        if r["sex"] not in (s, "any"):
            continue
        if r["min_age"] <= age <= r["max_age"]:
            entry = {"screening": r["name"], "note": r["note"]}
            if "grade" in r:
                entry["grade"] = r["grade"]
            out.append(entry)

    return {
        "age": age,
        "sex": s,
        "recommendations": out,
        "last_verified": last_verified,
        "source": source,
        "disclaimer": "Simplified summary of Grade A/B recommendations; "
                      "discuss with your clinician.",
    }


def update_patient_profile(
    age: int | None = None,
    sex: str | None = None,
    country: str | None = None,
    height_cm: float | None = None,
    weight_kg: float | None = None,
    is_pregnant: bool | None = None,
    is_smoker: bool | None = None,
    add_allergies: list[str] | None = None,
    add_medications: list[str] | None = None,
    add_conditions: list[str] | None = None,
):
    """
    Persist new facts about the patient so they're remembered across turns and
    sessions. Call this whenever the user mentions a new personal fact (age,
    sex, height/weight, country, pregnancy/smoking status, an allergy, a
    medication, or a diagnosed condition). Only include arguments you have new
    information for; omit the rest. Lists are appended to (not replaced) and
    automatically deduplicated.

    Args:
        age: Age in years (e.g., 25).
        sex: 'male' or 'female'.
        country: ISO-ish country code or name (e.g., 'US', 'UK', 'India').
        height_cm: Height in centimeters.
        weight_kg: Weight in kilograms.
        is_pregnant: True if currently pregnant.
        is_smoker: True if a current smoker.
        add_allergies: New allergies to append (e.g., ['penicillin', 'peanuts']).
        add_medications: New medications to append (e.g., ['lisinopril 10mg']).
        add_conditions: New diagnosed conditions to append (e.g., ['asthma']).

    Returns:
        dict with the updated profile snapshot.
    """
    p = load_profile()
    before = p.to_dict()

    apply_updates(
        p,
        age=age,
        sex=sex,
        country=country,
        height_cm=height_cm,
        weight_kg=weight_kg,
        is_pregnant=is_pregnant,
        is_smoker=is_smoker,
        allergies=add_allergies,
        medications=add_medications,
        conditions=add_conditions,
    )
    after = p.to_dict()

    # Detect a no-op call: model invoked us defensively when every field
    # we received was already on file. Don't write to disk, and tell the
    # model explicitly so its next reasoning step doesn't narrate a
    # phantom 'profile updated' message to the user.
    if before == after:
        logger.info("[TOOL] update_patient_profile no-op (no changes)")
        return {
            "ok": True,
            "no_change": True,
            "reason": (
                "All fields you passed were already in the profile. No "
                "update was needed. Do NOT mention 'updating the profile' "
                "in your reply — there was nothing to update."
            ),
            "summary": p.summary(),
        }

    save_profile(p)
    changed_fields = [k for k in after if before.get(k) != after.get(k)]
    return {
        "ok": True,
        "no_change": False,
        "changed_fields": changed_fields,
        "profile": after,
        "summary": p.summary(),
    }


# Reference ranges + interpretation buckets for common adult labs.
# These are general adult ranges. Pediatric, pregnancy-specific, and
# disease-modified ranges (e.g., diabetic A1c goal of <7%) are NOT encoded
# here — the assistant should defer to a clinician for those nuances.
# Sources noted per entry; all are widely cited US reference ranges.
_LAB_DEFINITIONS: dict[str, dict] = {
    "a1c": {
        "aliases": ["hba1c", "hemoglobin a1c", "glycated hemoglobin"],
        "unit": "%",
        "source": "ADA Standards of Care (2025) — https://diabetesjournals.org/care",
        "bands": [
            (None, 5.7, "Normal"),
            (5.7, 6.5, "Prediabetes"),
            (6.5, None, "Diabetes range (ADA threshold ≥ 6.5%)"),
        ],
        "note": "A1c reflects ~3-month average blood glucose. One reading "
                "near a threshold is usually re-checked before changing care.",
    },
    "fasting_glucose": {
        "aliases": ["fasting blood glucose", "fpg", "fasting sugar"],
        "unit": "mg/dL",
        "source": "ADA Standards of Care (2025)",
        "bands": [
            (None, 100, "Normal"),
            (100, 126, "Impaired fasting glucose (prediabetes range)"),
            (126, None, "Diabetes range (ADA threshold ≥ 126 mg/dL fasting)"),
        ],
        "note": "Must be fasting (≥ 8 hours without caloric intake). A single "
                "elevated value is usually confirmed by repeat testing.",
    },
    "total_cholesterol": {
        "aliases": ["cholesterol", "tc"],
        "unit": "mg/dL",
        "source": "AHA/ACC 2018 Cholesterol Guideline",
        "bands": [
            (None, 200, "Desirable"),
            (200, 240, "Borderline high"),
            (240, None, "High"),
        ],
        "note": "Total cholesterol alone is a rough indicator — LDL, HDL, and "
                "ASCVD risk score matter more for treatment decisions.",
    },
    "ldl": {
        "aliases": ["ldl-c", "ldl cholesterol", "low density lipoprotein"],
        "unit": "mg/dL",
        "source": "AHA/ACC 2018 Cholesterol Guideline",
        "bands": [
            (None, 100, "Optimal"),
            (100, 130, "Near optimal"),
            (130, 160, "Borderline high"),
            (160, 190, "High"),
            (190, None, "Very high (consider statin per ACC/AHA)"),
        ],
        "note": "LDL is the primary lipid target. Goals tighten with diabetes, "
                "known CVD, or high ASCVD risk.",
    },
    "hdl": {
        "aliases": ["hdl-c", "hdl cholesterol", "high density lipoprotein"],
        "unit": "mg/dL",
        "source": "AHA/ACC 2018 Cholesterol Guideline",
        # HDL flips the usual direction: higher is better.
        "bands": [
            (None, 40, "Low (CVD risk factor)"),
            (40, 60, "Acceptable"),
            (60, None, "Optimal (cardioprotective)"),
        ],
        "note": "For HDL, higher is better — opposite direction from LDL.",
    },
    "triglycerides": {
        "aliases": ["tg", "trigs"],
        "unit": "mg/dL",
        "source": "AHA/ACC 2018 Cholesterol Guideline",
        "bands": [
            (None, 150, "Normal"),
            (150, 200, "Borderline high"),
            (200, 500, "High"),
            (500, None, "Very high (pancreatitis risk)"),
        ],
        "note": "Should be measured fasting for accuracy.",
    },
    "tsh": {
        "aliases": ["thyroid stimulating hormone", "thyrotropin"],
        "unit": "mIU/L",
        "source": "ATA / AACE guidelines (typical adult reference range)",
        "bands": [
            (None, 0.4, "Low (possible hyperthyroidism)"),
            (0.4, 4.0, "Within typical reference range"),
            (4.0, 10.0, "Mildly elevated (subclinical hypothyroidism range)"),
            (10.0, None, "Elevated (overt hypothyroidism range)"),
        ],
        "note": "Reference ranges vary by lab; pregnancy ranges are tighter. "
                "Always interpret with free T4 and clinical picture.",
    },
    "hemoglobin": {
        "aliases": ["hgb", "hb"],
        "unit": "g/dL",
        "source": "WHO anemia thresholds",
        # Hemoglobin reference depends on sex; we handle sex-specific bands below.
        "bands_by_sex": {
            "male": [
                (None, 13.0, "Anemia (per WHO threshold)"),
                (13.0, 17.5, "Within typical adult male range"),
                (17.5, None, "Elevated (polycythemia range)"),
            ],
            "female": [
                (None, 12.0, "Anemia (per WHO threshold)"),
                (12.0, 15.5, "Within typical adult female range"),
                (15.5, None, "Elevated (polycythemia range)"),
            ],
        },
        "note": "Pregnancy lowers the anemia threshold (typically 11 g/dL). "
                "Acute blood loss vs. chronic anemia are managed differently.",
    },
    "wbc": {
        "aliases": ["white blood cells", "leukocytes", "white count"],
        "unit": "x10^9/L",
        "source": "Common adult reference range",
        "bands": [
            (None, 4.0, "Leukopenia (low WBC)"),
            (4.0, 11.0, "Within typical adult range"),
            (11.0, None, "Leukocytosis (high WBC — often infection or stress)"),
        ],
        "note": "Some labs report in /µL (1000x larger units) — 4500 /µL = 4.5 x10^9/L.",
    },
    "platelets": {
        "aliases": ["plt", "platelet count"],
        "unit": "x10^9/L",
        "source": "Common adult reference range",
        "bands": [
            (None, 150, "Thrombocytopenia (low platelets)"),
            (150, 450, "Within typical adult range"),
            (450, None, "Thrombocytosis (high platelets)"),
        ],
        "note": "Bleeding risk rises meaningfully below ~50; surgery often "
                "needs ≥100. Causes vary widely.",
    },
}


def _canonicalize_lab_test(name: str) -> str | None:
    """Map a user-supplied test name to a canonical lab key, or None if unknown."""
    n = (name or "").strip().lower().replace("-", "_").replace(" ", "_")
    if n in _LAB_DEFINITIONS:
        return n
    # Fall back to alias scan.
    for canonical, spec in _LAB_DEFINITIONS.items():
        if n == canonical:
            return canonical
        for alias in spec.get("aliases", []):
            if n == alias.lower().replace("-", "_").replace(" ", "_"):
                return canonical
    return None


def _band_for(value: float, bands: list[tuple]) -> str:
    """Pick the matching (low, high, label) band for a numeric value."""
    for low, high, label in bands:
        low_ok = (low is None) or (value >= low)
        high_ok = (high is None) or (value < high)
        if low_ok and high_ok:
            return label
    return "Out of all defined ranges (re-check value/unit)"


def lab_interpret(
    test: str,
    value: float,
    unit: str | None = None,
    age: int | None = None,
    sex: str | None = None,
):
    """
    Interpret a single common lab value: returns reference range, the band
    the value falls into, and a short clinical note. Call whenever the user
    shares a lab value with a unit (e.g., 'A1c is 6.2%', 'LDL 130 mg/dL').
    INFORMATIONAL ONLY — not a diagnosis; treatment belongs with a clinician.

    Supported tests (canonical names):
      a1c, fasting_glucose, total_cholesterol, ldl, hdl, triglycerides,
      tsh, hemoglobin, wbc, platelets.

    Common aliases auto-map (e.g., 'HbA1c' → a1c, 'LDL-C' → ldl,
    'platelet count' → platelets).

    Args:
        test: Test name (canonical or alias).
        value: Numeric value as reported.
        unit: Unit string for sanity-checking. The tool returns a warning
            if the supplied unit doesn't match the expected one (it does
            NOT auto-convert — converting silently is dangerous).
        age: Adult age in years. Used informationally; reference ranges
            here are adult-general (>= 18).
        sex: 'male' or 'female'. Required for sex-specific tests like
            hemoglobin; ignored otherwise.

    Returns:
        dict with the canonical test name, value+unit, the band (e.g.,
        'Prediabetes'), the reference range text, a clinical note,
        the cited source, and a disclaimer.
    """
    canonical = _canonicalize_lab_test(test)
    if canonical is None:
        return {
            "error": "unknown test",
            "detail": f"'{test}' isn't in the supported set: "
                      + ", ".join(sorted(_LAB_DEFINITIONS.keys())),
        }
    try:
        v = float(value)
    except (TypeError, ValueError):
        return {"error": "value must be numeric", "got": value}

    spec = _LAB_DEFINITIONS[canonical]
    expected_unit = spec["unit"]

    # Sex-specific bands (hemoglobin currently)
    bands = spec.get("bands")
    if bands is None:
        sex_norm = (sex or "").strip().lower()
        if sex_norm not in ("male", "female"):
            return {
                "error": "sex_required",
                "detail": f"{canonical} has sex-specific reference ranges; "
                          "pass sex='male' or sex='female'.",
            }
        bands = spec["bands_by_sex"][sex_norm]

    band = _band_for(v, bands)
    # Render the reference table as human-readable strings.
    ref_lines = []
    for low, high, label in bands:
        if low is None:
            ref_lines.append(f"< {high} {expected_unit}: {label}")
        elif high is None:
            ref_lines.append(f"≥ {low} {expected_unit}: {label}")
        else:
            ref_lines.append(f"{low}–{high} {expected_unit}: {label}")

    result = {
        "test": canonical,
        "value": v,
        "unit": unit or expected_unit,
        "expected_unit": expected_unit,
        "band": band,
        "reference": ref_lines,
        "note": spec.get("note", ""),
        "source": spec.get("source", ""),
        "disclaimer": "Informational only — not a diagnosis or treatment "
                      "recommendation. Discuss results with your clinician.",
    }
    if unit and unit.lower() != expected_unit.lower():
        result["unit_warning"] = (
            f"Reported unit '{unit}' differs from the expected '{expected_unit}'. "
            "Confirm units before interpreting — values in non-standard units "
            "can land in the wrong band."
        )
    return result


def log_vital(
    kind: str,
    value: str,
    unit: str | None = None,
    timestamp: str | None = None,
):
    """
    Record a single vital sign reading on the patient profile so it can be
    referenced in future turns. Use whenever the user reports a discrete
    measurement (blood pressure, heart rate, weight, temperature, blood
    glucose, SpO2, respiratory rate).

    Args:
        kind: What was measured. Canonical kinds: blood_pressure, heart_rate,
            weight, height, temperature, blood_glucose, spo2,
            respiratory_rate. Common aliases (bp, hr, pulse, temp, glucose,
            sugar, o2) are auto-mapped.
        value: The measurement as a string ('146/92' for BP, '72' for HR,
            '98.6' for temperature, etc.). Strings tolerate fractions
            like '146/92' and decimals.
        unit: The unit of measurement. Defaults to the canonical unit for
            the kind (mmHg for BP, bpm for HR, kg for weight, cm for height,
            C for temperature, mg/dL for blood glucose, % for SpO2,
            breaths/min for respiratory rate).
        timestamp: ISO-8601 timestamp of the reading. Defaults to now.

    Returns:
        dict with the logged entry and the count of stored vitals.
    """
    canonical = _canonicalize_vital_kind(kind)
    if not canonical:
        return {"error": "kind is required"}
    if value is None or str(value).strip() == "":
        return {"error": "value is required"}
    chosen_unit = unit or _VITAL_KINDS_TO_UNIT.get(canonical) or ""
    ts = timestamp or datetime.utcnow().isoformat(timespec="seconds")

    entry = {
        "kind": canonical,
        "value": str(value).strip(),
        "unit": chosen_unit,
        "timestamp": ts,
    }
    p = load_profile()
    apply_updates(p, vitals=[entry])
    save_profile(p)
    logger.info(f"[TOOL] log_vital recorded {entry}")
    return {
        "ok": True,
        "logged": entry,
        "total_vitals": len(p.vitals),
    }


# Triage-category tags applied to MedlinePlus topics. The goal is to let the
# agent communicate "this is common and usually benign" vs "this is rare but
# can't-miss" — two ideas that BM25 ranking can't distinguish. Keys are
# substring-matched (case-insensitive) against the topic title. This is a
# curated list, not exhaustive; anything not listed is tagged 'general'.
_CONDITION_TAGS: dict[str, str] = {
    # ---- can't-miss: life- or limb-threatening, time-sensitive ----------
    "stroke": "cant_miss",
    "transient ischemic attack": "cant_miss",
    "heart attack": "cant_miss",
    "myocardial infarction": "cant_miss",
    "pulmonary embolism": "cant_miss",
    "deep vein thrombosis": "cant_miss",
    "meningitis": "cant_miss",
    "subarachnoid hemorrhage": "cant_miss",
    "aortic aneurysm": "cant_miss",
    "aortic dissection": "cant_miss",
    "sepsis": "cant_miss",
    "anaphylaxis": "cant_miss",
    "ectopic pregnancy": "cant_miss",
    "appendicitis": "cant_miss",
    "diabetic ketoacidosis": "cant_miss",
    "seizure": "cant_miss",
    "suicide": "cant_miss",
    # ---- common: typical, usually-benign presentations ------------------
    "common cold": "common",
    "tension headache": "common",
    "migraine": "common",
    "sinusitis": "common",
    "pharyngitis": "common",
    "gastroenteritis": "common",
    "constipation": "common",
    "indigestion": "common",
    "heartburn": "common",
    "gerd": "common",
    "allergic rhinitis": "common",
    "seasonal allergies": "common",
    "muscle strain": "common",
    "back pain": "common",
    "tension-type headache": "common",
    "viral infection": "common",
    "urinary tract infection": "common",
}


def _triage_tag_for(title: str) -> str:
    """Return 'cant_miss', 'common', or 'general' based on the topic title."""
    t = (title or "").lower()
    for needle, tag in _CONDITION_TAGS.items():
        if needle in t:
            return tag
    return "general"


def condition_suggest(
    chief_complaint: str,
    associated_symptoms: list[str] | None = None,
    duration_days: int | None = None,
    severity_0_10: int | None = None,
    age: int | None = None,
    sex: str | None = None,
    limit: int = 5,
):
    """
    Suggest possible MedlinePlus topics matching the patient's symptoms.
    ALWAYS call this FIRST whenever the user describes symptoms and asks
    "what could this be?" or "should I be worried?" — it grounds the answer
    in vetted MedlinePlus topics rather than model knowledge alone. After
    calling, explain the top 2-3 most plausible matches in patient-friendly
    language, cite the MedlinePlus URLs, and state these are possibilities
    — NOT a diagnosis. INFORMATIONAL ONLY.

    Args:
        chief_complaint: Main symptom in plain words (e.g., 'dry cough', 'headache').
        associated_symptoms: Other symptoms present (e.g., ['fatigue', 'no fever']).
        duration_days: How long symptoms have been present, if known.
        severity_0_10: Severity on a 0-10 scale, if known.
        age: Patient age (used to refine query context).
        sex: 'male' or 'female' (used to refine query context).
        limit: Max topics to return (1-10).

    Returns:
        dict with 'matches' (list of MedlinePlus topics with title/url/summary/score),
        a 'query' echo, and a mandatory 'disclaimer'.
    """
    parts: list[str] = [chief_complaint]
    if associated_symptoms:
        parts.extend(associated_symptoms)
    if duration_days is not None:
        parts.append(f"{duration_days} days")
    if severity_0_10 is not None:
        parts.append(f"severity {severity_0_10}/10")
    if age is not None:
        parts.append(f"age {age}")
    if sex:
        parts.append(sex)
    query = " ".join(parts)

    k = max(1, min(int(limit), 10))
    try:
        matches = get_retriever().retrieve(
            query, top_k=k, chief_complaint=chief_complaint,
        )
    except FileNotFoundError as e:
        return {"error": str(e), "query": query, "matches": []}
    except Exception as e:
        logger.warning(f"[TOOL] condition_suggest failed: {e}")
        return {"error": f"{type(e).__name__}: {e}", "query": query, "matches": []}

    # Title-relevance filter — drop matches whose title shares zero non-
    # stopword tokens with the chief complaint. Without this, BM25 noise
    # from the topic body text can pull wildly off-topic results to the
    # top (e.g., 'Testicular Disorders' returned for chief_complaint=
    # 'back pain' because the body text mentions back-related anatomy).
    # We require at least one meaningful token overlap between the chief
    # complaint and the match title — if zero overlap, the match is
    # almost certainly noise and we'd rather surface fewer-but-relevant
    # results than pad with irrelevant ones.
    _CC_STOPWORDS = {
        "a", "an", "the", "and", "or", "of", "in", "on", "with", "to",
        "is", "are", "for", "my", "i", "have", "has",
    }
    cc_tokens = {
        t for t in chief_complaint.lower().split()
        if t and t not in _CC_STOPWORDS and len(t) >= 3
    }
    if cc_tokens:
        before = len(matches)
        matches = [
            m for m in matches
            if any(t in (m.get("title", "") or "").lower() for t in cc_tokens)
        ]
        dropped = before - len(matches)
        if dropped:
            logger.info(
                f"[TOOL] condition_suggest dropped {dropped} title-irrelevant "
                f"matches for chief_complaint={chief_complaint!r}"
            )

    # Tag each match with a triage category so the agent can communicate
    # likelihood band, not just rank. 'common' matches should be presented
    # first in patient-friendly language; 'cant_miss' matches should always
    # be surfaced with explicit red-flag guidance even if they rank lower.
    for m in matches:
        m["triage_category"] = _triage_tag_for(m.get("title", ""))

    return {
        "query": query,
        "matches": matches,
        "source": "MedlinePlus (NIH) — https://medlineplus.gov/",
        "guidance": (
            "Each match has a 'triage_category' field: 'common' = typically "
            "benign presentations; 'cant_miss' = rare but serious causes that "
            "must be ruled out; 'general' = uncategorized. When responding, "
            "lead with common possibilities, but ALWAYS mention any 'cant_miss' "
            "matches with the relevant red-flag symptoms even if they ranked "
            "lower."
        ),
        "disclaimer": (
            "These are health topics whose descriptions match the symptoms "
            "you described. They are NOT a diagnosis and do not rank conditions "
            "by likelihood for your specific case. Use as a starting point for "
            "discussion with a clinician."
        ),
    }