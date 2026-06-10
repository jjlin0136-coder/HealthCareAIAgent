"""
Deterministic pre-fetches that run before the ReAct loop.

The system-prompt rules "always call condition_suggest first on symptom
questions" and "always call bmi_calc rather than doing arithmetic yourself"
are unreliable on small models. Instead of relying on the model to follow
them, we detect the conditions ourselves, call the tool deterministically,
and inject the result into the user message + seed the ReAct trace with a
synthetic step so the trace correctly shows the tool was called.

Each pre-fetch function returns a `PrefetchResult` with:
  - `block`:  text to append to the user-content message
  - `steps`:  synthetic ReActStep(s) to seed the trace via `initial_steps`

`run_prefetches` composes the individual pre-fetches and concatenates their
results. Adding a new pre-fetch is a one-line change in `run_prefetches`.
"""

import logging
import re
from dataclasses import dataclass, field

from ai_agent.intake import extract_chief_complaint, looks_like_symptom_message
from ai_agent.patient_profile import PatientProfile
from ai_agent.react import ReActStep
from ai_agent.tools import bmi_calc, bp_category, condition_suggest, drug_info

logger = logging.getLogger(__name__)

# Regex patterns for BMI pre-fetch (module-level to avoid recompiling each call)
_HEIGHT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*cm", re.I)
_WEIGHT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*kg", re.I)

# Blood-pressure pattern: systolic/diastolic (e.g. "146/92", "120 / 80")
_BP_RE = re.compile(r"\b(\d{2,3})\s*/\s*(\d{2,3})\b")

# Drug-info question patterns. Each branch captures the drug-name candidate
# token. We try multiple shapes so "what is X for", "what's X used for",
# "what does X treat", "tell me about X", "info on X" all hit.
_DRUG_QUESTION_RE = re.compile(
    r"\b(?:"
    r"what(?:'s|\s+is)\s+(\w+)\s+(?:used\s+)?for"
    r"|what\s+(?:does|do)\s+(\w+)\s+(?:do|treat|help\s+with)"
    r"|tell\s+me\s+about\s+(\w+)"
    r"|info(?:rmation)?\s+(?:on|about)\s+(\w+)"
    r")\b",
    re.IGNORECASE,
)

# Allowlist gating the DailyMed network call. Open-ended drug-name extraction
# would fire on "what is sleep for?" or "what is exercise used for?" and hit
# the API for every non-drug noun. The allowlist is intentionally small and
# easy to extend; misses are graceful (no pre-fetch, model still has the
# drug_info tool available to call itself).
_KNOWN_DRUGS = frozenset({
    # Pain / anti-inflammatory
    "ibuprofen", "acetaminophen", "paracetamol", "aspirin", "naproxen",
    "celecoxib", "diclofenac", "tylenol", "advil", "motrin", "aleve",
    # Cardiovascular
    "lisinopril", "amlodipine", "losartan", "metoprolol", "atorvastatin",
    "simvastatin", "rosuvastatin", "warfarin", "clopidogrel", "apixaban",
    # Diabetes / weight
    "metformin", "glipizide", "insulin", "ozempic", "semaglutide", "wegovy",
    "jardiance", "empagliflozin",
    # Psychiatric
    "sertraline", "fluoxetine", "escitalopram", "citalopram", "bupropion",
    "venlafaxine", "duloxetine", "lorazepam", "alprazolam", "diazepam",
    "trazodone", "mirtazapine", "zoloft", "lexapro", "prozac", "xanax",
    "ativan", "valium",
    # Antibiotics
    "amoxicillin", "azithromycin", "doxycycline", "ciprofloxacin",
    "cephalexin", "penicillin", "clindamycin",
    # GI
    "omeprazole", "esomeprazole", "pantoprazole", "ranitidine", "famotidine",
    "ondansetron",
    # Allergy / respiratory
    "loratadine", "cetirizine", "fexofenadine", "diphenhydramine",
    "albuterol", "fluticasone", "montelukast",
    # Steroids / hormones / thyroid
    "prednisone", "prednisolone", "levothyroxine",
    # Pain / opioid (educational lookups — drug_info just returns a label URL)
    "gabapentin", "pregabalin", "tramadol", "morphine", "oxycodone",
    "hydrocodone",
    # ED
    "viagra", "sildenafil", "cialis", "tadalafil",
})


@dataclass
class PrefetchResult:
    """
    What a pre-fetch contributes to the next ReAct turn.

    `block` is appended to the user message so the model can read the tool
    result without making the call itself. `steps` are inserted into the
    ReAct trace via `initial_steps=` so the visible reasoning correctly
    shows the deterministic tool call.
    """
    block: str = ""
    steps: list[ReActStep] = field(default_factory=list)


def prefetch_condition_suggest(
    req: str,
    profile: PatientProfile,
    recent_history_text: str,
) -> PrefetchResult:
    """
    Pre-call `condition_suggest` when the message (or recent history) looks
    like a symptom report. Returns an empty result if no symptom is detected
    or if the tool returns no matches.
    """
    if not looks_like_symptom_message(req, recent_history_text):
        return PrefetchResult()

    chief = extract_chief_complaint(req) or extract_chief_complaint(recent_history_text)
    if not chief:
        return PrefetchResult()

    try:
        cs_args = dict(chief_complaint=chief, age=profile.age, sex=profile.sex, limit=5)
        cs_result = condition_suggest(**cs_args)
    except Exception as e:
        logger.warning(f"[AGENT] pre-fetch condition_suggest failed: {e}")
        return PrefetchResult()

    matches = cs_result.get("matches", []) if isinstance(cs_result, dict) else []
    if not matches:
        return PrefetchResult()

    # Inline a compact summary the model can read straight off.
    # Full JSON would be noisy and waste tokens.
    bullets = [
        f"  - [{m.get('triage_category', 'general')}] {m.get('title')}: {m.get('url')}"
        for m in matches
    ]
    url_list = ", ".join(m.get("url", "") for m in matches[:3] if m.get("url"))
    block = (
        "\n[MedlinePlus matches already retrieved "
        f"(condition_suggest called for chief_complaint={chief!r}).\n"
        "REQUIRED: your reply MUST include the MedlinePlus URL(s) from these "
        f"results: {url_list}\n"
        "Do NOT call condition_suggest again. Do NOT omit the URLs — "
        "citing them is mandatory, not optional.\n"
        + "\n".join(bullets) + "\n]\n"
    )
    step = ReActStep(
        step=0,
        thought=f"Pre-fetching MedlinePlus matches for symptom: {chief!r}.",
        tool_name="condition_suggest",
        tool_args=cs_args,
        observation=cs_result,
    )
    logger.info(
        f"[AGENT] pre-fetched condition_suggest for {chief!r}: "
        f"{len(matches)} matches"
    )
    return PrefetchResult(block=block, steps=[step])


def prefetch_bmi(req: str) -> PrefetchResult:
    """
    Pre-call `bmi_calc` when the message contains "bmi" plus an explicit
    height (cm) and weight (kg). Small models often try to compute BMI
    themselves (and get it wrong); pre-computing means they can quote the
    exact value without doing arithmetic.
    """
    if "bmi" not in req.lower():
        return PrefetchResult()

    h_match = _HEIGHT_RE.search(req)
    w_match = _WEIGHT_RE.search(req)
    if not (h_match and w_match):
        return PrefetchResult()

    try:
        height_cm = float(h_match.group(1))
        weight_kg = float(w_match.group(1))
        bmi_args = dict(height_cm=height_cm, weight_kg=weight_kg)
        bmi_result = bmi_calc(**bmi_args)
    except Exception as e:
        logger.warning(f"[AGENT] pre-fetch bmi_calc failed: {e}")
        return PrefetchResult()

    block = (
        f"\n[BMI pre-computed: bmi_calc(height_cm={height_cm}, "
        f"weight_kg={weight_kg}) → bmi={bmi_result['bmi']}, "
        f"category={bmi_result['category']!r}. "
        "Report this exact value to the user — do NOT compute BMI yourself.]\n"
    )
    step = ReActStep(
        step=0,
        thought=f"Pre-computing BMI for height={height_cm}cm, weight={weight_kg}kg.",
        tool_name="bmi_calc",
        tool_args=bmi_args,
        observation=bmi_result,
    )
    logger.info(f"[AGENT] pre-computed bmi_calc({height_cm},{weight_kg}) = {bmi_result}")
    return PrefetchResult(block=block, steps=[step])


def prefetch_bp_category(req: str) -> PrefetchResult:
    """
    Pre-call `bp_category` when the message contains a blood-pressure reading
    (e.g. "146/92"). Small models often log the vital without classifying it;
    pre-computing ensures the category (and its clinical label) is always
    reported to the patient.
    """
    m = _BP_RE.search(req or "")
    if not m:
        return PrefetchResult()

    try:
        sys_val = int(m.group(1))
        dia_val = int(m.group(2))
        bp_args = dict(sys=sys_val, dia=dia_val)
        bp_result = bp_category(**bp_args)
    except Exception as e:
        logger.warning(f"[AGENT] pre-fetch bp_category failed: {e}")
        return PrefetchResult()

    category = bp_result.get("category", "unknown")
    block = (
        f"\n[BP classification pre-computed: bp_category(sys={sys_val}, "
        f"dia={dia_val}) → category={category!r}. "
        "Report this classification to the user — do NOT compute BP category yourself.]\n"
    )
    step = ReActStep(
        step=0,
        thought=f"Pre-computing BP category for {sys_val}/{dia_val} mmHg.",
        tool_name="bp_category",
        tool_args=bp_args,
        observation=bp_result,
    )
    logger.info(f"[AGENT] pre-computed bp_category({sys_val},{dia_val}) = {bp_result}")
    return PrefetchResult(block=block, steps=[step])


def prefetch_drug_info(req: str) -> PrefetchResult:
    """
    Pre-call `drug_info` for "what is X for?" / "what does X treat?" /
    "tell me about X" / "info on X" questions when X is a recognized drug
    name. Without this, small models often answer from training and append
    a literal `[drug_info(query="...")]` string as a fake citation instead
    of issuing a real tool call — pre-fetching gives them a real DailyMed
    URL to cite.

    Returns empty when (a) the question doesn't match a known shape, (b)
    the candidate isn't in the allowlist, (c) the tool returns no label
    URL, or (d) the tool raises.
    """
    m = _DRUG_QUESTION_RE.search(req or "")
    if not m:
        return PrefetchResult()

    # Multiple alternation branches; only one capture group is populated.
    candidate = next((g for g in m.groups() if g), None)
    if not candidate:
        return PrefetchResult()
    candidate_lc = candidate.lower()
    if candidate_lc not in _KNOWN_DRUGS:
        return PrefetchResult()

    try:
        di_args = dict(query=candidate_lc)
        di_result = drug_info(**di_args)
    except Exception as e:
        logger.warning(f"[AGENT] pre-fetch drug_info failed: {e}")
        return PrefetchResult()

    label_url = di_result.get("label_url") if isinstance(di_result, dict) else None
    if not label_url:
        # DailyMed returned no setid — no point injecting a "cite this URL"
        # instruction when there's no URL. Falls back to model judgment.
        return PrefetchResult()

    source = di_result.get("source", "DailyMed")
    block = (
        f"\n[FDA drug label already retrieved "
        f"(drug_info called for query={candidate_lc!r}).\n"
        f"REQUIRED: cite this URL when answering the user's question about "
        f"{candidate_lc}: {label_url}\n"
        f"Source: {source}.\n"
        "Do NOT call drug_info again. Do NOT write the literal string "
        "'drug_info(...)' or '[drug_info(...)]' in your reply — that is a "
        "tool-call expression, not patient-facing text. Cite the URL above "
        "directly.]\n"
    )
    step = ReActStep(
        step=0,
        thought=f"Pre-fetching FDA label for drug query: {candidate_lc!r}.",
        tool_name="drug_info",
        tool_args=di_args,
        observation=di_result,
    )
    logger.info(f"[AGENT] pre-fetched drug_info for {candidate_lc!r}: {label_url}")
    return PrefetchResult(block=block, steps=[step])


def run_prefetches(
    req: str,
    profile: PatientProfile,
    recent_history_text: str,
) -> PrefetchResult:
    """
    Run all registered pre-fetches and combine their results.

    Adding a new pre-fetch: write a `prefetch_*` function that returns a
    `PrefetchResult`, then append it to the list below.
    """
    results = [
        prefetch_condition_suggest(req, profile, recent_history_text),
        prefetch_bmi(req),
        prefetch_bp_category(req),
        prefetch_drug_info(req),
    ]
    return PrefetchResult(
        block="".join(r.block for r in results),
        steps=[s for r in results for s in r.steps],
    )
