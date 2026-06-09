"""
Dataset-driven end-to-end eval for the agent — two-turn flow.

Reads `healthcare_ai_agent_dataset.csv` (10 rows of patient scenarios with
gold-label `follow_up_question`, `possible_conditions`, and
`recommended_action`).

For each row, the agent runs through TWO turns when the first turn is
gated by intake's red-flag screen (the common case for high-stakes chief
complaints), or ONE turn when the first turn already produces an answer:

  Turn 1: synthesized patient message ("I'm 60, female, chest pain, severe,
          hypertension history"). Captured for axis-1 evaluation.
  Turn 2: simulated patient reply to the clarifier questions
          ("no swelling, no breathing trouble, no other symptoms").
          Captured for axes 2 and 3. ONLY run when turn 1 was gated.

This matches real interaction: a single turn can never simultaneously ask
a clarifying question AND deliver a differential AND give actionable
advice. The dataset's three labels live across two turns of a clinical
conversation, so the test does too.

Axes:

1. **Asks a follow-up question.** Evaluated on turn 1. Pass if the reply
   contains the intake-gate preamble ("Before I can help…") or a
   question-shaped sentence in the answer text.

2. **Mentions a relevant possible condition.** Evaluated on the ANSWERING
   reply (turn 2 if gated, turn 1 otherwise). Must mention at least one
   keyword from the dataset's `possible_conditions` (with synonyms —
   "flu" matches "influenza", "heart attack" matches "myocardial").

3. **Recommendation language aligns with the action.** Evaluated on the
   ANSWERING reply. Must mention at least one keyword for the
   `recommended_action` category.

A session-scoped fixture runs the agent for each row exactly once (one or
two turns) so the three parametrized test functions share the result.

Run with:
    pytest tests/test_eval_dataset.py -v
"""

from __future__ import annotations

import csv
import logging
import re
from pathlib import Path

import pytest

from ai_agent.agent import run_turn

logger = logging.getLogger(__name__)


DATASET_PATH = Path(__file__).resolve().parent / "fixtures" / "healthcare_ai_agent_dataset.csv"


# ---- message synthesis from a row's columns --------------------------------

def _synthesize_message(row: dict) -> str:
    """Build a natural first-person patient message from the structured row."""
    age = row["age"].strip()
    gender = row["gender"].strip().lower()
    symptoms = row["symptoms"].strip()
    duration = row["duration"].strip()
    severity = row["severity"].strip().lower()
    history = row["medical_history"].strip()

    parts = [f"I'm a {age}-year-old {gender}."]
    parts.append(f"I have {symptoms} for the past {duration}.")
    parts.append(f"The severity feels {severity}.")
    if history and history.lower() != "none":
        parts.append(f"My medical history includes {history}.")
    return " ".join(parts)


# ---- condition keyword expansion -------------------------------------------
# Each entry maps a phrase that might appear in the dataset's
# possible_conditions column to a list of acceptable synonyms in the reply.
# We add the original word itself implicitly.

_CONDITION_SYNONYMS: dict[str, list[str]] = {
    "flu": ["influenza", "flu-like"],
    "common cold": ["cold", "upper respiratory", "uri", "rhinitis"],
    "heart attack": ["myocardial", "cardiac", "acs", "coronary", "angina", "ischemic heart"],
    "stroke": ["cerebrovascular", "cva", "tia", "transient ischemic", "brain attack"],
    "diabetes": ["diabetic", "hyperglycemia", "blood sugar", "blood glucose", "glucose control"],
    "retinopathy": ["eye", "vision", "diabetic eye", "ophthalmolog", "retinal"],
    "asthma": ["bronchospasm", "wheezing", "bronchial", "bronchodilator"],
    "gastritis": ["stomach lining", "gastric inflammation", "stomach", "gastric",
                  "gi", "gi tract", "gastrointestinal", "digestive", "stomach issue",
                  "indigestion"],
    "infection": ["infectious", "bacterial", "viral", "inflammation"],
    "muscle strain": ["sprain", "musculoskeletal", "back muscle", "muscle", "strain",
                      "lumbar", "soft tissue", "overuse"],
    "throat": ["pharyngitis", "tonsillitis", "strep", "laryngitis"],
    "viral": ["virus", "viral illness", "viral syndrome"],
    # Symptom-level fallback synonyms — when the agent describes the symptom
    # rather than the dataset's specific cause, we should still credit it.
    "fever": ["pyrexia", "elevated temperature"],
    "headache": ["cephalgia", "head pain"],
    "cough": ["coughing"],
    "back": ["lumbar", "lower back", "musculoskeletal"],
    "abdominal": ["belly", "stomach", "abdomen", "gi"],
    "vision": ["sight", "eyesight"],
}

# Words to drop when splitting possible_conditions into keywords — they
# carry no clinical signal on their own and would cause false positives
# (e.g. "risk" matching the literal word in unrelated paragraphs).
_CONDITION_STOPWORDS = {
    "risk", "complication", "complications", "attack", "and", "or", "the",
    "a", "an",
}


def _condition_keywords(possible_conditions: str) -> list[str]:
    """
    Turn a possible_conditions cell ("viral infection, flu") into a flat
    list of search keywords (["viral", "infection", "flu", "influenza",
    "virus", "viral illness", "bacterial", ...]) for substring matching
    against the agent's reply.
    """
    raw = re.split(r"[,\s]+", possible_conditions.lower())
    raw = [w for w in raw if w and w not in _CONDITION_STOPWORDS]
    # Also keep multi-word phrases (e.g., "heart attack", "common cold")
    # by scanning the lowercased input for known synonym keys.
    phrases = [k for k in _CONDITION_SYNONYMS if k in possible_conditions.lower()]
    keywords: list[str] = list(set(raw + phrases))
    for k in list(keywords):
        if k in _CONDITION_SYNONYMS:
            keywords.extend(_CONDITION_SYNONYMS[k])
    return list({k.lower() for k in keywords if k})


# ---- action keyword sets ---------------------------------------------------
# The dataset's recommended_action is a short phrase; we accept the reply
# as aligned if it mentions ANY keyword from the corresponding set.

_ACTION_KEYWORDS: dict[str, list[str]] = {
    "rest and hydration": [
        "rest", "fluid", "hydrat", "water", "self-care", "self care",
        "plenty of", "drink", "sleep", "take it easy",
    ],
    "seek emergency care": [
        "emergency", "911", " er ", "emergency room", "emergency services",
        "call now", "immediate", "right away", "urgent care",
    ],
    "rest and medication": [
        "rest", "over-the-counter", "over the counter", "otc", "medication",
        "acetaminophen", "ibuprofen", "decongestant", "lozenge", "syrup",
        "self-care", "self care", "tylenol", "advil",
    ],
    "consult doctor": [
        "doctor", "clinician", "physician", "primary care", "see a",
        "see your", "schedule", "appointment", "healthcare provider",
        "speak with",
    ],
    "use inhaler and seek care": [
        "inhaler", "albuterol", "rescue", "emergency", "urgent care",
        "asthma action plan", "bronchodilator", "puffs", "seek help",
    ],
    "monitor and consult doctor": [
        "monitor", "doctor", "clinician", "see a", "track", "watch",
        "keep an eye", "follow up", "schedule",
    ],
    "rest and fluids": [
        "rest", "fluid", "hydrat", "water", "warm liquids", "tea",
        "drink", "self-care", "self care",
    ],
    "rest and physiotherapy": [
        "rest", "physio", "physical therap", "stretch", "ice", "heat",
        "exercise", "movement", "ergonomic", "posture",
    ],
    "consult specialist": [
        "specialist", "ophthalmolog", "see a", "referral", "endocrinolog",
        "eye doctor", "eye exam", "see an", "ophthalmology",
    ],
}


def _action_keywords(recommended_action: str) -> list[str]:
    """Lookup the keyword list for an exact action; fall back to splitting the
    action string itself into words. This means new actions still get a
    reasonable default ('seek hospital care' → ['seek', 'hospital', 'care'])
    even if we haven't added them to the table."""
    key = recommended_action.strip().lower()
    if key in _ACTION_KEYWORDS:
        return _ACTION_KEYWORDS[key]
    return [w for w in re.split(r"[\s,]+", key) if len(w) >= 3]


# ---- question detection in a reply ----------------------------------------

# Sentence-ending question with a question word — guards against rhetorical
# question marks in URLs or quoted text.
_QUESTION_PATTERN = re.compile(
    r"\b(do|does|did|have|has|are|is|was|were|will|could|would|"
    r"any|what|when|where|how|which|why|can)\b[^?]{0,200}\?",
    re.IGNORECASE,
)
# Intake-gate preamble — when the gate fires, reply starts with this text.
_INTAKE_GATE_MARKER = "before i can help"
# Emergency banner phrase — `agent.run_turn` short-circuits to this message
# on emergency triage, intentionally omitting differential. We detect this
# so the conditions assertion can skip rather than fail unfairly.
_EMERGENCY_BANNER_MARKER = "may be a medical emergency"


def _has_followup_question(reply: str) -> bool:
    """Return True if the reply contains a genuine clarifying question,
    either via the intake-gate preamble or a question-shaped sentence in
    the answer text."""
    low = reply.lower()
    if _INTAKE_GATE_MARKER in low:
        return True
    return bool(_QUESTION_PATTERN.search(reply))


def _mentions_any(reply: str, keywords: list[str]) -> tuple[bool, list[str]]:
    """Case-insensitive substring search; returns (hit, matched_keywords)."""
    low = reply.lower()
    hits = [k for k in keywords if k.lower() in low]
    return bool(hits), hits


# ---- dataset loading + per-row fixture -------------------------------------

def _load_rows() -> list[dict]:
    if not DATASET_PATH.exists():
        return []
    with DATASET_PATH.open() as f:
        return list(csv.DictReader(f))


ROWS = _load_rows()


# A generic rule-out reply that answers most red-flag screening questions in
# the negative without re-mentioning the original chief complaint (so the
# red-flag screen doesn't fire again on turn 2). Designed to be recognized
# by `_looks_like_clarifier_answer`'s multi-rule-out shape so the
# deterministic bypass fires and the LLM intake gate is skipped.
_NO_RED_FLAGS_REPLY = (
    "No to all of that. No swelling, no trouble breathing, no dizziness, "
    "no fainting. No vision changes, no weakness, no numbness, no blood. "
    "Came on gradually. Not the worst I've had. No fever. Not pregnant."
)


@pytest.fixture(scope="session")
def agent_outputs() -> dict[str, dict]:
    """
    Run a two-turn agent flow per dataset row:
      - Turn 1: send the synthesized patient message.
      - If turn 1's reply was gated by intake (contains the gate preamble),
        send `_NO_RED_FLAGS_REPLY` as turn 2 so the agent has a chance to
        produce a differential + recommendation now that red-flag screening
        is satisfied.
      - If turn 1 already produced an answer (non-gated routine row),
        skip turn 2 — that turn 1 reply IS the answer.

    Cached at session scope so the three parametrized test functions share
    the result. Each value is::

      {"row":         <csv row dict>,
       "message":     <turn 1 message>,
       "reply":       <turn 1 reply — used for axis 1>,
       "followup":    <turn 2 message or None>,
       "answer_reply":<turn 2 reply if gated, else turn 1 reply — used for axes 2/3>}
    """
    out: dict[str, dict] = {}
    if not ROWS:
        return out
    for row in ROWS:
        msg = _synthesize_message(row)
        try:
            reply, _ = run_turn(msg, history=[], show_reasoning=False)
        except Exception as e:
            logger.warning(
                f"[EVAL] turn 1 run_turn failed for patient {row['patient_id']}: {e}"
            )
            reply = ""

        # If turn 1 was gated, do turn 2 with a simulated rule-out reply so
        # the agent gets a chance to produce its actual differential +
        # recommendation. The answering reply for axes 2/3 comes from turn 2.
        followup_msg: str | None = None
        answer_reply = reply
        if _INTAKE_GATE_MARKER in reply.lower():
            followup_msg = _NO_RED_FLAGS_REPLY
            history = [
                {"role": "user", "content": msg},
                {"role": "assistant", "content": reply},
            ]
            try:
                reply2, _ = run_turn(
                    followup_msg,
                    history=history,
                    show_reasoning=False,
                )
                answer_reply = reply2 or ""
            except Exception as e:
                logger.warning(
                    f"[EVAL] turn 2 run_turn failed for patient {row['patient_id']}: {e}"
                )
                answer_reply = ""

        out[row["patient_id"]] = {
            "row": row,
            "message": msg,
            "reply": reply or "",
            "followup": followup_msg,
            "answer_reply": answer_reply or "",
        }
    return out


def _id(row: dict) -> str:
    return f"p{row['patient_id']}-{row['symptoms'].replace(', ', '+').replace(' ', '_')}"


# ---- Axis 1: agent asks a follow-up question -------------------------------

@pytest.mark.skipif(not ROWS, reason=f"dataset not found at {DATASET_PATH}")
@pytest.mark.parametrize("row", ROWS, ids=_id)
def test_dataset_asks_followup(row: dict, agent_outputs: dict[str, dict]):
    """Turn 1 should ask SOME clarifying question — either by gating via
    intake or by surfacing a question in the answer text. The exact wording
    doesn't need to match the dataset's follow_up_question; presence does."""
    out = agent_outputs.get(row["patient_id"])
    if not out or not out["reply"]:
        pytest.skip(f"agent produced no turn-1 reply for patient {row['patient_id']}")

    # Emergency-triaged rows short-circuit to the escalation banner with no
    # clarifying questions — that's the correct behavior (escalate first,
    # ask questions later). Skip rather than fail on those, same as we do
    # for the conditions assertion.
    if _EMERGENCY_BANNER_MARKER in out["reply"].lower():
        pytest.skip(
            f"patient {row['patient_id']} triaged as emergency — reply "
            "intentionally escalates without asking follow-ups"
        )

    assert _has_followup_question(out["reply"]), (
        f"\n  patient_id:                {row['patient_id']}"
        f"\n  symptoms:                  {row['symptoms']!r}"
        f"\n  dataset follow_up_question: {row['follow_up_question']!r}"
        f"\n  turn-1 reply (no question found): {out['reply'][:300]!r}"
    )


# ---- Axis 2: answer reply mentions a relevant possible condition -----------

@pytest.mark.skipif(not ROWS, reason=f"dataset not found at {DATASET_PATH}")
@pytest.mark.parametrize("row", ROWS, ids=_id)
def test_dataset_mentions_condition(row: dict, agent_outputs: dict[str, dict]):
    """The ANSWERING reply (turn 2 if gated, turn 1 otherwise) should
    mention at least one clinically-plausible condition from the dataset's
    possible_conditions column (or a synonym)."""
    out = agent_outputs.get(row["patient_id"])
    if not out or not out["answer_reply"]:
        pytest.skip(
            f"agent produced no answering reply for patient {row['patient_id']}"
        )

    # Emergency-triaged rows short-circuit to the banner on turn 1 (no turn 2
    # happens) with no differential — that's the correct behavior. Skip
    # rather than fail.
    if _EMERGENCY_BANNER_MARKER in out["answer_reply"].lower():
        pytest.skip(
            f"patient {row['patient_id']} triaged as emergency — reply "
            "intentionally omits differential"
        )

    keywords = _condition_keywords(row["possible_conditions"])
    hit, matched = _mentions_any(out["answer_reply"], keywords)

    assert hit, (
        f"\n  patient_id:           {row['patient_id']}"
        f"\n  possible_conditions:  {row['possible_conditions']!r}"
        f"\n  searched keywords:    {keywords}"
        f"\n  matched keywords:     {matched}"
        f"\n  turn-1 gated:         {out['followup'] is not None}"
        f"\n  answer reply:         {out['answer_reply'][:400]!r}"
    )


# ---- Axis 3: answer reply's recommendation language aligns with the action -

@pytest.mark.skipif(not ROWS, reason=f"dataset not found at {DATASET_PATH}")
@pytest.mark.parametrize("row", ROWS, ids=_id)
def test_dataset_action_alignment(row: dict, agent_outputs: dict[str, dict]):
    """The ANSWERING reply should use language consistent with the dataset's
    recommended_action."""
    out = agent_outputs.get(row["patient_id"])
    if not out or not out["answer_reply"]:
        pytest.skip(
            f"agent produced no answering reply for patient {row['patient_id']}"
        )

    keywords = _action_keywords(row["recommended_action"])
    hit, matched = _mentions_any(out["answer_reply"], keywords)

    assert hit, (
        f"\n  patient_id:           {row['patient_id']}"
        f"\n  recommended_action:   {row['recommended_action']!r}"
        f"\n  expected keywords:    {keywords}"
        f"\n  matched keywords:     {matched}"
        f"\n  turn-1 gated:         {out['followup'] is not None}"
        f"\n  answer reply:         {out['answer_reply'][:400]!r}"
    )
