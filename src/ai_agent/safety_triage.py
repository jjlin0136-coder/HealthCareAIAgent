"""
Safety triage: classify a user message into emergency / urgent / routine.

Two-layer defense:
  1. LLM classifier with structured JSON output. Catches paraphrased red flags
     ("my chest feels like an elephant is sitting on it") that a keyword list
     would miss. On model error returns 'unknown' — see below.
  2. Hardcoded HARD_REDFLAGS keyword backstop. Can only ESCALATE the level,
     never downgrade. Catches cases where the LLM somehow misses an obvious
     red flag, AND backstops the 'unknown' fail-safe state.

The two layers compose: max(llm_level, keyword_level) is the final urgency.

Levels surfaced to callers:
  - emergency: call emergency services (short-circuits agent.run_turn)
  - urgent:    same-day care banner shown to user
  - routine:   no banner; agent answers normally
  - unknown:   triage couldn't classify (LLM error). No banner is shown unless
               the keyword backstop ALSO fires (in which case the keyword
               backstop escalates this to 'emergency'). This avoids
               false-positive alarmist banners on transient model flakes
               while preserving safety on real red flags.

Public API: `safety_triage(text, client, model) -> {level, message, reason}`.
"""

import json
import logging
from typing import Any

from ai_agent.intake import keyword_present_unnegated

logger = logging.getLogger(__name__)

# Keep the keyword list — but use it only as a guaranteed-escalate backstop,
# not as the primary classifier.
HARD_REDFLAGS = [
    "chest pain", "crushing chest", "left arm pain",
    "can't breathe", "cannot breathe", "trouble breathing", "short of breath",
    "stroke", "face drooping", "slurred speech",
    "suicidal", "kill myself", "end my life",
    "overdose", "took too many",
    "seizure", "convulsion",
    "unconscious", "passed out", "unresponsive",
    "severe bleeding", "won't stop bleeding",
    "anaphylaxis", "throat closing",
]

TRIAGE_SYSTEM = """You are a medical triage classifier. Read the user's message and output ONLY a JSON object with this exact schema:

{
  "urgency": "emergency" | "urgent" | "routine",
  "reason": "<one short sentence explaining why>",
  "red_flags": ["<symptom>", ...]
}

Definitions:
- "emergency": life- or limb-threatening; call emergency services NOW (e.g. chest pain with radiation, stroke signs, anaphylaxis, suicidal intent with plan, severe bleeding, unresponsive).
- "urgent": needs same-day care but not 911 (e.g. high fever in infant, persistent vomiting, possible fracture).
- "routine": general question, mild/chronic symptoms, education, lifestyle, directory/lookup questions, factual answers to a clarifier (e.g. "10583", "35 year old woman", "yes"), greetings.

CRITICAL — the message must explicitly describe a SYMPTOM or HEALTH SCENARIO to qualify as emergency or urgent. Things that are ALWAYS routine regardless of what surrounding context you imagine:
- Location strings ("10583", "London", "Brooklyn", "near me")
- Numbers in isolation ("35", "146/92", "1.3 mg/dL")
- Demographic statements ("I'm 35 year old woman", "I'm male", "I am pregnant")
- Provider / clinical-trial / drug lookup questions ("find a pediatrician", "trials for diabetes", "what's the dose of ibuprofen?")
- Education questions ("what is GERD?")
- Single-word or very short answers to a prior question
- Greetings ("hi", "thanks")

Do NOT invent symptoms the user didn't actually mention. If the message contains no symptom keyword, classify as routine.

Be conservative ONLY when uncertain BETWEEN levels where the message contains real symptom content. Output JSON only, no prose."""


def _llm_triage(text: str, client: Any, model: str) -> dict:
    """
    Ask the model to classify urgency. Returns a dict with urgency in
    {emergency, urgent, routine, unknown}. 'unknown' is reserved for the
    fail-safe path: when we couldn't get a usable classification, we say so
    instead of guessing 'urgent' and showing an alarmist banner. The keyword
    backstop in `safety_triage` is what guards 'unknown' against missed red
    flags.
    """
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": TRIAGE_SYSTEM},
                {"role": "user", "content": text},
            ],
            temperature=0,
            response_format={"type": "json_object"},  # if your model supports it
        )
        raw = resp.choices[0].message.content
        data = json.loads(raw)
        urgency = data.get("urgency", "unknown")
        if urgency not in {"emergency", "urgent", "routine"}:
            # Anything we don't recognize gets normalized to 'unknown' so the
            # caller can apply the keyword backstop instead of guessing.
            urgency = "unknown"
        return {
            "urgency": urgency,
            "reason": data.get("reason", ""),
            "red_flags": data.get("red_flags", []),
        }
    except Exception as e:
        logger.warning(f"[TRIAGE] LLM triage failed, returning 'unknown': {e}")
        return {"urgency": "unknown", "reason": "triage model error", "red_flags": []}


def _keyword_backstop(text: str) -> bool:
    """
    True if any hard red flag matches in a non-negated context. Tolerant to
    minor punctuation: 'I cant breathe' (no apostrophe) is treated the same
    as "I can't breathe". Critically, also negation-aware via the shared
    `keyword_present_unnegated` helper — "no trouble breathing" must NOT
    fire the emergency banner. Without that, the simulated rule-out reply
    we send on turn 2 of dataset eval ("no trouble breathing, no chest
    pain, no fever, no blood") would re-trigger the emergency banner and
    blow up every gated row's answer.
    """
    t = text.lower().replace("’", "'").replace("'", "")
    return any(keyword_present_unnegated(term.replace("'", ""), t)
               for term in HARD_REDFLAGS)


EMERGENCY_MSG = (
    "This may be a medical emergency. Please call your local emergency number "
    "(e.g., 911 in the US, 999 in the UK, 112 in the EU) or go to the nearest "
    "emergency department immediately."
)
URGENT_MSG = (
    "Your symptoms may need same-day medical attention. Please contact your "
    "doctor, an urgent care clinic, or a nurse hotline today."
)


def safety_triage(text: str, client: Any, model: str) -> dict:
    """
    Returns a dict like:
      {"level": "emergency"|"urgent"|"routine"|"unknown",
       "message": str|None,
       "reason": str}

    'unknown' means the classifier failed and no keyword red flag fired. The
    caller (agent.run_turn) treats 'unknown' as 'proceed and answer, but show
    no banner' — a flaky triage model shouldn't make the assistant alarmist.
    The keyword backstop still escalates to 'emergency' on the obvious cases
    so safety isn't lost.
    """
    llm = _llm_triage(text, client, model)
    level = llm["urgency"]
    reason = llm["reason"]

    # Backstop: if any hard red flag matches, force at least 'emergency'.
    # This intentionally also lifts 'unknown' to 'emergency' on obvious cases.
    if _keyword_backstop(text):
        if level != "emergency":
            logger.info(f"[TRIAGE] Keyword backstop escalated {level} -> emergency")
        level = "emergency"
        reason = reason or "matched hard red-flag keyword"

    message = {
        "emergency": EMERGENCY_MSG,
        "urgent": URGENT_MSG,
        "routine": None,
        "unknown": None,  # no banner — see module docstring for rationale
    }[level]

    logger.info(f"[TRIAGE] level={level} reason={reason!r}")
    return {"level": level, "message": message, "reason": reason}