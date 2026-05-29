"""
Intake gate: decides whether the conversation has enough context to safely
answer the user's current message, or whether we need to ask follow-up
questions first (analogous to clinical intake / history-taking).

Stateless tools (and LLMs) often answer underspecified questions by guessing.
For a healthcare assistant that's dangerous — "I have abdominal pain" doesn't
deserve a confident answer until we know onset, severity, and red flags.

The classifier sees the conversation history AND the persisted patient profile,
so it doesn't re-ask facts already known. When it decides the question isn't
yet answerable, it returns up to 3 clarifying questions for the agent to ask.

Public API:
    intake_check(text, client, model, history=None, profile_summary=None) -> dict
"""

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


# ---------- deterministic shortcut: replies to clarifier questions ----------
# When the prior assistant turn asked clarifying questions ("Before I can help,
# I need a bit more information: - what is your age?") and the current user
# message looks like a short factual answer, we shouldn't pay another LLM
# round-trip to decide whether to gate. The intake LLM is supposed to handle
# this via its system prompt, but a deterministic rule is faster, free, and
# can't regress when the model is swapped.
#
# Heuristic: if the prior assistant turn contains the clarifier preamble OR
# ends with a question mark, AND the current user message is short and looks
# like a typical clarifier answer (a number, a ZIP, sex, yes/no, single demo
# statement), force answerable=true.

_CLARIFIER_MARKERS = (
    "before i can help",
    "i need a bit more information",
    "could you tell me",
    "what is your age",
    "what is your sex",
    "what zip",
    "what location",
)

# Patterns that strongly indicate a clarifier-answer-shaped message.
_ZIP_RE = re.compile(r"\b\d{5}(?:-\d{4})?\b")
_AGE_RE = re.compile(r"\b(?:i(?:'m| am)?\s*)?\d{1,3}\s*(?:years?\s*old|y(?:rs?|o)\b|$)", re.IGNORECASE)
_BARE_NUMBER_RE = re.compile(r"^\s*\d{1,3}\s*$")
_SEX_RE = re.compile(r"\b(male|female|man|woman|boy|girl|nonbinary|non-binary)\b", re.IGNORECASE)

# Three independent patterns for the demographic-self-sufficiency check.
# We use any-of these to extract an age number:
#   - Prefix:  "I'm 62", "I am 62", "I'm a 35"
#   - Suffix:  "35 years old", "62 yo", "50 yrs"
#   - Label:   "age 35", "age: 62"
_AGE_PREFIX_RE = re.compile(r"\bI(?:'m|\s+am)\s+(?:a\s+)?(\d{1,3})\b", re.IGNORECASE)
_AGE_SUFFIX_RE = re.compile(r"\b(\d{1,3})\s*(?:years?\s*old|y(?:rs?|o)\b)", re.IGNORECASE)
_AGE_LABEL_RE = re.compile(r"\bage\s*[:=]?\s*(\d{1,3})\b", re.IGNORECASE)


def _extract_age_from_message(text: str) -> int | None:
    """Return a plausible age (1-120) found in text, or None."""
    for r in (_AGE_PREFIX_RE, _AGE_SUFFIX_RE, _AGE_LABEL_RE):
        m = r.search(text or "")
        if m:
            try:
                n = int(m.group(1))
                if 1 <= n <= 120:
                    return n
            except (TypeError, ValueError):
                pass
    return None


# Map sex-word variants to the two canonical values stored on the profile.
_SEX_WORD_MAP = {
    "male": "male", "man": "male", "boy": "male",
    "female": "female", "woman": "female", "girl": "female",
}


def _extract_sex_from_message(text: str) -> str | None:
    """Return 'male' or 'female' if a sex/gender word is present, else None."""
    m = _SEX_RE.search(text or "")
    if not m:
        return None
    return _SEX_WORD_MAP.get(m.group(1).lower())


# Height (cm) and weight (kg) — metric only. Imperial conversion is deliberately
# out of scope here; the existing BMI pre-fetch in prefetch.py is metric-only
# too, so the two stay symmetric. Range guards reject obvious junk matches
# (e.g. "5kg of rice" still parses but the value falls within range and we
# accept it — same trade-off as the age regex, which would accept "I have 35
# unread emails" as age 35).
_HEIGHT_CM_RE = re.compile(r"\b(\d{2,3}(?:\.\d+)?)\s*cm\b", re.IGNORECASE)
_WEIGHT_KG_RE = re.compile(r"\b(\d{1,3}(?:\.\d+)?)\s*kg\b", re.IGNORECASE)


def _extract_height_from_message(text: str) -> float | None:
    """Return a plausible height in cm (30-250) found in text, or None."""
    m = _HEIGHT_CM_RE.search(text or "")
    if not m:
        return None
    try:
        v = float(m.group(1))
    except (TypeError, ValueError):
        return None
    return v if 30.0 <= v <= 250.0 else None


def _extract_weight_from_message(text: str) -> float | None:
    """Return a plausible weight in kg (1-500) found in text, or None."""
    m = _WEIGHT_KG_RE.search(text or "")
    if not m:
        return None
    try:
        v = float(m.group(1))
    except (TypeError, ValueError):
        return None
    return v if 1.0 <= v <= 500.0 else None


# ---------- slot extraction for symptom clarifiers --------------------------
# When the intake LLM gates a symptom complaint, it generates clarifying
# questions in a stereotyped template ("how long?", "severity?", "associated
# symptoms?"). Small models regenerate these even when the slot is already
# answered in the user's message. The detectors below let us drop redundant
# questions before showing them to the user.

# Duration: e.g. "for a week", "2 days", "since yesterday", "for the past 3 weeks",
# "started 6 hours ago". We're permissive — we just need a signal that duration
# was mentioned, not a parsed timedelta.
_DURATION_RE = re.compile(
    r"\b(?:"
    # "for a week", "for 3 days", "for the past 2 months"
    r"for\s+(?:a|an|the\s+past|the\s+last|about|around|over)?\s*\d*\s*"
    r"(?:hour|day|week|month|year)s?"
    r"|"
    # bare "3 days", "6 hours ago", "two weeks now"
    r"\d+\s*(?:hour|day|week|month|year)s?\s*(?:ago|now)?"
    r"|"
    # "been a week", "been 3 days" (continuation phrasings)
    r"been\s+(?:a|an|\d+)\s+(?:hour|day|week|month|year)s?"
    r"|"
    # "the past 2 weeks", "the last 3 days"
    r"the\s+(?:past|last)\s+\d+\s+(?:hour|day|week|month|year)s?"
    r"|"
    # "since yesterday", "since this morning"
    r"since\s+(?:yesterday|last\s+\w+|this\s+morning)"
    r"|"
    # "started 6 hours ago"
    r"(?:started|began)\s+\d+\s*(?:hour|day|week|month|year)s?\s*ago"
    r")\b",
    re.IGNORECASE,
)

# Severity: "scale of 7", "7/10", "severity 6", "mild", "moderate", "severe",
# explicit severity numbers.
_SEVERITY_NUMERIC_RE = re.compile(
    r"\b(?:severity|scale|pain\s+level)\s*(?:of|:|=)?\s*\d{1,2}(?:\s*/\s*10)?\b"
    r"|\b\d{1,2}\s*/\s*10\b",
    re.IGNORECASE,
)
_SEVERITY_WORD_RE = re.compile(
    r"\b(mild|moderate|severe|excruciating|intense|sharp|dull|barely\s+noticeable)\b",
    re.IGNORECASE,
)

# Phrases that explicitly rule out associated symptoms or red flags.
_RULE_OUT_RE = re.compile(
    r"\bno\s+(?:other\s+symptoms|associated|fever|nausea|vomiting|"
    r"shortness\s+of\s+breath|chest\s+pain|blood|rash|trouble)\b"
    r"|\bwithout\s+(?:other\s+symptoms|fever|nausea)\b",
    re.IGNORECASE,
)


def _has_duration(text: str) -> bool:
    return bool(_DURATION_RE.search(text or ""))


def _has_severity(text: str) -> bool:
    return bool(_SEVERITY_NUMERIC_RE.search(text or "")
                or _SEVERITY_WORD_RE.search(text or ""))


def _has_rule_outs(text: str) -> bool:
    return bool(_RULE_OUT_RE.search(text or ""))


def _question_asks_for(q: str, slot: str) -> bool:
    """
    Heuristic: does the clarifying question text 'q' ask for the named slot?
    Slots: 'duration', 'severity', 'associated'.
    """
    q = (q or "").lower()
    if slot == "duration":
        return any(s in q for s in (
            "how long", "duration", "when did", "when it started", "how many days",
            "started", "begin",
        ))
    if slot == "severity":
        return any(s in q for s in (
            "severity", "how severe", "how bad", "scale of", "0-10", "0 to 10",
            "pain level", "rate the pain",
        ))
    if slot == "associated":
        return any(s in q for s in (
            "other symptoms", "associated", "any fever", "any nausea",
            "any pain elsewhere", "any blood",
        ))
    return False


def _filter_redundant_questions(questions: list[str], text: str) -> list[str]:
    """
    Drop clarifying questions that ask for slots already filled in `text`.
    If the user wrote 'dry cough for a week' and the LLM proposed 'how long
    has the cough lasted?', we strip that one out — the user already answered.
    """
    out: list[str] = []
    drop_duration = _has_duration(text)
    drop_severity = _has_severity(text)
    drop_associated = _has_rule_outs(text)
    for q in questions:
        if drop_duration and _question_asks_for(q, "duration"):
            logger.info(f"[INTAKE] dropping redundant duration question: {q!r}")
            continue
        if drop_severity and _question_asks_for(q, "severity"):
            logger.info(f"[INTAKE] dropping redundant severity question: {q!r}")
            continue
        if drop_associated and _question_asks_for(q, "associated"):
            logger.info(f"[INTAKE] dropping redundant associated-symptoms question: {q!r}")
            continue
        out.append(q)
    return out


# ---------- red-flag screening (fourth intake category) ---------------------
# For high-stakes chief complaints, we ask red-flag screening questions even
# when the message already contains duration / severity / demographics. The
# point is to surface time-sensitive risks (anaphylaxis, SAH, stroke, ACS,
# acute abdomen) before answering. A keyword in the message triggers a fixed
# set of questions; redundant questions whose answer is already in the
# message are filtered out using simple substring rule-outs.
#
# Each entry maps a chief-complaint keyword to a list of
# (question, [rule_out_substrings]) tuples. A rule_out hit on any of the
# substrings means the user has already addressed that red flag — we skip
# the question.

REDFLAG_SCREENS: dict[str, list[tuple[str, list[str]]]] = {
    "hives": [
        ("Any swelling of the face, lips, or tongue?",
         ["no swelling", "no facial swelling", "without swelling", "no lip", "no tongue"]),
        ("Any trouble breathing, throat tightness, or wheezing?",
         ["no trouble breathing", "breathing is fine", "no wheezing", "no throat"]),
        ("Any dizziness, fainting, or vomiting?",
         ["no dizziness", "no fainting", "no vomiting", "not dizzy"]),
    ],
    "rash": [
        ("Any swelling of the face, lips, or tongue?",
         ["no swelling", "no facial swelling"]),
        ("Is the rash spreading rapidly or covering a large area?",
         ["not spreading", "small area", "localized"]),
        ("Any fever along with the rash?",
         ["no fever", "without fever", "afebrile"]),
    ],
    "headache": [
        ("Did the headache come on suddenly (within a minute)?",
         ["gradual", "slow onset", "came on slowly"]),
        ("Is this the worst headache of your life or different from your usual?",
         ["usual headache", "same as before", "my normal", "typical"]),
        ("Any vision changes, weakness, numbness, or trouble speaking?",
         ["no vision", "no weakness", "no numbness", "no speech", "vision is fine"]),
    ],
    "chest pain": [
        ("Does the discomfort radiate to your arm, jaw, or back?",
         ["no radiation", "doesn't radiate", "stays in"]),
        ("Any sweating, nausea, or shortness of breath with it?",
         ["no sweating", "no nausea", "no shortness", "breathing is fine"]),
        ("Did it come on with exertion or at rest?",
         ["with exertion", "while resting", "at rest"]),
    ],
    "chest pressure": [
        ("Does the pressure radiate to your arm, jaw, or back?",
         ["no radiation", "doesn't radiate"]),
        ("Any sweating, nausea, or shortness of breath with it?",
         ["no sweating", "no nausea", "no shortness"]),
    ],
    "chest tightness": [
        ("Any shortness of breath or sweating with it?",
         ["no shortness", "no sweating"]),
        ("Does it radiate to your arm, jaw, or back?",
         ["no radiation", "doesn't radiate"]),
    ],
    "breathing difficulty": [
        ("Are you able to speak in full sentences?",
         ["full sentences", "speak normally"]),
        ("Any blue lips or fingertips, chest pain, or confusion?",
         ["no blue", "no chest pain", "not confused"]),
        ("How does your rescue inhaler respond (if you use one)?",
         ["inhaler helped", "inhaler not helping", "no inhaler"]),
    ],
    "shortness of breath": [
        ("Any chest pain, blue lips, or confusion?",
         ["no chest pain", "no blue", "not confused"]),
        ("Did it start suddenly?",
         ["gradual", "slow onset"]),
    ],
    "abdominal pain": [
        ("Did the pain come on suddenly and severely?",
         ["gradual", "mild onset", "came on slowly"]),
        ("Any blood in stool or vomit, or vomiting that won't stop?",
         ["no blood", "no vomiting"]),
        ("Any fever, or for those who could be pregnant: any chance of pregnancy?",
         ["no fever", "not pregnant", "afebrile"]),
    ],
    "dizziness": [
        ("Any weakness, numbness on one side, slurred speech, or trouble seeing?",
         ["no weakness", "no numbness", "no speech", "vision is fine"]),
        ("Did you faint or lose consciousness?",
         ["didn't faint", "no fainting", "did not lose"]),
        ("Any chest pain or palpitations with the dizziness?",
         ["no chest pain", "no palpitation"]),
    ],
    "blurred vision": [
        ("Did it come on suddenly?",
         ["gradual", "slowly", "over weeks"]),
        ("Any flashes of light, floaters, or curtain-like loss of vision?",
         ["no flashes", "no floaters", "no curtain"]),
        ("Any one-sided weakness, numbness, or trouble speaking?",
         ["no weakness", "no numbness", "no speech"]),
    ],
}


_NEGATION_TOKENS = {
    "no", "not", "without", "don't", "doesn't", "didn't", "haven't",
    "hasn't", "isn't", "aren't", "wasn't", "weren't", "never",
}
# Tokens that, if they appear between the negation and the keyword, cancel
# the negation — "no fever but I have chest pain" should still trigger.
_NEGATION_CANCELLERS = {"but", "however", "actually", "though", "yet"}


def keyword_present_unnegated(keyword: str, lowered_text: str) -> bool:
    """
    True if `keyword` appears in `lowered_text` at least once WITHOUT being
    in scope of a negation. Walks all occurrences so we catch cases like
    "no fever but I have chest pain" (second mention isn't negated).

    Negation scope is approximated as: a negation token within the 5 words
    immediately preceding the keyword, with no cancelling token ("but",
    "however") intervening between the negation and the keyword.

    Examples handled correctly:
      "I have chest pain"                              → True
      "I have no chest pain"                           → False
      "I don't have any chest pain"                    → False
      "no fever but I have chest pain"                 → True
      "no shortness of breath but I have chest pain"   → True (chest pain ungatewd)
    """
    start = 0
    while True:
        idx = lowered_text.find(keyword, start)
        if idx < 0:
            return False
        # Tokenize the preceding 60 chars and inspect the last few tokens.
        pre_text = lowered_text[max(0, idx - 60):idx]
        # Simple tokenization on non-word chars + apostrophes preserved.
        tokens = [t for t in re.split(r"[^a-z']+", pre_text) if t]
        recent = tokens[-5:]  # last 5 words before the keyword
        # Negation must appear AND no canceller after it.
        negated = False
        for j, tok in enumerate(recent):
            if tok in _NEGATION_TOKENS:
                # Check if a canceller appears between this negation and the
                # keyword position.
                if not any(t in _NEGATION_CANCELLERS for t in recent[j + 1:]):
                    negated = True
                    break
        if not negated:
            return True
        start = idx + len(keyword)


def redflag_screen(message: str) -> list[str]:
    """
    Return red-flag screening questions for any high-stakes chief complaint
    detected in the user's message, with questions whose answer is already
    in the message filtered out. Capped at 3 across all matched complaints —
    we prioritize highest-yield safety over completeness.

    Returns an empty list when no chief-complaint keyword matches or when
    every applicable red-flag question is already addressed.

    Text match is case-insensitive substring with negation awareness: a
    keyword immediately preceded by 'no ', 'not ', 'without ', etc. doesn't
    trigger the screen (e.g., 'no shortness of breath' is a rule-OUT, not a
    chief complaint). We DON'T require the message to be first-person —
    'my son has hives' matches just like 'I have hives,' because the
    red-flag screen is about the symptom, not the speaker.
    """
    if not message:
        return []
    low = message.lower()
    out: list[str] = []
    for keyword, questions in REDFLAG_SCREENS.items():
        if not keyword_present_unnegated(keyword, low):
            continue
        for question, rule_out_patterns in questions:
            if any(p in low for p in rule_out_patterns):
                continue
            if question not in out:
                out.append(question)
            if len(out) >= 3:
                return out
    return out


# ---------- symptom-shaped message detection --------------------------------
# Used by agent.run_turn to decide whether to pre-call condition_suggest and
# inject MedlinePlus matches into the user-context block. Errs toward
# recognizing symptoms rather than missing them.

_SYMPTOM_WORDS = (
    # Pain
    "pain", "ache", "aching", "sore", "soreness", "cramp", "cramps", "cramping",
    "hurts", "hurt", "burning", "stinging", "throbbing", "tender",
    # Head / neuro
    "headache", "migraine", "dizziness", "dizzy", "vertigo", "lightheaded",
    "numbness", "tingling", "weakness", "fainted", "passed out",
    # GI
    "nausea", "nauseous", "vomiting", "vomit", "diarrhea", "constipation",
    "bloating", "indigestion", "heartburn", "reflux",
    # Resp
    "cough", "coughing", "wheeze", "wheezing", "shortness of breath",
    "trouble breathing", "stuffy nose", "runny nose", "congestion",
    # Skin
    "rash", "itching", "itchy", "hives", "swelling", "swollen", "bruise",
    # Constitutional
    "fever", "chills", "fatigue", "tired", "exhausted", "sweating",
    "weight loss", "weight gain",
    # Other
    "bleeding", "discharge", "lump", "blurry vision", "ringing in ears",
    "insomnia", "anxiety", "depression",
)

_COMPLAINT_PHRASES = (
    "i have", "i've had", "i have had", "i'm having", "i am having",
    "i feel", "i'm feeling", "i am feeling", "i've been", "i have been",
    "i'm experiencing", "i am experiencing",
    "i woke up with", "i started", "i've started", "started having",
    "symptoms include", "symptoms are", "my symptoms",
    # Clarifier-reply shapes — when answering "how long?", users describe
    # the symptom implicitly: "it's been a week", "for 3 days".
    "it's been", "it has been", "for a", "for the past",
)

_DIAGNOSIS_QUESTIONS = (
    "what could it be", "what could this be", "what might it be",
    "should i be worried", "should i see a doctor", "is this serious",
    "what's wrong", "what is wrong",
)


def looks_like_symptom_message(text: str, recent_history_text: str = "") -> bool:
    """
    True iff the message describes a symptom complaint or is a clarifier
    reply continuing one. We accept either:
      - The current message contains a symptom word AND a complaint phrase
        OR a diagnosis question (high-confidence symptom complaint).
      - The current message is short and looks like clarifier-answer shape
        (duration / severity / rule-outs) AND the immediately-prior assistant
        turn was a clarifier about symptoms (continuation of an open symptom
        thread).
    """
    t = (text or "").lower()
    if not t:
        return False

    has_symptom = any(w in t for w in _SYMPTOM_WORDS)
    has_complaint = any(p in t for p in _COMPLAINT_PHRASES)
    has_diag_q = any(q in t for q in _DIAGNOSIS_QUESTIONS)
    if has_symptom and (has_complaint or has_diag_q):
        return True

    # Clarifier-reply continuation: the current message looks like
    # duration/severity/rule-out data and the recent history mentions a
    # symptom. We don't want bare numbers ("35") to trip this.
    recent = (recent_history_text or "").lower()
    history_has_symptom = any(w in recent for w in _SYMPTOM_WORDS)
    answer_shape = _has_duration(t) or _has_severity(t) or _has_rule_outs(t)
    return history_has_symptom and answer_shape


def extract_chief_complaint(text: str) -> str | None:
    """
    Pull a likely chief-complaint string from the message — the first symptom
    word found that is NOT immediately preceded by a negation marker.
    Returns None if every symptom-word occurrence is negated (e.g., a
    rule-out reply like "no dizziness, no chest pain, no fever") or no
    symptom word appears at all.

    Negation-awareness matters because the condition_suggest pre-fetch
    falls back to `recent_history_text` when this returns None. On turn 2
    of a gated conversation (the user replying "no swelling, no
    dizziness, no fever" to red-flag screening), we WANT to fall back so
    pre-fetch uses the original chief complaint from history rather than
    picking a negated symptom out of the rule-out reply.
    """
    t = (text or "").lower()
    for w in _SYMPTOM_WORDS:
        if keyword_present_unnegated(w, t):
            return w
    return None


def extract_demographics_from_message(text: str) -> dict:
    """
    Return a dict with deterministically-extracted profile facts found in the
    message: age, sex, height_cm, weight_kg. Only includes keys that were
    actually detected — sparse, so callers can pass it straight to
    apply_updates() without worrying about overwriting other fields with None.

    The name is historical ("demographics") — height/weight are body metrics,
    not demographics, but they're extracted here for the same reason age/sex
    are: to give `run_turn` a single deterministic call that backstops the
    model-side `update_patient_profile` rule for facts small models tend to
    skip persisting.
    """
    out: dict = {}
    age = _extract_age_from_message(text)
    if age is not None:
        out["age"] = age
    sex = _extract_sex_from_message(text)
    if sex is not None:
        out["sex"] = sex
    height_cm = _extract_height_from_message(text)
    if height_cm is not None:
        out["height_cm"] = height_cm
    weight_kg = _extract_weight_from_message(text)
    if weight_kg is not None:
        out["weight_kg"] = weight_kg
    return out
_YES_NO_RE = re.compile(r"^\s*(yes|no|y|n|yeah|nope|yep|nah)[.!\s]*$", re.IGNORECASE)
_BP_RE = re.compile(r"\b\d{2,3}\s*/\s*\d{2,3}\b")  # e.g. "146/92"


def _last_assistant_msg(history: list | None) -> str:
    """Return the text content of the most recent assistant turn, or ''."""
    if not history:
        return ""
    for m in reversed(history):
        if str(m.get("role", "")).lower() == "assistant":
            return _coerce_to_text(m.get("content")).strip()
    return ""


def _prior_was_clarifier(history: list | None) -> bool:
    """True iff the most recent assistant message looks like a clarifier."""
    last = _last_assistant_msg(history).lower()
    if not last:
        return False
    if any(marker in last for marker in _CLARIFIER_MARKERS):
        return True
    # Fallback: ends with a question (last non-trailing-whitespace char is '?').
    return last.rstrip().endswith("?")


def _message_has_zip(text: str) -> bool:
    """True iff the message contains a 5-digit ZIP (optionally ZIP+4)."""
    return bool(_ZIP_RE.search(text or ""))


def _message_is_self_sufficient(text: str) -> bool:
    """
    True iff the message itself supplies the demographic info that the
    intake gate typically asks for. Specifically: an explicit age phrase
    AND a sex/gender word in the same message.

    Triggered by things like:
      - 'I'm a 35 year old woman, what screenings should I get?'
      - 'I am 62, male — what vaccines do I need?'
      - '35 yo female asking about preventive care'

    NOT triggered by a bare 'I'm 35' (no sex) or 'I'm a woman' (no age),
    which legitimately may still need follow-up depending on the question.
    """
    if not text:
        return False
    has_age = _extract_age_from_message(text) is not None
    has_sex = bool(_SEX_RE.search(text))
    return has_age and has_sex


def _looks_like_clarifier_answer(text: str) -> bool:
    """
    True iff the message looks like a reply to a clarifier question:
    a ZIP, an age phrase, a bare small number, a sex statement, yes/no, a BP
    reading, a short demographic line, OR a multi-rule-out reply (typical
    response to red-flag screening: "no swelling, no breathing trouble, no
    dizziness"). We accept longer messages for the rule-out shape because
    answering 3 red-flag questions naturally produces multi-clause text.
    """
    stripped = text.strip()
    if not stripped:
        return False
    # Multi-rule-out: 2+ "no X" phrases. Typical follow-up to a red-flag
    # screen. We allow up to 250 chars here (vs. 120 for other shapes)
    # because three rule-outs strung together legitimately run long.
    no_count = len(re.findall(r"\bno\b", stripped, re.IGNORECASE))
    if no_count >= 2 and len(stripped) <= 250:
        return True
    if len(stripped) > 120:
        return False
    if _YES_NO_RE.match(stripped):
        return True
    if _BARE_NUMBER_RE.match(stripped):
        return True
    if _ZIP_RE.search(stripped):
        return True
    if _BP_RE.search(stripped):
        return True
    if _SEX_RE.search(stripped) and len(stripped.split()) <= 8:
        return True
    if _AGE_RE.search(stripped) and len(stripped.split()) <= 8:
        return True
    # Short demographic line like "35 year old woman" or "I'm 35 female"
    if len(stripped.split()) <= 6 and (
        _SEX_RE.search(stripped) or any(c.isdigit() for c in stripped)
    ):
        return True
    return False


INTAKE_SYSTEM = """You decide whether a healthcare conversation has enough context for the assistant to answer the user's CURRENT message safely and usefully.

You will see: (1) the persisted PATIENT PROFILE (facts already on file), (2) the recent CONVERSATION, and (3) the CURRENT user message. Consider all three.

Output ONLY a JSON object:
{
  "answerable": true | false,
  "missing": ["<what's missing>", ...],
  "questions": ["<question to ask user>", ...]
}

DEFAULT to answerable=true. Only gate (answerable=false) when the next step genuinely cannot proceed without specific info. Everything else is answerable.

Mark answerable=TRUE for:
- Pure education questions ("What is prediabetes?", "Side effects of ibuprofen?")
- Tool-input questions with numbers present ("BMI for 170cm 72kg?", "BP 146/92, what category?")
- Questions where personal context is in the message OR the patient profile (age, sex, allergies, meds, conditions, height/weight)
- FACT-SHARING messages with NO explicit question ("I'm 25 female allergic to penicillin", "I take sertraline 50mg", "I'm a smoker") — the agent will acknowledge and update the profile; no clarification needed
- Symptom questions where the user provides chief complaint AND at least 2 of: duration, severity, age/sex, associated symptoms (including explicit negatives like "no fever")
- Follow-up messages answering prior clarifying questions — NEVER loop and re-ask
- Personalized lookup questions (screenings, vaccines) WHERE the patient profile or current message already contains the required age AND sex
- Provider/clinical-trial lookups (npi_search, clinical_trials_search) WHERE the message contains a ZIP code, city, or condition keyword — these tools need a location or topic, NOT the user's age/sex/profile

Mark answerable=FALSE for:
- A fresh symptom complaint with NO duration AND NO severity AND NO red-flag rule-outs, AND the patient profile also lacks the relevant context. Example: "I have abdominal pain." with no prior context.
- Personalized recommendation questions (screenings, vaccines, eGFR estimation) where the user's AGE or SEX is missing from BOTH the message and the patient profile. The agent cannot meaningfully recommend without these — ask for them up front rather than letting the answering path stumble.
- Provider lookups with NO location at all ("Find me a cardiologist" with no ZIP / city / region in the message and no country in the profile) — ask for the location.

CRITICAL: When answerable=false, the questions list MUST be non-empty. If you cannot articulate at least one specific question to ask, set answerable=true instead. NEVER ask for facts already in the patient profile. Ask AT MOST 3 questions, highest-yield for safety, one fact per question.

Examples:
USER: "I have abdominal pain."
-> {"answerable": false, "missing": ["duration","severity","associated symptoms"], "questions": ["How long has the pain been there?", "On a 0-10 scale, how severe?", "Any vomiting, fever, or blood in stool?"]}

USER: "I've had a mild dry cough for a week, no fever, 25-year-old female. What could it be?"
-> {"answerable": true, "missing": [], "questions": []}

USER: "I'm 25 years old, female, allergic to penicillin."
-> {"answerable": true, "missing": [], "questions": []}

USER: "What is GERD?"
-> {"answerable": true, "missing": [], "questions": []}

USER: "My BMI if I'm 170cm 72kg?"
-> {"answerable": true, "missing": [], "questions": []}

USER: "What screenings should I get?"   (profile: empty)
-> {"answerable": false, "missing": ["age","sex"], "questions": ["What is your age?", "What is your sex (male or female)?"]}

USER: "What screenings should I get?"   (profile: age 50; female)
-> {"answerable": true, "missing": [], "questions": []}

USER: "I'm a 35 year old woman, what screenings should I get?"   (profile: empty)
-> {"answerable": true, "missing": [], "questions": []}
NOTE: the SAME message carries age (35) and sex (woman/female). The fact that they appear in the same message — not the profile — is fine. Do NOT ask for facts already stated in the current user message.

USER: "I am 62, male — what vaccines do I need?"   (profile: empty)
-> {"answerable": true, "missing": [], "questions": []}

USER: "I'm 35 year old woman."   (previous assistant turn asked for age and sex)
-> {"answerable": true, "missing": [], "questions": []}

USER: "Provide a list of pediatricians near 10583"
-> {"answerable": true, "missing": [], "questions": []}
NOTE: 10583 is a 5-digit ZIP code. A 5-digit number in a provider-lookup question is a location and counts as 'has a location'. Do NOT ask "What ZIP code?" when the user already gave you one.

USER: "Find me a cardiologist."   (no ZIP, no city)
-> {"answerable": false, "missing": ["location"], "questions": ["What ZIP code or city should I search near?"]}

USER: "Are there clinical trials for type 2 diabetes?"
-> {"answerable": true, "missing": [], "questions": []}

Output JSON only, no prose."""


def _coerce_to_text(content: Any) -> str:
    """
    Message `content` can be a plain string, None, a list of OpenAI-style
    content blocks (e.g., [{"type":"text","text":"..."}]), or a list of
    Gradio multimodal items. Flatten to a single string we can render.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    parts.append(str(item["content"]))
                elif "path" in item:
                    parts.append(f"[file: {item['path']}]")
        return "\n".join(parts)
    return str(content)


def _format_history_for_check(history: list, current: str) -> str:
    """Render recent conversation so the classifier can reason about context."""
    lines = []
    # Keep only the last ~6 turns (12 messages) so the classifier stays cheap.
    for m in (history or [])[-12:]:
        role = str(m.get("role", "user")).upper()
        content = _coerce_to_text(m.get("content")).strip()
        if len(content) > 600:
            content = content[:600] + "…"
        lines.append(f"{role}: {content}")
    lines.append(f"USER (CURRENT MESSAGE): {current}")
    return "\n".join(lines)


def _apply_redflag_override(result: dict, text: str) -> dict:
    """
    After any path produces an intake result, see if the message hits a
    high-stakes chief complaint that warrants red-flag screening. If so,
    prepend the screening questions and force answerable=False — even when
    the LLM (or a deterministic bypass) said the message was answerable.
    The point is to surface time-sensitive risks before the answering path
    runs, regardless of whether basic context is present.

    A no-op when redflag_screen returns no questions.
    """
    rf = redflag_screen(text)
    if not rf:
        return result
    # Combine red-flag questions with any LLM-generated questions, but red
    # flags come first and the total is capped at 3.
    combined = list(rf)
    for q in result.get("questions", []):
        if q not in combined:
            combined.append(q)
        if len(combined) >= 3:
            break
    logger.info(f"[INTAKE] red-flag screen fired with {len(rf)} questions; "
                f"overriding answerable=false")
    return {
        "answerable": False,
        "missing": list(set(result.get("missing", []) + ["red_flag_screen"])),
        "questions": combined[:3],
    }


def intake_check(
    text: str,
    client: Any,
    model: str,
    history: list | None = None,
    profile_summary: str | None = None,
) -> dict:
    """
    Decide whether the conversation has enough info to answer the current user
    message. History and profile_summary are optional — passing them lets the
    classifier see whether we've already asked clarifying questions OR already
    know the missing facts from the persistent patient profile.

    Returns a dict with keys: answerable (bool), missing (list[str]),
    questions (list[str], capped at 3).
    """
    # ---- deterministic shortcut: replies to clarifier questions ----------
    # If the prior assistant turn asked clarifying questions and this message
    # looks like a typical clarifier answer, skip the LLM call and force
    # answerable=true. Saves a round-trip and prevents the "ask again loop"
    # failure mode when the small triage model second-guesses itself.
    # Red-flag screening is intentionally skipped here — if the user is
    # answering a clarifier, they're already past the gate; re-firing it
    # would loop.
    if _prior_was_clarifier(history) and _looks_like_clarifier_answer(text):
        logger.info("[INTAKE] deterministic bypass: clarifier-answer shape")
        return {"answerable": True, "missing": [], "questions": []}

    # ---- deterministic shortcut: message is self-sufficient --------------
    # When the user packs both age AND sex into the same message ("I'm a 35
    # year old woman, what screenings should I get?"), the intake gate
    # should never ask for those facts back. Small triage models sometimes
    # miss this — the deterministic guard prevents the embarrassing
    # "you-just-told-me-but-I-asked-again" failure mode.
    if _message_is_self_sufficient(text):
        logger.info("[INTAKE] deterministic bypass: message carries age + sex")
        return _apply_redflag_override(
            {"answerable": True, "missing": [], "questions": []}, text)

    # ---- deterministic shortcut: ZIP-in-message --------------------------
    # The intake LLM occasionally fails to spot a 5-digit ZIP and asks the
    # user for one anyway ("Provide a list of pediatricians near 10583" →
    # gate asks "what ZIP?"). A 5-digit number in a healthcare query is
    # almost always a ZIP; if it's present, the gate has no business asking
    # for a location.
    if _message_has_zip(text):
        logger.info("[INTAKE] deterministic bypass: message contains a ZIP code")
        return _apply_redflag_override(
            {"answerable": True, "missing": [], "questions": []}, text)

    convo = _format_history_for_check(history or [], text)
    profile_block = (profile_summary or "(no profile information stored yet)").strip()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": INTAKE_SYSTEM},
                {"role": "user", "content":
                    f"PATIENT PROFILE (already on file):\n{profile_block}\n\n"
                    f"Conversation so far:\n\n{convo}\n\n"
                    "Considering the CURRENT user message in the context of the "
                    "conversation AND the patient profile, is there now enough "
                    "information to answer safely? Do not request facts already "
                    "in the profile. Output JSON."},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content)
        questions = data.get("questions", [])[:3]  # cap at 3

        # Strip out questions whose slot is already filled in the user's
        # message. If filtering empties the list and the model said
        # answerable=false, that's contradictory — the user already gave us
        # enough; flip to answerable=true rather than asking nothing.
        filtered = _filter_redundant_questions(questions, text)
        answerable = bool(data.get("answerable", True))
        if not answerable and not filtered and questions:
            logger.info("[INTAKE] all clarifying questions redundant; flipping "
                        "answerable=true")
            answerable = True

        result = {
            "answerable": answerable,
            "missing": data.get("missing", []),
            "questions": filtered,
        }
        # Final pass: even if the LLM said answerable=true, a high-stakes
        # chief complaint forces red-flag screening to fire. This is the
        # fourth intake category.
        result = _apply_redflag_override(result, text)
        logger.info(f"[INTAKE] answerable={result['answerable']} "
                    f"questions={result['questions']}")
        return result
    except Exception as e:
        logger.warning(f"[INTAKE] failed, defaulting to answerable: {e}")
        return _apply_redflag_override(
            {"answerable": True, "missing": [], "questions": []}, text)
