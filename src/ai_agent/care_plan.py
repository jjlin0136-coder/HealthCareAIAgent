"""
Care-plan generation.

The session summary (`summary.py`) gives a backward-looking recap of what the
patient asked and what we discussed. A care plan is forward-looking: based on
the conversation and the persisted profile, produce a structured doc the
patient can hand to their clinician — questions to ask, what to monitor,
when to escalate, and next concrete steps.

Public entry points:
  - generate_care_plan(history, profile, client, model)  # explicit deps
  - care_plan(history)                                   # uses project defaults
"""

from __future__ import annotations

import logging
import re
from typing import Any

from ai_agent.patient_profile import PatientProfile, load_profile

logger = logging.getLogger(__name__)


# Strip ReAct trace markup from assistant turns before feeding the model —
# the trace is noisy and doesn't help the planner reason about substance.
_TRACE_RE = re.compile(r"\n*<details>.*?</details>\s*", re.DOTALL)


CARE_PLAN_SYSTEM = """You produce a forward-looking CARE PLAN in GitHub-flavored \
markdown that a patient can bring to their next clinical appointment.

A care plan is different from a session recap: it's actionable, organized \
around what the patient should DO next, not what was already discussed.

REQUIRED structure — always use these section headings, in this order. If a \
section legitimately has nothing to add, write a single line under the heading \
saying "(nothing specific from this conversation)" rather than dropping it:

## Why this plan
One short paragraph: the patient's main concern and the relevant context \
from their profile (age, sex, conditions, meds, recent vitals).

## Questions to ask your clinician
Bulleted list of the highest-yield specific questions, phrased the way the \
patient could read them aloud. Tie each to a concrete reason ("Ask because \
your BP has trended above 135/85 over the last few readings.").

## What to monitor
Bulleted list of vitals / symptoms / measurements the patient should track \
between now and their next visit. Be specific about frequency and what \
counts as a meaningful change.

## When to seek care sooner
Bulleted list of red-flag symptoms or threshold values that warrant urgent \
care or 911 (not a generic disclaimer — specific to this patient's situation).

## Suggested next steps
Numbered list of 3-6 concrete actions, ordered by priority. Include things \
like screenings the patient is due for, medications to discuss, lifestyle \
changes with evidence behind them, and follow-up appointments to book.

## Sources
Every URL that came up in the conversation, with its source name (MedlinePlus, \
DailyMed, CDC, USPSTF, etc.). If none, write "(none cited in this conversation)".

ALWAYS:
- Stay grounded in what the conversation and profile actually contain. Do not \
invent symptoms, diagnoses, or measurements that weren't discussed.
- Use patient-friendly language. Avoid jargon unless you immediately explain it.
- Do not diagnose or prescribe. Frame recommendations as discussion items \
with their clinician.
- End with a one-line note: "This is informational, not a diagnosis or \
prescription. Confirm everything with your clinician."

Output markdown only — no preamble like "Here's the care plan"."""


def _strip_trace(text: str) -> str:
    return _TRACE_RE.sub("", text or "").rstrip()


def _clean_history(history: list[dict]) -> list[dict]:
    """Strip trace markup, tolerate odd content shapes."""
    out: list[dict] = []
    for m in history or []:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
            content = "\n".join(parts)
        elif not isinstance(content, str):
            content = str(content) if content is not None else ""
        out.append({"role": role, "content": _strip_trace(content)})
    return out


def _vitals_block(profile: PatientProfile) -> str:
    """Compact rendering of recent vitals for the planner's context."""
    if not profile.vitals:
        return "(none on file)"
    lines = []
    # Show up to 10 most recent readings; older entries last.
    for v in profile.vitals[-10:]:
        kind = v.get("kind", "?")
        val = v.get("value", "?")
        unit = v.get("unit", "")
        ts = (v.get("timestamp") or "")[:10]
        lines.append(f"- {kind}: {val} {unit} ({ts})".rstrip())
    return "\n".join(lines)


def generate_care_plan(
    history: list[dict],
    profile: PatientProfile | None,
    client: Any,
    model: str,
) -> str:
    """
    Generate a markdown care plan from the conversation history and profile.

    Args:
        history: OpenAI-style message dicts.
        profile: PatientProfile to inject; None loads from disk.
        client: aisuite-compatible chat client.
        model: aisuite model id (e.g. "ollama:qwen2.5:7b-instruct").

    Returns:
        Markdown string. Returns a friendly empty-state message if there's
        no conversation to plan around.
    """
    clean = _clean_history(history)
    if not any((m.get("content") or "").strip() for m in clean):
        return (
            "# Care plan\n\n"
            "_There's no conversation to build a care plan from yet — "
            "ask something first._"
        )

    profile = profile if profile is not None else load_profile()
    profile_line = profile.summary()
    vitals_block = _vitals_block(profile)

    transcript = "\n\n".join(
        f"{m['role'].upper()}: {m['content'].strip()}"
        for m in clean
        if (m.get("content") or "").strip()
    )

    user_msg = (
        f"Patient profile on file: {profile_line}\n\n"
        f"Recent vitals:\n{vitals_block}\n\n"
        f"Conversation transcript:\n\n{transcript}\n\n"
        "Produce the care plan now in the required structure. Stay grounded "
        "in what the conversation and profile actually contain — do not "
        "invent symptoms, vitals, or diagnoses."
    )

    logger.info(f"[CARE_PLAN] generating ({len(transcript)} chars of transcript)")
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": CARE_PLAN_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
        )
        md = (resp.choices[0].message.content or "").strip()
        if not md:
            md = "# Care plan\n\n_(no care plan returned by the model)_"
        return md
    except Exception as e:
        logger.warning(f"[CARE_PLAN] generation failed: {e}")
        return f"# Care plan\n\n_Error generating care plan: {e}_"


def care_plan(history: list[dict]) -> str:
    """Convenience wrapper that uses the project-configured client + model."""
    from ai_agent.agent import client, DEFAULT_MODEL
    return generate_care_plan(history, load_profile(), client, DEFAULT_MODEL)
