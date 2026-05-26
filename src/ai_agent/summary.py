"""
On-demand session summary.

Takes the conversation history + the persisted patient profile and asks the
LLM to produce an adaptive markdown summary the user can save and refer to
later. The prompt explicitly tells the model to SKIP empty sections rather
than padding, so:

  - A single info lookup ("Info on ibuprofen") → one short paragraph + URL.
  - A multi-turn symptom discussion → a sectioned visit-prep style doc.
  - A long mixed conversation → grouped sections with subheadings.

Public entry points:
  - summarize_conversation(history, profile, client, model)  # explicit deps
  - summarize(history)                                       # uses project defaults
"""

from __future__ import annotations

import logging
import re
from typing import Any

from ai_agent.patient_profile import PatientProfile, load_profile

logger = logging.getLogger(__name__)


# Strip the <details>…</details> ReAct trace from assistant turns before
# feeding them to the summarizer. The trace markup is noisy and consumes
# context budget without adding summarization signal.
_TRACE_RE = re.compile(r"\n*<details>.*?</details>\s*", re.DOTALL)


SUMMARY_SYSTEM = """You produce a markdown summary of a healthcare chat \
session that the user wants to save and refer to later.

ADAPT structure to actual content:
- For a short factual exchange (one Q&A, drug-info lookup, etc.), produce a \
single short paragraph plus the cited URL(s). Do NOT add empty sections.
- For a multi-turn symptom or care-planning discussion, use sections: \
"What you asked", "What we discussed" (facts and recommendations), \
"Sources", and optionally "Things you may want to ask a clinician".
- SKIP any section that has nothing meaningful to put in it. Don't pad.

Always:
- Include every URL that appeared in the conversation, with its source name \
(e.g., MedlinePlus, DailyMed, CDC, USPSTF).
- Add a one-line note that this is informational, not a diagnosis or \
prescription.
- Be concise. Aim for what the user actually wants to keep — not a transcript.

Output GitHub-flavored markdown ONLY. No preamble like "Here is the summary"."""


def _strip_trace(text: str) -> str:
    return _TRACE_RE.sub("", text or "").rstrip()


def _clean_history(history: list[dict]) -> list[dict]:
    """Strip ReAct traces from assistant messages; tolerate odd content shapes."""
    out: list[dict] = []
    for m in history or []:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            # OpenAI content blocks: pull out text-ish parts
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


def summarize_conversation(
    history: list[dict],
    profile: PatientProfile | None,
    client: Any,
    model: str,
) -> str:
    """
    Generate a markdown summary of the conversation.

    Args:
        history: OpenAI-style message dicts ({"role": ..., "content": ...}).
        profile: PatientProfile to inject; None loads from disk.
        client: aisuite-compatible chat client.
        model: aisuite model id (e.g. "ollama:llama3.1:8b").

    Returns:
        Markdown string. Returns a friendly empty-state message if there's
        no conversation to summarize.
    """
    clean = _clean_history(history)
    if not any(m.get("content", "").strip() for m in clean):
        return (
            "# Session summary\n\n"
            "_There's no conversation to summarize yet — ask something first._"
        )

    profile = profile if profile is not None else load_profile()
    profile_line = profile.summary()

    transcript = "\n\n".join(
        f"{m['role'].upper()}: {m['content'].strip()}"
        for m in clean
        if m.get("content", "").strip()
    )

    user_msg = (
        f"Patient profile on file: {profile_line}\n\n"
        f"Conversation transcript:\n\n{transcript}\n\n"
        "Produce the markdown summary now, adapted to the conversation's "
        "actual length and content."
    )

    logger.info(f"[SUMMARY] generating ({len(transcript)} chars of transcript)")
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SUMMARY_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
        )
        md = (resp.choices[0].message.content or "").strip()
        if not md:
            md = "# Session summary\n\n_(no summary returned by the model)_"
        return md
    except Exception as e:
        logger.warning(f"[SUMMARY] generation failed: {e}")
        return f"# Session summary\n\n_Error generating summary: {e}_"


def summarize(history: list[dict]) -> str:
    """Convenience wrapper that uses the project-configured client + model."""
    from ai_agent.agent import client, DEFAULT_MODEL
    return summarize_conversation(history, load_profile(), client, DEFAULT_MODEL)
