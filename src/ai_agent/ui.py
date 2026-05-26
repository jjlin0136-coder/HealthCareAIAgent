"""
Gradio chat UI mounted on a FastAPI app.

Layout: a chat column on the left and a 'What I remember' profile sidebar on
the right. The profile sidebar auto-refreshes after every turn (the agent may
call `update_patient_profile` mid-conversation), and there's a 'Forget me'
button that wipes both the persisted profile AND the chat history — clearing
just the profile while the chat still mentions personal facts would leave the
agent able to recover them from history.

Public exports:
  - `app`  — FastAPI app, served by `uvicorn ai_agent.ui:app`
  - `ui`   — the Gradio Blocks object (mounted at `/`)
"""

import logging
from pathlib import Path

from fastapi import FastAPI
from gradio.routes import mount_gradio_app
import gradio as gr

from ai_agent.agent import run_turn
from ai_agent.care_plan import care_plan
from ai_agent.patient_profile import clear_profile, load_profile
from ai_agent.summary import summarize

logger = logging.getLogger(__name__)

# Where the most recent generated summary gets written so the DownloadButton
# has a real file to serve. Overwritten on every click.
_SUMMARY_FILE = Path(__file__).resolve().parent.parent.parent / "data" / "last_summary.md"
_CARE_PLAN_FILE = Path(__file__).resolve().parent.parent.parent / "data" / "last_care_plan.md"


# ---------- helpers ----------------------------------------------------------

def _normalize_history(history) -> list[dict]:
    """
    Coerce whatever shape Gradio hands us into OpenAI-style message dicts so
    run_turn() doesn't have to care. Handles both the "messages" format (new
    Gradio default) and the legacy "tuples" format.
    """
    if not history:
        return []
    msgs: list[dict] = []
    for item in history:
        if isinstance(item, dict) and "role" in item:
            msgs.append({"role": item["role"], "content": item.get("content", "")})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            u, a = item
            if u:
                msgs.append({"role": "user", "content": u})
            if a:
                msgs.append({"role": "assistant", "content": a})
    return msgs


def render_profile_markdown() -> str:
    """Render the persisted patient profile as a tidy markdown panel."""
    p = load_profile()
    if p.is_empty():
        return (
            "_No profile information stored yet._\n\n"
            "Share facts in chat (age, sex, allergies, meds, conditions, "
            "height/weight) and I'll remember them across sessions."
        )
    lines = ["**Patient profile**", ""]
    if p.age is not None:
        lines.append(f"- **Age:** {p.age}")
    if p.sex:
        lines.append(f"- **Sex:** {p.sex}")
    if p.country:
        lines.append(f"- **Country:** {p.country}")
    if p.height_cm:
        lines.append(f"- **Height:** {p.height_cm:.0f} cm")
    if p.weight_kg:
        lines.append(f"- **Weight:** {p.weight_kg:.0f} kg")
    if p.is_pregnant:
        lines.append("- **Pregnant:** yes")
    if p.is_smoker:
        lines.append("- **Smoker:** yes")
    if p.allergies:
        lines.append(f"- **Allergies:** {', '.join(p.allergies)}")
    if p.medications:
        lines.append(f"- **Medications:** {', '.join(p.medications)}")
    if p.conditions:
        lines.append(f"- **Conditions:** {', '.join(p.conditions)}")
    if p.vitals:
        # Show only the most recent reading per kind so the sidebar stays
        # readable. Full history is on disk and accessible via tooling.
        latest: dict[str, dict] = {}
        for v in reversed(p.vitals):
            kind = v.get("kind")
            if kind and kind not in latest:
                latest[kind] = v
        lines.append("- **Latest vitals:**")
        for kind, v in latest.items():
            label = kind.replace("_", " ")
            val = v.get("value", "")
            unit = v.get("unit", "")
            ts = (v.get("timestamp") or "")[:10]  # date only in sidebar
            tail = f" _(on {ts})_" if ts else ""
            lines.append(f"  - {label}: {val} {unit}{tail}".rstrip())
    return "\n".join(lines)


# ---------- Gradio event handlers --------------------------------------------

def respond(
    message: str, history: list, show_reasoning: bool
) -> tuple[list, str, str, str, "gr.Accordion"]:
    """
    Run one chat turn. Returns five things, in this order:
      1. updated chatbot history (clean reply only — NO trace text appended),
      2. cleared input box,
      3. refreshed profile panel (the agent may have updated the profile via
         the update_patient_profile tool),
      4. the latest turn's ReAct trace markdown (or "" when none),
      5. a gr.Accordion update controlling the trace-panel visibility.

    The trace is intentionally NOT concatenated into the assistant message:
    persisting it into history would feed `<details>…How I reasoned…</details>`
    blocks back to the model on the next turn, and small models then mimic
    that pattern in their final answer — producing duplicate trace sections.
    Keeping the trace in its own panel solves that AND removes per-turn trace
    accumulation in the chat scrollback.

    `show_reasoning` is bound to the UI checkbox: when False (default), the
    trace string returned from run_turn is empty, so the trace panel stays
    hidden. When True, the panel becomes visible with the latest turn's trace.
    """
    if not message or not message.strip():
        return (
            history or [],
            "",
            render_profile_markdown(),
            "",
            gr.Accordion(visible=False),
        )
    msgs = _normalize_history(history)
    logger.info(
        f"[CHAT] history_msgs={len(msgs)} show_reasoning={show_reasoning} "
        f"user_msg={message[:80]!r}"
    )
    reply, trace_text = run_turn(
        message, history=msgs, show_reasoning=bool(show_reasoning)
    )
    reply = reply or ""
    trace_text = trace_text or ""
    new_history = (history or []) + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply},
    ]
    # Show the panel only when there's actually a trace to display AND the
    # user has asked for it. Otherwise keep it hidden so it doesn't take up
    # vertical real estate.
    trace_visible = bool(show_reasoning) and bool(trace_text.strip())
    return (
        new_history,
        "",
        render_profile_markdown(),
        trace_text,
        gr.Accordion(open=trace_visible, visible=trace_visible),
    )


def clear_profile_and_chat() -> tuple[str, list, str, "gr.Accordion"]:
    """
    Wipe the persisted profile AND the chat history. The chat history is its
    own form of memory — without clearing both, the agent will still remember
    you from earlier turns even after the profile file is deleted. Also
    clears the trace panel since it refers to a turn that no longer exists.
    """
    clear_profile()
    logger.info("[CHAT] profile + chat cleared by user")
    return render_profile_markdown(), [], "", gr.Accordion(visible=False)


def do_summarize(history: list) -> tuple:
    """
    Generate an adaptive markdown summary of the current conversation, save
    it to disk so the DownloadButton has a path, and reveal the summary panel.
    Returns: (markdown_text, accordion_update, downloadbutton_update).
    """
    msgs = _normalize_history(history)
    md = summarize(msgs) or ""
    _SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    _SUMMARY_FILE.write_text(md)
    logger.info(f"[SUMMARY] wrote {_SUMMARY_FILE} ({len(md)} chars)")
    return (
        md,
        gr.Accordion(open=True, visible=True),
        gr.DownloadButton(value=str(_SUMMARY_FILE), visible=True),
    )


def do_care_plan(history: list) -> tuple:
    """
    Generate a forward-looking care plan from the current conversation +
    persisted profile, save it to disk, and reveal the care-plan panel.
    Returns: (markdown_text, accordion_update, downloadbutton_update).
    """
    msgs = _normalize_history(history)
    md = care_plan(msgs) or ""
    _CARE_PLAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    _CARE_PLAN_FILE.write_text(md)
    logger.info(f"[CARE_PLAN] wrote {_CARE_PLAN_FILE} ({len(md)} chars)")
    return (
        md,
        gr.Accordion(open=True, visible=True),
        gr.DownloadButton(value=str(_CARE_PLAN_FILE), visible=True),
    )


# ---------- UI ---------------------------------------------------------------

with gr.Blocks(title="MedReason", theme=gr.themes.Soft()) as ui:
    gr.Markdown("# 🩺 MedReason - Your AI health agent")
    gr.Markdown(
        "_Informational only — not a substitute for professional medical advice. "
        "Call emergency services for severe or worsening symptoms._"
    )

    with gr.Row():
        # --- Chat column ---
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                height=520,
            )
            with gr.Row():
                msg_box = gr.Textbox(
                    placeholder="Ask about symptoms, medications, BMI, screenings…",
                    show_label=False,
                    scale=8,
                    autofocus=True,
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)
            with gr.Row():
                show_reasoning_chk = gr.Checkbox(
                    label="Show reasoning trace",
                    value=False,
                    info=(
                        "Reveal the ReAct trace for the most recent turn in "
                        "the panel below the chat."
                    ),
                )
            with gr.Row():
                summarize_btn = gr.Button("📝 Generate summary")
                care_plan_btn = gr.Button("🗓 Generate care plan")

            # Collapsible panel that displays the LATEST turn's ReAct trace.
            # Visibility is controlled by `respond()` based on the
            # "Show reasoning trace" checkbox + whether the turn actually
            # produced a trace. The trace lives here (not concatenated into
            # the assistant message) so the model never sees its own past
            # traces as conversational context — small models would otherwise
            # mimic those `<details>…How I reasoned…</details>` blocks in
            # their next final answer, producing duplicate trace sections.
            with gr.Accordion(
                "🧠 Reasoning trace (last turn)", open=False, visible=False
            ) as trace_panel:
                trace_md = gr.Markdown(value="")

            # Collapsible panel that appears once a summary has been generated.
            with gr.Accordion("Session summary", open=False, visible=False) as summary_panel:
                summary_md = gr.Markdown(value="")
                download_btn = gr.DownloadButton(
                    "💾 Download .md",
                    value=None,
                    visible=False,
                )

            # Care-plan panel — separate from summary so the user can have both
            # open at once and download each independently.
            with gr.Accordion("Care plan", open=False, visible=False) as care_plan_panel:
                care_plan_md = gr.Markdown(value="")
                care_plan_download = gr.DownloadButton(
                    "💾 Download care plan .md",
                    value=None,
                    visible=False,
                )

        # --- Profile sidebar ---
        with gr.Column(scale=1, min_width=260):
            gr.Markdown("### 📋 What I remember")
            profile_md = gr.Markdown(value=render_profile_markdown())
            clear_profile_btn = gr.Button("🗑 Forget me", variant="stop")

    # --- Wire events ---
    # `respond` returns: (chat history, cleared input, profile md, trace md,
    # trace-accordion visibility update). The trace outputs must be present
    # on every chat event so the panel updates / hides correctly each turn.
    send_btn.click(
        respond,
        inputs=[msg_box, chatbot, show_reasoning_chk],
        outputs=[chatbot, msg_box, profile_md, trace_md, trace_panel],
    )
    msg_box.submit(
        respond,
        inputs=[msg_box, chatbot, show_reasoning_chk],
        outputs=[chatbot, msg_box, profile_md, trace_md, trace_panel],
    )
    clear_profile_btn.click(
        clear_profile_and_chat,
        outputs=[profile_md, chatbot, trace_md, trace_panel],
    )
    summarize_btn.click(
        do_summarize,
        inputs=[chatbot],
        outputs=[summary_md, summary_panel, download_btn],
    )
    care_plan_btn.click(
        do_care_plan,
        inputs=[chatbot],
        outputs=[care_plan_md, care_plan_panel, care_plan_download],
    )


app = FastAPI(title="MedReason")
app = mount_gradio_app(app, ui, path="/")  # served at http://127.0.0.1:8000/
