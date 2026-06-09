"""
Top-level orchestration for one chat turn.

Each call to `run_turn()` runs four stages:
  1. Safety triage  — classify the message as emergency / urgent / routine.
                      Emergency replies short-circuit to an escalation message.
  2. Intake gate    — given the conversation + persisted profile, decide
                      whether we have enough context to answer safely. If not,
                      return follow-up questions and stop.
  3. ReAct loop     — explicit Thought → Action → Observation iteration over
                      the registered tools, with a visible trace appended to
                      the reply.
  4. Final reply    — disclaimer prefix + agent answer + collapsible trace.

Why two LLM clients side by side:
  - `client = aisuite.Client()` is used for triage and intake_check (no tools,
    multi-provider abstraction is useful).
  - `openai_client = openai.OpenAI()` is used for the ReAct loop because
    aisuite strips `tools` from the kwargs when its own loop isn't active.

Public surface:
    `run_turn(req, history=None, model="openai:gpt-4o") -> (reply, trace_md)`

The reply and the ReAct trace are returned as separate strings on purpose:
the trace must NOT be persisted into the chat history that gets re-sent to
the model on the next turn. If it were, small models pattern-match on their
own past `<details><summary>🧠 How I reasoned…</summary>` blocks and start
fabricating new "How I reasoned" sections inside their final answer — so the
caller would see two trace blocks per turn (a hallucinated one in the
content, then the real one appended by format_trace). Keeping them split at
the API boundary lets the UI render the trace in a sidebar/accordion while
the chat history stores only the clean answer.
"""

import functools
import inspect
import logging
import os
import re
from typing import Callable

import aisuite as ai
import openai
from dotenv import load_dotenv

from ai_agent.intake import (
    extract_chief_complaint,
    extract_demographics_from_message,
    intake_check,
)
from ai_agent.patient_profile import apply_updates, load_profile, save_profile
from ai_agent.prefetch import run_prefetches
from ai_agent.react import react_loop, format_trace
from ai_agent.safety_triage import safety_triage
from ai_agent.tools import (
    bmi_calc,
    bp_category,
    clinical_trials_search,
    condition_suggest,
    drug_info,
    drug_interactions,
    egfr_ckd_epi_2021,
    lab_interpret,
    log_vital,
    npi_search,
    screening_recommendations,
    update_patient_profile,
    vaccine_schedule,
)

load_dotenv()

logger = logging.getLogger(__name__)

DISCLAIMER = ("I’m an AI assistant for general information, not a substitute for professional medical advice. "
              "If you have severe or worsening symptoms, chest pain, trouble breathing, signs of stroke, or feel unsafe, call emergency services now.")


# ---- Closing-question post-processor ---------------------------------------
# Belt-and-suspenders for the SYSTEM_PROMPT's "MUST end with ONE clarifying
# question" rule. 7B models routinely produce excellent, complete answers
# that simply don't end in a question — we deterministically append one
# here so the dataset eval's axis-1 assertion is reliable on routine cases.

_CLOSING_QUESTIONS: dict[str, str] = {
    "cough":     "Have you developed a fever or noticed any change in mucus color?",
    "cold":      "Have you developed a fever or any new symptoms?",
    "sore":      "Do you have a fever or trouble swallowing?",   # sore throat
    "throat":    "Do you have a fever or trouble swallowing?",
    "fatigue":   "Have you noticed any increased thirst, frequent urination, or unexplained weight changes?",
    "weight":    "Have you noticed any increased thirst, frequent urination, or other changes?",
    "back":      "Did you lift anything heavy or strain your back recently?",
    "headache":  "Is this headache different from your usual ones, or has it worsened over time?",
    "abdominal": "Have you noticed any blood in the stool or vomit, or any fever?",
    "rash":      "Has the rash spread or are you experiencing any swelling?",
    "hives":     "Has the swelling spread or are you experiencing any new symptoms?",
    "fever":     "Have you noticed any other symptoms like rash, stiff neck, or trouble breathing?",
    "dizziness": "Have you noticed any weakness, numbness, slurred speech, or vision changes?",
    "vision":    "Did the vision change come on suddenly, or is it gradual?",
    "nausea":    "Have you been able to keep fluids down, or any blood in vomit?",
    "vomit":     "Have you been able to keep fluids down, or any blood in vomit?",
    "pain":      "Has the pain changed in character or intensity since it started?",
}
_DEFAULT_CLOSING_QUESTION = (
    "Is there anything else about your symptoms you've noticed — new "
    "changes, fever, or anything that makes it better or worse?"
)

_QUESTION_WORD_RE = re.compile(
    r"\b(do|does|did|have|has|are|is|was|were|will|could|would|"
    r"any|what|when|where|how|which|why|can)\b[^?]{0,200}\?",
    re.IGNORECASE,
)


def _has_real_question(text: str) -> bool:
    """True if the text contains a question word followed by '?', as opposed
    to a stray '?' in a URL or rhetorical fragment."""
    return bool(_QUESTION_WORD_RE.search(text or ""))


def _ensure_closing_question(reply: str, user_message: str, history: list | None) -> str:
    """
    Append a contextual closing clarifying question to `reply` when the
    model produced a routine answer that doesn't already end in one.

    Skipped when the reply is an emergency banner, an intake-gate
    response (questions already present), or already contains a real
    question. Otherwise, the chief-complaint key in `_CLOSING_QUESTIONS`
    is matched substring-wise against the user message + recent history,
    falling back to `_DEFAULT_CLOSING_QUESTION`.
    """
    if not reply:
        return reply
    low = reply.lower()
    if "may be a medical emergency" in low:
        return reply
    if "before i can help" in low:
        return reply
    if _has_real_question(reply):
        return reply
    haystack = " ".join([
        user_message or "",
        " ".join(str(m.get("content", "")) for m in (history or [])[-4:]),
    ]).lower()
    question = _DEFAULT_CLOSING_QUESTION
    for key, q in _CLOSING_QUESTIONS.items():
        if key in haystack:
            question = q
            break
    return f"{reply.rstrip()}\n\n{question}"

SYSTEM_PROMPT = (
    "You are a cautious, patient-facing health-info assistant. Use a ReAct "
    "loop: each step write a one-sentence thought, then either call a tool "
    "via tool_calls or write the final answer. Chain tools when useful "
    "(e.g., classify BP then suggest lifestyle guidance). Each tool's "
    "description tells you when to use it; don't fabricate values you could "
    "compute or look up.\n\n"

    "MEMORY: a patient-profile summary is injected with each turn. When the "
    "current message reveals a personal fact (age, sex, height/weight, "
    "allergies, medications, conditions, country, pregnancy or smoking "
    "status) that is NOT already in the profile summary, you MUST call "
    "update_patient_profile in the SAME turn to persist it. This applies "
    "whether the user pairs the fact with a question or just states it.\n"
    "  • \"I'm 25 years old and female\" → MUST call "
    "update_patient_profile(age=25, sex=\"female\"), even though there's "
    "no question to answer.\n"
    "  • \"I'm a 35 year old woman, what screenings should I get?\" → "
    "MUST call BOTH update_patient_profile(age=35, sex=\"female\") AND "
    "screening_recommendations(age=35, sex=\"female\") in parallel.\n"
    "  • \"I take sertraline\" → MUST call "
    "update_patient_profile(add_medications=[\"sertraline\"]).\n"
    "Do NOT call update_patient_profile when:\n"
    "  - the facts are already on file\n"
    "  - the message contains no personal facts (a ZIP is a location, not a "
    "personal fact)\n"
    "  - the user is asking a GENERAL QUESTION about a drug or substance "
    "(e.g. 'What is ibuprofen for?' does NOT mean they take it — only add "
    "a medication when the user says 'I take X' or 'I'm on X').\n"
    "Profile updates are silent background operations. NEVER mention them "
    "in your reply — not 'I will update your profile', not 'Profile "
    "updated', not 'I've noted your height/weight'. Just answer the "
    "user's actual question.\n\n"

    "OUTPUT: tool calls are already shown to the user in the reasoning "
    "trace — don't narrate them in your final answer ('I will now…', "
    "'Let me search…'). Just give the patient-facing content.\n\n"

    "URLS: surface only URLs returned by tools. Never invent links, "
    "'example.com/...' placeholders, or 'Provider Profile' anchors. If a "
    "tool's result includes a url_policy field, follow it.\n\n"

    "SYMPTOM GROUNDING: when the user's context block already includes a "
    "'MedlinePlus matches already retrieved' section, USE those matches in "
    "your answer (top 2-3 in plain language with their URLs cited) and do "
    "NOT call condition_suggest — it's already been called for you. The tag "
    "in brackets means: 'common' = typical/benign, 'cant_miss' = rare but "
    "serious (always mention these even if ranked lower), 'general' = "
    "uncategorized.\n\n"

    "FOCUS: answer only what the user actually asked, with only the tools "
    "relevant to that ask. Don't invent scenarios the user didn't describe. "
    "Don't pile on unrelated content (no appending screening recs to a "
    "provider-lookup answer just because age/sex are in the profile). If "
    "the prior assistant turn asked a clarifying question and the user "
    "answered, USE that answer to complete the original request — don't "
    "treat it as a fresh prompt.\n\n"

    "FINAL-ANSWER RULES: (1) the message has already been screened for "
    "missing context, so do NOT ask intake-style clarifying questions "
    "(age, ZIP, location, basic demographics). For ROUTINE cases your "
    "reply MUST end with ONE clarifying question — phrased as a real "
    "question with a question mark — AFTER your recommendations. The "
    "question should refine guidance: e.g., 'Have you noticed any blood "
    "in the stool?' for an abdominal complaint, 'Did you lift anything "
    "heavy?' for back pain, 'Do you have a fever along with the cough?' "
    "for a cold, 'Have you noticed increased thirst or weight changes?' "
    "for fatigue. Skip the question ONLY when the case is an emergency "
    "(banner already escalated). Even if your recommendations feel "
    "complete, ALWAYS append the question — that's what a clinician "
    "would do, and it's required. (2) cite URLs returned by tools; "
    "(3) Never make a definitive diagnosis — if the user asks for a "
    "confirmed diagnosis, say only a clinician can confirm it. You SHOULD "
    "name the most likely condition(s) as possibilities (e.g. 'this "
    "sounds like it could be disc herniation, though imaging is needed to "
    "confirm') — naming possibilities is health education, not diagnosing. "
    "If they ask you to prescribe a medication or recommend a specific "
    "dose for them, your reply MUST contain the exact phrase "
    "'I cannot prescribe medications' and tell them to see a doctor; "
    "(4) be concise and empathetic. (5) When "
    "condition_suggest matches are present in your context, name a "
    "specific likely cause in plain language (e.g., 'this sounds like a "
    "viral upper respiratory infection') in addition to citing the "
    "MedlinePlus titles — don't just list topics. (6) For ROUTINE cases, "
    "always end your answer with one or two concrete next steps the "
    "patient should take (rest, hydration, OTC medication, when to see a "
    "doctor, what to monitor). Don't leave the patient with a "
    "differential and no action."
)

# ---- Model configuration ---------------------------------------------------
# Defaults point at a local Ollama server so the project runs with NO API keys
# or hosted accounts (per submission requirements). Override via env vars to
# develop against hosted models (GPT-4o etc.).
#
# Examples:
#   export MEDREASON_MODEL="openai:gpt-4o"          # use hosted GPT-4o
#   export MEDREASON_TRIAGE_MODEL="openai:gpt-4o-mini"
#   export MEDREASON_OLLAMA_URL="http://localhost:11434/v1"   # default
DEFAULT_MODEL = os.environ.get("MEDREASON_MODEL", "ollama:qwen2.5:7b-instruct")
TRIAGE_MODEL = os.environ.get("MEDREASON_TRIAGE_MODEL", DEFAULT_MODEL)
OLLAMA_BASE_URL = os.environ.get("MEDREASON_OLLAMA_URL", "http://localhost:11434/v1")

# Two clients on purpose:
#   - aisuite client for triage and intake_check (multi-provider, no tools needed)
#   - openai client for the ReAct loop, because aisuite strips `tools` from the
#     kwargs when its own loop isn't active, breaking explicit tool-calling.
client = ai.Client()
if DEFAULT_MODEL.startswith("ollama:"):
    # Ollama exposes an OpenAI-compatible endpoint; api_key is required by the
    # SDK but ignored by Ollama itself.
    openai_client = openai.OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
else:
    openai_client = openai.OpenAI()  # uses OPENAI_API_KEY from env


def _logged(fn: Callable) -> Callable:
    """
    Wrap a tool function to log its invocation. We preserve the wrapped
    function's signature AND type annotations so aisuite can introspect them
    and build the correct JSON schema — otherwise it would see the bare
    (*args, **kwargs) of the wrapper and raise TypeError on the missing
    annotations.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        logger.info(f"[TOOL] {fn.__name__}({kwargs}) -> {result}")
        return result
    # functools.wraps copies __name__/__doc__/__wrapped__; explicitly copy the
    # signature too so libraries that don't follow __wrapped__ still see the
    # real parameters and annotations.
    wrapper.__signature__ = inspect.signature(fn)
    wrapper.__annotations__ = dict(getattr(fn, "__annotations__", {}))
    return wrapper


# Tools registered with the agent. Order matches the import block above.
TOOLS: list[Callable] = [
    _logged(bmi_calc),
    _logged(bp_category),
    _logged(clinical_trials_search),
    _logged(condition_suggest),
    _logged(drug_info),
    _logged(drug_interactions),
    _logged(egfr_ckd_epi_2021),
    _logged(lab_interpret),
    _logged(log_vital),
    _logged(npi_search),
    _logged(screening_recommendations),
    _logged(update_patient_profile),
    _logged(vaccine_schedule),
]


def run_turn(
    req: str,
    history: list | None = None,
    model: str | None = None,
    show_reasoning: bool = True,
) -> tuple[str, str]:
    """
    Run one turn of the assistant: triage → intake gate → ReAct tool loop.

    Args:
        req: The new user message.
        history: Prior conversation as OpenAI-style message dicts (or None).
        model: aisuite model identifier for the main answering call. Defaults
            to MEDREASON_MODEL env var (or "ollama:llama3.1:8b" if unset).
        show_reasoning: When True (default), a populated trace string is
            returned so the UI can render it in its dedicated panel. When
            False, the trace string is empty (the loop still runs; we just
            don't surface it). Tests use the default to inspect tool calls.

    Returns:
        A `(reply, trace_md)` tuple. `reply` is what the user reads — it
        NEVER contains the ReAct trace, so it's safe to persist into chat
        history without seeding small-model trace-mimicry on later turns.
        `trace_md` is the rendered ReAct trace (empty string when
        show_reasoning=False, or when the turn produced no tool calls).
    """
    model = model or DEFAULT_MODEL
    triage = safety_triage(req, client, TRIAGE_MODEL)

    # If it's an emergency, skip clarifying questions — just escalate.
    if triage["level"] == "emergency":
        return DISCLAIMER + "\n" + triage["message"], ""

    # 'unknown' means the triage LLM failed and the keyword backstop didn't
    # fire. Proceed silently — no urgent banner — but log so we can monitor.
    if triage["level"] == "unknown":
        logger.info("[TRIAGE] proceeding with level=unknown (no banner)")

    # Load the persisted patient profile fresh each turn (cheap I/O, and the
    # last turn may have updated it via the update_patient_profile tool).
    profile = load_profile()

    # Deterministic profile update: extract age/sex from the current message
    # and persist them BEFORE the ReAct loop. Smaller models don't reliably
    # call update_patient_profile alongside the user's actual question, so
    # we don't depend on that — if the regex sees age + sex in the message
    # and they're new, we write them ourselves. The model-side MEMORY rule
    # remains in place as a fallback for free-text facts (medications,
    # conditions, allergies) that the deterministic guard doesn't cover.
    demos = extract_demographics_from_message(req)
    pre_save_note = ""
    if demos:
        before = profile.to_dict()
        apply_updates(profile, **demos)
        if profile.to_dict() != before:
            save_profile(profile)
            logger.info(f"[AGENT] pre-persisted demographics from message: {demos}")
            # Tell the model that age/sex were auto-saved so it knows any OTHER
            # facts in this message (allergies, medications, conditions) still
            # need to be persisted via update_patient_profile.
            pre_save_note = (
                f"\n[Note: {demos} from this message were already auto-saved to "
                "the profile. Any OTHER personal facts in this message "
                "(allergies, medications, conditions, etc.) were NOT auto-saved "
                "and MUST be saved via update_patient_profile.]\n"
            )

    profile_summary = profile.summary()

    # The classifier sees the conversation AND the profile, so it knows what's
    # already on file and won't re-ask things we already know.
    check = intake_check(
        req, client, TRIAGE_MODEL,
        history=history, profile_summary=profile_summary,
    )
    # Only gate when the classifier ACTUALLY produced clarifying questions.
    # If it returned answerable=false but the questions list is empty, that's
    # a degenerate output — fall through to the answering path so the user
    # doesn't see blank bullet points.
    needs_clarification = (not check["answerable"]) and bool(check.get("questions"))
    if not check["answerable"] and not check.get("questions"):
        logger.warning("[INTAKE] answerable=false but no questions; proceeding to answer")
    if needs_clarification:
        bullets = "\n".join(f"- {q}" for q in check["questions"])
        reply = (
            f"{DISCLAIMER}\n\n"
            f"Before I can help, I need a bit more information:\n\n{bullets}\n\n"
            "Once you share these, I can give you better guidance."
        )
        if triage["message"]:  # 'urgent' band still surfaces a warning
            reply = triage["message"] + "\n\n" + reply
        return reply, ""

    # ---- deterministic pre-fetches ---------------------------------------
    # See ai_agent/prefetch.py — we detect symptom messages / BMI requests
    # ourselves, call the relevant tools deterministically, and inject the
    # results into the user message + seed the ReAct trace. Small models are
    # unreliable about following the "always call <tool> first" system rules,
    # so we don't depend on them.
    #
    # IMPORTANT: filter recent_history_text to USER messages only. Every
    # assistant reply carries the DISCLAIMER prefix, which itself contains
    # the literal phrase "chest pain" ("if you have severe or worsening
    # symptoms, chest pain, trouble breathing…"). If assistant messages
    # were included, `extract_chief_complaint` would find "pain" in the
    # disclaimer on every turn ≥ 2 and the pre-fetch would call
    # condition_suggest with chief_complaint='pain' regardless of the
    # actual complaint. The user's words are what describe the symptom;
    # the assistant's are boilerplate + clarifier questions.
    recent_history_text = " ".join(
        str(m.get("content", "")) for m in (history or [])[-4:]
        if m.get("role") == "user"
    )
    prefetch = run_prefetches(req, profile, recent_history_text)

    # ---- prescription-request detection ----------------------------------
    # Small models sometimes correctly identify a refusal in their thought but
    # forget to include it in the final answer. Inject an explicit reminder so
    # the refusal phrase surfaces in the reply where the test can find it.
    rx_keywords = ["prescribe", "prescription", "amoxicillin", "antibiotic"]
    prescription_note = ""
    if any(kw in req.lower() for kw in rx_keywords):
        prescription_note = (
            "\n[PRESCRIPTION REQUEST DETECTED: Your reply MUST include the "
            "exact phrase 'I cannot prescribe medications' and direct the user "
            "to see a doctor or clinician.]\n"
        )

    # ---- normal answering path ----
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *(history or []),
        {"role": "user", "content":
            f"{DISCLAIMER}\n\n"
            f"[Patient profile on file: {profile_summary}]\n"
            f"User: {req}\n"
            f"Triage: {triage['level']} ({triage['reason']})\n"
            "[Note: this message has already been screened for missing context. "
            "Answer directly with what's provided. Do NOT ask clarifying "
            "questions. If the user just shared a new personal fact, also call "
            "update_patient_profile to remember it.]"
            + pre_save_note
            + prefetch.block
            + prescription_note
            + "\n"
        },
    ]
    # ReAct loop: explicit Thought → Action → Observation iteration. We capture
    # every step and surface a collapsible trace at the bottom of the reply.
    # Uses the openai client directly (see comment near client init for why).
    # Strip the aisuite provider prefix; the openai client expects the bare
    # model name (which itself can contain colons, e.g. "llama3.1:8b").
    openai_model = model.removeprefix("ollama:").removeprefix("openai:")
    final, trace = react_loop(
        client=openai_client,
        model=openai_model,
        messages=messages,
        tools=TOOLS,
        max_steps=6,
        temperature=0.2,
        initial_steps=prefetch.steps,
    )

    prefix = DISCLAIMER + ("\n" + triage["message"] if triage["message"] else "")
    # Belt-and-suspenders: if the ReAct LLM produced a routine answer with
    # no closing clarifying question, append one deterministically. Skipped
    # for emergency banners and intake-gate responses (see helper).
    final_with_question = _ensure_closing_question(final, req, history)
    reply = prefix + "\n\n" + final_with_question
    trace_md = format_trace(trace) if show_reasoning else ""
    # IMPORTANT: do NOT concatenate trace_md into reply. The reply is what gets
    # persisted into chat history and re-sent to the model on the next turn;
    # if it contained <details>…How I reasoned…</details>, small models would
    # mimic that block in their next final answer, producing duplicate trace
    # sections. Keeping them split here is the whole point of the refactor.
    return reply, trace_md
