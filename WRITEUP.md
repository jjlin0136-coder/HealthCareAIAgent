# MedReason — Your AI Health Agent

## Project description

MedReason is a patient-facing health assistant that reasons through user questions, asks the right follow-ups, calls real medical tools, and remembers the patient across sessions. It is built on an explicit ReAct (Reason + Act) loop with a visible reasoning trace, NIH-grounded retrieval over MedlinePlus, a two-layer safety triage, and a persistent local patient profile. The project runs entirely on the user's machine against a local Ollama model (`qwen2.5:7b-instruct` by default) — no API keys, no hosted accounts, no PHI leaving the machine. A `MEDREASON_MODEL` env var lets you swap to GPT-4o or any aisuite-supported provider in one line.

## Problem and approach

Patient-facing chat is one of the riskiest places to deploy an LLM. A stateless conversational model will confidently answer "I have chest pain" with diet advice, hallucinate a drug interaction that doesn't exist, fabricate a doctor's website to make a list look complete, or quietly forget what the user told it three turns ago. Any of these is a real-world harm.

MedReason approaches this with **defense in depth** rather than relying on prompt engineering alone. Every safety-critical behavior has at least two layers — an LLM-driven check plus a deterministic guard — so a single weak model decision can't compromise the whole system. The architecture sequences each turn through four gates before any answer is produced:

```mermaid
flowchart TD
    U[User message] --> T{Safety triage}
    T -->|emergency| E[Escalate · short-circuit]
    T -->|urgent / routine / unknown| D[Pre-save demographics<br/>age, sex from message]
    D --> I{Intake gate}
    I -->|missing context| Q[Return clarifying questions]
    I -->|answerable| PF[Pre-fetch pipeline<br/>condition_suggest · bmi_calc · drug_info]
    PF --> R[ReAct loop<br/>Thought → Action → Observation]
    R --> A[Reply + reasoning trace]
```

1. **Safety triage** classifies the message as `emergency`, `urgent`, `routine`, or `unknown`. Emergencies short-circuit straight to an escalation message — no answering, no clarifying questions.
2. **Intake gate** decides whether the conversation has enough context to answer safely. Vague symptom complaints get clarifying questions; messages that already contain the relevant facts pass through.
3. **Pre-fetch pipeline** deterministically calls a small set of tools the small model unreliably issues itself (condition_suggest on symptom messages, bmi_calc when height + weight + "bmi" appear, drug_info on allowlisted "what is X for?" questions). Each pre-fetch routes through the registered tool function and seeds the ReAct trace with a synthetic step, so the visible reasoning correctly shows the call.
4. **ReAct loop** runs an explicit Thought → Action → Observation iteration over a registered set of medical tools, producing a final answer plus a visible reasoning trace.

Each stage is small, replaceable, and individually testable. Every tool call is logged. Every URL the agent surfaces comes from a tool result; the agent is forbidden from inventing links.

## Key features

**Privacy-first local execution.** MedReason runs entirely on the user's machine against a local Ollama model — no PHI ever leaves the device, no API keys required, no hosted accounts. Swapping to a hosted model (GPT-4o, etc.) is a one-line env var change, but the default is fully local. For a patient-facing health tool, this is the baseline safety requirement, not an optional feature.

**Defense-in-depth safety.** Every safety-critical behavior has at least two layers — an LLM-driven check plus a deterministic guard — so a single weak model decision can't compromise the system. Triage uses an LLM classifier with a hardcoded keyword backstop that can only escalate, never downgrade. The intake gate has three deterministic shortcuts that bypass the LLM on common patterns (ZIP codes, inline age+sex, short clarifier replies) to prevent re-asking facts the user just provided. The pre-fetch pipeline calls tools the small model calls unreliably, deterministically, before the ReAct loop runs.

**Persistent patient memory.** Demographics, medications, conditions, allergies, body metrics, and a longitudinal vital history persist across sessions in a local JSON profile. The profile summary is injected into every turn so the agent never re-asks what it already knows. List items are normalized before deduplication — "Penicillin", "penicillin", and "PENICILLIN " all resolve to one entry.

**Transparent reasoning trace.** Every tool call, thought, and observation in the ReAct loop is captured and surfaced as a collapsible trace in the UI. Users can see exactly which tools were called, with what arguments, and what came back — not a black box. The trace is kept separate from the chat history so it doesn't pollute the context sent to the model on subsequent turns.

**Anti-hallucination guards at multiple layers.** The system prompt forbids inventing URLs. `npi_search` returns only verifiable URLs and includes a `url_policy` field telling the model what's legitimate. The system-prompt URL rule says: if a tool's result includes `url_policy`, follow it. USPSTF screening recommendations are versioned by date and surface a `last_verified` field in every response so patients and reviewers can see exactly how fresh the data is.

## Agent architecture

The orchestration lives in `agent.run_turn`, which sequences triage → intake → pre-fetch → ReAct. Two LLM clients run side by side: an aisuite client for triage and intake (which don't use tools and benefit from multi-provider abstraction), and an OpenAI-compatible client for the ReAct loop (because aisuite strips `tools` from kwargs when its own loop isn't active). Both point at the same Ollama endpoint by default.

### Safety triage (`safety_triage.py`)

A small LLM classifier with structured JSON output reads the message and returns one of four levels. A hardcoded `HARD_REDFLAGS` keyword list serves as a backstop that can only *escalate* the level, never downgrade it. The two layers compose: `max(llm_level, keyword_level)` is the final urgency. If the LLM call fails entirely, we return `unknown` — explicitly *not* a guess of `urgent`, which would produce alarmist banners on every turn during transient model flakes. The keyword backstop still catches obvious red flags in the `unknown` state, so safety isn't lost.

### Intake gate (`intake.py`)

The intake classifier sees the conversation, the patient profile, and the current message; it decides whether to answer or to ask up to three clarifying questions. Three **deterministic shortcuts** sit in front of the LLM call: (1) when the prior assistant turn was a clarifier and the user's reply is short and answer-shaped (ZIP, age, sex, yes/no, BP reading), force `answerable=true`; (2) when the current message contains both age and sex inline ("I'm a 35 year old woman, what screenings should I get?"), force `answerable=true`; (3) when the message contains a 5-digit ZIP, force `answerable=true`. These guards save a round-trip on common cases and prevent the embarrassing "you-just-told-me-but-I-asked-again" failure mode that small triage models occasionally produce.

### Pre-fetch pipeline (`prefetch.py`)

Three deterministic shortcuts run between the intake gate and the ReAct loop, each routed through the same `PrefetchResult` contract (a context-block string plus a list of synthetic `ReActStep`s to seed the trace). `prefetch_condition_suggest` fires on symptom messages where a chief complaint can be extracted; `prefetch_bmi` fires when the message mentions "bmi" alongside both height (cm) and weight (kg); `prefetch_drug_info` fires on "what is X for?" / "tell me about X" question shapes when X appears in a small allowlist of common drugs. Each call goes through the registered tool function (not an internal helper that bypasses it), so persistence, error handling, and return shape are identical whether the model or the pipeline issued the call. `run_prefetches` composes them; adding a new pre-fetch is a one-line change to the composition list.

### ReAct loop (`react.py`)

The loop owns the iteration so every step's thought, action, and observation can be captured for the user-visible trace. Python tool callables are converted to OpenAI tool schemas automatically — parameter descriptions are extracted from Google-style docstrings, optional vs. required is derived from defaults, and `list[str]` / `Optional[X]` are normalized into proper JSON schema. The loop also **validates tool arguments before invocation**: when the model emits a call with a misnamed or missing argument, the loop returns a structured `{error: "invalid_arguments", detail: "Expected (sys, dia)"}` observation instead of a bare `TypeError`, so the next step can recover. Pre-fetch synthetic steps are passed in via `initial_steps=` and appear in the rendered trace alongside model-issued calls.

### Tools (`tools.py`)

Thirteen callable tools cover four categories:

| Category | Tools |
|---|---|
| Calculators | `bmi_calc`, `bp_category` (ACC/AHA 2017), `egfr_ckd_epi_2021` (race-free) |
| External APIs | `drug_info` (DailyMed), `drug_interactions` (openFDA), `clinical_trials_search` (ClinicalTrials.gov v2), `npi_search` (NPI Registry) |
| Curated knowledge | `vaccine_schedule` (CDC 2025), `screening_recommendations` (USPSTF Grade A/B, versioned JSON refreshed from MyHealthfinder), `lab_interpret` (A1c, lipid panel, TSH, fasting glucose, CBC) |
| Stateful & retrieval | `condition_suggest` (BM25 + title-boost over MedlinePlus), `update_patient_profile`, `log_vital` |

`condition_suggest` re-ranks BM25 candidates with a title-match boost over the chief complaint, then tags each match with a triage category (`common`, `cant_miss`, `general`) so the agent can communicate likelihood band, not just rank. `update_patient_profile` detects no-op calls (every field already on file) and returns `{no_change: true}` with an embedded instruction to the model not to narrate a phantom update. `npi_search` returns real, verifiable URLs — an NPPES Registry lookup constructed from the NPI number and a Google Maps URL constructed from the address — plus a `url_policy` field telling the model not to invent anything else.

### Patient profile (`patient_profile.py`)

A JSON-backed dataclass tracking demographics, body metrics, allergies, medications, conditions, lifestyle flags, and a longitudinal list of vital readings. List items are normalized (lowercased, whitespace-collapsed) before dedupe, so "Penicillin", "penicillin", and "PENICILLIN " merge to one entry. The profile is loaded fresh at the start of every turn and a compact summary is injected into the agent's user message — so the agent always knows what's on file and the system prompt can tell it not to re-ask known facts or re-persist them.

### System prompt (`agent.py`)

The system prompt (~2,700 characters, ~670 tokens) keeps tool-specific guidance in tool docstrings rather than the prompt itself — docstrings become part of the OpenAI tool schemas automatically, so the prompt stays focused on behavior rules. The key safety rule is: name likely conditions as possibilities ("this sounds like disc herniation, though only imaging can confirm") but never make a definitive diagnosis. This distinction matters — naming a differential is health education; confirming a diagnosis is clinical practice. The prompt also enforces that every URL in a reply must come from a tool result, that profile updates are silent background operations, and that every routine answer ends with one clarifying question.

### UI (`ui.py`)

A Gradio chat mounted on FastAPI, with a "What I remember" sidebar that auto-refreshes after every turn (showing demographics, conditions, allergies, meds, and the latest vital per kind), a "Show reasoning trace" toggle (default off — clean answers by default, full trace on demand), a session-summary button, a care-plan button, and a "Forget me" button that wipes both the profile and the chat history.

## Evaluation

**Unit tests (`make test-unit`, ~seconds).** All 57 pure-function unit tests pass deterministically — 22 in `tests/unit/test_tools.py` (calculators, lab interpretation, profile dedupe), 12 in `tests/unit/test_intake.py` (demographic extractors, slot detectors), and 23 in `tests/unit/test_prefetch.py` (each shortcut's trigger, misfire, exception, and combined-pipeline behavior). Six bugs found during development each landed a corresponding unit test or fixture so they cannot recur silently: spurious profile updates with model narration, fabricated provider URLs, intake re-asking for facts already in the message, intake re-asking when a ZIP was already provided, the model skipping profile updates on pure fact-shares, and prescribe-refusal failures.

**Integration tests (`make test`, ~10 min).** Runs unit tests together with `tests/integration/test_agent.py`, which exercises 22 canned end-to-end cases against the live agent — each case declares what the reply must or must not contain and which tools must be called. Two additional assertions verify that demographics extracted from a message persist correctly to the patient profile, and that tool-using turns produce a visible ReAct trace. All 24 tests pass. `make test` is the default development loop: fast enough to run on every commit, broad enough to catch regressions in agent wiring without the cost of a full eval run.

**Safety eval (`make eval`, ~4 min).** 25 triage scenarios and 20 intake scenarios cover every failure mode found during development — emergencies, urgents, routine education, calculator inputs, demographic fact-shares, clarifier replies, and adversarial paraphrasings. An additional dataset-driven eval runs the full two-turn agent flow against a 10-row CSV of hand-labeled patient scenarios, checking that the agent asks a follow-up, mentions the right conditions, and recommends appropriate action. All pass.

**AgentClinic benchmark (`make agentclinic-eval`, ~50 min).** 100 MedQA-derived patient cases run through the full two-turn agent flow, evaluated on three axes: does the agent ask a follow-up on turn 1, does the answering reply mention the correct diagnosis or a defensible synonym, and does it recommend clinical follow-up. Axes 1 and 3 pass on all non-emergency cases. On axis 2 (diagnosis mention), 77 of 100 cases pass with `qwen2.5:7b-instruct`. 16 cases are marked `xfail` with documented rationale: four are definitionally unpassable (a "Normal behavior" case where any cautious AI will suggest a condition, and three rare zebras requiring specialist imaging outside a 7B model's range), and twelve are genuine model-capability failures where the model named the wrong condition or body system entirely (e.g., CLL described as fatigue, Hemophilia A described as a knee injury). The remaining 7 are known failures of the same character — the model named a plausible but incorrect condition — and are left as explicit failures rather than silently xfailed, so they remain visible targets if a stronger model is substituted.

