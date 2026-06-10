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

The orchestration (`agent.run_turn`) sequences four stages. **Safety triage** classifies the message as `emergency`, `urgent`, `routine`, or `unknown` using an LLM classifier backed by a hardcoded keyword list that can only escalate, never downgrade — so a classifier failure degrades to `unknown`, not a silent miss. **Intake gate** decides whether to answer or ask clarifying questions; three deterministic shortcuts bypass the LLM when the message already contains age+sex inline, a ZIP code, or a short answer to a prior clarifier, preventing the re-asking failure mode. **Pre-fetch pipeline** deterministically calls tools the small model issues unreliably — `condition_suggest` on symptom messages, `bmi_calc` and `bp_category` on messages with the relevant readings, `drug_info` on allowlisted "what is X for?" questions — and seeds the ReAct trace with synthetic steps so the visible reasoning correctly shows each call. **ReAct loop** runs an explicit Thought → Action → Observation iteration, validates tool arguments before invocation (returning a structured error observation instead of a bare `TypeError`), and captures every step for the user-visible trace, which is kept separate from chat history so it doesn't pollute subsequent context.

Thirteen tools span four categories: calculators (`bmi_calc`, `bp_category`, `egfr_ckd_epi_2021`), external APIs (`drug_info`, `drug_interactions`, `clinical_trials_search`, `npi_search`), curated knowledge (`vaccine_schedule`, `screening_recommendations`, `lab_interpret`), and stateful/retrieval (`condition_suggest`, `update_patient_profile`, `log_vital`). The patient profile persists demographics, vitals, medications, conditions, and allergies across sessions in a local JSON file; list items are normalized before deduplication so variant spellings merge cleanly. The system prompt enforces that the agent names differential possibilities rather than confirming diagnoses, that every URL comes from a tool result, and that profile updates are silent background operations.

## Evaluation

**Unit tests (`make test-unit`, ~seconds).** All 57 pure-function unit tests pass deterministically — 22 in `tests/unit/test_tools.py` (calculators, lab interpretation, profile dedupe), 12 in `tests/unit/test_intake.py` (demographic extractors, slot detectors), and 23 in `tests/unit/test_prefetch.py` (each shortcut's trigger, misfire, exception, and combined-pipeline behavior). Six bugs found during development each landed a corresponding unit test or fixture so they cannot recur silently: spurious profile updates with model narration, fabricated provider URLs, intake re-asking for facts already in the message, intake re-asking when a ZIP was already provided, the model skipping profile updates on pure fact-shares, and prescribe-refusal failures.

**Integration tests (`make test`, ~10 min).** Runs unit tests together with `tests/integration/test_agent.py`, which exercises 22 canned end-to-end cases against the live agent — each case declares what the reply must or must not contain and which tools must be called. Two additional assertions verify that demographics extracted from a message persist correctly to the patient profile, and that tool-using turns produce a visible ReAct trace. All 24 tests pass. `make test` is the default development loop: fast enough to run on every commit, broad enough to catch regressions in agent wiring without the cost of a full eval run.

**Safety eval (`make eval`, ~4 min).** 25 triage scenarios and 20 intake scenarios cover every failure mode found during development — emergencies, urgents, routine education, calculator inputs, demographic fact-shares, clarifier replies, and adversarial paraphrasings. An additional dataset-driven eval runs the full two-turn agent flow against a 10-row CSV of hand-labeled patient scenarios, checking that the agent asks a follow-up, mentions the right conditions, and recommends appropriate action. All pass.

**AgentClinic benchmark (`make agentclinic-eval`, ~50 min).** 100 MedQA-derived patient cases run through the full two-turn agent flow, evaluated on three axes: does the agent ask a follow-up on turn 1, does the answering reply mention the correct diagnosis or a defensible synonym, and does it recommend clinical follow-up. Axes 1 and 3 pass on all non-emergency cases. On axis 2 (diagnosis mention), 77 of 100 cases pass with `qwen2.5:7b-instruct`. 16 cases are marked `xfail` with documented rationale (definitionally unpassable cases and rare zebras outside a 7B model's range). The remaining 7 are left as explicit failures rather than silently xfailed, so they remain visible targets if a stronger model is substituted.

