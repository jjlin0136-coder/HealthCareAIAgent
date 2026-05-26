# 🩺 MedReason

**Your AI health agent.**

A patient-facing health assistant that reasons through your questions, asks
relevant follow-ups, calls real medical tools (BMI, BP classification, eGFR,
drug labels, vaccine schedule, screening recs, NPI provider lookup,
ClinicalTrials.gov, MedlinePlus retrieval, …), and remembers you across
sessions via a local patient profile.

Built on an explicit ReAct (Reason + Act) loop with a visible reasoning trace,
NIH-grounded retrieval over MedlinePlus topics, and a two-layer safety triage.

## Quick start (no accounts, no API keys)

Runs entirely on your machine — no OpenAI / Anthropic / etc. account needed.
The default backend is [Ollama](https://ollama.com) with `qwen2.5:7b-instruct`
(chosen for its reliable tool-calling at this size).

```bash
# 1. Install Ollama and start the local server (one-time)
brew install ollama                  # macOS — see ollama.com for Linux / Windows
ollama serve &                       # background server on http://localhost:11434
ollama pull qwen2.5:7b-instruct      # ~5 GB download

# 2. Install MedReason and build the MedlinePlus index
make install                         # pip install -e ".[test]"
make index                           # downloads + indexes MedlinePlus topics (~30s)

# 3. Run it
make serve                           # http://127.0.0.1:8000/
make test                            # full eval suite (unit + integration)
```

### Using a different / hosted model (optional)

The default reads from the `MEDREASON_MODEL` env var. Override to use any
aisuite-supported provider:

```bash
export MEDREASON_MODEL="ollama:qwen2.5:14b-instruct"  # bigger local model
export MEDREASON_MODEL="ollama:llama3.1:8b"           # alternative local
export MEDREASON_MODEL="openai:gpt-4o"                # requires OPENAI_API_KEY
export MEDREASON_TRIAGE_MODEL="ollama:llama3.2:3b"    # faster triage/intake
```

## What's where

| File | Purpose |
|---|---|
| `agent.py` | orchestrates a chat turn (triage → intake → ReAct loop) |
| `safety_triage.py` | LLM + keyword classifier for emergency / urgent / routine |
| `intake.py` | decides if enough context exists; asks follow-ups if not |
| `react.py` | explicit Thought → Action → Observation loop with trace |
| `tools.py` | callable tools the agent invokes (calculators + APIs + retrieval) |
| `medline.py` | BM25 retrieval over MedlinePlus topics |
| `patient_profile.py` | persistent patient profile (local JSON) |
| `ui.py` | Gradio chat UI mounted on FastAPI |

## Disclaimer

Informational only. Not a substitute for professional medical advice. Call
emergency services for severe or worsening symptoms.
