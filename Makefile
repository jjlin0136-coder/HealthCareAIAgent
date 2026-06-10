.PHONY: install index uspstf-index agentclinic-cases agentclinic-eval serve test test-unit test-integration eval clean

# One-time install (editable + test extras)
install:
	pip install -e ".[test]"

# Build the MedlinePlus retrieval index (~30s, downloads ~10-20 MB XML)
index:
	python scripts/build_medline_index.py

# Refresh the versioned USPSTF/MyHealthfinder data file
uspstf-index:
	python scripts/build_uspstf_index.py

# Fetch + normalize the AgentClinic case data into data/agentclinic_cases.json.
# Cases derive from MedQA so we don't commit them — re-run this as needed.
agentclinic-cases:
	python scripts/fetch_agentclinic_cases.py --dataset MedQA --limit 100

# Run the AgentClinic eval. Requires data/agentclinic_cases.json (run
# `make agentclinic-cases` first) and the local Ollama / configured model.
agentclinic-eval:
	python -m pytest tests/eval/test_eval_agentclinic.py -s -q --tb=short

# Run only the safety regression suite — triage + intake + dataset-driven
# triage eval against healthcare_ai_agent_dataset.csv. Fast, no external APIs.
eval:
	python -m pytest tests/eval/ -v --tb=short -k "not agentclinic"

# Run the Gradio + FastAPI server with auto-reload
serve:
	uvicorn ai_agent.ui:app --reload

# Run unit + integration tests (no evals)
test:
	python -m pytest tests/unit/ tests/integration/ -v --tb=short

# Fast layer only — pure-function unit tests, no LLM, runs in under a second
test-unit:
	python -m pytest tests/unit/ -v --tb=short

# Integration tests only — hits the real agent with canned cases
test-integration:
	python -m pytest tests/integration/ -v --tb=short

# Remove caches and the local profile state
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf src/ai_agent.egg-info data/profile.json
