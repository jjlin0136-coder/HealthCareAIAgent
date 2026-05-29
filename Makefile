.PHONY: install index uspstf-index serve test test-unit test-fast eval clean

# One-time install (editable + test extras)
install:
	pip install -e ".[test]"

# Build the MedlinePlus retrieval index (~30s, downloads ~10-20 MB XML)
index:
	python scripts/build_medline_index.py

# Refresh the versioned USPSTF/MyHealthfinder data file
uspstf-index:
	python scripts/build_uspstf_index.py

# Run only the safety regression suite — triage + intake + dataset-driven
# triage eval against healthcare_ai_agent_dataset.csv. Fast, no external APIs.
eval:
	pytest tests/test_eval_triage.py tests/test_eval_intake.py tests/test_eval_dataset.py -v --tb=short

# Run the Gradio + FastAPI server with auto-reload
serve:
	uvicorn ai_agent.ui:app --reload

# Run the full eval suite (includes MedlinePlus case if index is built)
test:
	pytest tests/ -v --tb=short

# Fast layer only — pure-function unit tests, no LLM, runs in under a second
test-unit:
	pytest tests/ -m unit -v

# Skip the MedlinePlus case explicitly — useful before index is built
test-fast:
	pytest tests/ -v --tb=short -k "not condition_suggest_grounded"

# Remove caches and the local profile state
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf src/ai_agent.egg-info data/profile.json
