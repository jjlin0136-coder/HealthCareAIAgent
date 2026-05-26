"""
MedReason — Your AI health agent.

A ReAct-style assistant for patient-facing health info.

Public entry points:
  - `ai_agent.agent.run_turn(req, history)` — run one chat turn (used by the UI).
    Returns a `(reply, trace_md)` tuple; the trace is intentionally kept out
    of the reply so it never leaks into chat history.
  - `ai_agent.ui.app` — the FastAPI + Gradio app served by uvicorn.

Architecture overview:
  agent.py            orchestrates each turn (triage → intake → ReAct loop)
  safety_triage.py    classifies emergency / urgent / routine band
  intake.py           decides whether enough context exists to answer safely
  react.py            explicit Thought → Action → Observation loop with trace
  tools.py            callable tools the agent can invoke (BMI, drug lookup, etc.)
  medline.py          BM25 retrieval over MedlinePlus topics (NIH consumer health)
  patient_profile.py  persistent patient profile (JSON-file backed)
  ui.py               Gradio UI + FastAPI mount
"""

import logging
import sys

# Configure the package logger exactly once, regardless of host environment
# (uvicorn / pytest / plain python). Every module uses
# `logger = logging.getLogger(__name__)`, which inherits from this one, so
# INFO-level logs from anywhere in the package are visible. propagate=False
# prevents double-output when the host also has a root handler.
_pkg_logger = logging.getLogger(__name__)
if not _pkg_logger.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(name)s] %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    _pkg_logger.addHandler(_h)
    _pkg_logger.setLevel(logging.INFO)
    _pkg_logger.propagate = False
