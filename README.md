# TRIAGEFLOW AI

**An AI-Assisted Emergency Patient Prioritisation System** (Hackathon Prototype — Phase 2 Multi-Agent Workflow)

TRIAGEFLOW AI helps emergency healthcare staff manage sudden patient surges through structured intake, Gemini-powered information extraction (with deterministic fallback), an independent rule-based triage engine, explainable priority queuing, dynamic reassessment with deterioration alerts, human-in-the-loop review, and complete SQLite audit logging.

> **Important Safety Notice:** This prototype does **not** perform medical diagnosis. Automated priority suggestions use **SYNTHETIC DEMONSTRATION RULES** (`SYNTHETIC-DEMO-v1`), **not** clinically validated triage guidelines. Google Gemini **never** assigns final clinical priority — all prioritisation decisions remain under qualified human supervision.

---

## Multi-Agent Workflow (Phase 2)

1. **Intake Agent** ([intake_agent.py](agents/intake_agent.py)) — Validates required indexing fields (unique Patient ID) and input formatting while allowing incomplete clinical data; orchestrates extraction, rule evaluation, and SQLite persistence.
2. **Information Extraction Agent** ([extraction_agent.py](agents/extraction_agent.py)) — Integrates the **Google Gemini API** (`google-genai`) to parse natural-language intake notes into structured JSON, flag missing fields, and create concise non-diagnostic summaries. Strips any forbidden diagnostic/priority keys defensively.
   - **API Failure Fallback:** Automatically falls back to deterministic regex/keyword extraction if `GEMINI_API_KEY` is missing or any API error occurs.
3. **Independent Triage Engine** ([triage_engine.py](core/triage_engine.py)) — Pure Python rule engine with zero LLM imports. Evaluates a declarative, configurable protocol (`load_protocol_from_dict` / `load_protocol_from_json`), flags missing fields and conflicting entries (e.g., structured vs note vitals mismatch or inverted BP), and cites triggered rule IDs.
4. **Queue Management Agent** ([queue_agent.py](agents/queue_agent.py)) — Stably sorts patients by clinical urgency over arrival time (`mergesort` tie-break: arrival time → Patient ID) and generates an explicit `position_reason` for every patient.
5. **Monitoring Agent** ([monitoring_agent.py](agents/monitoring_agent.py)) — Appends new vital readings, triggers reassessment, compares previous vs new recommendations, raises synthetic deterioration alerts, and requests staff review before changing the active queue tier.
6. **Human-in-the-Loop Controls** ([app.py](app.py)) — Authorized staff can accept suggested priorities, override priorities with a documented reason, correct patient details (with field-level audit diff), and inspect previous recommendations.
7. **Audit Log** ([db_manager.py](database/db_manager.py)) — SQLite persists every registration, extraction/fallback event, assessment, reassessment, deterioration alert, review request, approval, record correction, and staff override with UTC timestamps.

---

## Project Structure

```text
TRIAGEFLOW_AI/
├── app.py                     # Streamlit emergency dashboard frontend
├── agents/
│   ├── intake_agent.py        # Intake validation & pipeline orchestration
│   ├── extraction_agent.py    # Gemini API structured extraction + fallback
│   ├── queue_agent.py         # Stable urgency queue sorting & explanations
│   └── monitoring_agent.py    # Reassessment, deterioration alerts & HITL actions
├── core/
│   └── triage_engine.py       # Independent configurable rule engine (synthetic demo)
├── database/
│   └── db_manager.py          # SQLite schema, migrations & audit persistence
├── utils/
│   └── simulation.py          # Fictional emergency surge dataset
├── requirements.txt
├── .env.example
└── README.md
```

---

## Running Locally

```powershell
pip install -r requirements.txt
copy .env.example .env   # Optional: add GEMINI_API_KEY (fallback works offline)
streamlit run app.py
```

Open `http://localhost:8501` in your browser.
