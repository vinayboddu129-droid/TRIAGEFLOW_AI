"""Intake orchestration agent for TRIAGEFLOW AI.

Coordinates the full patient intake pipeline:
1. Validate minimal indexing requirement (unique Patient ID) and input formatting
   while allowing incomplete clinical fields.
2. Run Information Extraction Agent (Gemini API with deterministic fallback) to
   produce structured JSON, missing-field hints, and concise non-diagnostic summary.
3. Run the independent Python rule-based Triage Engine (NEVER Gemini) to produce
   a transparent suggested urgency category and conflict/completeness flags.
4. Persist patient record, vitals, extraction, assessment, and audit logs.
"""

from __future__ import annotations

from typing import Any

from agents.extraction_agent import ExtractionAgent
from core.triage_engine import (
    DEFAULT_SYNTHETIC_PROTOCOL,
    ProtocolConfig,
    assess_patient,
    compute_completeness_ratio,
    identify_missing_fields,
)
from database.db_manager import DatabaseManager


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


class IntakeAgent:
    """Validates intake data and orchestrates extraction -> rule engine -> SQLite."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        extraction_agent: ExtractionAgent | None = None,
        protocol_config: ProtocolConfig | None = None,
    ) -> None:
        self.db_manager = db_manager
        self.extraction_agent = extraction_agent or ExtractionAgent()
        self.protocol_config = protocol_config or DEFAULT_SYNTHETIC_PROTOCOL

    def validate_input(self, raw_record: dict[str, Any]) -> list[str]:
        """Validate hard indexing requirements while allowing incomplete clinical data."""
        errors: list[str] = []
        patient_id = _clean_text(raw_record.get("patient_id"))
        if not patient_id:
            errors.append("Patient ID is required to register a patient.")
        elif self.db_manager.patient_exists(patient_id):
            errors.append(f"Patient ID '{patient_id}' already exists in the system.")

        for field, label in (
            ("age", "Age"),
            ("heart_rate", "Heart Rate"),
            ("oxygen_saturation", "Oxygen Saturation"),
            ("temperature", "Temperature"),
        ):
            val = raw_record.get(field)
            if val is not None:
                try:
                    num = float(val)
                    if num < 0:
                        errors.append(f"{label} cannot be negative.")
                except (TypeError, ValueError):
                    errors.append(f"{label} must be numeric (or left blank).")

        return errors

    def preview_completeness(self, raw_record: dict[str, Any]) -> dict[str, Any]:
        missing = identify_missing_fields(raw_record)
        ratio = compute_completeness_ratio(raw_record)
        return {
            "missing_fields": missing,
            "completeness_pct": round(ratio * 100),
            "is_complete": len(missing) == 0,
        }

    def register(
        self,
        raw_record: dict[str, Any],
        actor: str = "Intake Desk",
        requested_staff_priority: str | None = None,
        free_text_note: str | None = None,
        run_extraction: bool = True,
    ) -> dict[str, Any]:
        """Validate, extract, assess via rule engine, and persist a new patient."""
        validation_errors = self.validate_input(raw_record)
        if validation_errors:
            raise ValueError(" ".join(validation_errors))

        patient_id = _clean_text(raw_record.get("patient_id"))
        assert patient_id is not None

        normalized_record: dict[str, Any] = {
            "patient_id": patient_id,
            "age": raw_record.get("age"),
            "chief_complaint": _clean_text(raw_record.get("chief_complaint")),
            "symptoms": _clean_text(raw_record.get("symptoms")),
            "heart_rate": raw_record.get("heart_rate"),
            "blood_pressure": _clean_text(raw_record.get("blood_pressure")),
            "oxygen_saturation": raw_record.get("oxygen_saturation"),
            "temperature": raw_record.get("temperature"),
            "medical_history": _clean_text(raw_record.get("medical_history")),
            "arrival_time": _clean_text(raw_record.get("arrival_time")),
        }

        combined_note = " ".join(
            part
            for part in [
                _clean_text(free_text_note) or "",
                _clean_text(raw_record.get("intake_notes")) or "",
            ]
            if part
        )

        extraction_result: dict[str, Any] | None = None
        if run_extraction:
            extraction_result = self.extraction_agent.extract(
                free_text=combined_note,
                patient_record=normalized_record,
            )

        # Clinical prioritisation ALWAYS runs through the independent rule engine.
        assessment = assess_patient(
            patient_record=normalized_record,
            extracted_data=(extraction_result or {}).get("structured_data"),
            requested_staff_priority=requested_staff_priority,
            protocol_config=self.protocol_config,
            is_reassessment=False,
            use_rules=True,
        )

        patient_data = {
            "patient_id": normalized_record["patient_id"],
            "age": normalized_record["age"],
            "chief_complaint": normalized_record["chief_complaint"],
            "symptoms": normalized_record["symptoms"],
            "medical_history": normalized_record["medical_history"],
            "arrival_time": normalized_record["arrival_time"],
        }

        vitals_data = {
            "heart_rate": normalized_record["heart_rate"],
            "blood_pressure": normalized_record["blood_pressure"],
            "oxygen_saturation": normalized_record["oxygen_saturation"],
            "temperature": normalized_record["temperature"],
            "recorded_at": normalized_record["arrival_time"],
            "notes": combined_note or None,
        }

        staff_assigned = bool(requested_staff_priority and requested_staff_priority.strip())
        self.db_manager.register_patient(
            patient_data=patient_data,
            vitals_data=vitals_data,
            assessment_data=assessment,
            extraction_result=extraction_result,
            actor=_clean_text(actor) or "Intake Desk",
            is_fictional_demo=False,
            source="intake",
            staff_assigned=staff_assigned,
        )

        return {
            "patient_id": patient_id,
            "priority": assessment["suggested_priority"],
            "engine_suggested_priority": assessment["engine_suggested_priority"],
            "triggered_rules": assessment["triggered_rules"],
            "missing_fields": assessment["missing_fields"],
            "conflict_flags": assessment["conflict_flags"],
            "rationale": assessment["rationale"],
            "extraction_result": extraction_result,
            "ai_summary": (extraction_result or {}).get("concise_summary"),
            "extraction_mode": (extraction_result or {}).get("extraction_mode"),
            "requires_staff_review": not (staff_assigned and not assessment["conflict_flags"]),
        }
