"""Dynamic reassessment, deterioration monitoring & human-in-the-loop agent.

When new readings or corrections are entered:
- Update patient record and append a new vital observation.
- Optionally re-run structured extraction if new free-text notes are supplied.
- Trigger independent rule-engine reassessment.
- Compare previous vs new recommendations and highlight potential deterioration.
- Request qualified staff review before escalating/changing active queue tier
  unless staff explicitly accepts or overrides during the same submission.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from agents.extraction_agent import ExtractionAgent
from core.triage_engine import (
    DEFAULT_SYNTHETIC_PROTOCOL,
    ProtocolConfig,
    assess_patient,
    evaluate_deterioration,
)
from database.db_manager import DatabaseManager


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


class MonitoringAgent:
    """Coordinates reassessment, deterioration alerts, and human-in-the-loop actions."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        extraction_agent: ExtractionAgent | None = None,
        protocol_config: ProtocolConfig | None = None,
    ) -> None:
        self.db_manager = db_manager
        self.extraction_agent = extraction_agent or ExtractionAgent()
        self.protocol_config = protocol_config or DEFAULT_SYNTHETIC_PROTOCOL

    def submit_reassessment(
        self,
        patient_id: str,
        new_vitals: dict[str, Any],
        updated_fields: dict[str, Any] | None = None,
        notes: str | None = None,
        actor: str = "Triage Staff",
        override_priority: str | None = None,
        override_reason: str | None = None,
        accept_suggestion: bool = False,
    ) -> dict[str, Any]:
        """Record new readings, reassess, detect potential deterioration, and request review."""
        existing = self.db_manager.get_patient(patient_id)
        if existing is None:
            raise ValueError(f"Patient '{patient_id}' does not exist.")

        if override_priority and not _clean_text(override_reason):
            raise ValueError("Please provide a reason when overriding a patient's priority.")

        merged_fields = {
            "age": (updated_fields or {}).get("age", existing.get("age")),
            "chief_complaint": (
                _clean_text((updated_fields or {}).get("chief_complaint"))
                if updated_fields and "chief_complaint" in updated_fields
                else existing.get("chief_complaint")
            ),
            "symptoms": (
                _clean_text((updated_fields or {}).get("symptoms"))
                if updated_fields and "symptoms" in updated_fields
                else existing.get("symptoms")
            ),
            "medical_history": (
                _clean_text((updated_fields or {}).get("medical_history"))
                if updated_fields and "medical_history" in updated_fields
                else existing.get("medical_history")
            ),
            "arrival_time": existing.get("arrival_time"),
        }

        effective_vitals = {
            "heart_rate": (
                new_vitals.get("heart_rate")
                if new_vitals.get("heart_rate") is not None
                else existing.get("heart_rate")
            ),
            "blood_pressure": (
                _clean_text(new_vitals.get("blood_pressure"))
                if _clean_text(new_vitals.get("blood_pressure")) is not None
                else existing.get("blood_pressure")
            ),
            "oxygen_saturation": (
                new_vitals.get("oxygen_saturation")
                if new_vitals.get("oxygen_saturation") is not None
                else existing.get("oxygen_saturation")
            ),
            "temperature": (
                new_vitals.get("temperature")
                if new_vitals.get("temperature") is not None
                else existing.get("temperature")
            ),
        }

        combined_record = {
            "patient_id": patient_id,
            **merged_fields,
            **effective_vitals,
        }

        cleaned_notes = _clean_text(notes)
        extraction_result: dict[str, Any] | None = None
        if cleaned_notes:
            extraction_result = self.extraction_agent.extract(
                free_text=cleaned_notes,
                patient_record=combined_record,
            )

        extracted_payload = (
            extraction_result.get("structured_data")
            if extraction_result
            else existing.get("extracted_data")
        )

        # Always compute fresh rule-engine suggestion independently of staff override
        assessment = assess_patient(
            patient_record=combined_record,
            extracted_data=extracted_payload,
            requested_staff_priority=None,
            protocol_config=self.protocol_config,
            is_reassessment=True,
            use_rules=True,
        )

        previous_active = existing.get("current_priority")
        previous_suggested = existing.get("suggested_priority") or previous_active
        deterioration = evaluate_deterioration(
            previous_record=existing,
            new_vitals=effective_vitals,
            previous_priority=previous_suggested,
            new_priority=assessment["suggested_priority"],
            protocol_config=self.protocol_config,
        )

        recorded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        vitals_payload = {
            "heart_rate": new_vitals.get("heart_rate"),
            "blood_pressure": _clean_text(new_vitals.get("blood_pressure")),
            "oxygen_saturation": new_vitals.get("oxygen_saturation"),
            "temperature": new_vitals.get("temperature"),
            "recorded_at": recorded_at,
        }

        db_outcome = self.db_manager.record_reassessment(
            patient_id=patient_id,
            vitals_data=vitals_payload,
            assessment_data=assessment,
            deterioration_info=deterioration,
            extraction_result=extraction_result,
            updated_patient_fields=merged_fields,
            actor=_clean_text(actor) or "Triage Staff",
            override_priority=override_priority,
            override_reason=_clean_text(override_reason),
            accept_suggestion=accept_suggestion,
            notes=cleaned_notes,
        )

        return {
            "patient_id": patient_id,
            "previous_priority": previous_active,
            "previous_suggested_priority": previous_suggested,
            "suggested_priority": assessment["suggested_priority"],
            "new_priority": db_outcome["active_priority"],
            "review_status": db_outcome["review_status"],
            "requires_staff_review": db_outcome["requires_staff_review"],
            "deterioration": deterioration,
            "triggered_rules": assessment["triggered_rules"],
            "missing_fields": assessment["missing_fields"],
            "conflict_flags": assessment["conflict_flags"],
            "rationale": assessment["rationale"],
            "extraction_mode": (extraction_result or {}).get("extraction_mode"),
        }

    def accept_suggested_priority(
        self,
        patient_id: str,
        staff_id: str,
        notes: str | None = None,
    ) -> dict[str, str]:
        """Approve the rule engine's latest suggestion and update the active queue."""
        return self.db_manager.accept_recommendation(
            patient_id=patient_id,
            staff_id=staff_id,
            notes=notes,
        )

    def correct_patient_info(
        self,
        patient_id: str,
        updated_fields: dict[str, Any],
        staff_id: str,
        reason: str,
    ) -> dict[str, Any]:
        """Correct patient details, re-evaluate rules, and log a field-level diff."""
        existing = self.db_manager.get_patient(patient_id)
        if existing is None:
            raise ValueError(f"Patient '{patient_id}' does not exist.")

        merged = {
            "patient_id": patient_id,
            "age": updated_fields.get("age", existing.get("age")),
            "chief_complaint": (
                _clean_text(updated_fields.get("chief_complaint"))
                if "chief_complaint" in updated_fields
                else existing.get("chief_complaint")
            ),
            "symptoms": (
                _clean_text(updated_fields.get("symptoms"))
                if "symptoms" in updated_fields
                else existing.get("symptoms")
            ),
            "medical_history": (
                _clean_text(updated_fields.get("medical_history"))
                if "medical_history" in updated_fields
                else existing.get("medical_history")
            ),
            "arrival_time": (
                _clean_text(updated_fields.get("arrival_time"))
                if "arrival_time" in updated_fields
                else existing.get("arrival_time")
            ),
            "heart_rate": existing.get("heart_rate"),
            "blood_pressure": existing.get("blood_pressure"),
            "oxygen_saturation": existing.get("oxygen_saturation"),
            "temperature": existing.get("temperature"),
        }

        extraction = self.extraction_agent.extract(free_text="", patient_record=merged)
        assessment = assess_patient(
            patient_record=merged,
            extracted_data=extraction.get("structured_data"),
            protocol_config=self.protocol_config,
            is_reassessment=True,
            use_rules=True,
        )
        return self.db_manager.correct_patient_details(
            patient_id=patient_id,
            updated_fields=merged,
            assessment_data=assessment,
            extraction_result=extraction,
            staff_id=staff_id,
            reason=reason,
        )
