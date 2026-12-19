"""SQLite persistence layer for TRIAGEFLOW AI.

Stores:
- patients: intake details, active priority, engine suggestion, extraction data,
  conflict/deterioration flags, and human-review status
- vital_readings: append-only history of vital sign observations
- assessment_history: transparent rule-engine recommendations & reassessments
- staff_overrides: auditable manual priority overrides with staff ID and reason
- audit_logs: timestamped immutable audit trail across all system events
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from core.triage_engine import (
    PRIORITY_IMMEDIATE,
    PRIORITY_NON_URGENT,
    PRIORITY_PENDING,
    PRIORITY_URGENT,
)

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "triageflow.db"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve database path from argument, environment variable, or default."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("TRIAGEFLOW_DB_PATH")
    if env_path:
        candidate = Path(env_path)
        if not candidate.is_absolute():
            return Path(__file__).resolve().parent.parent / candidate
        return candidate
    return DEFAULT_DB_PATH


class DatabaseManager:
    """Manages SQLite connections, schema initialization, migrations, and CRUD."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = resolve_db_path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _ensure_column(
        self,
        conn: sqlite3.Connection,
        table: str,
        column: str,
        definition: str,
    ) -> None:
        existing = {
            row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def initialize_db(self) -> None:
        """Create required SQLite tables and migrate Phase 1 schemas safely."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS patients (
                    patient_id TEXT PRIMARY KEY,
                    age INTEGER,
                    chief_complaint TEXT,
                    symptoms TEXT,
                    medical_history TEXT,
                    arrival_time TEXT,
                    current_priority TEXT NOT NULL DEFAULT 'Pending Review',
                    suggested_priority TEXT,
                    missing_fields TEXT NOT NULL DEFAULT '[]',
                    conflict_flags TEXT NOT NULL DEFAULT '[]',
                    ai_summary TEXT,
                    extracted_json TEXT,
                    extraction_mode TEXT,
                    review_status TEXT NOT NULL DEFAULT 'pending_review',
                    requires_staff_review INTEGER NOT NULL DEFAULT 1,
                    deterioration_flag INTEGER NOT NULL DEFAULT 0,
                    deterioration_note TEXT,
                    is_fictional_demo INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS vital_readings (
                    reading_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT NOT NULL,
                    heart_rate REAL,
                    blood_pressure TEXT,
                    oxygen_saturation REAL,
                    temperature REAL,
                    recorded_at TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'intake',
                    notes TEXT,
                    FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS assessment_history (
                    assessment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT NOT NULL,
                    previous_priority TEXT,
                    suggested_priority TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    triggered_rules TEXT NOT NULL DEFAULT '[]',
                    missing_fields TEXT NOT NULL DEFAULT '[]',
                    conflict_flags TEXT NOT NULL DEFAULT '[]',
                    protocol_status TEXT NOT NULL,
                    ai_summary TEXT,
                    extraction_mode TEXT,
                    deterioration_flag INTEGER NOT NULL DEFAULT 0,
                    is_clinically_validated INTEGER NOT NULL DEFAULT 0,
                    engine_version TEXT NOT NULL,
                    reviewed_by TEXT,
                    assessed_at TEXT NOT NULL,
                    FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS staff_overrides (
                    override_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT NOT NULL,
                    previous_priority TEXT,
                    new_priority TEXT NOT NULL,
                    staff_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    overridden_at TEXT NOT NULL,
                    FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    patient_id TEXT,
                    actor TEXT NOT NULL,
                    details TEXT NOT NULL,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_vitals_patient_time
                    ON vital_readings(patient_id, recorded_at DESC, reading_id DESC);

                CREATE INDEX IF NOT EXISTS idx_assessments_patient_time
                    ON assessment_history(patient_id, assessed_at DESC, assessment_id DESC);

                CREATE INDEX IF NOT EXISTS idx_overrides_patient_time
                    ON staff_overrides(patient_id, overridden_at DESC, override_id DESC);

                CREATE INDEX IF NOT EXISTS idx_audit_created
                    ON audit_logs(created_at DESC, log_id DESC);
                """
            )

            # Non-destructive migrations for databases created during Phase 1
            self._ensure_column(conn, "patients", "suggested_priority", "TEXT")
            self._ensure_column(conn, "patients", "conflict_flags", "TEXT NOT NULL DEFAULT '[]'")
            self._ensure_column(conn, "patients", "ai_summary", "TEXT")
            self._ensure_column(conn, "patients", "extracted_json", "TEXT")
            self._ensure_column(conn, "patients", "extraction_mode", "TEXT")
            self._ensure_column(conn, "patients", "review_status", "TEXT NOT NULL DEFAULT 'pending_review'")
            self._ensure_column(conn, "patients", "requires_staff_review", "INTEGER NOT NULL DEFAULT 1")
            self._ensure_column(conn, "patients", "deterioration_flag", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "patients", "deterioration_note", "TEXT")

            self._ensure_column(conn, "assessment_history", "previous_priority", "TEXT")
            self._ensure_column(conn, "assessment_history", "triggered_rules", "TEXT NOT NULL DEFAULT '[]'")
            self._ensure_column(conn, "assessment_history", "conflict_flags", "TEXT NOT NULL DEFAULT '[]'")
            self._ensure_column(conn, "assessment_history", "extraction_mode", "TEXT")
            self._ensure_column(conn, "assessment_history", "deterioration_flag", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "assessment_history", "is_clinically_validated", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "assessment_history", "reviewed_by", "TEXT")

            # Backfill suggested_priority for any pre-migration rows
            conn.execute(
                "UPDATE patients SET suggested_priority = current_priority WHERE suggested_priority IS NULL"
            )

    def _insert_audit(
        self,
        conn: sqlite3.Connection,
        event_type: str,
        actor: str,
        details: str,
        patient_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO audit_logs (event_type, patient_id, actor, details, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                event_type,
                patient_id,
                actor,
                details,
                json.dumps(metadata, ensure_ascii=False) if metadata is not None else None,
                created_at or _utc_now_iso(),
            ),
        )

    def log_audit_event(
        self,
        event_type: str,
        actor: str,
        details: str,
        patient_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Public helper to record an audit trail event."""
        with self._connect() as conn:
            self._insert_audit(
                conn=conn,
                event_type=event_type,
                actor=actor,
                details=details,
                patient_id=patient_id,
                metadata=metadata,
            )

    def patient_exists(self, patient_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM patients WHERE patient_id = ?",
                (patient_id.strip(),),
            ).fetchone()
            return row is not None

    def has_patients(self) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM patients").fetchone()
            return bool(row and row["cnt"] > 0)

    def register_patient(
        self,
        patient_data: dict[str, Any],
        vitals_data: dict[str, Any],
        assessment_data: dict[str, Any],
        extraction_result: dict[str, Any] | None = None,
        actor: str = "Intake Desk",
        is_fictional_demo: bool = False,
        source: str = "intake",
        staff_assigned: bool = False,
    ) -> str:
        """Insert a new patient along with vitals, extraction, assessment, and audit logs."""
        patient_id = str(patient_data["patient_id"]).strip()
        if not patient_id:
            raise ValueError("Patient ID is required.")

        now_iso = _utc_now_iso()
        missing_fields = assessment_data.get("missing_fields", [])
        conflict_flags = assessment_data.get("conflict_flags", [])
        triggered_rules = assessment_data.get("triggered_rules", [])

        missing_json = json.dumps(missing_fields, ensure_ascii=False)
        conflict_json = json.dumps(conflict_flags, ensure_ascii=False)
        rules_json = json.dumps(triggered_rules, ensure_ascii=False)

        suggested_priority = assessment_data.get("suggested_priority", PRIORITY_PENDING)
        active_priority = suggested_priority

        ai_summary = (extraction_result or {}).get("concise_summary") or assessment_data.get("ai_summary")
        extraction_mode = (extraction_result or {}).get("extraction_mode") or (
            "demo_seed" if is_fictional_demo else "none"
        )
        extracted_json = (
            json.dumps(extraction_result.get("structured_data", {}), ensure_ascii=False)
            if extraction_result and extraction_result.get("structured_data") is not None
            else None
        )

        requires_review = 0 if (staff_assigned and not conflict_flags) else 1
        if is_fictional_demo and not conflict_flags and not missing_fields:
            requires_review = 0
        review_status = "reviewed" if requires_review == 0 else "pending_review"

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO patients (
                    patient_id, age, chief_complaint, symptoms, medical_history,
                    arrival_time, current_priority, suggested_priority, missing_fields,
                    conflict_flags, ai_summary, extracted_json, extraction_mode,
                    review_status, requires_staff_review, deterioration_flag,
                    deterioration_note, is_fictional_demo, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    patient_id,
                    patient_data.get("age"),
                    patient_data.get("chief_complaint"),
                    patient_data.get("symptoms"),
                    patient_data.get("medical_history"),
                    patient_data.get("arrival_time"),
                    active_priority,
                    suggested_priority,
                    missing_json,
                    conflict_json,
                    ai_summary,
                    extracted_json,
                    extraction_mode,
                    review_status,
                    requires_review,
                    0,
                    None,
                    1 if is_fictional_demo else 0,
                    now_iso,
                    now_iso,
                ),
            )

            recorded_at = vitals_data.get("recorded_at") or patient_data.get("arrival_time") or now_iso
            conn.execute(
                """
                INSERT INTO vital_readings (
                    patient_id, heart_rate, blood_pressure, oxygen_saturation,
                    temperature, recorded_at, source, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    patient_id,
                    vitals_data.get("heart_rate"),
                    vitals_data.get("blood_pressure"),
                    vitals_data.get("oxygen_saturation"),
                    vitals_data.get("temperature"),
                    recorded_at,
                    source,
                    vitals_data.get("notes"),
                ),
            )

            conn.execute(
                """
                INSERT INTO assessment_history (
                    patient_id, previous_priority, suggested_priority, rationale,
                    triggered_rules, missing_fields, conflict_flags, protocol_status,
                    ai_summary, extraction_mode, deterioration_flag,
                    is_clinically_validated, engine_version, reviewed_by, assessed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    patient_id,
                    None,
                    suggested_priority,
                    assessment_data.get("rationale", ""),
                    rules_json,
                    missing_json,
                    conflict_json,
                    assessment_data.get("protocol_status", "synthetic_demo_rules"),
                    ai_summary,
                    extraction_mode,
                    0,
                    1 if assessment_data.get("is_clinically_validated") else 0,
                    assessment_data.get("engine_version", "unknown"),
                    actor if staff_assigned else None,
                    assessment_data.get("assessed_at", now_iso),
                ),
            )

            event_type = "DEMO_PATIENT_SEEDED" if is_fictional_demo else "PATIENT_REGISTERED"
            self._insert_audit(
                conn=conn,
                event_type=event_type,
                actor=actor,
                patient_id=patient_id,
                details=(
                    f"Registered {patient_id}. Suggested: '{suggested_priority}'. "
                    f"Missing: {len(missing_fields)}, Conflicts: {len(conflict_flags)}."
                ),
                metadata={
                    "suggested_priority": suggested_priority,
                    "missing_fields": missing_fields,
                    "conflict_flags": conflict_flags,
                    "extraction_mode": extraction_mode,
                    "is_fictional_demo": is_fictional_demo,
                },
                created_at=now_iso,
            )

            if extraction_result and not is_fictional_demo:
                ext_event = (
                    "EXTRACTION_COMPLETED"
                    if extraction_result.get("extraction_mode") == "gemini"
                    else "EXTRACTION_FALLBACK"
                )
                reason = extraction_result.get("fallback_reason")
                ext_detail = (
                    f"Structured extraction completed via {extraction_result.get('model_used')}."
                    if ext_event == "EXTRACTION_COMPLETED"
                    else f"Used deterministic extraction fallback ({reason})."
                )
                self._insert_audit(
                    conn=conn,
                    event_type=ext_event,
                    actor="ExtractionAgent",
                    patient_id=patient_id,
                    details=ext_detail,
                    metadata={
                        "model_used": extraction_result.get("model_used"),
                        "fallback_reason": reason,
                    },
                    created_at=now_iso,
                )

            if not is_fictional_demo:
                self._insert_audit(
                    conn=conn,
                    event_type="ASSESSMENT_CREATED",
                    actor="TriageEngine",
                    patient_id=patient_id,
                    details=(
                        f"Rule-engine suggestion for {patient_id}: '{suggested_priority}' "
                        f"({assessment_data.get('protocol_status')})."
                    ),
                    metadata={
                        "suggested_priority": suggested_priority,
                        "triggered_rules": [r.get("rule_id") for r in triggered_rules],
                        "is_clinically_validated": bool(assessment_data.get("is_clinically_validated")),
                    },
                    created_at=now_iso,
                )

        return patient_id

    def record_reassessment(
        self,
        patient_id: str,
        vitals_data: dict[str, Any],
        assessment_data: dict[str, Any],
        deterioration_info: dict[str, Any] | None = None,
        extraction_result: dict[str, Any] | None = None,
        updated_patient_fields: dict[str, Any] | None = None,
        actor: str = "Triage Staff",
        override_priority: str | None = None,
        override_reason: str | None = None,
        accept_suggestion: bool = False,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Append new vitals & assessment; request staff review on deterioration/conflicts."""
        now_iso = _utc_now_iso()
        missing_fields = assessment_data.get("missing_fields", [])
        conflict_flags = assessment_data.get("conflict_flags", [])
        triggered_rules = assessment_data.get("triggered_rules", [])
        missing_json = json.dumps(missing_fields, ensure_ascii=False)
        conflict_json = json.dumps(conflict_flags, ensure_ascii=False)
        rules_json = json.dumps(triggered_rules, ensure_ascii=False)

        det = deterioration_info or {}
        det_flag = 1 if det.get("deterioration_detected") else 0
        det_note = det.get("summary") if det_flag else None

        suggested_priority = assessment_data.get("suggested_priority", PRIORITY_PENDING)

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM patients WHERE patient_id = ?",
                (patient_id,),
            ).fetchone()
            if existing is None:
                raise ValueError(f"Patient '{patient_id}' not found.")

            previous_priority = existing["current_priority"]
            previous_suggested = existing["suggested_priority"] or previous_priority
            fields = updated_patient_fields or {}

            # Human-in-the-loop priority control:
            # - If staff explicitly overrides with a reason -> apply override & clear review flag.
            # - If staff explicitly accepts the new suggestion -> apply suggested_priority & clear review flag.
            # - Otherwise -> keep current queue priority until staff reviews if deterioration/conflicts exist,
            #   or flag for staff review with the new suggested_priority prominently shown.
            if override_priority and override_reason:
                next_active_priority = override_priority
                review_status = "override_applied"
                requires_review = 0
                reviewed_by = actor
                det_flag_stored = 0
            elif accept_suggestion:
                next_active_priority = suggested_priority
                review_status = "reviewed"
                requires_review = 0
                reviewed_by = actor
                det_flag_stored = 0
            else:
                next_active_priority = previous_priority
                if det_flag:
                    review_status = "deterioration_review_needed"
                    requires_review = 1
                elif suggested_priority != previous_priority or conflict_flags:
                    review_status = "pending_review"
                    requires_review = 1
                else:
                    review_status = existing["review_status"]
                    requires_review = existing["requires_staff_review"]
                reviewed_by = None
                det_flag_stored = det_flag

            ai_summary = (
                (extraction_result or {}).get("concise_summary")
                or existing["ai_summary"]
            )
            extraction_mode = (
                (extraction_result or {}).get("extraction_mode")
                or existing["extraction_mode"]
            )
            extracted_json = (
                json.dumps(extraction_result.get("structured_data", {}), ensure_ascii=False)
                if extraction_result and extraction_result.get("structured_data") is not None
                else existing["extracted_json"]
            )

            conn.execute(
                """
                UPDATE patients
                SET age = ?,
                    chief_complaint = ?,
                    symptoms = ?,
                    medical_history = ?,
                    arrival_time = ?,
                    current_priority = ?,
                    suggested_priority = ?,
                    missing_fields = ?,
                    conflict_flags = ?,
                    ai_summary = ?,
                    extracted_json = ?,
                    extraction_mode = ?,
                    review_status = ?,
                    requires_staff_review = ?,
                    deterioration_flag = ?,
                    deterioration_note = ?,
                    updated_at = ?
                WHERE patient_id = ?
                """,
                (
                    fields.get("age", existing["age"]),
                    fields.get("chief_complaint", existing["chief_complaint"]),
                    fields.get("symptoms", existing["symptoms"]),
                    fields.get("medical_history", existing["medical_history"]),
                    fields.get("arrival_time", existing["arrival_time"]),
                    next_active_priority,
                    suggested_priority,
                    missing_json,
                    conflict_json,
                    ai_summary,
                    extracted_json,
                    extraction_mode,
                    review_status,
                    requires_review,
                    det_flag_stored,
                    det_note,
                    now_iso,
                    patient_id,
                ),
            )

            conn.execute(
                """
                INSERT INTO vital_readings (
                    patient_id, heart_rate, blood_pressure, oxygen_saturation,
                    temperature, recorded_at, source, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    patient_id,
                    vitals_data.get("heart_rate"),
                    vitals_data.get("blood_pressure"),
                    vitals_data.get("oxygen_saturation"),
                    vitals_data.get("temperature"),
                    vitals_data.get("recorded_at") or now_iso,
                    "reassessment",
                    notes,
                ),
            )

            conn.execute(
                """
                INSERT INTO assessment_history (
                    patient_id, previous_priority, suggested_priority, rationale,
                    triggered_rules, missing_fields, conflict_flags, protocol_status,
                    ai_summary, extraction_mode, deterioration_flag,
                    is_clinically_validated, engine_version, reviewed_by, assessed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    patient_id,
                    previous_suggested,
                    suggested_priority,
                    assessment_data.get("rationale", ""),
                    rules_json,
                    missing_json,
                    conflict_json,
                    assessment_data.get("protocol_status", "synthetic_demo_rules"),
                    ai_summary,
                    extraction_mode,
                    det_flag,
                    1 if assessment_data.get("is_clinically_validated") else 0,
                    assessment_data.get("engine_version", "unknown"),
                    reviewed_by,
                    assessment_data.get("assessed_at", now_iso),
                ),
            )

            if override_priority and override_reason:
                conn.execute(
                    """
                    INSERT INTO staff_overrides (
                        patient_id, previous_priority, new_priority,
                        staff_id, reason, overridden_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        patient_id,
                        previous_priority,
                        override_priority,
                        actor,
                        override_reason.strip(),
                        now_iso,
                    ),
                )
                self._insert_audit(
                    conn=conn,
                    event_type="STAFF_OVERRIDE",
                    actor=actor,
                    patient_id=patient_id,
                    details=(
                        f"Override during reassessment: '{previous_priority}' → '{override_priority}'. "
                        f"Reason: {override_reason.strip()}"
                    ),
                    metadata={
                        "previous_priority": previous_priority,
                        "new_priority": override_priority,
                        "engine_suggested": suggested_priority,
                        "reason": override_reason.strip(),
                    },
                    created_at=now_iso,
                )
            elif accept_suggestion:
                self._insert_audit(
                    conn=conn,
                    event_type="RECOMMENDATION_ACCEPTED",
                    actor=actor,
                    patient_id=patient_id,
                    details=(
                        f"Staff accepted reassessment suggestion '{suggested_priority}' "
                        f"(previous queue tier: '{previous_priority}')."
                    ),
                    metadata={
                        "previous_priority": previous_priority,
                        "accepted_priority": suggested_priority,
                    },
                    created_at=now_iso,
                )

            if det_flag:
                self._insert_audit(
                    conn=conn,
                    event_type="DETERIORATION_ALERT",
                    actor="MonitoringAgent",
                    patient_id=patient_id,
                    details=f"Potential deterioration flagged for {patient_id}: {det_note}",
                    metadata={
                        "previous_suggested": previous_suggested,
                        "new_suggested": suggested_priority,
                        "reasons": det.get("reasons", []),
                    },
                    created_at=now_iso,
                )
                if requires_review:
                    self._insert_audit(
                        conn=conn,
                        event_type="STAFF_REVIEW_REQUESTED",
                        actor="MonitoringAgent",
                        patient_id=patient_id,
                        details=(
                            f"Staff review requested for {patient_id} before updating active queue "
                            f"from '{previous_priority}' to '{suggested_priority}'."
                        ),
                        created_at=now_iso,
                    )

            self._insert_audit(
                conn=conn,
                event_type="REASSESSMENT_COMPLETED",
                actor=actor,
                patient_id=patient_id,
                details=(
                    f"Reassessment completed for {patient_id}. Previous: '{previous_suggested}', "
                    f"New suggestion: '{suggested_priority}', Active queue tier: '{next_active_priority}'."
                ),
                metadata={
                    "previous_priority": previous_priority,
                    "previous_suggested": previous_suggested,
                    "new_suggested": suggested_priority,
                    "active_priority": next_active_priority,
                    "review_status": review_status,
                    "deterioration_detected": bool(det_flag),
                },
                created_at=now_iso,
            )

        return {
            "active_priority": next_active_priority,
            "suggested_priority": suggested_priority,
            "review_status": review_status,
            "requires_staff_review": bool(requires_review),
        }

    def accept_recommendation(
        self,
        patient_id: str,
        staff_id: str,
        notes: str | None = None,
    ) -> dict[str, str]:
        """Human-in-the-loop approval applying suggested_priority to active queue."""
        cleaned_staff = staff_id.strip()
        if not cleaned_staff:
            raise ValueError("Staff ID is required to approve a recommendation.")

        now_iso = _utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT current_priority, suggested_priority FROM patients WHERE patient_id = ?",
                (patient_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Patient '{patient_id}' not found.")

            previous = row["current_priority"]
            suggested = row["suggested_priority"] or previous

            conn.execute(
                """
                UPDATE patients
                SET current_priority = ?,
                    review_status = 'reviewed',
                    requires_staff_review = 0,
                    deterioration_flag = 0,
                    updated_at = ?
                WHERE patient_id = ?
                """,
                (suggested, now_iso, patient_id),
            )
            self._insert_audit(
                conn=conn,
                event_type="RECOMMENDATION_ACCEPTED",
                actor=cleaned_staff,
                patient_id=patient_id,
                details=(
                    f"Staff approved suggestion for {patient_id}: '{previous}' → '{suggested}'. "
                    f"Note: {notes.strip() if notes else 'None'}"
                ),
                metadata={"previous_priority": previous, "approved_priority": suggested},
                created_at=now_iso,
            )
        return {"previous_priority": previous, "approved_priority": suggested}

    def update_priority_override(
        self,
        patient_id: str,
        new_priority: str,
        staff_id: str,
        reason: str,
    ) -> None:
        """Record an explicit staff override of a patient's priority tier."""
        cleaned_staff = staff_id.strip()
        cleaned_reason = reason.strip()
        if not cleaned_staff:
            raise ValueError("Staff ID is required for an override.")
        if not cleaned_reason:
            raise ValueError("A rationale / reason is required for an override.")

        now_iso = _utc_now_iso()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT current_priority, suggested_priority FROM patients WHERE patient_id = ?",
                (patient_id,),
            ).fetchone()
            if existing is None:
                raise ValueError(f"Patient '{patient_id}' not found.")

            previous_priority = existing["current_priority"]
            conn.execute(
                """
                UPDATE patients
                SET current_priority = ?,
                    review_status = 'override_applied',
                    requires_staff_review = 0,
                    deterioration_flag = 0,
                    updated_at = ?
                WHERE patient_id = ?
                """,
                (new_priority, now_iso, patient_id),
            )

            conn.execute(
                """
                INSERT INTO staff_overrides (
                    patient_id, previous_priority, new_priority,
                    staff_id, reason, overridden_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    patient_id,
                    previous_priority,
                    new_priority,
                    cleaned_staff,
                    cleaned_reason,
                    now_iso,
                ),
            )

            self._insert_audit(
                conn=conn,
                event_type="STAFF_OVERRIDE",
                actor=cleaned_staff,
                patient_id=patient_id,
                details=(
                    f"Manual override for {patient_id}: '{previous_priority}' → '{new_priority}'. "
                    f"Reason: {cleaned_reason}"
                ),
                metadata={
                    "previous_priority": previous_priority,
                    "new_priority": new_priority,
                    "engine_suggested": existing["suggested_priority"],
                    "reason": cleaned_reason,
                },
                created_at=now_iso,
            )

    def correct_patient_details(
        self,
        patient_id: str,
        updated_fields: dict[str, Any],
        assessment_data: dict[str, Any],
        extraction_result: dict[str, Any] | None,
        staff_id: str,
        reason: str,
    ) -> dict[str, Any]:
        """Apply human corrections to patient fields with full field-level audit diff."""
        cleaned_staff = staff_id.strip()
        cleaned_reason = reason.strip()
        if not cleaned_staff:
            raise ValueError("Staff ID is required to correct patient information.")
        if not cleaned_reason:
            raise ValueError("A reason is required when correcting patient information.")

        now_iso = _utc_now_iso()
        missing_fields = assessment_data.get("missing_fields", [])
        conflict_flags = assessment_data.get("conflict_flags", [])
        triggered_rules = assessment_data.get("triggered_rules", [])

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM patients WHERE patient_id = ?",
                (patient_id,),
            ).fetchone()
            if existing is None:
                raise ValueError(f"Patient '{patient_id}' not found.")

            diff: dict[str, dict[str, Any]] = {}
            editable = ("age", "chief_complaint", "symptoms", "medical_history", "arrival_time")
            new_vals: dict[str, Any] = {}
            for key in editable:
                old_v = existing[key]
                new_v = updated_fields.get(key, old_v)
                new_vals[key] = new_v
                if old_v != new_v:
                    diff[key] = {"old": old_v, "new": new_v}

            suggested_priority = assessment_data.get("suggested_priority", existing["suggested_priority"])
            ai_summary = (
                (extraction_result or {}).get("concise_summary") or existing["ai_summary"]
            )
            extraction_mode = (
                (extraction_result or {}).get("extraction_mode") or existing["extraction_mode"]
            )
            extracted_json = (
                json.dumps(extraction_result.get("structured_data", {}), ensure_ascii=False)
                if extraction_result and extraction_result.get("structured_data") is not None
                else existing["extracted_json"]
            )

            requires_review = 1 if (suggested_priority != existing["current_priority"] or conflict_flags) else existing["requires_staff_review"]
            review_status = "pending_review" if requires_review else existing["review_status"]

            conn.execute(
                """
                UPDATE patients
                SET age = ?, chief_complaint = ?, symptoms = ?, medical_history = ?,
                    arrival_time = ?, suggested_priority = ?, missing_fields = ?,
                    conflict_flags = ?, ai_summary = ?, extracted_json = ?,
                    extraction_mode = ?, review_status = ?, requires_staff_review = ?,
                    updated_at = ?
                WHERE patient_id = ?
                """,
                (
                    new_vals["age"],
                    new_vals["chief_complaint"],
                    new_vals["symptoms"],
                    new_vals["medical_history"],
                    new_vals["arrival_time"],
                    suggested_priority,
                    json.dumps(missing_fields, ensure_ascii=False),
                    json.dumps(conflict_flags, ensure_ascii=False),
                    ai_summary,
                    extracted_json,
                    extraction_mode,
                    review_status,
                    requires_review,
                    now_iso,
                    patient_id,
                ),
            )

            conn.execute(
                """
                INSERT INTO assessment_history (
                    patient_id, previous_priority, suggested_priority, rationale,
                    triggered_rules, missing_fields, conflict_flags, protocol_status,
                    ai_summary, extraction_mode, deterioration_flag,
                    is_clinically_validated, engine_version, reviewed_by, assessed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    patient_id,
                    existing["suggested_priority"] or existing["current_priority"],
                    suggested_priority,
                    f"Post-correction evaluation (by {cleaned_staff}): {assessment_data.get('rationale', '')}",
                    json.dumps(triggered_rules, ensure_ascii=False),
                    json.dumps(missing_fields, ensure_ascii=False),
                    json.dumps(conflict_flags, ensure_ascii=False),
                    assessment_data.get("protocol_status", "synthetic_demo_rules"),
                    ai_summary,
                    extraction_mode,
                    0,
                    1 if assessment_data.get("is_clinically_validated") else 0,
                    assessment_data.get("engine_version", "unknown"),
                    cleaned_staff,
                    now_iso,
                ),
            )

            changed_keys = ", ".join(diff.keys()) if diff else "no field changes"
            self._insert_audit(
                conn=conn,
                event_type="PATIENT_RECORD_UPDATED",
                actor=cleaned_staff,
                patient_id=patient_id,
                details=(
                    f"Corrected patient details ({changed_keys}). Reason: {cleaned_reason}"
                ),
                metadata={"diff": diff, "reason": cleaned_reason, "new_suggested": suggested_priority},
                created_at=now_iso,
            )

        return {"diff": diff, "suggested_priority": suggested_priority}

    def get_patient(self, patient_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    p.*,
                    v.heart_rate,
                    v.blood_pressure,
                    v.oxygen_saturation,
                    v.temperature,
                    v.recorded_at AS vitals_recorded_at,
                    v.source AS vitals_source,
                    v.notes AS vitals_notes
                FROM patients p
                LEFT JOIN vital_readings v
                    ON v.reading_id = (
                        SELECT vr.reading_id
                        FROM vital_readings vr
                        WHERE vr.patient_id = p.patient_id
                        ORDER BY vr.recorded_at DESC, vr.reading_id DESC
                        LIMIT 1
                    )
                WHERE p.patient_id = ?
                """,
                (patient_id,),
            ).fetchone()

        if row is None:
            return None
        record = dict(row)
        record["missing_fields"] = json.loads(record.get("missing_fields") or "[]")
        record["conflict_flags"] = json.loads(record.get("conflict_flags") or "[]")
        record["extracted_data"] = (
            json.loads(record["extracted_json"]) if record.get("extracted_json") else None
        )
        return record

    def get_all_patients_df(self) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT
                    p.patient_id,
                    p.age,
                    p.chief_complaint,
                    p.symptoms,
                    p.medical_history,
                    p.arrival_time,
                    p.current_priority,
                    p.suggested_priority,
                    p.missing_fields,
                    p.conflict_flags,
                    p.ai_summary,
                    p.extraction_mode,
                    p.review_status,
                    p.requires_staff_review,
                    p.deterioration_flag,
                    p.deterioration_note,
                    p.is_fictional_demo,
                    p.created_at,
                    p.updated_at,
                    v.heart_rate,
                    v.blood_pressure,
                    v.oxygen_saturation,
                    v.temperature,
                    v.recorded_at AS vitals_recorded_at,
                    a.rationale AS latest_rationale,
                    a.triggered_rules AS latest_triggered_rules,
                    a.protocol_status AS latest_protocol_status,
                    a.assessed_at AS latest_assessed_at
                FROM patients p
                LEFT JOIN vital_readings v
                    ON v.reading_id = (
                        SELECT vr.reading_id
                        FROM vital_readings vr
                        WHERE vr.patient_id = p.patient_id
                        ORDER BY vr.recorded_at DESC, vr.reading_id DESC
                        LIMIT 1
                    )
                LEFT JOIN assessment_history a
                    ON a.assessment_id = (
                        SELECT ah.assessment_id
                        FROM assessment_history ah
                        WHERE ah.patient_id = p.patient_id
                        ORDER BY ah.assessed_at DESC, ah.assessment_id DESC
                        LIMIT 1
                    )
                ORDER BY p.arrival_time ASC, p.patient_id ASC
                """,
                conn,
            )

        if not df.empty:
            df["missing_fields_list"] = df["missing_fields"].apply(
                lambda x: json.loads(x) if isinstance(x, str) and x else []
            )
            df["missing_count"] = df["missing_fields_list"].apply(len)
            df["conflict_flags_list"] = df["conflict_flags"].apply(
                lambda x: json.loads(x) if isinstance(x, str) and x else []
            )
            df["conflict_count"] = df["conflict_flags_list"].apply(len)
            df["triggered_rules_list"] = df["latest_triggered_rules"].apply(
                lambda x: json.loads(x) if isinstance(x, str) and x else []
            )
        else:
            df["missing_fields_list"] = []
            df["missing_count"] = []
            df["conflict_flags_list"] = []
            df["conflict_count"] = []
            df["triggered_rules_list"] = []
        return df

    def get_vital_history_df(self, patient_id: str) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT reading_id, patient_id, heart_rate, blood_pressure,
                       oxygen_saturation, temperature, recorded_at, source, notes
                FROM vital_readings
                WHERE patient_id = ?
                ORDER BY recorded_at DESC, reading_id DESC
                """,
                conn,
                params=(patient_id,),
            )

    def get_assessment_history_df(self, patient_id: str | None = None) -> pd.DataFrame:
        with self._connect() as conn:
            if patient_id:
                return pd.read_sql_query(
                    """
                    SELECT assessment_id, patient_id, previous_priority, suggested_priority,
                           protocol_status, extraction_mode, deterioration_flag,
                           reviewed_by, rationale, missing_fields, conflict_flags, assessed_at
                    FROM assessment_history
                    WHERE patient_id = ?
                    ORDER BY assessed_at DESC, assessment_id DESC
                    """,
                    conn,
                    params=(patient_id,),
                )
            return pd.read_sql_query(
                """
                SELECT assessment_id, patient_id, previous_priority, suggested_priority,
                       protocol_status, extraction_mode, deterioration_flag,
                       reviewed_by, rationale, missing_fields, conflict_flags, assessed_at
                FROM assessment_history
                ORDER BY assessed_at DESC, assessment_id DESC
                """,
                conn,
            )

    def get_staff_overrides_df(self, patient_id: str | None = None) -> pd.DataFrame:
        with self._connect() as conn:
            if patient_id:
                return pd.read_sql_query(
                    """
                    SELECT override_id, patient_id, previous_priority, new_priority,
                           staff_id, reason, overridden_at
                    FROM staff_overrides
                    WHERE patient_id = ?
                    ORDER BY overridden_at DESC, override_id DESC
                    """,
                    conn,
                    params=(patient_id,),
                )
            return pd.read_sql_query(
                """
                SELECT override_id, patient_id, previous_priority, new_priority,
                       staff_id, reason, overridden_at
                FROM staff_overrides
                ORDER BY overridden_at DESC, override_id DESC
                """,
                conn,
            )

    def get_audit_logs_df(
        self,
        limit: int = 250,
        patient_id: str | None = None,
        event_type: str | None = None,
    ) -> pd.DataFrame:
        clauses: list[str] = []
        params: list[Any] = []
        if patient_id and patient_id.strip():
            clauses.append("patient_id = ?")
            params.append(patient_id.strip())
        if event_type and event_type != "All":
            clauses.append("event_type = ?")
            params.append(event_type)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._connect() as conn:
            return pd.read_sql_query(
                f"""
                SELECT log_id, event_type, patient_id, actor, details, created_at
                FROM audit_logs
                {where_sql}
                ORDER BY created_at DESC, log_id DESC
                LIMIT ?
                """,
                conn,
                params=params,
            )

    def get_distinct_event_types(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT event_type FROM audit_logs ORDER BY event_type ASC"
            ).fetchall()
        return [row["event_type"] for row in rows]

    def get_dashboard_metrics(self) -> dict[str, int]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN current_priority = ? THEN 1 ELSE 0 END) AS immediate,
                    SUM(CASE WHEN current_priority = ? THEN 1 ELSE 0 END) AS urgent,
                    SUM(CASE WHEN current_priority = ? THEN 1 ELSE 0 END) AS non_urgent,
                    SUM(CASE WHEN current_priority = ? THEN 1 ELSE 0 END) AS pending,
                    SUM(CASE WHEN missing_fields != '[]' THEN 1 ELSE 0 END) AS incomplete,
                    SUM(CASE WHEN requires_staff_review = 1 THEN 1 ELSE 0 END) AS review_needed,
                    SUM(CASE WHEN deterioration_flag = 1 THEN 1 ELSE 0 END) AS deterioration_alerts
                FROM patients
                """,
                (
                    PRIORITY_IMMEDIATE,
                    PRIORITY_URGENT,
                    PRIORITY_NON_URGENT,
                    PRIORITY_PENDING,
                ),
            ).fetchone()

        return {
            "total": int(row["total"] or 0),
            "immediate": int(row["immediate"] or 0),
            "urgent": int(row["urgent"] or 0),
            "non_urgent": int(row["non_urgent"] or 0),
            "pending": int(row["pending"] or 0),
            "incomplete": int(row["incomplete"] or 0),
            "review_needed": int(row["review_needed"] or 0),
            "deterioration_alerts": int(row["deterioration_alerts"] or 0),
        }

    def clear_all_data(self, actor: str = "System Admin") -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM staff_overrides")
            conn.execute("DELETE FROM assessment_history")
            conn.execute("DELETE FROM vital_readings")
            conn.execute("DELETE FROM patients")
            self._insert_audit(
                conn=conn,
                event_type="WORKSPACE_RESET",
                actor=actor,
                patient_id=None,
                details="Cleared patient records, vitals, assessments, and overrides.",
            )
