"""Independent rule-based triage engine for TRIAGEFLOW AI.

Safety & architecture guarantees:
- Completely independent from Google Gemini / LLM modules (no LLM imports).
- Does NOT perform medical diagnosis.
- Uses ONLY clearly labeled SYNTHETIC DEMONSTRATION RULES unless a healthcare
  institution supplies a clinically validated protocol configuration.
- Flags incomplete fields, conflicting information, and potential data-entry
  anomalies for qualified human review.
- Produces explainable suggestions; final prioritisation remains under human
  supervision.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ENGINE_VERSION = "0.2.0-synthetic-demo-protocol"

PRIORITY_IMMEDIATE = "Immediate Review"
PRIORITY_URGENT = "Urgent Review"
PRIORITY_NON_URGENT = "Non-Urgent"
PRIORITY_PENDING = "Pending Review"

PRIORITY_OPTIONS: list[str] = [
    PRIORITY_IMMEDIATE,
    PRIORITY_URGENT,
    PRIORITY_NON_URGENT,
    PRIORITY_PENDING,
]

PRIORITY_RANK: dict[str, int] = {
    PRIORITY_IMMEDIATE: 1,
    PRIORITY_URGENT: 2,
    PRIORITY_NON_URGENT: 3,
    PRIORITY_PENDING: 4,
}

REQUIRED_INTAKE_FIELDS: dict[str, str] = {
    "patient_id": "Patient ID",
    "age": "Age",
    "chief_complaint": "Chief Complaint",
    "symptoms": "Symptoms",
    "heart_rate": "Heart Rate",
    "blood_pressure": "Blood Pressure",
    "oxygen_saturation": "Oxygen Saturation",
    "temperature": "Temperature",
    "medical_history": "Medical History",
    "arrival_time": "Arrival Time",
}

SAFETY_DISCLAIMER = (
    "Decision-support prototype only. TRIAGEFLOW AI does not provide medical "
    "diagnosis. Automated suggestions below use SYNTHETIC DEMONSTRATION RULES "
    "(not clinically validated guidelines). All clinical prioritisation decisions "
    "must be reviewed and approved by qualified emergency staff."
)

BP_PATTERN = re.compile(r"^\s*(\d{2,3})\s*/\s*(\d{2,3})\s*$")


@dataclass(frozen=True)
class ProtocolRule:
    """Single declarative rule inside a configurable triage protocol."""

    rule_id: str
    tier: str
    label: str
    description: str
    field_name: str
    operator: str  # "lt", "lte", "gt", "gte", "keywords_any", "systolic_lt", "systolic_gte"
    threshold: float | list[str]
    synthetic: bool = True


@dataclass(frozen=True)
class ProtocolConfig:
    """Configurable triage protocol definition.

    Hospitals can load an externally approved, clinically validated protocol via
    `load_protocol_from_dict` or `load_protocol_from_json`.
    """

    protocol_name: str = "SYNTHETIC-DEMO-v1 (Non-Clinical Demonstration Only)"
    protocol_version: str = "1.0-demo"
    is_clinically_validated: bool = False
    rules: list[ProtocolRule] = field(default_factory=list)
    # Synthetic delta thresholds used solely to demonstrate reassessment alerts.
    deterioration_deltas: dict[str, float] = field(default_factory=dict)


def build_synthetic_demo_protocol() -> ProtocolConfig:
    """Return the documented SYNTHETIC DEMONSTRATION protocol.

    WARNING: These values are illustrative placeholders strictly for hackathon
    software demonstration and are NOT clinically validated triage thresholds.
    """
    rules = [
        ProtocolRule(
            rule_id="DEMO-SPO2-01",
            tier=PRIORITY_IMMEDIATE,
            label="Demo low oxygen reading",
            description="SYNTHETIC DEMO RULE: SpO2 below demo value 92% triggers Immediate Review suggestion.",
            field_name="oxygen_saturation",
            operator="lt",
            threshold=92.0,
            synthetic=True,
        ),
        ProtocolRule(
            rule_id="DEMO-HR-01",
            tier=PRIORITY_IMMEDIATE,
            label="Demo elevated heart-rate reading",
            description="SYNTHETIC DEMO RULE: Heart rate at or above demo value 125 bpm triggers Immediate Review suggestion.",
            field_name="heart_rate",
            operator="gte",
            threshold=125.0,
            synthetic=True,
        ),
        ProtocolRule(
            rule_id="DEMO-BP-01",
            tier=PRIORITY_IMMEDIATE,
            label="Demo low systolic blood pressure",
            description="SYNTHETIC DEMO RULE: Systolic BP below demo value 90 mmHg triggers Immediate Review suggestion.",
            field_name="blood_pressure",
            operator="systolic_lt",
            threshold=90.0,
            synthetic=True,
        ),
        ProtocolRule(
            rule_id="DEMO-SYM-01",
            tier=PRIORITY_IMMEDIATE,
            label="Demo high-attention symptom phrase",
            description="SYNTHETIC DEMO RULE: Complaint/symptoms mention high-attention demo phrases.",
            field_name="combined_text",
            operator="keywords_any",
            threshold=[
                "chest discomfort",
                "chest pressure",
                "chest pain",
                "unresponsive",
                "difficulty speaking",
                "shortness of breath",
                "severe bleeding",
            ],
            synthetic=True,
        ),
        ProtocolRule(
            rule_id="DEMO-SPO2-02",
            tier=PRIORITY_URGENT,
            label="Demo borderline oxygen reading",
            description="SYNTHETIC DEMO RULE: SpO2 between demo values 92% and 94% triggers Urgent Review suggestion.",
            field_name="oxygen_saturation",
            operator="lte",
            threshold=94.0,
            synthetic=True,
        ),
        ProtocolRule(
            rule_id="DEMO-HR-02",
            tier=PRIORITY_URGENT,
            label="Demo moderately elevated heart rate",
            description="SYNTHETIC DEMO RULE: Heart rate at or above demo value 100 bpm triggers Urgent Review suggestion.",
            field_name="heart_rate",
            operator="gte",
            threshold=100.0,
            synthetic=True,
        ),
        ProtocolRule(
            rule_id="DEMO-TEMP-01",
            tier=PRIORITY_URGENT,
            label="Demo elevated temperature reading",
            description="SYNTHETIC DEMO RULE: Temperature at or above demo value 38.0 C triggers Urgent Review suggestion.",
            field_name="temperature",
            operator="gte",
            threshold=38.0,
            synthetic=True,
        ),
        ProtocolRule(
            rule_id="DEMO-BP-02",
            tier=PRIORITY_URGENT,
            label="Demo elevated systolic blood pressure",
            description="SYNTHETIC DEMO RULE: Systolic BP at or above demo value 160 mmHg triggers Urgent Review suggestion.",
            field_name="blood_pressure",
            operator="systolic_gte",
            threshold=160.0,
            synthetic=True,
        ),
        ProtocolRule(
            rule_id="DEMO-SYM-02",
            tier=PRIORITY_URGENT,
            label="Demo moderate-attention symptom phrase",
            description="SYNTHETIC DEMO RULE: Complaint/symptoms mention urgent-demo phrases.",
            field_name="combined_text",
            operator="keywords_any",
            threshold=[
                "abdominal pain",
                "laceration",
                "dizziness",
                "persistent vomiting",
                "wheezing",
                "confusion",
            ],
            synthetic=True,
        ),
    ]
    return ProtocolConfig(
        protocol_name="SYNTHETIC-DEMO-v1 (Non-Clinical Demonstration Only)",
        protocol_version="1.0-demo",
        is_clinically_validated=False,
        rules=rules,
        deterioration_deltas={
            "heart_rate_increase": 15.0,
            "oxygen_saturation_drop": 3.0,
            "temperature_increase": 1.0,
            "systolic_bp_drop": 20.0,
        },
    )


DEFAULT_SYNTHETIC_PROTOCOL = build_synthetic_demo_protocol()


def load_protocol_from_dict(data: Mapping[str, Any]) -> ProtocolConfig:
    """Instantiate a ProtocolConfig from a dictionary (for external protocols)."""
    rules = [
        ProtocolRule(
            rule_id=str(item["rule_id"]),
            tier=validate_priority_label(str(item["tier"])),
            label=str(item["label"]),
            description=str(item.get("description", "")),
            field_name=str(item["field_name"]),
            operator=str(item["operator"]),
            threshold=item["threshold"],
            synthetic=bool(item.get("synthetic", False)),
        )
        for item in data.get("rules", [])
    ]
    return ProtocolConfig(
        protocol_name=str(data.get("protocol_name", "Custom Protocol")),
        protocol_version=str(data.get("protocol_version", "1.0")),
        is_clinically_validated=bool(data.get("is_clinically_validated", False)),
        rules=rules,
        deterioration_deltas=dict(data.get("deterioration_deltas", {})),
    )


def load_protocol_from_json(path: str | Path) -> ProtocolConfig:
    """Load a configurable protocol JSON file from disk."""
    with Path(path).open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return load_protocol_from_dict(payload)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    return False


def parse_blood_pressure(bp_value: Any) -> tuple[int | None, int | None]:
    """Parse 'SYS/DIA' string into integers; return (None, None) if invalid/missing."""
    if not bp_value or not isinstance(bp_value, str):
        return None, None
    match = BP_PATTERN.match(bp_value)
    if not match:
        return None, None
    return int(match.group(1)), int(match.group(2))


def identify_missing_fields(patient_record: Mapping[str, Any]) -> list[str]:
    """Identify missing or blank intake fields using human-readable labels."""
    return [
        label
        for key, label in REQUIRED_INTAKE_FIELDS.items()
        if _is_missing(patient_record.get(key))
    ]


def compute_completeness_ratio(patient_record: Mapping[str, Any]) -> float:
    """Return fraction of standard intake fields populated (0.0 to 1.0)."""
    total = len(REQUIRED_INTAKE_FIELDS)
    if total == 0:
        return 1.0
    missing_count = len(identify_missing_fields(patient_record))
    return max(0.0, (total - missing_count) / total)


def validate_priority_label(priority: str | None) -> str:
    """Normalize a priority label, raising ValueError for unsupported labels."""
    if priority is None or priority.strip() == "":
        return PRIORITY_PENDING
    cleaned = priority.strip()
    if cleaned not in PRIORITY_RANK:
        raise ValueError(
            f"Unsupported priority '{cleaned}'. Expected one of: {', '.join(PRIORITY_OPTIONS)}"
        )
    return cleaned


def priority_rank_value(priority: str | None) -> int:
    """Return numeric sort rank for a priority tier (lower sorts earlier)."""
    if not priority:
        return PRIORITY_RANK[PRIORITY_PENDING]
    return PRIORITY_RANK.get(priority, PRIORITY_RANK[PRIORITY_PENDING])


def detect_conflicts_and_flags(
    patient_record: Mapping[str, Any],
    extracted_data: Mapping[str, Any] | None = None,
) -> list[str]:
    """Flag potential data-entry anomalies or conflicting information."""
    flags: list[str] = []

    age = patient_record.get("age")
    if age is not None:
        try:
            age_num = float(age)
            if age_num < 0 or age_num > 130:
                flags.append(f"Implausible age entry ({age}); please verify.")
        except (TypeError, ValueError):
            flags.append(f"Non-numeric age entry ({age}).")

    hr = patient_record.get("heart_rate")
    if hr is not None:
        try:
            hr_num = float(hr)
            if hr_num <= 0 or hr_num > 300:
                flags.append(f"Heart rate entry ({hr}) outside expected entry bounds; verify reading.")
        except (TypeError, ValueError):
            flags.append(f"Non-numeric heart rate entry ({hr}).")

    spo2 = patient_record.get("oxygen_saturation")
    if spo2 is not None:
        try:
            spo2_num = float(spo2)
            if spo2_num <= 0 or spo2_num > 100:
                flags.append(f"Oxygen saturation entry ({spo2}%) invalid (must be 0-100%); verify reading.")
        except (TypeError, ValueError):
            flags.append(f"Non-numeric oxygen saturation entry ({spo2}).")

    temp = patient_record.get("temperature")
    if temp is not None:
        try:
            temp_num = float(temp)
            if temp_num < 25 or temp_num > 46:
                flags.append(f"Temperature entry ({temp} C) outside expected entry bounds; verify unit/reading.")
        except (TypeError, ValueError):
            flags.append(f"Non-numeric temperature entry ({temp}).")

    bp_raw = patient_record.get("blood_pressure")
    if not _is_missing(bp_raw):
        sys_bp, dia_bp = parse_blood_pressure(str(bp_raw))
        if sys_bp is None or dia_bp is None:
            flags.append(f"Blood pressure '{bp_raw}' does not match SYS/DIA format (e.g., 120/80).")
        elif sys_bp <= dia_bp:
            flags.append(f"Blood pressure '{bp_raw}' has systolic <= diastolic; verify cuff reading.")

    # Cross-check structured fields vs extracted free-text mentions
    if extracted_data:
        mentioned = extracted_data.get("mentioned_vitals") or {}
        if mentioned.get("heart_rate") is not None and hr is not None:
            try:
                if abs(float(mentioned["heart_rate"]) - float(hr)) >= 5:
                    flags.append(
                        f"Conflict: structured HR ({hr} bpm) differs from note mention ({mentioned['heart_rate']} bpm)."
                    )
            except (TypeError, ValueError):
                pass
        if mentioned.get("oxygen_saturation") is not None and spo2 is not None:
            try:
                if abs(float(mentioned["oxygen_saturation"]) - float(spo2)) >= 2:
                    flags.append(
                        f"Conflict: structured SpO2 ({spo2}%) differs from note mention ({mentioned['oxygen_saturation']}%)."
                    )
            except (TypeError, ValueError):
                pass
        if mentioned.get("blood_pressure") and not _is_missing(bp_raw):
            if str(mentioned["blood_pressure"]).replace(" ", "") != str(bp_raw).replace(" ", ""):
                flags.append(
                    f"Conflict: structured BP ({bp_raw}) differs from note mention ({mentioned['blood_pressure']})."
                )
        if _is_missing(patient_record.get("chief_complaint")) and extracted_data.get("normalized_complaint"):
            flags.append(
                "Note contains complaint text while Chief Complaint field is blank — confirm structured field."
            )

    return flags


def _evaluate_rule(rule: ProtocolRule, record: Mapping[str, Any], combined_text: str) -> str | None:
    """Evaluate a single declarative rule; return human explanation if matched."""
    op = rule.operator

    if op == "keywords_any" and isinstance(rule.threshold, list):
        matched_terms = [kw for kw in rule.threshold if kw.lower() in combined_text]
        if matched_terms:
            prefix = "SYNTHETIC DEMO RULE" if rule.synthetic else "Protocol Rule"
            return (
                f"[{rule.rule_id}] {prefix} — {rule.label}: matched term(s) "
                f"{', '.join(matched_terms)}."
            )
        return None

    if rule.field_name == "blood_pressure":
        sys_bp, _ = parse_blood_pressure(record.get("blood_pressure"))
        if sys_bp is None:
            return None
        val = float(sys_bp)
        target = float(rule.threshold)  # type: ignore[arg-type]
        prefix = "SYNTHETIC DEMO RULE" if rule.synthetic else "Protocol Rule"
        if op == "systolic_lt" and val < target:
            return f"[{rule.rule_id}] {prefix} — {rule.label}: systolic BP {int(val)} < demo {int(target)} mmHg."
        if op == "systolic_gte" and val >= target:
            return f"[{rule.rule_id}] {prefix} — {rule.label}: systolic BP {int(val)} >= demo {int(target)} mmHg."
        return None

    raw_val = record.get(rule.field_name)
    if _is_missing(raw_val):
        return None
    try:
        val = float(raw_val)
        target = float(rule.threshold)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None

    prefix = "SYNTHETIC DEMO RULE" if rule.synthetic else "Protocol Rule"
    matched = (
        (op == "lt" and val < target)
        or (op == "lte" and val <= target)
        or (op == "gt" and val > target)
        or (op == "gte" and val >= target)
    )
    if matched:
        op_symbol = {"lt": "<", "lte": "<=", "gt": ">", "gte": ">="}[op]
        return f"[{rule.rule_id}] {prefix} — {rule.label}: {rule.field_name}={val:g} {op_symbol} demo {target:g}."
    return None


def evaluate_deterioration(
    previous_record: Mapping[str, Any],
    new_vitals: Mapping[str, Any],
    previous_priority: str | None,
    new_priority: str | None,
    protocol_config: ProtocolConfig | None = None,
) -> dict[str, Any]:
    """Compare previous and new readings/priorities to flag potential deterioration.

    Uses configurable synthetic demonstration delta checks unless a validated
    protocol is provided. Always requests qualified staff review rather than
    making autonomous clinical decisions.
    """
    config = protocol_config or DEFAULT_SYNTHETIC_PROTOCOL
    deltas = config.deterioration_deltas or {}
    reasons: list[str] = []

    prev_rank = priority_rank_value(previous_priority)
    new_rank = priority_rank_value(new_priority)

    if new_rank < prev_rank:
        direction = "escalated"
        reasons.append(
            f"Suggested priority escalated from '{previous_priority}' to '{new_priority}'."
        )
    elif new_rank > prev_rank:
        direction = "de_escalated"
    else:
        direction = "unchanged"

    # Synthetic vital-trend comparisons (when both previous and new readings exist)
    prev_hr, new_hr = previous_record.get("heart_rate"), new_vitals.get("heart_rate")
    hr_inc = deltas.get("heart_rate_increase")
    if hr_inc is not None and prev_hr is not None and new_hr is not None:
        diff = float(new_hr) - float(prev_hr)
        if diff >= float(hr_inc):
            reasons.append(
                f"SYNTHETIC DEMO DELTA: HR increased by +{diff:g} bpm ({prev_hr:g} → {new_hr:g})."
            )

    prev_spo2, new_spo2 = previous_record.get("oxygen_saturation"), new_vitals.get("oxygen_saturation")
    spo2_drop = deltas.get("oxygen_saturation_drop")
    if spo2_drop is not None and prev_spo2 is not None and new_spo2 is not None:
        drop = float(prev_spo2) - float(new_spo2)
        if drop >= float(spo2_drop):
            reasons.append(
                f"SYNTHETIC DEMO DELTA: SpO2 dropped by -{drop:g}% ({prev_spo2:g}% → {new_spo2:g}%)."
            )

    prev_temp, new_temp = previous_record.get("temperature"), new_vitals.get("temperature")
    temp_inc = deltas.get("temperature_increase")
    if temp_inc is not None and prev_temp is not None and new_temp is not None:
        diff = float(new_temp) - float(prev_temp)
        if diff >= float(temp_inc):
            reasons.append(
                f"SYNTHETIC DEMO DELTA: Temperature rose by +{diff:.1f} °C ({prev_temp:g} → {new_temp:g})."
            )

    prev_sys, _ = parse_blood_pressure(previous_record.get("blood_pressure"))
    new_sys, _ = parse_blood_pressure(new_vitals.get("blood_pressure"))
    bp_drop = deltas.get("systolic_bp_drop")
    if bp_drop is not None and prev_sys is not None and new_sys is not None:
        drop = float(prev_sys) - float(new_sys)
        if drop >= float(bp_drop):
            reasons.append(
                f"SYNTHETIC DEMO DELTA: Systolic BP dropped by -{drop:g} mmHg ({prev_sys} → {new_sys})."
            )

    deterioration_detected = len(reasons) > 0
    return {
        "direction": direction,
        "deterioration_detected": deterioration_detected,
        "reasons": reasons,
        "summary": " | ".join(reasons) if reasons else "No escalation or synthetic delta alerts detected.",
        "is_clinically_validated": config.is_clinically_validated,
    }


def assess_patient(
    patient_record: Mapping[str, Any],
    extracted_data: Mapping[str, Any] | None = None,
    requested_staff_priority: str | None = None,
    protocol_config: ProtocolConfig | None = None,
    is_reassessment: bool = False,
    protocol_status_override: str | None = None,
    use_rules: bool = True,
) -> dict[str, Any]:
    """Evaluate a patient record using the independent configurable rule engine.

    Never calls Gemini/LLM. Always flags missing fields and conflicting entries.
    """
    config = protocol_config or DEFAULT_SYNTHETIC_PROTOCOL
    missing_fields = identify_missing_fields(patient_record)
    conflict_flags = detect_conflicts_and_flags(patient_record, extracted_data=extracted_data)
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # Build combined descriptive text strictly for synthetic keyword routing
    text_parts = [
        str(patient_record.get("chief_complaint") or ""),
        str(patient_record.get("symptoms") or ""),
    ]
    if extracted_data:
        text_parts.append(str(extracted_data.get("normalized_complaint") or ""))
        extracted_syms = extracted_data.get("extracted_symptoms") or []
        if isinstance(extracted_syms, list):
            text_parts.extend(str(s) for s in extracted_syms)
    combined_text = " ".join(text_parts).lower()

    triggered_rules: list[dict[str, Any]] = []
    best_rule_tier = PRIORITY_PENDING

    if use_rules and config.rules:
        for rule in config.rules:
            match_reason = _evaluate_rule(rule, patient_record, combined_text)
            if match_reason:
                triggered_rules.append(
                    {
                        "rule_id": rule.rule_id,
                        "tier": rule.tier,
                        "label": rule.label,
                        "reason": match_reason,
                        "synthetic": rule.synthetic,
                    }
                )
                if priority_rank_value(rule.tier) < priority_rank_value(best_rule_tier):
                    best_rule_tier = rule.tier

        # If enough data exists (at least one vital or complaint) and no higher rule fired,
        # suggest Non-Urgent strictly as a synthetic demonstration baseline.
        has_clinical_input = any(
            not _is_missing(patient_record.get(f))
            for f in (
                "chief_complaint",
                "symptoms",
                "heart_rate",
                "blood_pressure",
                "oxygen_saturation",
                "temperature",
            )
        )
        if not triggered_rules and has_clinical_input and not conflict_flags:
            best_rule_tier = PRIORITY_NON_URGENT

    if requested_staff_priority and requested_staff_priority.strip():
        final_suggestion = validate_priority_label(requested_staff_priority)
        protocol_status = (
            protocol_status_override
            if protocol_status_override
            else ("manual_reassessment" if is_reassessment else "staff_assigned")
        )
    else:
        final_suggestion = best_rule_tier
        protocol_status = (
            protocol_status_override
            if protocol_status_override
            else (
                "validated_protocol"
                if config.is_clinically_validated
                else "synthetic_demo_rules"
            )
        )

    # Compose transparent, auditable rationale
    rationale_parts: list[str] = []
    if protocol_status == "demo_seed":
        rationale_parts.append(
            f"Fictional demo entry seeded with '{final_suggestion}' (not clinically validated)."
        )
    elif requested_staff_priority and requested_staff_priority.strip():
        rationale_parts.append(
            f"Staff explicitly assigned '{final_suggestion}'."
        )
        if triggered_rules:
            rationale_parts.append(
                f"Engine synthetic suggestion was '{best_rule_tier}' based on: "
                + "; ".join(r["reason"] for r in triggered_rules)
            )
    elif triggered_rules:
        rationale_parts.append(
            f"Suggested '{final_suggestion}' using {config.protocol_name}. "
            "Triggered rule(s): " + "; ".join(r["reason"] for r in triggered_rules)
        )
    elif final_suggestion == PRIORITY_NON_URGENT:
        rationale_parts.append(
            f"Suggested '{final_suggestion}' using {config.protocol_name}: "
            "no higher-tier synthetic demonstration rules were triggered."
        )
    else:
        rationale_parts.append(
            f"Suggested '{PRIORITY_PENDING}': insufficient structured information "
            f"or conflicts require staff review ({config.protocol_name})."
        )

    if missing_fields:
        rationale_parts.append(
            f"Incomplete data ({len(missing_fields)} missing): {', '.join(missing_fields)}."
        )
    else:
        rationale_parts.append("All 10 standard intake fields recorded.")

    if conflict_flags:
        rationale_parts.append(
            f"Data/conflict flags ({len(conflict_flags)}): {' | '.join(conflict_flags)}"
        )

    return {
        "suggested_priority": final_suggestion,
        "engine_suggested_priority": best_rule_tier,
        "rationale": " ".join(rationale_parts),
        "triggered_rules": triggered_rules,
        "missing_fields": missing_fields,
        "incomplete_flag": len(missing_fields) > 0,
        "conflict_flags": conflict_flags,
        "protocol_name": config.protocol_name,
        "protocol_status": protocol_status,
        "is_clinically_validated": config.is_clinically_validated,
        "engine_version": ENGINE_VERSION,
        "assessed_at": now_iso,
        "disclaimer": SAFETY_DISCLAIMER,
    }
