"""Fictional patient surge simulation data and deterioration runner for TRIAGEFLOW AI.

All records and simulated readings in this module are strictly fictional
demonstration data. Automated rule outputs use SYNTHETIC-DEMO-v1 rules and are
NOT medically validated clinical guidelines.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from agents.extraction_agent import ExtractionAgent
from agents.intake_agent import IntakeAgent
from agents.monitoring_agent import MonitoringAgent
from agents.queue_agent import QueueAgent
from core.triage_engine import (
    DEFAULT_SYNTHETIC_PROTOCOL,
    PRIORITY_IMMEDIATE,
    PRIORITY_NON_URGENT,
    PRIORITY_PENDING,
    PRIORITY_URGENT,
    assess_patient,
    priority_rank_value,
)
from database.db_manager import DatabaseManager


def _minutes_ago_str(minutes: float) -> str:
    dt = datetime.now() - timedelta(minutes=minutes)
    return dt.strftime("%Y-%m-%d %H:%M")


def get_fictional_patients() -> list[dict[str, Any]]:
    """Return 8 baseline fictional emergency intake records."""
    return [
        {
            "patient_id": "TF-1001",
            "age": 67,
            "chief_complaint": "Substernal chest discomfort",
            "symptoms": "Chest pressure, diaphoresis, mild nausea",
            "heart_rate": 108,
            "blood_pressure": "148/92",
            "oxygen_saturation": 95,
            "temperature": 36.8,
            "medical_history": "Hypertension, former smoker",
            "arrival_time": _minutes_ago_str(12),
            "notes": "Fictional demo record — awaiting physician evaluation.",
        },
        {
            "patient_id": "TF-1002",
            "age": 42,
            "chief_complaint": "Acute shortness of breath",
            "symptoms": "Wheezing and difficulty speaking full sentences",
            "heart_rate": 114,
            "blood_pressure": None,
            "oxygen_saturation": 91,
            "temperature": 37.1,
            "medical_history": "Asthma",
            "arrival_time": _minutes_ago_str(8),
            "notes": "Fictional demo record — BP pending cuff placement.",
        },
        {
            "patient_id": "TF-1003",
            "age": 54,
            "chief_complaint": "Right-sided abdominal pain",
            "symptoms": "Persistent abdominal pain for 6 hours, nausea",
            "heart_rate": 92,
            "blood_pressure": "132/84",
            "oxygen_saturation": 98,
            "temperature": 37.9,
            "medical_history": "Cholelithiasis noted in prior visit",
            "arrival_time": _minutes_ago_str(27),
            "notes": "Fictional demo record.",
        },
        {
            "patient_id": "TF-1004",
            "age": 29,
            "chief_complaint": "Forearm laceration",
            "symptoms": "Controlled bleeding after kitchen injury, mild pain",
            "heart_rate": 84,
            "blood_pressure": "118/76",
            "oxygen_saturation": 99,
            "temperature": None,
            "medical_history": "No known chronic conditions",
            "arrival_time": _minutes_ago_str(35),
            "notes": "Fictional demo record — temperature not yet recorded.",
        },
        {
            "patient_id": "TF-1005",
            "age": 73,
            "chief_complaint": "Dizziness after standing",
            "symptoms": "Lightheadedness, no reported fall",
            "heart_rate": 76,
            "blood_pressure": "112/70",
            "oxygen_saturation": 96,
            "temperature": 36.6,
            "medical_history": None,
            "arrival_time": _minutes_ago_str(44),
            "notes": "Fictional demo record — medication & history pending family arrival.",
        },
        {
            "patient_id": "TF-1006",
            "age": 21,
            "chief_complaint": "Sprained left ankle",
            "symptoms": "Localized swelling after recreational basketball",
            "heart_rate": 74,
            "blood_pressure": "120/78",
            "oxygen_saturation": 99,
            "temperature": 36.7,
            "medical_history": "None reported",
            "arrival_time": _minutes_ago_str(58),
            "notes": "Fictional demo record.",
        },
        {
            "patient_id": "TF-1007",
            "age": 36,
            "chief_complaint": "Mild sore throat and cough",
            "symptoms": "Dry cough for 2 days, able to swallow fluids",
            "heart_rate": 78,
            "blood_pressure": "122/74",
            "oxygen_saturation": 99,
            "temperature": 37.2,
            "medical_history": "Seasonal allergies",
            "arrival_time": _minutes_ago_str(63),
            "notes": "Fictional demo record.",
        },
        {
            "patient_id": "TF-1008",
            "age": None,
            "chief_complaint": None,
            "symptoms": None,
            "heart_rate": None,
            "blood_pressure": None,
            "oxygen_saturation": None,
            "temperature": None,
            "medical_history": None,
            "arrival_time": _minutes_ago_str(3),
            "notes": "Fictional incomplete surge intake awaiting nurse check.",
        },
    ]


def seed_demo_data(db_manager: DatabaseManager) -> int:
    """Insert 8 baseline fictional demo patients through deterministic extraction and rules."""
    extractor = ExtractionAgent(api_key="")
    inserted = 0

    for item in get_fictional_patients():
        patient_id = item["patient_id"]
        if db_manager.patient_exists(patient_id):
            continue

        record = {
            "patient_id": patient_id,
            "age": item["age"],
            "chief_complaint": item["chief_complaint"],
            "symptoms": item["symptoms"],
            "heart_rate": item["heart_rate"],
            "blood_pressure": item["blood_pressure"],
            "oxygen_saturation": item["oxygen_saturation"],
            "temperature": item["temperature"],
            "medical_history": item["medical_history"],
            "arrival_time": item["arrival_time"],
        }

        extraction = extractor.deterministic_extract(
            free_text=item.get("notes") or "",
            patient_record=record,
            fallback_reason="demo_seed_offline",
        )
        extraction["extraction_mode"] = "demo_seed"

        assessment = assess_patient(
            patient_record=record,
            extracted_data=extraction["structured_data"],
            protocol_config=DEFAULT_SYNTHETIC_PROTOCOL,
            is_reassessment=False,
            protocol_status_override="demo_seed",
            use_rules=True,
        )

        db_manager.register_patient(
            patient_data={
                "patient_id": patient_id,
                "age": item["age"],
                "chief_complaint": item["chief_complaint"],
                "symptoms": item["symptoms"],
                "medical_history": item["medical_history"],
                "arrival_time": item["arrival_time"],
            },
            vitals_data={
                "heart_rate": item["heart_rate"],
                "blood_pressure": item["blood_pressure"],
                "oxygen_saturation": item["oxygen_saturation"],
                "temperature": item["temperature"],
                "recorded_at": item["arrival_time"],
                "notes": item["notes"],
            },
            assessment_data=assessment,
            extraction_result=extraction,
            actor="Simulation Seeder",
            is_fictional_demo=True,
            source="demo_seed",
            staff_assigned=False,
        )
        inserted += 1

    return inserted


# ---------------------------------------------------------------------------
# 40-patient fictional emergency surge generator
# ---------------------------------------------------------------------------
_SURGE_TEMPLATES: list[tuple[Any, ...]] = [
    # Tuple layout:
    # (age, chief_complaint, symptoms, hr, bp, spo2, temp, medical_history, minutes_ago, note)
    (68, "Central chest pressure", "Chest discomfort radiating to left shoulder, diaphoresis", 118, "152/94", 94, 36.8, "Hypertension, hyperlipidemia", 59, "Fictional surge arrival; reports discomfort for 40 minutes."),
    (74, "Severe shortness of breath", "Labored breathing, wheezing, difficulty speaking", 128, "164/96", 89, 37.3, "COPD, former smoker", 57, "Fictional surge arrival; brought in by family."),
    (52, "Sudden dizziness and pallor", "Sweating, weak pulse, feels faint standing", 130, "86/56", 95, 36.5, "Type 2 diabetes", 55, "Fictional surge arrival; brief syncopal mention."),
    (39, "Deep thigh laceration", "Severe bleeding after workshop accident", 126, "92/60", 96, 36.7, "No chronic conditions reported", 53, "Fictional surge arrival; temporary pressure dressing applied."),
    (81, "Unresponsive episode", "Drowsy, slow verbal response, shallow breathing", 112, "88/54", 90, 36.4, "Atrial fibrillation, CKD stage 3", 51, "Fictional surge arrival via transport stretcher."),
    (61, "Persistent chest pain", "Sharp substernal chest pain for 1 hour, nausea", 104, "146/90", 95, 36.9, "Coronary stent 2019", 49, "Fictional surge arrival; no fever mentioned."),
    (46, "Shortness of breath after exposure", "Wheezing and tight chest sensation", 116, None, 91, 37.0, "Adult-onset asthma", 48, "Fictional surge arrival; BP pending cuff placement."),
    (27, "Right lower abdominal pain", "Abdominal pain worsening for 6 hours, nausea", 98, "124/78", 98, 38.2, "Appendectomy denied; no allergies", 46, "Fictional surge arrival."),
    (58, "Febrile cough and fatigue", "Persistent cough for 4 days, fever, chills", 106, "134/82", 94, 38.7, "Controlled hypertension", 44, "Fictional surge arrival; reports chills since yesterday."),
    (33, "Forearm laceration", "Laceration from glass, controlled bleeding", 86, "118/74", 99, None, "Seasonal rhinitis", 43, "Fictional surge arrival; temperature not yet captured."),
    (70, "New confusion and agitation", "Disoriented to time, restless speech", 102, "166/94", 95, 37.8, "Mild cognitive impairment, HTN", 41, "Fictional surge arrival; family noted change this morning."),
    (44, "Upper abdominal discomfort", "Abdominal pain and persistent vomiting since morning", 108, "112/70", 97, 37.6, "History of gastritis", 39, "Fictional surge arrival."),
    (63, "Standing dizziness", "Lightheadedness for 2 hours, no fall", 78, "110/68", 96, 36.6, None, 38, "Fictional surge arrival; medical history awaiting family."),
    (19, "Asthma flare symptoms", "Mild wheezing after outdoor run", 105, "116/72", 94, 36.9, "Exercise-induced asthma", 36, "Fictional surge arrival."),
    (49, "High blood pressure check", "Mild headache, blurred vision mentioned briefly", 88, "172/102", 98, 36.7, "Irregular medication adherence", 35, "Fictional surge arrival."),
    (35, "Flank discomfort and nausea", "Intermittent pain, nausea, fever chills", 101, "130/84", 98, 38.4, "Prior kidney stone 2021", 33, "Fictional surge arrival."),
    (77, "Generalized weakness", "Fatigue for 3 days, mild wheezing, decreased intake", 94, "104/64", 93, 37.4, "Heart failure, osteoarthritis", 32, "Fictional surge arrival."),
    (25, "Ankle inversion injury", "Localized swelling and tenderness over lateral ankle", 74, "118/76", 99, 36.7, "No known medical history", 30, "Fictional surge arrival after recreational soccer."),
    (31, "Mild sore throat", "Dry cough for 2 days, swallowing comfortably", 76, "120/78", 99, 37.1, "Dust allergy", 29, "Fictional surge arrival."),
    (22, "Minor finger burn", "Small superficial redness on right index finger", 72, "116/74", 99, 36.6, "None reported", 27, "Fictional surge arrival from home kitchen."),
    (41, "Tension headache", "Dull bilateral headache for 5 hours, no nausea", 78, "124/80", 99, 36.8, "History of episodic headaches", 26, "Fictional surge arrival."),
    (29, "Itchy forearm rash", "Localized skin rash after gardening, no breathing issues", 70, "118/72", 99, 36.7, "Contact dermatitis", 24, "Fictional surge arrival."),
    (56, "Lower back stiffness", "Mild back pain after lifting boxes", 80, "128/82", 98, 36.8, "Degenerative disc disease", 23, "Fictional surge arrival."),
    (16, "Wrist sprain", "Mild wrist swelling after skateboarding fall", 82, "112/70", 99, 36.9, "No chronic illness", 21, "Fictional surge arrival accompanied by parent."),
    (38, "Nasal congestion and cough", "Mild cough, runny nose for 3 days", 75, "122/76", 99, 37.0, "Migraine history", 20, "Fictional surge arrival."),
    (47, "Minor knee abrasion", "Scraped knee after cycling slip, bleeding stopped", 77, "126/80", 98, None, "Penicillin allergy", 19, "Fictional surge arrival; temp not yet taken."),
    (34, "Ear fullness and ache", "Right ear discomfort for 2 days", 73, "118/76", 99, 37.1, "Childhood ear infections", 17, "Fictional surge arrival."),
    (28, "Eye irritation", "Mild gritty feeling in left eye after wind exposure", 71, "116/74", 99, 36.6, "Wears contact lenses", 16, "Fictional surge arrival."),
    (53, "Chronic shoulder ache", "Dull right shoulder soreness worsening with movement", 79, "132/82", 98, 36.7, "Rotator cuff tendinopathy", 14, "Fictional surge arrival."),
    (62, "Medication refill request", "Ran out of daily prescription, feels comfortable", 74, "136/84", 98, 36.6, "Hypothyroidism, hyperlipidemia", 13, "Fictional surge arrival; walk-in desk."),
    (45, "Mild cough and headache", "Dry cough for 2 days, mild headache", 78, "122/78", 98, 36.9, "No known chronic conditions", 12, "Note conflict test: handoff sheet mentions HR 112 bpm."),
    (37, "Mild ankle soreness", "Slight pain walking after jogging", 76, "120/76", 99, 36.7, "Prior ankle sprain", 11, "Fictional surge arrival."),
    (50, "Unverified walk-in cough", None, 84, None, 97, 37.2, "Unknown", 10, "Fictional incomplete surge intake: symptoms missing."),
    (None, "Walk-in abdominal complaint", "Reports mild cramping", 88, "126/78", None, 37.1, None, 9, "Fictional incomplete surge intake: age, SpO2, history missing."),
    (66, "Fatigue and lightheadedness", None, None, "118/72", 96, None, "Hypertension", 8, "Fictional incomplete surge intake: HR, temp, symptoms missing."),
    (None, None, None, None, None, None, None, None, 7, "Fictional incomplete surge intake awaiting nurse interview."),
    (24, "Minor scalp bump", "No loss of consciousness, mild soreness", 81, "116/74", 99, 36.7, None, 6, "Fictional incomplete surge intake: medical history missing."),
    (83, "Mild cough at care home", "Dry cough, alert and calm", 82, "130/78", None, None, "Osteoporosis, cataract surgery", 5, "Fictional incomplete surge intake: SpO2 & temp pending."),
    (32, None, "Reports mild back pain and fatigue for 1 day", 76, "120/74", 99, 36.8, "None reported", 4, "Conflict test: Chief Complaint blank while note mentions back pain."),
    (59, "Follow-up wound check", "Dressing intact, no swelling or redness", 72, "124/78", 99, 36.6, "Controlled diabetes", 2, "Fictional surge arrival near end of 1-hour window."),
]


def get_surge_40_patients() -> list[dict[str, Any]]:
    """Build 40 distinct fictional surge patient records spanning a 60-minute window."""
    patients: list[dict[str, Any]] = []
    for idx, row in enumerate(_SURGE_TEMPLATES, start=1):
        (
            age,
            complaint,
            symptoms,
            hr,
            bp,
            spo2,
            temp,
            history,
            minutes_ago,
            note,
        ) = row
        patients.append(
            {
                "patient_id": f"SURGE-{idx:03d}",
                "age": age,
                "chief_complaint": complaint,
                "symptoms": symptoms,
                "heart_rate": hr,
                "blood_pressure": bp,
                "oxygen_saturation": spo2,
                "temperature": temp,
                "medical_history": history,
                "arrival_time": _minutes_ago_str(minutes_ago),
                "free_text_note": note,
            }
        )
    return patients


def run_surge_simulation(
    db_manager: DatabaseManager,
    use_gemini: bool = False,
    clear_existing: bool = False,
    actor: str = "Surge Simulator",
) -> dict[str, Any]:
    """Process 40 fictional surge patients through intake, extraction, and triage engine."""
    if clear_existing:
        db_manager.clear_all_data(actor=actor)

    extractor = ExtractionAgent() if use_gemini else ExtractionAgent(api_key="")
    intake_agent = IntakeAgent(
        db_manager=db_manager,
        extraction_agent=extractor,
        protocol_config=DEFAULT_SYNTHETIC_PROTOCOL,
    )

    records = get_surge_40_patients()
    inserted = 0
    skipped = 0
    incomplete_count = 0
    conflict_count = 0
    extraction_modes: dict[str, int] = {}
    tier_counts: dict[str, int] = {
        PRIORITY_IMMEDIATE: 0,
        PRIORITY_URGENT: 0,
        PRIORITY_NON_URGENT: 0,
        PRIORITY_PENDING: 0,
    }

    for item in records:
        pid = item["patient_id"]
        if db_manager.patient_exists(pid):
            skipped += 1
            continue

        result = intake_agent.register(
            raw_record={
                "patient_id": pid,
                "age": item["age"],
                "chief_complaint": item["chief_complaint"],
                "symptoms": item["symptoms"],
                "heart_rate": item["heart_rate"],
                "blood_pressure": item["blood_pressure"],
                "oxygen_saturation": item["oxygen_saturation"],
                "temperature": item["temperature"],
                "medical_history": item["medical_history"],
                "arrival_time": item["arrival_time"],
            },
            actor=actor,
            free_text_note=item["free_text_note"],
            run_extraction=True,
        )
        inserted += 1
        tier = result["priority"]
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        if result["missing_fields"]:
            incomplete_count += 1
        if result["conflict_flags"]:
            conflict_count += 1
        mode = result.get("extraction_mode") or "unknown"
        extraction_modes[mode] = extraction_modes.get(mode, 0) + 1

    db_manager.log_audit_event(
        event_type="SURGE_SIMULATION_LOADED",
        actor=actor,
        patient_id=None,
        details=(
            f"Processed 1-hour fictional surge batch: {inserted} added, {skipped} skipped. "
            f"Incomplete: {incomplete_count}, Conflicts: {conflict_count}. "
            f"Tiers: {tier_counts}."
        ),
        metadata={
            "inserted": inserted,
            "skipped": skipped,
            "incomplete_count": incomplete_count,
            "conflict_count": conflict_count,
            "tier_counts": tier_counts,
            "extraction_modes": extraction_modes,
            "window_minutes": 60,
            "is_clinically_validated": False,
        },
    )

    return {
        "total_templates": len(records),
        "inserted": inserted,
        "skipped": skipped,
        "incomplete_count": incomplete_count,
        "conflict_count": conflict_count,
        "tier_counts": tier_counts,
        "extraction_modes": extraction_modes,
    }


def _compute_synthetic_deterioration_vitals(existing: dict[str, Any]) -> dict[str, Any]:
    """Generate synthetic demonstration vitals designed to trigger reassessment alerts."""
    curr_hr = existing.get("heart_rate")
    curr_spo2 = existing.get("oxygen_saturation")
    curr_temp = existing.get("temperature")

    new_hr = max(130.0, float(curr_hr) + 26.0) if curr_hr is not None else 132.0
    new_hr = min(new_hr, 152.0)

    new_spo2 = min(89.0, float(curr_spo2) - 6.0) if curr_spo2 is not None else 89.0
    new_spo2 = max(new_spo2, 82.0)

    new_temp = max(38.4, float(curr_temp) + 1.3) if curr_temp is not None else 38.5
    new_temp = min(round(new_temp, 1), 39.4)

    return {
        "heart_rate": round(new_hr, 0),
        "blood_pressure": "86/54",
        "oxygen_saturation": round(new_spo2, 0),
        "temperature": new_temp,
    }


def build_queue_comparison_df(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    target_patient_id: str,
) -> pd.DataFrame:
    """Build a side-by-side comparison DataFrame highlighting rank shifts."""
    if before_df.empty or after_df.empty:
        return pd.DataFrame()

    before_map = before_df.set_index("patient_id")[["queue_position", "current_priority"]].to_dict("index")
    rows: list[dict[str, Any]] = []
    for i in range(len(after_df)):
        row = after_df.iloc[i]
        pid = str(row["patient_id"])
        before_info = before_map.get(pid, {})
        pos_before = int(before_info.get("queue_position", row["queue_position"]))
        pos_after = int(row["queue_position"])
        delta = pos_before - pos_after  # positive = moved UP in queue
        if delta > 0:
            shift_label = f"↑ +{delta}"
        elif delta < 0:
            shift_label = f"↓ {delta}"
        else:
            shift_label = "—"
        rows.append(
            {
                "Target": "★ SIMULATED" if pid == target_patient_id else "",
                "Patient ID": pid,
                "Before #": pos_before,
                "After #": pos_after,
                "Shift": shift_label,
                "Before Tier": before_info.get("current_priority", "—"),
                "After Tier": row["current_priority"],
                "Suggested Tier": row.get("suggested_priority") or row["current_priority"],
                "Chief Complaint": row.get("chief_complaint") or "—",
            }
        )
    return pd.DataFrame(rows)


def _compute_projected_queue_df(
    queue_df: pd.DataFrame,
    target_patient_id: str,
    projected_priority: str,
) -> pd.DataFrame:
    """Compute what the priority queue will look like once staff approves the suggestion."""
    if queue_df.empty:
        return queue_df
    proj = queue_df.copy()
    proj.loc[proj["patient_id"] == target_patient_id, "current_priority"] = projected_priority
    proj["priority_rank"] = proj["current_priority"].apply(priority_rank_value)
    proj["arrival_sort"] = proj["arrival_time"].fillna("9999-99-99 99:99")
    proj = proj.sort_values(
        by=["priority_rank", "arrival_sort", "patient_id"],
        ascending=[True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    proj["queue_position"] = proj.index + 1
    return proj


def simulate_patient_deterioration(
    db_manager: DatabaseManager,
    monitoring_agent: MonitoringAgent,
    queue_agent: QueueAgent,
    patient_id: str,
    actor: str = "Surge Simulator",
) -> dict[str, Any]:
    """Update a selected patient with synthetic deterioration readings and reassess."""
    existing = db_manager.get_patient(patient_id)
    if existing is None:
        raise ValueError(f"Patient '{patient_id}' not found.")

    before_queue_df = queue_agent.get_sorted_queue()
    before_row = before_queue_df[before_queue_df["patient_id"] == patient_id].iloc[0]
    before_position = int(before_row["queue_position"])
    before_priority = str(before_row["current_priority"])
    before_vitals = {
        "heart_rate": existing.get("heart_rate"),
        "blood_pressure": existing.get("blood_pressure"),
        "oxygen_saturation": existing.get("oxygen_saturation"),
        "temperature": existing.get("temperature"),
    }

    synthetic_vitals = _compute_synthetic_deterioration_vitals(existing)
    sim_note = (
        "SYNTHETIC DEMO SIMULATION: Deterioration readings generated for workflow demonstration "
        "(shortness of breath reported). NOT clinically validated thresholds."
    )

    reassessment = monitoring_agent.submit_reassessment(
        patient_id=patient_id,
        new_vitals=synthetic_vitals,
        notes=sim_note,
        actor=actor,
        accept_suggestion=False,  # Hold active queue pending human staff review!
    )

    db_manager.log_audit_event(
        event_type="DETERIORATION_SIMULATION_TRIGGERED",
        actor=actor,
        patient_id=patient_id,
        details=(
            f"Simulated synthetic deterioration readings for {patient_id}: "
            f"HR {before_vitals['heart_rate']}→{synthetic_vitals['heart_rate']}, "
            f"BP {before_vitals['blood_pressure']}→{synthetic_vitals['blood_pressure']}, "
            f"SpO2 {before_vitals['oxygen_saturation']}→{synthetic_vitals['oxygen_saturation']}, "
            f"Temp {before_vitals['temperature']}→{synthetic_vitals['temperature']}."
        ),
        metadata={
            "before_vitals": before_vitals,
            "after_vitals": synthetic_vitals,
            "is_synthetic_demo": True,
        },
    )

    after_pending_df = queue_agent.get_sorted_queue()
    projected_df = _compute_projected_queue_df(
        after_pending_df,
        target_patient_id=patient_id,
        projected_priority=reassessment["suggested_priority"],
    )
    projected_pos = int(
        projected_df.loc[projected_df["patient_id"] == patient_id, "queue_position"].iloc[0]
    )

    return {
        "patient_id": patient_id,
        "before_vitals": before_vitals,
        "after_vitals": synthetic_vitals,
        "before_position": before_position,
        "projected_position": projected_pos,
        "rank_delta_projected": before_position - projected_pos,
        "before_priority": before_priority,
        "suggested_priority": reassessment["suggested_priority"],
        "reassessment": reassessment,
        "before_queue_df": before_queue_df,
        "projected_queue_df": projected_df,
        "comparison_projected_df": build_queue_comparison_df(
            before_queue_df, projected_df, patient_id
        ),
        "live_resolved": False,
        "live_resolution_label": None,
        "live_position_after": None,
        "comparison_live_df": None,
    }
