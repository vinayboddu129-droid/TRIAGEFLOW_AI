"""TRIAGEFLOW AI — Streamlit Emergency Patient Prioritisation Dashboard.

Phase 2 integrates the full multi-agent workflow:
1. IntakeAgent — validates input & coordinates registration (incomplete data allowed).
2. ExtractionAgent — Google Gemini API structured JSON extraction & concise summary
   with deterministic keyword/regex fallback on API failure or missing key.
3. TriageEngine (independent Python rules) — applies documented SYNTHETIC demo
   protocol, detects incomplete/conflicting fields, explains every suggestion.
4. QueueAgent — stably sorts by urgency over arrival time with position reasons.
5. MonitoringAgent — appends new readings, compares previous vs new recommendations,
   highlights potential deterioration, and requests qualified staff review.
6. Human-in-the-loop — accept suggestion, override with reason, correct details,
   and inspect previous recommendations with full SQLite audit logging.

No medical diagnosis is performed. LLM never assigns final clinical priority.
"""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agents.extraction_agent import ExtractionAgent
from agents.intake_agent import IntakeAgent
from agents.monitoring_agent import MonitoringAgent
from agents.queue_agent import QueueAgent
from core.triage_engine import (
    DEFAULT_SYNTHETIC_PROTOCOL,
    PRIORITY_IMMEDIATE,
    PRIORITY_NON_URGENT,
    PRIORITY_OPTIONS,
    PRIORITY_PENDING,
    PRIORITY_URGENT,
    SAFETY_DISCLAIMER,
    identify_missing_fields,
)
from database.db_manager import DatabaseManager
from utils.simulation import (
    build_queue_comparison_df,
    run_surge_simulation,
    seed_demo_data,
    simulate_patient_deterioration,
)

load_dotenv()

# ---------------------------------------------------------------------------
# Page configuration & styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TRIAGEFLOW AI — Emergency Prioritisation",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #F4F7FA;
        color: #0F172A;
    }
    .block-container {
        padding-top: 1.3rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] .stButton button {
        background-color: #1E293B;
        color: #F8FAFC;
        border: 1px solid #334155;
        border-radius: 8px;
        font-weight: 500;
    }
    section[data-testid="stSidebar"] .stButton button:hover {
        background-color: #334155;
        border-color: #64748B;
    }
    .tf-header {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #0284C7;
        border-radius: 12px;
        padding: 1.05rem 1.35rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .tf-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .tf-subtitle {
        font-size: 0.9rem;
        color: #475569;
        margin: 0.2rem 0 0 0;
    }
    .tf-chip {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        margin-right: 0.38rem;
        margin-top: 0.5rem;
        border: 1px solid transparent;
    }
    .tf-chip-blue { background: #E0F2FE; color: #0369A1; border-color: #BAE6FD; }
    .tf-chip-green { background: #D1FAE5; color: #047857; border-color: #6EE7B7; }
    .tf-chip-amber { background: #FEF3C7; color: #92400E; border-color: #FDE68A; }
    .tf-chip-red { background: #FEE2E2; color: #B91C1C; border-color: #FCA5A5; }
    .tf-chip-slate { background: #F1F5F9; color: #334155; border-color: #CBD5E1; }
    .tf-safety-banner {
        background: #FFFBEB;
        border: 1px solid #FCD34D;
        border-radius: 8px;
        padding: 0.55rem 0.9rem;
        color: #78350F;
        font-size: 0.82rem;
        margin-bottom: 0.95rem;
    }
    .tf-kpi {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .tf-kpi-label {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.32rem;
    }
    .tf-kpi-value {
        font-size: 1.9rem;
        font-weight: 700;
        line-height: 1.1;
        margin-bottom: 0.22rem;
    }
    .tf-kpi-note {
        font-size: 0.75rem;
        color: #64748B;
    }
    .tf-panel {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.05rem 1.25rem;
        margin-bottom: 0.95rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .tf-badge {
        display: inline-block;
        padding: 0.2rem 0.58rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
    }
    .tf-badge-immediate { background: #FEE2E2; color: #B91C1C; border: 1px solid #FCA5A5; }
    .tf-badge-urgent { background: #FEF3C7; color: #B45309; border: 1px solid #FCD34D; }
    .tf-badge-nonurgent { background: #D1FAE5; color: #047857; border: 1px solid #6EE7B7; }
    .tf-badge-pending { background: #E2E8F0; color: #334155; border: 1px solid #CBD5E1; }
    .tf-missing-pill {
        display: inline-block;
        background: #FFF1F2;
        color: #BE123C;
        border: 1px solid #FECDD3;
        border-radius: 6px;
        padding: 0.14rem 0.46rem;
        font-size: 0.74rem;
        font-weight: 600;
        margin: 0.1rem 0.22rem 0.1rem 0;
    }
    .tf-conflict-box {
        background: #FEF2F2;
        border: 1px solid #FCA5A5;
        border-radius: 8px;
        padding: 0.55rem 0.85rem;
        color: #991B1B;
        font-size: 0.84rem;
        margin-top: 0.55rem;
    }
    .tf-summary-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 3px solid #0284C7;
        border-radius: 6px;
        padding: 0.55rem 0.85rem;
        color: #1E293B;
        font-size: 0.88rem;
        margin-top: 0.55rem;
    }
    .tf-section-title {
        font-size: 1.04rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0.4rem 0 0.55rem 0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Backend initialization
# ---------------------------------------------------------------------------
@st.cache_resource
def get_services() -> dict[str, Any]:
    db = DatabaseManager()
    extractor = ExtractionAgent()
    protocol = DEFAULT_SYNTHETIC_PROTOCOL
    return {
        "db": db,
        "extraction_agent": extractor,
        "intake_agent": IntakeAgent(db, extraction_agent=extractor, protocol_config=protocol),
        "queue_agent": QueueAgent(db),
        "monitoring_agent": MonitoringAgent(db, extraction_agent=extractor, protocol_config=protocol),
        "protocol": protocol,
    }


services = get_services()
db: DatabaseManager = services["db"]
extraction_agent: ExtractionAgent = services["extraction_agent"]
intake_agent: IntakeAgent = services["intake_agent"]
queue_agent: QueueAgent = services["queue_agent"]
monitoring_agent: MonitoringAgent = services["monitoring_agent"]
active_protocol = services["protocol"]

# Auto-seed fictional demo surge dataset once on brand-new database
if "initial_seed_checked" not in st.session_state:
    st.session_state["initial_seed_checked"] = True
    if not db.has_patients() and db.get_audit_logs_df(limit=1).empty:
        seed_demo_data(db)

for key, default in (
    ("active_view", "dashboard"),
    ("selected_patient_id", None),
    ("reassess_patient_id", None),
    ("next_flash", None),
    ("last_reassessment_result", None),
    ("last_registration_result", None),
    ("last_surge_summary", None),
    ("last_surge_deterioration", None),
):
    if key not in st.session_state:
        st.session_state[key] = default


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------
def _priority_badge_html(priority: str) -> str:
    safe_label = html.escape(priority or PRIORITY_PENDING)
    if priority == PRIORITY_IMMEDIATE:
        css_cls = "tf-badge-immediate"
    elif priority == PRIORITY_URGENT:
        css_cls = "tf-badge-urgent"
    elif priority == PRIORITY_NON_URGENT:
        css_cls = "tf-badge-nonurgent"
    else:
        css_cls = "tf-badge-pending"
    return f'<span class="tf-badge {css_cls}">{safe_label}</span>'


def _review_status_label(row_or_dict: Any) -> str:
    status = str(row_or_dict.get("review_status") or "pending_review")
    det = int(row_or_dict.get("deterioration_flag") or 0)
    if det == 1 or status == "deterioration_review_needed":
        return "⚠ Deterioration Review"
    if status == "override_applied":
        return "Staff Override"
    if status == "reviewed":
        return "Reviewed"
    return "Needs Review"


def _fmt_val(value: Any, suffix: str = "") -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    if isinstance(value, str) and value.strip() == "":
        return "—"
    if isinstance(value, float) and value.is_integer():
        return f"{int(value)}{suffix}"
    return f"{value}{suffix}"


def _parse_optional_int(raw: str, field_label: str) -> tuple[int | None, str | None]:
    text = (raw or "").strip()
    if not text:
        return None, None
    try:
        val = int(text)
    except ValueError:
        return None, f"{field_label} must be a whole number (or leave blank if unknown)."
    if val < 0:
        return None, f"{field_label} cannot be negative."
    return val, None


def _parse_optional_float(raw: str, field_label: str) -> tuple[float | None, str | None]:
    text = (raw or "").strip()
    if not text:
        return None, None
    try:
        val = float(text)
    except ValueError:
        return None, f"{field_label} must be numeric (or leave blank if unknown)."
    if val < 0:
        return None, f"{field_label} cannot be negative."
    return val, None


def _generate_patient_id() -> str:
    existing = db.get_all_patients_df()
    max_num = 1000
    if not existing.empty:
        for pid in existing["patient_id"].astype(str):
            if pid.startswith("TF-") and pid[3:].isdigit():
                max_num = max(max_num, int(pid[3:]))
    return f"TF-{max_num + 1}"


def _navigate(view: str, patient_id: str | None = None) -> None:
    st.session_state["active_view"] = view
    if view == "reassess" and patient_id:
        st.session_state["reassess_patient_id"] = patient_id
        st.session_state["last_reassessment_result"] = None
    st.rerun()


def _render_kpi_card(label: str, value: int, color: str, border_color: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="tf-kpi" style="border-top: 4px solid {border_color};">
            <div class="tf-kpi-label">{html.escape(label)}</div>
            <div class="tf-kpi-value" style="color: {color};">{value}</div>
            <div class="tf-kpi-note">{html.escape(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_missing_pills(missing_fields: list[str]) -> str:
    if not missing_fields:
        return '<span style="color:#047857;font-size:0.84rem;font-weight:600;">Complete — all 10 intake fields recorded</span>'
    return "".join(
        f'<span class="tf-missing-pill">{html.escape(label)}</span>' for label in missing_fields
    )


def _show_flash() -> None:
    flash = st.session_state.get("next_flash")
    if flash:
        kind, msg = flash
        if kind == "success":
            st.success(msg)
        elif kind == "warning":
            st.warning(msg)
        elif kind == "info":
            st.info(msg)
        else:
            st.error(msg)
        st.session_state["next_flash"] = None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
ext_status = extraction_agent.status()
with st.sidebar:
    st.markdown("### 🏥 TRIAGEFLOW AI")
    st.caption("Multi-Agent Emergency Prioritisation · Phase 2")
    st.divider()

    st.markdown("**Navigation**")
    if st.button("Dashboard & Queue", width="stretch"):
        _navigate("dashboard")
    if st.button("Surge Simulation (40)", width="stretch"):
        _navigate("surge")
    if st.button("Register Patient", width="stretch"):
        _navigate("register")
    if st.button("Reassess / Monitor", width="stretch"):
        _navigate("reassess")
    if st.button("Audit History", width="stretch"):
        _navigate("audit")

    st.divider()
    st.markdown("**Demo Data Controls**")
    if st.button("Load Fictional Surge Data", width="stretch"):
        count = seed_demo_data(db)
        st.session_state["next_flash"] = (
            ("success", f"Loaded {count} fictional demo record(s).")
            if count > 0
            else ("info", "All fictional demo patients are already present.")
        )
        st.rerun()

    with st.expander("Reset Workspace"):
        st.caption("Clears patients, vitals, assessments, and overrides (audit event retained).")
        confirm_reset = st.checkbox("Confirm reset", key="confirm_reset_box")
        if st.button("Clear All Patient Data", disabled=not confirm_reset, width="stretch"):
            db.clear_all_data(actor="Dashboard User")
            st.session_state["selected_patient_id"] = None
            st.session_state["reassess_patient_id"] = None
            st.session_state["last_reassessment_result"] = None
            st.session_state["last_registration_result"] = None
            st.session_state["last_surge_summary"] = None
            st.session_state["last_surge_deterioration"] = None
            st.session_state["next_flash"] = ("info", "Workspace cleared. Audit log retained.")
            st.rerun()

    st.divider()
    with st.expander("Synthetic Protocol Rules"):
        st.caption(f"Protocol: {active_protocol.protocol_name}")
        st.caption("Validated clinically: NO (demo only)")
        for rule in active_protocol.rules:
            st.caption(f"• {rule.rule_id} [{rule.tier}]: {rule.label}")

    st.divider()
    st.markdown("**System Status**")
    st.caption("Database: SQLite (local)")
    st.caption("Triage Engine: Synthetic Demo Rules")
    st.caption(
        f"Gemini API Key: {'Configured' if ext_status['api_key_configured'] else 'Missing (Fallback Active)'}"
    )
    st.caption(f"Model: {ext_status['model']}")


# ---------------------------------------------------------------------------
# Header & action bar
# ---------------------------------------------------------------------------
now_display = datetime.now().strftime("%d %b %Y · %H:%M")
gemini_chip = (
    '<span class="tf-chip tf-chip-green">Gemini Ready</span>'
    if ext_status["api_key_configured"]
    else '<span class="tf-chip tf-chip-slate">Extraction: Deterministic Fallback</span>'
)

header_left, header_right = st.columns([2.9, 2.5])
with header_left:
    st.markdown(
        f"""
        <div class="tf-header">
            <p class="tf-title">TRIAGEFLOW AI</p>
            <p class="tf-subtitle">AI-Assisted Emergency Patient Prioritisation System · {html.escape(now_display)}</p>
            <div>
                <span class="tf-chip tf-chip-blue">SQLite Audit Active</span>
                <span class="tf-chip tf-chip-amber">Protocol: SYNTHETIC-DEMO-v1 (Non-Clinical)</span>
                {gemini_chip}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with header_right:
    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    btn_col1, btn_col2, btn_col3 = st.columns(3)
    with btn_col1:
        if st.button("⚡ Surge Sim (40)", width="stretch"):
            _navigate("surge")
    with btn_col2:
        if st.button("➕ Register Patient", type="primary", width="stretch"):
            _navigate("register")
    with btn_col3:
        if st.button("🔄 Reassess Patient", width="stretch"):
            _navigate("reassess")

st.markdown(
    f'<div class="tf-safety-banner"><strong>Safety Notice:</strong> {html.escape(SAFETY_DISCLAIMER)}</div>',
    unsafe_allow_html=True,
)
_show_flash()


# ---------------------------------------------------------------------------
# View: Patient Surge Simulation (40 Fictional Patients + Deterioration Demo)
# ---------------------------------------------------------------------------
def render_surge_simulation_view() -> None:
    top_l, top_r = st.columns([4, 1])
    with top_l:
        st.subheader("⚡ Patient Surge Simulation (40 Fictional Patients)")
        st.caption(
            "Generates 40 distinct fictional patients arriving within a 1-hour window, processes every "
            "record through information extraction and the SYNTHETIC-DEMO-v1 rule engine, and lets you "
            "simulate deterioration to inspect reassessment alerts, queue shifts, and manual overrides."
        )
    with top_r:
        if st.button("← Back to Dashboard", width="stretch"):
            _navigate("dashboard")

    # Controls bar
    st.markdown('<div class="tf-panel">', unsafe_allow_html=True)
    sc1, sc2, sc3 = st.columns([2.0, 1.5, 1.5])
    with sc1:
        run_btn = st.button(
            "🚀 Run 40-Patient Surge Simulation",
            type="primary",
            width="stretch",
        )
    with sc2:
        clear_before = st.checkbox(
            "Replace existing patients",
            value=False,
            help="Clears current patients before loading SURGE-001 through SURGE-040 (audit log retained).",
        )
    with sc3:
        use_gemini_surge = st.checkbox(
            "Use Gemini API (if configured)",
            value=False,
            disabled=not ext_status["api_key_configured"],
            help="Offline deterministic extraction is used by default for fast 40-patient processing.",
        )
    st.markdown("</div>", unsafe_allow_html=True)

    if run_btn:
        with st.spinner("Processing 40 fictional patients through extraction and triage pipeline..."):
            summary = run_surge_simulation(
                db_manager=db,
                use_gemini=use_gemini_surge,
                clear_existing=clear_before,
                actor="Surge Simulator",
            )
        st.session_state["last_surge_summary"] = summary
        st.session_state["last_surge_deterioration"] = None
        st.rerun()

    surge_summary = st.session_state.get("last_surge_summary")
    if surge_summary:
        modes_str = ", ".join(f"{k}: {v}" for k, v in surge_summary["extraction_modes"].items()) or "none"
        st.success(
            f"Surge batch processed: **{surge_summary['inserted']} added**, "
            f"**{surge_summary['skipped']} skipped** (already present) · "
            f"Incomplete: **{surge_summary['incomplete_count']}** · "
            f"Conflicts: **{surge_summary['conflict_count']}** · "
            f"Extraction: `{modes_str}`."
        )

    queue_df = queue_agent.get_sorted_queue()
    metrics = queue_agent.get_metrics()

    # Surge KPI row
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        _render_kpi_card("Queue Total", metrics["total"], "#0F172A", "#0284C7", "Active patients")
    with k2:
        _render_kpi_card("Immediate", metrics["immediate"], "#B91C1C", "#DC2626", "Tier 1")
    with k3:
        _render_kpi_card("Urgent", metrics["urgent"], "#B45309", "#D97706", "Tier 2")
    with k4:
        _render_kpi_card("Non-Urgent", metrics["non_urgent"], "#047857", "#059669", "Tier 3")
    with k5:
        _render_kpi_card("Pending", metrics["pending"], "#334155", "#64748B", "Conflicts / sparse")
    with k6:
        _render_kpi_card(
            "Incomplete",
            metrics["incomplete"],
            "#BE123C",
            "#F43F5E",
            f"{metrics['review_needed']} need review",
        )

    if queue_df.empty:
        st.info("Click **Run 40-Patient Surge Simulation** above to populate and evaluate the 1-hour patient surge.")
        return

    # Visual charts: Priority Distribution & 1-Hour Arrival Timeline
    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown('<div class="tf-section-title">Priority Distribution (Synthetic Demo Rules)</div>', unsafe_allow_html=True)
        dist_df = pd.DataFrame(
            {
                "Category": PRIORITY_OPTIONS,
                "Patients": [
                    int((queue_df["current_priority"] == p).sum()) for p in PRIORITY_OPTIONS
                ],
            }
        ).set_index("Category")
        st.bar_chart(dist_df, height=220)

    with ch2:
        st.markdown('<div class="tf-section-title">1-Hour Arrival Timeline</div>', unsafe_allow_html=True)
        parsed_times = pd.to_datetime(queue_df["arrival_time"], errors="coerce").dropna()
        if not parsed_times.empty:
            bucket_df = (
                parsed_times.dt.floor("10min")
                .value_counts()
                .sort_index()
                .rename_axis("Time Bucket")
                .to_frame("Arrivals")
            )
            bucket_df.index = bucket_df.index.strftime("%H:%M")
            st.bar_chart(bucket_df, height=220)
        else:
            st.caption("No valid arrival timestamps to plot.")

    st.divider()

    # Interactive Deterioration Simulation & Queue Shift Panel
    st.markdown(
        '<div class="tf-section-title">Interactive Deterioration Simulation & Queue Impact</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Select a patient (defaults to a lower-urgency patient so queue jump is clearly visible) "
        "and click **Simulate Patient Deterioration** to inject synthetic demonstration readings, "
        "trigger reassessment, flag for staff review, and inspect how the priority queue shifts."
    )

    # Smart default: prefer first Non-Urgent patient, then Urgent, then first in queue
    patient_ids = queue_df["patient_id"].tolist()
    non_urgent_ids = queue_df[queue_df["current_priority"] == PRIORITY_NON_URGENT]["patient_id"].tolist()
    urgent_ids = queue_df[queue_df["current_priority"] == PRIORITY_URGENT]["patient_id"].tolist()
    default_target = non_urgent_ids[0] if non_urgent_ids else (urgent_ids[0] if urgent_ids else patient_ids[0])
    default_idx = patient_ids.index(default_target) if default_target in patient_ids else 0

    dc1, dc2 = st.columns([2.7, 1.5])
    with dc1:
        sim_pid = st.selectbox(
            "Select patient to simulate deterioration",
            options=patient_ids,
            index=default_idx,
            format_func=lambda pid: (
                f"#{int(queue_df.loc[queue_df['patient_id'] == pid, 'queue_position'].iloc[0])} · {pid} — "
                f"{queue_df.loc[queue_df['patient_id'] == pid, 'current_priority'].iloc[0]} — "
                f"{queue_df.loc[queue_df['patient_id'] == pid, 'chief_complaint'].iloc[0] or 'Incomplete intake'}"
            ),
            key="surge_det_select",
        )
    with dc2:
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        det_clicked = st.button(
            "Simulate Patient Deterioration",
            type="primary",
            width="stretch",
        )

    if det_clicked:
        det_outcome = simulate_patient_deterioration(
            db_manager=db,
            monitoring_agent=monitoring_agent,
            queue_agent=queue_agent,
            patient_id=sim_pid,
            actor="Surge Simulator",
        )
        st.session_state["last_surge_deterioration"] = det_outcome
        st.session_state["selected_patient_id"] = sim_pid
        st.rerun()

    det_state = st.session_state.get("last_surge_deterioration")
    if det_state:
        target_pid = det_state["patient_id"]
        bv = det_state["before_vitals"]
        av = det_state["after_vitals"]
        re_info = det_state["reassessment"]
        det_info = re_info["deterioration"]

        if not det_state.get("live_resolved"):
            st.error(
                f"**⚠ STAFF REVIEW REQUESTED — Synthetic Deterioration Event ({target_pid}):** "
                f"{det_info['summary']} "
                "*(Active queue tier is held pending human approval or manual override.)*"
            )
        else:
            st.success(
                f"**✓ Staff Decision Applied ({target_pid}):** {det_state['live_resolution_label']} — "
                f"Queue position updated: **#{det_state['before_position']} → #{det_state['live_position_after']}**."
            )

        # Before vs After Vitals + Queue Rank Impact cards
        v1, v2, v3, v4, v5 = st.columns(5)
        with v1:
            _render_kpi_card(
                "Heart Rate (bpm)",
                int(av["heart_rate"]),
                "#B91C1C",
                "#DC2626",
                f"Before: {_fmt_val(bv['heart_rate'])} (synthetic)",
            )
        with v2:
            st.markdown(
                f"""
                <div class="tf-kpi" style="border-top: 4px solid #DC2626;">
                    <div class="tf-kpi-label">Blood Pressure</div>
                    <div class="tf-kpi-value" style="color:#B91C1C;font-size:1.55rem;">{html.escape(str(av['blood_pressure']))}</div>
                    <div class="tf-kpi-note">Before: {html.escape(_fmt_val(bv['blood_pressure']))} (synthetic)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with v3:
            _render_kpi_card(
                "SpO2 (%)",
                int(av["oxygen_saturation"]),
                "#B91C1C",
                "#DC2626",
                f"Before: {_fmt_val(bv['oxygen_saturation'], '%')} (synthetic)",
            )
        with v4:
            st.markdown(
                f"""
                <div class="tf-kpi" style="border-top: 4px solid #D97706;">
                    <div class="tf-kpi-label">Temperature (°C)</div>
                    <div class="tf-kpi-value" style="color:#B45309;font-size:1.55rem;">{av['temperature']}</div>
                    <div class="tf-kpi-note">Before: {html.escape(_fmt_val(bv['temperature'], ' °C'))} (synthetic)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with v5:
            shown_after_pos = (
                det_state["live_position_after"]
                if det_state.get("live_resolved")
                else det_state["projected_position"]
            )
            delta_num = det_state["before_position"] - shown_after_pos
            label_title = "Live Queue Rank" if det_state.get("live_resolved") else "Projected Rank"
            shift_txt = (
                f"Before: #{det_state['before_position']} (↑ {delta_num} spots)"
                if delta_num > 0
                else f"Before: #{det_state['before_position']}"
            )
            st.markdown(
                f"""
                <div class="tf-kpi" style="border-top: 4px solid #0284C7;">
                    <div class="tf-kpi-label">{label_title}</div>
                    <div class="tf-kpi-value" style="color:#0369A1;">#{shown_after_pos}</div>
                    <div class="tf-kpi-note">{html.escape(shift_txt)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Human-in-the-loop resolution controls (Accept suggestion or Manual Override)
        if not det_state.get("live_resolved"):
            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
            hl1, hl2 = st.columns(2)
            with hl1:
                with st.form("surge_accept_suggestion_form"):
                    st.markdown(f"**Approve Suggestion: `{det_state['suggested_priority']}`**")
                    st.caption("Confirms staff review and moves patient up in the live priority queue.")
                    acc_staff = st.text_input("Authorized Staff ID *", value="Charge RN")
                    if st.form_submit_button("Accept Suggested Priority & Update Queue", type="primary", width="stretch"):
                        monitoring_agent.accept_suggested_priority(
                            patient_id=target_pid,
                            staff_id=acc_staff,
                            notes="Approved after simulated deterioration review.",
                        )
                        live_after = queue_agent.get_sorted_queue()
                        live_pos = int(
                            live_after.loc[live_after["patient_id"] == target_pid, "queue_position"].iloc[0]
                        )
                        det_state["live_resolved"] = True
                        det_state["live_position_after"] = live_pos
                        det_state["live_resolution_label"] = (
                            f"Approved '{det_state['suggested_priority']}' by {acc_staff}"
                        )
                        det_state["comparison_live_df"] = build_queue_comparison_df(
                            det_state["before_queue_df"], live_after, target_pid
                        )
                        st.session_state["last_surge_deterioration"] = det_state
                        st.rerun()

            with hl2:
                with st.form("surge_manual_override_form"):
                    st.markdown("**Manual Priority Override (Audit Logged)**")
                    om1, om2 = st.columns(2)
                    with om1:
                        ov_tier = st.selectbox("Override Tier", options=PRIORITY_OPTIONS, index=1)
                    with om2:
                        ov_staff = st.text_input("Staff ID *", placeholder="e.g., DR-201")
                    ov_reason = st.text_input(
                        "Reason for Override *",
                        placeholder="Required rationale logged to audit trail",
                    )
                    if st.form_submit_button("Apply Manual Override & Update Queue", width="stretch"):
                        try:
                            db.update_priority_override(
                                patient_id=target_pid,
                                new_priority=ov_tier,
                                staff_id=ov_staff,
                                reason=ov_reason,
                            )
                            live_after = queue_agent.get_sorted_queue()
                            live_pos = int(
                                live_after.loc[live_after["patient_id"] == target_pid, "queue_position"].iloc[0]
                            )
                            det_state["live_resolved"] = True
                            det_state["live_position_after"] = live_pos
                            det_state["live_resolution_label"] = (
                                f"Manual override to '{ov_tier}' by {ov_staff}"
                            )
                            det_state["comparison_live_df"] = build_queue_comparison_df(
                                det_state["before_queue_df"], live_after, target_pid
                            )
                            st.session_state["last_surge_deterioration"] = det_state
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))

        # Before vs After Queue Comparison Table
        comp_df = (
            det_state["comparison_live_df"]
            if det_state.get("live_resolved") and det_state.get("comparison_live_df") is not None
            else det_state["comparison_projected_df"]
        )
        comp_label = (
            "Live Queue Changes (Before → After Staff Review)"
            if det_state.get("live_resolved")
            else "Projected Queue Shift Once Staff Approves Suggestion (Before → After)"
        )
        st.markdown(f"**{comp_label}**")
        moved_df = comp_df[(comp_df["Shift"] != "—") | (comp_df["Target"] != "")].copy()
        st.dataframe(moved_df if not moved_df.empty else comp_df.head(15), width="stretch", hide_index=True)

    st.divider()

    # Full resulting surge priority queue
    st.markdown('<div class="tf-section-title">Resulting Priority Queue</div>', unsafe_allow_html=True)
    sf1, sf2, sf3, sf4 = st.columns([2.0, 1.3, 1.0, 1.1])
    with sf1:
        s_query = st.text_input(
            "Search surge queue",
            placeholder="Search ID, complaint, symptoms, or summary",
            label_visibility="collapsed",
            key="surge_search",
        )
    with sf2:
        s_prio = st.selectbox(
            "Surge priority filter",
            options=["All"] + PRIORITY_OPTIONS,
            label_visibility="collapsed",
            key="surge_prio_filter",
        )
    with sf3:
        s_inc = st.checkbox("Incomplete only", value=False, key="surge_inc_only")
    with sf4:
        s_rev = st.checkbox("Needs review only", value=False, key="surge_rev_only")

    filtered_q = queue_agent.get_sorted_queue(
        priority_filter=s_prio,
        search_query=s_query,
        incomplete_only=s_inc,
        review_needed_only=s_rev,
    )
    if filtered_q.empty:
        st.info("No patients match the selected filters.")
    else:
        q_display = pd.DataFrame(
            {
                "#": filtered_q["queue_position"],
                "Patient ID": filtered_q["patient_id"],
                "Active Priority": filtered_q["current_priority"],
                "Suggested": filtered_q["suggested_priority"].fillna(filtered_q["current_priority"]),
                "Status": [
                    _review_status_label(filtered_q.iloc[i]) for i in range(len(filtered_q))
                ],
                "Age": filtered_q["age"].apply(lambda v: _fmt_val(v)),
                "Chief Complaint": filtered_q["chief_complaint"].fillna("—"),
                "HR": filtered_q["heart_rate"].apply(lambda v: _fmt_val(v)),
                "BP": filtered_q["blood_pressure"].apply(lambda v: _fmt_val(v)),
                "SpO2": filtered_q["oxygen_saturation"].apply(lambda v: _fmt_val(v, "%")),
                "Temp": filtered_q["temperature"].apply(lambda v: _fmt_val(v)),
                "Missing": filtered_q["missing_count"].apply(lambda c: f"{c} missing" if c > 0 else "Complete"),
                "Conflicts": filtered_q["conflict_count"].apply(lambda c: f"{c} flag(s)" if c > 0 else "None"),
                "Arrival Time": filtered_q["arrival_time"].fillna("—"),
                "Position Reason": filtered_q["position_reason"],
            }
        )
        st.dataframe(q_display, width="stretch", hide_index=True)

    st.divider()
    render_audit_section(compact=True)


# ---------------------------------------------------------------------------
# View: Patient Registration (Intake -> Extraction -> Rule Engine -> Audit)
# ---------------------------------------------------------------------------
def render_registration_view() -> None:
    top_l, top_r = st.columns([4, 1])
    with top_l:
        st.subheader("Patient Registration / Intake Form")
        st.caption(
            "Pipeline: Intake Validation → Information Extraction (Gemini or deterministic fallback) → "
            "Independent Synthetic Rule Engine → SQLite Audit Log. Incomplete records are allowed."
        )
    with top_r:
        if st.button("← Back to Dashboard", width="stretch"):
            _navigate("dashboard")

    if "reg_patient_id" not in st.session_state:
        st.session_state["reg_patient_id"] = _generate_patient_id()

    gen_col, _ = st.columns([1.3, 4])
    with gen_col:
        if st.button("Generate Next Patient ID", width="stretch"):
            st.session_state["reg_patient_id"] = _generate_patient_id()
            st.rerun()

    with st.form("patient_registration_form", clear_on_submit=False):
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("##### Identification & Arrival")
            patient_id = st.text_input(
                "Patient ID *",
                value=st.session_state["reg_patient_id"],
                placeholder="e.g., TF-1009",
            )
            age_raw = st.text_input("Age (years)", placeholder="Leave blank if unknown")
            arrival_unknown = st.checkbox("Arrival time unknown", value=False)
            arrival_default = datetime.now().strftime("%Y-%m-%d %H:%M")
            arrival_raw = st.text_input(
                "Arrival Time (YYYY-MM-DD HH:MM)",
                value=arrival_default,
                disabled=arrival_unknown,
            )
            chief_complaint = st.text_input(
                "Chief Complaint",
                placeholder="e.g., Chest discomfort, dizziness, ankle swelling",
            )
            symptoms = st.text_area(
                "Symptoms",
                height=85,
                placeholder="Observed or reported symptoms (optional)",
            )

        with col_right:
            st.markdown("##### Initial Vital Readings (Optional)")
            v_col1, v_col2 = st.columns(2)
            with v_col1:
                heart_rate_raw = st.text_input("Heart Rate (bpm)", placeholder="e.g., 88")
                spo2_raw = st.text_input("Oxygen Saturation (%)", placeholder="e.g., 98")
            with v_col2:
                blood_pressure = st.text_input("Blood Pressure (mmHg)", placeholder="e.g., 120/80")
                temp_raw = st.text_input("Temperature (°C)", placeholder="e.g., 37.0")
            medical_history = st.text_area(
                "Medical History",
                height=85,
                placeholder="Known conditions, allergies, relevant history (optional)",
            )

        st.markdown("##### Natural-Language Intake Note (For Gemini / Fallback Extraction)")
        free_text_note = st.text_area(
            "Free-Text Intake Note (optional)",
            height=90,
            placeholder=(
                "Example: Patient arrived reporting dizziness for 2 hours and nausea, "
                "no fall reported. Prior note mentions HR 95 bpm."
            ),
            help="Parsed into structured JSON and a concise non-diagnostic summary. Never used to assign final clinical priority.",
        )

        st.markdown("##### Human Supervision (Optional Direct Override)")
        assign_col1, assign_col2 = st.columns([2, 2])
        with assign_col1:
            initial_priority_choice = st.selectbox(
                "Review Category Assignment",
                options=[
                    "Use independent rule engine suggestion (recommended)",
                    PRIORITY_IMMEDIATE,
                    PRIORITY_URGENT,
                    PRIORITY_NON_URGENT,
                    PRIORITY_PENDING,
                ],
                help="Rule engine suggestions always await qualified staff review.",
            )
        with assign_col2:
            actor = st.text_input("Registered By (Staff ID / Role)", value="Intake Nurse")

        submitted = st.form_submit_button(
            "Run Agent Pipeline & Save Patient",
            type="primary",
            width="stretch",
        )

    if submitted:
        errors: list[str] = []
        age_val, err = _parse_optional_int(age_raw, "Age")
        if err:
            errors.append(err)
        hr_val, err = _parse_optional_float(heart_rate_raw, "Heart Rate")
        if err:
            errors.append(err)
        spo2_val, err = _parse_optional_float(spo2_raw, "Oxygen Saturation")
        if err:
            errors.append(err)
        temp_val, err = _parse_optional_float(temp_raw, "Temperature")
        if err:
            errors.append(err)
        if not (patient_id or "").strip():
            errors.append("Patient ID is required.")
        if errors:
            for msg in errors:
                st.error(msg)
            return

        arrival_time_val = None if arrival_unknown else (arrival_raw.strip() or None)
        raw_record = {
            "patient_id": patient_id.strip(),
            "age": age_val,
            "chief_complaint": chief_complaint,
            "symptoms": symptoms,
            "heart_rate": hr_val,
            "blood_pressure": blood_pressure,
            "oxygen_saturation": spo2_val,
            "temperature": temp_val,
            "medical_history": medical_history,
            "arrival_time": arrival_time_val,
        }
        requested_priority = (
            None
            if initial_priority_choice.startswith("Use independent rule engine")
            else initial_priority_choice
        )

        try:
            with st.spinner("Running intake validation, extraction agent, and rule engine..."):
                result = intake_agent.register(
                    raw_record=raw_record,
                    actor=actor,
                    requested_staff_priority=requested_priority,
                    free_text_note=free_text_note,
                    run_extraction=True,
                )
        except ValueError as exc:
            st.error(str(exc))
            return

        st.session_state["selected_patient_id"] = result["patient_id"]
        st.session_state["reg_patient_id"] = _generate_patient_id()
        st.session_state["last_registration_result"] = result

    last_reg = st.session_state.get("last_registration_result")
    if last_reg:
        st.divider()
        st.success(
            f"Patient **{last_reg['patient_id']}** registered. Suggested/Active category: **{last_reg['priority']}** "
            f"(Staff review required: **{'Yes' if last_reg['requires_staff_review'] else 'No'}**)."
        )
        ext_res = last_reg.get("extraction_result") or {}
        mode_label = (
            f"Gemini ({ext_res.get('model_used')})"
            if ext_res.get("extraction_mode") == "gemini"
            else f"Deterministic Fallback ({ext_res.get('fallback_reason')})"
        )
        st.markdown(
            f"""
            <div class="tf-panel">
                <div><strong>Extraction Source:</strong> {html.escape(mode_label)}</div>
                <div class="tf-summary-box"><strong>Concise Non-Diagnostic Summary:</strong> {html.escape(last_reg.get('ai_summary') or '—')}</div>
                <div style="margin-top:0.55rem;font-size:0.88rem;"><strong>Rule-Engine Rationale:</strong> {html.escape(last_reg.get('rationale') or '')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if last_reg.get("missing_fields"):
            st.warning(
                f"Incomplete intake — **{len(last_reg['missing_fields'])} missing field(s)**: "
                + ", ".join(last_reg["missing_fields"])
            )
        if last_reg.get("conflict_flags"):
            st.error(
                "**Conflict / Data Flags Detected:** " + " | ".join(last_reg["conflict_flags"])
            )
        with st.expander("View Structured Extraction JSON"):
            st.json(ext_res.get("structured_data") or {})

        c1, c2 = st.columns(2)
        with c1:
            if st.button("View Patient on Dashboard", width="stretch"):
                _navigate("dashboard")
        with c2:
            if st.button("Open in Monitoring / Reassessment", width="stretch"):
                _navigate("reassess", patient_id=last_reg["patient_id"])


# ---------------------------------------------------------------------------
# View: Dynamic Reassessment & Monitoring
# ---------------------------------------------------------------------------
def render_reassessment_view() -> None:
    top_l, top_r = st.columns([4, 1])
    with top_l:
        st.subheader("Dynamic Reassessment & Deterioration Monitoring")
        st.caption(
            "Enter new vital readings or observations to trigger rule-engine reassessment, "
            "compare previous vs new suggestions, and highlight potential deterioration for staff review."
        )
    with top_r:
        if st.button("← Back to Dashboard", width="stretch"):
            _navigate("dashboard")

    all_df = queue_agent.get_sorted_queue()
    if all_df.empty:
        st.info("No patients are currently registered. Register a patient or load demo data first.")
        return

    patient_ids = all_df["patient_id"].tolist()
    default_id = st.session_state.get("reassess_patient_id") or st.session_state.get(
        "selected_patient_id"
    )
    default_idx = patient_ids.index(default_id) if default_id in patient_ids else 0

    selected_id = st.selectbox(
        "Select Patient to Reassess",
        options=patient_ids,
        index=default_idx,
        format_func=lambda pid: (
            f"#{int(all_df.loc[all_df['patient_id'] == pid, 'queue_position'].iloc[0])} · {pid} — "
            f"{all_df.loc[all_df['patient_id'] == pid, 'current_priority'].iloc[0]} — "
            f"{all_df.loc[all_df['patient_id'] == pid, 'chief_complaint'].iloc[0] or 'No complaint'}"
        ),
    )
    if selected_id != st.session_state.get("reassess_patient_id"):
        st.session_state["reassess_patient_id"] = selected_id
        st.session_state["last_reassessment_result"] = None

    patient = db.get_patient(selected_id)
    if patient is None:
        st.error("Selected patient could not be loaded.")
        return

    current_missing = identify_missing_fields(patient)
    st.markdown(
        f"""
        <div class="tf-panel">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <div>
                    <strong style="font-size:1.08rem;">{html.escape(patient['patient_id'])}</strong>
                    &nbsp; Queue Tier: {_priority_badge_html(patient['current_priority'])}
                    &nbsp; Latest Suggestion: {_priority_badge_html(patient.get('suggested_priority') or patient['current_priority'])}
                </div>
                <div style="font-size:0.84rem;color:#475569;">
                    Status: <strong>{html.escape(_review_status_label(patient))}</strong>
                </div>
            </div>
            <div style="margin-top:0.5rem;font-size:0.9rem;color:#334155;">
                <strong>Latest Vitals:</strong>
                HR: {html.escape(_fmt_val(patient.get('heart_rate'), ' bpm'))} ·
                BP: {html.escape(_fmt_val(patient.get('blood_pressure')))} ·
                SpO2: {html.escape(_fmt_val(patient.get('oxygen_saturation'), '%'))} ·
                Temp: {html.escape(_fmt_val(patient.get('temperature'), ' °C'))}
            </div>
            <div style="margin-top:0.45rem;">
                <span style="font-size:0.82rem;color:#475569;font-weight:600;">Missing fields: </span>
                {_render_missing_pills(current_missing)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form(f"reassess_form_{selected_id}"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("##### New Vital Readings")
            st.caption("Leave blank if not re-measured during this check.")
            vr1, vr2 = st.columns(2)
            with vr1:
                hr_raw = st.text_input("Heart Rate (bpm)", placeholder="e.g., 130")
                spo2_raw = st.text_input("Oxygen Saturation (%)", placeholder="e.g., 90")
            with vr2:
                bp_raw = st.text_input("Blood Pressure (mmHg)", placeholder="e.g., 88/58")
                temp_raw = st.text_input("Temperature (°C)", placeholder="e.g., 38.4")
            notes = st.text_area(
                "New Clinical Observation Note (optional)",
                height=90,
                placeholder="Triggers extraction update when filled (no diagnosis).",
            )

        with col2:
            st.markdown("##### Update Missing / Changed Details")
            age_val_init = "" if patient.get("age") is None else str(patient.get("age"))
            age_raw = st.text_input("Age (years)", value=age_val_init)
            chief_complaint = st.text_input(
                "Chief Complaint", value=patient.get("chief_complaint") or ""
            )
            symptoms = st.text_area("Symptoms", value=patient.get("symptoms") or "", height=75)
            medical_history = st.text_area(
                "Medical History", value=patient.get("medical_history") or "", height=75
            )

        st.markdown("##### Human-in-the-Loop Action")
        action_mode = st.radio(
            "How should the active queue priority be handled?",
            options=[
                "Flag for staff review before changing active queue (recommended)",
                "Review & accept new rule-engine suggestion immediately",
                "Override active queue priority with documented reason",
            ],
            horizontal=False,
        )
        ov1, ov2, ov3 = st.columns([1.4, 1.2, 2.2])
        with ov1:
            override_choice = st.selectbox(
                "Override Priority (if overriding)",
                options=PRIORITY_OPTIONS,
            )
        with ov2:
            actor = st.text_input("Staff ID / Name *", value="Triage RN")
        with ov3:
            override_reason = st.text_input(
                "Reason (required for override)",
                placeholder="Document clinical review rationale for audit trail",
            )

        submitted = st.form_submit_button(
            "Record Readings & Run Reassessment",
            type="primary",
            width="stretch",
        )

    if submitted:
        errors: list[str] = []
        hr_val, err = _parse_optional_float(hr_raw, "Heart Rate")
        if err:
            errors.append(err)
        spo2_val, err = _parse_optional_float(spo2_raw, "Oxygen Saturation")
        if err:
            errors.append(err)
        temp_val, err = _parse_optional_float(temp_raw, "Temperature")
        if err:
            errors.append(err)
        age_val, err = _parse_optional_int(age_raw, "Age")
        if err:
            errors.append(err)
        if not actor.strip():
            errors.append("Staff ID / Name is required.")

        override_prio = None
        accept_sugg = False
        if action_mode.startswith("Review & accept"):
            accept_sugg = True
        elif action_mode.startswith("Override active"):
            override_prio = override_choice
            if not override_reason.strip():
                errors.append("Please enter a reason when overriding priority.")

        if errors:
            for msg in errors:
                st.error(msg)
            return

        result = monitoring_agent.submit_reassessment(
            patient_id=selected_id,
            new_vitals={
                "heart_rate": hr_val,
                "blood_pressure": bp_raw,
                "oxygen_saturation": spo2_val,
                "temperature": temp_val,
            },
            updated_fields={
                "age": age_val,
                "chief_complaint": chief_complaint,
                "symptoms": symptoms,
                "medical_history": medical_history,
            },
            notes=notes,
            actor=actor,
            override_priority=override_prio,
            override_reason=override_reason if override_prio else None,
            accept_suggestion=accept_sugg,
        )
        st.session_state["selected_patient_id"] = selected_id
        st.session_state["last_reassessment_result"] = result
        st.rerun()

    last_re = st.session_state.get("last_reassessment_result")
    if last_re and last_re.get("patient_id") == selected_id:
        det = last_re["deterioration"]
        if det["deterioration_detected"]:
            st.error(
                f"**⚠ POTENTIAL DETERIORATION DETECTED (Synthetic Demo Alert):** {det['summary']}"
            )
        else:
            st.success("Reassessment recorded — no escalation or synthetic delta alert triggered.")

        st.markdown(
            f"""
            <div class="tf-panel">
                <div><strong>Comparison:</strong>
                    Previous Suggestion {_priority_badge_html(last_re['previous_suggested_priority'])}
                    &nbsp;→&nbsp;
                    New Suggestion {_priority_badge_html(last_re['suggested_priority'])}
                    &nbsp;|&nbsp;
                    Active Queue Tier: {_priority_badge_html(last_re['new_priority'])}
                </div>
                <div style="margin-top:0.5rem;font-size:0.88rem;"><strong>Rationale:</strong> {html.escape(last_re['rationale'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if last_re["conflict_flags"]:
            st.warning("Conflict / Data Flags: " + " | ".join(last_re["conflict_flags"]))

        if last_re["requires_staff_review"]:
            st.info(
                "Staff review requested before updating the active queue tier."
            )
            acc_col1, acc_col2 = st.columns([2, 1])
            with acc_col1:
                approver_id = st.text_input("Approving Staff ID", value="Charge RN", key="re_approve_staff")
            with acc_col2:
                st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
                if st.button("Accept Suggested Priority Now", type="primary", width="stretch"):
                    monitoring_agent.accept_suggested_priority(
                        patient_id=selected_id,
                        staff_id=approver_id,
                        notes="Accepted after reassessment alert review.",
                    )
                    st.session_state["last_reassessment_result"] = None
                    st.session_state["next_flash"] = (
                        "success",
                        f"Approved suggestion '{last_re['suggested_priority']}' for {selected_id}. Queue updated.",
                    )
                    st.rerun()

    st.divider()
    hist_col1, hist_col2 = st.columns(2)
    with hist_col1:
        st.markdown("##### Vital Readings History")
        st.dataframe(db.get_vital_history_df(selected_id), width="stretch", hide_index=True)
    with hist_col2:
        st.markdown("##### Previous Recommendations & Assessments")
        st.dataframe(db.get_assessment_history_df(selected_id), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Audit History component
# ---------------------------------------------------------------------------
def render_audit_section(compact: bool = False) -> None:
    if not compact:
        top_l, top_r = st.columns([4, 1])
        with top_l:
            st.subheader("Audit History & Accountability Log")
            st.caption(
                "Every registration, extraction, assessment, reassessment, deterioration alert, "
                "record correction, recommendation approval, and staff override is timestamped."
            )
        with top_r:
            if st.button("← Back to Dashboard", width="stretch"):
                _navigate("dashboard")
    else:
        st.markdown('<div class="tf-section-title">Audit History</div>', unsafe_allow_html=True)

    tab_logs, tab_assessments, tab_overrides = st.tabs(
        ["Audit Logs", "Assessment History", "Staff Overrides"]
    )

    with tab_logs:
        f_col1, f_col2, f_col3 = st.columns([1.6, 1.4, 1.0])
        with f_col1:
            event_types = ["All"] + db.get_distinct_event_types()
            event_filter = st.selectbox(
                "Event Type",
                options=event_types,
                key=f"audit_event_filter_{'c' if compact else 'f'}",
            )
        with f_col2:
            pid_filter = st.text_input(
                "Filter by Patient ID",
                placeholder="e.g., TF-1001",
                key=f"audit_pid_filter_{'c' if compact else 'f'}",
            )
        with f_col3:
            limit_val = 25 if compact else 300
            logs_df = db.get_audit_logs_df(
                limit=limit_val,
                patient_id=pid_filter or None,
                event_type=event_filter,
            )
            if not logs_df.empty:
                st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
                st.download_button(
                    "Export CSV",
                    data=logs_df.to_csv(index=False).encode("utf-8"),
                    file_name="triageflow_audit_logs.csv",
                    mime="text/csv",
                    width="stretch",
                    key=f"dl_audit_{'c' if compact else 'f'}",
                )

        if logs_df.empty:
            st.info("No audit log entries match the current filter.")
        else:
            display_logs = logs_df.rename(
                columns={
                    "created_at": "Timestamp (UTC)",
                    "event_type": "Event",
                    "patient_id": "Patient ID",
                    "actor": "Actor",
                    "details": "Details",
                }
            )
            st.dataframe(
                display_logs[["Timestamp (UTC)", "Event", "Patient ID", "Actor", "Details"]],
                width="stretch",
                hide_index=True,
            )

    with tab_assessments:
        a_df = db.get_assessment_history_df()
        if a_df.empty:
            st.info("No assessment records yet.")
        else:
            st.dataframe(a_df.head(20) if compact else a_df, width="stretch", hide_index=True)

    with tab_overrides:
        o_df = db.get_staff_overrides_df()
        if o_df.empty:
            st.info("No staff overrides have been recorded yet.")
        else:
            st.dataframe(o_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# View: Main Dashboard
# ---------------------------------------------------------------------------
def render_dashboard_view() -> None:
    metrics = queue_agent.get_metrics()

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        _render_kpi_card(
            "Total Patients",
            metrics["total"],
            color="#0F172A",
            border_color="#0284C7",
            note=f"{metrics['incomplete']} missing fields · {metrics['review_needed']} need review",
        )
    with k2:
        _render_kpi_card(
            "Immediate Review",
            metrics["immediate"],
            color="#B91C1C",
            border_color="#DC2626",
            note="Priority tier 1",
        )
    with k3:
        _render_kpi_card(
            "Urgent Review",
            metrics["urgent"],
            color="#B45309",
            border_color="#D97706",
            note="Priority tier 2",
        )
    with k4:
        _render_kpi_card(
            "Non-Urgent",
            metrics["non_urgent"],
            color="#047857",
            border_color="#059669",
            note="Priority tier 3",
        )
    with k5:
        _render_kpi_card(
            "Pending Review",
            metrics["pending"],
            color="#334155",
            border_color="#64748B",
            note=f"{metrics['deterioration_alerts']} deterioration alert(s)",
        )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    if metrics["deterioration_alerts"] > 0:
        st.error(
            f"**⚠ Deterioration Alert:** {metrics['deterioration_alerts']} patient(s) have unreviewed "
            "escalation or synthetic vital-trend alerts requiring qualified staff review."
        )
    if metrics["incomplete"] > 0:
        st.warning(
            f"**Data Completeness Notice:** {metrics['incomplete']} patient record(s) have missing intake fields."
        )

    # Queue controls
    st.markdown('<div class="tf-section-title">Patient Priority Queue</div>', unsafe_allow_html=True)
    qf1, qf2, qf3, qf4 = st.columns([2.1, 1.3, 1.0, 1.1])
    with qf1:
        search_query = st.text_input(
            "Search queue",
            placeholder="Search ID, complaint, symptoms, history, or summary",
            label_visibility="collapsed",
        )
    with qf2:
        priority_filter = st.selectbox(
            "Priority filter",
            options=["All"] + PRIORITY_OPTIONS,
            label_visibility="collapsed",
        )
    with qf3:
        incomplete_only = st.checkbox("Incomplete only", value=False)
    with qf4:
        review_only = st.checkbox("Needs review only", value=False)

    queue_df = queue_agent.get_sorted_queue(
        priority_filter=priority_filter,
        search_query=search_query,
        incomplete_only=incomplete_only,
        review_needed_only=review_only,
    )

    if queue_df.empty:
        st.info("No patients match the current filters. Register a patient or load fictional demo data.")
    else:
        display_df = pd.DataFrame(
            {
                "#": queue_df["queue_position"],
                "Patient ID": queue_df["patient_id"],
                "Active Priority": queue_df["current_priority"],
                "Suggested": queue_df["suggested_priority"].fillna(queue_df["current_priority"]),
                "Review Status": [
                    _review_status_label(queue_df.iloc[i]) for i in range(len(queue_df))
                ],
                "Age": queue_df["age"].apply(lambda v: _fmt_val(v)),
                "Chief Complaint": queue_df["chief_complaint"].fillna("—"),
                "HR": queue_df["heart_rate"].apply(lambda v: _fmt_val(v)),
                "BP": queue_df["blood_pressure"].apply(lambda v: _fmt_val(v)),
                "SpO2": queue_df["oxygen_saturation"].apply(lambda v: _fmt_val(v, "%")),
                "Temp": queue_df["temperature"].apply(lambda v: _fmt_val(v)),
                "Missing": queue_df["missing_count"].apply(lambda c: f"{c} missing" if c > 0 else "Complete"),
                "Conflicts": queue_df["conflict_count"].apply(lambda c: f"{c} flag(s)" if c > 0 else "None"),
                "Position Reason": queue_df["position_reason"],
            }
        )
        st.dataframe(display_df, width="stretch", hide_index=True)

        # Patient Detail Snapshot & Human-in-the-Loop Panel
        st.markdown(
            '<div class="tf-section-title">Selected Patient Workspace & Human-in-the-Loop Review</div>',
            unsafe_allow_html=True,
        )
        patient_ids = queue_df["patient_id"].tolist()
        current_sel = st.session_state.get("selected_patient_id")
        sel_idx = patient_ids.index(current_sel) if current_sel in patient_ids else 0

        chosen_pid = st.selectbox(
            "Inspect patient record",
            options=patient_ids,
            index=sel_idx,
            format_func=lambda pid: (
                f"#{int(queue_df.loc[queue_df['patient_id'] == pid, 'queue_position'].iloc[0])} · {pid} — "
                f"{queue_df.loc[queue_df['patient_id'] == pid, 'current_priority'].iloc[0]} — "
                f"{queue_df.loc[queue_df['patient_id'] == pid, 'chief_complaint'].iloc[0] or 'No complaint'}"
            ),
        )
        st.session_state["selected_patient_id"] = chosen_pid

        patient = db.get_patient(chosen_pid)
        if patient:
            missing_list = identify_missing_fields(patient)
            conflicts = patient.get("conflict_flags") or []
            det_banner = ""
            if int(patient.get("deterioration_flag") or 0) == 1:
                det_banner = (
                    f'<div class="tf-conflict-box"><strong>⚠ Deterioration Alert (Staff Review Requested):</strong> '
                    f'{html.escape(patient.get("deterioration_note") or "Escalation flagged.")}</div>'
                )
            conflict_banner = ""
            if conflicts:
                conflict_banner = (
                    f'<div class="tf-conflict-box"><strong>Data / Conflict Flags:</strong> '
                    f'{html.escape(" | ".join(conflicts))}</div>'
                )

            demo_tag = (
                '<span class="tf-chip tf-chip-slate" style="margin-top:0;">Fictional Demo</span>'
                if patient.get("is_fictional_demo")
                else ""
            )
            mode_tag = html.escape(str(patient.get("extraction_mode") or "none"))
            suggested_p = patient.get("suggested_priority") or patient["current_priority"]

            st.markdown(
                f"""
                <div class="tf-panel">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                        <div>
                            <strong style="font-size:1.15rem;">{html.escape(patient['patient_id'])}</strong>
                            &nbsp; Active: {_priority_badge_html(patient['current_priority'])}
                            &nbsp; Suggested: {_priority_badge_html(suggested_p)}
                            &nbsp; {demo_tag}
                        </div>
                        <div style="font-size:0.84rem;color:#475569;">
                            Status: <strong>{html.escape(_review_status_label(patient))}</strong> ·
                            Arrival: <strong>{html.escape(_fmt_val(patient.get('arrival_time')))}</strong>
                        </div>
                    </div>
                    {det_banner}
                    {conflict_banner}
                    <div class="tf-summary-box">
                        <strong>Concise Summary ({mode_tag}):</strong>
                        {html.escape(patient.get('ai_summary') or 'No summary recorded yet.')}
                    </div>
                    <div style="margin-top:0.65rem;display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:0.75rem;font-size:0.9rem;">
                        <div><strong>Age:</strong> {html.escape(_fmt_val(patient.get('age')))}</div>
                        <div><strong>Chief Complaint:</strong><br>{html.escape(_fmt_val(patient.get('chief_complaint')))}</div>
                        <div><strong>Symptoms:</strong><br>{html.escape(_fmt_val(patient.get('symptoms')))}</div>
                        <div><strong>Medical History:</strong><br>{html.escape(_fmt_val(patient.get('medical_history')))}</div>
                        <div><strong>Latest Vitals:</strong><br>
                            HR {html.escape(_fmt_val(patient.get('heart_rate'), ' bpm'))} ·
                            BP {html.escape(_fmt_val(patient.get('blood_pressure')))} ·
                            SpO2 {html.escape(_fmt_val(patient.get('oxygen_saturation'), '%'))} ·
                            Temp {html.escape(_fmt_val(patient.get('temperature'), ' °C'))}
                        </div>
                    </div>
                    <div style="margin-top:0.65rem;">
                        <strong style="font-size:0.84rem;color:#334155;">Data Completeness:</strong>
                        {_render_missing_pills(missing_list)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            top_action_col, _ = st.columns([1.3, 3.0])
            with top_action_col:
                if st.button("🔄 Reassess / Enter New Readings", type="primary", width="stretch"):
                    _navigate("reassess", patient_id=chosen_pid)

            t_review, t_correct, t_json, t_history = st.tabs(
                [
                    "Human Review (Accept / Override)",
                    "Correct Patient Info",
                    "Extracted JSON",
                    "Previous Recommendations & Vitals",
                ]
            )

            with t_review:
                r1, r2 = st.columns(2)
                with r1:
                    st.markdown("**Accept Rule-Engine Suggestion**")
                    st.caption(f"Promotes '{suggested_p}' to active queue and clears review/alert flags.")
                    with st.form(f"accept_form_{chosen_pid}"):
                        acc_staff = st.text_input("Authorized Staff ID *", value="Charge RN")
                        acc_note = st.text_input("Review Note (optional)")
                        if st.form_submit_button("Accept Suggested Priority", width="stretch"):
                            try:
                                monitoring_agent.accept_suggested_priority(
                                    patient_id=chosen_pid,
                                    staff_id=acc_staff,
                                    notes=acc_note,
                                )
                                st.session_state["next_flash"] = (
                                    "success",
                                    f"Approved '{suggested_p}' for {chosen_pid}.",
                                )
                                st.rerun()
                            except ValueError as exc:
                                st.error(str(exc))

                with r2:
                    st.markdown("**Override Priority (Audit Logged)**")
                    with st.form(f"quick_override_{chosen_pid}"):
                        oc1, oc2 = st.columns(2)
                        with oc1:
                            new_prio = st.selectbox(
                                "Override Tier",
                                options=PRIORITY_OPTIONS,
                                index=PRIORITY_OPTIONS.index(patient["current_priority"])
                                if patient["current_priority"] in PRIORITY_OPTIONS
                                else 3,
                            )
                        with oc2:
                            staff_id = st.text_input("Staff ID *", placeholder="e.g., DR-102")
                        reason = st.text_input(
                            "Reason for Override *",
                            placeholder="Required rationale logged to audit trail",
                        )
                        if st.form_submit_button("Apply Override", width="stretch"):
                            try:
                                db.update_priority_override(
                                    patient_id=chosen_pid,
                                    new_priority=new_prio,
                                    staff_id=staff_id,
                                    reason=reason,
                                )
                                st.session_state["next_flash"] = (
                                    "success",
                                    f"Override recorded for {chosen_pid}: {new_prio}.",
                                )
                                st.rerun()
                            except ValueError as exc:
                                st.error(str(exc))

            with t_correct:
                with st.form(f"correct_info_{chosen_pid}"):
                    cc1, cc2 = st.columns(2)
                    with cc1:
                        c_age = st.text_input(
                            "Age", value="" if patient.get("age") is None else str(patient.get("age"))
                        )
                        c_complaint = st.text_input(
                            "Chief Complaint", value=patient.get("chief_complaint") or ""
                        )
                        c_arrival = st.text_input(
                            "Arrival Time", value=patient.get("arrival_time") or ""
                        )
                    with cc2:
                        c_symptoms = st.text_area(
                            "Symptoms", value=patient.get("symptoms") or "", height=75
                        )
                        c_history = st.text_area(
                            "Medical History", value=patient.get("medical_history") or "", height=75
                        )
                    cr1, cr2 = st.columns([1.2, 2.5])
                    with cr1:
                        c_staff = st.text_input("Staff ID *", placeholder="e.g., RN-204")
                    with cr2:
                        c_reason = st.text_input(
                            "Reason for Correction *", placeholder="e.g., Corrected intake typo"
                        )
                    if st.form_submit_button("Save Corrections & Re-evaluate", width="stretch"):
                        age_num, age_err = _parse_optional_int(c_age, "Age")
                        if age_err:
                            st.error(age_err)
                        else:
                            try:
                                monitoring_agent.correct_patient_info(
                                    patient_id=chosen_pid,
                                    updated_fields={
                                        "age": age_num,
                                        "chief_complaint": c_complaint,
                                        "symptoms": c_symptoms,
                                        "medical_history": c_history,
                                        "arrival_time": c_arrival,
                                    },
                                    staff_id=c_staff,
                                    reason=c_reason,
                                )
                                st.session_state["next_flash"] = (
                                    "success",
                                    f"Corrected record saved for {chosen_pid}; diff logged to audit trail.",
                                )
                                st.rerun()
                            except ValueError as exc:
                                st.error(str(exc))

            with t_json:
                st.caption(f"Extraction mode: {patient.get('extraction_mode') or 'none'}")
                st.json(patient.get("extracted_data") or {"message": "No structured extraction stored."})

            with t_history:
                hc1, hc2 = st.columns(2)
                with hc1:
                    st.caption("Vital Readings History")
                    st.dataframe(
                        db.get_vital_history_df(chosen_pid),
                        width="stretch",
                        hide_index=True,
                    )
                with hc2:
                    st.caption("Previous Recommendations & Assessments")
                    st.dataframe(
                        db.get_assessment_history_df(chosen_pid),
                        width="stretch",
                        hide_index=True,
                    )

    st.divider()
    render_audit_section(compact=True)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
view = st.session_state["active_view"]
if view == "surge":
    render_surge_simulation_view()
elif view == "register":
    render_registration_view()
elif view == "reassess":
    render_reassessment_view()
elif view == "audit":
    render_audit_section(compact=False)
else:
    render_dashboard_view()
