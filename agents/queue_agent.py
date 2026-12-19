"""Queue management agent for TRIAGEFLOW AI.

Responsibilities:
- Organize patients according to urgency priority over arrival time.
- Maintain stable ordering for equivalent priorities (arrival time, then ID).
- Generate a clear, auditable `position_reason` explaining why each patient
  occupies their queue rank.
"""

from __future__ import annotations

import pandas as pd

from core.triage_engine import priority_rank_value
from database.db_manager import DatabaseManager


def _build_position_reason(row: pd.Series, position: int) -> str:
    """Create a transparent explanation for a patient's position in the queue."""
    active_priority = str(row.get("current_priority") or "Pending Review")
    suggested_priority = str(row.get("suggested_priority") or active_priority)
    arrival = row.get("arrival_time") or "unknown arrival"

    parts = [f"#{position} — {active_priority} (urgency prioritized over arrival; arrived {arrival})"]

    triggered = row.get("triggered_rules_list") or []
    if triggered:
        rule_ids = ", ".join(str(r.get("rule_id", "RULE")) for r in triggered[:3])
        parts.append(f"Rule(s): {rule_ids}")

    if suggested_priority != active_priority:
        parts.append(f"Engine suggests '{suggested_priority}' — awaiting staff review")

    if int(row.get("deterioration_flag") or 0) == 1:
        parts.append("Deterioration alert flagged")

    conflict_count = int(row.get("conflict_count") or 0)
    if conflict_count > 0:
        parts.append(f"{conflict_count} conflict/data flag(s)")

    missing_count = int(row.get("missing_count") or 0)
    if missing_count > 0:
        parts.append(f"{missing_count} missing field(s)")

    return " | ".join(parts)


class QueueAgent:
    """Provides stably sorted, filterable, explainable priority queue views."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db_manager = db_manager

    def get_sorted_queue(
        self,
        priority_filter: str = "All",
        search_query: str = "",
        incomplete_only: bool = False,
        review_needed_only: bool = False,
    ) -> pd.DataFrame:
        """Return patient queue sorted stably by urgency -> arrival -> patient ID."""
        df = self.db_manager.get_all_patients_df()
        if df.empty:
            df["queue_position"] = []
            df["position_reason"] = []
            return df

        df = df.copy()
        df["priority_rank"] = df["current_priority"].apply(priority_rank_value)
        df["arrival_sort"] = df["arrival_time"].fillna("9999-99-99 99:99")

        # Global stable sort first so queue_position reflects true emergency order
        # even when filtered views are displayed.
        df = df.sort_values(
            by=["priority_rank", "arrival_sort", "patient_id"],
            ascending=[True, True, True],
            kind="mergesort",
        ).reset_index(drop=True)

        df["queue_position"] = df.index + 1
        df["position_reason"] = [
            _build_position_reason(df.iloc[i], int(df.iloc[i]["queue_position"]))
            for i in range(len(df))
        ]

        if priority_filter and priority_filter != "All":
            df = df[df["current_priority"] == priority_filter]

        if incomplete_only:
            df = df[df["missing_count"] > 0]

        if review_needed_only:
            df = df[df["requires_staff_review"] == 1]

        query = (search_query or "").strip().lower()
        if query:
            searchable = (
                df["patient_id"].fillna("").astype(str)
                + " "
                + df["chief_complaint"].fillna("").astype(str)
                + " "
                + df["symptoms"].fillna("").astype(str)
                + " "
                + df["medical_history"].fillna("").astype(str)
                + " "
                + df["ai_summary"].fillna("").astype(str)
            ).str.lower()
            df = df[searchable.str.contains(query, regex=False)]

        return df.reset_index(drop=True)

    def get_metrics(self) -> dict[str, int]:
        return self.db_manager.get_dashboard_metrics()
