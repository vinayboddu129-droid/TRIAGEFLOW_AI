"""Information extraction agent for TRIAGEFLOW AI.

Integrates Google Gemini API (`google-genai` SDK) to convert natural-language
patient complaints and intake notes into structured JSON, identify missing
information, and generate concise non-diagnostic summaries.

Strict safety guardrails:
- MUST NOT perform medical diagnosis or recommend treatments.
- MUST NOT assign clinical urgency / triage priority.
- If the Gemini API key is missing/placeholder or any API error occurs, cleanly
  falls back to a deterministic keyword & regex extractor.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from core.triage_engine import identify_missing_fields

try:
    from google import genai
    from google.genai import types
except Exception:  # pragma: no cover - defensive import guard
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]

# Curated descriptive, non-diagnostic symptom/observation phrases for fallback extraction.
FALLBACK_SYMPTOM_TERMS: list[str] = [
    "chest discomfort",
    "chest pressure",
    "chest pain",
    "shortness of breath",
    "difficulty breathing",
    "difficulty speaking",
    "wheezing",
    "abdominal pain",
    "stomach pain",
    "dizziness",
    "lightheadedness",
    "diaphoresis",
    "sweating",
    "nausea",
    "vomiting",
    "fever",
    "chills",
    "cough",
    "sore throat",
    "headache",
    "laceration",
    "bleeding",
    "swelling",
    "sprain",
    "ankle pain",
    "back pain",
    "weakness",
    "fatigue",
    "confusion",
    "rash",
    "blurred vision",
    "palpitations",
]

DURATION_REGEX = re.compile(
    r"\b(?:for\s+\d+\s+(?:minute|minutes|hour|hours|day|days|week|weeks)|"
    r"since\s+(?:yesterday|this\s+morning|last\s+night|\d{1,2}:\d{2}))\b",
    re.IGNORECASE,
)
BP_REGEX = re.compile(r"\b(?:bp|blood\s*pressure)?[:\s]*(\d{2,3}\s*/\s*\d{2,3})\b", re.IGNORECASE)
HR_REGEX = re.compile(r"\b(?:hr|heart\s*rate|pulse)[:\s]*(\d{2,3})\s*(?:bpm)?\b", re.IGNORECASE)
SPO2_REGEX = re.compile(r"\b(?:spo2|oxygen|o2\s*sat)[:\s]*(\d{2,3})\s*%?", re.IGNORECASE)
TEMP_REGEX = re.compile(r"\b(?:temp|temperature)[:\s]*(\d{2}(?:\.\d)?)\s*(?:°?\s*c)?\b", re.IGNORECASE)

SYSTEM_PROMPT = """You are a clinical intake structuring assistant for TRIAGEFLOW AI.
Your ONLY task is to organize natural-language emergency intake text into neutral, factual structured JSON.

STRICT SAFETY RULES:
- DO NOT diagnose medical conditions or name suspected diseases.
- DO NOT recommend treatments, medications, or diagnostic tests.
- DO NOT assign triage priority, urgency scores, or emergency severity categories.
- Only extract facts explicitly stated by the user/patient text. Do not invent values.
- Return ONLY a valid JSON object matching this exact schema:
{
  "normalized_complaint": "short factual complaint string or null",
  "extracted_symptoms": ["list of descriptive symptom phrases explicitly mentioned"],
  "negated_symptoms": ["list of symptoms explicitly denied, e.g. no fall"],
  "duration_mentioned": "duration text or null",
  "onset_mentioned": "onset description or null",
  "mentioned_history": ["list of historical conditions/allergies explicitly mentioned"],
  "mentioned_vitals": {
    "heart_rate": number or null,
    "blood_pressure": "SYS/DIA string or null",
    "oxygen_saturation": number or null,
    "temperature": number or null
  },
  "missing_information": ["list of standard intake fields still missing"],
  "concise_summary": "1-2 sentence neutral, non-diagnostic summary of reported intake information"
}"""

# Keys stripped defensively if an LLM ever emits diagnostic/priority keys.
FORBIDDEN_OUTPUT_KEYS = {
    "diagnosis",
    "diagnoses",
    "suspected_condition",
    "possible_diagnosis",
    "differential_diagnosis",
    "priority",
    "urgency",
    "triage_level",
    "esi_level",
    "treatment",
    "recommendation",
}


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _sanitize_structured_payload(
    payload: dict[str, Any],
    missing_fields: list[str],
) -> dict[str, Any]:
    """Normalize LLM or fallback JSON and strip any forbidden diagnostic keys."""
    cleaned = {k: v for k, v in payload.items() if k.lower() not in FORBIDDEN_OUTPUT_KEYS}

    mentioned_vitals_raw = cleaned.get("mentioned_vitals") or {}
    if not isinstance(mentioned_vitals_raw, dict):
        mentioned_vitals_raw = {}

    def _to_float_or_none(val: Any) -> float | None:
        if val is None or val == "":
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    mentioned_vitals = {
        "heart_rate": _to_float_or_none(mentioned_vitals_raw.get("heart_rate")),
        "blood_pressure": (
            str(mentioned_vitals_raw["blood_pressure"]).strip()
            if mentioned_vitals_raw.get("blood_pressure")
            else None
        ),
        "oxygen_saturation": _to_float_or_none(mentioned_vitals_raw.get("oxygen_saturation")),
        "temperature": _to_float_or_none(mentioned_vitals_raw.get("temperature")),
    }

    extracted_syms = cleaned.get("extracted_symptoms") or []
    if not isinstance(extracted_syms, list):
        extracted_syms = [str(extracted_syms)]
    negated_syms = cleaned.get("negated_symptoms") or []
    if not isinstance(negated_syms, list):
        negated_syms = [str(negated_syms)]
    mentioned_hist = cleaned.get("mentioned_history") or []
    if not isinstance(mentioned_hist, list):
        mentioned_hist = [str(mentioned_hist)]

    llm_missing = cleaned.get("missing_information") or []
    if not isinstance(llm_missing, list):
        llm_missing = []
    # Merge deterministic missing fields with any additional LLM-noted gaps.
    merged_missing: list[str] = list(dict.fromkeys([*missing_fields, *[str(m) for m in llm_missing if m]]))

    return {
        "normalized_complaint": (
            str(cleaned["normalized_complaint"]).strip()
            if cleaned.get("normalized_complaint")
            else None
        ),
        "extracted_symptoms": [str(s).strip() for s in extracted_syms if str(s).strip()],
        "negated_symptoms": [str(s).strip() for s in negated_syms if str(s).strip()],
        "duration_mentioned": (
            str(cleaned["duration_mentioned"]).strip()
            if cleaned.get("duration_mentioned")
            else None
        ),
        "onset_mentioned": (
            str(cleaned["onset_mentioned"]).strip()
            if cleaned.get("onset_mentioned")
            else None
        ),
        "mentioned_history": [str(h).strip() for h in mentioned_hist if str(h).strip()],
        "mentioned_vitals": mentioned_vitals,
        "missing_information": merged_missing,
        "concise_summary": str(cleaned.get("concise_summary") or "").strip(),
    }


def _is_valid_api_key(key: str | None) -> bool:
    if not key:
        return False
    cleaned = key.strip()
    if not cleaned:
        return False
    placeholders = {"your_gemini_api_key_here", "your_api_key", "replace_me"}
    return cleaned.lower() not in placeholders


class ExtractionAgent:
    """Extracts structured intake data via Google Gemini API with deterministic fallback."""

    def __init__(self, api_key: str | None = None, model_name: str | None = None) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        self.model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.api_key_configured = _is_valid_api_key(self.api_key)
        self._client = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if genai is None:
            raise RuntimeError("google-genai SDK is not installed.")
        if not self.api_key_configured:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def status(self) -> dict[str, Any]:
        """Return current Gemini extraction readiness for dashboard status display."""
        return {
            "enabled": True,
            "phase": "Phase 2 (Gemini + deterministic fallback)",
            "api_key_configured": self.api_key_configured,
            "sdk_available": genai is not None,
            "model": self.model_name,
        }

    def deterministic_extract(
        self,
        free_text: str,
        patient_record: dict[str, Any] | None = None,
        fallback_reason: str = "api_key_not_configured",
    ) -> dict[str, Any]:
        """Deterministic non-LLM extractor used when Gemini is unavailable."""
        record = dict(patient_record or {})
        missing_fields = identify_missing_fields(record) if record else []

        combined = " ".join(
            part
            for part in [
                str(record.get("chief_complaint") or ""),
                str(record.get("symptoms") or ""),
                str(free_text or ""),
            ]
            if part.strip()
        )
        lowered = combined.lower()

        extracted_symptoms: list[str] = []
        negated_symptoms: list[str] = []
        for term in FALLBACK_SYMPTOM_TERMS:
            if term in lowered:
                if re.search(rf"\b(?:no|denies|without|negative for)\s+{re.escape(term)}", lowered):
                    negated_symptoms.append(term)
                else:
                    extracted_symptoms.append(term)

        duration_match = DURATION_REGEX.search(combined)
        duration_mentioned = duration_match.group(0) if duration_match else None

        mentioned_vitals: dict[str, Any] = {
            "heart_rate": None,
            "blood_pressure": None,
            "oxygen_saturation": None,
            "temperature": None,
        }
        bp_m = BP_REGEX.search(combined)
        if bp_m:
            mentioned_vitals["blood_pressure"] = bp_m.group(1).replace(" ", "")
        hr_m = HR_REGEX.search(combined)
        if hr_m:
            mentioned_vitals["heart_rate"] = float(hr_m.group(1))
        spo2_m = SPO2_REGEX.search(combined)
        if spo2_m:
            mentioned_vitals["oxygen_saturation"] = float(spo2_m.group(1))
        temp_m = TEMP_REGEX.search(combined)
        if temp_m:
            mentioned_vitals["temperature"] = float(temp_m.group(1))

        mentioned_history: list[str] = []
        hist_text = str(record.get("medical_history") or "").strip()
        if hist_text and hist_text.lower() not in {"none", "none reported", "no known chronic conditions"}:
            mentioned_history = [part.strip() for part in re.split(r"[;,]", hist_text) if part.strip()]

        normalized_complaint = str(record.get("chief_complaint") or "").strip() or None
        if not normalized_complaint and free_text.strip():
            first_sentence = re.split(r"[.\n]", free_text.strip())[0][:120].strip()
            normalized_complaint = first_sentence or None

        summary_parts: list[str] = []
        if record.get("age") is not None:
            summary_parts.append(f"Age {record['age']}")
        if normalized_complaint:
            summary_parts.append(f"reported complaint: {normalized_complaint}")
        if extracted_symptoms:
            summary_parts.append(f"noted symptoms: {', '.join(extracted_symptoms[:5])}")
        if duration_mentioned:
            summary_parts.append(f"duration: {duration_mentioned}")
        if missing_fields:
            summary_parts.append(f"{len(missing_fields)} intake field(s) missing")
        concise_summary = (
            "; ".join(summary_parts).capitalize() + "."
            if summary_parts
            else "Minimal intake information provided; awaiting staff interview."
        )

        structured = _sanitize_structured_payload(
            {
                "normalized_complaint": normalized_complaint,
                "extracted_symptoms": extracted_symptoms,
                "negated_symptoms": negated_symptoms,
                "duration_mentioned": duration_mentioned,
                "onset_mentioned": None,
                "mentioned_history": mentioned_history,
                "mentioned_vitals": mentioned_vitals,
                "missing_information": missing_fields,
                "concise_summary": concise_summary,
            },
            missing_fields=missing_fields,
        )

        return {
            "status": "fallback_used",
            "extraction_mode": "deterministic_fallback",
            "model_used": "deterministic-regex-v1",
            "fallback_reason": fallback_reason,
            "structured_data": structured,
            "concise_summary": structured["concise_summary"],
            "missing_information": structured["missing_information"],
        }

    def extract(
        self,
        free_text: str,
        patient_record: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Extract structured JSON using Gemini API; fall back deterministically on failure."""
        record = dict(patient_record or {})
        missing_fields = identify_missing_fields(record) if record else []

        if not self.api_key_configured:
            return self.deterministic_extract(
                free_text=free_text,
                patient_record=record,
                fallback_reason="api_key_not_configured",
            )

        user_payload = {
            "free_text_note": (free_text or "").strip(),
            "structured_inputs_provided": {
                "age": record.get("age"),
                "chief_complaint": record.get("chief_complaint"),
                "symptoms": record.get("symptoms"),
                "medical_history": record.get("medical_history"),
                "arrival_time": record.get("arrival_time"),
                "heart_rate": record.get("heart_rate"),
                "blood_pressure": record.get("blood_pressure"),
                "oxygen_saturation": record.get("oxygen_saturation"),
                "temperature": record.get("temperature"),
            },
            "missing_standard_fields": missing_fields,
        }

        try:
            client = self._get_client()
            config = types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
            )
            response = client.models.generate_content(
                model=self.model_name,
                contents=json.dumps(user_payload, ensure_ascii=False),
                config=config,
            )
            raw_text = getattr(response, "text", None) or ""
            parsed = json.loads(_strip_json_fences(raw_text))
            if not isinstance(parsed, dict):
                raise ValueError("Gemini output was not a JSON object.")
            structured = _sanitize_structured_payload(parsed, missing_fields=missing_fields)
            return {
                "status": "gemini_success",
                "extraction_mode": "gemini",
                "model_used": self.model_name,
                "fallback_reason": None,
                "structured_data": structured,
                "concise_summary": structured["concise_summary"],
                "missing_information": structured["missing_information"],
            }
        except Exception as exc:
            return self.deterministic_extract(
                free_text=free_text,
                patient_record=record,
                fallback_reason=f"gemini_api_error: {type(exc).__name__}: {exc}",
            )

    def extract_from_note(self, raw_note: str) -> dict[str, Any]:
        """Convenience wrapper preserving Phase 1 method name."""
        return self.extract(free_text=raw_note, patient_record={})
