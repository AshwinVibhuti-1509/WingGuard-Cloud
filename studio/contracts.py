"""Schema validation and canonical record builders for WingGuard WG-S02."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

import jsonschema

from studio import SCHEMA_VERSION, SOFTWARE_LABEL

SCHEMA_PATH = Path(__file__).resolve().parent / "records.schema.json"
_SCHEMA_CACHE: Optional[Dict[str, Any]] = None


def load_schema() -> Dict[str, Any]:
    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is None:
        _SCHEMA_CACHE = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return _SCHEMA_CACHE


def _check_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]")


def validate_record(record: Dict[str, Any]) -> None:
    """Validate a Trial or Analysis record against WG-S01 records.schema.json."""
    _check_finite(record)
    schema = load_schema()
    validator = jsonschema.Draft202012Validator(
        schema, format_checker=jsonschema.FormatChecker()
    )
    errors = sorted(validator.iter_errors(record), key=lambda e: list(e.path))
    if errors:
        msgs = "; ".join(f"{'.'.join(map(str, e.path)) or '$'}: {e.message}" for e in errors[:5])
        raise ValueError(f"Contract schema validation failed: {msgs}")


def finite_or_none(val: Any) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def build_trial_record(
    *,
    trial_id: str,
    setup_id: Optional[str],
    condition_id: Optional[str],
    kind: str,
    route: str,
    origin: str,
    integrity: str,
    raw_sha256: str,
    raw_file: str,
    original_name: str,
    capture_id: Optional[str],
    created_utc: Optional[str],
    operator: Optional[str],
    parent_trial_id: Optional[str],
    profile: str,
    units: str,
    sample_count: int,
    metadata_ref: Optional[str],
    serial_ref: Optional[str],
    stationary_trial_id: Optional[str],
    operator_attestation_ref: Optional[str],
) -> Dict[str, Any]:
    rec = {
        "record_type": "trial",
        "schema_version": SCHEMA_VERSION,
        "trial_id": trial_id,
        "setup_id": setup_id if setup_id else None,
        "condition_id": condition_id if condition_id else None,
        "kind": kind,
        "route": route,
        "origin": origin,
        "integrity": integrity,
        "raw_sha256": raw_sha256,
        "raw_file": raw_file,
        "original_name": original_name,
        "capture_id": capture_id if capture_id else None,
        "created_utc": created_utc if created_utc else None,
        "operator": operator if operator else None,
        "parent_trial_id": parent_trial_id if parent_trial_id else None,
        "profile": profile,
        "units": units,
        "sample_count": int(sample_count),
        "metadata_ref": metadata_ref if metadata_ref else None,
        "serial_ref": serial_ref if serial_ref else None,
        "stationary_trial_id": stationary_trial_id if stationary_trial_id else None,
        "operator_attestation_ref": operator_attestation_ref if operator_attestation_ref else None,
    }
    validate_record(rec)
    return rec


def build_analysis_record(
    *,
    analysis_id: str,
    trial_id: str,
    raw_sha256: str,
    origin: str,
    integrity: str,
    axis: str,
    scale_basis: str,
    fmax_hz: float,
    manual_event_s: Optional[float],
    sample_count: int,
    duration_s: Optional[float],
    fs_median_hz: Optional[float],
    fs_endpoint_hz: Optional[float],
    jitter_ratio: Optional[float],
    large_gaps: Optional[int],
    clipping: str,
    timing: str,
    event: str,
    decay: str,
    eligibility: str,
    candidate_hz: Optional[float],
    qualified_fd_hz: Optional[float],
    zeta_envelope: Optional[float],
    zeta_decrement: Optional[float],
    reasons: list[str],
    detail_ref: Optional[str],
    software: str = SOFTWARE_LABEL,
) -> Dict[str, Any]:
    # Enforce hard eligibility invariants before schema check
    if eligibility == "diagnostic":
        qualified_fd_hz = None
        zeta_envelope = None
        zeta_decrement = None
        if not reasons:
            reasons = ["ELIGIBILITY_UNMET"]

    rec = {
        "record_type": "analysis",
        "schema_version": SCHEMA_VERSION,
        "analysis_id": analysis_id,
        "trial_id": trial_id,
        "raw_sha256": raw_sha256,
        "origin": origin,
        "integrity": integrity,
        "software": software,
        "parameters": {
            "axis": axis,
            "scale_basis": scale_basis,
            "fmax_hz": float(fmax_hz),
            "manual_event_s": finite_or_none(manual_event_s),
        },
        "metrics": {
            "sample_count": int(sample_count),
            "duration_s": finite_or_none(duration_s),
            "fs_median_hz": finite_or_none(fs_median_hz),
            "fs_endpoint_hz": finite_or_none(fs_endpoint_hz),
            "jitter_ratio": finite_or_none(jitter_ratio),
            "large_gaps": int(large_gaps) if large_gaps is not None else None,
            "clipping": clipping,
            "timing": timing,
            "event": event,
            "decay": decay,
        },
        "eligibility": eligibility,
        "candidate_hz": finite_or_none(candidate_hz),
        "qualified_fd_hz": finite_or_none(qualified_fd_hz),
        "zeta_envelope": finite_or_none(zeta_envelope),
        "zeta_decrement": finite_or_none(zeta_decrement),
        "reasons": list(dict.fromkeys(str(r) for r in reasons if str(r).strip())),
        "detail_ref": detail_ref if detail_ref else None,
    }
    validate_record(rec)
    return rec


EXCITATION_CHANNEL_CONTRACT: Dict[str, Any] = {
    "contract_id": "WG-EXC-1.0",
    "active_firmware_protocol": "WG3-1.0",
    "validated_excitation_channel_present": False,
    "firmware_limitations": [
        "WG3-1.0 streams 5-column integer ADXL345 acceleration counts (sample_idx, t_us, ax, ay, az) only.",
        "No synchronized piezoelectric or force-transducer channel exists in WG3-1.0.",
        "Uncalibrated piezoelectric voltage or ADC counts MUST NOT be treated as calibrated force (N).",
        "Excitation event timestamps alone MUST NOT be substituted for calibrated force in H1 FRF estimation.",
        "Powered hammer or servo actuation controls are strictly prohibited.",
    ],
    "required_for_validated_piezo_event_channel": [
        "Dedicated hardware time-sync / common sample clock with ADXL345 stream",
        "Explicit units declaration (event_timestamp_s or uncalibrated_volts vs calibrated_force_n)",
        "Traceable sensitivity calibration certificate (mV/N or N/count) for any force claim",
        "Zero-assumption phase-delay characterization between excitation and response channels",
    ],
}


def validate_external_excitation_event(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate optional externally supplied excitation-event metadata without promoting it to calibrated force."""
    event_time_s = finite_or_none(payload.get("event_time_s"))
    if event_time_s is None or event_time_s < 0.0:
        raise ValueError("event_time_s must be a finite non-negative number in seconds")
    channel_kind = str(payload.get("channel_kind") or "external_timestamp_only")
    if channel_kind not in ("external_timestamp_only", "uncalibrated_piezo_event", "calibrated_force_external"):
        raise ValueError(f"Unsupported excitation channel_kind: {channel_kind}")
    clock_synced = bool(payload.get("clock_synced", False))
    calibrated_force = bool(payload.get("calibrated_force", False)) and channel_kind == "calibrated_force_external"
    if channel_kind != "calibrated_force_external" and payload.get("calibrated_force"):
        raise ValueError("Uncalibrated piezo or timestamp-only channels cannot claim calibrated_force=True")
    return {
        "event_time_s": event_time_s,
        "channel_kind": channel_kind,
        "clock_synced": clock_synced,
        "calibrated_force": calibrated_force,
        "eligible_for_frf": bool(calibrated_force and clock_synced),
        "notes": str(payload.get("notes") or "").strip(),
    }
