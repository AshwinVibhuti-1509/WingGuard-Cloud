"""Byte-preserving CSV ingestion, strict WG3 bundle verification, rail screening, and timing checks.

Addresses:
- D01, WG-D013: Complete WG3 bundle verification (CSV + sidecar JSON + serial transcript + committed manifest + all SHA-256 digests).
- WG-D014: Hard-locked simulation/synthetic provenance that cannot be overridden by origin_hint.
- D02: Strict sidecar JSON type/schema validation without AttributeError crashes.
- D03: Row-level raw/usable/rejected counts & reasons; separate optional hammer channel mask.
- D04: Three-axis signed rail checking (X, Y, Z) on raw integer counts.
- D08: WG3 360-440 Hz profile gate (median + endpoint vs metadata) vs external rate preservation.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

G = 9.80665
ADXL345_G_PER_COUNT = 0.0039  # Valid ONLY for verified WG3-1.0 ADXL345 FULL_RES=1, ±16g
ADXL345_MPS2_PER_COUNT = ADXL345_G_PER_COUNT * G

WG3_HEADER = ("time_us", "accel_counts", "ax_counts", "ay_counts", "az_counts")
WG3_FS_MIN = 360.0
WG3_FS_MAX = 440.0
RAIL_NEAR_THRESHOLD = 4090
RAIL_HARD_THRESHOLD = 4095

INFO_LINE_RE = re.compile(
    r"^INFO WG3-1\.0 sensor=ADXL345 devid=E5 odr=400 full_res=1 range_g=16 axis=z baud=921600$"
)
END_LINE_RE = re.compile(r"^END samples=(\d+) overrun=(\d+) devid=E5$")

REQUIRED_SIDECAR_FIELDS = {
    "source": str,
    "firmware": str,
    "capture_id": str,
    "created_utc": str,
    "condition": str,
    "operator": str,
    "specimen": str,
    "kind": str,
    "sample_count": int,
    "firmware_overrun": int,
    "sha256": str,
}


@dataclass
class AxisRailStatus:
    axis: str
    min_count: Optional[float]
    max_count: Optional[float]
    near_rail_positive: int
    near_rail_negative: int
    hard_rail_positive: int
    hard_rail_negative: int
    status: str  # "pass" | "review" | "fail" | "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "axis": self.axis,
            "min_count": self.min_count,
            "max_count": self.max_count,
            "near_rail_positive": self.near_rail_positive,
            "near_rail_negative": self.near_rail_negative,
            "hard_rail_positive": self.hard_rail_positive,
            "hard_rail_negative": self.hard_rail_negative,
            "status": self.status,
        }


@dataclass
class ProvenanceCheck:
    integrity: str  # "verified_bundle" | "raw_hash_only" | "missing_evidence" | "mismatch" | "partial"
    origin: str     # "team_measured" | "historical" | "published" | "simulated" | "theoretical" | "unknown"
    route: str      # "serial" | "import"
    profile: str    # "WG3-1.0" | "historical_counts" | "declared_external"
    metadata: Optional[Dict[str, Any]]
    metadata_ref: Optional[str]
    serial_ref: Optional[str]
    manifest_ref: Optional[str] = None
    metadata_sha256: Optional[str] = None
    serial_sha256: Optional[str] = None
    manifest_sha256: Optional[str] = None
    reasons: List[str] = field(default_factory=list)
    sidecar_error: Optional[str] = None


@dataclass
class IngestedCSV:
    path: Path
    raw_sha256: str
    raw_bytes_len: int
    header: Tuple[str, ...]
    is_wg3_format: bool
    raw_row_count: int
    usable_row_count: int
    rejected_row_count: int
    malformed_required_rows: int
    rejected_reasons: Dict[str, int]
    time_us_raw: np.ndarray
    time_s_rel: np.ndarray
    accel_counts_raw: np.ndarray
    axes_raw: Dict[str, np.ndarray]
    hammer_present: bool
    hammer_counts_raw: Optional[np.ndarray]
    hammer_valid_count: int
    hammer_missing_count: int
    hammer_all_zero: bool
    monotonic_time: bool
    non_monotonic_count: int
    z_alias_consistent: Optional[bool]
    rail_summary: Dict[str, AxisRailStatus]
    clipping_status: str
    affected_rail_axes: List[str]
    reasons: List[str]


@dataclass
class TimingCheck:
    sample_count: int
    duration_s: float
    fs_median_hz: float
    fs_endpoint_hz: float
    rate_disagreement_ratio: float
    jitter_ratio: float
    large_gaps: int
    estimated_missing: int
    wg3_profile_applied: bool
    timing_status: str
    t_uniform: np.ndarray
    accel_uniform: np.ndarray
    hammer_uniform: Optional[np.ndarray]
    units: str
    scale_basis: str
    median_offset_counts: float
    reasons: List[str]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inspect_sidecar(
    csv_path: Path,
    raw_sha256: str,
    raw_row_count: int,
    *,
    is_wg3_format: bool,
    origin_hint: Optional[str] = None,
    route_hint: Optional[str] = None,
) -> ProvenanceCheck:
    """Strictly validate companion JSON sidecar, serial transcript, and commit manifest (D01, D02, D06, WG-D013, WG-D014)."""
    meta_path = csv_path.with_suffix(".json")
    serial_path = csv_path.with_suffix(".serial.txt")
    manifest_path = csv_path.with_suffix(".manifest.json")
    reasons: List[str] = []

    serial_bytes = serial_path.read_bytes() if serial_path.exists() else None
    serial_sha = sha256_bytes(serial_bytes) if serial_bytes is not None else None
    manifest_bytes = manifest_path.read_bytes() if manifest_path.exists() else None
    manifest_sha = sha256_bytes(manifest_bytes) if manifest_bytes is not None else None

    if not meta_path.exists():
        origin = origin_hint if origin_hint in ("historical", "published", "simulated", "theoretical", "unknown") else (
            "historical" if not is_wg3_format else "unknown"
        )
        if origin_hint == "team_measured":
            reasons.append("UNVERIFIED_TEAM_ORIGIN_HINT_IGNORED")
        profile = "WG3-1.0" if is_wg3_format else "historical_counts"
        reasons.append("WG3_BUNDLE_ABSENT")
        if origin == "historical":
            reasons.append("SCALE_UNVERIFIED")
        return ProvenanceCheck(
            integrity="raw_hash_only",
            origin=origin,
            route=route_hint or "import",
            profile=profile,
            metadata=None,
            metadata_ref=None,
            serial_ref=serial_path.name if serial_bytes is not None else None,
            manifest_ref=manifest_path.name if manifest_bytes is not None else None,
            serial_sha256=serial_sha,
            manifest_sha256=manifest_sha,
            reasons=reasons,
        )

    try:
        meta_bytes = meta_path.read_bytes()
        meta_sha = sha256_bytes(meta_bytes)
        parsed = json.loads(meta_bytes.decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        return ProvenanceCheck(
            integrity="mismatch",
            origin=origin_hint if origin_hint in ("historical", "published", "simulated", "theoretical") else "unknown",
            route=route_hint or "import",
            profile="WG3-1.0" if is_wg3_format else "declared_external",
            metadata=None,
            metadata_ref=meta_path.name,
            serial_ref=serial_path.name if serial_bytes is not None else None,
            manifest_ref=manifest_path.name if manifest_bytes is not None else None,
            serial_sha256=serial_sha,
            manifest_sha256=manifest_sha,
            reasons=["SIDECAR_PARSE_ERROR"],
            sidecar_error=f"Malformed sidecar JSON: {exc}",
        )

    if not isinstance(parsed, dict):
        return ProvenanceCheck(
            integrity="mismatch",
            origin=origin_hint if origin_hint in ("historical", "published", "simulated", "theoretical") else "unknown",
            route=route_hint or "import",
            profile="WG3-1.0" if is_wg3_format else "declared_external",
            metadata=None,
            metadata_ref=meta_path.name,
            serial_ref=serial_path.name if serial_bytes is not None else None,
            manifest_ref=manifest_path.name if manifest_bytes is not None else None,
            metadata_sha256=meta_sha,
            serial_sha256=serial_sha,
            manifest_sha256=manifest_sha,
            reasons=["SIDECAR_INVALID_TYPE"],
            sidecar_error=f"Sidecar JSON must be an object, got {type(parsed).__name__}",
        )

    # WG-D014: Detect explicit synthetic / simulated / theoretical provenance FIRST (cannot be overridden!)
    declared_origin = parsed.get("origin")
    declared_source = parsed.get("source")
    is_synthetic = (
        bool(parsed.get("synthetic_fixture", False))
        or declared_origin in ("simulated", "theoretical")
        or declared_source in ("simulated", "synthetic_mock")
    )

    # Validate required fields & exact types
    missing_fields = []
    bad_types = []
    for key, expected_type in REQUIRED_SIDECAR_FIELDS.items():
        if key not in parsed or parsed[key] is None:
            missing_fields.append(key)
        else:
            val = parsed[key]
            if expected_type is int and (isinstance(val, bool) or not isinstance(val, int)):
                bad_types.append(key)
            elif expected_type is str and (not isinstance(val, str) or not val.strip()):
                bad_types.append(key)

    if missing_fields:
        reasons.append("SIDECAR_MISSING_FIELDS:" + ",".join(missing_fields))
    if bad_types:
        reasons.append("SIDECAR_INVALID_FIELD_TYPES:" + ",".join(bad_types))

    # Determine locked origin (WG-D014)
    if is_synthetic:
        origin = declared_origin if declared_origin in ("simulated", "theoretical") else "simulated"
        if origin_hint == "team_measured":
            reasons.append("SIMULATED_PROVENANCE_OVERRIDE_BLOCKED")
    elif origin_hint in ("historical", "published", "simulated", "theoretical", "unknown"):
        origin = origin_hint
    elif declared_origin in ("team_measured", "historical", "published", "unknown"):
        origin = declared_origin
    else:
        origin = "team_measured"

    if missing_fields or bad_types:
        return ProvenanceCheck(
            integrity="mismatch",
            origin=origin,
            route=route_hint or "import",
            profile="WG3-1.0" if is_wg3_format else "declared_external",
            metadata=parsed,
            metadata_ref=meta_path.name,
            serial_ref=serial_path.name if serial_bytes is not None else None,
            manifest_ref=manifest_path.name if manifest_bytes is not None else None,
            metadata_sha256=meta_sha,
            serial_sha256=serial_sha,
            manifest_sha256=manifest_sha,
            reasons=reasons,
            sidecar_error="; ".join(reasons),
        )

    # WG-D013: Require complete WG3 evidence bundle (manifest + serial transcript + all file digests)
    mismatch_flag = False
    missing_evidence_flag = False

    if not manifest_path.exists() or manifest_bytes is None:
        reasons.append("MANIFEST_MISSING")
        missing_evidence_flag = True
    else:
        try:
            manifest = json.loads(manifest_bytes.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            manifest = None
            reasons.append("MANIFEST_INVALID_JSON")
            mismatch_flag = True
        if manifest is not None:
            if not isinstance(manifest, dict):
                reasons.append("MANIFEST_INVALID_TYPE")
                mismatch_flag = True
            else:
                if manifest.get("committed") is not True:
                    reasons.append("MANIFEST_UNCOMMITTED")
                    mismatch_flag = True
                if manifest.get("synthetic_fixture") is True:
                    is_synthetic = True
                    origin = "simulated"
                    if origin_hint == "team_measured":
                        reasons.append("SIMULATED_PROVENANCE_OVERRIDE_BLOCKED")
                if manifest.get("raw_file") != csv_path.name:
                    reasons.append("MANIFEST_RAW_FILENAME_MISMATCH")
                    mismatch_flag = True
                if manifest.get("raw_sha256") != raw_sha256:
                    reasons.append("MANIFEST_RAW_DIGEST_MISMATCH")
                    mismatch_flag = True
                if manifest.get("metadata_file") != meta_path.name:
                    reasons.append("MANIFEST_METADATA_FILENAME_MISMATCH")
                    mismatch_flag = True
                if manifest.get("metadata_sha256") != meta_sha:
                    reasons.append("MANIFEST_METADATA_DIGEST_MISMATCH")
                    mismatch_flag = True
                if manifest.get("serial_file") != serial_path.name:
                    reasons.append("MANIFEST_SERIAL_FILENAME_MISMATCH")
                    mismatch_flag = True
                if serial_sha is None or manifest.get("serial_sha256") != serial_sha:
                    reasons.append("MANIFEST_SERIAL_DIGEST_MISMATCH")
                    mismatch_flag = True
                if manifest.get("sample_count") != raw_row_count:
                    reasons.append("MANIFEST_SAMPLE_COUNT_MISMATCH")
                    mismatch_flag = True

    if serial_bytes is None:
        reasons.append("SERIAL_TRANSCRIPT_MISSING")
        missing_evidence_flag = True
    else:
        serial_lines = [ln.strip() for ln in serial_bytes.decode("ascii", errors="replace").splitlines() if ln.strip()]
        has_info = any(INFO_LINE_RE.fullmatch(ln) for ln in serial_lines)
        end_matches = [END_LINE_RE.fullmatch(ln) for ln in serial_lines]
        valid_end = any(
            m is not None and int(m[1]) == raw_row_count and int(m[2]) == 0
            for m in end_matches
        )
        if not has_info:
            reasons.append("SERIAL_TRANSCRIPT_INFO_MISSING")
            mismatch_flag = True
        if not valid_end:
            reasons.append("SERIAL_TRANSCRIPT_END_MISMATCH")
            mismatch_flag = True

    # Verify core sidecar invariants
    if parsed["source"] != "live_serial":
        reasons.append("NON_LIVE_SERIAL_SOURCE")
    if parsed["firmware"] != "WG3-1.0":
        reasons.append("UNSUPPORTED_FIRMWARE")
        mismatch_flag = True
    if parsed["sha256"] != raw_sha256:
        reasons.append("RAW_SHA256_MISMATCH")
        mismatch_flag = True
    if parsed["sample_count"] != raw_row_count:
        reasons.append("SAMPLE_COUNT_MISMATCH")
        mismatch_flag = True
    if parsed["firmware_overrun"] != 0:
        reasons.append("FIRMWARE_OVERRUN_NONZERO")
        mismatch_flag = True
    if not is_wg3_format:
        reasons.append("NON_WG3_CSV_HEADER")
        mismatch_flag = True

    # Determine integrity classification strictly
    structural_issues = [
        r for r in reasons
        if r not in ("NON_LIVE_SERIAL_SOURCE", "SIMULATED_PROVENANCE_OVERRIDE_BLOCKED")
    ]
    if mismatch_flag:
        integrity = "mismatch"
    elif missing_evidence_flag:
        integrity = "partial"
    elif structural_issues:
        integrity = "partial"
    else:
        integrity = "verified_bundle"

    return ProvenanceCheck(
        integrity=integrity,
        origin=origin,
        route=route_hint or ("serial" if parsed["source"] == "live_serial" else "import"),
        profile="WG3-1.0" if is_wg3_format else "declared_external",
        metadata=parsed,
        metadata_ref=meta_path.name,
        serial_ref=serial_path.name if serial_bytes is not None else None,
        manifest_ref=manifest_path.name if manifest_bytes is not None else None,
        metadata_sha256=meta_sha,
        serial_sha256=serial_sha,
        manifest_sha256=manifest_sha,
        reasons=list(dict.fromkeys(reasons)),
    )


def _screen_axis_rails(axis: str, values: np.ndarray, is_wg3: bool) -> AxisRailStatus:
    if values.size == 0 or not np.any(np.isfinite(values)):
        return AxisRailStatus(axis, None, None, 0, 0, 0, 0, "unknown")
    finite = values[np.isfinite(values)]
    min_c = float(np.min(finite))
    max_c = float(np.max(finite))
    near_pos = int(np.sum(finite >= RAIL_NEAR_THRESHOLD))
    near_neg = int(np.sum(finite <= -RAIL_NEAR_THRESHOLD))
    hard_pos = int(np.sum(finite >= RAIL_HARD_THRESHOLD))
    hard_neg = int(np.sum(finite <= -RAIL_HARD_THRESHOLD))
    if not is_wg3:
        return AxisRailStatus(axis, min_c, max_c, near_pos, near_neg, hard_pos, hard_neg, "unknown")
    if hard_pos > 0 or hard_neg > 0:
        status = "fail"
    elif near_pos > 0 or near_neg > 0:
        status = "review"
    else:
        status = "pass"
    return AxisRailStatus(axis, min_c, max_c, near_pos, near_neg, hard_pos, hard_neg, status)


def read_csv_strict(path: Path) -> IngestedCSV:
    """Parse CSV row-by-row without silently dropping malformed rows (D03, D04, A02)."""
    path = Path(path)
    raw_bytes = path.read_bytes()
    raw_sha256 = sha256_bytes(raw_bytes)
    text = raw_bytes.decode("utf-8-sig", errors="replace")

    reader = csv.reader(io.StringIO(text))
    try:
        raw_header = next(reader)
    except StopIteration as exc:
        raise ValueError(f"{path.name}: empty CSV file") from exc

    header = tuple(h.strip() for h in raw_header)
    header_set = set(header)
    missing_cols = {"time_us", "accel_counts"} - header_set
    if missing_cols:
        raise ValueError(f"{path.name}: missing CSV column(s) {sorted(missing_cols)}; found {header}")

    is_wg3 = (header == WG3_HEADER)
    idx_time = header.index("time_us")
    idx_acc = header.index("accel_counts")
    idx_ax = header.index("ax_counts") if "ax_counts" in header_set else None
    idx_ay = header.index("ay_counts") if "ay_counts" in header_set else None
    idx_az = header.index("az_counts") if "az_counts" in header_set else None
    idx_hammer = header.index("hammer_counts") if "hammer_counts" in header_set else None

    raw_row_count = 0
    malformed_required_rows = 0
    rejected_reasons: Dict[str, int] = {}

    def _reject(code: str) -> None:
        rejected_reasons[code] = rejected_reasons.get(code, 0) + 1

    times: List[float] = []
    accels: List[float] = []
    ax_list: List[float] = []
    ay_list: List[float] = []
    az_list: List[float] = []
    hammers: List[float] = []
    hammer_valid = 0
    hammer_missing = 0
    z_alias_mismatch = 0

    def _parse_finite(cell: str) -> Optional[float]:
        s = cell.strip()
        if not s:
            return None
        try:
            v = float(s)
        except ValueError:
            return None
        return v if math.isfinite(v) else None

    for row in reader:
        if not row or all(not c.strip() for c in row):
            continue
        raw_row_count += 1
        if len(row) < len(header):
            malformed_required_rows += 1
            _reject("SHORT_ROW")
            continue

        t_val = _parse_finite(row[idx_time])
        a_val = _parse_finite(row[idx_acc])
        if t_val is None:
            malformed_required_rows += 1
            _reject("NONFINITE_TIME")
            continue
        if a_val is None:
            malformed_required_rows += 1
            _reject("NONFINITE_ACCEL")
            continue

        if is_wg3:
            ax_v = _parse_finite(row[idx_ax])  # type: ignore[index]
            ay_v = _parse_finite(row[idx_ay])  # type: ignore[index]
            az_v = _parse_finite(row[idx_az])  # type: ignore[index]
            if ax_v is None or ay_v is None or az_v is None:
                malformed_required_rows += 1
                _reject("NONFINITE_AXIS_COUNT")
                continue
            if a_val != az_v:
                z_alias_mismatch += 1
            ax_list.append(ax_v)
            ay_list.append(ay_v)
            az_list.append(az_v)

        if idx_hammer is not None:
            h_v = _parse_finite(row[idx_hammer])
            if h_v is None:
                hammers.append(math.nan)
                hammer_missing += 1
            else:
                hammers.append(h_v)
                hammer_valid += 1

        times.append(t_val)
        accels.append(a_val)

    usable_row_count = len(times)
    rejected_row_count = raw_row_count - usable_row_count

    time_arr = np.asarray(times, dtype=float)
    accel_arr = np.asarray(accels, dtype=float)
    axes_raw: Dict[str, np.ndarray] = {"accel_counts": accel_arr}
    if is_wg3:
        axes_raw["ax_counts"] = np.asarray(ax_list, dtype=float)
        axes_raw["ay_counts"] = np.asarray(ay_list, dtype=float)
        axes_raw["az_counts"] = np.asarray(az_list, dtype=float)

    hammer_arr: Optional[np.ndarray] = None
    hammer_all_zero = False
    if idx_hammer is not None:
        hammer_arr = np.asarray(hammers, dtype=float)
        finite_h = hammer_arr[np.isfinite(hammer_arr)]
        hammer_all_zero = (finite_h.size > 0 and bool(np.all(finite_h == 0.0)))

    reasons: List[str] = []
    if malformed_required_rows > 0:
        reasons.append(f"MALFORMED_REQUIRED_ROWS:{malformed_required_rows}")
    if z_alias_mismatch > 0:
        reasons.append(f"WG3_Z_ALIAS_MISMATCH:{z_alias_mismatch}")

    if usable_row_count < 2:
        t_rel = np.zeros(usable_row_count, dtype=float)
        monotonic_time = False
        non_monotonic_count = 0
        reasons.append("INSUFFICIENT_USABLE_ROWS")
    else:
        t_rel = (time_arr - time_arr[0]) / 1e6
        diffs = np.diff(time_arr)
        non_monotonic_count = int(np.sum(diffs <= 0))
        monotonic_time = (non_monotonic_count == 0)
        if not monotonic_time:
            reasons.append(f"NON_MONOTONIC_TIMESTAMPS:{non_monotonic_count}")
        if usable_row_count < 200:
            reasons.append("INSUFFICIENT_SAMPLES_UNDER_200")

    rail_summary: Dict[str, AxisRailStatus] = {}
    affected_rail_axes: List[str] = []
    for axis_name, arr in axes_raw.items():
        st = _screen_axis_rails(axis_name, arr, is_wg3)
        rail_summary[axis_name] = st
        if st.status in ("fail", "review"):
            affected_rail_axes.append(axis_name)

    if not is_wg3:
        clipping_status = "unknown"
    elif any(st.status == "fail" for st in rail_summary.values()):
        clipping_status = "fail"
        reasons.append("RAIL_SATURATION:" + ",".join(affected_rail_axes))
    elif any(st.status == "review" for st in rail_summary.values()):
        clipping_status = "review"
        reasons.append("NEAR_RAIL_REVIEW:" + ",".join(affected_rail_axes))
    else:
        clipping_status = "pass"

    return IngestedCSV(
        path=path,
        raw_sha256=raw_sha256,
        raw_bytes_len=len(raw_bytes),
        header=header,
        is_wg3_format=is_wg3,
        raw_row_count=raw_row_count,
        usable_row_count=usable_row_count,
        rejected_row_count=rejected_row_count,
        malformed_required_rows=malformed_required_rows,
        rejected_reasons=rejected_reasons,
        time_us_raw=time_arr,
        time_s_rel=t_rel,
        accel_counts_raw=accel_arr,
        axes_raw=axes_raw,
        hammer_present=(idx_hammer is not None),
        hammer_counts_raw=hammer_arr,
        hammer_valid_count=hammer_valid,
        hammer_missing_count=hammer_missing,
        hammer_all_zero=hammer_all_zero,
        monotonic_time=monotonic_time,
        non_monotonic_count=non_monotonic_count,
        z_alias_consistent=(z_alias_mismatch == 0) if is_wg3 else None,
        rail_summary=rail_summary,
        clipping_status=clipping_status,
        affected_rail_axes=affected_rail_axes,
        reasons=reasons,
    )


def prepare_signal(
    ingested: IngestedCSV,
    provenance: ProvenanceCheck,
    *,
    axis: str = "accel_counts",
    scale_mode: str = "auto",
) -> TimingCheck:
    """Perform timing screen, profile-aware rate checks (D08, A04), and unit-aware scaling (A03)."""
    reasons: List[str] = []
    t = ingested.time_s_rel
    if axis not in ingested.axes_raw:
        raise ValueError(f"Requested axis '{axis}' not present in CSV columns {list(ingested.axes_raw)}")
    counts = ingested.axes_raw[axis]

    if ingested.usable_row_count < 200 or not ingested.monotonic_time:
        raise ValueError(
            f"{ingested.path.name}: cannot prepare signal "
            f"(usable_rows={ingested.usable_row_count}, monotonic={ingested.monotonic_time})"
        )

    dt = np.diff(t)
    nominal_dt = float(np.median(dt))
    if not (math.isfinite(nominal_dt) and nominal_dt > 0):
        raise ValueError("Invalid non-positive median sample interval")

    duration_s = float(t[-1] - t[0])
    fs_median = 1.0 / nominal_dt
    fs_endpoint = (len(t) - 1) / duration_s if duration_s > 0 else 0.0
    rate_disagreement = abs(fs_median - fs_endpoint) / max(fs_median, 1e-12)

    if not (math.isfinite(fs_median) and 1.0 <= fs_median <= 100000.0) or duration_s > 120.0 or duration_s / nominal_dt > 2_000_000:
        raise ValueError("Unreasonable recording duration or timestamp scale")

    step = np.maximum(1, np.rint(dt / nominal_dt).astype(int))
    estimated_missing = int(np.sum(step - 1))
    large_gaps = int(np.sum(dt > 1.5 * nominal_dt))
    jitter_ratio = float(np.std(dt) / nominal_dt)

    if large_gaps > 0:
        reasons.append(f"TIMING_LARGE_GAPS:{large_gaps}")
    if estimated_missing > 0:
        reasons.append(f"TIMING_ESTIMATED_MISSING:{estimated_missing}")
    if jitter_ratio >= 0.20:
        reasons.append(f"TIMING_EXCESSIVE_JITTER:{jitter_ratio:.4f}")
    if rate_disagreement > 0.02:
        reasons.append(f"TIMING_RATE_DISAGREEMENT:{rate_disagreement:.4f}")
    if duration_s < 1.5:
        reasons.append(f"TIMING_DURATION_TOO_SHORT:{duration_s:.3f}s")
    if ingested.malformed_required_rows > 0:
        reasons.append("TIMING_MALFORMED_REQUIRED_ROWS")

    wg3_profile = (provenance.profile == "WG3-1.0")
    if wg3_profile:
        if not (WG3_FS_MIN <= fs_median <= WG3_FS_MAX):
            reasons.append(f"WG3_MEDIAN_RATE_OUT_OF_RANGE:{fs_median:.2f}Hz")
        if not (WG3_FS_MIN <= fs_endpoint <= WG3_FS_MAX):
            reasons.append(f"WG3_ENDPOINT_RATE_OUT_OF_RANGE:{fs_endpoint:.2f}Hz")
        if provenance.metadata and isinstance(provenance.metadata.get("effective_fs"), (int, float)):
            meta_fs = float(provenance.metadata["effective_fs"])
            if meta_fs > 0 and abs(fs_endpoint - meta_fs) / meta_fs > 0.02:
                reasons.append("WG3_RATE_METADATA_MISMATCH")

    timing_status = "pass" if not reasons else "fail"

    t_uni = np.arange(0.0, t[-1], nominal_dt)
    if t_uni.size < 2:
        t_uni = t.copy()
    a_interp_counts = np.interp(t_uni, t, counts)
    median_offset = float(np.median(a_interp_counts))
    a_centered_counts = a_interp_counts - median_offset

    use_mps2 = False
    if scale_mode == "mps2_adxl345":
        use_mps2 = True
        scale_basis = "explicit ADXL345 FULL_RES 0.0039 g/count * 9.80665 m/s2"
    elif scale_mode == "counts":
        use_mps2 = False
        scale_basis = "raw counts (unscaled)"
    else:
        if provenance.integrity == "verified_bundle" and provenance.profile == "WG3-1.0":
            use_mps2 = True
            scale_basis = "verified WG3-1.0 ADXL345 FULL_RES 0.0039 g/count * 9.80665 m/s2"
        else:
            use_mps2 = False
            scale_basis = "unknown scale; retained in counts (no unverified g/count assumption)"

    if use_mps2:
        accel_uni = a_centered_counts * ADXL345_MPS2_PER_COUNT
        units = "m/s2"
    else:
        accel_uni = a_centered_counts
        units = "counts"

    hammer_uni: Optional[np.ndarray] = None
    if ingested.hammer_present and ingested.hammer_counts_raw is not None:
        valid_h_mask = np.isfinite(ingested.hammer_counts_raw)
        if np.sum(valid_h_mask) >= 2:
            hammer_uni = np.interp(t_uni, t[valid_h_mask], ingested.hammer_counts_raw[valid_h_mask])

    return TimingCheck(
        sample_count=ingested.usable_row_count,
        duration_s=duration_s,
        fs_median_hz=fs_median,
        fs_endpoint_hz=fs_endpoint,
        rate_disagreement_ratio=rate_disagreement,
        jitter_ratio=jitter_ratio,
        large_gaps=large_gaps,
        estimated_missing=estimated_missing,
        wg3_profile_applied=wg3_profile,
        timing_status=timing_status,
        t_uniform=t_uni,
        accel_uniform=accel_uni,
        hammer_uniform=hammer_uni,
        units=units,
        scale_basis=scale_basis,
        median_offset_counts=median_offset,
        reasons=reasons,
    )
