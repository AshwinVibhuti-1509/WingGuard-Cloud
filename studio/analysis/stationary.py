"""Linked stationary rest-screen verification (D04, D08, D12, WG-D013, WG-D015)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from studio.analysis.io import ADXL345_G_PER_COUNT, WG3_FS_MAX, WG3_FS_MIN, inspect_sidecar, read_csv_strict


@dataclass
class StationaryScreenResult:
    passed: bool
    qualified: bool
    setup_id: Optional[str]
    setup_revision: Optional[str]
    capture_id: Optional[str]
    raw_sha256: str
    median_xyz_g: Optional[List[float]]
    gravity_norm_g: Optional[float]
    rms_noise_xyz_g: Optional[List[float]]
    fs_median_hz: Optional[float]
    fs_endpoint_hz: Optional[float]
    large_gaps: int
    jitter_ratio: Optional[float]
    clipping_status: str
    configuration: Optional[str] = None
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "qualified": self.qualified,
            "setup_id": self.setup_id,
            "setup_revision": self.setup_revision,
            "capture_id": self.capture_id,
            "raw_sha256": self.raw_sha256,
            "median_xyz_g": self.median_xyz_g,
            "gravity_norm_g": self.gravity_norm_g,
            "rms_noise_xyz_g": self.rms_noise_xyz_g,
            "fs_median_hz": self.fs_median_hz,
            "fs_endpoint_hz": self.fs_endpoint_hz,
            "large_gaps": self.large_gaps,
            "jitter_ratio": self.jitter_ratio,
            "clipping_status": self.clipping_status,
            "configuration": self.configuration,
            "reasons": self.reasons,
        }


def check_stationary_capture(
    csv_path: Path,
    *,
    expected_setup_id: Optional[str] = None,
    expected_setup_revision: Optional[str] = None,
) -> StationaryScreenResult:
    """Verify a stationary WG3 capture for gravity vector, noise floor, timing, rails, and complete bundle integrity."""
    ingested = read_csv_strict(csv_path)
    prov = inspect_sidecar(
        csv_path,
        ingested.raw_sha256,
        ingested.raw_row_count,
        is_wg3_format=ingested.is_wg3_format,
    )
    reasons: List[str] = []
    reasons.extend(ingested.reasons)
    reasons.extend(prov.reasons)

    if not ingested.is_wg3_format:
        reasons.append("STATIONARY_REQUIRES_WG3_3AXIS")
        return StationaryScreenResult(
            passed=False,
            qualified=False,
            setup_id=None,
            setup_revision=None,
            capture_id=None,
            raw_sha256=ingested.raw_sha256,
            median_xyz_g=None,
            gravity_norm_g=None,
            rms_noise_xyz_g=None,
            fs_median_hz=None,
            fs_endpoint_hz=None,
            large_gaps=0,
            jitter_ratio=None,
            clipping_status=ingested.clipping_status,
            reasons=list(dict.fromkeys(reasons)),
        )

    meta = prov.metadata if isinstance(prov.metadata, dict) else {}
    setup_id = meta.get("setup_id") or meta.get("specimen")
    setup_revision = meta.get("setup_revision")
    capture_id = meta.get("capture_id")
    configuration = meta.get("configuration")

    if ingested.usable_row_count < 200 or not ingested.monotonic_time:
        reasons.append("STATIONARY_INSUFFICIENT_OR_NONMONOTONIC")
        return StationaryScreenResult(
            passed=False,
            qualified=False,
            setup_id=setup_id,
            setup_revision=setup_revision,
            capture_id=capture_id,
            raw_sha256=ingested.raw_sha256,
            median_xyz_g=None,
            gravity_norm_g=None,
            rms_noise_xyz_g=None,
            fs_median_hz=None,
            fs_endpoint_hz=None,
            large_gaps=0,
            jitter_ratio=None,
            clipping_status=ingested.clipping_status,
            configuration=configuration,
            reasons=list(dict.fromkeys(reasons)),
        )

    t = ingested.time_s_rel
    dt = np.diff(t)
    med_dt = float(np.median(dt))
    fs_med = 1.0 / med_dt
    fs_end = (len(t) - 1) / float(t[-1] - t[0])
    gaps = int(np.sum(dt > 1.5 * med_dt))
    jitter = float(np.std(dt) / med_dt)

    axes_g = np.column_stack(
        [
            ingested.axes_raw["ax_counts"],
            ingested.axes_raw["ay_counts"],
            ingested.axes_raw["az_counts"],
        ]
    ) * ADXL345_G_PER_COUNT
    med_xyz = np.median(axes_g, axis=0)
    norm_g = float(np.linalg.norm(med_xyz))
    noise_xyz = np.std(axes_g, axis=0)

    if not (0.8 <= norm_g <= 1.2):
        reasons.append(f"GRAVITY_NORM_OUT_OF_RANGE:{norm_g:.3f}g")
    if float(np.max(noise_xyz)) > 0.05:
        reasons.append(f"STATIONARY_NOISE_HIGH:{float(np.max(noise_xyz)):.4f}g")
    if not (WG3_FS_MIN <= fs_med <= WG3_FS_MAX):
        reasons.append(f"WG3_MEDIAN_RATE_OUT_OF_RANGE:{fs_med:.2f}Hz")
    if not (WG3_FS_MIN <= fs_end <= WG3_FS_MAX):
        reasons.append(f"WG3_ENDPOINT_RATE_OUT_OF_RANGE:{fs_end:.2f}Hz")
    if gaps > 0:
        reasons.append(f"TIMING_LARGE_GAPS:{gaps}")
    if jitter >= 0.20:
        reasons.append(f"TIMING_EXCESSIVE_JITTER:{jitter:.4f}")

    signal_passed = (
        ingested.malformed_required_rows == 0
        and ingested.clipping_status == "pass"
        and (0.8 <= norm_g <= 1.2)
        and float(np.max(noise_xyz)) <= 0.05
        and (WG3_FS_MIN <= fs_med <= WG3_FS_MAX)
        and (WG3_FS_MIN <= fs_end <= WG3_FS_MAX)
        and gaps == 0
        and jitter < 0.20
    )

    if meta.get("kind") != "stationary":
        reasons.append(f"KIND_NOT_STATIONARY:{meta.get('kind')}")
    if not setup_id or not str(setup_id).strip():
        reasons.append("MISSING_SETUP_ID")
    if not setup_revision or not str(setup_revision).strip():
        reasons.append("MISSING_SETUP_REVISION")
    if expected_setup_id and setup_id != expected_setup_id:
        reasons.append(f"SETUP_ID_MISMATCH:{setup_id}!={expected_setup_id}")
    if expected_setup_revision and setup_revision != expected_setup_revision:
        reasons.append(f"SETUP_REVISION_MISMATCH:{setup_revision}!={expected_setup_revision}")

    qualified = (
        signal_passed
        and prov.integrity == "verified_bundle"
        and prov.origin == "team_measured"
        and meta.get("kind") == "stationary"
        and bool(setup_id and str(setup_id).strip())
        and bool(setup_revision and str(setup_revision).strip())
        and bool(capture_id and str(capture_id).strip())
        and (expected_setup_id is None or setup_id == expected_setup_id)
        and (expected_setup_revision is None or setup_revision == expected_setup_revision)
    )

    return StationaryScreenResult(
        passed=signal_passed,
        qualified=qualified,
        setup_id=setup_id,
        setup_revision=setup_revision,
        capture_id=capture_id,
        raw_sha256=ingested.raw_sha256,
        median_xyz_g=[float(x) for x in med_xyz],
        gravity_norm_g=norm_g,
        rms_noise_xyz_g=[float(x) for x in noise_xyz],
        fs_median_hz=fs_med,
        fs_endpoint_hz=fs_end,
        large_gaps=gaps,
        jitter_ratio=jitter,
        clipping_status=ingested.clipping_status,
        configuration=configuration,
        reasons=list(dict.fromkeys(reasons)),
    )
