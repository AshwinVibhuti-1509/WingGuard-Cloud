"""End-to-end trial analysis pipeline with strict eligibility gates and immutable atomic outputs.

Addresses D01-D04, D08-D10, D12, WG-D013, WG-D014, WG-D017, and A02-A07.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from studio import SCHEMA_VERSION, SOFTWARE_LABEL
from studio.analysis.damping import DampingResult, estimate_damping
from studio.analysis.io import (
    IngestedCSV,
    ProvenanceCheck,
    TimingCheck,
    inspect_sidecar,
    prepare_signal,
    read_csv_strict,
)
from studio.analysis.spectral import (
    FFTSpectrum,
    WelchSpectrum,
    compute_fft_amplitude,
    compute_welch_psd,
    find_candidate_peak,
)
from studio.contracts import build_analysis_record, build_trial_record


def robust_sigma(x: np.ndarray) -> float:
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) + 1e-9


def moving_rms(x: np.ndarray, width: int) -> np.ndarray:
    w = max(3, int(width))
    return np.sqrt(np.convolve(x * x, np.ones(w, dtype=float) / w, mode="same"))


def detect_onset(
    a: np.ndarray,
    h: Optional[np.ndarray],
    fs: float,
    *,
    units: str = "m/s2",
) -> Tuple[Optional[int], str, str]:
    """Detect a single sustained motion onset."""
    n = len(a)
    pre = max(10, int(0.20 * fs))
    post = max(10, int(0.20 * fs))
    start = max(pre, int(0.30 * fs))
    stop = n - max(post, int(0.70 * fs))
    if stop <= start:
        return None, "recording too short for onset detection", "fail"

    abs_floor = 0.10 if units == "m/s2" else 2.6
    abs_short_floor = 0.18 if units == "m/s2" else 4.7

    x2 = np.cumsum(np.r_[0.0, a * a])
    idx = np.arange(start, stop)
    old = np.sqrt(np.maximum(0.0, (x2[idx] - x2[idx - pre]) / pre))
    new = np.sqrt(np.maximum(0.0, (x2[idx + post] - x2[idx]) / post))
    noise = max(robust_sigma(a[: max(pre, int(0.5 * fs))]), 1e-8)
    ratio = new / np.maximum(old, noise)

    good = (ratio > 2.4) & (new > max(2.7 * noise, abs_floor))
    if not np.any(good):
        return None, "no sustained onset above background", "fail"

    candidates = idx[good]
    first = int(candidates[0])
    short = moving_rms(a, max(5, int(0.018 * fs)))
    baseline = max(float(np.sqrt(np.mean(a[max(0, first - pre) : first] ** 2))), noise)
    threshold = max(4.0 * baseline, abs_short_floor)
    left = max(int(0.10 * fs), first - int(0.02 * fs))
    right = min(n - int(0.70 * fs), first + int(0.28 * fs))
    crossings = np.flatnonzero(short[left:right] > threshold)
    if crossings.size > 0:
        first = left + int(crossings[0])

    why = "acceleration increase"
    if h is not None:
        hn = robust_sigma(h)
        span = h[max(0, first - int(0.04 * fs)) : min(len(h), first + int(0.04 * fs))]
        if span.size and float(np.max(np.abs(span - np.median(h)))) > max(10.0 * hn, 100.0):
            why = "acceleration onset with piezo pulse (uncalibrated)"
    return first, why, "pass"


def select_ringdown(
    a: np.ndarray,
    fs: float,
    idx: Optional[int],
    *,
    units: str = "m/s2",
) -> Tuple[Optional[np.ndarray], int, int, str, str, List[str]]:
    """Select post-event free-decay window and run conservative decay & double-hit checks (A06)."""
    if idx is None:
        return None, 0, 0, "No motion onset selected", "fail", ["NO_MOTION_ONSET"]

    start = idx + max(3, int(0.015 * fs))
    stop = min(len(a), idx + int(2.8 * fs))
    seg = a[start:stop]
    if seg.size < max(120, int(0.8 * fs)):
        return seg, start, stop, "Insufficient samples after event", "fail", ["INSUFFICIENT_POST_EVENT_SAMPLES"]

    min_early = 0.12 if units == "m/s2" else 3.1
    w = max(10, int(0.18 * fs))
    early = float(np.sqrt(np.mean(seg[:w] ** 2)))
    late = float(np.sqrt(np.mean(seg[-w:] ** 2)))

    if early < min_early:
        return seg, start, stop, "Vibration too weak for reliable free decay", "fail", ["WEAK_POST_EVENT_VIBRATION"]
    if early <= 1.8 * late:
        return seg, start, stop, "No clear reduction in vibration amplitude", "fail", ["NO_CLEAR_AMPLITUDE_DECAY"]

    w_short = max(5, int(0.08 * fs))
    rms = moving_rms(seg, w_short)
    early_peak_rms = max(float(np.max(rms[: max(w_short, int(0.20 * fs))])), 1e-9)

    if len(rms) > int(0.55 * fs) and float(np.max(rms[int(0.55 * fs) :])) > 0.85 * early_peak_rms:
        return (
            seg,
            start,
            stop,
            "Possible repeated or sustained excitation",
            "fail",
            ["POSSIBLE_REPEATED_OR_SUSTAINED_EXCITATION"],
        )

    search_start = max(w_short, int(0.12 * fs))
    if len(rms) > search_start + w_short:
        running_min = np.minimum.accumulate(rms[search_start:])
        surge_mask = (rms[search_start:] > 1.45 * np.maximum(running_min, 1e-9)) & (
            rms[search_start:] > 0.50 * early_peak_rms
        )
        if np.any(surge_mask):
            return (
                seg,
                start,
                stop,
                "Secondary impact or renewed excitation detected during decay",
                "fail",
                ["SECONDARY_IMPACT_DETECTED"],
            )

    return seg, start, stop, "Decay visible", "pass", []


def compute_analysis_identity(
    *,
    raw_sha256: str,
    provenance: ProvenanceCheck,
    axis: str,
    scale_mode: str,
    fmax_hz: float,
    manual_event_s: Optional[float],
    stationary_trial_id: Optional[str],
    software: str = SOFTWARE_LABEL,
    schema_version: str = SCHEMA_VERSION,
) -> str:
    """Compute complete 64-hex SHA-256 identity covering all scientific parameters, provenance, metadata & versions (WG-D017)."""
    payload = {
        "raw_sha256": raw_sha256,
        "software": software,
        "schema_version": schema_version,
        "provenance": {
            "integrity": provenance.integrity,
            "origin": provenance.origin,
            "route": provenance.route,
            "profile": provenance.profile,
            "metadata_sha256": provenance.metadata_sha256,
            "serial_sha256": provenance.serial_sha256,
            "manifest_sha256": provenance.manifest_sha256,
            "stationary_trial_id": stationary_trial_id,
        },
        "parameters": {
            "axis": axis,
            "scale_mode": scale_mode,
            "fmax_hz": float(fmax_hz),
            "manual_event_s": None if manual_event_s is None else round(float(manual_event_s), 6),
        },
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# Backward-compatible alias
def compute_parameter_hash(**kwargs: Any) -> str:
    blob = json.dumps(kwargs, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_committed_analysis_dir(target_dir: Path, raw_sha256: str, identity_hash: str) -> bool:
    """Return True ONLY if target_dir holds a complete, digest-verified committed analysis (WG-D017)."""
    commit_path = target_dir / "commit.json"
    if not commit_path.exists():
        return False
    try:
        commit = json.loads(commit_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(commit, dict) or commit.get("committed") is not True:
        return False
    if commit.get("raw_sha256") != raw_sha256 or commit.get("analysis_identity") != identity_hash:
        return False
    files = commit.get("files")
    if not isinstance(files, dict) or not {"analysis_detail.json", "analysis_summary.txt", "analysis_diagnostic.png"}.issubset(files):
        return False
    for fname, expected_sha in files.items():
        fp = target_dir / fname
        if not fp.exists() or _sha256_file(fp) != expected_sha:
            return False
    return True


def _acquire_dir_lock(lock_path: Path, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()}".encode("ascii"))
            os.close(fd)
            return
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for analysis publication lock: {lock_path}")
            time.sleep(0.02)


def _release_dir_lock(lock_path: Path) -> None:
    try:
        lock_path.unlink()
    except OSError:
        pass


@dataclass
class AnalysisOutput:
    trial_record: Dict[str, Any]
    analysis_record: Dict[str, Any]
    detail: Dict[str, Any]
    parameter_hash: str
    signal_screen_passed: bool
    experimental_eligible: bool
    fft: FFTSpectrum
    welch: WelchSpectrum
    damping: DampingResult
    output_dir: Optional[Path] = None
    plot_path: Optional[Path] = None
    summary_path: Optional[Path] = None
    json_path: Optional[Path] = None
    replayed_from_committed: bool = False


def analyze_csv(
    csv_path: Path,
    *,
    axis: str = "accel_counts",
    scale_mode: str = "auto",
    fmax_hz: float = 150.0,
    manual_event_s: Optional[float] = None,
    output_dir: Optional[Path] = None,
    write_outputs: bool = True,
    origin_hint: Optional[str] = None,
    route_hint: Optional[str] = None,
    stationary_trial_id: Optional[str] = None,
    trial_id: Optional[str] = None,
    inject_write_failure: bool = False,
) -> AnalysisOutput:
    """Run full WG-S02-R1 scientific analysis on a CSV file with immutable atomic output publication (WG-D017)."""
    csv_path = Path(csv_path)
    if not (math.isfinite(fmax_hz) and fmax_hz > 0):
        raise ValueError(f"fmax_hz must be positive and finite, got {fmax_hz}")

    ingested = read_csv_strict(csv_path)
    provenance = inspect_sidecar(
        csv_path,
        ingested.raw_sha256,
        ingested.raw_row_count,
        is_wg3_format=ingested.is_wg3_format,
        origin_hint=origin_hint,
        route_hint=route_hint,
    )

    meta = provenance.metadata if isinstance(provenance.metadata, dict) else None
    resolved_stationary_id = stationary_trial_id or (meta.get("stationary_trial_id") if meta else None)

    identity_hash = compute_analysis_identity(
        raw_sha256=ingested.raw_sha256,
        provenance=provenance,
        axis=axis,
        scale_mode=scale_mode,
        fmax_hz=fmax_hz,
        manual_event_s=manual_event_s,
        stationary_trial_id=resolved_stationary_id,
    )
    resolved_trial_id = trial_id or (
        meta["capture_id"]
        if meta and meta.get("capture_id")
        else f"trial-{ingested.raw_sha256[:12]}"
    )
    analysis_id = f"an-{ingested.raw_sha256[:12]}-{identity_hash[:12]}"

    timing = prepare_signal(ingested, provenance, axis=axis, scale_mode=scale_mode)

    event_reasons: List[str] = []
    if manual_event_s is not None:
        if not (0.0 <= manual_event_s < timing.t_uniform[-1] - 0.75):
            idx = None
            event_source = f"MANUAL mark at {manual_event_s:.2f}s out of valid range"
            event_status = "fail"
            event_reasons.append("MANUAL_EVENT_OUT_OF_RANGE")
        else:
            idx = int(np.argmin(np.abs(timing.t_uniform - manual_event_s)))
            event_source = f"MANUAL mark at {manual_event_s:.2f}s; does not bypass decay gates"
            event_status = "pass"
    else:
        idx, event_source, event_status = detect_onset(
            timing.accel_uniform,
            timing.hammer_uniform,
            timing.fs_median_hz,
            units=timing.units,
        )
        if event_status != "pass":
            event_reasons.append("EVENT_NOT_DETECTED")

    seg, seg_start, seg_stop, decay_human, decay_status, decay_reasons = select_ringdown(
        timing.accel_uniform,
        timing.fs_median_hz,
        idx,
        units=timing.units,
    )

    spec_seg = seg if (seg is not None and len(seg) > 32) else timing.accel_uniform
    fft_spec = compute_fft_amplitude(spec_seg, timing.fs_median_hz, units=timing.units, remove_mean=True)
    welch_spec = compute_welch_psd(spec_seg, timing.fs_median_hz, units=timing.units)
    peak_info = find_candidate_peak(welch_spec.freqs_hz, welch_spec.psd, timing.fs_median_hz, fmax_hz)
    candidate_hz = peak_info[0] if peak_info is not None else None

    pre_noise_rms: Optional[float] = None
    if idx is not None and idx >= max(20, int(0.30 * timing.fs_median_hz)):
        pre_slice = timing.accel_uniform[: max(20, idx - int(0.05 * timing.fs_median_hz))]
        if pre_slice.size >= 20:
            pre_noise_rms = float(np.sqrt(np.mean((pre_slice - np.mean(pre_slice)) ** 2)))

    signal_reasons: List[str] = []
    signal_reasons.extend(ingested.reasons)
    signal_reasons.extend(timing.reasons)
    signal_reasons.extend(event_reasons)
    signal_reasons.extend(decay_reasons)
    if candidate_hz is None:
        signal_reasons.append("NO_PROMINENT_SPECTRAL_PEAK")

    signal_screen_passed = (
        ingested.malformed_required_rows == 0
        and ingested.clipping_status == "pass"
        and timing.timing_status == "pass"
        and event_status == "pass"
        and decay_status == "pass"
        and candidate_hz is not None
    )

    if decay_status == "pass" and candidate_hz is not None:
        damping_res = estimate_damping(seg, timing.fs_median_hz, candidate_hz, noise_rms=pre_noise_rms)
    else:
        damping_res = estimate_damping(None, timing.fs_median_hz, None)

    elig_reasons: List[str] = []
    elig_reasons.extend(provenance.reasons)
    elig_reasons.extend(signal_reasons)

    kind = meta.get("kind", "unknown") if meta else "unknown"
    if kind not in ("stationary", "tap", "unknown"):
        kind = "unknown"
    if kind != "tap":
        elig_reasons.append(f"TRIAL_KIND_NOT_TAP:{kind}")
    if provenance.origin != "team_measured":
        elig_reasons.append(f"ORIGIN_NOT_TEAM_MEASURED:{provenance.origin}")
    if provenance.integrity != "verified_bundle":
        elig_reasons.append(f"INTEGRITY_NOT_VERIFIED:{provenance.integrity}")
    if timing.units != "m/s2":
        elig_reasons.append("UNITS_UNVERIFIED_COUNTS")

    experimental_eligible = (
        signal_screen_passed
        and provenance.integrity == "verified_bundle"
        and provenance.origin == "team_measured"
        and kind == "tap"
        and timing.units == "m/s2"
        and meta is not None
        and bool(str(meta.get("specimen", "")).strip())
        and bool(str(meta.get("condition", "")).strip())
        and bool(str(meta.get("capture_id", "")).strip())
    )

    eligibility = "qualified" if experimental_eligible else "diagnostic"
    qualified_fd_hz = candidate_hz if experimental_eligible else None
    pub_zeta_env = damping_res.published_zeta_envelope if (experimental_eligible and damping_res.combined_accepted) else None
    pub_zeta_dec = damping_res.published_zeta_decrement if (experimental_eligible and damping_res.combined_accepted) else None

    if experimental_eligible and not damping_res.combined_accepted:
        elig_reasons.extend(damping_res.reasons)

    # Full-digest directory paths (WG-D017)
    detail_ref = f"derivatives/{ingested.raw_sha256}/{identity_hash}/analysis_detail.json"
    if write_outputs:
        detail_ref = "analysis_detail.json"

    trial_record = build_trial_record(
        trial_id=resolved_trial_id,
        setup_id=meta.get("setup_id") or meta.get("specimen") if meta else None,
        condition_id=meta.get("condition") if meta else None,
        kind=kind,
        route=provenance.route,
        origin=provenance.origin,
        integrity=provenance.integrity,
        raw_sha256=ingested.raw_sha256,
        raw_file=csv_path.name,
        original_name=csv_path.name,
        capture_id=meta.get("capture_id") if meta else None,
        created_utc=meta.get("created_utc") if meta else None,
        operator=meta.get("operator") if meta else None,
        parent_trial_id=meta.get("parent_trial_id") if meta else None,
        profile=provenance.profile,
        units=timing.units,
        sample_count=ingested.raw_row_count,
        metadata_ref=provenance.metadata_ref,
        serial_ref=provenance.serial_ref,
        stationary_trial_id=resolved_stationary_id,
        operator_attestation_ref=meta.get("operator_attestation_ref") if meta else None,
    )

    analysis_record = build_analysis_record(
        analysis_id=analysis_id,
        trial_id=resolved_trial_id,
        raw_sha256=ingested.raw_sha256,
        origin=provenance.origin,
        integrity=provenance.integrity,
        axis=axis,
        scale_basis=timing.scale_basis,
        fmax_hz=fmax_hz,
        manual_event_s=manual_event_s,
        sample_count=ingested.usable_row_count,
        duration_s=timing.duration_s,
        fs_median_hz=timing.fs_median_hz,
        fs_endpoint_hz=timing.fs_endpoint_hz,
        jitter_ratio=timing.jitter_ratio,
        large_gaps=timing.large_gaps,
        clipping=ingested.clipping_status,
        timing=timing.timing_status,
        event=event_status,
        decay=decay_status,
        eligibility=eligibility,
        candidate_hz=candidate_hz,
        qualified_fd_hz=qualified_fd_hz,
        zeta_envelope=pub_zeta_env,
        zeta_decrement=pub_zeta_dec,
        reasons=elig_reasons if eligibility == "diagnostic" else damping_res.reasons,
        detail_ref=detail_ref,
    )

    detail: Dict[str, Any] = {
        "analysis_record": analysis_record,
        "trial_record": trial_record,
        "parameter_hash": identity_hash,
        "analysis_identity": identity_hash,
        "signal_screen_passed": signal_screen_passed,
        "experimental_eligible": experimental_eligible,
        "ingestion": {
            "raw_row_count": ingested.raw_row_count,
            "usable_row_count": ingested.usable_row_count,
            "rejected_row_count": ingested.rejected_row_count,
            "malformed_required_rows": ingested.malformed_required_rows,
            "rejected_reasons": ingested.rejected_reasons,
            "is_wg3_format": ingested.is_wg3_format,
            "z_alias_consistent": ingested.z_alias_consistent,
            "hammer_present": ingested.hammer_present,
            "hammer_valid_count": ingested.hammer_valid_count,
            "hammer_missing_count": ingested.hammer_missing_count,
            "hammer_all_zero": ingested.hammer_all_zero,
            "rail_summary": {k: v.to_dict() for k, v in ingested.rail_summary.items()},
            "affected_rail_axes": ingested.affected_rail_axes,
        },
        "provenance": {
            "integrity": provenance.integrity,
            "origin": provenance.origin,
            "route": provenance.route,
            "profile": provenance.profile,
            "metadata_sha256": provenance.metadata_sha256,
            "serial_sha256": provenance.serial_sha256,
            "manifest_sha256": provenance.manifest_sha256,
            "sidecar_error": provenance.sidecar_error,
            "reasons": provenance.reasons,
            "metadata": provenance.metadata,
        },
        "timing": {
            "duration_s": timing.duration_s,
            "fs_median_hz": timing.fs_median_hz,
            "fs_endpoint_hz": timing.fs_endpoint_hz,
            "rate_disagreement_ratio": timing.rate_disagreement_ratio,
            "jitter_ratio": timing.jitter_ratio,
            "large_gaps": timing.large_gaps,
            "estimated_missing": timing.estimated_missing,
            "wg3_profile_applied": timing.wg3_profile_applied,
            "units": timing.units,
            "scale_basis": timing.scale_basis,
            "median_offset_counts": timing.median_offset_counts,
            "reasons": timing.reasons,
        },
        "event": {
            "sample_index": idx,
            "event_time_s": float(timing.t_uniform[idx]) if idx is not None else None,
            "source": event_source,
            "status": event_status,
            "decay_window_start_idx": seg_start,
            "decay_window_stop_idx": seg_stop,
            "decay_reason": decay_human,
            "decay_status": decay_status,
        },
        "spectra": {
            "fft": fft_spec.to_metadata_dict(),
            "welch": welch_spec.to_metadata_dict(),
            "candidate_hz": candidate_hz,
            "candidate_relative_power": peak_info[1] if peak_info else None,
        },
        "damping": damping_res.to_dict(),
    }

    resolved_out_dir: Optional[Path] = None
    plot_path: Optional[Path] = None
    summary_path: Optional[Path] = None
    json_path: Optional[Path] = None
    replayed = False

    if write_outputs:
        base_out = Path(output_dir) if output_dir is not None else (csv_path.parent / "derivatives")
        raw_bucket = base_out / ingested.raw_sha256
        raw_bucket.mkdir(parents=True, exist_ok=True)
        resolved_out_dir = raw_bucket / identity_hash
        lock_path = raw_bucket / f".lock_{identity_hash[:16]}"

        _acquire_dir_lock(lock_path)
        try:
            # WG-D017: Safe idempotent replay — NEVER rewrite an already-committed immutable analysis
            if resolved_out_dir.exists():
                if _verify_committed_analysis_dir(resolved_out_dir, ingested.raw_sha256, identity_hash):
                    replayed = True
                else:
                    # Quarantine interrupted / corrupt uncommitted directory before republishing
                    quarantine = raw_bucket / f".interrupted_{identity_hash[:16]}_{uuid.uuid4().hex[:6]}"
                    os.replace(resolved_out_dir, quarantine)

            if not replayed:
                stage_dir = Path(tempfile.mkdtemp(prefix=f".stage_{identity_hash[:12]}_", dir=raw_bucket))
                try:
                    _write_analysis_outputs(
                        csv_path=csv_path,
                        timing=timing,
                        idx=idx,
                        fft_spec=fft_spec,
                        welch_spec=welch_spec,
                        damping_res=damping_res,
                        analysis_record=analysis_record,
                        detail=detail,
                        fmax_hz=fmax_hz,
                        plot_path=stage_dir / "analysis_diagnostic.png",
                        summary_path=stage_dir / "analysis_summary.txt",
                        json_path=stage_dir / "analysis_detail.json",
                    )
                    if inject_write_failure:
                        raise OSError("Injected interruption during analysis output publication")

                    files_map = {
                        fname: _sha256_file(stage_dir / fname)
                        for fname in ("analysis_detail.json", "analysis_summary.txt", "analysis_diagnostic.png")
                    }
                    commit_doc = {
                        "schema_version": SCHEMA_VERSION,
                        "software": SOFTWARE_LABEL,
                        "committed": True,
                        "committed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        "raw_sha256": ingested.raw_sha256,
                        "analysis_identity": identity_hash,
                        "analysis_id": analysis_id,
                        "files": files_map,
                    }
                    (stage_dir / "commit.json").write_text(
                        json.dumps(commit_doc, indent=2, sort_keys=True), encoding="utf-8"
                    )
                    # Atomic same-volume directory promotion
                    os.replace(stage_dir, resolved_out_dir)
                finally:
                    if stage_dir.exists():
                        shutil.rmtree(stage_dir, ignore_errors=True)

            plot_path = resolved_out_dir / "analysis_diagnostic.png"
            summary_path = resolved_out_dir / "analysis_summary.txt"
            json_path = resolved_out_dir / "analysis_detail.json"
        finally:
            _release_dir_lock(lock_path)

    return AnalysisOutput(
        trial_record=trial_record,
        analysis_record=analysis_record,
        detail=detail,
        parameter_hash=identity_hash,
        signal_screen_passed=signal_screen_passed,
        experimental_eligible=experimental_eligible,
        fft=fft_spec,
        welch=welch_spec,
        damping=damping_res,
        output_dir=resolved_out_dir,
        plot_path=plot_path,
        summary_path=summary_path,
        json_path=json_path,
        replayed_from_committed=replayed,
    )


def _write_analysis_outputs(
    *,
    csv_path: Path,
    timing: TimingCheck,
    idx: Optional[int],
    fft_spec: FFTSpectrum,
    welch_spec: WelchSpectrum,
    damping_res: DampingResult,
    analysis_record: Dict[str, Any],
    detail: Dict[str, Any],
    fmax_hz: float,
    plot_path: Path,
    summary_path: Path,
    json_path: Path,
) -> None:
    elig = analysis_record["eligibility"]
    cand = analysis_record["candidate_hz"]
    qual_fd = analysis_record["qualified_fd_hz"]
    z_env = analysis_record["zeta_envelope"]
    z_dec = analysis_record["zeta_decrement"]
    reasons = analysis_record["reasons"]

    notes = [
        f"Recording: {csv_path.name}",
        f"Raw SHA-256: {analysis_record['raw_sha256']}",
        f"Analysis identity: {detail['analysis_identity']}",
        f"Origin: {analysis_record['origin']} | Integrity: {analysis_record['integrity']} | Eligibility: {elig.upper()}",
        f"Signal screen: {'PASS' if detail['signal_screen_passed'] else 'FAIL'}",
        f"Rows: raw={detail['ingestion']['raw_row_count']}, usable={detail['ingestion']['usable_row_count']}, rejected={detail['ingestion']['rejected_row_count']}",
        f"Clipping screen: {analysis_record['metrics']['clipping']} (affected axes: {detail['ingestion']['affected_rail_axes'] or 'none'})",
        f"Timing: {analysis_record['metrics']['timing']} | fs_median={timing.fs_median_hz:.2f} Hz, fs_endpoint={timing.fs_endpoint_hz:.2f} Hz, jitter={timing.jitter_ratio:.4f}, gaps={timing.large_gaps}",
        f"Scale & units: {timing.units} ({timing.scale_basis})",
        f"Event: {detail['event']['source']} | Decay: {detail['event']['decay_reason']} ({analysis_record['metrics']['decay']})",
        f"Candidate spectral peak: {cand:.3f} Hz (CANDIDATE ONLY)" if cand is not None else "Candidate spectral peak: NONE",
        f"Qualified damped frequency: {qual_fd:.3f} Hz" if qual_fd is not None else "Qualified damped frequency: NULL (withheld)",
        f"Qualified damping (envelope): {100*z_env:.3f}%" if z_env is not None else "Qualified damping (envelope): NULL (withheld)",
        f"Qualified damping (peak decrement): {100*z_dec:.3f}%" if z_dec is not None else "Qualified damping (peak decrement): NULL (withheld)",
        f"Reasons: {', '.join(reasons) if reasons else 'none'}",
    ]
    summary_path.write_text("\n".join(notes) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(detail, indent=2, sort_keys=True), encoding="utf-8")

    fig, axs = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.suptitle(
        f"WingGuard WG-S02-R1 | {csv_path.name} [{elig.upper()} | {analysis_record['origin']}]",
        fontsize=13,
        weight="bold",
    )
    axs[0, 0].plot(timing.t_uniform, timing.accel_uniform, lw=0.8)
    if idx is not None:
        axs[0, 0].axvline(timing.t_uniform[idx], ls="--", c="tab:red", label=f"event {timing.t_uniform[idx]:.2f}s")
        axs[0, 0].legend(fontsize=8)
    axs[0, 0].set(
        title=f"Time history | fs_med={timing.fs_median_hz:.1f} Hz, fs_end={timing.fs_endpoint_hz:.1f} Hz",
        xlabel="Time (s)",
        ylabel=f"Acceleration ({timing.units}), median removed",
    )
    axs[0, 0].grid(alpha=0.3)

    m_fft = fft_spec.freqs_hz <= min(fmax_hz, 0.5 * timing.fs_median_hz)
    axs[0, 1].plot(fft_spec.freqs_hz[m_fft], fft_spec.amplitude[m_fft], lw=0.9)
    if cand is not None:
        axs[0, 1].axvline(cand, c="tab:orange", ls="--")
    axs[0, 1].set(
        title=f"One-sided Hann FFT amplitude (df_phys={fft_spec.physical_resolution_hz:.3f} Hz)",
        xlabel="Frequency (Hz)",
        ylabel=f"Amplitude ({fft_spec.units})",
    )
    axs[0, 1].grid(alpha=0.3)

    m_psd = welch_spec.freqs_hz <= min(fmax_hz, 0.5 * timing.fs_median_hz)
    axs[1, 0].semilogy(welch_spec.freqs_hz[m_psd], np.maximum(welch_spec.psd[m_psd], 1e-16), lw=1.0)
    if cand is not None:
        axs[1, 0].axvline(cand, c="tab:orange", ls="--", label=f"candidate {cand:.2f} Hz")
        axs[1, 0].legend(fontsize=8)
    axs[1, 0].set(
        title=f"Welch PSD (Hann, nperseg={welch_spec.nperseg}, segs={welch_spec.n_segments}, df={welch_spec.bin_width_hz:.3f} Hz)",
        xlabel="Frequency (Hz)",
        ylabel=f"PSD ({welch_spec.units})",
    )
    axs[1, 0].grid(alpha=0.3)

    if z_env is not None and z_dec is not None and damping_res.t_s is not None and damping_res.filtered is not None and damping_res.envelope is not None and damping_res.fit_curve is not None:
        axs[1, 1].plot(damping_res.t_s, damping_res.filtered, lw=0.5, label="bandpassed")
        axs[1, 1].plot(damping_res.t_s, damping_res.envelope, lw=1.4, label="Hilbert envelope")
        axs[1, 1].plot(
            damping_res.t_s,
            damping_res.fit_curve,
            lw=1.0,
            ls="--",
            label=f"env ζ={100*z_env:.2f}%, dec ζ={100*z_dec:.2f}%",
        )
        axs[1, 1].legend(fontsize=8)
        axs[1, 1].set(xlabel="Time since window start (s)", ylabel=f"Acceleration ({timing.units})")
    else:
        msg = "Damping WITHHELD\n" + "\n".join((reasons or damping_res.reasons)[:4])
        axs[1, 1].text(0.5, 0.5, msg, ha="center", va="center", transform=axs[1, 1].transAxes, fontsize=9, wrap=True)
        axs[1, 1].set_xticks([])
        axs[1, 1].set_yticks([])
    axs[1, 1].set_title("Damping — dual-method gated")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
