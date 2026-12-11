"""Dual independent damping estimators with physical validity envelope (D10, A07).

Implements:
1. Hilbert envelope log-linear decay regression (zeta_envelope)
2. Same-sign positive-peak logarithmic decrement with 3-point parabolic sub-sample
   peak refinement (zeta_decrement)

Physical validity guards (never chosen to chase an expected answer):
- Minimum samples per cycle: fs / f0 >= 6.0 (prevents coarse discrete peak/filter distortion)
- Filter-pole separation: estimated decay rate sigma <= 0.45 * sigma_filter_min
  (prevents Butterworth bandpass impulse tail from dominating rapid physical decay, D10)
- Minimum cycles in fit window >= 5.0 and amplitude ratio >= 1.5
- Noise-floor clearance (> 3.5 * passband floor) and linearity (R^2 >= 0.85)
- Beating / modulation rejection (log-residual spread and peak rebound check)
- Cross-method agreement gate between Hilbert envelope and peak log decrement
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt


MIN_SAMPLES_PER_CYCLE = 6.0
MIN_CYCLES = 5.0
MIN_ENVELOPE_RATIO = 1.5
MIN_R2 = 0.95
MAX_ZETA = 0.25
MAX_FILTER_POLE_RATIO = 0.45
MAX_RESIDUAL_STD = 0.15
AGREEMENT_ABS_TOL = 0.0020
AGREEMENT_REL_TOL = 0.10


@dataclass
class MethodEstimate:
    method: str
    accepted: bool
    zeta: Optional[float] = None
    decay_rate_s_inv: Optional[float] = None
    r2: Optional[float] = None
    cycles: Optional[float] = None
    fit_start_idx: Optional[int] = None
    fit_stop_idx: Optional[int] = None
    amplitude_ratio: Optional[float] = None
    floor_value: Optional[float] = None
    residual_std: Optional[float] = None
    peak_indices: List[int] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "accepted": self.accepted,
            "zeta": self.zeta,
            "decay_rate_s_inv": self.decay_rate_s_inv,
            "r2": self.r2,
            "cycles": self.cycles,
            "fit_start_idx": self.fit_start_idx,
            "fit_stop_idx": self.fit_stop_idx,
            "amplitude_ratio": self.amplitude_ratio,
            "floor_value": self.floor_value,
            "residual_std": self.residual_std,
            "peak_count": len(self.peak_indices),
            "peak_indices": self.peak_indices,
            "reasons": self.reasons,
        }


@dataclass
class DampingResult:
    published_zeta_envelope: Optional[float]
    published_zeta_decrement: Optional[float]
    combined_accepted: bool
    samples_per_cycle: Optional[float]
    filter_band_hz: Optional[Tuple[float, float]]
    filter_min_pole_decay_s_inv: Optional[float]
    envelope_detail: MethodEstimate
    decrement_detail: MethodEstimate
    reasons: List[str] = field(default_factory=list)
    # Plot arrays (optional diagnostic visualization)
    t_s: Optional[np.ndarray] = None
    filtered: Optional[np.ndarray] = None
    envelope: Optional[np.ndarray] = None
    fit_curve: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "published_zeta_envelope": self.published_zeta_envelope,
            "published_zeta_decrement": self.published_zeta_decrement,
            "combined_accepted": self.combined_accepted,
            "samples_per_cycle": self.samples_per_cycle,
            "filter_band_hz": list(self.filter_band_hz) if self.filter_band_hz else None,
            "filter_min_pole_decay_s_inv": self.filter_min_pole_decay_s_inv,
            "envelope": self.envelope_detail.to_dict(),
            "decrement": self.decrement_detail.to_dict(),
            "reasons": self.reasons,
        }


def _parabolic_peak(y: np.ndarray, idx: int) -> Tuple[float, float]:
    """3-point quadratic interpolation around discrete peak index."""
    if idx <= 0 or idx >= len(y) - 1:
        return float(idx), float(y[idx])
    y0, y1, y2 = float(y[idx - 1]), float(y[idx]), float(y[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-15:
        return float(idx), y1
    delta = 0.5 * (y0 - y2) / denom
    delta = max(-0.5, min(0.5, delta))
    peak_val = y1 - 0.25 * (y0 - y2) * delta
    return float(idx) + delta, float(peak_val)


def estimate_damping(
    segment: Optional[np.ndarray],
    fs: float,
    f0: Optional[float],
    *,
    noise_rms: Optional[float] = None,
) -> DampingResult:
    """Compute independent Hilbert-envelope and peak-decrement damping estimates with strict gates."""
    env_est = MethodEstimate(method="hilbert_envelope", accepted=False)
    dec_est = MethodEstimate(method="peak_log_decrement", accepted=False)
    top_reasons: List[str] = []

    if segment is None or f0 is None or not math.isfinite(f0) or f0 <= 0 or not math.isfinite(fs) or fs <= 0:
        reason = "MISSING_SEGMENT_OR_FREQUENCY"
        env_est.reasons.append(reason)
        dec_est.reasons.append(reason)
        return DampingResult(None, None, False, None, None, None, env_est, dec_est, [reason])

    seg = np.asarray(segment, dtype=float)
    seg = seg - np.mean(seg)
    spc = float(fs / f0)

    if len(seg) < max(100, int(0.8 * fs)):
        reason = "SEGMENT_TOO_SHORT"
        env_est.reasons.append(reason)
        dec_est.reasons.append(reason)
        return DampingResult(None, None, False, spc, None, None, env_est, dec_est, [reason])

    # Physical validity envelope: require >= 6 samples per cycle
    if spc < MIN_SAMPLES_PER_CYCLE:
        reason = f"INSUFFICIENT_SAMPLES_PER_CYCLE:{spc:.2f}<{MIN_SAMPLES_PER_CYCLE:.1f}"
        env_est.reasons.append(reason)
        dec_est.reasons.append(reason)
        return DampingResult(None, None, False, spc, None, None, env_est, dec_est, [reason])

    # Bandpass filter design (±25% around f0, clamped safely away from DC/Nyquist)
    half_bw = max(1.5, 0.25 * f0)
    lo = max(0.5, f0 - half_bw)
    hi = min(0.45 * fs, f0 + half_bw)
    if lo >= hi or (hi - lo) < 1.0:
        reason = "FILTER_BAND_INVALID"
        env_est.reasons.append(reason)
        dec_est.reasons.append(reason)
        return DampingResult(None, None, False, spc, (lo, hi), None, env_est, dec_est, [reason])

    try:
        sos = butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos")
        _, poles, _ = butter(3, [lo, hi], btype="bandpass", fs=fs, output="zpk")
        filtered = sosfiltfilt(sos, seg)
    except ValueError:
        reason = "FILTER_DESIGN_ERROR"
        env_est.reasons.append(reason)
        dec_est.reasons.append(reason)
        return DampingResult(None, None, False, spc, (lo, hi), None, env_est, dec_est, [reason])

    # Continuous-time decay rate of the slowest filter pole: sigma_pole = -fs * ln(|p|)
    pole_mags = np.clip(np.abs(poles), 1e-12, 1.0 - 1e-12)
    sigma_filter_min = float(np.min(-fs * np.log(pole_mags)))

    # Hilbert envelope smoothed over ~1 period
    per = max(3, int(round(spc)))
    raw_env = np.abs(hilbert(filtered))
    kernel = np.ones(per, dtype=float) / per
    env = np.convolve(raw_env, kernel, mode="same")
    t = np.arange(len(env), dtype=float) / fs

    # Avoid filter edge transients at start and end
    begin = max(int(0.03 * fs), int(round(1.5 * spc)))
    end = len(env) - max(int(0.05 * fs), int(round(1.5 * spc)))
    if end <= begin + max(20, int(round(MIN_CYCLES * spc))):
        reason = "INSUFFICIENT_POST_TRANSIENT_WINDOW"
        env_est.reasons.append(reason)
        dec_est.reasons.append(reason)
        return DampingResult(None, None, False, spc, (lo, hi), sigma_filter_min, env_est, dec_est, [reason], t, filtered, env, None)

    # Passband noise floor estimate from tail and optional pre-event noise_rms
    peak_i = begin + int(np.argmax(env[begin:end]))
    top = float(env[peak_i])
    tail_len = max(20, int(0.18 * fs))
    tail_floor = float(np.median(env[-tail_len:]))
    if noise_rms is not None and math.isfinite(noise_rms) and noise_rms >= 0:
        band_noise = noise_rms * math.sqrt(2.0 * (hi - lo) / fs) * 1.25
        floor = max(band_noise, 0.01 * top, 1e-9)
    else:
        floor = max(tail_floor, 0.01 * top, 1e-9)
    if top <= 4.0 * floor:
        reason = "SIGNAL_NEAR_NOISE_FLOOR"
        env_est.reasons.append(reason)
        dec_est.reasons.append(reason)
        return DampingResult(None, None, False, spc, (lo, hi), sigma_filter_min, env_est, dec_est, [reason], t, filtered, env, None)

    # Select contiguous decaying region after peak, above noise floor and below onset shoulder
    idx_all = np.arange(len(env))
    mask = (idx_all >= peak_i) & (idx_all < end) & (env > 5.0 * floor) & (env < 0.92 * top)
    valid = np.flatnonzero(mask)
    if valid.size == 0:
        reason = "NO_VALID_DECAY_REGION"
        env_est.reasons.append(reason)
        dec_est.reasons.append(reason)
        return DampingResult(None, None, False, spc, (lo, hi), sigma_filter_min, env_est, dec_est, [reason], t, filtered, env, None)

    gaps = np.flatnonzero(np.diff(valid) > 1)
    if gaps.size > 0:
        valid = valid[: int(gaps[0]) + 1]

    fit_start = int(valid[0])
    fit_stop = int(valid[-1]) + 1
    cycles_env = float((t[valid[-1]] - t[valid[0]]) * f0)

    # --- METHOD 1: Hilbert Envelope Log-Linear Regression ---
    env_est.fit_start_idx = fit_start
    env_est.fit_stop_idx = fit_stop
    env_est.cycles = cycles_env
    env_est.floor_value = floor
    fit_curve: Optional[np.ndarray] = None

    if cycles_env < MIN_CYCLES or valid.size < max(20, int(round(MIN_CYCLES * spc))):
        env_est.reasons.append(f"INSUFFICIENT_CYCLES:{cycles_env:.2f}<{MIN_CYCLES:.1f}")
    else:
        xs = t[valid]
        ys = np.log(np.maximum(env[valid], 1e-15))
        slope, intercept = np.polyfit(xs, ys, 1)
        pred = slope * xs + intercept
        residuals = ys - pred
        denom = float(np.sum((ys - np.mean(ys)) ** 2))
        r2 = float(1.0 - np.sum(residuals ** 2) / denom) if denom > 0 else 0.0
        res_std = float(np.std(residuals))
        sigma_env = float(-slope)
        amp_ratio = float(env[valid[0]] / max(env[valid[-1]], 1e-15))

        env_est.decay_rate_s_inv = sigma_env
        env_est.r2 = r2
        env_est.amplitude_ratio = amp_ratio
        env_est.residual_std = res_std
        fit_curve = np.exp(intercept + slope * t)

        if sigma_env <= 0:
            env_est.reasons.append("NON_POSITIVE_DECAY_SLOPE")
        else:
            wd = 2.0 * math.pi * f0
            zeta_env = float(sigma_env / math.sqrt(sigma_env ** 2 + wd ** 2))
            env_est.zeta = zeta_env
            if amp_ratio < MIN_ENVELOPE_RATIO:
                env_est.reasons.append(f"INSUFFICIENT_AMPLITUDE_DROP:{amp_ratio:.2f}<{MIN_ENVELOPE_RATIO}")
            if r2 < MIN_R2:
                env_est.reasons.append(f"LOW_ENVELOPE_R2:{r2:.3f}<{MIN_R2}")
            if res_std > MAX_RESIDUAL_STD:
                env_est.reasons.append(f"ENVELOPE_MODULATION_OR_BEATING:std={res_std:.3f}")
            if not (0.0 < zeta_env < MAX_ZETA):
                env_est.reasons.append(f"ZETA_OUT_OF_RANGE:{zeta_env:.4f}")
            if sigma_env > MAX_FILTER_POLE_RATIO * sigma_filter_min:
                env_est.reasons.append(
                    f"FILTER_POLE_DECAY_INTERACTION:sigma={sigma_env:.2f}>0.45*{sigma_filter_min:.2f}"
                )
            if not env_est.reasons:
                env_est.accepted = True

    # --- METHOD 2: Independent Same-Sign Positive-Peak Log Decrement ---
    dec_est.fit_start_idx = fit_start
    dec_est.fit_stop_idx = fit_stop
    dec_est.floor_value = floor

    seg_slice = filtered[fit_start:fit_stop]
    min_dist = max(1, int(0.75 * spc))
    raw_pks, _ = find_peaks(seg_slice, distance=min_dist, height=4.0 * floor)
    abs_pks = raw_pks + fit_start

    # Sub-sample parabolic refinement and cycle-spacing verification
    ref_times: List[float] = []
    ref_amps: List[float] = []
    kept_pks: List[int] = []
    expected_dt = 1.0 / f0
    for pk in abs_pks:
        t_idx_ref, amp_ref = _parabolic_peak(filtered, int(pk))
        if amp_ref <= 4.0 * floor:
            continue
        t_pk = t_idx_ref / fs
        if ref_times:
            dt_pk = t_pk - ref_times[-1]
            # Verify contiguous 1-cycle spacing (±25%)
            if not (0.75 * expected_dt <= dt_pk <= 1.25 * expected_dt):
                # Stop at first cycle skip so n verified cycles remain contiguous
                break
        ref_times.append(t_pk)
        ref_amps.append(amp_ref)
        kept_pks.append(int(pk))

    dec_est.peak_indices = kept_pks
    n_cycles = len(kept_pks) - 1
    dec_est.cycles = float(max(0, n_cycles))

    if n_cycles < int(MIN_CYCLES):
        dec_est.reasons.append(f"INSUFFICIENT_VERIFIED_PEAK_CYCLES:{n_cycles}<{int(MIN_CYCLES)}")
    else:
        t_arr = np.asarray(ref_times, dtype=float)
        a_arr = np.asarray(ref_amps, dtype=float)
        a0, an = float(a_arr[0]), float(a_arr[-1])
        amp_ratio_pk = a0 / max(an, 1e-15)
        dec_est.amplitude_ratio = amp_ratio_pk

        # Check for severe beating / non-monotonic peak rebound
        rebounds = int(np.sum(a_arr[1:] > 1.25 * a_arr[:-1]))
        log_a = np.log(np.maximum(a_arr, 1e-15))
        slope_pk, intercept_pk = np.polyfit(t_arr, log_a, 1)
        pred_pk = slope_pk * t_arr + intercept_pk
        res_pk = log_a - pred_pk
        denom_pk = float(np.sum((log_a - np.mean(log_a)) ** 2))
        r2_pk = float(1.0 - np.sum(res_pk ** 2) / denom_pk) if denom_pk > 0 else 0.0
        res_std_pk = float(np.std(res_pk))

        # Textbook same-sign peak log decrement: delta = ln(A0 / An) / n
        delta_end = math.log(max(amp_ratio_pk, 1e-15)) / float(n_cycles)
        sigma_pk = float(-slope_pk)
        dec_est.decay_rate_s_inv = sigma_pk
        dec_est.r2 = r2_pk
        dec_est.residual_std = res_std_pk

        if delta_end <= 0 or sigma_pk <= 0:
            dec_est.reasons.append("NON_POSITIVE_PEAK_DECREMENT")
        else:
            zeta_dec = float(delta_end / math.sqrt(4.0 * math.pi ** 2 + delta_end ** 2))
            dec_est.zeta = zeta_dec
            if amp_ratio_pk < MIN_ENVELOPE_RATIO:
                dec_est.reasons.append(f"INSUFFICIENT_PEAK_DROP:{amp_ratio_pk:.2f}<{MIN_ENVELOPE_RATIO}")
            if r2_pk < MIN_R2:
                dec_est.reasons.append(f"LOW_PEAK_FIT_R2:{r2_pk:.3f}<{MIN_R2}")
            if rebounds > 0 or res_std_pk > MAX_RESIDUAL_STD:
                dec_est.reasons.append(f"PEAK_REBOUND_OR_BEATING:rebounds={rebounds},std={res_std_pk:.3f}")
            if not (0.0 < zeta_dec < MAX_ZETA):
                dec_est.reasons.append(f"ZETA_OUT_OF_RANGE:{zeta_dec:.4f}")
            if sigma_pk > MAX_FILTER_POLE_RATIO * sigma_filter_min:
                dec_est.reasons.append(
                    f"FILTER_POLE_DECAY_INTERACTION:sigma={sigma_pk:.2f}>0.45*{sigma_filter_min:.2f}"
                )
            if not dec_est.reasons:
                dec_est.accepted = True

    # --- Cross-Method Agreement Gate ---
    if env_est.accepted and dec_est.accepted and env_est.zeta is not None and dec_est.zeta is not None:
        diff = abs(env_est.zeta - dec_est.zeta)
        tol = max(AGREEMENT_ABS_TOL, AGREEMENT_REL_TOL * max(env_est.zeta, dec_est.zeta))
        if diff <= tol:
            return DampingResult(
                published_zeta_envelope=env_est.zeta,
                published_zeta_decrement=dec_est.zeta,
                combined_accepted=True,
                samples_per_cycle=spc,
                filter_band_hz=(lo, hi),
                filter_min_pole_decay_s_inv=sigma_filter_min,
                envelope_detail=env_est,
                decrement_detail=dec_est,
                reasons=[],
                t_s=t,
                filtered=filtered,
                envelope=env,
                fit_curve=fit_curve,
            )
        top_reasons.append(
            f"DAMPING_METHOD_DISAGREEMENT:env={env_est.zeta:.5f},dec={dec_est.zeta:.5f},diff={diff:.5f}>tol={tol:.5f}"
        )
    else:
        for r in env_est.reasons:
            top_reasons.append(f"ENVELOPE:{r}")
        for r in dec_est.reasons:
            top_reasons.append(f"DECREMENT:{r}")

    return DampingResult(
        published_zeta_envelope=None,
        published_zeta_decrement=None,
        combined_accepted=False,
        samples_per_cycle=spc,
        filter_band_hz=(lo, hi),
        filter_min_pole_decay_s_inv=sigma_filter_min,
        envelope_detail=env_est,
        decrement_detail=dec_est,
        reasons=list(dict.fromkeys(top_reasons)),
        t_s=t,
        filtered=filtered,
        envelope=env,
        fit_curve=fit_curve,
    )
