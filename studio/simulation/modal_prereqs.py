"""Conditional modal FRF (H1) and coherence with strict prerequisite gates (A15)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.signal import csd, welch


@dataclass
class ModalPrerequisites:
    force_calibrated: bool
    clock_synced: bool
    spatial_reference_id: Optional[str]
    dof_complete: bool
    n_averages: int


def check_modal_prerequisites(prereqs: ModalPrerequisites) -> List[str]:
    reasons: List[str] = []
    if not prereqs.force_calibrated:
        reasons.append("MISSING_CALIBRATED_FORCE")
    if not prereqs.clock_synced:
        reasons.append("MISSING_CLOCK_SYNCHRONIZATION")
    if not prereqs.spatial_reference_id or not str(prereqs.spatial_reference_id).strip():
        reasons.append("MISSING_SPATIAL_REFERENCE")
    if not prereqs.dof_complete:
        reasons.append("INCOMPLETE_DOF_SET")
    if prereqs.n_averages < 2:
        reasons.append("SINGLE_AVERAGE_SPURIOUS_COHERENCE_BLOCKED")
    return reasons


def compute_h1_frf(
    *,
    force_trials_n: Sequence[np.ndarray],
    accel_trials_mps2: Sequence[np.ndarray],
    fs_hz: float,
    prereqs: ModalPrerequisites,
    min_input_power: float = 1e-12,
) -> Dict[str, Any]:
    """Compute H1 = S_FA / S_FF (where S_FA = E[conj(F) A]) and coherence ONLY if prerequisites pass (A15)."""
    reasons = check_modal_prerequisites(prereqs)
    if len(force_trials_n) != len(accel_trials_mps2):
        reasons.append("TRIAL_COUNT_MISMATCH")
    if len(force_trials_n) < 2:
        reasons.append("INSUFFICIENT_INDEPENDENT_AVERAGES")

    if reasons:
        return {
            "available": False,
            "reasons": list(dict.fromkeys(reasons)),
            "freqs_hz": None,
            "h1_real": None,
            "h1_imag": None,
            "coherence": None,
        }

    n_trials = len(force_trials_n)
    n_pts = min(len(x) for x in force_trials_n)
    n_pts = min(n_pts, min(len(y) for y in accel_trials_mps2))
    if n_pts < 16:
        return {
            "available": False,
            "reasons": ["INSUFFICIENT_SAMPLES_FOR_FRF"],
            "freqs_hz": None,
            "h1_real": None,
            "h1_imag": None,
            "coherence": None,
        }

    s_ff_acc = None
    s_aa_acc = None
    s_fa_acc = None
    freqs = None
    for f_sig, a_sig in zip(force_trials_n, accel_trials_mps2):
        fx = np.asarray(f_sig[:n_pts], dtype=float)
        ax = np.asarray(a_sig[:n_pts], dtype=float)
        freqs, s_ff = welch(fx, fs=fs_hz, window="hann", nperseg=n_pts, noverlap=0, detrend="constant")
        _, s_aa = welch(ax, fs=fs_hz, window="hann", nperseg=n_pts, noverlap=0, detrend="constant")
        # scipy.signal.csd(x, y) computes E[conj(X) * Y] -> csd(F, A) = S_FA = E[conj(F) * A]
        _, s_fa = csd(fx, ax, fs=fs_hz, window="hann", nperseg=n_pts, noverlap=0, detrend="constant")
        s_ff_acc = s_ff if s_ff_acc is None else s_ff_acc + s_ff
        s_aa_acc = s_aa if s_aa_acc is None else s_aa_acc + s_aa
        s_fa_acc = s_fa if s_fa_acc is None else s_fa_acc + s_fa

    s_ff_mean = s_ff_acc / n_trials
    s_aa_mean = s_aa_acc / n_trials
    s_fa_mean = s_fa_acc / n_trials

    if float(np.max(s_ff_mean)) < min_input_power:
        return {
            "available": False,
            "reasons": ["INADEQUATE_INPUT_FORCE_POWER"],
            "freqs_hz": None,
            "h1_real": None,
            "h1_imag": None,
            "coherence": None,
        }

    safe_ff = np.maximum(s_ff_mean, min_input_power)
    safe_aa = np.maximum(s_aa_mean, min_input_power)
    h1 = s_fa_mean / safe_ff
    coh = np.clip((np.abs(s_fa_mean) ** 2) / (safe_ff * safe_aa), 0.0, 1.0)

    return {
        "available": True,
        "reasons": [],
        "n_averages": n_trials,
        "units": {"frequency": "Hz", "h1": "(m/s2)/N", "coherence": "dimensionless"},
        "freqs_hz": freqs.tolist(),
        "h1_real": h1.real.tolist(),
        "h1_imag": h1.imag.tolist(),
        "coherence": coh.tolist(),
    }
