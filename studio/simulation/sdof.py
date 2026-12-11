"""Analytical SDOF free-vibration simulator (A11). Strictly labelled SIMULATED."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np


def simulate_sdof(
    *,
    m_kg: float,
    k_n_per_m: float,
    c_ns_per_m: float,
    x0_m: float = 0.01,
    v0_m_per_s: float = 0.0,
    duration_s: float = 4.0,
    fs_hz: float = 400.0,
) -> Dict[str, Any]:
    """Compute exact analytical SDOF response and modal parameters (A11)."""
    for name, val in [("m_kg", m_kg), ("k_n_per_m", k_n_per_m), ("c_ns_per_m", c_ns_per_m)]:
        if not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"{name} must be a finite number")
    if m_kg <= 0:
        raise ValueError("m_kg must be strictly positive")
    if k_n_per_m <= 0:
        raise ValueError("k_n_per_m must be strictly positive")
    if c_ns_per_m < 0:
        raise ValueError("c_ns_per_m must be non-negative")
    if duration_s <= 0 or fs_hz <= 0:
        raise ValueError("duration_s and fs_hz must be strictly positive")

    omega_n = math.sqrt(k_n_per_m / m_kg)
    zeta = c_ns_per_m / (2.0 * math.sqrt(k_n_per_m * m_kg))
    fn_hz = omega_n / (2.0 * math.pi)

    n_samples = max(2, int(round(duration_s * fs_hz)))
    t = np.arange(n_samples, dtype=float) / fs_hz

    fd_hz: Optional[float]
    regime: str
    reason: Optional[str] = None

    if abs(zeta - 1.0) <= 1e-12:
        regime = "critically_damped"
        fd_hz = None
        reason = "Critically damped (zeta = 1); no oscillatory damped frequency"
        x = (x0_m + (v0_m_per_s + omega_n * x0_m) * t) * np.exp(-omega_n * t)
    elif zeta < 1.0:
        regime = "undamped" if zeta == 0.0 else "underdamped"
        omega_d = omega_n * math.sqrt(1.0 - zeta ** 2)
        fd_hz = fn_hz * math.sqrt(1.0 - zeta ** 2)
        a_coef = x0_m
        b_coef = (v0_m_per_s + zeta * omega_n * x0_m) / omega_d
        x = np.exp(-zeta * omega_n * t) * (a_coef * np.cos(omega_d * t) + b_coef * np.sin(omega_d * t))
    else:
        regime = "overdamped"
        fd_hz = None
        reason = f"Overdamped (zeta = {zeta:.4f} > 1); no oscillatory damped frequency"
        root = math.sqrt(zeta ** 2 - 1.0)
        r1 = -omega_n * (zeta - root)
        r2 = -omega_n * (zeta + root)
        c1 = (v0_m_per_s - r2 * x0_m) / (r1 - r2)
        c2 = x0_m - c1
        x = c1 * np.exp(r1 * t) + c2 * np.exp(r2 * t)

    return {
        "provenance": "SIMULATED",
        "origin": "simulated",
        "regime": regime,
        "parameters": {
            "m_kg": float(m_kg),
            "k_n_per_m": float(k_n_per_m),
            "c_ns_per_m": float(c_ns_per_m),
            "x0_m": float(x0_m),
            "v0_m_per_s": float(v0_m_per_s),
            "duration_s": float(duration_s),
            "fs_hz": float(fs_hz),
        },
        "omega_n_rad_s": omega_n,
        "zeta": zeta,
        "fn_hz": fn_hz,
        "fd_hz": fd_hz,
        "reason": reason,
        "units": {"time": "s", "displacement": "m", "frequency": "Hz"},
        "time_s": t.tolist(),
        "displacement_m": x.tolist(),
    }
