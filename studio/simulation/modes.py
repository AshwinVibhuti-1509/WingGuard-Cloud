"""Theoretical uniform cantilever bending and torsion modes (A12). Strictly THEORETICAL."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

import numpy as np

# Clamped-free Euler-Bernoulli dimensionless roots beta_n = beta * L
BENDING_BETA = {
    1: 1.875104068711961,
    2: 4.694091132974174,
    3: 7.854757438237613,
}


def compute_cantilever_bending_mode(
    *,
    mode_index: int,
    free_length_m: float,
    ei_nm2: Optional[float] = None,
    mu_kg_per_m: Optional[float] = None,
    x_coords_m: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Uniform clamped-free Euler-Bernoulli bending mode (A12)."""
    if mode_index not in BENDING_BETA:
        raise ValueError(f"mode_index must be one of {sorted(BENDING_BETA)}, got {mode_index}")
    if not (math.isfinite(free_length_m) and free_length_m > 0):
        raise ValueError("free_length_m must be strictly positive")

    beta_l = BENDING_BETA[mode_index]
    beta = beta_l / free_length_m

    if x_coords_m is None:
        x = np.linspace(0.0, free_length_m, 101)
    else:
        x = np.asarray(x_coords_m, dtype=float)
        if np.any(x < -1e-12) or np.any(x > free_length_m + 1e-12):
            raise ValueError("Evaluation coordinates must lie within [0, free_length_m]")

    sigma_n = (math.cosh(beta_l) + math.cos(beta_l)) / (math.sinh(beta_l) + math.sin(beta_l))
    bx = beta * x
    shape = (np.cosh(bx) - np.cos(bx)) - sigma_n * (np.sinh(bx) - np.sin(bx))
    max_abs = float(np.max(np.abs(shape)))
    if max_abs > 0:
        shape = shape / max_abs

    freq_hz: Optional[float] = None
    reason: Optional[str] = None
    if ei_nm2 is not None and mu_kg_per_m is not None:
        if ei_nm2 <= 0 or mu_kg_per_m <= 0:
            raise ValueError("ei_nm2 and mu_kg_per_m must be strictly positive when provided")
        freq_hz = (beta_l ** 2 / (2.0 * math.pi * free_length_m ** 2)) * math.sqrt(ei_nm2 / mu_kg_per_m)
    else:
        reason = "SHAPE_ONLY: stiffness EI or mass per length mu not supplied; absolute frequency unavailable"

    return {
        "provenance": "THEORETICAL",
        "origin": "theoretical",
        "model": "uniform_euler_bernoulli_clamped_free_bending",
        "boundary_conditions": "clamped at x=0 (w=0, dw/dx=0); free at x=L (M=0, V=0)",
        "mode_index": mode_index,
        "beta_l": beta_l,
        "free_length_m": float(free_length_m),
        "frequency_hz": freq_hz,
        "reason": reason,
        "units": {"x": "m", "displacement": "normalized_dimensionless", "frequency": "Hz"},
        "x_m": x.tolist(),
        "normalized_shape": shape.tolist(),
    }


def compute_cantilever_torsion_mode(
    *,
    mode_index: int,
    free_length_m: float,
    gj_nm2: Optional[float] = None,
    ip_kg_m: Optional[float] = None,
    x_coords_m: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Uniform clamped-free Saint-Venant torsion mode (A12)."""
    if not isinstance(mode_index, int) or mode_index < 1 or mode_index > 5:
        raise ValueError("mode_index must be an integer between 1 and 5")
    if not (math.isfinite(free_length_m) and free_length_m > 0):
        raise ValueError("free_length_m must be strictly positive")

    if x_coords_m is None:
        x = np.linspace(0.0, free_length_m, 101)
    else:
        x = np.asarray(x_coords_m, dtype=float)
        if np.any(x < -1e-12) or np.any(x > free_length_m + 1e-12):
            raise ValueError("Evaluation coordinates must lie within [0, free_length_m]")

    lam = (2 * mode_index - 1) * math.pi / 2.0
    theta = np.sin(lam * x / free_length_m)
    max_abs = float(np.max(np.abs(theta)))
    if max_abs > 0:
        theta = theta / max_abs

    freq_hz: Optional[float] = None
    reason: Optional[str] = None
    if gj_nm2 is not None and ip_kg_m is not None:
        if gj_nm2 <= 0 or ip_kg_m <= 0:
            raise ValueError("gj_nm2 and ip_kg_m must be strictly positive when provided")
        freq_hz = ((2 * mode_index - 1) / (4.0 * free_length_m)) * math.sqrt(gj_nm2 / ip_kg_m)
    else:
        reason = "SHAPE_ONLY: torsional stiffness GJ or polar inertia per length Ip not supplied; absolute frequency unavailable"

    return {
        "provenance": "THEORETICAL",
        "origin": "theoretical",
        "model": "uniform_clamped_free_torsion",
        "boundary_conditions": "clamped at x=0 (theta=0); free at x=L (dtheta/dx=0)",
        "mode_index": mode_index,
        "free_length_m": float(free_length_m),
        "frequency_hz": freq_hz,
        "reason": reason,
        "units": {"x": "m", "twist": "normalized_dimensionless", "frequency": "Hz"},
        "x_m": x.tolist(),
        "normalized_twist": theta.tolist(),
    }
