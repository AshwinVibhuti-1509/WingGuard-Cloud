"""Regular-grid bilinear and bicubic spatial interpolation with strict domain guards (A13)."""
from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
from scipy.interpolate import RectBivariateSpline


def interpolate_regular_grid(
    *,
    x_nodes: Sequence[float],
    y_nodes: Sequence[float],
    z_values: Sequence[Sequence[float]],
    query_x: Sequence[float],
    query_y: Sequence[float],
    method: str = "bilinear",
    provenance: str = "SIMULATED",
) -> Dict[str, Any]:
    """Interpolate a scalar field on a complete regular grid without extrapolation (A13).

    - bilinear requires >= 2 unique sorted nodes per axis
    - bicubic requires >= 4 unique sorted nodes per axis
    - rejects missing/NaN grid nodes and any query outside [min, max] domain
    - preserves distinct known_node_mask vs interpolated_mask
    """
    if method not in ("bilinear", "bicubic"):
        raise ValueError(f"Unsupported interpolation method '{method}'; choose 'bilinear' or 'bicubic'")

    x = np.asarray(x_nodes, dtype=float)
    y = np.asarray(y_nodes, dtype=float)
    z = np.asarray(z_values, dtype=float)
    qx = np.asarray(query_x, dtype=float)
    qy = np.asarray(query_y, dtype=float)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x_nodes and y_nodes must be 1D coordinate arrays")
    if z.shape != (x.size, y.size):
        raise ValueError(f"z_values shape {z.shape} must match (len(x_nodes), len(y_nodes))=({x.size}, {y.size})")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(np.isfinite(z))):
        raise ValueError("Grid coordinates and values must be complete and finite (missing grid points rejected)")
    if not (np.all(np.diff(x) > 0) and np.all(np.diff(y) > 0)):
        raise ValueError("x_nodes and y_nodes must be strictly increasing unique coordinates")

    min_nodes = 4 if method == "bicubic" else 2
    if x.size < min_nodes or y.size < min_nodes:
        raise ValueError(f"{method} interpolation requires at least {min_nodes} unique nodes per axis")

    if not (np.all(np.isfinite(qx)) and np.all(np.isfinite(qy))):
        raise ValueError("Query coordinates must be finite")

    # Reject extrapolation strictly outside grid support
    eps = 1e-12
    if np.any(qx < x[0] - eps) or np.any(qx > x[-1] + eps) or np.any(qy < y[0] - eps) or np.any(qy > y[-1] + eps):
        raise ValueError("Extrapolation outside measured/grid domain is prohibited")

    qx_clamped = np.clip(qx, x[0], x[-1])
    qy_clamped = np.clip(qy, y[0], y[-1])

    k = 1 if method == "bilinear" else 3
    spline = RectBivariateSpline(x, y, z, kx=k, ky=k)
    q_field = spline(qx_clamped, qy_clamped, grid=True)

    # Distinct known-node mask vs interpolated mask
    known_x = np.array([bool(np.any(np.isclose(val, x, atol=1e-12, rtol=0.0))) for val in qx_clamped])
    known_y = np.array([bool(np.any(np.isclose(val, y, atol=1e-12, rtol=0.0))) for val in qy_clamped])
    known_mask = np.outer(known_x, known_y)
    interpolated_mask = ~known_mask

    return {
        "provenance": provenance,
        "method": method,
        "query_x": qx_clamped.tolist(),
        "query_y": qy_clamped.tolist(),
        "field": q_field.tolist(),
        "known_node_mask": known_mask.tolist(),
        "interpolated_mask": interpolated_mask.tolist(),
    }
