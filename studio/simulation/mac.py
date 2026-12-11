"""Complex-capable Modal Assurance Criterion (MAC) with strict DOF/provenance guards (D07, A13)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence

import numpy as np


@dataclass
class ModalVector:
    values: Sequence[complex]
    dof_ids: Sequence[str]
    axis_convention: str
    source_type: str  # "simulated" | "theoretical" | "experimental_verified"
    phase_referenced: bool = True
    normalization: str = "unit_max"


def compute_mac(vec_a: ModalVector, vec_b: ModalVector, *, allow_cross_source: bool = False) -> Dict[str, Any]:
    """Compute MAC = |phi^H psi|^2 / ((phi^H phi)(psi^H psi)) with strict compatibility validation (D07, A13)."""
    if len(vec_a.values) != len(vec_a.dof_ids) or len(vec_b.values) != len(vec_b.dof_ids):
        raise ValueError("Vector values and dof_ids must have identical length")
    if len(vec_a.values) == 0:
        raise ValueError("Modal vectors cannot be empty")
    if list(vec_a.dof_ids) != list(vec_b.dof_ids):
        raise ValueError("Mismatched DOF point IDs; align coordinates by point-ID join before MAC")
    if vec_a.axis_convention != vec_b.axis_convention:
        raise ValueError(
            f"Mismatched axis conventions: '{vec_a.axis_convention}' vs '{vec_b.axis_convention}'"
        )
    if vec_a.normalization != vec_b.normalization:
        raise ValueError(
            f"Mismatched normalization conventions: '{vec_a.normalization}' vs '{vec_b.normalization}'"
        )
    if not (vec_a.phase_referenced and vec_b.phase_referenced):
        raise ValueError("Unreferenced phase vectors cannot be used for MAC")
    if not allow_cross_source and vec_a.source_type != vec_b.source_type:
        raise ValueError(
            f"Mismatched source types: '{vec_a.source_type}' vs '{vec_b.source_type}'"
        )

    phi = np.asarray(vec_a.values, dtype=np.complex128)
    psi = np.asarray(vec_b.values, dtype=np.complex128)
    if not (np.all(np.isfinite(phi.real)) and np.all(np.isfinite(phi.imag))):
        raise ValueError("Vector A contains non-finite values")
    if not (np.all(np.isfinite(psi.real)) and np.all(np.isfinite(psi.imag))):
        raise ValueError("Vector B contains non-finite values")

    norm_a = float(np.vdot(phi, phi).real)
    norm_b = float(np.vdot(psi, psi).real)
    if norm_a <= 0.0 or norm_b <= 0.0:
        raise ValueError("MAC is undefined for zero-norm modal vectors")

    inner = np.vdot(phi, psi)
    mac_val = float((abs(inner) ** 2) / (norm_a * norm_b))
    mac_val = max(0.0, min(1.0, mac_val))

    return {
        "mac": mac_val,
        "dof_count": len(vec_a.dof_ids),
        "axis_convention": vec_a.axis_convention,
        "source_types": [vec_a.source_type, vec_b.source_type],
        "units": "dimensionless",
    }
