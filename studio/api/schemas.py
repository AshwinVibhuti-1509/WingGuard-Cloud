"""Pydantic 2 request and response contracts for WingGuard Studio /api/v1 (WG-D019, WG-D022, WG-D024)."""
from __future__ import annotations

import re
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def validate_safe_id(value: str, field_name: str = "identifier") -> str:
    """Strictly validate path-safe identifiers and reject Windows reserved device names (WG-D022)."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty string")
    if "\x00" in value or "/" in value or "\\" in value or ".." in value:
        raise ValueError(f"{field_name} contains disallowed path traversal or separator characters: {value!r}")
    if value != value.strip() or value.endswith("."):
        raise ValueError(f"{field_name} must not have leading/trailing whitespace or a trailing dot: {value!r}")
    if not SAFE_ID_RE.fullmatch(value):
        raise ValueError(
            f"{field_name} must start with an alphanumeric character and use only [A-Za-z0-9._-] (max 64 chars): {value!r}"
        )
    stem = value.split(".", 1)[0].upper()
    if value.upper() in WINDOWS_RESERVED_NAMES or stem in WINDOWS_RESERVED_NAMES:
        raise ValueError(f"{field_name} uses a Windows reserved device name: {value!r}")
    return value


class SetupCreate(BaseModel):
    setup_id: str = Field(..., min_length=1, max_length=64)
    setup_revision: str = Field("rev-1", min_length=1, max_length=32)
    specimen_id: str = Field("WingGuard_W01_PLA", min_length=1, max_length=64)
    material: str = Field("PLA (nominal design)", min_length=1, max_length=64)
    free_length_mm: float = Field(170.0, gt=0)
    overall_span_mm: float = Field(200.0, gt=0)
    chord_mm: float = Field(90.0, gt=0)
    fixture_root_mm: float = Field(30.0, ge=0)
    sensor_model: str = Field("ADXL345 (WG3-1.0, ±16g FULL_RES, 400 Hz)", min_length=1)
    sensor_axis: str = Field("az_counts", min_length=1)
    sensor_position_mm: Optional[List[float]] = None
    operator: str = Field(..., min_length=1, max_length=40)
    notes: Optional[str] = None

    @field_validator("setup_id")
    @classmethod
    def _val_setup_id(cls, v: str) -> str:
        return validate_safe_id(v, "setup_id")

    @field_validator("setup_revision")
    @classmethod
    def _val_setup_rev(cls, v: str) -> str:
        return validate_safe_id(v, "setup_revision")

    @field_validator("specimen_id")
    @classmethod
    def _val_specimen_id(cls, v: str) -> str:
        return validate_safe_id(v, "specimen_id")


class ConditionCreate(BaseModel):
    condition_id: str = Field(..., min_length=1, max_length=40)
    role: Literal["reference", "modified"]
    description: str = Field(..., min_length=1, max_length=240)
    added_mass_g: Optional[float] = Field(None, ge=0)
    added_mass_position_mm: Optional[List[float]] = None
    operator: str = Field(..., min_length=1, max_length=40)

    @field_validator("condition_id")
    @classmethod
    def _val_condition_id(cls, v: str) -> str:
        return validate_safe_id(v, "condition_id")


class SensorMarkerCreate(BaseModel):
    marker_id: str = Field(..., min_length=1, max_length=40)
    x_mm: float = Field(..., ge=0.0, le=95.0)
    y_mm: float = Field(..., ge=0.0, le=205.0)
    z_mm: float = Field(..., ge=-5.0, le=25.0)
    axis: str = Field("Z_up", min_length=1, max_length=24)
    marker_kind: Literal["registered_sensor", "planned_grid", "measured_point"] = "registered_sensor"
    setup_id: Optional[str] = Field(None, max_length=64)
    trial_id: Optional[str] = Field(None, max_length=80)
    notes: Optional[str] = Field(None, max_length=200)

    @field_validator("marker_id")
    @classmethod
    def _val_marker_id(cls, v: str) -> str:
        return validate_safe_id(v, "marker_id")


class ExternalExcitationPayload(BaseModel):
    event_time_s: float = Field(..., ge=0.0)
    channel_kind: Literal["external_timestamp_only", "uncalibrated_piezo_event", "calibrated_force_external"] = "external_timestamp_only"
    clock_synced: bool = False
    calibrated_force: bool = False
    notes: Optional[str] = Field(None, max_length=240)


class SessionStartRequest(BaseModel):
    port: str = Field(..., min_length=1, max_length=64)
    setup_id: str = Field(..., min_length=1, max_length=64)
    setup_revision: str = Field("rev-1", min_length=1, max_length=32)
    condition_id: str = Field("healthy", min_length=1, max_length=40)
    operator: str = Field(..., min_length=1, max_length=40)
    kind: Literal["stationary", "tap"] = "tap"
    seconds: int = Field(8, ge=3, le=15)
    mode_label: Optional[str] = Field(None, max_length=40)
    stationary_trial_id: Optional[str] = Field(None, max_length=80)
    request_id: str = Field(..., min_length=4, max_length=80)

    @field_validator("setup_id")
    @classmethod
    def _val_setup_id(cls, v: str) -> str:
        return validate_safe_id(v, "setup_id")

    @field_validator("setup_revision")
    @classmethod
    def _val_setup_rev(cls, v: str) -> str:
        return validate_safe_id(v, "setup_revision")

    @field_validator("condition_id")
    @classmethod
    def _val_condition_id(cls, v: str) -> str:
        return validate_safe_id(v, "condition_id")


class AnalysisRequest(BaseModel):
    axis: str = Field("accel_counts", min_length=1, max_length=32)
    scale_mode: Literal["auto", "counts", "mps2_adxl345"] = "auto"
    fmax_hz: float = Field(150.0, gt=0, le=50000.0)
    manual_event_s: Optional[float] = Field(None, ge=0.0)
    stationary_trial_id: Optional[str] = None


class ComparisonRequest(BaseModel):
    baseline_analysis_ids: List[str] = Field(..., min_length=1)
    modified_analysis_ids: List[str] = Field(..., min_length=1)
    stationary_trial_id: str = Field(..., min_length=1)
    baseline_condition: str = Field("healthy", min_length=1, max_length=40)
    modified_condition: str = Field("modified", min_length=1, max_length=40)
    mode_label: str = Field(..., min_length=1, max_length=40)
    peak_identity_reviewed: bool = Field(False)
    threshold_pct: float = Field(2.0, gt=0.0, le=50.0)
    threshold_sigma: float = Field(2.0, gt=0.0, le=10.0)

    @field_validator("baseline_condition")
    @classmethod
    def _val_base_cond(cls, v: str) -> str:
        return validate_safe_id(v, "baseline_condition")

    @field_validator("modified_condition")
    @classmethod
    def _val_mod_cond(cls, v: str) -> str:
        return validate_safe_id(v, "modified_condition")


class ReportRequest(BaseModel):
    analysis_ids: List[str] = Field(..., min_length=1)
    comparison_id: Optional[str] = None
    title: str = Field("WingGuard Structural Intelligence Studio — Scientific Analysis Report", min_length=1, max_length=160)


class SDOFRequest(BaseModel):
    m_kg: float = Field(0.092, gt=0)
    k_n_per_m: float = Field(712.0, gt=0)
    c_ns_per_m: float = Field(0.32, ge=0)
    x0_m: float = Field(0.01)
    v0_m_per_s: float = Field(0.0)
    duration_s: float = Field(3.0, gt=0, le=20.0)
    fs_hz: float = Field(400.0, gt=10.0, le=5000.0)


class ModesRequest(BaseModel):
    model_type: Literal["bending", "torsion"] = "bending"
    mode_index: int = Field(1, ge=1, le=3)
    free_length_m: float = Field(0.17, gt=0)
    ei_nm2: Optional[float] = Field(None, gt=0)
    mu_kg_per_m: Optional[float] = Field(None, gt=0)
    gj_nm2: Optional[float] = Field(None, gt=0)
    ip_kg_m: Optional[float] = Field(None, gt=0)
    n_points: int = Field(81, ge=5, le=401)


class SpatialRequest(BaseModel):
    x_nodes: List[float]
    y_nodes: List[float]
    z_values: List[List[float]]
    query_x: List[float]
    query_y: List[float]
    method: Literal["bilinear", "bicubic"] = "bilinear"
    provenance: str = Field("SIMULATED", min_length=1)


class ModalVectorPayload(BaseModel):
    values_real: List[float]
    values_imag: Optional[List[float]] = None
    dof_ids: List[str]
    axis_convention: str = Field("Z_up", min_length=1)
    source_type: Literal["simulated", "theoretical", "experimental_verified"] = "simulated"
    phase_referenced: bool = True
    normalization: str = Field("unit_max", min_length=1)


class MACRequest(BaseModel):
    vector_a: ModalVectorPayload
    vector_b: ModalVectorPayload
    allow_cross_source: bool = False


class FRFPrereqRequest(BaseModel):
    force_calibrated: bool = False
    clock_synced: bool = False
    spatial_reference_id: Optional[str] = None
    dof_complete: bool = False
    n_averages: int = Field(1, ge=0)
    # Optional theoretical SDOF FRF overlay parameters
    m_kg: float = Field(0.092, gt=0)
    k_n_per_m: float = Field(712.0, gt=0)
    c_ns_per_m: float = Field(0.32, ge=0)
    fmax_hz: float = Field(80.0, gt=1.0, le=500.0)
