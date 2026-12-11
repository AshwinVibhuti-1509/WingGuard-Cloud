"""FastAPI local loopback service (/api/v1) for WingGuard Structural Intelligence Studio.

Closes WG-D019 (Pydantic 2 compatibility), WG-D021 (persistent analyses/library),
WG-D022 (strict path security), and WG-D024 (evidence-backed experimental FRF & MAC qualification).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from studio import SCHEMA_VERSION, SOFTWARE_LABEL, __version__
from studio.acquisition.session import ConflictError
from studio.analysis.comparison import compare_condition_groups
from studio.analysis.io import inspect_sidecar, prepare_signal, read_csv_strict
from studio.api.schemas import (
    AnalysisRequest,
    ComparisonRequest,
    ConditionCreate,
    ExternalExcitationPayload,
    FRFPrereqRequest,
    MACRequest,
    ModesRequest,
    ReportRequest,
    SDOFRequest,
    SensorMarkerCreate,
    SessionStartRequest,
    SetupCreate,
    SpatialRequest,
)
from studio.contracts import EXCITATION_CHANNEL_CONTRACT, validate_external_excitation_event
from studio.api.state import StudioState, ensure_within_root, sanitize_filename
from studio.reports.publisher import publish_report_bundle
from studio.simulation.mac import ModalVector, compute_mac
from studio.simulation.modal_prereqs import ModalPrerequisites, check_modal_prerequisites
from studio.simulation.modes import compute_cantilever_bending_mode, compute_cantilever_torsion_mode
from studio.simulation.sdof import simulate_sdof
from studio.simulation.spatial import interpolate_regular_grid

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety limit


def _dump(model: Any) -> Dict[str, Any]:
    """Pydantic 2 native model serialization."""
    return model.model_dump()


def _err(
    status_code: int,
    code: str,
    message: str,
    *,
    field: Optional[str] = None,
    reasons: Optional[List[str]] = None,
) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={
            "code": code,
            "message": message,
            "field": field,
            "reasons": reasons or [],
            "retryable": status_code in (409, 503),
            "session_id": None,
        },
    )



def _compute_welch_confidence(cmp_res: Any) -> Dict[str, Any]:
    bg = cmp_res.baseline_group
    mg = cmp_res.modified_group
    if (
        not cmp_res.eligible
        or bg.eligible_count < 3
        or mg.eligible_count < 3
        or bg.sample_sd_hz is None
        or mg.sample_sd_hz is None
        or cmp_res.signed_diff_hz is None
    ):
        return {
            "available": False,
            "status": "INSUFFICIENT_EVIDENCE",
            "reason": "Requires eligible comparison with >= 3 independent trials per group for 95% confidence interval.",
        }
    v1 = (bg.sample_sd_hz ** 2) / bg.eligible_count
    v2 = (mg.sample_sd_hz ** 2) / mg.eligible_count
    se = math.sqrt(max(v1 + v2, 0.0))
    if se <= 0.0:
        return {
            "available": False,
            "status": "DEGENERATE_ZERO_VARIANCE",
            "standard_error_hz": 0.0,
            "ci95_low_hz": None,
            "ci95_high_hz": None,
            "t_statistic": None,
            "p_value_two_sided": None,
            "df_welch": float(bg.eligible_count + mg.eligible_count - 2),
            "note": "Observed sample SD is zero; Welch 95% t-interval is statistically degenerate (verify independent repeat taps and spectral resolution).",
        }
    from scipy.stats import t as student_t
    df = ((v1 + v2) ** 2) / ((v1 ** 2) / (bg.eligible_count - 1) + (v2 ** 2) / (mg.eligible_count - 1))
    t_crit = float(student_t.ppf(0.975, df))
    t_stat = float(cmp_res.signed_diff_hz / se)
    p_val = float(2.0 * (1.0 - student_t.cdf(abs(t_stat), df)))
    return {
        "available": True,
        "status": "COMPUTED_WELCH_95_CI",
        "standard_error_hz": round(se, 6),
        "df_welch": round(df, 3),
        "t_statistic": round(t_stat, 4),
        "p_value_two_sided": round(p_val, 6),
        "ci95_low_hz": round(cmp_res.signed_diff_hz - t_crit * se, 6),
        "ci95_high_hz": round(cmp_res.signed_diff_hz + t_crit * se, 6),
        "note": "Statistical shift indicator only; does not establish structural damage or flightworthiness.",
    }


def _compute_response_indicator(cmp_res: Any, *, threshold_pct: float, threshold_sigma: float) -> Dict[str, Any]:
    if not cmp_res.eligible or cmp_res.percent_shift is None or cmp_res.signed_diff_hz is None:
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "exceeded": False,
            "threshold_pct": threshold_pct,
            "threshold_sigma": threshold_sigma,
            "summary": "Insufficient qualified experimental evidence to evaluate response change.",
        }
    abs_pct = abs(cmp_res.percent_shift)
    base_sd = cmp_res.baseline_group.sample_sd_hz or 0.0
    sigma_ratio = (abs(cmp_res.signed_diff_hz) / base_sd) if base_sd > 0 else None
    exceeded_pct = abs_pct >= threshold_pct
    exceeded_sigma = (sigma_ratio is not None) and (sigma_ratio >= threshold_sigma)
    triggered = exceeded_pct or exceeded_sigma
    return {
        "status": "MEASURED_SHIFT_EXCEEDS_THRESHOLD" if triggered else "WITHIN_CONFIGURED_BAND",
        "exceeded": triggered,
        "abs_percent_shift": round(abs_pct, 4),
        "sigma_ratio": round(sigma_ratio, 3) if sigma_ratio is not None else None,
        "threshold_pct": threshold_pct,
        "threshold_sigma": threshold_sigma,
        "summary": (
            f"Observed frequency shift ({cmp_res.percent_shift:+.2f}%) exceeds configured monitoring threshold; "
            "indicates dynamic response change under the tested condition only (not crack/damage certification)."
            if triggered
            else f"Observed frequency shift ({cmp_res.percent_shift:+.2f}%) is within configured monitoring thresholds."
        ),
    }


def create_app(
    *,
    data_dir: Optional[Path] = None,
    geometry_dir: Optional[Path] = None,
    historical_dir: Optional[Path] = None,
    ui_dist_dir: Optional[Path] = None,
) -> FastAPI:
    repo_root = Path(__file__).resolve().parent.parent.parent
    resolved_data = Path(data_dir or os.environ.get("WINGGUARD_DATA_DIR") or (repo_root / "data_store"))
    resolved_geom = Path(geometry_dir or (repo_root / "geometry"))
    resolved_hist = Path(historical_dir or (repo_root / "historical_data"))
    resolved_ui = Path(ui_dist_dir or (repo_root / "ui" / "dist"))

    state = StudioState(data_dir=resolved_data, geometry_dir=resolved_geom, historical_dir=resolved_hist)

    app = FastAPI(
        title="WingGuard Structural Intelligence Studio API",
        version=__version__,
        docs_url="/api/v1/docs",
        openapi_url="/api/v1/openapi.json",
    )
    app.state.studio = state

    # Localhost CORS for Vite dev server on 127.0.0.1 / localhost only
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:8000",
            "http://localhost:8000",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/api/v1/health")
    def get_health() -> Dict[str, Any]:
        try:
            import serial  # noqa: F401
            pyserial_ok = True
        except ImportError:
            pyserial_ok = False
        stl_ok = (state.geometry_dir / "WingGuard_W01_PLA_review_mm.stl").exists()
        hist_ok = (state.historical_dir / "baseline_02.csv").exists()
        return {
            "status": "ok",
            "software": SOFTWARE_LABEL,
            "version": __version__,
            "schema_version": SCHEMA_VERSION,
            "data_dir_writable": os.access(state.data_dir, os.W_OK),
            "components": {
                "pyserial": pyserial_ok,
                "wing_stl_geometry": stl_ok,
                "historical_sample_csv": hist_ok,
                "ui_static_bundle": (resolved_ui / "index.html").exists(),
                "calibrated_force_channel": False,
                "servo_actuation_controls": False,
            },
            "counts": {
                "trials": len(state.trials),
                "analyses": len(state.analyses),
                "qualified_analyses": sum(
                    1 for out in state.analyses.values() if out.analysis_record.get("eligibility") == "qualified"
                ),
                "stationary_qualified": len(
                    {
                        (res.capture_id or tid)
                        for tid, res in state.stationary_screens.items()
                        if getattr(res, "qualified", False)
                    }
                ),
                "comparisons": len(state.comparisons),
                "eligible_comparisons": sum(1 for c in state.comparisons.values() if c.eligible),
                "reports": len(state.reports),
                "interrupted_on_startup": len(state.interrupted_on_startup),
            },
            "active_port": state._active_port,
        }

    @app.get("/api/v1/ports")
    def get_ports() -> Dict[str, Any]:
        ports_list: List[Dict[str, Any]] = []
        pyserial_available = True
        try:
            from serial.tools import list_ports
            for p in list_ports.comports():
                ports_list.append(
                    {
                        "device": p.device,
                        "description": p.description or "",
                        "status": "busy" if state._active_port == p.device else "available",
                    }
                )
        except ImportError:
            pyserial_available = False
        return {
            "pyserial_available": pyserial_available,
            "active_port": state._active_port,
            "ports": ports_list,
            "note": "Port discovery does not claim device connectivity or firmware verification.",
        }

    @app.get("/api/v1/setups")
    def list_setups() -> Dict[str, Any]:
        return {"setups": list(state.setups.values()), "conditions": state.conditions}

    @app.post("/api/v1/setups", status_code=201)
    def create_setup(req: SetupCreate) -> Dict[str, Any]:
        try:
            return state.register_setup(_dump(req))
        except ConflictError as exc:
            raise _err(409, "SETUP_REVISION_CONFLICT", str(exc), field="setup_revision") from exc
        except ValueError as exc:
            raise _err(422, "INVALID_SETUP_ID", str(exc)) from exc

    @app.post("/api/v1/setups/{setup_id}/conditions", status_code=201)
    def create_condition(setup_id: str, req: ConditionCreate) -> Dict[str, Any]:
        try:
            return state.register_condition(setup_id, _dump(req))
        except ConflictError as exc:
            raise _err(409, "CONDITION_CONFLICT", str(exc), field="condition_id") from exc
        except ValueError as exc:
            raise _err(422, "INVALID_CONDITION_ID", str(exc)) from exc

    @app.post("/api/v1/sessions", status_code=202)
    def start_session(req: SessionStartRequest) -> Dict[str, Any]:
        try:
            return state.start_capture_session(_dump(req))
        except ConflictError as exc:
            raise _err(409, "CONFLICT", str(exc)) from exc
        except ValueError as exc:
            raise _err(422, "INVALID_SESSION_REQUEST", str(exc)) from exc

    @app.get("/api/v1/sessions/{session_id}")
    def get_session(session_id: str) -> Dict[str, Any]:
        doc = state.sessions.get(session_id)
        if doc is None:
            raise _err(404, "SESSION_NOT_FOUND", f"Unknown session_id: {session_id}")
        return doc

    @app.post("/api/v1/sessions/{session_id}/cancel", status_code=202)
    def cancel_session(session_id: str) -> Dict[str, Any]:
        try:
            return state.cancel_session(session_id)
        except KeyError as exc:
            raise _err(404, "SESSION_NOT_FOUND", str(exc)) from exc

    @app.post("/api/v1/imports")
    async def import_csv(
        file: UploadFile = File(...),
        origin: str = Form("unknown"),
        sidecar_json: Optional[UploadFile] = File(None),
        serial_txt: Optional[UploadFile] = File(None),
        manifest_json: Optional[UploadFile] = File(None),
    ) -> JSONResponse:
        # Never allow client form to forge team_measured without verified bundle
        if origin not in ("unknown", "historical", "published", "simulated", "theoretical", "team_measured"):
            raise _err(422, "INVALID_ORIGIN", f"Unsupported origin '{origin}'")
        try:
            safe_name = sanitize_filename(file.filename or "")
        except ValueError as exc:
            raise _err(422, "INVALID_FILENAME", str(exc), field="file") from exc
        if not safe_name.lower().endswith(".csv"):
            raise _err(422, "INVALID_EXTENSION", "Uploaded recording must be a .csv file", field="file")

        raw_bytes = await file.read()
        if len(raw_bytes) == 0:
            raise _err(422, "EMPTY_FILE", "Uploaded CSV is empty", field="file")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise _err(413, "FILE_TOO_LARGE", f"File exceeds {MAX_UPLOAD_BYTES} byte limit", field="file")

        digest = hashlib.sha256(raw_bytes).hexdigest()
        dest_dir = ensure_within_root(state.store.imports_dir, state.store.imports_dir / digest)
        dedup = (dest_dir / "import_record.json").exists()
        dest_dir.mkdir(parents=True, exist_ok=True)
        raw_dest = ensure_within_root(dest_dir, dest_dir / safe_name)
        if not raw_dest.exists():
            raw_dest.write_bytes(raw_bytes)

        # Save optional companion evidence files alongside raw CSV (strictly same stem)
        for up, ext in ((sidecar_json, ".json"), (serial_txt, ".serial.txt"), (manifest_json, ".manifest.json")):
            if up is not None:
                comp_bytes = await up.read()
                if comp_bytes and len(comp_bytes) <= MAX_UPLOAD_BYTES:
                    comp_dest = ensure_within_root(dest_dir, raw_dest.with_suffix(ext))
                    if not comp_dest.exists():
                        comp_dest.write_bytes(comp_bytes)

        # Write import record marker (preserving non-measured origin hint for restart persistence)
        persisted_origin = "unknown" if origin == "team_measured" else origin
        rec_file = dest_dir / "import_record.json"
        if not rec_file.exists():
            rec_file.write_text(
                json.dumps(
                    {
                        "raw_sha256": digest,
                        "original_name": safe_name,
                        "origin": persisted_origin,
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )

        try:
            entry = state.register_csv_trial(
                raw_dest,
                origin_hint=None if origin == "team_measured" else origin,
                route_hint="import",
                deduplicated=dedup,
            )
        except ValueError as exc:
            raise _err(422, "CSV_PARSE_ERROR", str(exc), field="file") from exc

        return JSONResponse(status_code=200 if dedup else 201, content=entry)

    @app.post("/api/v1/imports/historical-sample")
    def import_historical_sample() -> JSONResponse:
        hist_csv = state.historical_dir / "baseline_02.csv"
        if not hist_csv.exists():
            raise _err(404, "HISTORICAL_SAMPLE_MISSING", "Bundled historical baseline_02.csv not found")
        imp = state.store.import_csv_bytes(hist_csv, origin="historical", copy_sidecar=False)
        entry = state.register_csv_trial(
            Path(imp["raw_path"]),
            origin_hint="historical",
            route_hint="import",
            deduplicated=imp["deduplicated"],
        )
        return JSONResponse(status_code=200 if imp["deduplicated"] else 201, content=entry)

    @app.get("/api/v1/trials")
    def list_trials(origin: Optional[str] = None, kind: Optional[str] = None, setup_id: Optional[str] = None) -> Dict[str, Any]:
        items = list(state.trials.values())
        if origin:
            items = [x for x in items if x["origin"] == origin]
        if kind:
            items = [x for x in items if x["kind"] == kind]
        if setup_id:
            items = [x for x in items if x["setup_id"] == setup_id]
        return {"trials": items, "count": len(items)}

    @app.get("/api/v1/trials/{trial_id}")
    def get_trial(trial_id: str) -> Dict[str, Any]:
        item = state.trials.get(trial_id)
        if item is None:
            raise _err(404, "TRIAL_NOT_FOUND", f"Unknown trial_id: {trial_id}")
        return item

    @app.get("/api/v1/trials/{trial_id}/raw")
    def download_trial_raw(trial_id: str) -> Response:
        item = state.trials.get(trial_id)
        if item is None:
            raise _err(404, "TRIAL_NOT_FOUND", f"Unknown trial_id: {trial_id}")
        raw_path = Path(item["raw_path"])
        if not raw_path.exists():
            raise _err(404, "RAW_FILE_MISSING", "Raw CSV bytes not found")
        return Response(
            content=raw_path.read_bytes(),
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="{item["original_name"]}"',
                "X-Raw-SHA256": item["raw_sha256"],
            },
        )

    @app.post("/api/v1/trials/{trial_id}/stationary-check")
    def run_stationary(trial_id: str) -> Dict[str, Any]:
        try:
            res = state.run_stationary_check(trial_id)
            return res.to_dict()
        except KeyError as exc:
            raise _err(404, "TRIAL_NOT_FOUND", str(exc)) from exc
        except ValueError as exc:
            raise _err(422, "STATIONARY_CHECK_ERROR", str(exc)) from exc

    @app.get("/api/v1/analyses")
    def list_analyses(trial_id: Optional[str] = None) -> Dict[str, Any]:
        items = [out.detail for out in state.analyses.values()]
        if trial_id:
            items = [d for d in items if d.get("analysis_record", {}).get("trial_id") == trial_id]
        return {"analyses": items, "count": len(items)}

    @app.post("/api/v1/trials/{trial_id}/analyses")
    def create_analysis(trial_id: str, req: AnalysisRequest) -> JSONResponse:
        try:
            out = state.run_analysis(
                trial_id,
                axis=req.axis,
                scale_mode=req.scale_mode,
                fmax_hz=req.fmax_hz,
                manual_event_s=req.manual_event_s,
                stationary_trial_id=req.stationary_trial_id,
            )
        except KeyError as exc:
            raise _err(404, "TRIAL_NOT_FOUND", str(exc)) from exc
        except ValueError as exc:
            raise _err(422, "ANALYSIS_VALIDATION_ERROR", str(exc)) from exc

        payload = {
            **out.detail,
            "replayed_from_committed": out.replayed_from_committed,
        }
        return JSONResponse(status_code=200 if out.replayed_from_committed else 201, content=payload)

    @app.get("/api/v1/analyses/{analysis_id}")
    def get_analysis(analysis_id: str) -> Dict[str, Any]:
        out = state.analyses.get(analysis_id)
        if out is None:
            raise _err(404, "ANALYSIS_NOT_FOUND", f"Unknown analysis_id: {analysis_id}")
        return out.detail

    @app.get("/api/v1/analyses/{analysis_id}/series/{name}")
    def get_analysis_series(analysis_id: str, name: str, max_points: int = 2000) -> Dict[str, Any]:
        out = state.analyses.get(analysis_id)
        if out is None:
            raise _err(404, "ANALYSIS_NOT_FOUND", f"Unknown analysis_id: {analysis_id}")
        max_pts = max(100, min(int(max_points), 10000))

        def _decimate(x: np.ndarray, y: np.ndarray) -> tuple[list[float], list[float], int]:
            orig_n = len(x)
            if orig_n <= max_pts:
                return x.tolist(), y.tolist(), orig_n
            step = max(1, orig_n // max_pts)
            return x[::step].tolist(), y[::step].tolist(), orig_n

        trial_id = out.analysis_record["trial_id"]
        if name == "fft":
            fx, fy, orig = _decimate(out.fft.freqs_hz, out.fft.amplitude)
            return {"name": "fft", "trial_id": trial_id, "analysis_id": analysis_id, "x": fx, "y": fy, "x_unit": "Hz", "y_unit": out.fft.units, "original_points": orig, "meta": out.fft.to_metadata_dict()}
        if name == "welch":
            wx, wy, orig = _decimate(out.welch.freqs_hz, out.welch.psd)
            return {"name": "welch", "trial_id": trial_id, "analysis_id": analysis_id, "x": wx, "y": wy, "x_unit": "Hz", "y_unit": out.welch.units, "original_points": orig, "meta": out.welch.to_metadata_dict()}
        if name == "damping":
            d = out.damping
            if d.t_s is None or d.filtered is None or d.envelope is None:
                return {"name": "damping", "trial_id": trial_id, "analysis_id": analysis_id, "available": False, "t": [], "filtered": [], "envelope": [], "fit_curve": [], "meta": d.to_dict()}
            tx, flt, orig = _decimate(d.t_s, d.filtered)
            _, env, _ = _decimate(d.t_s, d.envelope)
            fit = _decimate(d.t_s, d.fit_curve)[1] if d.fit_curve is not None else []
            return {"name": "damping", "trial_id": trial_id, "analysis_id": analysis_id, "available": True, "t": tx, "filtered": flt, "envelope": env, "fit_curve": fit, "x_unit": "s", "y_unit": out.fft.units, "original_points": orig, "meta": d.to_dict()}
        if name == "time":
            tr = state.trials.get(trial_id)
            if tr is None:
                raise _err(404, "TRIAL_NOT_FOUND", "Originating trial missing")
            ing = read_csv_strict(Path(tr["raw_path"]))
            prov = inspect_sidecar(Path(tr["raw_path"]), ing.raw_sha256, ing.raw_row_count, is_wg3_format=ing.is_wg3_format)
            tm = prepare_signal(ing, prov, axis=out.analysis_record["parameters"]["axis"])
            tx, ty, orig = _decimate(tm.t_uniform, tm.accel_uniform)
            return {"name": "time", "trial_id": trial_id, "analysis_id": analysis_id, "x": tx, "y": ty, "x_unit": "s", "y_unit": tm.units, "original_points": orig, "event_time_s": out.detail["event"]["event_time_s"]}
        raise _err(404, "UNKNOWN_SERIES", f"Unknown series '{name}'; choose time, fft, welch, or damping")

    @app.get("/api/v1/analyses/{analysis_id}/plot")
    def get_analysis_plot(analysis_id: str) -> FileResponse:
        out = state.analyses.get(analysis_id)
        if out is None or out.plot_path is None or not out.plot_path.exists():
            raise _err(404, "PLOT_NOT_FOUND", f"Diagnostic plot unavailable for {analysis_id}")
        return FileResponse(out.plot_path, media_type="image/png")

    @app.get("/api/v1/comparisons")
    def list_comparisons() -> Dict[str, Any]:
        return {"comparisons": [c.to_dict() for c in state.comparisons.values()]}

    @app.post("/api/v1/comparisons")
    def create_comparison(req: ComparisonRequest) -> JSONResponse:
        base_ans = [state.analyses.get(aid) for aid in req.baseline_analysis_ids]
        mod_ans = [state.analyses.get(aid) for aid in req.modified_analysis_ids]
        if any(x is None for x in base_ans) or any(x is None for x in mod_ans):
            raise _err(404, "ANALYSIS_NOT_FOUND", "One or more analysis IDs not found")

        stat_res = state.stationary_screens.get(req.stationary_trial_id)
        if stat_res is None and req.stationary_trial_id in state.trials:
            stat_res = state.run_stationary_check(req.stationary_trial_id)

        try:
            cmp_res = compare_condition_groups(
                base_ans,  # type: ignore[arg-type]
                mod_ans,   # type: ignore[arg-type]
                baseline_condition=req.baseline_condition,
                modified_condition=req.modified_condition,
                stationary_screen=stat_res,
                mode_label=req.mode_label,
                peak_identity_reviewed=req.peak_identity_reviewed,
                output_dir=state.comparisons_dir,
                identity_subdir=True,
            )
        except FileExistsError as exc:
            raise _err(409, "COMPARISON_IMMUTABLE_CONFLICT", str(exc)) from exc
        except RuntimeError as exc:
            raise _err(409, "COMPARISON_INTEGRITY_ERROR", str(exc)) from exc

        if not cmp_res.eligible:
            return JSONResponse(
                status_code=422,
                content={
                    "code": "COMPARISON_INELIGIBLE",
                    "message": "Comparison eligibility gates were not satisfied",
                    "reasons": cmp_res.reasons,
                    "comparison": cmp_res.to_dict(),
                },
            )
        cid = cmp_res.comparison_identity or "cmp"
        state.comparisons[cid] = cmp_res
        payload = cmp_res.to_dict()
        payload["statistical_confidence"] = _compute_welch_confidence(cmp_res)
        payload["response_change_indicator"] = _compute_response_indicator(
            cmp_res, threshold_pct=req.threshold_pct, threshold_sigma=req.threshold_sigma
        )
        return JSONResponse(status_code=200 if cmp_res.replayed_from_committed else 201, content=payload)

    @app.get("/api/v1/reports")
    def list_reports() -> Dict[str, Any]:
        return {"reports": list(state.reports.values())}

    @app.post("/api/v1/reports", status_code=201)
    def create_report(req: ReportRequest) -> Dict[str, Any]:
        ans = [state.analyses.get(aid) for aid in req.analysis_ids]
        if any(x is None for x in ans):
            raise _err(404, "ANALYSIS_NOT_FOUND", "One or more analysis IDs not found")
        cmp_obj = state.comparisons.get(req.comparison_id) if req.comparison_id else None
        if req.comparison_id and cmp_obj is None:
            raise _err(404, "COMPARISON_NOT_FOUND", f"Unknown comparison_id: {req.comparison_id}")
        info = publish_report_bundle(
            analyses=ans,  # type: ignore[arg-type]
            reports_dir=state.store.reports_dir,
            title=req.title,
            comparison=cmp_obj,
        )
        state.reports[info["report_id"]] = info
        return info

    @app.get("/api/v1/reports/{report_id}/download")
    def download_report(report_id: str) -> FileResponse:
        info = state.reports.get(report_id)
        if info is None or not info.get("committed"):
            raise _err(404, "REPORT_NOT_FOUND", f"Committed report '{report_id}' not found")
        zp = ensure_within_root(state.store.reports_dir, Path(info["zip_path"]))
        if not zp.exists():
            raise _err(404, "REPORT_FILE_MISSING", "Report ZIP not found")
        return FileResponse(zp, media_type="application/zip", filename=f"{report_id}.zip")

    @app.get("/api/v1/specimens/{specimen_id}")
    def get_specimen(specimen_id: str) -> Dict[str, Any]:
        try:
            return state.get_specimen_info(specimen_id)
        except KeyError as exc:
            raise _err(404, "SPECIMEN_NOT_FOUND", str(exc)) from exc
        except FileNotFoundError as exc:
            raise _err(404, "MESH_NOT_FOUND", str(exc)) from exc

    @app.get("/api/v1/specimens/{specimen_id}/mesh")
    def get_specimen_mesh(specimen_id: str) -> Response:
        if specimen_id not in ("WingGuard_W01_PLA", "W01"):
            raise _err(404, "SPECIMEN_NOT_FOUND", f"Unknown specimen_id: {specimen_id}")
        stl = state.geometry_dir / "WingGuard_W01_PLA_review_mm.stl"
        if not stl.exists():
            raise _err(404, "MESH_NOT_FOUND", "Verified STL mesh not found")
        raw = stl.read_bytes()
        return Response(
            content=raw,
            media_type="model/stl",
            headers={"X-Mesh-SHA256": hashlib.sha256(raw).hexdigest()},
        )

    @app.get("/api/v1/specimens/{specimen_id}/markers")
    def list_specimen_markers(specimen_id: str) -> Dict[str, Any]:
        try:
            return {"specimen_id": specimen_id, "markers": state.list_sensor_markers(specimen_id)}
        except KeyError as exc:
            raise _err(404, "SPECIMEN_NOT_FOUND", str(exc)) from exc

    @app.post("/api/v1/specimens/{specimen_id}/markers", status_code=201)
    def create_specimen_marker(specimen_id: str, req: SensorMarkerCreate) -> Dict[str, Any]:
        try:
            return state.register_sensor_marker(specimen_id, _dump(req))
        except KeyError as exc:
            raise _err(404, "SPECIMEN_NOT_FOUND", str(exc)) from exc
        except ValueError as exc:
            raise _err(422, "INVALID_MARKER", str(exc)) from exc

    @app.get("/api/v1/contracts/excitation-channel")
    def get_excitation_contract() -> Dict[str, Any]:
        return EXCITATION_CHANNEL_CONTRACT

    @app.post("/api/v1/contracts/excitation-channel/validate")
    def validate_excitation_contract(req: ExternalExcitationPayload) -> Dict[str, Any]:
        try:
            return validate_external_excitation_event(_dump(req))
        except ValueError as exc:
            raise _err(422, "INVALID_EXCITATION_EVENT", str(exc)) from exc

    # --- Simulation & Theoretical Workspaces (strictly isolated from experimental records) ---

    @app.post("/api/v1/simulations/sdof")
    def sim_sdof(req: SDOFRequest) -> Dict[str, Any]:
        try:
            res = simulate_sdof(**_dump(req))
        except ValueError as exc:
            raise _err(422, "INVALID_SDOF_PARAMS", str(exc)) from exc
        wn = res["omega_n_rad_s"]
        zeta = res["zeta"]
        f_max = max(5.0, min(200.0, 3.0 * res["fn_hz"]))
        f_grid = np.linspace(0.1, f_max, 240)
        w = 2.0 * math.pi * f_grid
        denom = np.sqrt((req.k_n_per_m - req.m_kg * w ** 2) ** 2 + (req.c_ns_per_m * w) ** 2)
        receptance = 1.0 / np.maximum(denom, 1e-12)
        accelerance = (w ** 2) * receptance
        env_t = np.asarray(res["time_s"], dtype=float)
        amp0 = (
            math.sqrt(
                req.x0_m ** 2
                + (
                    (req.v0_m_per_s + zeta * wn * req.x0_m)
                    / max(wn * math.sqrt(max(1e-9, 1.0 - zeta ** 2)), 1e-9)
                )
                ** 2
            )
            if zeta < 1.0
            else abs(req.x0_m)
        )
        res["envelope_m"] = (amp0 * np.exp(-zeta * wn * env_t)).tolist() if zeta < 1.0 else None
        res["frf_freq_hz"] = f_grid.tolist()
        res["frf_receptance_m_per_n"] = receptance.tolist()
        res["frf_accelerance_mps2_per_n"] = accelerance.tolist()
        return res

    @app.post("/api/v1/simulations/modes")
    def sim_modes(req: ModesRequest) -> Dict[str, Any]:
        x_coords = np.linspace(0.0, req.free_length_m, req.n_points).tolist()
        try:
            if req.model_type == "bending":
                return compute_cantilever_bending_mode(
                    mode_index=req.mode_index,
                    free_length_m=req.free_length_m,
                    ei_nm2=req.ei_nm2,
                    mu_kg_per_m=req.mu_kg_per_m,
                    x_coords_m=x_coords,
                )
            return compute_cantilever_torsion_mode(
                mode_index=req.mode_index,
                free_length_m=req.free_length_m,
                gj_nm2=req.gj_nm2,
                ip_kg_m=req.ip_kg_m,
                x_coords_m=x_coords,
            )
        except ValueError as exc:
            raise _err(422, "INVALID_MODE_PARAMS", str(exc)) from exc

    @app.post("/api/v1/simulations/spatial")
    def sim_spatial(req: SpatialRequest) -> Dict[str, Any]:
        try:
            return interpolate_regular_grid(**_dump(req))
        except ValueError as exc:
            raise _err(422, "INVALID_SPATIAL_GRID", str(exc)) from exc

    @app.post("/api/v1/simulations/mac")
    def sim_mac(req: MACRequest) -> Dict[str, Any]:
        # WG-D024: Never treat arbitrary user-entered vectors as verified experimental mode shapes
        if req.vector_a.source_type == "experimental_verified" or req.vector_b.source_type == "experimental_verified":
            raise _err(
                422,
                "EXPERIMENTAL_MAC_REQUIRES_VERIFIED_EVIDENCE",
                "User-entered vectors cannot be claimed as experimental_verified mode shapes. "
                "Experimental MAC requires calibrated, phase-referenced multi-DOF experimental evidence.",
                reasons=["NO_VERIFIED_EXPERIMENTAL_MODE_VECTORS"],
            )

        def _to_vec(p: Any) -> ModalVector:
            imag = p.values_imag if p.values_imag is not None else [0.0] * len(p.values_real)
            if len(imag) != len(p.values_real):
                raise ValueError("values_real and values_imag must have identical length")
            vals = [complex(r, im) for r, im in zip(p.values_real, imag)]
            return ModalVector(
                values=vals,
                dof_ids=p.dof_ids,
                axis_convention=p.axis_convention,
                source_type=p.source_type,
                phase_referenced=p.phase_referenced,
                normalization=p.normalization,
            )

        try:
            va = _to_vec(req.vector_a)
            vb = _to_vec(req.vector_b)
            res = compute_mac(va, vb, allow_cross_source=req.allow_cross_source)
            res["experimental_mac_verified"] = False
            res["provenance"] = "SIMULATED_OR_THEORETICAL_ONLY"
            return res
        except ValueError as exc:
            raise _err(422, "INVALID_MAC_INPUT", str(exc)) from exc

    @app.post("/api/v1/simulations/frf")
    def sim_frf(req: FRFPrereqRequest) -> Dict[str, Any]:
        # WG-D024: Strictly separate theoretical simulated FRF, hypothetical prerequisite assessment,
        # and evidence-backed experimental FRF availability (caller booleans can NEVER qualify experimental FRF).
        prereqs = ModalPrerequisites(
            force_calibrated=req.force_calibrated,
            clock_synced=req.clock_synced,
            spatial_reference_id=req.spatial_reference_id,
            dof_complete=req.dof_complete,
            n_averages=req.n_averages,
        )
        missing = check_modal_prerequisites(prereqs)
        f = np.linspace(0.5, req.fmax_hz, 300)
        w = 2.0 * math.pi * f
        h_complex = (-(w ** 2)) / ((req.k_n_per_m - req.m_kg * w ** 2) + 1j * req.c_ns_per_m * w)
        units = {"frequency": "Hz", "accelerance_mag": "(m/s2)/N", "phase": "deg"}
        freqs_list = f.tolist()
        mag_list = np.abs(h_complex).tolist()
        phase_list = np.degrees(np.angle(h_complex)).tolist()
        exp_reasons = [
            "NO_CALIBRATED_FORCE_CHANNEL_IN_WG3_HARDWARE",
            "NO_VERIFIED_SYNCHRONIZED_FORCE_RESPONSE_DATASET",
        ]
        return {
            "provenance": "THEORETICAL_SIMULATED",
            "experimental_frf_available": False,
            "experimental_frf": {
                "available": False,
                "status": "UNAVAILABLE_NO_CALIBRATED_FORCE_EVIDENCE",
                "reasons": exp_reasons,
            },
            "hypothetical_prerequisite_assessment": {
                "all_hypothetical_checks_satisfied": len(missing) == 0,
                "missing_prerequisites": missing,
                "note": "Hypothetical what-if checklist evaluation only; caller-supplied flags never qualify experimental FRF.",
            },
            "theoretical_simulated_frf": {
                "provenance": "THEORETICAL_SIMULATED",
                "units": units,
                "freqs_hz": freqs_list,
                "accelerance_mag": mag_list,
                "phase_deg": phase_list,
            },
            "experimental_missing_prerequisites": missing,
            "units": units,
            "freqs_hz": freqs_list,
            "accelerance_mag": mag_list,
            "phase_deg": phase_list,
        }

    # Isolated offline legacy import. No serial or actuator operations.
    @app.post("/api/v1/legacy/analyse")
    def legacy_analyse(payload: Dict[str, Any]):
        from studio.analysis.legacy import analyse
        try:
            text = payload.get("text")
            if not isinstance(text, str):
                raise ValueError("Expected recording text.")
            return analyse(text, float(payload.get("fmin", 2)),
                           float(payload.get("fmax", 150)), payload.get("axis", ""))
        except (ValueError, TypeError, OverflowError) as exc:
            raise _err(422, "LEGACY_SCREEN_FAILED", str(exc)) from exc

    @app.get("/legacy")
    def legacy_page():
        page = resolved_ui / "legacy.html"
        if not page.is_file():
            raise _err(404, "NOT_FOUND", "Legacy comparison page unavailable.")
        return FileResponse(page, media_type="text/html")

    # R4 Experimental Lab (verified R3.x I2C DAQ 2.0 workflow); registered before the SPA catch-all route.
    from studio.api.lab_r4 import register_lab_routes
    register_lab_routes(app, resolved_ui)

    # Serve prebuilt offline React frontend if compiled under ui/dist
    if resolved_ui.exists() and (resolved_ui / "index.html").exists():
        assets_dir = resolved_ui / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="ui_assets")
        geom_pub = resolved_ui / "geometry"
        if geom_pub.exists():
            app.mount("/geometry", StaticFiles(directory=geom_pub), name="ui_geometry")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise _err(404, "NOT_FOUND", f"Unknown API route: /{full_path}")
            return FileResponse(resolved_ui / "index.html")

    return app
