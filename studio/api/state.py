"""Single-owner backend state, persistent evidence reconstruction, path security, and acquisition lifecycle.

Closes WG-D021 (persistent experiment library across restarts) and WG-D022 (strict path & reserved-name security).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from studio.acquisition.session import CancelledError, ConflictError, receive_atomic
from studio.analysis.comparison import (
    ComparisonResult,
    GroupSummary,
    verify_committed_comparison_dir,
)
from studio.analysis.io import inspect_sidecar, read_csv_strict
from studio.analysis.pipeline import AnalysisOutput, _verify_committed_analysis_dir
from studio.analysis.stationary import StationaryScreenResult, check_stationary_capture
from studio.api.schemas import WINDOWS_RESERVED_NAMES, validate_safe_id
from studio.reports.publisher import list_published_reports
from studio.storage.store import EvidenceStore

SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")


def sanitize_filename(name: str) -> str:
    """Reject path traversal, directory separators, null bytes, Windows reserved names, or unsafe filenames."""
    if not name or "\x00" in name:
        raise ValueError("Invalid empty or null-byte filename")
    base = Path(name).name
    if base != name or "/" in name or "\\" in name or ".." in name:
        raise ValueError(f"Unsafe filename (path traversal rejected): {name!r}")
    if base != base.strip() or base.endswith("."):
        raise ValueError(f"Filename must not have trailing dots or whitespace: {base!r}")
    if not SAFE_NAME_RE.fullmatch(base):
        raise ValueError(f"Filename contains disallowed characters: {base!r}")
    stem = base.split(".", 1)[0].upper()
    if base.upper() in WINDOWS_RESERVED_NAMES or stem in WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Filename uses a Windows reserved device name: {base!r}")
    return base


def ensure_within_root(root: Path, target: Path) -> Path:
    resolved_root = root.resolve()
    resolved_target = target.resolve()
    if resolved_root not in resolved_target.parents and resolved_target != resolved_root:
        raise ValueError(f"Resolved path escapes workspace root: {resolved_target}")
    return resolved_target


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class StudioState:
    """Single-worker owner for workspace evidence store, sessions, setups, analyses, comparisons, and reports."""

    def __init__(
        self,
        *,
        data_dir: Path,
        geometry_dir: Path,
        historical_dir: Path,
    ) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.geometry_dir = Path(geometry_dir).resolve()
        self.historical_dir = Path(historical_dir).resolve()
        self.store = EvidenceStore(self.data_dir)
        self.captures_dir = self.data_dir / "captures"
        self.comparisons_dir = self.data_dir / "comparisons"
        self.meta_dir = self.data_dir / "metadata"
        for d in (self.captures_dir, self.comparisons_dir, self.meta_dir):
            d.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self.setups: Dict[str, Dict[str, Any]] = {}
        self.conditions: Dict[str, List[Dict[str, Any]]] = {}
        self.trials: Dict[str, Dict[str, Any]] = {}  # trial_id -> entry dict
        self._trials_by_sha: Dict[str, str] = {}  # raw_sha256 -> trial_id
        self.analyses: Dict[str, AnalysisOutput] = {}  # analysis_id -> AnalysisOutput
        self.stationary_screens: Dict[str, StationaryScreenResult] = {}  # trial_id/capture_id -> result
        self._stationary_index: Dict[str, Dict[str, str]] = {}  # persisted trial_id -> {raw_path, raw_sha256}
        self.comparisons: Dict[str, ComparisonResult] = {}  # comparison_id -> ComparisonResult
        self.reports: Dict[str, Dict[str, Any]] = {}  # report_id -> manifest info
        self.sensor_markers: Dict[str, List[Dict[str, Any]]] = {}  # specimen_id -> marker list
        self.sessions: Dict[str, Dict[str, Any]] = {}  # session_id -> status dict
        self._session_cancel: Dict[str, threading.Event] = {}
        self._request_to_session: Dict[str, Dict[str, Any]] = {}
        self._active_port: Optional[str] = None

        self.interrupted_on_startup: List[Dict[str, Any]] = (
            EvidenceStore.recover_interrupted_sessions(self.captures_dir)
            + self.store.recover_interrupted_analyses()
        )
        self._load_existing_metadata()

    def _load_existing_metadata(self) -> None:
        """Reconstruct committed setups, conditions, trials, stationary screens, analyses, comparisons, and reports (WG-D021)."""
        setups_file = self.meta_dir / "setups.json"
        if setups_file.exists():
            try:
                loaded = json.loads(setups_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.setups = loaded
            except (OSError, ValueError):
                self.setups = {}

        conds_file = self.meta_dir / "conditions.json"
        if conds_file.exists():
            try:
                loaded = json.loads(conds_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.conditions = loaded
            except (OSError, ValueError):
                self.conditions = {}

        markers_file = self.meta_dir / "sensor_markers.json"
        if markers_file.exists():
            try:
                loaded = json.loads(markers_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.sensor_markers = loaded
            except (OSError, ValueError):
                self.sensor_markers = {}

        # 1. Reconstruct verified imported trials
        if self.store.imports_dir.exists():
            for bucket in sorted(self.store.imports_dir.iterdir()):
                if not bucket.is_dir():
                    continue
                expected_sha = bucket.name
                rec_file = bucket / "import_record.json"
                if not rec_file.exists():
                    self.interrupted_on_startup.append(
                        {"path": str(bucket), "state": "interrupted", "kind": "uncommitted_import"}
                    )
                    continue
                try:
                    rec = json.loads(rec_file.read_text(encoding="utf-8"))
                    orig_name = rec.get("original_name")
                    if not isinstance(orig_name, str) or rec.get("raw_sha256") != expected_sha:
                        raise ValueError("import_record.json digest or filename mismatch")
                    csv_path = ensure_within_root(bucket, bucket / orig_name)
                    if not csv_path.exists() or _sha256_file(csv_path) != expected_sha:
                        raise ValueError("Imported raw CSV missing or SHA-256 tampered")
                    raw_origin = rec.get("origin")
                    origin_hint = (
                        raw_origin
                        if raw_origin in ("unknown", "historical", "published", "simulated", "theoretical")
                        else None
                    )
                    self.register_csv_trial(csv_path, origin_hint=origin_hint, route_hint="import")
                except (OSError, ValueError, KeyError) as exc:
                    self.interrupted_on_startup.append(
                        {"path": str(bucket), "state": "corrupt", "kind": "import_verification_failed", "reason": str(exc)}
                    )

        # 2. Reconstruct verified committed serial captures
        if self.captures_dir.exists():
            for csv_path in sorted(self.captures_dir.rglob("*.csv")):
                if any(part.startswith(".staging_") for part in csv_path.parts):
                    continue
                manifest_path = csv_path.with_suffix(".manifest.json")
                if not manifest_path.exists():
                    self.interrupted_on_startup.append(
                        {"path": str(csv_path), "state": "interrupted", "kind": "capture_missing_manifest"}
                    )
                    continue
                try:
                    ensure_within_root(self.captures_dir, csv_path)
                    mf = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if not isinstance(mf, dict) or mf.get("committed") is not True:
                        raise ValueError("Capture manifest uncommitted")
                    expected_csv_sha = mf.get("raw_sha256") or (mf.get("files") or {}).get(csv_path.name)
                    if expected_csv_sha and _sha256_file(csv_path) != expected_csv_sha:
                        raise ValueError("Captured raw CSV SHA-256 mismatch")
                    self.register_csv_trial(csv_path, route_hint="serial")
                except (OSError, ValueError, KeyError) as exc:
                    self.interrupted_on_startup.append(
                        {"path": str(csv_path), "state": "corrupt", "kind": "capture_verification_failed", "reason": str(exc)}
                    )

        # 3. Reconstruct and re-verify stationary screen associations
        stat_file = self.meta_dir / "stationary_screens.json"
        if stat_file.exists():
            try:
                loaded_stat = json.loads(stat_file.read_text(encoding="utf-8"))
                if isinstance(loaded_stat, dict):
                    for tid, info in loaded_stat.items():
                        raw_p = Path(info.get("raw_path", ""))
                        expected_sha = info.get("raw_sha256")
                        try:
                            ensure_within_root(self.data_dir, raw_p)
                            if not raw_p.exists() or _sha256_file(raw_p) != expected_sha:
                                raise ValueError("Stationary CSV missing or tampered")
                            res = check_stationary_capture(raw_p)
                            self.stationary_screens[tid] = res
                            if res.capture_id:
                                self.stationary_screens[res.capture_id] = res
                            self._stationary_index[tid] = {"raw_path": str(raw_p), "raw_sha256": expected_sha}
                        except (OSError, ValueError) as exc:
                            self.interrupted_on_startup.append(
                                {"path": str(raw_p), "state": "corrupt", "kind": "stationary_verification_failed", "reason": str(exc)}
                            )
            except (OSError, ValueError):
                pass

        # 4. Reconstruct verified committed analyses from derivatives store
        if self.store.derivatives_dir.exists():
            for raw_bucket in sorted(self.store.derivatives_dir.iterdir()):
                if not raw_bucket.is_dir():
                    continue
                raw_sha = raw_bucket.name
                trial_id = self._trials_by_sha.get(raw_sha)
                trial_entry = self.trials.get(trial_id) if trial_id else None
                for entry in sorted(raw_bucket.iterdir()):
                    if not entry.is_dir() or entry.name.startswith("."):
                        continue
                    analysis_identity = entry.name
                    if not _verify_committed_analysis_dir(entry, raw_sha, analysis_identity):
                        continue
                    if trial_entry is None:
                        # Exclude orphaned analyses whose verified raw trial is missing
                        self.interrupted_on_startup.append(
                            {"path": str(entry), "state": "orphaned", "kind": "analysis_missing_raw_trial"}
                        )
                        continue
                    try:
                        detail = json.loads((entry / "analysis_detail.json").read_text(encoding="utf-8"))
                        ar = detail["analysis_record"]
                        params = ar["parameters"]
                        tr = detail.get("trial_record") or {}
                        scale_basis = params.get("scale_basis", "")
                        scale_mode = params.get("scale_mode")
                        if not scale_mode:
                            if "counts" in scale_basis:
                                scale_mode = "counts"
                            elif "nominal" in scale_basis:
                                scale_mode = "mps2_adxl345"
                            else:
                                scale_mode = "auto"
                        origin_hint = (
                            trial_entry["origin"]
                            if trial_entry["origin"] in ("historical", "published", "simulated", "theoretical")
                            else None
                        )
                        out = self.store.replay_analyze(
                            Path(trial_entry["raw_path"]),
                            axis=params.get("axis", "accel_counts"),
                            scale_mode=scale_mode,
                            fmax_hz=float(params.get("fmax_hz", 150.0)),
                            manual_event_s=params.get("manual_event_s"),
                            origin_hint=origin_hint,
                            route_hint=trial_entry["route"],
                            stationary_trial_id=tr.get("stationary_trial_id") or trial_entry.get("stationary_trial_id"),
                        )
                        if out.detail["analysis_identity"] != analysis_identity:
                            # Fallback: try auto scale_mode if inferred scale_mode differed
                            out_auto = self.store.replay_analyze(
                                Path(trial_entry["raw_path"]),
                                axis=params.get("axis", "accel_counts"),
                                scale_mode="auto",
                                fmax_hz=float(params.get("fmax_hz", 150.0)),
                                manual_event_s=params.get("manual_event_s"),
                                origin_hint=origin_hint,
                                route_hint=trial_entry["route"],
                                stationary_trial_id=tr.get("stationary_trial_id") or trial_entry.get("stationary_trial_id"),
                            )
                            if out_auto.detail["analysis_identity"] == analysis_identity:
                                out = out_auto
                            else:
                                raise ValueError("Rehydrated analysis_identity mismatch")
                        self.analyses[out.analysis_record["analysis_id"]] = out
                    except (OSError, ValueError, KeyError) as exc:
                        self.interrupted_on_startup.append(
                            {"path": str(entry), "state": "corrupt", "kind": "analysis_reconstruction_failed", "reason": str(exc)}
                        )

        # 5. Reconstruct verified committed comparisons
        if self.comparisons_dir.exists():
            for cmp_dir in sorted(self.comparisons_dir.iterdir()):
                if not cmp_dir.is_dir() or cmp_dir.name.startswith("."):
                    continue
                cid = cmp_dir.name
                ok, reason = verify_committed_comparison_dir(cmp_dir, cid)
                if not ok:
                    self.interrupted_on_startup.append(
                        {"path": str(cmp_dir), "state": "corrupt", "kind": "comparison_verification_failed", "reason": reason}
                    )
                    continue
                try:
                    doc = json.loads((cmp_dir / "condition_comparison.json").read_text(encoding="utf-8"))
                    bg = doc["baseline_group"]
                    mg = doc["modified_group"]
                    cmp_res = ComparisonResult(
                        eligible=bool(doc["eligible"]),
                        setup_id=doc.get("setup_id"),
                        setup_revision=doc.get("setup_revision"),
                        mode_label=doc.get("mode_label"),
                        peak_identity_reviewed=bool(doc.get("peak_identity_reviewed")),
                        stationary_screen_qualified=bool(doc.get("stationary_screen_qualified")),
                        stationary_capture_id=doc.get("stationary_capture_id"),
                        baseline_group=GroupSummary(**bg),
                        modified_group=GroupSummary(**mg),
                        signed_diff_hz=doc.get("signed_diff_hz"),
                        percent_shift=doc.get("percent_shift"),
                        comparison_identity=cid,
                        reasons=list(doc.get("reasons", [])),
                        output_files={
                            "summary_txt": str(cmp_dir / "condition_summary.txt"),
                            "comparison_json": str(cmp_dir / "condition_comparison.json"),
                            "comparison_png": str(cmp_dir / "condition_comparison.png"),
                            "commit_json": str(cmp_dir / "comparison_commit.json"),
                        },
                        replayed_from_committed=True,
                    )
                    self.comparisons[cid] = cmp_res
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    self.interrupted_on_startup.append(
                        {"path": str(cmp_dir), "state": "corrupt", "kind": "comparison_load_failed", "reason": str(exc)}
                    )

        # 6. Rebuild committed reports index with ZIP SHA-256 verification
        for zp in list_published_reports(self.store.reports_dir):
            mf = zp.with_suffix(".manifest.json")
            try:
                doc = json.loads(mf.read_text(encoding="utf-8"))
                rid = doc["report_id"]
                if _sha256_file(zp) != doc["zip_sha256"]:
                    raise ValueError("Published report ZIP SHA-256 tampered")
                self.reports[rid] = {
                    "report_id": rid,
                    "zip_path": str(zp),
                    "manifest_path": str(mf),
                    "zip_sha256": doc["zip_sha256"],
                    "numerical_payload_sha256": doc["numerical_payload_sha256"],
                    "committed": True,
                }
            except (OSError, ValueError, KeyError) as exc:
                self.interrupted_on_startup.append(
                    {"path": str(zp), "state": "corrupt", "kind": "report_verification_failed", "reason": str(exc)}
                )

    def _persist_setups(self) -> None:
        (self.meta_dir / "setups.json").write_text(json.dumps(self.setups, indent=2, sort_keys=True), encoding="utf-8")
        (self.meta_dir / "conditions.json").write_text(json.dumps(self.conditions, indent=2, sort_keys=True), encoding="utf-8")

    def _persist_stationary_index(self) -> None:
        (self.meta_dir / "stationary_screens.json").write_text(
            json.dumps(self._stationary_index, indent=2, sort_keys=True), encoding="utf-8"
        )

    def register_setup(self, data: Dict[str, Any]) -> Dict[str, Any]:
        validate_safe_id(data["setup_id"], "setup_id")
        validate_safe_id(data["setup_revision"], "setup_revision")
        validate_safe_id(data.get("specimen_id", "WingGuard_W01_PLA"), "specimen_id")
        with self._lock:
            key = f"{data['setup_id']}@{data['setup_revision']}"
            if key in self.setups:
                existing = self.setups[key]
                existing_cmp = {k: v for k, v in existing.items() if k not in ("created_utc", "setup_key")}
                new_cmp = {k: v for k, v in data.items() if k not in ("created_utc", "setup_key")}
                if existing_cmp == new_cmp:
                    return existing
                raise ConflictError(
                    f"Setup revision '{key}' already exists with different parameters; create a new setup_revision instead."
                )
            record = {
                **data,
                "setup_key": key,
                "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            self.setups[key] = record
            self._persist_setups()
            return record

    def register_condition(self, setup_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        validate_safe_id(setup_id, "setup_id")
        validate_safe_id(data["condition_id"], "condition_id")
        with self._lock:
            existing_list = self.conditions.setdefault(setup_id, [])
            for prev in existing_list:
                if prev.get("condition_id") == data["condition_id"]:
                    prev_cmp = {k: v for k, v in prev.items() if k not in ("created_utc", "setup_id")}
                    new_cmp = {k: v for k, v in data.items() if k not in ("created_utc", "setup_id")}
                    if prev_cmp == new_cmp:
                        return prev
                    raise ConflictError(
                        f"Condition '{data['condition_id']}' already exists under setup '{setup_id}' with different parameters."
                    )
            rec = {
                **data,
                "setup_id": setup_id,
                "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            existing_list.append(rec)
            self._persist_setups()
            return rec

    def register_csv_trial(
        self,
        csv_path: Path,
        *,
        origin_hint: Optional[str] = None,
        route_hint: str = "import",
        deduplicated: bool = False,
    ) -> Dict[str, Any]:
        ing = read_csv_strict(csv_path)
        prov = inspect_sidecar(
            csv_path,
            ing.raw_sha256,
            ing.raw_row_count,
            is_wg3_format=ing.is_wg3_format,
            origin_hint=origin_hint,
            route_hint=route_hint,
        )
        meta = prov.metadata if isinstance(prov.metadata, dict) else {}
        trial_id = meta.get("capture_id") or f"trial-{ing.raw_sha256[:12]}"
        entry = {
            "trial_id": trial_id,
            "raw_path": str(csv_path.resolve()),
            "raw_sha256": ing.raw_sha256,
            "original_name": csv_path.name,
            "origin": prov.origin,
            "integrity": prov.integrity,
            "route": prov.route,
            "profile": prov.profile,
            "kind": meta.get("kind", "unknown"),
            "setup_id": meta.get("setup_id") or meta.get("specimen"),
            "setup_revision": meta.get("setup_revision"),
            "condition_id": meta.get("condition"),
            "mode_label": meta.get("mode_label"),
            "stationary_trial_id": meta.get("stationary_trial_id"),
            "sample_count": ing.raw_row_count,
            "usable_row_count": ing.usable_row_count,
            "rejected_row_count": ing.rejected_row_count,
            "clipping": ing.clipping_status,
            "reasons": list(dict.fromkeys(prov.reasons + ing.reasons)),
            "deduplicated": deduplicated,
            "created_utc": meta.get("created_utc") or datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        with self._lock:
            self.trials[trial_id] = entry
            self._trials_by_sha[ing.raw_sha256] = trial_id
        return entry

    def run_analysis(
        self,
        trial_id: str,
        *,
        axis: str = "accel_counts",
        scale_mode: str = "auto",
        fmax_hz: float = 150.0,
        manual_event_s: Optional[float] = None,
        stationary_trial_id: Optional[str] = None,
    ) -> AnalysisOutput:
        with self._lock:
            trial = self.trials.get(trial_id)
        if trial is None:
            raise KeyError(f"Unknown trial_id: {trial_id}")
        csv_path = Path(trial["raw_path"])
        out = self.store.replay_analyze(
            csv_path,
            axis=axis,
            scale_mode=scale_mode,
            fmax_hz=fmax_hz,
            manual_event_s=manual_event_s,
            origin_hint=trial["origin"] if trial["origin"] in ("historical", "published", "simulated", "theoretical") else None,
            route_hint=trial["route"],
            stationary_trial_id=stationary_trial_id or trial.get("stationary_trial_id"),
        )
        aid = out.analysis_record["analysis_id"]
        with self._lock:
            self.analyses[aid] = out
        return out

    def run_stationary_check(self, trial_id: str) -> StationaryScreenResult:
        with self._lock:
            trial = self.trials.get(trial_id)
        if trial is None:
            raise KeyError(f"Unknown trial_id: {trial_id}")
        raw_path = Path(trial["raw_path"])
        res = check_stationary_capture(raw_path)
        with self._lock:
            self.stationary_screens[trial_id] = res
            if res.capture_id:
                self.stationary_screens[res.capture_id] = res
            self._stationary_index[trial_id] = {
                "raw_path": str(raw_path.resolve()),
                "raw_sha256": trial["raw_sha256"],
            }
            self._persist_stationary_index()
        return res

    def resolve_capture_destination(
        self,
        *,
        setup_id: str,
        setup_revision: str,
        condition_id: str,
        kind: str,
        stamp: Optional[str] = None,
    ) -> Path:
        """Strictly validate and resolve a capture CSV destination strictly inside captures_dir (WG-D022)."""
        safe_setup = validate_safe_id(setup_id, "setup_id")
        safe_rev = validate_safe_id(setup_revision, "setup_revision")
        safe_cond = validate_safe_id(condition_id, "condition_id")
        if kind not in ("stationary", "tap"):
            raise ValueError(f"Invalid capture kind: {kind!r}")
        ts = stamp or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        filename = sanitize_filename(f"{kind}_{ts}.csv")
        dest = self.captures_dir / safe_setup / safe_rev / safe_cond / filename
        return ensure_within_root(self.captures_dir, dest)

    def start_capture_session(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Start background WG3-1.0 serial capture with strict path security, single-port ownership, and idempotency."""
        # Validate identifiers & destination path synchronously BEFORE allocating session or spawning thread (WG-D022)
        dest = self.resolve_capture_destination(
            setup_id=req["setup_id"],
            setup_revision=req["setup_revision"],
            condition_id=req["condition_id"],
            kind=req["kind"],
        )

        req_id = req["request_id"]
        fp = hashlib.sha256(json.dumps(req, sort_keys=True).encode("utf-8")).hexdigest()

        with self._lock:
            if req_id in self._request_to_session:
                prev = self._request_to_session[req_id]
                if prev["fingerprint"] != fp:
                    raise ConflictError(f"request_id '{req_id}' reused with conflicting body")
                return self.sessions[prev["session_id"]]
            if self._active_port is not None:
                raise ConflictError(f"Serial acquisition already active on port '{self._active_port}'")
            session_id = str(uuid.uuid4())
            self._active_port = req["port"]
            cancel_ev = threading.Event()
            self._session_cancel[session_id] = cancel_ev
            state_doc: Dict[str, Any] = {
                "session_id": session_id,
                "request_id": req_id,
                "port": req["port"],
                "setup_id": req["setup_id"],
                "setup_revision": req["setup_revision"],
                "condition_id": req["condition_id"],
                "kind": req["kind"],
                "seconds": req["seconds"],
                "state": "queued",
                "elapsed_s": 0.0,
                "received_rows": 0,
                "recent_samples": [],
                "trial_id": None,
                "reasons": [],
                "error": None,
            }
            self.sessions[session_id] = state_doc
            self._request_to_session[req_id] = {"fingerprint": fp, "session_id": session_id}

        def worker() -> None:
            t0 = time.monotonic()
            try:
                with self._lock:
                    state_doc["state"] = "connecting"
                try:
                    import serial
                except ImportError as exc:
                    raise RuntimeError("pyserial is not installed in this Python environment") from exc

                def on_progress(count: int, elapsed: float, row: Any) -> None:
                    with self._lock:
                        state_doc["state"] = "recording"
                        state_doc["received_rows"] = count
                        state_doc["elapsed_s"] = round(elapsed, 3)
                        if row is not None:
                            buf = state_doc["recent_samples"]
                            buf.append({"t_us": row[0], "ax": row[2], "ay": row[3], "az": row[4]})
                            if len(buf) > 120:
                                del buf[:-120]

                with serial.Serial(req["port"], 921600, timeout=0.25, write_timeout=2) as ser:
                    time.sleep(2.0)
                    with self._lock:
                        state_doc["state"] = "recording"
                    outcome = receive_atomic(
                        ser,
                        req["seconds"],
                        dest,
                        req["condition_id"],
                        req["operator"],
                        req["setup_id"],
                        req["kind"],
                        port_name=req["port"],
                        setup_id=req["setup_id"],
                        setup_revision=req["setup_revision"],
                        mode_label=req.get("mode_label"),
                        stationary_trial_id=req.get("stationary_trial_id"),
                        cancel_event=cancel_ev,
                        progress_callback=on_progress,
                    )
                with self._lock:
                    state_doc["state"] = "finalizing"
                trial_entry = self.register_csv_trial(outcome.destination, route_hint="serial")
                with self._lock:
                    state_doc["state"] = "committed"
                    state_doc["received_rows"] = outcome.sample_count
                    state_doc["elapsed_s"] = round(time.monotonic() - t0, 3)
                    state_doc["trial_id"] = trial_entry["trial_id"]
            except CancelledError as exc:
                with self._lock:
                    state_doc["state"] = "cancelled"
                    state_doc["error"] = str(exc)
                    state_doc["reasons"].append("CANCELLED_BY_OPERATOR")
            except Exception as exc:
                with self._lock:
                    state_doc["state"] = "failed"
                    state_doc["error"] = str(exc)
                    state_doc["reasons"].append(type(exc).__name__)
            finally:
                with self._lock:
                    if self._active_port == req["port"]:
                        self._active_port = None

        threading.Thread(target=worker, daemon=True).start()
        return state_doc

    def cancel_session(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            doc = self.sessions.get(session_id)
            if doc is None:
                raise KeyError(f"Unknown session_id: {session_id}")
            ev = self._session_cancel.get(session_id)
            if ev is not None:
                ev.set()
            return dict(doc)

    def get_specimen_info(self, specimen_id: str) -> Dict[str, Any]:
        stl_path = self.geometry_dir / "WingGuard_W01_PLA_review_mm.stl"
        if specimen_id not in ("WingGuard_W01_PLA", "W01"):
            raise KeyError(f"Unknown specimen_id: {specimen_id}")
        if not stl_path.exists():
            raise FileNotFoundError("Verified WingGuard W01 STL mesh not found")
        sha = hashlib.sha256(stl_path.read_bytes()).hexdigest()
        return {
            "specimen_id": "WingGuard_W01_PLA",
            "airfoil": "NACA 2412",
            "material_nominal": "PLA (3D-printed design geometry; as-built mass/stiffness pending physical measurement)",
            "mesh_file": stl_path.name,
            "mesh_sha256": sha,
            "units": "mm",
            "dimensions_nominal": {
                "overall_span_mm": 200.0,
                "free_span_mm": 170.0,
                "reinforced_root_mm": 30.0,
                "chord_mm": 90.0,
                "root_block_thickness_mm": 13.5,
            },
            "verified_bounds_mm": {
                "x_chord": [0.0, 90.03354],
                "y_span": [0.0, 200.0],
                "z_thickness": [0.0, 13.5],
            },
            "coordinate_frame": "X: chord (LE->TE), Y: span (root 0..30 mm fixture -> tip 200 mm), Z: out-of-plane bending",
            "planned_measurement_grid_mm": [
                {"id": f"G{r}_{c}", "x_mm": round(18.0 + c * 27.0, 1), "y_mm": round(55.0 + r * 35.0, 1), "z_mm": 10.5, "status": "planned"}
                for r in range(4)
                for c in range(3)
            ],
            "default_sensor_illustrative_mm": {"id": "S_TIP_Z", "x_mm": 45.0, "y_mm": 185.0, "z_mm": 10.5, "status": "illustrative_planned"},
        }

    def list_sensor_markers(self, specimen_id: str) -> List[Dict[str, Any]]:
        if specimen_id not in ("WingGuard_W01_PLA", "W01"):
            raise KeyError(f"Unknown specimen_id: {specimen_id}")
        with self._lock:
            return list(self.sensor_markers.get("WingGuard_W01_PLA", []))

    def register_sensor_marker(self, specimen_id: str, marker: Dict[str, Any]) -> Dict[str, Any]:
        if specimen_id not in ("WingGuard_W01_PLA", "W01"):
            raise KeyError(f"Unknown specimen_id: {specimen_id}")
        mid = validate_safe_id(str(marker["marker_id"]), "marker_id")
        with self._lock:
            items = list(self.sensor_markers.get("WingGuard_W01_PLA", []))
            entry = {
                "marker_id": mid,
                "x_mm": float(marker["x_mm"]),
                "y_mm": float(marker["y_mm"]),
                "z_mm": float(marker["z_mm"]),
                "axis": str(marker.get("axis") or "Z_up"),
                "marker_kind": str(marker.get("marker_kind") or "registered_sensor"),
                "setup_id": marker.get("setup_id"),
                "trial_id": marker.get("trial_id"),
                "notes": marker.get("notes"),
                "registered_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            items = [m for m in items if m["marker_id"] != mid]
            items.append(entry)
            self.sensor_markers["WingGuard_W01_PLA"] = items
            (self.meta_dir / "sensor_markers.json").write_text(
                json.dumps(self.sensor_markers, indent=2, sort_keys=True), encoding="utf-8"
            )
            return entry
