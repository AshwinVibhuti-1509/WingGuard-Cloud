"""WingGuard R4 Experimental Lab: website routes for the verified R3.x workflow (WingGuard I2C DAQ 2.0).

Thin web layer only. Acquisition, parsing and analysis are the unchanged functions of basic_prototype.py
(capture_stream, sensor_check, parse_transcript, analyse_parsed, compare, report). Nothing here sends actuator
commands: the only serial traffic comes from basic_prototype.capture_stream / sensor_check (i, rate, axis, r, s).

Provenance rules shown in every response:
  EXPERIMENTAL_DESCRIPTIVE  genuine recordings, descriptive analysis only (not validated)
  SIMULATION                synthetic files (labelled '# SIMULATION' or under demo_simulation)
  Experimental FRF          always unavailable (no validated, synchronized force channel)
"""
from __future__ import annotations

import datetime
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import basic_prototype as bp  # noqa: E402  (unchanged R3.x acquisition + analysis)

LAB_VERSION = "WingGuard R4.1-final Experimental Lab (2026-12-11)"
LABELS = ("Stationary", "Reference", "Modified")
FRF_UNAVAILABLE = {
    "available": False,
    "status": "UNAVAILABLE_NO_VALIDATED_SYNCHRONIZED_FORCE_CHANNEL",
    "reasons": [
        "The rig has no calibrated force sensor.",
        "There is no force channel sampled synchronously with the accelerometer.",
        "Acceleration FFT spectra are response spectra, not frequency response functions (FRF = response / force).",
    ],
    "note": "Theoretical FRF curves remain available in the Studio 'FRF & MAC (Theoretical)' workspace only.",
}


def _err(code: int, kind: str, message: str) -> HTTPException:
    return HTTPException(status_code=code, detail={"code": kind, "message": message})


class CheckRequest(BaseModel):
    port: str = Field(min_length=1, max_length=64)
    baud: int = bp.DEFAULT_BAUD
    no_reset: bool = False


class CaptureRequest(BaseModel):
    port: str = Field(min_length=1, max_length=64)
    rate: int = 100
    seconds: int = 8
    axis: str = "z"
    label: str = "Stationary"
    baud: int = bp.DEFAULT_BAUD
    no_reset: bool = False


class CompareRequest(BaseModel):
    reference: List[str] = Field(min_length=1)
    modified: List[str] = Field(min_length=1)
    mass_g: Optional[float] = None
    setup: str = ""


class ReportRequest(BaseModel):
    id: str


def _downsample(x: np.ndarray, y: np.ndarray, n: int = 2000):
    """Keep at most ~n points; for each bucket keep the point with the largest |y| (peaks survive)."""
    if len(x) <= n:
        return x.tolist(), y.tolist()
    edges = np.linspace(0, len(x), n + 1).astype(int)
    idx = [a + int(np.argmax(np.abs(y[a:b]))) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    return x[idx].tolist(), y[idx].tolist()


def _xyz(text: str):
    """ax, ay, az counts from 5-column rows (I2C DAQ 2.0 / WG3), read-only helper for the XYZ plot."""
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    try:
        b = next(i for i, s in enumerate(lines) if s.startswith("BEGIN"))
    except StopIteration:
        b = -1
    e = next((i for i, s in enumerate(lines) if s.startswith("END ")), len(lines))
    rows = []
    for s in lines[b + 1:e]:
        m = bp.ROW5.fullmatch(s)
        if m:
            rows.append(tuple(map(int, m.groups())))
    if not rows:
        return None
    a = np.asarray(rows, dtype=np.int64)
    return a[:, 0], a[:, 2], a[:, 3], a[:, 4]


class Lab:
    def __init__(self, base: Path):
        self.base = Path(base)
        self.recordings = self.base / "recordings"
        self.exports = self.base / "lab_exports"
        self.demo = REPO_ROOT / "demo_simulation"
        self.evidence = REPO_ROOT / "evidence"
        for lab in LABELS:
            (self.recordings / lab).mkdir(parents=True, exist_ok=True)
        self.exports.mkdir(parents=True, exist_ok=True)
        self.capture_lock = threading.Lock()
        self.cwd_lock = threading.Lock()
        self.job: Dict[str, Any] = {"state": "idle"}
        self.cache: Dict[str, Any] = {}
        self.open_serial = self._open_serial

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _open_serial(port: str, baud: int, no_reset: bool = False):
        return bp.open_port(port, baud, no_reset)

    def roots(self) -> Dict[str, Path]:
        return {"recordings": self.recordings, "demo": self.demo, "evidence": self.evidence}

    def resolve(self, ident: str) -> Path:
        """ident = '<root>/<relative path>'. Refuses anything outside the allowed roots."""
        root_key, _, rel = ident.partition("/")
        root = self.roots().get(root_key)
        if root is None or not rel:
            raise _err(400, "BAD_ID", "Unknown recording id.")
        p = (root / rel).resolve()
        if root.resolve() not in p.parents or not p.is_file():
            raise _err(404, "NOT_FOUND", "Recording not found.")
        return p

    def ident(self, p: Path) -> str:
        for key, root in self.roots().items():
            try:
                return f"{key}/{p.resolve().relative_to(root.resolve()).as_posix()}"
            except ValueError:
                continue
        raise ValueError(p)

    def analyse(self, p: Path) -> Dict[str, Any]:
        st = p.stat()
        key = f"{p}:{st.st_mtime_ns}:{st.st_size}"
        if key in self.cache:
            return self.cache[key]
        raw = p.read_bytes()
        bp.check_supported(p, raw)
        text = bp.decode_text(raw)
        parsed = bp.parse_transcript(text)
        d = None if parsed["samples"] == 0 else bp.analyse_parsed(parsed, name=p.name)
        out = {"text": text, "parsed": parsed, "d": d}
        self.cache[key] = out
        return out

    @staticmethod
    def capture_reason(p: Path) -> Optional[str]:
        sidecar = p.with_name(p.stem + ".capture_log.json")
        if sidecar.is_file():
            try:
                return json.loads(sidecar.read_text(encoding="utf-8")).get("reason")
            except (OSError, ValueError):
                return "capture_log.json unreadable"
        return None

    def summary(self, p: Path, group: str) -> Dict[str, Any]:
        item: Dict[str, Any] = {"id": self.ident(p), "file": p.name, "group": group,
                                "modified": datetime.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
                                "capture_reason": self.capture_reason(p),
                                "has_log": p.with_suffix(".capture_log.json").is_file()}
        try:
            a = self.analyse(p)
        except (ValueError, OSError) as exc:
            item.update(completion="NOT ANALYSED", problem=str(exc))
            return item
        d, parsed = a["d"], a["parsed"]
        if d is None:
            item.update(completion="NO DATA", samples=0, daq_errors=parsed["errors"],
                        provenance="SIMULATION" if parsed["simulation"] else "EXPERIMENTAL_DESCRIPTIVE")
            return item
        r = d.get("response") or {}
        item.update(completion=d["completion"], samples=d["samples"], rate_hz=d["rate_hz"],
                    declared_rate_hz=d["declared_rate_hz"], axis=d["axis"], tap_time_s=d["tap_time_s"],
                    taps=d["taps_detected"], candidate_hz=d.get("candidate_hz"), candidate_ratio=d.get("peak_ratio"),
                    candidate_accepted=d.get("peak_accepted"), peak_dynamic_g=r.get("peak_dynamic_g"),
                    rms_dynamic_g=r.get("rms_dynamic_g"), background_rms_g=r.get("background_rms_g"),
                    snr_rms_db=r.get("snr_rms_db"), firmware=d.get("firmware"),
                    provenance="SIMULATION" if d.get("simulation") or group == "SIMULATION demo"
                    else "EXPERIMENTAL_DESCRIPTIVE")
        return item

    def library(self, include_demo: bool, include_evidence: bool) -> List[Dict[str, Any]]:
        items = []
        for lab in LABELS:
            for p in sorted((self.recordings / lab).glob("*.txt"), key=lambda q: q.stat().st_mtime, reverse=True):
                items.append(self.summary(p, lab))
        extra = (self.recordings / "imported")
        if extra.is_dir():
            for p in sorted(extra.rglob("*.txt")):
                items.append(self.summary(p, "Imported"))
        if include_demo and self.demo.is_dir():
            for p in sorted(self.demo.rglob("*.txt")):
                items.append(self.summary(p, "SIMULATION demo"))
        if include_evidence:
            for sub, grp in (("genuine_trials", "Genuine trials (evidence)"), ("stationary_logs", "Historical SPI (11 Dec morning)"),
                             ("hardware_trials", "Hardware trials (copies)")):
                folder = self.evidence / sub
                if folder.is_dir():
                    for p in sorted(folder.rglob("*.txt")):
                        if p.name.lower() != "readme.txt":
                            items.append(self.summary(p, grp))
        return items

    def detail(self, p: Path) -> Dict[str, Any]:
        a = self.analyse(p)
        d, parsed = a["d"], a["parsed"]
        sim = bool(parsed["simulation"]) or self.demo.resolve() in p.resolve().parents
        base = {"id": self.ident(p), "file": p.name, "capture_reason": self.capture_reason(p),
                "provenance": "SIMULATION" if sim else "EXPERIMENTAL_DESCRIPTIVE",
                "validated": False, "experimental_frf": FRF_UNAVAILABLE}
        if d is None:
            base.update(completion="NO DATA", samples=0, daq_errors=parsed["errors"], begin=parsed["begin"],
                        end=parsed["end"], sensor_found=parsed["sensor_found"],
                        transcript_head="\n".join(a["text"].splitlines()[:40]))
            return base
        meta = {k: v for k, v in d.items() if k not in ("t", "x", "f", "amp", "transient")}
        t = d["t"]
        g = d["x"] * bp.G_PER_COUNT
        series = {"t": t.tolist(), "accel_g": g.tolist()}
        xyz = _xyz(a["text"])
        if xyz is not None and len(xyz[0]) == len(t):
            series.update(ax_g=(xyz[1] * bp.G_PER_COUNT).tolist(), ay_g=(xyz[2] * bp.G_PER_COUNT).tolist(),
                          az_g=(xyz[3] * bp.G_PER_COUNT).tolist())
        fx, fy = _downsample(np.asarray(d["f"]), np.asarray(d["amp"]))
        spectrum = {"f_hz": fx, "amp_g": fy, "basis": d["peak_basis"], "kind": "ACCELERATION RESPONSE SPECTRUM (not an FRF)"}
        tr = d.get("transient") or {}
        transient = ({"t_rel_s": tr["rel_t"].tolist(), "dyn_g": tr["dyn_g"].tolist()} if tr.get("available") else None)
        base.update(meta=meta, series=series, spectrum=spectrum, transient=transient,
                    peak_ratio_threshold=bp.PEAK_RATIO)
        return base

    # ------------------------------------------------------------------ capture job
    def start_capture(self, req: CaptureRequest) -> Dict[str, Any]:
        if req.label not in LABELS:
            raise _err(422, "BAD_LABEL", "Label must be Stationary, Reference or Modified.")
        if req.rate not in bp.RATES:
            raise _err(422, "BAD_RATE", f"Rate must be one of {bp.RATES}.")
        if not 3 <= req.seconds <= 15:
            raise _err(422, "BAD_SECONDS", "Seconds must be 3-15.")
        if req.axis not in ("x", "y", "z"):
            raise _err(422, "BAD_AXIS", "Axis must be x, y or z.")
        if not self.capture_lock.acquire(blocking=False):
            raise _err(409, "BUSY", "A recording is already running.")
        stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        name = f"{req.label}_{stamp}_{uuid.uuid4().hex[:6]}"
        raw = self.recordings / req.label / f"{name}.txt"
        self.job = {"state": "running", "phase": "opening port", "id": None, "raw": str(raw), "label": req.label,
                    "rate": req.rate, "seconds": req.seconds, "axis": req.axis, "port": req.port,
                    "expected_rows": req.rate * req.seconds, "started": time.time(), "log": None}
        threading.Thread(target=self._run_capture, args=(req, raw, name), daemon=True).start()
        return self.capture_status()

    def _run_capture(self, req: CaptureRequest, raw: Path, name: str) -> None:
        log: Dict[str, Any]
        try:
            try:
                with self.open_serial(req.port, req.baud, **({"no_reset": True} if req.no_reset else {})) as ser:
                    self.job["phase"] = "waiting 2 s for the board (it may reset when the port opens)"
                    time.sleep(2.0 if self.open_serial is self._open_serial else 0.0)
                    self.job["phase"] = "talking to firmware / recording"
                    log = bp.capture_stream(ser, req.seconds, req.axis, raw, rate=req.rate)
            except Exception as exc:  # port could not be opened
                log = dict(tool=bp.VERSION, reason=f"could not open {req.port}: {exc}", bytes=0, ended=False)
                if not raw.exists():
                    raw.write_bytes(b"")
            log.update(port=req.port, baud=req.baud, label=req.label, transcript=str(raw), web=LAB_VERSION, no_reset=req.no_reset)
            (raw.parent / f"{name}.capture_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
            self.job["phase"] = "analysing"
            self.job["log"] = {k: log.get(k) for k in ("reason", "ended", "rows", "firmware", "protocol", "config_ok",
                                                        "registers", "errors", "warnings", "rate_requested", "commands",
                                                        "init_attempts", "startup_banner", "no_reset")}
            self.job["id"] = self.ident(raw)
            self.job["summary"] = self.summary(raw, req.label)
            try:                                       # R4.1: every capture gets a report; failures get NO DATA
                rep_dir = self.exports / "reports" / name
                bp.report(raw, rep_dir, False, capture_log=log)
                rel = rep_dir.relative_to(self.exports).as_posix()
                self.job["report_url"] = f"/api/r4/exports/{rel}/report.html"
            except (OSError, ValueError) as exc:
                self.job["report_error"] = str(exc)
            self.job["state"] = "done"
        except Exception as exc:  # never leave the job hanging
            self.job.update(state="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            self.job["phase"] = "finished"
            self.job["finished"] = time.time()
            self.capture_lock.release()

    def capture_status(self) -> Dict[str, Any]:
        job = dict(self.job)
        if job.get("state") in ("running", "done", "failed") and job.get("raw"):
            rows, begin, end_line = 0, False, None
            try:
                for s in Path(job["raw"]).read_text(encoding="ascii", errors="replace").splitlines():
                    s = s.strip()
                    if s.startswith("BEGIN"):
                        begin = True
                    elif s.startswith("END "):
                        end_line = s
                    elif begin and end_line is None and (bp.ROW5.fullmatch(s) or bp.ROW3.fullmatch(s)):
                        rows += 1
            except OSError:
                pass
            job.update(rows_received=rows, begin_seen=begin, end_line=end_line,
                       elapsed_s=round((job.get("finished") or time.time()) - job["started"], 1))
            job.pop("raw", None)
        return job

    def sensor_check(self, req: CheckRequest) -> Dict[str, Any]:
        if self.capture_lock.locked():
            raise _err(409, "BUSY", "A recording is running on the port.")
        with self.cwd_lock:
            old = os.getcwd()
            os.chdir(self.base)
            try:
                if self.open_serial is self._open_serial:
                    res = bp.sensor_check(req.port, req.baud, no_reset=req.no_reset)
                else:
                    with self.open_serial(req.port, req.baud) as ser:
                        res = bp.sensor_check(req.port, req.baud, ser=ser)
            finally:
                os.chdir(old)
        tp = Path(res["transcript"])
        tp = tp if tp.is_absolute() else self.base / tp
        text = tp.read_text(encoding="ascii", errors="replace")
        fresh = res.get("fresh_reply") or ""                 # judge the fresh reply to "i", not the boot banner
        firmware = next((s.strip()[2:] for s in fresh.splitlines() if s.strip().startswith("# WingGuard")), None)
        address = next((s.strip() for s in fresh.splitlines()
                        if s.strip().startswith(("# ADXL345 found", "# accelerometer NOT found"))), None)
        scan = next((s.strip() for s in fresh.splitlines() if s.strip().startswith("# i2c scan")), None)
        expected = next((bp.kv(s) for s in fresh.splitlines() if s.strip().startswith("# expected")), {})
        return dict(res, firmware=firmware, sensor_line=address, scan_line=scan, expected=expected,
                    reply=bp.clean_startup_noise(text)[-4000:], passive_commands_sent=["i"] * len(res.get("attempts") or [1]))

    # ------------------------------------------------------------------ comparison / reports
    def compare(self, req: CompareRequest) -> Dict[str, Any]:
        refs = [self.resolve(i) for i in req.reference]
        mods = [self.resolve(i) for i in req.modified]
        # Reject mixed/synthetic inputs in the experimental comparison. The CMD demo remains separate.
        seen = set()
        for path in refs + mods:
            raw = path.read_bytes()
            try:
                parsed = bp.parse_transcript(bp.decode_text(raw))
            except (ValueError, OverflowError) as exc:
                raise _err(422, "INVALID_TRIAL", str(exc)) from exc
            if parsed["samples"]:
                digest = hashlib.sha256(parsed["t_us"].tobytes() + parsed["accel"].tobytes()).digest()
                if digest in seen:
                    raise _err(422, "DUPLICATE", "Identical time and acceleration rows cannot count as independent trials. Select each trial once.")
                seen.add(digest)
            if self.demo.resolve() in path.parents or parsed["simulation"]:
                raise _err(422, "SIMULATION", "Use the separate CMD simulation demo for synthetic comparisons.")
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        out = self.exports / "comparisons" / stamp
        result = bp.compare(refs, mods, out, False, mass_g=req.mass_g, setup=req.setup)
        plots = {"Reference": [], "Modified": []}
        for group, files in (("Reference", refs), ("Modified", mods)):
            for p in files:
                try:
                    d = self.analyse(p)["d"]
                except (ValueError, OSError):
                    d = None
                if not d:
                    continue
                tr = d.get("transient") or {}
                fx, fy = _downsample(np.asarray(d["f"]), np.asarray(d["amp"]), 1500)
                plots[group].append({"file": p.name, "f_hz": fx, "amp_g": fy, "candidate_hz": d.get("candidate_hz"),
                                     "candidate_ratio": d.get("peak_ratio"), "accepted": d.get("peak_accepted"),
                                     "t_rel_s": tr["rel_t"].tolist() if tr.get("available") else None,
                                     "dyn_g": tr["dyn_g"].tolist() if tr.get("available") else None})
        rel = out.relative_to(self.exports).as_posix()
        return {"result": result, "plots": plots, "report_url": f"/api/r4/exports/{rel}/compare_report.html",
                "zip_url": f"/api/r4/exports-zip/{rel}", "experimental_frf": FRF_UNAVAILABLE,
                "provenance": "EXPERIMENTAL_DESCRIPTIVE" if not result.get("simulation_recordings_used") else "INCLUDES SIMULATION",
                "validated": False}

    def report(self, req: ReportRequest) -> Dict[str, Any]:
        p = self.resolve(req.id)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        out = self.exports / "reports" / f"{stamp}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', p.stem)[:50]}"
        bp.report(p, out, False)
        rel = out.relative_to(self.exports).as_posix()
        return {"report_url": f"/api/r4/exports/{rel}/report.html", "zip_url": f"/api/r4/exports-zip/{rel}"}

    def export_file(self, rel: str) -> Path:
        p = (self.exports / rel).resolve()
        if self.exports.resolve() not in p.parents or not p.is_file():
            raise _err(404, "NOT_FOUND", "Export not found.")
        return p

    def export_zip(self, rel: str) -> bytes:
        folder = (self.exports / rel).resolve()
        if self.exports.resolve() not in folder.parents or not folder.is_dir():
            raise _err(404, "NOT_FOUND", "Export folder not found.")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(folder.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(folder).as_posix())
        return buf.getvalue()

    def import_serial_monitor(self, name: str, data: bytes, label: str) -> List[Dict[str, Any]]:
        if label not in LABELS:
            raise _err(422, "BAD_LABEL", "Label must be Stationary, Reference or Modified.")
        tmp = self.exports / "uploads" / f"{uuid.uuid4().hex[:8]}_{re.sub(r'[^A-Za-z0-9_.()-]+', '_', Path(name).name)[:60]}"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(data)
        try:
            files = bp.import_serial_monitor(tmp, self.recordings / label)
        except bp.UnsupportedFormat as exc:
            raise _err(415, "UNSUPPORTED_FORMAT", str(exc)) from exc
        if not files:
            raise _err(422, "NO_RECORDING", "No BEGIN line in this Serial Monitor file: nothing was recorded "
                                            "(the original is kept in the recordings folder).")
        # The original importer starts each block at the most recent WingGuard banner.
        # Retain explicit simulation provenance even when it precedes that banner.
        if re.search(r"(?im)^\s*(?:\d[\d:.]*\s*->\s*)?# SIMULATION", bp.decode_text(data)):
            for f in files:
                f.write_bytes(b"# SIMULATION - imported simulator session\n" + f.read_bytes())
        return [self.summary(f, label) for f in files]

    def import_file(self, name: str, data: bytes, label: str) -> Dict[str, Any]:
        if label not in LABELS:
            raise _err(422, "BAD_LABEL", "Label must be Stationary, Reference or Modified.")
        if len(data) > bp.MAX_BYTES:
            raise _err(413, "TOO_LARGE", "File exceeds 4 MB.")
        try:
            bp.check_supported(Path(name), data)
        except bp.UnsupportedFormat as exc:
            raise _err(415, "UNSUPPORTED_FORMAT", str(exc)) from exc
        try:
            parsed = bp.parse_transcript(bp.decode_text(data))
        except (ValueError, OverflowError) as exc:
            raise _err(422, "INVALID_TRIAL", str(exc)) from exc
        if not (parsed["samples"] or parsed["begin"] or parsed["errors"] or parsed["firmware"] or parsed["sensor_found"] is not None):
            raise _err(422, "UNRECOGNIZED", "No WingGuard markers or supported sample rows. Use the Serial Monitor option for timestamped lines.")
        safe = re.sub(r"[^A-Za-z0-9_.()-]+", "_", Path(name).name)[:80] or "recording.txt"
        if not safe.lower().endswith((".txt", ".csv", ".log")):
            safe += ".txt"
        dest = self.recordings / label / f"imported_{datetime.datetime.now().strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:6]}_{safe}"
        if dest.suffix.lower() != ".txt":
            dest = dest.with_suffix(dest.suffix + ".txt")
        with open(dest, "xb") as fh:                       # exact bytes, never overwrite
            fh.write(data)
        return self.summary(dest, label)


def register_lab_routes(app: FastAPI, ui_dist: Path, base: Optional[Path] = None) -> Lab:
    lab = Lab(Path(base or os.environ.get("WINGGUARD_LAB_DIR") or REPO_ROOT))
    app.state.lab = lab

    @app.get("/wing.svg")
    def wing_projection():
        return FileResponse(Path(ui_dist) / "wing.svg", media_type="image/svg+xml")

    @app.get("/lab")
    def lab_page():
        return RedirectResponse("/#acquisition")

    # Serve read-only historical reports, never the repository or arbitrary file paths.
    for route, folder in (("/evaluation_reports", "evaluation_reports"),
                          ("/evidence/offline_verification_R3", "evidence/offline_verification_R3"),
                          ("/evidence/evaluation_reports_R3.2", "evidence/evaluation_reports_R3.2")):
        if (REPO_ROOT / folder).is_dir():
            app.mount(route, StaticFiles(directory=REPO_ROOT / folder, html=True))

    @app.get("/api/r4/recording/log")
    def recording_log(id: str):
        raw = lab.resolve(id)
        log = raw.with_suffix(".capture_log.json").resolve()
        if raw.parent != log.parent or not log.is_file():
            raise _err(404, "NO_LOG", "This recording has no capture log.")
        return FileResponse(log, media_type="application/json", filename=log.name)

    @app.get("/api/r4/status")
    def status() -> Dict[str, Any]:
        try:
            import serial  # noqa: F401
            pyserial = True
        except ImportError:
            pyserial = False
        return {"lab": LAB_VERSION, "analysis": bp.VERSION, "pyserial": pyserial, "rates": list(bp.RATES),
                "labels": list(LABELS), "peak_ratio_threshold": bp.PEAK_RATIO, "default_baud": bp.DEFAULT_BAUD,
                "recordings_dir": str(lab.recordings), "exports_dir": str(lab.exports),
                "experimental_frf": FRF_UNAVAILABLE, "actuator_controls": False,
                "validated_results": "none: all experimental results are descriptive"}

    @app.get("/api/r4/frf")
    def frf() -> Dict[str, Any]:
        return FRF_UNAVAILABLE

    @app.get("/api/r4/ports")
    def ports() -> Dict[str, Any]:
        out = []
        try:
            from serial.tools import list_ports
            for p in list_ports.comports():
                desc = p.description or ""
                out.append({"device": p.device, "description": desc, "likely_esp32": "CP210" in desc or "CH340" in desc})
        except ImportError:
            return {"pyserial": False, "ports": []}
        return {"pyserial": True, "ports": out,
                "note": "Listing a port does not prove the firmware or sensor works: run the sensor check."}

    @app.post("/api/r4/check")
    def check(req: CheckRequest) -> Dict[str, Any]:
        return lab.sensor_check(req)

    @app.post("/api/r4/capture", status_code=202)
    def capture(req: CaptureRequest) -> Dict[str, Any]:
        return lab.start_capture(req)

    @app.get("/api/r4/capture/status")
    def capture_status() -> Dict[str, Any]:
        return lab.capture_status()

    @app.get("/api/r4/recordings")
    def recordings(demo: bool = False, evidence: bool = False) -> Dict[str, Any]:
        return {"recordings": lab.library(demo, evidence), "peak_ratio_threshold": bp.PEAK_RATIO}

    @app.get("/api/r4/recording")
    def recording(id: str) -> Dict[str, Any]:
        p = lab.resolve(id)
        try:
            return lab.detail(p)
        except bp.UnsupportedFormat as exc:
            raise _err(415, "UNSUPPORTED_FORMAT", str(exc)) from exc
        except ValueError as exc:
            raise _err(422, "NOT_ANALYSABLE", str(exc)) from exc

    @app.get("/api/r4/recording/raw")
    def recording_raw(id: str):
        p = lab.resolve(id)
        return FileResponse(p, media_type="text/plain", filename=p.name)

    @app.post("/api/r4/import")
    async def import_recording(file: UploadFile = File(...), label: str = Form("Reference"),
                               kind: str = Form("recording")) -> Dict[str, Any]:
        data = await file.read(bp.MAX_BYTES + 1)
        if len(data) > bp.MAX_BYTES:
            raise _err(413, "TOO_LARGE", "File exceeds 4 MB.")
        if Path(file.filename or "").suffix.lower() not in (".txt", ".csv", ".log"):
            raise _err(415, "UNSUPPORTED_FORMAT", "Unsupported file format. This is NOT a sensor failure. Use raw TXT, CSV or LOG. PDFs and images cannot be analysed.")
        if kind == "serial_monitor":
            items = lab.import_serial_monitor(file.filename or "serial_monitor.txt", data, label)
            return {"imported": items, "file": ", ".join(i["file"] for i in items), "group": label,
                    "completion": ", ".join(str(i.get("completion")) for i in items)}
        return lab.import_file(file.filename or "recording.txt", data, label)

    @app.post("/api/r4/compare")
    def compare(req: CompareRequest) -> Dict[str, Any]:
        return lab.compare(req)

    @app.post("/api/r4/report")
    def report(req: ReportRequest) -> Dict[str, Any]:
        try:
            return lab.report(req)
        except bp.UnsupportedFormat as exc:
            raise _err(415, "UNSUPPORTED_FORMAT", str(exc)) from exc

    @app.get("/api/r4/exports/{rel:path}")
    def export_file(rel: str):
        p = lab.export_file(rel)
        media = "text/html" if p.suffix == ".html" else ("application/json" if p.suffix == ".json" else "text/plain")
        return FileResponse(p, media_type=media)

    @app.get("/api/r4/exports-zip/{rel:path}")
    def export_zip(rel: str):
        data = lab.export_zip(rel)
        return Response(data, media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{Path(rel).name}.zip"'})

    return lab
