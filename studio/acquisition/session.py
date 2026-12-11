"""WG3-1.0 atomic acquisition session manager (D04, D06, Residual WG-D014, WG-D015, A01).

Guarantees:
- Retains exact WG3-1.0 serial handshake and line protocol unchanged.
- Automatically distinguishes genuine `pyserial` hardware transports (`serial.*`)
  from mock/in-memory transports (`FakeSerial`, etc.): non-hardware transports are
  ALWAYS classified `source="synthetic_mock"`, `origin="simulated"`, `synthetic_fixture=True`
  regardless of caller flags (Residual WG-D014).
- Exclusive port/destination reservation lock prevents concurrent client races.
- Stages CSV, sidecar JSON, and serial transcript inside a unique staging directory
  on the same volume; writes manifest.json LAST with committed=True and SHA-256 digests
  for all three evidence files before atomic promotion.
- Note: Local metadata and SHA-256 checksums establish internal byte consistency,
  NOT independent cryptographic proof of physical hardware authenticity.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

HEADER = "time_us,accel_counts,ax_counts,ay_counts,az_counts"
INFO_RE = re.compile(
    r"^INFO WG3-1\.0 sensor=ADXL345 devid=E5 odr=400 full_res=1 range_g=16 axis=z baud=921600$"
)
END_RE = re.compile(r"^END samples=(\d+) overrun=(\d+) devid=E5$")

RAIL_NEAR = 4090
RAIL_HARD = 4095


class ConflictError(RuntimeError):
    """Raised on port lock contention or conflicting request_id reuse (HTTP 409 equivalent)."""


class CancelledError(RuntimeError):
    """Raised when an active acquisition session is cancelled."""


@dataclass
class CaptureOutcome:
    state: str  # "committed" | "failed" | "cancelled" | "interrupted"
    session_id: str
    destination: Path
    manifest_path: Optional[Path]
    metadata: Optional[Dict[str, Any]]
    raw_sha256: Optional[str]
    sample_count: int
    rail_hits_by_axis: Dict[str, int] = field(default_factory=dict)
    reason: Optional[str] = None


def is_genuine_pyserial_transport(ser: Any) -> bool:
    """Return True ONLY for an authentic pyserial hardware serial transport (Residual WG-D014)."""
    mod = getattr(type(ser), "__module__", "")
    return bool(
        mod.startswith("serial.")
        and hasattr(ser, "port")
        and hasattr(ser, "baudrate")
        and hasattr(ser, "is_open")
    )


class _PortLockRegistry:
    """Process-local + lockfile-backed exclusive port/output lock (D06)."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._active_ports: set[str] = set()
        self._active_dests: set[str] = set()
        self._requests: Dict[str, Dict[str, Any]] = {}

    def acquire(self, port_key: str, dest_key: str) -> None:
        with self._guard:
            if port_key in self._active_ports:
                raise ConflictError(f"Port '{port_key}' is currently occupied by another active session")
            if dest_key in self._active_dests:
                raise ConflictError(f"Destination '{dest_key}' is currently reserved by another active session")
            self._active_ports.add(port_key)
            self._active_dests.add(dest_key)

    def release(self, port_key: str, dest_key: str) -> None:
        with self._guard:
            self._active_ports.discard(port_key)
            self._active_dests.discard(dest_key)

    def check_or_register_request(self, request_id: str, fingerprint: str) -> Optional[CaptureOutcome]:
        with self._guard:
            entry = self._requests.get(request_id)
            if entry is None:
                self._requests[request_id] = {"fingerprint": fingerprint, "outcome": None}
                return None
            if entry["fingerprint"] != fingerprint:
                raise ConflictError(f"request_id '{request_id}' reused with different parameters")
            return entry["outcome"]

    def record_outcome(self, request_id: str, outcome: CaptureOutcome) -> None:
        with self._guard:
            if request_id in self._requests:
                self._requests[request_id]["outcome"] = outcome


GLOBAL_REGISTRY = _PortLockRegistry()


def receive_atomic(
    ser: Any,
    seconds: int,
    destination: Path,
    condition: str,
    operator: str,
    specimen: str,
    kind: str,
    *,
    port_name: str = "serial",
    setup_id: Optional[str] = None,
    setup_revision: str = "rev-1",
    mode_label: Optional[str] = None,
    stationary_trial_id: Optional[str] = None,
    synthetic_fixture: bool = False,
    request_id: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    progress_callback: Optional[Callable[[int, float, Optional[tuple[int, int, int, int, int]]], None]] = None,
    clock=time.monotonic,
    registry: _PortLockRegistry = GLOBAL_REGISTRY,
    write_json_fn=None,
) -> CaptureOutcome:
    """Acquire WG3-1.0 stream with atomic staging, per-axis rail audit, and manifest-last commit."""
    if not isinstance(seconds, int) or not (3 <= seconds <= 15):
        raise ValueError("seconds must be an integer between 3 and 15")
    if not str(operator).strip() or not str(specimen).strip():
        raise ValueError("operator and specimen/setup ID must be non-empty")
    if not str(setup_revision).strip():
        raise ValueError("setup_revision must be non-empty")
    if kind not in ("stationary", "tap"):
        raise ValueError(f"Invalid kind '{kind}'; must be 'stationary' or 'tap'")

    destination = Path(destination)
    if destination.suffix.lower() != ".csv":
        raise ValueError("destination must end in .csv")

    # Residual WG-D014: Any non-pyserial mock/in-memory transport is ALWAYS classified synthetic/simulated
    genuine_hw = is_genuine_pyserial_transport(ser)
    is_synth = bool(synthetic_fixture) or (not genuine_hw)
    transport_class = f"{type(ser).__module__}.{type(ser).__name__}"

    dest_parent = destination.parent
    dest_parent.mkdir(parents=True, exist_ok=True)
    dest_key = str(destination.resolve())
    session_id = str(uuid.uuid4())

    req_fp = hashlib.sha256(
        json.dumps(
            {
                "port": port_name,
                "seconds": seconds,
                "dest": dest_key,
                "condition": condition,
                "operator": operator,
                "specimen": specimen,
                "setup_revision": setup_revision,
                "kind": kind,
                "synthetic_fixture": is_synth,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    if request_id is not None:
        existing = registry.check_or_register_request(request_id, req_fp)
        if existing is not None:
            return existing

    registry.acquire(port_name, dest_key)
    lock_file = destination.with_suffix(".lock")
    try:
        try:
            fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, session_id.encode("ascii"))
            os.close(fd)
        except FileExistsError as exc:
            raise ConflictError(f"Destination '{destination.name}' is locked by another process") from exc

        partial_final = destination.with_suffix(".partial")
        log_final = destination.with_suffix(".serial.txt")
        meta_final = destination.with_suffix(".json")
        manifest_final = destination.with_suffix(".manifest.json")

        if any(p.exists() for p in (destination, partial_final, log_final, meta_final, manifest_final)):
            raise ValueError("Output exists; choose a new trial ID.")

        stage_dir = dest_parent / f".staging_{destination.stem}_{session_id[:8]}"
        stage_dir.mkdir(parents=True, exist_ok=False)
        stage_partial = stage_dir / destination.with_suffix(".partial").name
        stage_meta = stage_dir / meta_final.name
        stage_log = stage_dir / log_final.name
        stage_manifest = stage_dir / manifest_final.name

        lines: List[str] = []
        rows: List[tuple[int, int, int, int, int]] = []
        status: Optional[str] = None
        end_match = None
        rail_hits = {"ax_counts": 0, "ay_counts": 0, "az_counts": 0}
        committed = False
        t_start = clock()

        def next_line() -> str:
            raw = ser.readline()
            if not raw:
                return ""
            line = raw.decode("ascii", errors="replace").strip()
            lines.append(line)
            return line

        try:
            ser.reset_input_buffer()
            ser.write(b"i\n")
            ser.flush()
            deadline = clock() + 5.0
            while clock() < deadline:
                if cancel_event is not None and cancel_event.is_set():
                    raise CancelledError("Acquisition cancelled during handshake")
                line = next_line()
                if INFO_RE.fullmatch(line):
                    status = line
                    break
            if status is None:
                raise ValueError("WG3-1.0 ADXL345 configuration not confirmed. Check firmware/wiring.")

            ser.write(f"r {seconds}\n".encode("ascii"))
            ser.flush()
            deadline = clock() + seconds + 8.0
            started = False
            header_seen = False

            with stage_partial.open("x", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(HEADER.split(","))
                while clock() < deadline:
                    if cancel_event is not None and cancel_event.is_set():
                        raise CancelledError("Acquisition cancelled during recording")
                    line = next_line()
                    if not line:
                        continue
                    if line.startswith("ERROR"):
                        raise ValueError(line)
                    if line.startswith("BEGIN "):
                        if started or line != f"BEGIN seconds={seconds} odr=400 axis=z":
                            raise ValueError("Unexpected BEGIN")
                        started = True
                        continue
                    if not started:
                        continue
                    if line == HEADER:
                        if header_seen:
                            raise ValueError("Repeated header")
                        header_seen = True
                        continue
                    if line.startswith("END "):
                        end_match = END_RE.fullmatch(line)
                        break
                    if not header_seen:
                        raise ValueError("Missing CSV header")
                    try:
                        row = tuple(map(int, line.split(",")))
                    except ValueError as exc:
                        raise ValueError("Malformed serial row: " + line) from exc
                    if len(row) != 5 or row[1] != row[4] or any(abs(x) > 4096 for x in row[1:]):
                        raise ValueError("Unexpected sample format/range")
                    if row[0] < 0 or row[0] > seconds * 1_000_000 or (rows and row[0] <= rows[-1][0]):
                        raise ValueError("Invalid timestamp")
                    if abs(row[2]) >= RAIL_NEAR:
                        rail_hits["ax_counts"] += 1
                    if abs(row[3]) >= RAIL_NEAR:
                        rail_hits["ay_counts"] += 1
                    if abs(row[4]) >= RAIL_NEAR:
                        rail_hits["az_counts"] += 1
                    writer.writerow(row)
                    rows.append(row)
                    if progress_callback is not None and (len(rows) % 20 == 0):
                        progress_callback(len(rows), max(0.0, clock() - t_start), row)

            if not end_match or not header_seen or int(end_match[1]) != len(rows) or len(rows) < seconds * 400 * 0.85:
                raise ValueError("Incomplete acquisition; retain .partial and serial log.")
            if int(end_match[2]) != 0:
                raise ValueError("Sensor overrun reported; repeat test.")
            if len(rows) < 2:
                raise ValueError("Too few samples")

            span_us = rows[-1][0] - rows[0][0]
            fs = (len(rows) - 1) * 1e6 / span_us
            if not (360.0 <= fs <= 440.0) or span_us < seconds * 1e6 * 0.95:
                raise ValueError("Unexpected sample rate or duration")

            csv_bytes = stage_partial.read_bytes()
            raw_sha256 = hashlib.sha256(csv_bytes).hexdigest()

            metadata: Dict[str, Any] = {
                "source": "synthetic_mock" if is_synth else "live_serial",
                "origin": "simulated" if is_synth else "team_measured",
                "synthetic_fixture": is_synth,
                "transport_class": transport_class,
                "firmware": "WG3-1.0",
                "capture_id": session_id,
                "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "condition": condition,
                "operator": operator,
                "specimen": specimen,
                "setup_id": setup_id or specimen,
                "setup_revision": setup_revision,
                "kind": kind,
                "seconds": seconds,
                "sample_count": len(rows),
                "firmware_overrun": int(end_match[2]),
                "effective_fs": fs,
                "sha256": raw_sha256,
                "configuration": status,
                "rail_hits_by_axis": rail_hits,
                "integrity_note": "Local metadata and SHA-256 verify internal byte consistency, not independent proof of physical authenticity.",
            }
            if mode_label:
                metadata["mode_label"] = mode_label
            if stationary_trial_id:
                metadata["stationary_trial_id"] = stationary_trial_id

            json_text = json.dumps(metadata, indent=2, sort_keys=True)
            if write_json_fn is not None:
                write_json_fn(stage_meta, json_text)
            else:
                stage_meta.write_text(json_text, encoding="utf-8")

            log_text = "\n".join(lines) + "\n"
            stage_log.write_text(log_text, encoding="utf-8")

            manifest = {
                "schema_version": "1.0",
                "session_id": session_id,
                "committed": True,
                "committed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "raw_file": destination.name,
                "raw_sha256": raw_sha256,
                "metadata_file": meta_final.name,
                "metadata_sha256": hashlib.sha256(stage_meta.read_bytes()).hexdigest(),
                "serial_file": log_final.name,
                "serial_sha256": hashlib.sha256(stage_log.read_bytes()).hexdigest(),
                "sample_count": len(rows),
                "synthetic_fixture": is_synth,
                "transport_class": transport_class,
            }
            stage_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

            os.replace(stage_meta, meta_final)
            os.replace(stage_log, log_final)
            os.replace(stage_partial, destination)
            os.replace(stage_manifest, manifest_final)
            committed = True

            outcome = CaptureOutcome(
                state="committed",
                session_id=session_id,
                destination=destination,
                manifest_path=manifest_final,
                metadata=metadata,
                raw_sha256=raw_sha256,
                sample_count=len(rows),
                rail_hits_by_axis=rail_hits,
            )
            if request_id is not None:
                registry.record_outcome(request_id, outcome)
            return outcome

        except Exception:
            if not committed:
                if stage_partial.exists() and not partial_final.exists():
                    try:
                        os.replace(stage_partial, partial_final)
                    except OSError:
                        pass
                try:
                    log_final.write_text("\n".join(lines) + "\n", encoding="utf-8")
                except OSError:
                    pass
                for p in (destination, manifest_final):
                    if p.exists():
                        try:
                            p.unlink()
                        except OSError:
                            pass
            raise
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
    finally:
        if lock_file.exists():
            try:
                lock_file.unlink()
            except OSError:
                pass
        registry.release(port_name, dest_key)
