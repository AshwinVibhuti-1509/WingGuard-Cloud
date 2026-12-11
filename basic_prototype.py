"""WingGuard Basic Prototype R2 - passive capture and offline diagnostic reports.

Workflow: ADXL345 -> ESP32 (DAQ 1.1, or the WG3-1.0 R1/R1a diagnostic sketch) -> serial -> this program
          -> raw transcript + CSV -> acceleration-time plot -> spectrum -> descriptive reference/modified comparison.

Rules this program keeps:
  * Never WG3-qualified. The strict Studio validation (studio/...) is untouched and stays the only qualified path.
  * Raw serial bytes are written to disk unchanged as they arrive. Nothing is ever added to a transcript: no END
    line, no timestamp, no sample. Why a capture ended is written to a separate capture_log.json.
  * Partial recordings stay usable for diagnosis but are labelled PARTIAL. Zero-sample recordings get an explicit
    NO DATA report instead of being hidden.
  * Only passive commands are sent (i, rate 400, axis <x|y|z>, r <seconds>, s). Never tap, servo, auto or actuators.
  * A spectrum peak is descriptive. It is called a tap-response frequency only when a tap was detected; stationary
    or no-tap recordings are never used in a reference/modified comparison.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import html
import json
import math
import re
import sys
import time
import uuid
import webbrowser
from pathlib import Path

import numpy as np

VERSION = "WingGuard Basic Prototype R4.1-final (2026-12-11)"
DEFAULT_BAUD = 921600
RATES = (25, 50, 100, 200, 400)
G_PER_COUNT = 0.0039            # ADXL345 full resolution, +-16 g (DATA_FORMAT 0x0B in both firmwares)
MAX_BYTES = 4_000_000
ROW3 = re.compile(r"\s*(\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*")                                  # DAQ 1.1
ROW5 = re.compile(r"\s*(\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*")      # WG3-1.0 R1/R1a
HEADER = "time_us,hammer_counts,accel_counts"
HEADER5 = "time_us,accel_counts,ax_counts,ay_counts,az_counts"
INFO_PREFIXES = ("#", "INFO", "OK", "WARN", "READY", "COMMANDS", "===", "SPI_HZ", "DEVID", "DATA_FORMAT", "BW_RATE",
                 "POWER_CTL", "FIFO_CTL", "INT_ENABLE", "INT_SOURCE", "CONFIG_OK", "hammer:")
DEFAULT_FMIN, DEFAULT_FMAX = 3.0, 180.0
PEAK_RATIO = 6.0               # peak / median amplitude; random noise alone reaches about 3.5-4.5 here


INIT_ATTEMPTS = 3                   # bounded sensor initialisation: fresh "i" replies (firmware re-detects each time)
INIT_RETRY_GAP_S = 1.0              # pause between attempts
INIT_QUIET_S = 0.6                  # boot output must be silent this long before the first "i"
INIT_SETTLE_MAX_S = 4.0             # ... but never wait longer than this
RESPONSE_WINDOW_S = 0.25            # descriptive response window, starting at the detected excitation
BASELINE_WINDOW_S = (-0.5, -0.05)   # pre-excitation baseline, relative to the detected excitation
UNSUPPORTED_SIGNATURES = ((b"%PDF", "PDF"), (b"PK\x03\x04", "ZIP / Office file (xlsx, docx)"),
                          (b"\x89PNG", "PNG image"), (b"\xff\xd8\xff", "JPEG image"),
                          (b"\xd0\xcf\x11\xe0", "old Office file (xls, doc)"))
UNSUPPORTED_SUFFIXES = {".pdf": "PDF", ".xlsx": "Excel workbook", ".xls": "Excel workbook", ".docx": "Word document",
                        ".doc": "Word document", ".png": "PNG image", ".jpg": "JPEG image", ".jpeg": "JPEG image",
                        ".zip": "ZIP archive", ".pptx": "PowerPoint file"}


class UnsupportedFormat(ValueError):
    """The file is not a text recording (for example a PDF). This is a file-type problem, not a sensor failure."""


# R4.1: genuine ESP32 transcripts may begin with binary start-up bytes (boot ROM text at another baud rate, NULs).
# A file is a recording if it carries WingGuard transcript markers; binary bytes alone do not make it "unsupported".
_STRONG_MARKERS = (b"# WingGuard", b"BEGIN rate=", b"BEGIN seconds=", b"END samples=", b"accelerometer NOT found",
                   b"INFO WG3", b"# ADXL345 found", b"ERROR no new samples", b"ERROR no data-ready", b"# config_ok=")
_ROW_BYTES = re.compile(rb"(?m)^\s*\d+\s*,\s*-?\d+\s*,\s*-?\d+(\s*,\s*-?\d+\s*,\s*-?\d+)?\s*\r?$")


def looks_like_transcript(raw):
    """True when the bytes contain WingGuard serial-transcript markers or at least 10 numeric sample rows."""
    if any(m in raw for m in _STRONG_MARKERS):
        return True
    return len(_ROW_BYTES.findall(raw[:200000])) >= 10


def _looks_utf16(raw):
    """A real UTF-16 text file (Notepad 'Unicode'): BOM and, for ASCII text, every second byte is NUL."""
    if not raw.startswith((b"\xff\xfe", b"\xfe\xff")) or len(raw) < 8:
        return False
    body = raw[2:202]
    zeros = body[1::2] if raw.startswith(b"\xff\xfe") else body[0::2]
    return len(zeros) > 0 and zeros.count(0) >= 0.8 * len(zeros)


def check_supported(path, raw):
    """Raise UnsupportedFormat for PDFs, images, Office files and other binary files that are not recordings.
    Rules (R4.1): a PDF/image/Office/ZIP file extension is always refused; a PDF/image/Office/ZIP signature at the
    start is refused unless the file is a .txt/.csv/.log carrying strong WingGuard transcript markers; any other
    binary content (NUL bytes, mostly non-text) is refused only when no transcript markers are present."""
    name = Path(path).name
    kind = UNSUPPORTED_SUFFIXES.get(Path(path).suffix.lower())
    is_transcript = None
    if kind is None:
        sig = next((nm for sg, nm in UNSUPPORTED_SIGNATURES if raw.startswith(sg)), None)
        if sig:
            is_transcript = looks_like_transcript(raw)
            if not (Path(path).suffix.lower() in (".txt", ".csv", ".log") and is_transcript):
                kind = sig
    if kind is None and raw and not _looks_utf16(raw):
        head = raw[:4096]
        nontext = sum(1 for b in head if b < 9 or 13 < b < 32 or b == 127)
        if b"\x00" in head or nontext > 0.30 * len(head):
            if is_transcript is None:
                is_transcript = looks_like_transcript(raw)
            if not is_transcript:
                kind = "binary file"
    if kind:
        raise UnsupportedFormat(f"Unsupported file format ({kind}): {name}. This is NOT a sensor failure. "
                                "Import the original .txt (or .csv) recording saved by the capture program, not a "
                                "PDF, printout, spreadsheet or image.")


_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]")
_LINE_MARKERS = ("# WingGuard", "# ADXL345", "# accelerometer", "# i2c scan", "# registers", "# expected",
                 "# config_ok", "# bus=", "# rate", "# axis", "# data-ready", "# passive", "# commands", "# sensor=",
                 "INFO WG3", "BEGIN rate=", "BEGIN seconds=", "END samples=", "ERROR ", "WARN ", "time_us,",
                 "COMMANDS")


def clean_startup_noise(text):
    """Analysis copy only (raw bytes are kept unchanged on disk). A line that contains control or undecodable bytes
    keeps the text from its first transcript marker onwards (e.g. boot noise glued to '# WingGuard I2C DAQ 2.0');
    a contaminated line without a marker is kept with the bad bytes shown as '?', so the parser counts it as
    unrecognised instead of turning it into a sample. Clean lines are untouched; sample values are never edited."""
    out = []
    for line in text.split("\n"):
        if not _CONTROL.search(line):
            out.append(line)
            continue
        visible = _CONTROL.sub("", line)
        pos = [visible.find(m) for m in _LINE_MARKERS if visible.find(m) >= 0]
        if pos:
            out.append(visible[min(pos):])
        elif visible.strip():
            out.append(_CONTROL.sub("?", line))
    return "\n".join(out)


def decode_text(raw):
    if _looks_utf16(raw):                                     # Notepad "Unicode" (UTF-16) save
        return raw.decode("utf-16", errors="replace")
    return clean_startup_noise(raw.decode("utf-8-sig", errors="replace"))


def kv(line):
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


# ============================================================================ parsing (no repairs, no inventions)
def parse_transcript(text):
    """Split a transcript or CSV into what is actually in it. Raises ValueError only for ambiguous structure."""
    if len(text) > MAX_BYTES:
        raise ValueError("File exceeds 4 MB.")
    lines = [s.strip().lstrip("\ufeff") for s in text.splitlines() if s.strip()]
    begins = [i for i, s in enumerate(lines) if s.startswith("BEGIN")]
    ends = [i for i, s in enumerate(lines) if s.startswith("END ")]
    if len(begins) > 1 or len(ends) > 1 or (ends and (not begins or ends[0] < begins[0])):
        raise ValueError("Provide exactly one independent recording per file; do not concatenate trials.")
    p = {"lines": len(lines), "begin": kv(lines[begins[0]]) if begins else None,
         "end": kv(lines[ends[0]]) if ends else None, "firmware": None, "sensor_found": None,
         "errors": [s for s in lines if s.startswith(("ERROR", "ERR "))], "format": None,
         "malformed": 0, "malformed_examples": [],
         "simulation": any(s.upper().startswith("# SIMULATION") for s in lines[:20]),
         "registers": None, "config_ok": None}
    for s in lines:
        if s.startswith("# registers "):
            p["registers"] = kv(s)
        elif s.startswith("# config_ok="):
            p["config_ok"] = s.endswith("=1")
        if s.startswith(("# WingGuard DAQ", "# WingGuard I2C DAQ")) and p["firmware"] is None:
            p["firmware"] = s[2:].strip()
        elif s.startswith("INFO WG3") and p["firmware"] is None:
            p["firmware"] = s.split()[1] + " (WG3 diagnostic sketch)"
        if s.startswith("# ADXL345 found") or ("sensor=ADXL345" in s and s.startswith("INFO")):
            p["sensor_found"] = True
        if "NOT found" in s or "sensor=NOT_FOUND" in s:
            p["sensor_found"] = False
    start = begins[0] + 1 if begins else 0
    stop = ends[0] if ends else len(lines)
    rows3, rows5 = [], []
    for s in lines[start:stop]:
        flat = s.replace(" ", "").lower()
        if flat in (HEADER, HEADER5):
            continue
        m5 = ROW5.fullmatch(s)
        m3 = None if m5 else ROW3.fullmatch(s)
        if m5:
            rows5.append(tuple(map(int, m5.groups())))
        elif m3:
            rows3.append(tuple(map(int, m3.groups())))
        elif s.startswith(INFO_PREFIXES) or s.startswith(("ERROR", "ERR ")):
            continue
        else:
            p["malformed"] += 1
            if len(p["malformed_examples"]) < 3:
                p["malformed_examples"].append(s[:80])
    if rows3 and rows5:
        raise ValueError("The file mixes DAQ 1.1 and WG3 sample formats; keep one recording per file.")
    if rows5:
        a = np.asarray(rows5, dtype=np.int64)
        t_us, accel, hammer = a[:, 0], a[:, 1], None
        p["format"] = "5-column (time_us,accel_counts,ax,ay,az): I2C DAQ 2.0 or WG3"
    elif rows3:
        a = np.asarray(rows3, dtype=np.int64)
        t_us, hammer, accel = a[:, 0], a[:, 1], a[:, 2]
        p["format"] = "DAQ 1.1 (time_us,hammer_counts,accel_counts)"
    else:
        t_us = accel = np.zeros(0, dtype=np.int64)
        hammer = None
    if len(t_us):
        if np.any(t_us > 2**32 - 1) or np.any(np.abs(accel) > 4096) or (hammer is not None and
                                                                        (np.any(hammer < 0) or np.any(hammer > 4095))):
            raise ValueError("Out-of-range numerical sample; inspect the original recording.")
    p.update(t_us=t_us, accel=accel, hammer=hammer, samples=int(len(t_us)))
    return p


def declared_rate(begin):
    if not begin:
        return None
    for key in ("rate", "odr"):
        try:
            v = float(begin[key])
            if math.isfinite(v) and v > 0:
                return v
        except (KeyError, ValueError):
            pass
    return None


# ============================================================================ signal helpers
def robust_noise(x):
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) + 1e-9


def quiet_noise(x, fs):
    n = max(20, int(0.2 * fs))
    if len(x) < 2 * n:
        return robust_noise(x)
    return min(robust_noise(x[i:i + n]) for i in range(0, len(x) - n + 1, n // 2))


def find_taps(x, fs):
    """Indices where motion suddenly starts: the next 15 ms is far stronger than the 0.2 s before (steady vibration
    gives a ratio of about 1.5 at most). Returns (indices, noise)."""
    x = x - np.median(x)
    noise = max(quiet_noise(x, fs), 1.0)                 # counts are integers: at least one count of noise
    ns, nl, gap = max(3, int(0.015 * fs)), max(10, int(0.2 * fs)), int(0.5 * fs)
    e = np.concatenate([[0.0], np.cumsum(x * x)])
    taps = []
    for i in range(nl, len(x) - ns):
        if abs(x[i]) < 8 * noise:
            continue
        after = (e[i + ns] - e[i]) / ns
        before = (e[i] - e[i - nl]) / nl
        if math.sqrt(after / (before + noise * noise)) > 5 and (not taps or i - taps[-1] > gap):
            taps.append(i)
    return taps, noise


def spectrum(seg, fs):
    seg = seg - np.mean(seg)
    win = np.ones(len(seg))
    m = len(seg) // 4
    if m > 1:
        win[-m:] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, m)))
    n = 4 * len(seg)
    mag = np.abs(np.fft.rfft(seg * win, n)) * 2 / max(win.sum(), 1)
    return np.fft.rfftfreq(n, 1.0 / fs), mag


def strongest_peak(f, mag, fmin, fmax):
    band = (f >= fmin) & (f <= fmax)
    if band.sum() < 5:
        return None, 0.0
    fb, mb = f[band], mag[band]
    j = int(np.argmax(mb))
    if j == 0 or j == len(mb) - 1 or mb[j] <= 0:
        return None, 0.0
    ratio = float(mb[j] / max(float(np.median(mb)), 1e-12))
    y0, y1, y2 = np.log(mb[j - 1:j + 2] + 1e-30)
    den = y0 - 2 * y1 + y2
    shift = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return float(fb[j] + shift * (fb[1] - fb[0])), ratio


def response_metrics(t, accel_counts, tap_time):
    """Descriptive acceleration response around the detected excitation (selected axis).
    baseline = samples with tap+BASELINE_WINDOW_S[0] <= t <= tap+BASELINE_WINDOW_S[1];
    response = samples with tap <= t < tap+RESPONSE_WINDOW_S; dynamic = acceleration minus the baseline mean.
    Returns None when no excitation was detected."""
    if tap_time is None:
        return None
    g = np.asarray(accel_counts, float) * G_PER_COUNT
    base = (t >= tap_time + BASELINE_WINDOW_S[0]) & (t <= tap_time + BASELINE_WINDOW_S[1])
    resp = (t >= tap_time) & (t < tap_time + RESPONSE_WINDOW_S)
    out = dict(available=False, tap_time_s=float(tap_time), window_s=RESPONSE_WINDOW_S,
               baseline_window_s=list(BASELINE_WINDOW_S), baseline_samples=int(base.sum()),
               response_samples=int(resp.sum()), baseline_complete=bool(t[0] <= tap_time + BASELINE_WINDOW_S[0]))
    if base.sum() < 10 or resp.sum() < 10:
        out["reason"] = "fewer than 10 samples in the baseline or response window"
        return out
    b0 = float(np.mean(g[base]))
    background = float(np.sqrt(np.mean((g[base] - b0) ** 2)))
    dyn = g[resp] - b0
    peak = float(np.max(np.abs(dyn)))
    rms = float(np.sqrt(np.mean(dyn ** 2)))
    view = (t >= tap_time - 0.5) & (t <= tap_time + 0.75)
    out.update(available=True, baseline_mean_g=b0, background_rms_g=background, peak_dynamic_g=peak,
               rms_dynamic_g=rms, snr_peak=peak / background if background > 0 else None,
               snr_rms=rms / background if background > 0 else None,
               snr_rms_db=20 * math.log10(rms / background) if background > 0 and rms > 0 else None,
               rel_t=t[view] - tap_time, dyn_g=g[view] - b0)
    return out


# ============================================================================ diagnosis of one recording
def diagnostic(text, fmin=DEFAULT_FMIN, fmax=DEFAULT_FMAX, name=""):
    """Describe one recording. Raises ValueError for zero samples (report() turns that into a NO DATA report)."""
    p = parse_transcript(text)
    if p["samples"] == 0:
        raise ValueError("Zero numerical samples. Check firmware/sensor; no graph can be produced.")
    return analyse_parsed(p, fmin, fmax, name)


def analyse_parsed(p, fmin=DEFAULT_FMIN, fmax=DEFAULT_FMAX, name=""):
    warnings = []
    begin, end = p["begin"], p["end"]
    t_us, accel = p["t_us"], p["accel"].astype(float)
    if not begin:
        warnings.append("No BEGIN line: bare CSV or extracted rows; origin and completion are not confirmed.")
    if begin is not None and not end:
        warnings.append("END missing: completion unconfirmed. The rows received are kept for diagnosis only.")
    if p["errors"]:
        warnings.append("The DAQ reported: " + "; ".join(p["errors"][:3]))
    if p["malformed"]:
        warnings.append(f"{p['malformed']} unrecognised line(s) excluded (example: {p['malformed_examples'][0]!r}).")
    rate_decl = declared_rate(begin)
    expected = None
    try:
        if begin and "seconds" in begin and rate_decl:
            v = float(begin["seconds"]) * rate_decl
            if math.isfinite(v) and 0 < v <= 100000:
                expected = round(v)
    except ValueError:
        pass
    if expected is not None and expected != p["samples"]:
        warnings.append(f"Received {p['samples']} of the nominal {expected} samples.")
    end_ok = False
    if end:
        try:
            end_ok = True
            if int(end["samples"]) != p["samples"]:
                warnings.append(f"END says {end['samples']} samples but {p['samples']} rows were received.")
                end_ok = False
            if int(end.get("lost", "0")) != 0 or int(end.get("overrun", "0")) != 0:
                warnings.append("The DAQ reported lost or overrun samples.")
                end_ok = False
            if int(end.get("errors", "0")) != 0 or end.get("stopped", "0") != "0":
                warnings.append("The DAQ reported errors or an early stop.")
                end_ok = False
        except (KeyError, ValueError):
            warnings.append("END line present but its metadata is missing or invalid.")
            end_ok = False
        if p["errors"]:
            end_ok = False
    if p["simulation"]:
        warnings.insert(0, "SIMULATION: synthetic test signal, not a measurement.")
    if begin and end and end_ok:
        completion = "COMPLETE"
    elif begin and end:
        completion = "COMPLETE WITH ISSUES"
    else:
        completion = "PARTIAL" if begin else "UNCONFIRMED (bare CSV)"

    t = (t_us - t_us[0]) * 1e-6
    n = len(t)
    if n > 1 and np.any(np.diff(t) <= 0):
        raise ValueError("Timestamps do not increase; no trustworthy time plot. Keep the original file.")
    eff_fs = med_fs = None
    timing_ok = False
    if n > 1 and t[-1] > 0:
        eff_fs = (n - 1) / t[-1]                          # timestamp-derived average rate
        dt = np.diff(t)
        step = float(np.median(dt))
        med_fs = 1 / step
        timing_ok = 10 <= eff_fs <= 4000 and dt.max() <= 1.5 * step and np.max(np.abs(dt - step)) <= 0.25 * step
        if not timing_ok:
            warnings.append("Timing gaps or jitter above 25 %: spectrum withheld, time plot kept.")
        if rate_decl and abs(eff_fs / rate_decl - 1) > 0.10:
            warnings.append(f"Measured rate {eff_fs:.2f} Hz differs from the declared {rate_decl:g} Hz by more than "
                            "10 %: spectrum withheld.")
            timing_ok = False
    fw_hz = None
    try:
        fw_hz = float((end or {}).get("measured_hz")) if (end or {}).get("measured_hz") else None
    except ValueError:
        fw_hz = None
    if fw_hz and eff_fs and abs(fw_hz / eff_fs - 1) > 0.005:
        warnings.append(f"The firmware's own rate ({fw_hz:.3f} Hz) and the time-stamp rate ({eff_fs:.3f} Hz) disagree.")
    clipped = bool(np.any(np.abs(accel) >= 4095))
    if clipped:
        warnings.append("Possible clipping at full scale: spectrum withheld.")
    if np.ptp(accel) < 4:
        warnings.append("Signal varies by less than four counts (flat).")

    taps, noise = ([], robust_noise(accel))
    f = amp = np.array([])
    peak = ratio = candidate = None
    basis = None
    tap_time = None
    if eff_fs and timing_ok and not clipped and n >= 128 and t[-1] >= 1:
        taps, noise = find_taps(accel, eff_fs)
        hi = min(fmax, 0.45 * eff_fs)
        if hi < fmax:
            warnings.append(f"At {eff_fs:.0f} samples/s the spectrum can only show up to {hi:.0f} Hz. A higher wing "
                            "frequency would be missed or folded down: use rate 400 for tap trials.")
        if taps:
            i0 = taps[0]
            tap_time = float(t[i0])
            end_i = taps[1] if len(taps) > 1 else n
            seg = accel[i0 + int(0.010 * eff_fs):end_i]
            basis = "tap response (from the first detected tap)"
            if len(seg) < int(0.5 * eff_fs):
                warnings.append("Less than 0.5 s of ringing after the tap: frequency not measured.")
                seg = None
        else:
            seg = accel
            basis = "whole record (no tap detected - background, not a wing frequency)"
            warnings.append("No tap detected: treated as a stationary/background recording. Not used in comparisons.")
        if seg is not None:
            fr, mg = spectrum(seg, eff_fs)
            keep = (fr >= fmin) & (fr <= hi)
            f, amp = fr[keep], mg[keep] * G_PER_COUNT
            pk, ratio = strongest_peak(fr, mg, fmin, hi)
            candidate = pk
            if pk is not None and ratio >= PEAK_RATIO:
                peak = pk
            elif pk is not None:
                warnings.append(f"No distinct spectral peak in the band: the strongest candidate, {pk:.2f} Hz, has a "
                                f"peak/median ratio of {ratio:.2f}, below the acceptance threshold of {PEAK_RATIO:g}. "
                                "It is shown as a REJECTED candidate only.")
            else:
                warnings.append("No distinct spectral peak in the band.")
    elif n < 128 or (n > 1 and t[-1] < 1):
        warnings.append("Less than 128 samples or one second: spectrum withheld.")

    if completion == "COMPLETE" and not warnings:
        status = "COMPLETE - diagnostic only"
    elif completion == "COMPLETE":
        status = "COMPLETE - issues noted"
    elif completion == "COMPLETE WITH ISSUES":
        status = "ISSUES REPORTED"
    else:
        status = "COMPLETION UNCONFIRMED - " + ("PARTIAL" if begin else "bare CSV")
    usable_for_comparison = (completion == "COMPLETE" and bool(taps) and peak is not None and timing_ok
                             and not clipped and not name.lower().startswith("stationary"))
    response = response_metrics(t, accel, tap_time)
    return dict(status=status, completion=completion, warnings=warnings, samples=n, expected=expected,
                axis=(begin or {}).get("axis", "unknown"), declared_rate_hz=rate_decl, rate_hz=eff_fs,
                median_rate_hz=med_fs, duration_s=float(t[-1]) if n else 0.0, peak_hz=peak, peak_ratio=ratio,
                peak_basis=basis, taps_detected=len(taps), tap_time_s=tap_time, noise_counts=float(noise),
                mean_g=float(np.mean(accel) * G_PER_COUNT), firmware=p["firmware"], sensor_found=p["sensor_found"],
                firmware_rate_hz=fw_hz, registers=p["registers"],
                daq_errors=p["errors"], format=p["format"], end_line=p["end"], begin_line=p["begin"],
                usable_for_comparison=usable_for_comparison, simulation=p["simulation"],
                candidate_hz=candidate, peak_accepted=peak is not None, peak_ratio_threshold=PEAK_RATIO,
                timing_ok=bool(timing_ok), clipped=clipped,
                response={k: v for k, v in response.items() if k not in ("rel_t", "dyn_g")} if response else None,
                t=t, x=accel, f=f, amp=amp, transient=response)


# ============================================================================ HTML pieces
CSS = ("body{font:16px system-ui;background:#0b1420;color:#e6edf7;max-width:1100px;margin:auto;padding:25px}"
       "h1{margin-bottom:6px}section{background:#142337;padding:20px;border:1px solid #31445a;border-radius:10px;"
       "margin:18px 0}.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:16px}"
       "small,strong{display:block}strong{font-size:22px;margin-top:6px}small{color:#a5bdcf}svg{width:100%;"
       "height:auto;border-radius:5px}.ok{border-left:6px solid #3fb950}.warn{border-left:6px solid #f8a331}"
       ".bad{border-left:6px solid #f85149}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid "
       "#31445a;padding:6px;text-align:left}pre{white-space:pre-wrap;font-size:13px;background:#0b1420;padding:10px}"
       "a{color:#79c0ff}button{padding:9px 16px}td{overflow-wrap:anywhere}.nw{white-space:nowrap}"
       "@page{size:A4;margin:11mm}@media print{body{max-width:none;padding:0;font-size:11.5px}"
       "body,section{background:white;color:black}section{border:1px solid #bbb;padding:10px;margin:8px 0}"
       "small{color:#333}section{break-inside:avoid}button{display:none}svg{max-width:100%;height:auto}"
       "table{font-size:10.5px}td,th{padding:3px}strong{font-size:16px}.metrics{grid-template-columns:repeat(4,1fr)}}")


def plot_svg(x, y, title, xlabel, ylabel, marker=None, series=None, subtitle="DIAGNOSTIC ONLY - NOT WG3-QUALIFIED",
             markers=None):
    """Plain SVG line plot (no plotting library needed). series = [(x, y, colour, label), ...] overrides x, y."""
    if series is None:
        series = [(x, y, "#087eab", None)]
    series = [(np.asarray(a, float), np.asarray(b, float), c, lab) for a, b, c, lab in series if len(a)]
    if not series:
        return "<p>No eligible data for this plot.</p>"
    xmin = min(float(a.min()) for a, _, _, _ in series)
    xmax = max(float(a.max()) for a, _, _, _ in series)
    ymin = min(float(b.min()) for _, b, _, _ in series)
    ymax = max(float(b.max()) for _, b, _, _ in series)
    if xmin == xmax:
        xmax = xmin + 1
    if ymin == ymax:
        ymin -= 1
        ymax += 1
    X = lambda v: 95 + 765 * (v - xmin) / (xmax - xmin)
    Y = lambda v: 320 - 240 * (v - ymin) / (ymax - ymin)
    out = [f'<svg viewBox="0 0 900 390" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{html.escape(title)}">'
           '<rect width="900" height="390" fill="white"/>',
           f'<text x="95" y="28" font-size="19" font-weight="bold">{html.escape(title)}</text>',
           f'<text x="95" y="52" font-size="12" font-weight="bold">{html.escape(subtitle)}</text>']
    for i in range(6):
        xv = xmin + (xmax - xmin) * i / 5
        yv = ymin + (ymax - ymin) * i / 5
        out.append(f'<path d="M{X(xv):.2f} 80 V320 M95 {Y(yv):.2f} H860" stroke="#dce5ec" fill="none"/>'
                   f'<text x="{X(xv):.2f}" y="340" text-anchor="middle" font-size="12">{xv:.3g}</text>'
                   f'<text x="85" y="{Y(yv) + 4:.2f}" text-anchor="end" font-size="12">{yv:.3g}</text>')
    for k, (mx, mcol, mlab) in enumerate(markers or []):
        if mx is not None and xmin <= mx <= xmax:
            # R4: labels near the right edge are anchored to the left of the line so they are never clipped
            # (this was the cut-off "176.24 Hz (REJECTED ...)" annotation in the printed PDF).
            width = 6.6 * len(mlab)
            right = X(mx) + 4 + width > 885
            tx, anchor = (X(mx) - 4, "end") if right else (X(mx) + 4, "start")
            if anchor == "end" and tx - width < 95:
                tx, anchor = 95 + width, "end"
            out.append(f'<path d="M{X(mx):.2f} 80 V320" stroke="{mcol}" stroke-dasharray="5 4" fill="none"/>'
                       f'<text x="{tx:.2f}" y="{94 + 15 * (k % 8)}" font-size="12" fill="{mcol}" text-anchor="{anchor}" '
                       'paint-order="stroke" stroke="#ffffff" stroke-width="3">'
                       f'{html.escape(mlab)}</text>')
    if marker is not None and xmin <= marker <= xmax:
        out.append(f'<path d="M{X(marker):.2f} 80 V320" stroke="#d62828" stroke-dasharray="5 4" fill="none"/>'
                   f'<text x="{X(marker) + 4:.2f}" y="94" font-size="12" fill="#d62828" paint-order="stroke" stroke="#fff" stroke-width="3">tap</text>')
    legend = 0
    for a, b, colour, label in series:
        idx = np.unique(np.linspace(0, len(a) - 1, min(5000, len(a))).astype(int))
        idx = np.unique(np.append(idx, int(np.argmax(b))))          # never drop the highest point
        pts = " ".join(f"{X(float(u)):.2f},{Y(float(v)):.2f}" for u, v in zip(a[idx], b[idx]))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="1.6"/>')
        if label:
            out.append(f'<text x="720" y="{28 + 18 * legend}" font-size="13" font-weight="bold" fill="{colour}">'
                       f'{html.escape(label)}</text>')
            legend += 1
    out.append(f'<text x="475" y="370" text-anchor="middle" font-size="14">{html.escape(xlabel)}</text>'
               f'<text x="20" y="200" transform="rotate(-90 20 200)" text-anchor="middle" font-size="14">'
               f'{html.escape(ylabel)}</text></svg>')
    return "".join(out)


def transient_plot(items, subtitle):
    """items = [(response dict with rel_t/dyn_g, colour, label)]: baseline-subtracted response around the excitation."""
    series = [(r["rel_t"], r["dyn_g"], c, lab) for r, c, lab in items if r and r.get("available")]
    return plot_svg(None, None, "Baseline-subtracted response around the detected excitation",
                    "Time from detected excitation (s)", "Dynamic acceleration (g)", series=series, subtitle=subtitle,
                    markers=[(0.0, "#d62828", "excitation"), (RESPONSE_WINDOW_S, "#6c757d", "end of 0.25 s window")])


def page(title, body):
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,'
            f'initial-scale=1"><title>{html.escape(title)}</title><style>{CSS}</style>{body}'
            '<button onclick="window.print()">Print / Save PDF</button></html>')


def fmt(v, digits=3):
    if v is None:
        return "Not available"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


# ============================================================================ one-recording report
def report(source, out, open_browser=True, fmin=DEFAULT_FMIN, fmax=DEFAULT_FMAX, capture_log=None):
    """Write report.html, diagnostic.json, samples.csv and an exact copy of the source. Returns the diagnosis,
    or a dict with completion 'NO DATA' when the recording holds no samples (an explicit failure report)."""
    source, out = Path(source), Path(out)
    if source.stat().st_size > MAX_BYTES:
        raise ValueError("File exceeds 4 MB.")
    raw = source.read_bytes()
    check_supported(source, raw)                      # a PDF is a file-type problem, never a "sensor failure"
    if capture_log is None:                           # R4.1: use the capture log saved next to the transcript
        sidecar = source.with_name(source.stem + ".capture_log.json")
        if sidecar.is_file():
            try:
                capture_log = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                capture_log = {"reason": "capture_log.json present but unreadable"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "original_recording.txt").write_bytes(raw)
    text = decode_text(raw)
    p = parse_transcript(text)
    if p["simulation"]:
        provenance = "SIMULATION - SYNTHETIC TEST SIGNAL, NOT A MEASUREMENT"
    elif "historical_data" in source.parts:
        provenance = "HISTORICAL RECORD - NOT A NEW TRIAL"
    else:
        provenance = "USER-SUPPLIED OR CAPTURED RECORD - UNVERIFIED"
    safe = html.escape
    head = (f"<h1>WingGuard - Basic Prototype</h1><p>{safe(source.name)} | {safe(provenance)} | {safe(VERSION)}</p>")
    log_html = ""
    if capture_log:
        log_html = (f"<section><h2>Capture log</h2><p>Ended because: <b>{safe(str(capture_log.get('reason')))}</b></p>"
                    f"<pre>{safe(json.dumps(capture_log, indent=2))}</pre></section>")
    if p["samples"] == 0:
        meta = dict(status="NO DATA - sensor or acquisition failure", completion="NO DATA", samples=0,
                    firmware=p["firmware"], sensor_found=p["sensor_found"], daq_errors=p["errors"],
                    begin_line=p["begin"], end_line=p["end"], origin="LEGACY_DIAGNOSTIC", qualified=False,
                    source=source.name, raw_sha256=hashlib.sha256(raw).hexdigest(), provenance=provenance,
                    tool=VERSION, capture_log=capture_log)
        reasons = []
        if capture_log and capture_log.get("reason"):
            reasons.append("Capture ended because: " + str(capture_log.get("reason")))
        if p["sensor_found"] is False:
            reasons.append("The firmware reported that the accelerometer was NOT found.")
        for line in text.splitlines():                # firmware's own I2C evidence (I2C DAQ 2.0), shown verbatim
            ls = line.strip()
            if ls.startswith("# i2c scan") or ls.startswith("WARN") or ls.startswith("# accelerometer NOT found"):
                reasons.append("Firmware said: " + ls.lstrip("# "))
        if p["errors"]:
            reasons.append("The DAQ reported: " + "; ".join(p["errors"][:3]))
        if p["begin"] is None:
            reasons.append("No BEGIN line: the recording never started.")
        elif p["end"] is None:
            reasons.append("END missing after BEGIN. (With DAQ 1.1 an ERROR is always followed by an END line; if "
                           "END is absent, the program that saved this file stopped reading early.)")
        if not reasons:
            reasons.append("BEGIN and END present but no sample rows between them.")
        reasons = list(dict.fromkeys(reasons))        # boot banner and "i" reply repeat the same lines
        meta["reasons"] = reasons
        body = (head + '<section class="bad"><h2>NO DATA - sensor or acquisition failure</h2><ul>'
                + "".join(f"<li>{safe(r)}</li>" for r in reasons)
                + "</ul><p>No graph or frequency can be produced from zero samples. Keep this file as evidence. "
                  "With the USB cable unplugged, ask the lab supervisor to check the ADXL345 wiring (I2C: VCC to "
                  "3V3, GND, CS to 3V3, SDO to GND, SDA to GPIO 21, SCL to GPIO 22). Do not reconnect wires while "
                  "powered. This software report does not fix or prove the physical connection.</p></section>"
                + "<section><h2>Transcript (first 40 lines)</h2><pre>"
                + safe("\n".join(text.splitlines()[:40])) + "</pre></section>" + log_html)
        (out / "report.html").write_text(page("WingGuard - NO DATA", body), encoding="utf-8")
        (out / "diagnostic.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"NO DATA | 0 rows | {(out / 'report.html').resolve()}")
        if open_browser:
            webbrowser.open((out / "report.html").resolve().as_uri())
        return meta

    d = analyse_parsed(p, fmin, fmax, source.name)
    meta = {k: v for k, v in d.items() if k not in ("t", "x", "f", "amp", "transient")}
    meta.update(origin="LEGACY_DIAGNOSTIC", qualified=False, source=source.name,
                raw_sha256=hashlib.sha256(raw).hexdigest(), provenance=provenance, tool=VERSION,
                band_hz=[fmin, fmax], capture_log=capture_log)
    # samples.csv: only rows that were actually received, plus derived columns
    rows = ["time_us,time_s,hammer_counts,accel_counts,accel_g"]
    hammer = p["hammer"]
    for i in range(d["samples"]):
        hv = "" if hammer is None else str(int(hammer[i]))
        rows.append(f"{int(p['t_us'][i])},{d['t'][i]:.6f},{hv},{int(p['accel'][i])},{p['accel'][i] * G_PER_COUNT:.5f}")
    (out / "samples.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    cls = "ok" if d["completion"] == "COMPLETE" and not d["warnings"] else ("bad" if d["samples"] == 0 else "warn")
    warn = "".join("<li>" + safe(s) + "</li>" for s in d["warnings"]) or "<li>No warning. Still not WG3-qualified.</li>"
    resp = d.get("response") or {}
    if d["peak_hz"] is None and d.get("candidate_hz") is not None:
        cand_text = f"{d['candidate_hz']:.2f} Hz REJECTED (ratio {d['peak_ratio']:.2f} < {PEAK_RATIO:g})"
    elif d["peak_hz"] is not None:
        cand_text = f"{d['peak_hz']:.2f} Hz accepted (ratio {d['peak_ratio']:.2f})"
    else:
        cand_text = None
    if d["peak_hz"] is not None and d["taps_detected"]:
        peak_label = "Tap-response frequency (Hz)"
    elif d["peak_hz"] is not None:
        peak_label = "Background peak (Hz) - not a wing frequency"
    else:
        peak_label = "Spectral peak (Hz)"
    metrics = [("Status", d["completion"]), ("Rows received", d["samples"]), ("Nominal expected", d["expected"]),
               ("Measured rate (Hz, from time stamps)", d["rate_hz"]), ("Declared rate (Hz)", d["declared_rate_hz"]),
               ("Duration (s)", d["duration_s"]), ("Axis", d["axis"]), ("Firmware", d["firmware"]),
               ("Taps detected", d["taps_detected"]), (peak_label, d["peak_hz"]),
               ("Mean reading (g)", d["mean_g"]), ("Noise (counts)", d["noise_counts"]),
               ("Rate reported by firmware (Hz)", d["firmware_rate_hz"]), ("Spectral candidate", cand_text),
               ("Peak dynamic acceleration (g)", resp.get("peak_dynamic_g")),
               ("RMS dynamic acceleration (g, 0.25 s)", resp.get("rms_dynamic_g")),
               ("Background RMS noise (g)", resp.get("background_rms_g")),
               ("Response SNR (RMS, dB)", resp.get("snr_rms_db"))]
    values = "".join(f"<div><small>{safe(k)}</small><strong>{safe(fmt(v, 4 if isinstance(v, float) and abs(v) < 10 else 3))}"
                     "</strong></div>" for k, v in metrics)
    sub = "SIMULATION - SYNTHETIC SIGNAL, NOT A MEASUREMENT" if d["simulation"] else "DIAGNOSTIC ONLY - NOT WG3-QUALIFIED"
    tplot = plot_svg(d["t"], d["x"] * G_PER_COUNT, "Acceleration vs time", "Time (s)", "Acceleration (g)",
                     marker=d["tap_time_s"], subtitle=sub)
    fplot = plot_svg(d["f"], d["amp"], "Spectrum of " + (d["peak_basis"] or "the record"), "Frequency (Hz)",
                     "Amplitude (g)", subtitle=sub)
    body = (head + f'<section class="{cls}"><h2>{safe(d["status"])}</h2><ul>{warn}</ul><p>Not WG3-qualified. No '
            "calibrated force, damage, structural-mode or safety claim. A peak is descriptive.</p></section>"
            f'<section class="metrics">{values}</section><section>{tplot}</section><section>{fplot}</section>'
            + (f"<section>{transient_plot([(d['transient'], '#0b6e99', source.name[:40])], sub)}</section>"
               if (d.get("transient") or {}).get("available") else "")
            + ('<section><h2>Sensor registers</h2>'
               + ('<p>Checked by the firmware just before recording (BEGIN line): '
                  + safe(" ".join(f"{k.upper()}={(d['begin_line'] or {}).get(k)}" for k in ("bw_rate", "data_format", "power_ctl")))
                  + "</p>" if (d.get("begin_line") or {}).get("bw_rate") else "")
               + ('<p>Last full read-back (answer to "i", before any rate change): '
                  + safe(" ".join(f"{k}={v}" for k, v in d["registers"].items())) + "</p>" if d.get("registers") else "")
               + "</section>" if d.get("registers") or (d.get("begin_line") or {}).get("bw_rate") else "")
            + '<section><p>Files: <a href="samples.csv">samples.csv</a> (received rows only), <a href="diagnostic.json">'
            'diagnostic.json</a>, <a href="original_recording.txt">original_recording.txt</a> (exact copy).</p>'
            "</section>" + log_html)
    (out / "report.html").write_text(page("WingGuard Basic Prototype", body), encoding="utf-8")
    (out / "diagnostic.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{d['status']} | {d['samples']} rows | {(out / 'report.html').resolve()}")
    if open_browser:
        webbrowser.open((out / "report.html").resolve().as_uri())
    return d


def collect(paths):
    files = []
    for s in paths:
        path = Path(str(s).strip().strip('"'))
        if path.is_dir():
            files += sorted(q for q in path.rglob("*") if q.is_file() and q.suffix.lower() in (".txt", ".csv", ".log")
                            and q.name not in ("original_recording.txt", "samples.csv", "comparison.csv")
                            and not q.name.startswith("make_simulation")
                            and "basic_results" not in q.parts
                            and not any(x.startswith("offline_verification") for x in q.parts))
        elif path.exists():
            files.append(path)
        else:
            raise ValueError(f"Not found: {path}")
    return files


def no_recordings_message(paths):
    """'No recordings' message that names unsupported files (e.g. PDFs) found instead."""
    skipped = []
    for s_ in paths:
        path = Path(str(s_).strip().strip('"'))
        if path.is_dir():
            skipped += [q.name for q in path.rglob("*") if q.is_file() and q.suffix.lower() in UNSUPPORTED_SUFFIXES]
    msg = "No TXT/CSV recordings found."
    if skipped:
        msg += (f" Found {len(skipped)} unsupported file(s) such as {skipped[0]} (PDF/Office/image files are not "
                "recordings). This is not a sensor failure: use the original .txt files.")
    return msg


def report_many(paths, out_root, open_browser=True, fmin=DEFAULT_FMIN, fmax=DEFAULT_FMAX):
    files = collect(paths)
    if not files:
        raise ValueError(no_recordings_message(paths))
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, f in enumerate(files, 1):
        sub = out_root / f"{k:02d}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', f.stem)[:60]}"
        try:
            d = report(f, sub, False, fmin, fmax)
            rows.append((f.name, sub.name, d.get("completion"), d.get("samples"), d.get("rate_hz"),
                         d.get("peak_hz"), d.get("taps_detected"), "; ".join(d.get("daq_errors") or [])[:120]))
        except UnsupportedFormat as exc:
            rows.append((f.name, None, "UNSUPPORTED FORMAT", None, None, None, None, str(exc)))
            print(f"UNSUPPORTED FORMAT | {exc}")
        except (OSError, ValueError) as exc:
            rows.append((f.name, None, "NOT ANALYSED", None, None, None, None, str(exc)))
            print(f"NOT ANALYSED | {f.name}: {exc}")
    if len(files) > 1:
        tr = "".join(f"<tr><td>{html.escape(a)}</td><td>{f'<a href={chr(34)}{b}/report.html{chr(34)}>open</a>' if b else '-'}"
                     f"</td><td>{html.escape(str(c))}</td><td>{fmt(n)}</td><td>{fmt(r)}</td><td>{fmt(pk)}</td>"
                     f"<td>{fmt(tp)}</td><td>{html.escape(str(e or ''))}</td></tr>"
                     for a, b, c, n, r, pk, tp, e in rows)
        body = ("<h1>WingGuard - recordings analysed</h1><section><table><tr><th>File</th><th>Report</th><th>Status"
                "</th><th>Rows</th><th>Rate (Hz)</th><th>Peak (Hz)</th><th>Taps</th><th>DAQ errors / problem</th>"
                f"</tr>{tr}</table></section>")
        (out_root / "index.html").write_text(page("WingGuard - summary", body), encoding="utf-8")
        target = out_root / "index.html"
    else:
        target = out_root / rows[0][1] / "report.html" if rows[0][1] else None
    if open_browser and target:
        webbrowser.open(target.resolve().as_uri())
    return rows


# ============================================================================ reference vs modified (descriptive)
RESPONSE_KEYS = (("peak_dynamic_g", "Peak dynamic acceleration (g)"), ("rms_dynamic_g", "RMS dynamic acceleration (g)"),
                 ("background_rms_g", "Background RMS noise (g)"), ("snr_peak", "Response SNR, peak / noise"),
                 ("snr_rms", "Response SNR, RMS / noise"), ("snr_rms_db", "Response SNR, RMS (dB)"))
TAP_STRENGTH_CAVEAT = ("Tap strength was neither controlled nor measured (hand excitation, no force sensor). Peak and "
                       "RMS acceleration grow with how hard the wing was struck, so an amplitude difference between "
                       "Reference and Modified may come from the excitation itself rather than from the added mass.")


def _group_stats(values):
    a = np.array([v for v in values if v is not None], float)
    return dict(n=len(a), mean=float(a.mean()) if len(a) else None, sd=float(a.std(ddof=1)) if len(a) > 1 else None,
                values=[float(x) for x in a])


def compare(ref_paths, mod_paths, out, open_browser=True, fmin=DEFAULT_FMIN, fmax=DEFAULT_FMAX, mass_g=None,
            setup=""):
    """Reference vs Modified, in two clearly separated parts.
    A. Acceleration response (descriptive): COMPLETE recordings with a detected excitation. Works with a single trial
       per condition, but then it is labelled SINGLE-TRIAL DESCRIPTIVE and no statistics are given.
    B. Frequency statistics: unchanged rules. Only recordings whose spectral peak passes PEAK_RATIO, and at least 2
       such recordings per condition. Rejected candidates are shown with their quality ratio, never used."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    groups = {"Reference": collect(ref_paths), "Modified": collect(mod_paths)}
    for g, paths_ in (("Reference", ref_paths), ("Modified", mod_paths)):
        if not groups[g]:
            print(f"{g}: {no_recordings_message(paths_)}")
    rows, used = [], {"Reference": [], "Modified": []}
    records = []
    axes = set()
    rates = set()
    sims = 0
    for g, files in groups.items():
        for f in files:
            reason, d, resp_use = None, None, "not used"
            try:
                if f.stat().st_size > MAX_BYTES:
                    raise ValueError("File exceeds 4 MB.")
                raw = f.read_bytes()
                check_supported(f, raw)
                p = parse_transcript(decode_text(raw))
                if p["samples"] == 0:
                    reason = "no samples (sensor/acquisition failure)"
                else:
                    d = analyse_parsed(p, fmin, fmax, f.name)
                    if f.name.lower().startswith("stationary"):
                        reason = "stationary recording (not an excited trial)"
                    elif d["completion"] != "COMPLETE":
                        reason = f"not complete ({d['completion']})"
                    elif not d["taps_detected"]:
                        reason = "no tap detected"
                    elif d["peak_hz"] is None:
                        reason = "no distinct tap-response peak"
                        if d.get("candidate_hz") is not None:
                            reason += (f" (candidate {d['candidate_hz']:.2f} Hz rejected: ratio "
                                       f"{d['peak_ratio']:.2f} < {PEAK_RATIO:g})")
                    elif not d["usable_for_comparison"]:
                        reason = "failed timing/clipping screens"
                    # response eligibility is independent of the frequency peak
                    if f.name.lower().startswith("stationary"):
                        resp_use = "not used: stationary recording"
                    elif d["completion"] != "COMPLETE":
                        resp_use = f"not used: {d['completion']}"
                    elif not d["taps_detected"]:
                        resp_use = "not used: no excitation detected"
                    elif not d["timing_ok"] or d["clipped"]:
                        resp_use = "not used: failed timing/clipping screens"
                    elif not (d["response"] or {}).get("available"):
                        resp_use = "not used: " + (d["response"] or {}).get("reason", "response window unavailable")
                    else:
                        resp_use = "used"
            except UnsupportedFormat as exc:
                reason = resp_use = str(exc)
            except (OSError, ValueError) as exc:
                reason = resp_use = str(exc)
            rows.append((g, f.name, d["peak_hz"] if d else None, d["completion"] if d else "NOT ANALYSED",
                         reason or "used"))
            records.append(dict(group=g, file=f.name, d=d, frequency_use=reason or "used", response_use=resp_use))
            if reason is None:
                sims += bool(d["simulation"])
                rates.add(d["declared_rate_hz"])
                used[g].append(d["peak_hz"])
                axes.add(d["axis"])
    stats = {}
    for g, v in used.items():
        a = np.array(v)
        stats[g] = dict(n=len(a), mean=float(a.mean()) if len(a) else None,
                        sd=float(a.std(ddof=1)) if len(a) > 1 else None,
                        cv_pct=float(100 * a.std(ddof=1) / a.mean()) if len(a) > 1 else None, values=[float(x) for x in a])
    notes = []
    if sims:
        notes.append(f"SIMULATION: {sims} of the recordings used are synthetic test signals, not measurements. "
                     "This only demonstrates the software.")
    if len(axes) > 1:
        notes.append("The recordings use different axes: the comparison is not meaningful.")
    if len(rates) > 1:
        notes.append("The recordings use different sample rates: record both groups at the same rate.")
    r, m = stats["Reference"], stats["Modified"]
    summary = None
    if r["n"] >= 2 and m["n"] >= 2 and len(axes) <= 1 and len(rates) <= 1:
        diff = m["mean"] - r["mean"]
        pooled = math.sqrt(((r["n"] - 1) * r["sd"] ** 2 + (m["n"] - 1) * m["sd"] ** 2) / (r["n"] + m["n"] - 2))
        summary = dict(difference_hz=diff, difference_pct=100 * diff / r["mean"], pooled_sd_hz=pooled,
                       difference_over_spread=(abs(diff) / pooled) if pooled > 0 else None)
        text = (f"Modified mean differs from reference mean by {diff:+.2f} Hz ({100 * diff / r['mean']:+.2f} %). "
                f"Pooled spread (SD) {pooled:.2f} Hz.")
        if summary["difference_over_spread"] is not None:
            text += f" The difference is {summary['difference_over_spread']:.1f} times the spread."
        notes.append(text + " Descriptive only: no damage, safety or structural-mode claim.")
    else:
        notes.append(f"Frequency statistics: not available. They need at least 2 recordings per condition whose "
                     f"spectral peak passes the acceptance threshold (peak/median >= {PEAK_RATIO:g}); accepted: "
                     f"Reference {r['n']}, Modified {m['n']}. 5 + 5 recommended.")
    if mass_g:
        notes.append(f"Added mass declared by the operator: {mass_g:g} g. Setup: {setup or 'not stated'}.")

    # ---------------- A. descriptive acceleration response
    resp_groups = {g: [x for x in records if x["group"] == g and x["response_use"] == "used"]
                   for g in ("Reference", "Modified")}
    resp_axes = {x["d"]["axis"] for v in resp_groups.values() for x in v}
    resp_rates = {x["d"]["declared_rate_hz"] for v in resp_groups.values() for x in v}
    nr, nm = len(resp_groups["Reference"]), len(resp_groups["Modified"])
    if nr >= 2 and nm >= 2:
        mode = "MULTI-TRIAL DESCRIPTIVE SUMMARY"
    elif nr == 1 and nm == 1:
        mode = "SINGLE-TRIAL DESCRIPTIVE COMPARISON"
    elif nr >= 1 and nm >= 1:
        mode = "DESCRIPTIVE, FEWER THAN 2 TRIALS IN ONE CONDITION"
    else:
        mode = "NOT AVAILABLE"
    resp_stats = {g: {k: _group_stats([x["d"]["response"][k] for x in v]) for k, _ in RESPONSE_KEYS}
                  for g, v in resp_groups.items()}
    differences = {}
    if nr >= 1 and nm >= 1:
        for k, _ in RESPONSE_KEYS:
            a, b = resp_stats["Reference"][k]["mean"], resp_stats["Modified"][k]["mean"]
            if a is not None and b is not None:
                item = dict(reference=a, modified=b, difference=b - a,
                            difference_pct=100 * (b - a) / a if a and k != "snr_rms_db" else None)
                sa, sb = resp_stats["Reference"][k]["sd"], resp_stats["Modified"][k]["sd"]
                if nr >= 2 and nm >= 2 and sa is not None and sb is not None:
                    pooled = math.sqrt(((nr - 1) * sa ** 2 + (nm - 1) * sb ** 2) / (nr + nm - 2))
                    item.update(pooled_sd=pooled, difference_over_spread=abs(b - a) / pooled if pooled > 0 else None)
                differences[k] = item
    resp_notes = []
    if mode == "SINGLE-TRIAL DESCRIPTIVE COMPARISON":
        resp_notes.append("ONE trial per condition: these are single measurements side by side. The trial-to-trial "
                          "spread is unknown, so no statistical comparison or conclusion is possible.")
    elif mode.startswith("DESCRIPTIVE, FEWER"):
        resp_notes.append("At least one condition has a single trial: values are listed, but no spread-based "
                          "comparison is made.")
    elif mode.startswith("MULTI"):
        resp_notes.append(f"{nr} Reference and {nm} Modified trials: group mean, SD and difference relative to the "
                          "pooled SD are descriptive statistics (no significance test).")
    else:
        resp_notes.append("No COMPLETE recording with a detected excitation in one or both conditions.")
    resp_notes.append(TAP_STRENGTH_CAVEAT)
    resp_notes.append(f"Definitions: excitation = first detected tap; response window = {RESPONSE_WINDOW_S:g} s from "
                      f"the excitation; baseline = {BASELINE_WINDOW_S[0]:g} to {BASELINE_WINDOW_S[1]:g} s before it; "
                      "dynamic acceleration = selected axis minus the baseline mean; background RMS = RMS of the "
                      "baseline about its mean; SNR = response metric / background RMS.")
    if len(resp_axes) > 1 or len(resp_rates) > 1:
        resp_notes.append("Different axes or sample rates between recordings: amplitude comparison not meaningful.")
    resp_notes.append("No calibrated force, validated natural frequency, structural damage or safety conclusion.")

    # ---------------- outputs
    def rec_json(x):
        d = x["d"] or {}
        rr = d.get("response") or {}
        return dict(group=x["group"], file=x["file"], peak_hz=d.get("peak_hz"), completion=d.get("completion",
                    "NOT ANALYSED"), use=x["frequency_use"], frequency_use=x["frequency_use"],
                    response_use=x["response_use"], tap_time_s=d.get("tap_time_s"), candidate_hz=d.get("candidate_hz"),
                    candidate_ratio=d.get("peak_ratio"), candidate_accepted=d.get("peak_accepted"),
                    axis=d.get("axis"), rate_hz=d.get("rate_hz"), **{k: rr.get(k) for k, _ in RESPONSE_KEYS})

    result = dict(tool=VERSION, simulation_recordings_used=sims, setup=setup, mass_g=mass_g, band_hz=[fmin, fmax],
                  peak_ratio_threshold=PEAK_RATIO, stats=stats, summary=summary, notes=notes,
                  recordings=[rec_json(x) for x in records], qualified=False,
                  response=dict(mode=mode, n=dict(Reference=nr, Modified=nm), stats=resp_stats,
                                differences=differences, notes=resp_notes, window_s=RESPONSE_WINDOW_S,
                                baseline_window_s=list(BASELINE_WINDOW_S)))
    (out / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    cols = ["group", "file", "completion", "frequency_use", "candidate_hz", "candidate_ratio", "candidate_accepted",
            "peak_hz", "tap_time_s", "response_use"] + [k for k, _ in RESPONSE_KEYS]

    def cell(v):
        if v is None:
            return ""
        if isinstance(v, float):
            return f"{v:.6g}"
        return '"' + str(v).replace('"', "'") + '"' if ("," in str(v)) else str(v)
    csv = [",".join(cols)] + [",".join(cell(rec_json(x)[c]) for c in cols) for x in records]
    (out / "comparison.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")

    sub = "INCLUDES SIMULATION - NOT MEASUREMENTS" if sims else "DESCRIPTIVE ONLY - NOT WG3-QUALIFIED"
    colours = {"Reference": ["#0b6e99", "#1f9ed1", "#5bc0eb", "#2a628f", "#13293d"],
               "Modified": ["#c75000", "#f08a24", "#f6b26b", "#a33e00", "#7a2e00"]}
    tseries, fseries, fmarks = [], [], []
    for g in ("Reference", "Modified"):
        tapped = [x for x in records if x["group"] == g and x["d"] and x["d"]["taps_detected"]
                  and x["d"]["completion"] == "COMPLETE" and len(x["d"]["f"])]
        for k, x in enumerate(resp_groups[g]):
            tseries.append((x["d"]["transient"], colours[g][k % 5], f"{g} (n={len(resp_groups[g])})" if k == 0 else None))
        for k, x in enumerate(tapped):
            d = x["d"]
            fseries.append((d["f"], d["amp"], colours[g][k % 5], f"{g} (n={len(tapped)})" if k == 0 else None))
            if d.get("candidate_hz") is not None and len(fmarks) < 8:
                state = "accepted" if d["peak_accepted"] else f"REJECTED, ratio {d['peak_ratio']:.2f} < {PEAK_RATIO:g}"
                fmarks.append((d["candidate_hz"], colours[g][k % 5],
                               f"{g[:3]} {d['candidate_hz']:.2f} Hz ({state})"))
    esc = html.escape
    resp_rows = "".join(
        f"<tr><td>{esc(lab)}</td>"
        + "".join(f"<td>{fmt(resp_stats[g][k]['mean'], 5)}"
                  + (f" &plusmn; {fmt(resp_stats[g][k]['sd'], 5)}" if resp_stats[g][k]['sd'] is not None else "")
                  + "</td>" for g in ("Reference", "Modified"))
        + (f"<td>{fmt(differences[k]['difference'], 5)}"
           + (f" ({fmt(differences[k]['difference_pct'], 1)} %)" if differences[k]['difference_pct'] is not None else "")
           + "</td>" if k in differences else "<td>-</td>") + "</tr>"
        for k, lab in RESPONSE_KEYS)
    head_cells = ("<th>Metric</th><th>Reference" + (" (mean &plusmn; SD)" if nr >= 2 else "") + "</th><th>Modified"
                  + (" (mean &plusmn; SD)" if nm >= 2 else "") + "</th><th>Modified &minus; Reference</th>")
    rec_rows = "".join(
        f"<tr><td class=\"nw\">{x['group']}</td><td>{esc(x['file'])}</td><td class=\"nw\">{esc((x['d'] or {}).get('completion', 'NOT ANALYSED'))}"
        f"</td><td>{fmt((x['d'] or {}).get('tap_time_s'), 4)}</td>"
        f"<td>{fmt((x['d'] or {}).get('candidate_hz'), 2)}</td><td>{fmt((x['d'] or {}).get('peak_ratio'), 2)}</td>"
        f"<td>{esc(x['frequency_use'])}</td><td>{esc(x['response_use'])}</td></tr>" for x in records)
    st = "".join(f"<tr><td>{g}</td><td>{s['n']}</td><td>{fmt(s['mean'])}</td><td>{fmt(s['sd'])}</td>"
                 f"<td>{fmt(s['cv_pct'], 2)}</td></tr>" for g, s in stats.items())
    body = ("<h1>WingGuard - Reference vs Modified</h1>"
            f"<p>{esc(VERSION)} | setup: {esc(setup or 'not stated')} | added mass: "
            f"{esc(f'{mass_g:g} g' if mass_g else 'not stated')}</p>"
            f"<section class=\"warn\"><ul>{''.join('<li>' + esc(n) + '</li>' for n in notes if n.startswith('SIMULATION'))}"
            "<li>Descriptive engineering comparison only. Not WG3-qualified. No structural damage, calibrated force, "
            "validated natural frequency or safety conclusion.</li></ul></section>"
            f"<section><h2>A. Acceleration response - {esc(mode)}</h2>"
            f"<ul>{''.join('<li>' + esc(n) + '</li>' for n in resp_notes)}</ul>"
            f"<table><tr>{head_cells}</tr>{resp_rows}</table></section>"
            f"<section>{transient_plot(tseries, sub)}</section>"
            "<section><h2>B. Frequency</h2>"
            f"<ul>{''.join('<li>' + esc(n) + '</li>' for n in notes if not n.startswith('SIMULATION'))}"
            f"<li>Acceptance threshold unchanged: a peak is accepted only if peak/median amplitude >= {PEAK_RATIO:g}. "
            "Rejected candidates are drawn for transparency only and are never used in statistics.</li></ul>"
            f"<table><tr><th>Group</th><th>n accepted</th><th>Mean (Hz)</th><th>SD (Hz)</th><th>CV (%)</th></tr>{st}"
            "</table></section>"
            f"<section>{plot_svg(None, None, 'Tap-response spectra (all excited COMPLETE recordings)', 'Frequency (Hz)', 'Amplitude (g)', series=fseries, subtitle=sub, markers=fmarks)}</section>"
            "<section><h2>Recordings</h2><table><tr><th>Group</th><th>File</th><th>Status</th><th>Excitation (s)</th>"
            "<th>Candidate (Hz)</th><th>Peak/median</th><th>Frequency use</th><th>Response use</th></tr>"
            f"{rec_rows}</table><p>Files: comparison.csv, comparison.json. Raw recordings are not modified.</p></section>")
    (out / "compare_report.html").write_text(page("WingGuard - comparison", body), encoding="utf-8")
    print(f"A. Acceleration response: {mode} (Reference n={nr}, Modified n={nm})")
    for k, lab in RESPONSE_KEYS:
        if k in differences:
            dd = differences[k]
            print(f"   {lab}: Reference {dd['reference']:.6g}  Modified {dd['modified']:.6g}  "
                  f"difference {dd['difference']:+.6g}" + (f" ({dd['difference_pct']:+.1f} %)" if dd['difference_pct'] is not None else ""))
    for n_ in resp_notes[:2]:
        print("   " + n_)
    print("B. " + "\n   ".join(notes))
    for x in records:
        d = x["d"] or {}
        if d.get("candidate_hz") is not None:
            print(f"   {x['group']} {x['file']}: candidate {d['candidate_hz']:.4f} Hz, ratio {d['peak_ratio']:.4f} "
                  f"({'accepted' if d['peak_accepted'] else 'rejected'})")
    print(f"Comparison report: {(out / 'compare_report.html').resolve()}")
    if open_browser:
        webbrowser.open((out / "compare_report.html").resolve().as_uri())
    return result


# ============================================================================ passive live capture
class CaptureAbort(Exception):
    pass


def capture_stream(ser, seconds, axis, destination, clock=time.monotonic, idle_after_begin=2.0, rate=None):
    """Talk to WingGuard I2C DAQ 2.0 (current wiring), the old SPI DAQ 1.1 or the WG3 diagnostic sketch with passive
    commands only. Every byte received is written to `destination` immediately and unchanged. Returns a log dict;
    never raises for device problems. rate=None means 100 Hz for I2C DAQ 2.0 and 400 Hz for the old DAQ 1.1."""
    log = dict(tool=VERSION, started=datetime.datetime.now().isoformat(timespec="seconds"), commands=[],
               firmware=None, protocol=None, sensor_found=None, begin=None, end=None, errors=[], bytes=0,
               rows=0, last_row=None, ended=False, reason=None, config_ok=None, registers=None, warnings=[],
               rate_requested=None)
    buf = bytearray()
    state = {"last_byte": clock()}

    def command(s):
        ser.write((s + "\n").encode("ascii"))
        ser.flush()
        log["commands"].append(s)

    def handle(s):
        if s.startswith("# WingGuard DAQ"):
            log["firmware"], log["protocol"] = s[2:], "DAQ1.1"
        elif s.startswith("# WingGuard I2C DAQ"):
            log["firmware"], log["protocol"] = s[2:], "I2C2"
        elif s.startswith("# registers "):
            log["registers"] = kv(s)
        elif s.startswith("# config_ok="):
            log["config_ok"] = s.endswith("=1")
        elif s.startswith("WARN"):
            log["warnings"].append(s)
        elif s.startswith("INFO WG3"):
            log["firmware"], log["protocol"] = s.split()[1], "WG3"
        if s.startswith("# ADXL345 found") or (s.startswith("INFO") and "sensor=ADXL345" in s):
            log["sensor_found"] = True
        elif "NOT found" in s or "sensor=NOT_FOUND" in s:
            log["sensor_found"] = False
        if s.startswith(("ERROR", "ERR ")):
            log["errors"].append(s)
        if log["begin"] and not log["ended"] and (ROW3.fullmatch(s) or ROW5.fullmatch(s)):
            log["rows"] += 1
            log["last_row"] = s
        if s.startswith("BEGIN") and not log["begin"]:
            log["begin"] = s
        if s.startswith("END ") and log["begin"] and not log["ended"]:
            log["end"], log["ended"] = s, True

    with Path(destination).open("xb") as out:
        def next_line():
            """Next complete line already received (bytes stay in the transcript either way), or None."""
            while b"\n" in buf:
                line, _, rest = buf.partition(b"\n")
                buf[:] = rest
                s = line.decode("ascii", errors="replace").strip()
                if s:
                    handle(s)
                    return s
            return None

        def pump(duration, want=None, stop_on_end=False, idle=None):
            """Read for up to `duration` s. Returns the first complete line matching `want` (or the END line when
            stop_on_end), else None. Lines are only reported once complete, so fragments never match."""
            deadline = clock() + duration
            while True:
                s = next_line()
                while s is not None:
                    if want and want(s):
                        return s
                    if stop_on_end and log["ended"]:
                        return s
                    s = next_line()
                if stop_on_end and log["ended"]:
                    return None
                now = clock()
                if now >= deadline:
                    return None
                waiting = getattr(ser, "in_waiting", 0) or 0
                chunk = ser.read(min(65536, max(1, waiting)))
                now = clock()
                if not chunk:
                    if idle is not None and now - state["last_byte"] > idle:
                        raise CaptureAbort(f"no data for {idle:g} s after recording started")
                    continue
                state["last_byte"] = now
                out.write(chunk)
                out.flush()
                log["bytes"] += len(chunk)
                if log["bytes"] > MAX_BYTES:
                    raise CaptureAbort("serial transcript exceeded 4 MB")
                buf.extend(chunk)

        try:
            pump(1.0)                                       # boot banner, if the board reset when the port opened
            # R4.1-final: opening the port resets the ESP32 (DTR/RTS auto-reset; the 0x00/0x80 bytes at the start
            # of genuine transcripts are its boot ROM text at 115200 baud). The boot banner is only a STARTUP
            # message: wait until it has finished, then judge the sensor only on fresh replies to "i".
            log["startup_banner"] = {k: log[k] for k in ("sensor_found", "config_ok", "registers")}
            settle_end = clock() + INIT_SETTLE_MAX_S
            while clock() < settle_end and clock() - state["last_byte"] < INIT_QUIET_S:
                pump(0.1)
            attempts = []
            for attempt in range(1, INIT_ATTEMPTS + 1):
                log["sensor_found"] = log["config_ok"] = log["registers"] = None      # fresh reply only
                command("i")
                got = pump(3.0, lambda s: s.startswith("# commands") or s.startswith("COMMANDS")
                           or (s.startswith("INFO WG3")))
                devid = (log["registers"] or {}).get("DEVID")
                attempts.append(dict(attempt=attempt, reply=bool(got), sensor_found=log["sensor_found"],
                                     config_ok=log["config_ok"], devid=devid))
                if log["protocol"] != "I2C2":
                    break                                   # DAQ 1.1 / WG3 sketch: single check as before
                if log["sensor_found"] is True and log["config_ok"] is True and devid == "0xE5":
                    break
                if attempt < INIT_ATTEMPTS:
                    print(f"Sensor initialisation attempt {attempt} of {INIT_ATTEMPTS} failed "
                          f"(found={log['sensor_found']}, config_ok={log['config_ok']}): asking again ...", flush=True)
                    pump(INIT_RETRY_GAP_S)
            log["init_attempts"] = attempts
            if log["protocol"] is None:
                raise CaptureAbort("no WingGuard firmware answered 'i' (wrong COM port, firmware or baud rate; "
                                   "close Arduino Serial Monitor)")
            if log["sensor_found"] is False:
                raise CaptureAbort("firmware reports the accelerometer is NOT found: recording not started "
                                   f"({len(attempts)} fresh 'i' attempts)")
            if log["protocol"] in ("DAQ1.1", "I2C2"):
                if log["sensor_found"] is not True:
                    raise CaptureAbort(f"{log['firmware']} did not report '# ADXL345 found': recording not started")
                if log["protocol"] == "I2C2":
                    if log["config_ok"] is None:
                        pump(1.0, lambda s: s.startswith("# config_ok"))
                    if log["config_ok"] is not True or (log["registers"] or {}).get("DEVID") != "0xE5":
                        raise CaptureAbort("ADXL345 register check failed (fresh reply needs DEVID=0xE5 and "
                                           f"config_ok=1) after {len(attempts)} 'i' attempts: "
                                           + json.dumps(log["registers"]) + "; recording not started")
                want_rate = rate or (100 if log["protocol"] == "I2C2" else 400)
                log["rate_requested"] = want_rate
                command(f"rate {want_rate}")
                got = pump(3.0, lambda s: s == f"# rate={want_rate}" or s.startswith("ERROR"))
                if got != f"# rate={want_rate}":
                    raise CaptureAbort(f"firmware did not confirm 'rate {want_rate}': " + (got or "no reply within 3 s"))
                command("axis " + axis)
                got = pump(3.0, lambda s: s == "# axis=" + axis or s.startswith("ERROR"))
                if got != "# axis=" + axis:
                    raise CaptureAbort(f"firmware did not confirm 'axis {axis}': " + (got or "no reply within 3 s"))
            elif axis != "z":
                raise CaptureAbort("the WG3 diagnostic sketch records the z axis only")
            command(f"r {seconds}")
            first = pump(4.0, lambda s: s.startswith("BEGIN") or s.startswith("ERROR"))
            if not first or not first.startswith("BEGIN"):
                raise CaptureAbort("recording did not start: " + (first or "no BEGIN within 4 s"))
            state["last_byte"] = clock()
            print("Recording... keep the setup still, then tap once if this is a tap trial.", flush=True)
            total = seconds + 15
            t_end = clock() + total
            while not log["ended"] and clock() < t_end:
                hit = pump(min(0.5, max(0.01, t_end - clock())), lambda s: s.startswith("ERROR"),
                           stop_on_end=True, idle=idle_after_begin)
                if hit and hit.startswith("ERROR") and not log["ended"]:
                    pump(2.0, stop_on_end=True)             # DAQ 1.1 prints END right after an ERROR: keep it
                    break
            if log["ended"]:
                log["reason"] = "END received" + (" after a DAQ error" if log["errors"] else "")
            elif log["errors"]:
                log["reason"] = "DAQ error, and no END within 2 s: " + log["errors"][-1]
            else:
                log["reason"] = f"no END within {total} s"
        except CaptureAbort as exc:
            log["reason"] = str(exc)
        except KeyboardInterrupt:
            log["reason"] = "stopped by the operator (Ctrl+C)"
            try:
                command("s")
            except Exception:
                pass
        except Exception as exc:                            # serial port vanished, driver error, ...
            log["reason"] = f"serial error: {type(exc).__name__}: {exc}"
        if buf:
            log["unterminated_tail_bytes"] = len(buf)
    log["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    return log


def list_ports():
    try:
        from serial.tools import list_ports as lp
    except ImportError:
        print("pyserial is not installed. Run SETUP_BASIC_WINDOWS.bat first.")
        return []
    ports = list(lp.comports())
    if not ports:
        print("No serial ports found. Plug in the ESP32 USB cable and check the CP210x driver.")
    for p in ports:
        hint = "  <- likely the ESP32 (CP210x)" if "CP210" in (p.description or "") else ""
        print(f"{p.device}: {p.description}{hint}")
    return ports


_SM_TIMESTAMP = re.compile(r"^\s*\d{1,2}:\d{2}:\d{2}(?:\.\d{1,3})?\s*->\s?")


def import_serial_monitor(source, dest_dir):
    """Offline import of a saved Arduino Serial Monitor session (copy/paste or log file).
    Each BEGIN..END block becomes one recording, preceded by the latest firmware banner/confirmation lines before it.
    Only the Serial Monitor's own "hh:mm:ss.mmm -> " time prefixes are removed; sample lines are copied unchanged.
    The original file is kept byte for byte as <name>.serial_monitor_original. Returns the new recording paths."""
    source, dest_dir = Path(source), Path(dest_dir)
    raw = source.read_bytes()
    if len(raw) > MAX_BYTES:
        raise ValueError("File exceeds 4 MB.")
    check_supported(source, raw)
    lines = [_SM_TIMESTAMP.sub("", ln.rstrip("\r")) for ln in decode_text(raw).split("\n")]
    blocks, header, cur = [], [], None
    for ln in lines:
        st = ln.strip()
        if st.startswith("BEGIN"):
            if cur is not None:
                blocks.append(cur)                         # previous BEGIN never reached END: kept, will be PARTIAL
            banner = max((i for i, h in enumerate(header) if h.strip().startswith("# WingGuard")), default=0)
            cur = {"header": [h for h in header[banner:] if h.strip()], "body": [ln]}
            header = []
        elif cur is not None:
            cur["body"].append(ln)
            if st.startswith("END "):
                blocks.append(cur)
                cur = None
        else:
            header.append(ln)
    if cur is not None:
        blocks.append(cur)
    dest_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", source.stem)[:50]
    with open(dest_dir / f"SM_{stamp}_{stem}.serial_monitor_original", "xb") as fh:
        fh.write(raw)
    out = []
    for k, b in enumerate(blocks, 1):
        text = "\n".join([f"# IMPORTED from Arduino Serial Monitor file {source.name} (block {k} of {len(blocks)}); "
                          "Serial Monitor time prefixes removed, sample lines unchanged"] + b["header"] + b["body"])
        dest = dest_dir / f"SM_{stamp}_{stem}_block{k:02d}.txt"
        with open(dest, "x", encoding="utf-8", newline="\n") as fh:
            fh.write(text.rstrip("\n") + "\n")
        out.append(dest)
    if not blocks:
        print("No BEGIN line found: nothing was recorded in this Serial Monitor session (original kept).")
    for f in out:
        print(f"Imported: {f}")
    return out


def open_port(port, baud=DEFAULT_BAUD, no_reset=False):
    """Open the serial port. Default = exactly the R3 call that produced the genuine recordings (the ESP32 resets).
    no_reset=True holds DTR and RTS de-asserted from the start, so the ESP32 DevKit auto-reset circuit is not
    triggered and the running firmware keeps its state (as when a terminal opens without resetting the board)."""
    import serial
    if not no_reset:
        return serial.Serial(port, baud, timeout=0.05, write_timeout=2)
    s = serial.Serial()
    s.port, s.baudrate, s.timeout, s.write_timeout = port, baud, 0.05, 2
    s.dtr = False
    s.rts = False
    s.open()
    return s


def _reply_state(segment):
    """Sensor state from ONE fresh reply to 'i' (not from the boot banner)."""
    found = None
    regs, ok, fw = {}, None, None
    for line in segment.splitlines():
        ls = line.strip()
        if ls.startswith("# WingGuard") and fw is None:
            fw = ls[2:]
        if ls.startswith("# ADXL345 found") or (ls.startswith("INFO") and "sensor=ADXL345" in ls):
            found = True
        elif "NOT found" in ls or "sensor=NOT_FOUND" in ls:
            found = False
        if ls.startswith("# registers "):
            regs = kv(ls)
        if ls.startswith("# config_ok="):
            ok = ls.endswith("=1")
    return dict(firmware=fw, sensor_found=found, config_ok=ok, registers=regs, devid=regs.get("DEVID"))


def sensor_check(port, baud=DEFAULT_BAUD, clock=time.monotonic, ser=None, no_reset=False):
    """Passive check: open the port, wait for any boot output to finish, then send only 'i' (up to INIT_ATTEMPTS
    times, judging each fresh reply). Saves everything received, byte for byte."""
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    folder = Path("recordings") / "checks"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"sensor_check_{stamp}_{uuid.uuid4().hex[:6]}.txt"
    received = bytearray()
    attempts, last = [], ""

    def read_for(seconds, until=None, start=0):
        end = clock() + seconds
        while clock() < end:
            chunk = s_.read(4096)
            received.extend(chunk)
            if until and any(k in received[start:] for k in until):
                return True
        return False

    def talk():
        nonlocal last
        read_for(1.0)                                            # boot text if the board reset on port open
        quiet_end = clock() + INIT_SETTLE_MAX_S
        while clock() < quiet_end:                               # wait until the boot output is silent
            n = len(received)
            read_for(INIT_QUIET_S)
            if len(received) == n:
                break
        for attempt in range(1, INIT_ATTEMPTS + 1):
            start = len(received)
            s_.write(b"i\n")
            s_.flush()
            got = read_for(3.0, (b"# commands", b"COMMANDS", b"READY"), start)
            last = received[start:].decode("ascii", errors="replace")
            st = _reply_state(last)
            attempts.append(dict(attempt=attempt, reply=got, sensor_found=st["sensor_found"],
                                 config_ok=st["config_ok"], devid=st["devid"]))
            if not (st["firmware"] or "").startswith("WingGuard I2C DAQ"):
                break
            if st["sensor_found"] and st["config_ok"] and st["devid"] == "0xE5":
                break
            if attempt < INIT_ATTEMPTS:
                read_for(INIT_RETRY_GAP_S)

    try:
        if ser is not None:
            s_ = ser
            talk()
        else:
            with open_port(port, baud, no_reset) as s_:
                time.sleep(2.0)
                talk()
        reason = "reply received" if received else "no reply (wrong COM port, baud rate or firmware?)"
    except Exception as exc:
        reason = f"could not use {port}: {exc}"
    path.write_bytes(bytes(received))
    st = _reply_state(last)
    print(clean_startup_noise(received.decode("ascii", errors="replace")).strip() or "(nothing received)")
    ok = st["config_ok"]
    if ok and st["devid"] != "0xE5":
        ok = False
    print(f"\nSensor check: {reason}. Fresh reply after {len(attempts)} attempt(s): found={st['sensor_found']} "
          f"DEVID={st['devid']} config_ok={ok}. Saved: {path.resolve()}")
    return dict(reason=reason, config_ok=ok, registers=st["registers"], sensor_found=st["sensor_found"],
                devid=st["devid"], attempts=attempts, fresh_reply=last, transcript=str(path), no_reset=no_reset)


def live_capture(port, axis, seconds, label, out_root, open_browser=True, rate=None, baud=DEFAULT_BAUD,
                 no_reset=False):
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    name = f"{label}_{stamp}_{uuid.uuid4().hex[:6]}"
    rec_dir = Path("recordings") / label
    rec_dir.mkdir(parents=True, exist_ok=True)
    raw = rec_dir / f"{name}.txt"
    try:
        import serial
    except ImportError:
        sys.exit("pyserial is not installed. Run SETUP_BASIC_WINDOWS.bat first.")
    try:
        with open_port(port, baud, no_reset) as ser:
            time.sleep(2.0)
            log = capture_stream(ser, seconds, axis, raw, rate=rate)
    except Exception as exc:
        log = dict(tool=VERSION, reason=f"could not open {port}: {exc}", bytes=0, ended=False)
        if not raw.exists():
            raw.write_bytes(b"")
    log.update(port=port, baud=baud, label=label, transcript=str(raw), no_reset=no_reset)
    (rec_dir / f"{name}.capture_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"Capture ended: {log.get('reason')}. Raw transcript: {raw.resolve()}")
    out = Path(out_root) / name
    try:
        report(raw, out, open_browser, capture_log=log)
    except (OSError, ValueError) as exc:
        print(f"Report not produced: {exc}")
    return log


# ============================================================================ command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=VERSION)
    ap.add_argument("--import-file", nargs="+", help="one or more TXT/CSV recordings or folders")
    ap.add_argument("--list-ports", action="store_true")
    ap.add_argument("--port", help="COM port for passive live capture, e.g. COM10")
    ap.add_argument("--axis", type=str.lower, choices=["x", "y", "z"], default="z")
    ap.add_argument("--seconds", type=int, choices=range(3, 16), default=8)
    ap.add_argument("--rate", type=int, choices=RATES, help="samples/s (default: 100 for I2C DAQ 2.0)")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    ap.add_argument("--check", action="store_true", help="with --port: send only 'i' and show the sensor registers")
    ap.add_argument("--no-reset", action="store_true",
                    help="open the port with DTR/RTS held low so the ESP32 is not reset (default: R3 behaviour)")
    ap.add_argument("--import-serial-monitor", metavar="FILE",
                    help="split a saved Arduino Serial Monitor log into one recording per BEGIN..END block")
    ap.add_argument("--label", choices=["Stationary", "Reference", "Modified"], default="Stationary")
    ap.add_argument("--compare-ref", nargs="+", help="reference recordings (files or folders)")
    ap.add_argument("--compare-mod", nargs="+", help="mass-modified recordings (files or folders)")
    ap.add_argument("--mass-g", type=float)
    ap.add_argument("--setup", default="")
    ap.add_argument("--fmin", type=float, default=DEFAULT_FMIN)
    ap.add_argument("--fmax", type=float, default=DEFAULT_FMAX)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--out-dir", default="basic_results")
    a = ap.parse_args(argv)
    modes = sum(bool(x) for x in (a.import_file, a.port, a.list_ports, a.compare_ref or a.compare_mod,
                                  a.import_serial_monitor))
    if modes != 1:
        ap.error("Choose exactly one of --import-file, --port, --list-ports or --compare-ref/--compare-mod.")
    if not (0 < a.fmin < a.fmax <= 1000):
        ap.error("Use 0 < fmin < fmax <= 1000 Hz.")
    if a.list_ports:
        list_ports()
        return 0
    run = Path(a.out_dir) / (datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
    if a.import_serial_monitor:
        files = import_serial_monitor(a.import_serial_monitor, Path("recordings") / a.label)
        if files:
            report_many(files, Path(a.out_dir) / (datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_serial_monitor"),
                        not a.no_browser, a.fmin, a.fmax)
        return 0
    if a.port and a.check:
        sensor_check(a.port, a.baud, no_reset=a.no_reset)
        return 0
    if a.check:
        ap.error("--check needs --port.")
    if a.port:
        live_capture(a.port, a.axis, a.seconds, a.label, a.out_dir, not a.no_browser, a.rate, a.baud, a.no_reset)
        return 0
    if a.compare_ref or a.compare_mod:
        if not (a.compare_ref and a.compare_mod):
            ap.error("Give both --compare-ref and --compare-mod.")
        try:
            compare(a.compare_ref, a.compare_mod, run, not a.no_browser, a.fmin, a.fmax, a.mass_g, a.setup)
        except (OSError, ValueError) as exc:
            sys.exit(f"Comparison stopped: {exc}")
        return 0
    try:
        report_many(a.import_file, run, not a.no_browser, a.fmin, a.fmax)
    except (OSError, ValueError) as exc:
        sys.exit(f"Diagnostic stopped: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
