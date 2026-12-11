"""Offline, descriptive analysis of single-axis legacy DAQ 1.1 recordings.
No serial communication, actuator control, or WG3 qualification.
"""
from __future__ import annotations
import hashlib
import re
import numpy as np
from scipy.signal import periodogram

ROW = re.compile(r'\s*(\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*')
HEADER = 'time_us,hammer_counts,accel_counts'


def parse_recording(text: str):
    if len(text) > 4_000_000:
        raise ValueError('Recording exceeds 4 MB.')
    lines = [s.strip().lstrip('\ufeff') for s in text.splitlines() if s.strip()]
    begins = [i for i, s in enumerate(lines) if s.startswith('BEGIN ')]
    ends = [i for i, s in enumerate(lines) if s.startswith('END ')]
    meta = {'format': 'bare CSV (unverified)', 'axis': None, 'sensor': None}
    if begins or ends:
        if len(begins) != 1 or len(ends) != 1 or begins[0] >= ends[0]:
            raise ValueError('Import exactly one complete BEGIN/END recording per file.')
        b, e = begins[0], ends[0]
        kv = dict(re.findall(r'(\w+)=([^\s]+)', lines[b]))
        end = dict(re.findall(r'(\w+)=([^\s]+)', lines[e]))
        if any(end.get(k, '0') != '0' for k in ('lost', 'errors', 'stopped')):
            raise ValueError('DAQ reported missing samples, errors or early termination.')
        if kv.get('sensor') != 'adxl345' or kv.get('axis') not in ('x','y','z'):
            raise ValueError('Expected an ADXL345 legacy recording with a declared axis.')
        if 'samples' not in end or 'lost' not in end or 'rate' not in kv:
            raise ValueError('Incomplete legacy recording metadata.')
        meta = {'format':'legacy serial transcript (unverified)', 'axis':kv['axis'], 'sensor':kv['sensor'], 'rate':float(kv['rate']), 'samples':int(end['samples'])}
        lines = lines[b+1:e]
    if lines and lines[0].replace(' ','').lower() == HEADER:
        lines = lines[1:]
    if not 128 <= len(lines) <= 100_000:
        raise ValueError('Require 128–100,000 numerical samples in one recording.')
    rows = []
    for i,s in enumerate(lines):
        m = ROW.fullmatch(s)
        if not m:
            raise ValueError(f'Invalid numerical row {i+1}; preserve errors in the original transcript.')
        row = tuple(map(int,m.groups()))
        if row[0] > 2**32-1 or not 0 <= row[1] <= 4095 or not -4096 <= row[2] <= 4095:
            raise ValueError(f'Out-of-range timestamp or ADC/acceleration count at row {i+1}.')
        rows.append(row)
    if 'samples' in meta and len(rows) != meta['samples']:
        raise ValueError('END sample count differs from numerical row count.')
    a = np.asarray(rows, dtype=np.int64)
    return a, meta


def analyse(text: str, fmin: float, fmax: float, axis: str):
    if not (np.isfinite(fmin) and np.isfinite(fmax) and 0 < fmin < fmax <= 1000):
        raise ValueError('Choose a valid positive frequency band (maximum 1000 Hz).')
    if axis not in ('x','y','z'):
        raise ValueError('Declare the actual measured axis.')
    a, meta = parse_recording(text)
    if meta['axis'] is not None and meta['axis'] != axis:
        raise ValueError('Declared axis differs from the transcript.')
    t = (a[:,0]-a[0,0])*1e-6
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError('Timestamps must be strictly increasing.')
    step = float(np.median(dt)); fs = 1/step
    if not 10 <= fs <= 4000 or np.max(dt) > 1.5*step or np.max(np.abs(dt-step)) > .25*step:
        raise ValueError('Timing is outside the legacy screen (10–4000 Hz, no gaps, ≤25% interval deviation).')
    if 'rate' in meta and (not np.isfinite(meta['rate']) or meta['rate']<=0 or abs(fs/meta['rate']-1) > .1):
        raise ValueError('Measured sampling rate differs by >10% from the declared DAQ rate.')
    if fmax >= .45*fs:
        raise ValueError(f'Upper frequency must be below 45% of measured sample rate ({.45*fs:.2f} Hz).')
    if t[-1] < 1:
        raise ValueError('Need at least one second of recorded data.')
    x = a[:,2].astype(float)
    if np.any(np.abs(x)>=4095):
        raise ValueError('Potential acceleration clipping at full-scale counts.')
    if np.ptp(x) < 4:
        raise ValueError('Insufficient acceleration variation (less than four counts).')
    # Resample onto a uniform grid over the original span; never extrapolate.
    uniform = np.linspace(0, t[-1], len(t))
    y = np.interp(uniform,t,x)
    uniform_fs = (len(t)-1)/t[-1]
    f, p = periodogram(y, fs=uniform_fs, window='hann', detrend='constant', scaling='spectrum')
    mask = (f>=fmin)&(f<=fmax)
    fi, amp = f[mask], np.sqrt(p[mask])
    if len(fi)<3 or not np.max(amp)>0:
        raise ValueError('Frequency band contains fewer than three useful bins.')
    j = int(np.argmax(amp))
    if j in (0,len(fi)-1):
        raise ValueError('Dominant bin lies on the selected band edge; review frequency band.')
    floor = max(float(np.median(amp)), 1e-12)
    if amp[j]/floor < 3:
        raise ValueError('No dominant candidate at least three times the median spectral amplitude.')
    # Time series display is bounded; the spectrum uses every sample.
    idx = np.unique(np.linspace(0,len(t)-1,min(2400,len(t)),dtype=int))
    # Include peak in bounded spectrum preview, if decimation is necessary.
    si = np.unique(np.r_[np.linspace(0,len(fi)-1,min(3000,len(fi)),dtype=int),j])
    return {'origin':'LEGACY_UNVERIFIED', 'qualified':False, 'axis':axis, 'metadata':meta,
        'raw_sha256':hashlib.sha256(text.encode()).hexdigest(),
        'samples_sha256':hashlib.sha256(a.astype('<i8').tobytes()).hexdigest(),
        'samples':len(t),'duration_s':float(t[-1]),'sample_rate_hz':float(fs),
        'resolution_hz':float(uniform_fs/len(t)), 'candidate_hz':float(fi[j]),
        'peak_to_median':float(amp[j]/floor), 'band_hz':[fmin,fmax],
        'time_s':t[idx].tolist(), 'accel_counts':x[idx].tolist(),
        'frequency_hz':fi[si].tolist(), 'spectrum_rms_counts':amp[si].tolist()}
