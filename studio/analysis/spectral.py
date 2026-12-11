"""Unit-aware one-sided Hann FFT amplitude spectrum and Welch PSD (A05)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks, welch


@dataclass
class FFTSpectrum:
    freqs_hz: np.ndarray
    amplitude: np.ndarray
    units: str
    window: str
    sample_count: int
    nfft: int
    physical_resolution_hz: float
    bin_spacing_hz: float
    normalization: str
    mean_removed: bool
    dc_value: float

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "units": self.units,
            "window": self.window,
            "sample_count": self.sample_count,
            "nfft": self.nfft,
            "physical_resolution_hz": self.physical_resolution_hz,
            "bin_spacing_hz": self.bin_spacing_hz,
            "normalization": self.normalization,
            "mean_removed": self.mean_removed,
            "dc_value": self.dc_value,
        }


@dataclass
class WelchSpectrum:
    freqs_hz: np.ndarray
    psd: np.ndarray
    units: str
    window: str
    sample_count: int
    nperseg: int
    noverlap: int
    n_segments: int
    bin_width_hz: float
    normalization: str

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "units": self.units,
            "window": self.window,
            "sample_count": self.sample_count,
            "nperseg": self.nperseg,
            "noverlap": self.noverlap,
            "n_segments": self.n_segments,
            "bin_width_hz": self.bin_width_hz,
            "normalization": self.normalization,
        }


def compute_fft_amplitude(
    sig: np.ndarray,
    fs: float,
    *,
    units: str = "m/s2",
    remove_mean: bool = False,
    nfft: Optional[int] = None,
) -> FFTSpectrum:
    """Compute one-sided Hann-windowed FFT amplitude spectrum (A05).

    Scaling:
    - Interior bins: 2 / sum(window)
    - DC bin (k=0) and Nyquist bin (k=N/2 when even): 1 / sum(window)
    - Physical resolution is always fs / N regardless of zero-padding (nfft).
    """
    x = np.asarray(sig, dtype=float)
    n = len(x)
    if n < 2:
        raise ValueError("FFT requires at least 2 samples")
    dc_val = float(np.mean(x))
    x_proc = x - dc_val if remove_mean else x.copy()

    # Periodic Hann window for spectral analysis
    win = np.hanning(n)
    win_sum = float(np.sum(win))
    if win_sum <= 0:
        raise ValueError("Invalid window sum")

    n_fft = int(nfft) if nfft is not None else n
    if n_fft < n:
        raise ValueError(f"nfft ({n_fft}) must be >= sample count ({n})")

    xw = x_proc * win
    spec = np.fft.rfft(xw, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    amp = np.abs(spec) / win_sum
    if n_fft % 2 == 0:
        if amp.size > 2:
            amp[1:-1] *= 2.0
    else:
        if amp.size > 1:
            amp[1:] *= 2.0

    return FFTSpectrum(
        freqs_hz=freqs,
        amplitude=amp,
        units=units,
        window="hann",
        sample_count=n,
        nfft=n_fft,
        physical_resolution_hz=float(fs / n),
        bin_spacing_hz=float(fs / n_fft),
        normalization="one-sided coherent amplitude (interior: 2/sum(w), DC/Nyquist: 1/sum(w))",
        mean_removed=remove_mean,
        dc_value=dc_val,
    )


def compute_welch_psd(
    sig: np.ndarray,
    fs: float,
    *,
    units: str = "m/s2",
    max_nperseg: int = 2048,
    noverlap: Optional[int] = None,
) -> WelchSpectrum:
    """Compute one-sided Hann Welch PSD with explicit segment metadata and units (A05)."""
    x = np.asarray(sig, dtype=float)
    n = len(x)
    psd_units = "(m/s2)^2/Hz" if units == "m/s2" else "counts^2/Hz"
    if n < 16:
        return WelchSpectrum(
            freqs_hz=np.array([0.0]),
            psd=np.array([0.0]),
            units=psd_units,
            window="hann",
            sample_count=n,
            nperseg=n,
            noverlap=0,
            n_segments=1,
            bin_width_hz=float(fs / max(n, 1)),
            normalization="density",
        )

    x_zm = x - np.mean(x)
    nperseg = min(int(max_nperseg), n)
    nover = nperseg // 2 if noverlap is None else int(noverlap)
    step = max(1, nperseg - nover)
    n_segments = 1 + max(0, (n - nperseg) // step)

    f, p = welch(
        x_zm,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nover,
        detrend="constant",
        scaling="density",
    )
    return WelchSpectrum(
        freqs_hz=f,
        psd=p,
        units=psd_units,
        window="hann",
        sample_count=n,
        nperseg=nperseg,
        noverlap=nover,
        n_segments=n_segments,
        bin_width_hz=float(fs / nperseg),
        normalization="density",
    )


def find_candidate_peak(
    freqs: np.ndarray,
    psd: np.ndarray,
    fs: float,
    fmax_hz: float,
    fmin_hz: float = 3.0,
) -> Optional[Tuple[float, float]]:
    """Identify the strongest prominent interior spectral peak in [fmin_hz, min(fmax_hz, 0.45*fs)]."""
    upper = min(float(fmax_hz), 0.45 * fs)
    select = (freqs >= fmin_hz) & (freqs <= upper)
    f_band = freqs[select]
    p_band = psd[select]
    if f_band.size < 5 or float(np.max(p_band, initial=0.0)) <= 0.0:
        return None
    med = float(np.median(p_band))
    max_p = float(np.max(p_band))
    indices, _ = find_peaks(p_band, prominence=max(5.0 * med, 0.05 * max_p))
    if indices.size == 0:
        return None
    strongest = int(max(indices, key=lambda i: p_band[i]))
    return float(f_band[strongest]), float(p_band[strongest] / max_p)
