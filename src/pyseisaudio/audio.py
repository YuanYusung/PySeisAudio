#!/Users/yusong/miniforge3/bin/python
"""Signal processing in seismic seconds, followed by conversion to playback time."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class AudioOptions:
    mode: str = "direct"
    speed: float = 500.0
    sample_rate: int = 48000
    highpass: float | None = None
    lowpass: float | None = None
    crossover: float = 0.5
    carrier: float = 800.0
    deviation: float = 300.0

    def validate(self, fs: float) -> None:
        if not isfinite(fs) or fs <= 0:
            raise ValueError("Trace sampling rate must be finite and positive")
        if self.mode not in ("direct", "vco"):
            raise ValueError("mode must be 'direct' or 'vco'")
        if not isfinite(self.speed) or self.speed <= 0:
            raise ValueError("speed must be finite and positive")
        if not isinstance(self.sample_rate, int) or not 8000 <= self.sample_rate <= 192000:
            raise ValueError("sample_rate must be an integer from 8000 to 192000 Hz")
        for name in ("highpass", "lowpass"):
            value = getattr(self, name)
            if value is not None and not 0 < value < fs / 2:
                raise ValueError(f"{name} must be between 0 and trace Nyquist ({fs / 2:g} Hz)")
        if self.highpass is not None and self.lowpass is not None and self.highpass >= self.lowpass:
            raise ValueError("highpass must be lower than lowpass")
        if self.mode == "vco":
            if not 0 < self.crossover < fs / 2:
                raise ValueError(f"crossover must be between 0 and trace Nyquist ({fs / 2:g} Hz)")
            if self.lowpass is not None and self.lowpass <= self.crossover:
                raise ValueError("lowpass must exceed the VCO crossover for the high band")
            if not (0 < self.deviation < self.carrier < self.sample_rate / 2 - self.deviation):
                raise ValueError("carrier ± deviation must stay inside (0, sample_rate/2)")

    @property
    def lower_edge(self) -> float | None:
        if self.mode == "vco":
            return max(self.highpass or 0, self.crossover)
        return self.highpass


def _filter(x, fs, cutoff, kind):
    sos = signal.butter(4, cutoff, btype=kind, fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, padlen=min(len(x) - 1, 3 * (2 * len(sos) + 1)))


def _unit(x, reference=0.0):
    peak = max(reference, np.max(np.abs(x)))
    return x / peak if peak else np.zeros_like(x)


def _compress(x, n):
    # Fourier resampling truncates frequencies above playback Nyquist before
    # decimation. Targeting an exact count also handles non-integral speed ratios.
    return signal.resample(x, n) if len(x) != n else x.copy()


def render_audio(raw: np.ndarray, fs: float, options: AudioOptions):
    """Return the processed seismic trace for plotting and mono/stereo int16 PCM."""
    options.validate(fs)
    if raw.ndim != 1 or len(raw) < 2 or not np.isfinite(raw).all():
        raise ValueError("Expected at least two finite samples in a continuous trace")
    count = round(len(raw) * options.sample_rate / (fs * options.speed))
    if count < 1:
        raise ValueError("Trace is shorter than one audio sample at this speed")
    x = raw.astype(np.float64, copy=False)
    x = x - x.mean() if np.ptp(x) else np.zeros_like(x)
    processed = x
    if options.lower_edge is not None:
        processed = _filter(processed, fs, options.lower_edge, "highpass")
    if options.lowpass is not None:
        processed = _filter(processed, fs, options.lowpass, "lowpass")

    # Do not amplify roundoff when the entire signal is above playback Nyquist.
    audio = _unit(_compress(processed, count), np.max(np.abs(processed)))
    if options.mode == "vco":
        low = _filter(x, fs, options.crossover, "lowpass")
        control = _unit(_compress(low, count))
        frequency = options.carrier + options.deviation * control
        # Integrate instantaneous frequency. Multiplying frequency by elapsed
        # time would introduce an extra, time-dependent pitch shift.
        phase = (2 * np.pi / options.sample_rate) * np.cumsum(frequency)
        envelope = np.abs(signal.hilbert(x)) + np.abs(signal.hilbert(low))
        # Suppress rapid beats in the summed envelopes so they don't mask pitch.
        limit = min(options.crossover, (options.carrier - options.deviation) / (2 * options.speed))
        envelope = _filter(envelope, fs, limit, "lowpass")
        gain = _unit(np.maximum(_compress(envelope, count), 0))
        audio = np.column_stack((audio, gain * np.sin(phase)))
    if not np.isfinite(audio).all():
        raise ValueError("Non-finite audio after filtering or resampling")
    return processed, np.rint(0.9 * 32767 * audio).astype(np.int16)
