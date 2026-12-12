#!/Users/yusong/miniforge3/bin/python
import numpy as np
import pytest
from obspy import Trace
from scipy import signal
from scipy.io import wavfile

from pyseisaudio import convert


def read_audio(trace, directory, **options):
    (result,) = convert(trace, audio_only=True, output_dir=directory, **options)
    assert result.mp4 is None
    sr, pcm = wavfile.read(result.wav)
    assert pcm.dtype == np.int16
    assert result.duration == len(pcm) / sr
    return sr, pcm


def test_direct(mixed, tmp_path):
    sr, pcm = read_audio(mixed, tmp_path)
    assert sr == 48000
    assert pcm.shape == (96000,)
    spectrum = np.abs(np.fft.rfft(pcm))
    assert set(np.argsort(spectrum)[-2:]) == {20, 2000}  # 10 Hz and 1 kHz
    assert np.max(abs(pcm)) == round(0.9 * 32767)


def test_vco_pitch(mixed, tmp_path):
    sr, stereo = read_audio(mixed, tmp_path, mode="vco", carrier=900, deviation=240)
    assert stereo.shape == (96000, 2)
    assert np.argmax(abs(np.fft.rfft(stereo[:, 0]))) == 2000
    phase = np.unwrap(np.angle(signal.hilbert(stereo[:, 1].astype(float))))
    pitch = np.diff(phase) * sr / (2 * np.pi)
    expected = 900 + 240 * np.sin(2 * np.pi * 10 * np.arange(1, len(stereo)) / sr)
    # Exclude filter and Hilbert boundary transients.
    inner = slice(4800, -4800)
    assert np.corrcoef(pitch[inner], expected[inner])[0, 1] > 0.999
    assert np.median(abs(pitch[inner] - expected[inner])) < 1.0


def test_out_of_band_does_not_fold_or_amplify_roundoff(mixed, tmp_path):
    t = np.arange(len(mixed)) / mixed.stats.sampling_rate
    mixed.data = np.sin(2 * np.pi * 35 * t)
    _, filtered = read_audio(mixed, tmp_path, speed=1000)
    assert not filtered.any()
    mixed.data += np.sin(2 * np.pi * 2 * t)
    _, audio = read_audio(mixed, tmp_path, speed=1000)
    mag = abs(np.fft.rfft(audio))
    assert mag.argmax() == 2000
    assert mag[13000] < mag[2000] * 1e-5


def test_bandpass_and_fractional_speed(mixed, tmp_path):
    sr, audio = read_audio(mixed, tmp_path, highpass=1, lowpass=5, speed=123.45, sample_rate=44100)
    assert len(audio) == round(1000 * 44100 / 123.45)
    magnitude = abs(np.fft.rfft(audio))
    assert magnitude.argmax() == 2000
    assert magnitude[20] < 1e-3 * magnitude[2000]


@pytest.mark.parametrize("mode", ["direct", "vco"])
@pytest.mark.parametrize("constant", [0.0, 0.1])
def test_silence(mode, constant, tmp_path):
    tr = Trace(np.full(40, constant), header={"sampling_rate": 20})
    _, audio = read_audio(tr, tmp_path, mode=mode)
    assert not audio.any()


@pytest.mark.parametrize(
    "options",
    [
        {"speed": 0},
        {"speed": float("inf")},
        {"speed": 1e10},
        {"mode": "other"},
        {"sample_rate": 0},
        {"highpass": -1},
        {"lowpass": 50},
        {"highpass": 3, "lowpass": 2},
        {"mode": "vco", "crossover": 50},
        {"mode": "vco", "carrier": 24000},
        {"mode": "vco", "deviation": 800},
        {"mode": "vco", "lowpass": 0.2},
        {"start": -1},
        {"end": 1, "start": 1},
    ],
)
def test_invalid_audio_options(mixed, tmp_path, options):
    with pytest.raises(ValueError):
        read_audio(mixed, tmp_path, **options)
    assert not list(tmp_path.iterdir())
