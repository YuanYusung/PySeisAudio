#!/Users/yusong/miniforge3/bin/python
"""Check the media after AAC / H.264 encoding, including the drawn cursor."""

import subprocess
import sys

import numpy as np
import pytest
from obspy import Stream
from scipy.io import wavfile

from pyseisaudio import convert
from pyseisaudio.video import find_ffmpeg


@pytest.fixture(scope="module")
def ffmpeg():
    pytest.importorskip("PIL")
    pytest.importorskip("matplotlib")
    try:
        return find_ffmpeg()
    except RuntimeError:
        pytest.skip("Install the video extra to run the encoder tests")


def decode(binary, path, *args):
    return subprocess.check_output([binary, "-loglevel", "error", "-i", str(path), *args, "pipe:1"])


@pytest.mark.parametrize("mode, channels", [("direct", 1), ("vco", 2)])
def test_decoded_sync(ffmpeg, mixed, tmp_path, mode, channels):
    from pyseisaudio.plot import LEFT, PANELS, RIGHT

    mixed.data[50_000] += 10.0
    (result,) = convert(mixed, mode=mode, output_dir=tmp_path, width=640, fps=30)
    sr, wav = wavfile.read(result.wav)
    assert sr == 48000
    assert wav.shape == ((96000,) if channels == 1 else (96000, 2))
    assert result.duration == 2.0

    buf = decode(ffmpeg, result.mp4, "-vn", "-f", "f32le")
    audio = np.frombuffer(buf, dtype="<f4").reshape(-1, channels)
    # AAC can include up to one padded packet at the end.
    assert 0 <= len(audio) - len(wav) < 1024
    for decoded, reference in zip(audio[: len(wav)].T, wav.reshape(-1, channels).T, strict=True):
        assert np.corrcoef(decoded, reference)[0, 1] > 0.98
    pulse_s = np.argmax(abs(audio[:, 0])) / sr
    assert abs(pulse_s - 1.0) < 1 / 30

    # Find the warm cursor by its red/green contrast in the decoded pixels.
    raw = decode(ffmpeg, result.mp4, "-an", "-f", "rawvideo", "-pix_fmt", "rgb24")
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 360, 640, 3)
    assert len(frames) == 60
    for index in [0, 15, 30, 45, 59]:
        frame = frames[index].astype(float)
        for top, bottom in PANELS:
            red, green, _ = frame[top // 2 : bottom // 2].mean(axis=0).T
            col = np.argmax(red - green)
            assert red[col] - green[col] > 75
            cursor_s = (2 * col - LEFT) / (RIGHT - LEFT) * result.duration
            assert abs(cursor_s - index / 30) < 1 / 30
            if index == 30:
                assert abs(cursor_s - pulse_s) < 1 / 30


def test_fractional_last_frame_and_no_overwrite(ffmpeg, mixed, tmp_path):
    options = dict(output_dir=tmp_path, width=640, end=51, speed=100, fps=10)
    (first,) = convert(mixed, **options)
    original = first.mp4.read_bytes()
    first.wav.unlink()  # Only the MP4 remains. Neither file of the new pair may collide.
    (second,) = convert(mixed, **options)
    assert first.mp4.read_bytes() == original
    assert first.mp4 != second.mp4
    assert second.wav.stem == second.mp4.stem
    assert first.duration == 0.51
    pixels = decode(
        ffmpeg, second.mp4, "-an", "-vf", "scale=2:2", "-f", "rawvideo", "-pix_fmt", "rgb24"
    )
    assert len(pixels) == 6 * 2 * 2 * 3


def test_writer_failure_rolls_back_pair(mixed, tmp_path, monkeypatch):
    from pyseisaudio import video

    def fail(*args):
        raise RuntimeError("simulated encoder failure")

    monkeypatch.setattr(video, "find_ffmpeg", lambda: "unused")
    monkeypatch.setattr(video.VideoWriter, "write", fail)
    with pytest.raises(RuntimeError, match="simulated encoder failure"):
        convert(mixed, output_dir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "options", [{"width": 601}, {"fps": 0}, {"sample_rate": 10000}, {"fmax": 0}]
)
def test_bad_video_parameters(mixed, tmp_path, options):
    with pytest.raises(ValueError):
        convert(mixed, output_dir=tmp_path, **options)
    assert not list(tmp_path.iterdir())


def test_cli_multichannel_mp4(ffmpeg, mixed, tmp_path):
    seed = tmp_path / "three components.mseed"
    stream = Stream()
    for index, channel in enumerate(("BHZ", "BHN", "BHE")):
        tr = mixed.copy()
        tr.stats.channel = channel
        tr.data = np.roll(tr.data[:5000], index * 10)
        stream += tr
    stream.write(str(seed), format="MSEED")
    args = [
        sys.executable,
        "-m",
        "pyseisaudio",
        str(seed),
        "--mode",
        "vco",
        "--speed",
        "500",
        "--width",
        "640",
        "--fmax",
        "12",
    ]
    batch, selected = tmp_path / "batch", tmp_path / "selected"
    subprocess.run([*args, "-o", str(batch)], check=True)
    subprocess.run([*args, "--channel", "BHZ", "-o", str(selected)], check=True)
    assert len(list(batch.glob("*.mp4"))) == len(list(batch.glob("*.wav"))) == 3
    assert len(list(selected.iterdir())) == 2
    (wav,) = selected.glob("*.wav")
    assert ".BHZ_" in wav.name
    assert wav.read_bytes() == (batch / wav.name).read_bytes()
    assert len({path.read_bytes() for path in batch.glob("*.wav")}) == 3
    for path in [*batch.glob("*.mp4"), wav.with_suffix(".mp4")]:
        assert decode(ffmpeg, path, "-vn", "-f", "f32le")


@pytest.mark.parametrize("width", [640, 1280])
def test_compact_labels_fit(mixed, monkeypatch, width):
    """Long station codes, UTC fractions and low-frequency ticks should stay separate."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("PIL")
    from pyseisaudio import plot
    from pyseisaudio.audio import AudioOptions

    mixed.stats.network = "WW"
    mixed.stats.station = "WMWMW"
    mixed.stats.location = "10"
    mixed.stats.starttime += 0.123456
    options = AudioOptions(highpass=0.003, lowpass=0.0125)
    positions = {}
    draw = plot.FigureCanvasAgg.draw

    def measure(canvas):
        draw(canvas)
        renderer = canvas.get_renderer()
        labels = canvas.figure.texts + canvas.figure.axes[2].get_yticklabels()
        for label in labels:
            positions[label.get_text()] = label.get_window_extent(renderer)

    monkeypatch.setattr(plot.FigureCanvasAgg, "draw", measure)
    plot._static(mixed, mixed.data, options, width, fmax=0.015)
    (utc,) = [box for text, box in positions.items() if text.endswith("UTC")]
    assert positions[mixed.id].x1 < utc.x0
    assert "3–12.5 mHz" in positions and "Freq. (mHz)" in positions
    assert positions["0 dB"].x1 < positions["3"].x0
