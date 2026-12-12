#!/Users/yusong/miniforge3/bin/python
import os
import subprocess
import sys

import numpy as np
import pytest
from obspy import Stream
from scipy.io import wavfile

import pyseisaudio as psa
from pyseisaudio.cli import main


@pytest.fixture
def three_components(mixed):
    st = Stream()
    for channel in ["BHZ", "BHN", "BHE"]:
        tr = mixed.copy()
        tr.stats.channel = channel
        tr.data = tr.data[:1000].astype(np.float32)
        st += tr
    return st


def test_batch_channels_and_collisions(three_components, tmp_path):
    st = three_components
    before = st.copy()
    first = psa.convert(st, output_dir=tmp_path, audio_only=True)
    assert [r.trace_id for r in first] == ["XX.A..BHZ", "XX.A..BHN", "XX.A..BHE"]
    original = first[0].wav.read_bytes()
    second = psa.convert(st, channel="BHZ", highpass=0.5, output_dir=tmp_path, audio_only=True)
    assert len(second) == 1
    assert second[0].wav.stem == first[0].wav.stem + "_2"
    assert first[0].wav.read_bytes() == original
    assert st == before


def test_station_and_segment_identity(mixed, tmp_path):
    a2 = mixed.copy()
    a2.stats.starttime += 1200
    b = mixed.copy()
    b.stats.station = "B"
    st = Stream([mixed, a2, b])
    options = dict(output_dir=tmp_path, audio_only=True)
    results = psa.convert(st, channel="BHZ", **options)
    assert len({r.wav for r in results}) == 3
    assert [r.starttime for r in results] == [t.stats.starttime for t in st]
    assert all(r.trace_id in r.wav.name for r in results)
    assert len(psa.convert(st, trace_id="XX.A..BHZ", **options)) == 2


def test_window_before_gap_split(mixed, tmp_path):
    mixed.data = np.ma.array(mixed.data)
    mixed.data[400:600] = np.ma.masked
    mixed.data[800:820] = np.nan
    parts = psa.convert(mixed, start=1, end=10, speed=10, output_dir=tmp_path, audio_only=True)
    assert [r.starttime - mixed.stats.starttime for r in parts] == [1, 6, 8.2]
    assert [r.duration for r in parts] == [0.3, 0.2, 0.18]
    assert mixed.data.mask.sum() == 200
    assert np.isnan(mixed.data[800])


def test_files_and_cli(three_components, tmp_path, capsys):
    seed = tmp_path / "three.mseed"
    sac = tmp_path / "single.sac"
    three_components.write(str(seed), format="MSEED")
    three_components[0].write(str(sac), format="SAC")
    out = tmp_path / "python"
    kw = dict(channel="BHZ", speed=20, mode="vco", audio_only=True)
    results = psa.convert([seed, str(sac)], output_dir=out, **kw)
    assert len(results) == 2
    assert all(r.duration == 0.5 and r.wav.is_file() for r in results)
    assert (
        main(
            [
                str(seed),
                str(sac),
                "--speed",
                "20",
                "--channel",
                "BHZ",
                "--mode",
                "vco",
                "--audio-only",
                "-o",
                str(tmp_path / "cli"),
            ]
        )
        == 0
    )
    paths = capsys.readouterr().out.splitlines()
    assert len(paths) == 2
    for path, result in zip(paths, results, strict=True):
        np.testing.assert_array_equal(wavfile.read(path)[1], wavfile.read(result.wav)[1])


def test_no_match_and_cli_error(three_components, tmp_path, capsys):
    with pytest.raises(ValueError, match="No matching"):
        psa.convert(three_components, channel="LHZ", output_dir=tmp_path, audio_only=True)
    with pytest.raises(SystemExit) as err:
        main([str(tmp_path / "absent.sac"), "--audio-only"])
    assert err.value.code == 2
    assert "No input file" in capsys.readouterr().err


def test_module_cli_without_encoder(three_components, tmp_path):
    sac = tmp_path / "input.sac"
    three_components[0].write(str(sac), format="SAC")
    env = dict(os.environ, IMAGEIO_FFMPEG_EXE=str(tmp_path / "nonexistent"))
    args = [sys.executable, "-m", "pyseisaudio", str(sac), "-o", str(tmp_path)]
    fail = subprocess.run(args, capture_output=True, text=True, env=env)
    assert fail.returncode == 2 and "IMAGEIO_FFMPEG_EXE" in fail.stderr
    subprocess.run([*args, "--audio-only"], check=True, env=env)
    assert len(list(tmp_path.glob("*.wav"))) == 1
