#!/Users/yusong/miniforge3/bin/python
"""Read, select and export independent, contiguous seismic records."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import count
from math import ceil, isfinite
from os import PathLike
from pathlib import Path

import numpy as np
from obspy import Stream, Trace, UTCDateTime, read
from scipy.io import wavfile

from .audio import AudioOptions, render_audio

Source = str | PathLike | Trace | Stream


@dataclass(frozen=True)
class Result:
    """One continuous record, its selected start time and its output files."""

    trace_id: str
    starttime: UTCDateTime
    duration: float
    wav: Path
    mp4: Path | None


def _read(source: Source) -> tuple[str, Stream]:
    if isinstance(source, Trace):
        return "trace", Stream([source])
    if isinstance(source, Stream):
        return "stream", source
    path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"No input file: {path}")
    return path.stem, read(str(path))


def _segments(trace: Trace, start: float, end: float | None) -> Iterator[Trace]:
    """Apply the half-open window before splitting gaps so the clock never shifts."""
    fs = trace.stats.sampling_rate
    if not isfinite(fs) or fs <= 0:
        raise ValueError(f"{trace.id}: invalid sampling rate {fs}")
    first = ceil(start * fs - 1e-9)
    stop = len(trace) if end is None else min(len(trace), ceil(end * fs - 1e-9))
    if first >= stop:
        return
    selected = trace.copy()
    selected.stats.starttime = trace.stats.starttime + first / fs
    selected.data = np.ma.masked_invalid(selected.data[first:stop], copy=False)
    yield from selected.split()


def _stem(source: str, trace: Trace) -> str:
    name = re.sub(r"[^\w.-]+", "_", source)[:72]
    key = re.sub(r"[^\w.-]+", "_", trace.id) if trace.id.strip(".") else "unknown"
    timestamp = trace.stats.starttime.strftime("%Y%m%dT%H%M%S.%fZ")
    return f"{name}_{key}_{timestamp}"


def _reserve(directory: Path, stem: str, video: bool) -> tuple[Path, Path | None]:
    """Reserve a matching file pair with exclusive creates, including across processes."""
    directory.mkdir(parents=True, exist_ok=True)
    for index in count(1):
        name = stem if index == 1 else f"{stem}_{index}"
        wav = directory / f"{name}.wav"
        mp4 = directory / f"{name}.mp4" if video else None
        try:
            wav.touch(exist_ok=False)
        except FileExistsError:
            continue
        if mp4 is not None:
            try:
                mp4.touch(exist_ok=False)
            except FileExistsError:
                wav.unlink()
                continue
            except OSError:
                wav.unlink()
                raise
        return wav, mp4


def convert(
    source: Source | Iterable[Source],
    *,
    output_dir: str | PathLike = ".",
    channel: str | None = None,
    trace_id: str | None = None,
    start: float = 0.0,
    end: float | None = None,
    speed: float = 500.0,
    mode: str = "direct",
    sample_rate: int = 48000,
    highpass: float | None = None,
    lowpass: float | None = None,
    crossover: float = 0.5,
    carrier: float = 800.0,
    deviation: float = 300.0,
    audio_only: bool = False,
    fps: int = 30,
    width: int = 1280,
    fmax: float | None = None,
) -> list[Result]:
    """Convert paths, ObsPy Trace/Stream objects, or an iterable of these to WAV and MP4.

    Select all matching channel codes or full NET.STA.LOC.CHA identifiers.
    start and end delimit [start, end) in seconds from each input trace's first sample.
    Filters, crossover and the spectrogram ceiling fmax use seismic Hz.
    Carrier and deviation use playback Hz.
    The default direct mode is mono. VCO places the sped-up high band on the
    left and the low-frequency modulation on the right. Set audio_only=True to
    skip all video dependencies. Result.duration is in playback seconds.
    """
    if (
        not isfinite(start)
        or start < 0
        or (end is not None and (not isfinite(end) or end <= start))
    ):
        raise ValueError("Window must satisfy 0 <= start < end in seconds")
    options = AudioOptions(
        mode=mode,
        speed=speed,
        sample_rate=sample_rate,
        highpass=highpass,
        lowpass=lowpass,
        crossover=crossover,
        carrier=carrier,
        deviation=deviation,
    )
    if not audio_only:
        from .video import VideoWriter

        writer = VideoWriter(width, fps, sample_rate, fmax)
    directory = Path(output_dir).expanduser()
    inputs = [source] if isinstance(source, (str, PathLike, Stream, Trace)) else source
    results = []
    for item in inputs:
        label, stream = _read(item)
        for trace in stream.select(channel=channel, id=trace_id):
            for part in _segments(trace, start, end):
                try:
                    processed, pcm = render_audio(part.data, part.stats.sampling_rate, options)
                except ValueError as exc:
                    raise ValueError(f"{part.id} at {part.stats.starttime}: {exc}") from exc
                wav, mp4 = _reserve(directory, _stem(label, part), not audio_only)
                try:
                    wavfile.write(wav, sample_rate, pcm)
                    if mp4 is not None:
                        writer.write(part, processed, options, len(pcm), wav, mp4)
                except BaseException:
                    # Only remove files reserved by this call. Keep earlier completed records.
                    wav.unlink(missing_ok=True)
                    if mp4 is not None:
                        mp4.unlink(missing_ok=True)
                    raise
                results.append(
                    Result(part.id, part.stats.starttime, len(pcm) / sample_rate, wav, mp4)
                )
    if not results:
        raise ValueError("No matching trace samples. Check the channel, full ID and time window.")
    return results
