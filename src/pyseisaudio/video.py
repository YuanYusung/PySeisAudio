#!/Users/yusong/miniforge3/bin/python
"""Encode RGB frames with the exact exported WAV as the MP4 audio source."""

import os
import shutil
import subprocess
import tempfile
from math import isfinite
from pathlib import Path

_VIDEO_HINT = 'Run python -m pip install ".[video]" from the PySeisAudio repository.'


def find_ffmpeg() -> str:
    """Use an explicit override, a system encoder, or imageio-ffmpeg's binary."""
    explicit = os.environ.get("IMAGEIO_FFMPEG_EXE")
    binary = shutil.which(explicit or "ffmpeg")
    if binary:
        return binary
    if explicit:
        raise RuntimeError(f"IMAGEIO_FFMPEG_EXE is not executable: {explicit}")
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            f"FFmpeg is required for MP4. {_VIDEO_HINT} Or use --audio-only."
        ) from exc


class VideoWriter:
    def __init__(self, width: int, fps: int, sample_rate: int, fmax: float | None):
        if not isinstance(width, int) or width < 640 or width % 32:
            raise ValueError("width must be a multiple of 32 and at least 640 pixels")
        if not isinstance(fps, int) or fps <= 0:
            raise ValueError("fps must be a positive integer")
        if fmax is not None and (not isfinite(fmax) or fmax <= 0):
            raise ValueError("fmax must be finite and positive")
        if sample_rate not in (
            8000,
            11025,
            12000,
            16000,
            22050,
            24000,
            32000,
            44100,
            48000,
            64000,
            88200,
            96000,
        ):
            raise ValueError("MP4 requires an AAC sample rate, e.g. 44100 or 48000 Hz")
        self.binary = find_ffmpeg()
        self.width = width
        self.fps = fps
        self.sample_rate = sample_rate
        self.fmax = fmax

    def write(self, trace, processed, options, samples: int, wav: Path, mp4: Path) -> None:
        try:
            from .plot import frames
        except ImportError as exc:
            raise RuntimeError(_VIDEO_HINT) from exc

        # Integer ceiling keeps the final fractional frame without clipping the audio.
        nframes = (samples * self.fps + self.sample_rate - 1) // self.sample_rate
        size = f"{self.width}x{self.width * 9 // 16}"
        # fmt: off
        command = [
            self.binary, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", size,
            "-framerate", str(self.fps), "-i", "pipe:0", "-i", str(wav.resolve()),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "17", "-preset", "veryfast", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(mp4.resolve()),
        ]
        # fmt: on
        incomplete = False
        with tempfile.TemporaryFile() as errors:
            with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as proc:
                try:
                    with proc.stdin:
                        for frame in frames(
                            trace, processed, options, self.width, self.fps, nframes, self.fmax
                        ):
                            proc.stdin.write(frame)
                except BrokenPipeError:
                    incomplete = True
                except BaseException:
                    proc.kill()
                    raise
            if proc.returncode:
                errors.seek(0)
                detail = errors.read().decode(errors="replace").strip()
                raise RuntimeError(f"FFmpeg exited with status {proc.returncode}: {detail}")
            if incomplete or not mp4.stat().st_size:
                raise RuntimeError("FFmpeg ended without encoding the complete video")
