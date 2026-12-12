#!/Users/yusong/miniforge3/bin/python
"""Command-line front end to the same conversion pipeline as the Python API."""

import argparse
from pathlib import Path

from .core import convert


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="pyseisaudio",
        description="Export each continuous seismic trace as WAV and synchronized MP4.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("source", nargs="+", type=Path, help="SAC or miniSEED files")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("."), help="output folder")
    parser.add_argument("--channel", help="channel pattern, e.g. BHZ or 'BH?'")
    parser.add_argument("--id", dest="trace_id", help="full NET.STA.LOC.CHA pattern")
    parser.add_argument("--start", type=float, default=0.0, help="first seismic second, inclusive")
    parser.add_argument("--end", type=float, help="stop seismic second, exclusive")
    parser.add_argument("--speed", type=float, default=500.0, help="playback speed multiplier")
    parser.add_argument("--mode", choices=["direct", "vco"], default="direct", help="sound mode")
    parser.add_argument("--sample-rate", type=int, default=48000, help="audio sample rate in Hz")
    parser.add_argument("--highpass", type=float, help="high-pass frequency in seismic Hz")
    parser.add_argument("--lowpass", type=float, help="low-pass frequency in seismic Hz")
    parser.add_argument("--crossover", type=float, default=0.5, help="VCO split in seismic Hz")
    parser.add_argument("--carrier", type=float, default=800.0, help="VCO center in audio Hz")
    parser.add_argument("--deviation", type=float, default=300.0, help="VCO excursion in audio Hz")
    parser.add_argument("--audio-only", action="store_true", help="write only WAV, without FFmpeg")
    parser.add_argument("--fps", type=int, default=30, help="video frames per second")
    parser.add_argument("--width", type=int, default=1280, help="16:9 video width, multiple of 32")
    parser.add_argument("--fmax", type=float, help="spectrogram display ceiling in seismic Hz")
    args = parser.parse_args(argv)
    try:
        results = convert(**vars(args))
    except (ValueError, TypeError, OSError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    for item in results:
        print(item.wav)
        if item.mp4:
            print(item.mp4)
    return 0
