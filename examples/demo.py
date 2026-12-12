#!/Users/yusong/miniforge3/bin/python
"""Render the same SAC recording both ways without a network connection."""

from pathlib import Path

from obspy.core.util import get_example_file

import pyseisaudio as psa


def main():
    # ObsPy ships a 327.68 s recording from station CRLZ with its signal tests.
    path = get_example_file("CRLZ.HHZ.10.NZ.SAC")
    for mode in ("direct", "vco"):
        (result,) = psa.convert(
            path,
            channel="HHZ",
            mode=mode,
            speed=80,
            highpass=0.5,
            fmax=12,
            output_dir=Path("output") / "demo" / mode,
        )
        print(f"{result.trace_id}  {mode}  {result.duration:.3f} s")
        print(result.wav)
        print(result.mp4)


if __name__ == "__main__":
    main()
