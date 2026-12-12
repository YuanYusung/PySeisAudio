# PySeisAudio

Convert SAC and miniSEED recordings into WAV audio and synchronized MP4 video. A moving cursor tracks playback across the original waveform, processed waveform and spectrogram.

- **Direct** (default) speeds up the trace in mono. At 500×, a 2 Hz signal becomes 1 kHz.
- **VCO** plays the sped-up high band on the left. The low band controls the pitch of a synthetic tone on the right.

## Quick start

From the repository root, use Python 3.10 or newer.

```bash
python -m pip install ".[video]"
python examples/demo.py
```

The [offline demo](examples/demo.py) writes both modes to `output/demo/`. For WAV only, install with `python -m pip install .` and use `--audio-only`.

## Command line

```bash
pyseisaudio event.mseed --channel BHZ --mode vco --speed 500 -o output
pyseisaudio *.sac --audio-only -o output
```

Each continuous trace gets its own files. Run `pyseisaudio --help` for filtering, time windows and video settings.

## Python

```python
from obspy import read
import pyseisaudio as psa

for result in psa.convert(read(), channel="EHZ", speed=20, output_dir="output"):
    print(result.wav, result.mp4)
```

`read()` loads ObsPy’s example data. `convert()` accepts file paths, ObsPy `Trace` and `Stream` objects, or a list of inputs.

[SeisSound](https://data.earthscope.org/app/products/portal/seissound/) · [Kilb et al. (2012)](https://doi.org/10.1785/gssrl.83.2.281) · [MIT license](LICENSE)
