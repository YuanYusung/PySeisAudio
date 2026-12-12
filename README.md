# PySeisAudio

Turn a seismic trace into a WAV file and a synchronized MP4. The video shows the original waveform, the processed waveform and its spectrogram on a shared seismic clock. A moving cursor marks the signal you hear.

PySeisAudio implements the [SeisSound workflow](https://data.earthscope.org/app/products/portal/seissound/) in Python. You can play the recording faster in mono or listen to two frequency bands in stereo. Each continuous record gets its own files.

## Install and try it

Use Python 3.10 or newer. From the repository root, run the following commands in your Python environment.

```bash
python -m pip install ".[video]"
python examples/demo.py
```

The [offline demo](examples/demo.py) uses the SAC recording `NZ.CRLZ.10.HHZ` bundled with ObsPy. It renders 327.68 seconds at 80× speed, producing 4.096 seconds of audio per mode. Look in `output/demo/direct` and `output/demo/vco`. Both use a 0.5 Hz high-pass filter for the directly audible signal. The spectrum view focuses on 0–12 Hz.

For WAV only, install with `python -m pip install .` and pass `--audio-only` or `audio_only=True`. MP4 export uses FFmpeg with libx264 and AAC. PySeisAudio checks `IMAGEIO_FFMPEG_EXE` first, then `ffmpeg` on the system path, then the binary provided by the video extra.

## Command line

```bash
# Write one WAV and one MP4 for each continuous BHZ recording.
pyseisaudio event.mseed --channel BHZ --mode vco --speed 500 -o output

# Listen to the first 300 seconds of each trace in a batch of SAC files.
pyseisaudio *.sac --end 300 --speed 100 --audio-only -o output/wav

# Select one station, keep 1–8 Hz and display the lowest 12 Hz.
pyseisaudio event.mseed --id 'XX.A..BHZ' --highpass 1 --lowpass 8 --fmax 12
```

`python -m pyseisaudio` accepts the same arguments. Run `pyseisaudio --help` for all options. The command prints the paths of the generated files.

## Python

```python
import pyseisaudio as psa

results = psa.convert("event.mseed", speed=500, mode="vco", output_dir="output")
for result in results:
    print(result.trace_id, result.starttime, result.duration, result.wav, result.mp4)
```

Pass a single path, an ObsPy `Trace` or `Stream`, or an iterable of these. Here is an example you can run without downloading a recording.

```python
from obspy import read
import pyseisaudio as psa

stream = read()
vertical, = psa.convert(stream, channel="EHZ", speed=20, audio_only=True)
print(vertical.duration, vertical.wav)  # 1.5 seconds
```

Each `Result` contains the trace ID, the selected UTC start time, the WAV duration in playback seconds and output paths. `mp4` is `None` for audio-only exports.

### Selection and output

- `channel="BHZ"` selects matching records across stations. `trace_id="XX.A..BHZ"` (CLI `--id`) matches the full network, station, location and channel. ObsPy wildcard patterns such as `BH?` work too.
- `start` and `end` are seismic seconds relative to each input trace. The window includes the start and excludes the end. With no window, the entire trace is used.
- Processing runs on a copy. Separate traces stay separate. Masked or non-finite samples split a trace into continuous segments at their original times. No gaps are filled. Each segment needs two or more samples and must yield at least one audio sample.
- Output names include the source, trace ID and UTC start time. A numeric suffix protects previous exports. A batch stops at the first processing error and keeps completed pairs. An empty selection raises an error.

### How the sound is made

| Setting | Default | Effect |
| --- | --- | --- |
| `mode` | `"direct"` | DC-removed mono, or `"vco"` for two bands in stereo |
| `speed` | 500 | Seismic seconds per second of playback |
| `sample_rate` | 48000 | WAV samples per second. Use a supported AAC rate for MP4. |
| `highpass`, `lowpass` | unset | Cutoffs in seismic Hz for the direct signal or VCO left channel |
| `crossover` | 0.5 | Split frequency in seismic Hz for VCO stereo |
| `carrier`, `deviation` | 800, 300 | Center frequency and maximum pitch excursion in audio Hz |
| `width`, `fps` | 1280, 30 | 16∶9 video. Width must be a multiple of 32 and at least 640. |
| `fmax` | trace Nyquist | Display ceiling in seismic Hz. Does not change the sound. |

**Direct mode.** A 2 Hz signal played at 500× becomes 1 kHz. A 0.02 Hz signal becomes 10 Hz, which may be hard to hear. Fourier resampling discards frequencies above the audio Nyquist limit when downsampling. At 500× and 48 kHz, the upper seismic limit is 48 Hz. Choose a lower speed to retain higher frequencies. The resampler treats each segment as periodic, so abrupt ends can produce edge artifacts.

**VCO stereo.** The left channel plays the high band at the selected speed. Its lower edge is the greater of `crossover` and `highpass`. The right channel uses the normalized low-pass waveform to vary the instantaneous frequency of a synthetic tone. The smoothed sum of the broadband and low-band Hilbert envelopes controls its volume. The two channels have the same sample count. Dividing the synthesized pitch by the speed does not recover the original seismic frequency.

The filter stages use fourth-order Butterworth sections in forward and reverse directions. Set each cutoff below half the trace sampling rate. For a 1 Hz trace, try `crossover=0.1`. Keep the full range `carrier ± deviation` between zero and half the audio sample rate. The channel order, oscillator settings and envelope smoothing are choices made in PySeisAudio.

### Reading the video

The header gives the trace ID, UTC start, sound mode and speed. The orange clock and continuous cursor track elapsed time in the input recording. Played portions of the waveforms brighten as the cursor passes.

The pale blue trace is the original waveform. The teal trace and spectrogram show the processed direct signal or the VCO high band before playback resampling. Each waveform is scaled to its own peak. The WAV is normalized 16-bit PCM. Use the original traces for physical amplitude comparisons.

The spectrogram runs from dark blue to pale yellow as Hann-windowed STFT magnitude increases from −80 to 0 dB relative to its strongest bin. When the displayed frequency ceiling is below 0.25 Hz, the filter label and frequency ticks use mHz for readability. All frequency arguments still take Hz.

The WAV contains `round(samples × sample_rate / (trace_rate × speed))` samples per channel. The video uses that WAV for its AAC track. Each frame advances the cursor by `speed / fps` seismic seconds. A final partial frame is rounded up to keep the end of the audio.

## Run the tests

```bash
python -m pip install -e ".[video,test]"
python -m pytest -q
```

The suite checks SAC and miniSEED input, batch selection, data gaps, output collisions, spectral peaks, VCO pitch and alias rejection. It also decodes both MP4 modes and measures the cursor against an injected pulse at a known time.

## References

- Kilb, D., Z. Peng, D. Simpson, A. Michael, M. Fisher and D. Rohrlick (2012). [Listen, Watch, Learn: SeisSound Video Products](https://doi.org/10.1785/gssrl.83.2.281). *Seismological Research Letters*, 83(2).
- EarthScope. [SEIS-SOUND product description and examples](https://data.earthscope.org/app/products/portal/seissound/).

[MIT license](LICENSE)
