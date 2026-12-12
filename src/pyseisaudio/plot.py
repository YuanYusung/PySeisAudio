#!/Users/yusong/miniforge3/bin/python
"""Headless, fixed-layout SeisSound plot with a moving seismic-time cursor."""

from math import ceil, log10

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.ticker import FuncFormatter, MaxNLocator, StrMethodFormatter
from PIL import Image, ImageDraw, ImageFont
from scipy import signal

BACKGROUND = "#0b1422"
PANEL = "#101e2f"
INK = "#f0f5fc"
MUTED = "#a4b6ca"
GRID = "#223448"
ORIGINAL = "#c4dafa"
PROCESSED = "#51d5c3"
CURSOR = "#ff855e"

# Lightness increases with magnitude. Keep the warm cursor distinct from the spectrum.
SPECTRUM = LinearSegmentedColormap.from_list(
    "seismic_magnitude",
    [
        "#0c1728",
        "#142944",
        "#1e4167",
        "#225f84",
        "#117e92",
        "#139e98",
        "#5cbd98",
        "#b9db8d",
        "#fff1a8",
    ],
)
LEFT, RIGHT = 212, 1236
PANELS = ((104, 252), (268, 416), (436, 650))
HEADER_Y = 46


def _band_text(options, factor, unit):
    lo, hi = options.lower_edge, options.lowpass
    if lo and hi:
        return "Band-pass", f"{lo * factor:g}–{hi * factor:g} {unit}"
    if lo:
        return "High-pass", f"{lo * factor:g} {unit}"
    if hi:
        return "Low-pass", f"{hi * factor:g} {unit}"
    return "Demeaned", ""


def _waveform(data, fs, pixels):
    """Retain both extrema per pixel so subpixel arrivals remain visible."""
    peak = np.max(np.abs(data))
    values = data / peak if peak else data
    if len(data) <= 2 * pixels:
        return np.arange(len(data)) / fs, values
    starts = np.linspace(0, len(data), pixels + 1, dtype=int)[:-1]
    minima = np.minimum.reduceat(values, starts)
    maxima = np.maximum.reduceat(values, starts)
    return np.repeat(starts / fs, 2), np.column_stack((minima, maxima)).ravel()


def _spectrum(x, fs):
    """Display STFT magnitude relative to the strongest bin, in seismic Hz."""
    n = min(len(x), max(8, min(1024, len(x) // 24)))
    hop = min(n // 2, max(1, n // 16, round(len(x) / 1200)))
    freq, t, z = signal.stft(x, fs=fs, nperseg=n, noverlap=n - hop)
    magnitude = np.abs(z)
    peak = magnitude.max()
    if peak:
        magnitude /= peak
    db = 20 * np.log10(np.maximum(magnitude, 1e-4))
    dt, df = hop / fs, fs / n
    extent = (-dt / 2, t[-1] + dt / 2, -df / 2, freq[-1] + df / 2)
    return db, extent


def _static(trace, processed, options, width, fmax):
    """Lay out a 1280 by 720 design once, scaled at export resolution."""
    scale = width / 1280
    fig = Figure(figsize=(12.8, 7.2), dpi=100 * scale, facecolor=BACKGROUND)
    canvas = FigureCanvasAgg(fig)
    fs = trace.stats.sampling_rate
    duration = len(trace) / fs
    ceiling = min(fmax, fs / 2) if fmax is not None else fs / 2
    # A narrow frequency range needs fewer digits in mHz. Only scale labels.
    factor, unit = (1000, "mHz") if ceiling < 0.25 else (1, "Hz")

    def label(x, y, text, size, color=INK, weight="normal", align="left", max_width=None):
        artist = fig.text(
            x / 1280,
            1 - y / 720,
            text,
            fontsize=size * 0.72,
            color=color,
            weight=weight,
            va="center",
            ha=align,
            parse_math=False,
        )
        if max_width:
            # Full SEED IDs and fractional-Hz bands vary considerably in width.
            measured = artist.get_window_extent(canvas.get_renderer()).width / scale
            if measured > max_width:
                artist.set_fontsize(artist.get_fontsize() * max_width / measured)

    def axes(left, top, right, bottom):
        return fig.add_axes(
            (left / 1280, 1 - bottom / 720, (right - left) / 1280, (bottom - top) / 720)
        )

    title = trace.id if trace.id.strip(".") else "Seismic trace"
    utc = trace.stats.starttime.strftime("%Y-%m-%d  %H:%M:%S.%f").rstrip("0").rstrip(".")
    mode = "VCO stereo" if options.mode == "vco" else "Direct mono"
    label(40, HEADER_Y, title, 28, weight="bold", max_width=288)
    label(354, HEADER_Y, f"{utc} UTC", 19, MUTED, max_width=344)
    label(1018, HEADER_Y, f"{mode}    ·    {options.speed:g}×", 21, align="right", max_width=290)

    ticks = MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]).tick_values(0, duration)
    ticks = ticks[(ticks >= 0) & (ticks <= duration * (1 + 1e-9))]
    for i, (top, bottom) in enumerate(PANELS):
        ax = axes(LEFT, top, RIGHT, bottom)
        ax.set_xticks(ticks)
        ax.set_xlim(0, duration)
        ax.tick_params(length=0, pad=10, labelsize=12.5, colors=MUTED, labelbottom=i == 2)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if i < 2:
            data = np.asarray(trace.data, dtype=float) if i == 0 else processed
            x, y = _waveform(data, fs, round((RIGHT - LEFT) * scale))
            name, band = ("Original", "") if i == 0 else _band_text(options, factor, unit)
            color = ORIGINAL if i == 0 else PROCESSED
            center = (top + bottom) / 2
            label(40, center - (14 if band else 0), name, 21, color, "bold")
            if band:
                label(40, center + 15, band, 19, MUTED, max_width=125)
            ax.set_facecolor(PANEL)
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.axhline(0, color="#364d63", lw=0.8)
            ax.set_ylim(-1.07, 1.07)
            ax.set_yticks([-1, 0, 1])
            (line,) = ax.plot(x, y, lw=1.05, color=color)
            line.get_path().should_simplify = False
        else:
            label(40, top + 69, f"Freq. ({unit})", 20, INK, "bold", max_width=116)
            db, extent = _spectrum(processed, fs)
            im = ax.imshow(
                db,
                origin="lower",
                aspect="auto",
                extent=extent,
                cmap=SPECTRUM,
                interpolation="bilinear",
                vmin=-80,
                vmax=0,
            )
            ax.set_ylim(0, ceiling)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 3, 4, 5, 10]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda hz, _: f"{hz * factor:g}"))
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            bar = fig.colorbar(
                im, cax=axes(40, top + 142, 146, top + 152), orientation="horizontal", ticks=[]
            )
            bar.outline.set_visible(False)
            label(40, top + 172, "−80", 17, MUTED)
            label(146, top + 172, "0 dB", 17, MUTED, align="right")
            label(40, bottom + 23, "Time (s)", 20, INK, "bold")

    canvas.draw()
    base = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
    fig.clear()
    return base


def frames(trace, processed, options, width, fps, frame_count, fmax):
    """Stream RGB frames. The plot clock depends only on frame PTS and speed."""
    base = _static(trace, processed, options, width, fmax)
    scale = width / 1280
    duration = len(trace) / trace.stats.sampling_rate
    decimals = max(1, min(4, ceil(log10(fps / options.speed))))
    # Use one font size for the entire counter, including its widest value.
    counter_width = len(f"{duration:.{decimals}f} s")
    font = ImageFont.truetype(
        findfont(FontProperties(family="DejaVu Sans Mono", weight="bold")),
        round(min(29, 300 / counter_width) * scale),
    )
    future = Image.blend(base, Image.new("RGB", base.size, PANEL), 0.44)
    left, right = round(LEFT * scale), round(RIGHT * scale)
    top = round(PANELS[0][0] * scale)
    bottom = round(PANELS[-1][1] * scale)
    waveform_bottom = round(PANELS[1][1] * scale)
    cap = round(8 * scale)
    # Three pixels keep a full chroma pair even on odd columns in YUV 4:2:0.
    stroke = max(3, round(3 * scale))
    outline = stroke + 2 * max(1, round(scale))
    for index in range(frame_count):
        elapsed = min(duration, index * options.speed / fps)
        x = min(right - 1, left + round((right - left) * elapsed / duration))
        frame = base.copy()
        box = (x, top, right, waveform_bottom)
        frame.paste(future.crop(box), box)
        pen = ImageDraw.Draw(frame)
        pen.line((x, top, x, bottom), fill=BACKGROUND, width=outline)
        pen.line((x, top, x, bottom), fill=CURSOR, width=stroke)
        pen.polygon([(x - cap, top - cap), (x + cap, top - cap), (x, top + 2)], fill=CURSOR)
        pen.text(
            (right, round(HEADER_Y * scale)),
            f"{elapsed:.{decimals}f} s",
            fill=CURSOR,
            font=font,
            anchor="rm",
        )
        yield frame.tobytes()
