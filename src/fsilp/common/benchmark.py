"""Turek-Hron benchmark quantities: reference values, periodic statistics, tolerance bands.

Definitions follow Turek & Hron (2006), Sec. 3: over the LAST full period,
mean = (max + min) / 2, amplitude = (max - min) / 2; frequency = 1 / period or the lowest
significant frequency of the spectrum. We compute the frequency both ways and report both.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from fsilp.common.config import REPO_ROOT

BENCHMARK_FILE = REPO_ROOT / "configs" / "benchmark" / "turek_hron.yaml"
QUANTITIES = ("ux", "uy", "drag", "lift")


def load_benchmark(path: str | Path = BENCHMARK_FILE) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


@dataclass
class PeriodicStats:
    mean: float
    amplitude: float
    freq_period: float  # 1 / (length of last period), from upward mean crossings
    freq_fft: float  # dominant non-zero FFT frequency over the analysed window
    n_periods: int  # number of complete periods detected in the window


def _upward_crossings(t: np.ndarray, y: np.ndarray, level: float, hyst: float = 0.0) -> np.ndarray:
    """Times of upward crossings of ``level`` (linear interpolation) with optional hysteresis."""
    s = y - level
    if hyst <= 0.0:
        idx = np.nonzero((s[:-1] < 0) & (s[1:] >= 0))[0]
        frac = -s[idx] / (s[idx + 1] - s[idx])
        return t[idx] + frac * (t[idx + 1] - t[idx])

    armed = bool(s[0] <= -hyst)
    crossings: list[float] = []
    for i in range(len(s) - 1):
        if s[i] <= -hyst:
            armed = True
        if armed and s[i] < 0.0 and s[i + 1] >= 0.0:
            frac = -s[i] / (s[i + 1] - s[i])
            crossings.append(float(t[i] + frac * (t[i + 1] - t[i])))
            armed = False
    return np.asarray(crossings, dtype=float)


def periodic_stats(t: np.ndarray, y: np.ndarray, t_start: float | None = None) -> PeriodicStats:
    """Benchmark statistics of a (quasi-)periodic signal.

    The last period is delimited by the last two upward crossings of the window's
    mid-range level. Requires at least two complete periods in ``t >= t_start``.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if t_start is not None:
        m = t >= t_start
        t, y = t[m], y[m]
    if t.size < 8:
        raise ValueError("signal too short")
    level = 0.5 * (y.max() + y.min())
    half_range = 0.5 * (y.max() - y.min())
    tc = _upward_crossings(t, y, level, hyst=0.15 * half_range)
    if tc.size < 3:
        raise ValueError(f"need >= 2 complete periods, found {max(tc.size - 1, 0)}")
    t0, t1 = tc[-2], tc[-1]
    last = (t >= t0) & (t <= t1)
    ymax, ymin = y[last].max(), y[last].min()

    # FFT on a uniformly resampled window spanning complete periods (reduces leakage)
    win = (t >= tc[0]) & (t <= tc[-1])
    n = max(int(win.sum()), 64)
    tu = np.linspace(tc[0], tc[-1], n, endpoint=False)
    yu = np.interp(tu, t, y) - np.interp(tu, t, y).mean()
    spec = np.abs(np.fft.rfft(yu * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, d=tu[1] - tu[0])
    k = 1 + int(np.argmax(spec[1:]))
    if 1 <= k < spec.size - 1:  # parabolic peak interpolation
        a, b, c = np.log(spec[k - 1 : k + 2] + 1e-300)
        k = k + 0.5 * (a - c) / (a - 2 * b + c)
    f_fft = float(k * (freqs[1] - freqs[0]))

    return PeriodicStats(
        mean=float(0.5 * (ymax + ymin)),
        amplitude=float(0.5 * (ymax - ymin)),
        freq_period=float(1.0 / (t1 - t0)),
        freq_fft=f_fft,
        n_periods=int(tc.size - 1),
    )


def _printed_resolution(x: float) -> float:
    """Half a unit in the last printed digit, e.g. 3.8 -> 0.05, 208.83 -> 0.005."""
    s = repr(float(x))
    if "e" in s or "E" in s:
        mant, exp = s.lower().split("e")
        dec = len(mant.split(".")[1]) if "." in mant else 0
        return 0.5 * 10.0 ** (int(exp) - dec)
    dec = len(s.split(".")[1]) if "." in s else 0
    return 0.5 * 10.0 ** (-dec)


def fsi2_primary_band(bench: dict | None = None, levels=(3, 4)) -> dict:
    """Primary FSI2 discretization tolerance band from Turek & Hron (2006) Table 14.

    For each quantity and component (mean, amplitude, frequency): the [min, max] over the
    Turek-Hron (2006) Table 14 rows at the given mesh levels and both time steps, widened
    by the printed rounding resolution. This is a single-code discretisation band, NOT a
    participant spread; a secondary band from independent results is added separately.
    """
    bench = bench or load_benchmark()
    rows = [r for r in bench["fsi2_th06_table14"] if r["level"] in levels]
    band = {}
    for q in QUANTITIES:
        vals = np.array([r[q] for r in rows], float)  # (n_rows, 3)
        lo, hi = vals.min(axis=0), vals.max(axis=0)
        res = np.array([max(_printed_resolution(v) for v in vals[:, j]) for j in range(3)])
        band[q] = {
            comp: (float(lo[j] - res[j]), float(hi[j] + res[j]))
            for j, comp in enumerate(("mean", "amplitude", "freq"))
        }
    return band


def check_in_band(value: float, band: tuple[float, float]) -> bool:
    return band[0] <= value <= band[1]
