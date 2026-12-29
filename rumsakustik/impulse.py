"""Impulse response over the whole frequency range, room measures and auralisation.

  * bass:   wave simulation (wave.py), which includes the room modes and diffraction
  * above:  image sources and ray tracing with pyroomacoustics
  * joined with a smooth crossover around the crossover frequency

Room measures (ISO 3382: EDT, T20, T30, C50, C80, D50, Ts) are computed with pyrato/pyfar.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

from .geometry import Polyhedron, Room
from .modes import Source
from .reverb import BANDS, Acoustics, band_alphas
from .wave import drive, pulse, simulate, wave_grid

FS = 48000


@dataclass
class ImpulseResponse:
    ir: np.ndarray            # t = 0 is when the signal leaves a source without delay
    fs: float
    crossover: float
    note: str = ""


def low_band(room, poly, sources, rcv, alphas, fc, duration, progress=None) -> np.ndarray:
    """Impulse response up to a little above fc from the wave simulation, resampled to FS."""
    top = fc * 1.6
    wg = wave_grid(room, poly, alphas, top, ppw=9)
    sig = pulse(top * 0.8, wg.dt)
    res = simulate(wg, [(s.pos, drive(s, sig, wg.dt)) for s in sources], [rcv], duration, progress=progress)
    n = 8 * len(res.t)                    # padded, so that interpolation in frequency is accurate
    f = np.fft.rfftfreq(n, wg.dt)
    S, P = np.fft.rfft(sig, n), np.fft.rfft(res.receivers[0], n)
    eps = (1e-3 * np.abs(S).max()) ** 2
    # the recorded sample n belongs to time (n + 1)·dt
    H = P * np.conj(S) / (np.abs(S) ** 2 + eps) * np.exp(-2j * np.pi * f * wg.dt)
    m = int(round(duration * FS))
    fo = np.fft.rfftfreq(2 * m, 1 / FS)
    Hi = np.interp(fo, f, H.real, right=0) + 1j * np.interp(fo, f, H.imag, right=0)
    return np.fft.irfft(Hi * low_weight(fo, fc) * _rolloff(fo), 2 * m)[:m]


def _rolloff(f: np.ndarray, corner: float = 12.0) -> np.ndarray:
    """Second-order high-pass, squared. No loudspeaker plays DC, and the pulse has none to divide by."""
    s = 1j * f / corner
    return (s**2 / (s**2 + math.sqrt(2) * s + 1)) ** 2


def low_weight(f: np.ndarray, fc: float) -> np.ndarray:
    """1 below the crossover, 0 above, raised cosine over one octave on a log axis."""
    x = np.clip(np.log2(np.maximum(f, 1e-6) / fc) + 0.5, 0, 1)
    return np.cos(np.pi / 2 * x) ** 2


def high_band(room: Room, poly: Polyhedron, sources, rcv, alphas_by_band, scattering, duration) -> np.ndarray:
    """Impulse response from image sources and ray tracing, all bands."""
    import pyroomacoustics as pra

    walls = []
    for f in poly.faces:
        a = [min(max(alphas_by_band[b][f.key], 0.01), 0.99) for b in BANDS]
        mat = pra.Material(energy_absorption={"coeffs": a, "center_freqs": list(BANDS)}, scattering=scattering)
        walls.append((f, mat))
    bank = pra.acoustics.OctaveBandsFactory(fs=FS, n_fft=512)
    objs = []
    for f, mat in walls:
        mat.resample(bank)
        objs.append(pra.wall_factory(f.polygon.T, mat.absorption_coeffs, mat.scattering_coeffs, name=f.key))
    pr = pra.Room(objs, fs=FS, max_order=3, ray_tracing=True, air_absorption=True, temperature=20, humidity=50)
    pr.set_ray_tracing(n_rays=20000, receiver_radius=0.35, time_thres=duration, energy_thres=1e-8,
                       hist_bin_size=0.004)
    for s in sources:
        pr.add_source(np.array(s.pos))
    pr.add_microphone(np.array(rcv))
    pr.compute_rir()
    lead = pra.constants.get("frac_delay_length") // 2
    m = int(round(duration * FS))
    out = np.zeros(m)
    for i, s in enumerate(sources):
        h = pr.rir[0][i][lead:]
        d = int(round(s.delay_ms / 1000 * FS))
        h = h[: max(m - d, 0)]
        out[d:d + len(h)] += h * 10 ** (s.gain_db / 20) * (-1 if s.invert else 1)
    return out


def impulse_response(room: Room, poly: Polyhedron, ac: Acoustics, sources: list[tuple[Source, bool]], rcv,
                     duration: float, fc: float = 300.0, scattering: float = 0.15, bass_scale: float = 1.0,
                     progress=None) -> ImpulseResponse:
    """sources: (source, is_subwoofer). bass_scale multiplies the bass absorption (to fit a measured RT60)."""
    if not sources:
        raise ValueError("Add at least one active speaker or subwoofer.")
    by_band = band_alphas(poly.faces, ac)
    bass = {k: min(a * bass_scale, 0.95) for k, a in by_band[125 if fc < 260 else 250].items()}
    if fc >= 260:       # the bass spans two octave bands: use their mean
        bass = {k: min((by_band[125][k] + by_band[250][k]) / 2 * bass_scale, 0.95) for k in bass}
    low = low_band(room, poly, [s for s, _ in sources], rcv, bass, fc, duration, progress)
    full = [s for s, sub in sources if not sub]
    note = ""
    if not full:
        full = [s for s, _ in sources]
        note = "Only subwoofers are active, so they are treated as full-range speakers."
    high = high_band(room, poly, full, rcv, by_band, scattering, duration)
    n = 2 * len(high)
    f = np.fft.rfftfreq(n, 1 / FS)
    high = np.fft.irfft(np.fft.rfft(high, n) * (1 - low_weight(f, fc)), n)[: len(high)]
    if len(full) < len(sources):
        note = f"Subwoofers only play below the crossover at {fc:.0f} Hz."
    return ImpulseResponse(low + high, FS, fc, note)


# ---------------------------------------------------------------- analysis

def response(ir: np.ndarray, fs: float, fmin: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
    n = max(len(ir), int(fs * 2))
    f = np.fft.rfftfreq(n, 1 / fs)
    sel = (f >= fmin) & (f <= min(20000, fs / 2.1))
    return f[sel], 20 * np.log10(np.abs(np.fft.rfft(ir, n))[sel] + 1e-9)


def decay_map(ir: np.ndarray, fs: float, fmax: float = 300.0, tmax: float = 0.5, n_t: int = 80, n_f: int = 220,
              window: float = 0.3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Waterfall data: level (n_t, n_f) in dB re maximum when the first t seconds are cut away."""
    t0 = _onset(ir)
    t = np.linspace(0, tmax, n_t)
    f = np.geomspace(20, fmax, n_f)
    nw = int(window * fs)
    x = np.concatenate([ir[t0:], np.zeros(nw + int(tmax * fs) + 1)])
    rise = max(int(0.01 * fs), 1)
    pre = np.concatenate([np.zeros(rise), x])
    win = np.concatenate([0.5 - 0.5 * np.cos(np.pi * np.arange(rise) / rise),
                          0.5 + 0.5 * np.cos(np.pi * np.arange(nw) / nw)])
    dec = max(1, int(fs / (fmax * 8)))
    kern = np.exp(-2j * np.pi * np.outer(f, np.arange(0, len(win), dec)) / fs)
    from scipy.signal import firwin, fftconvolve
    if dec > 1:
        pre = fftconvolve(pre, firwin(8 * dec + 1, 0.8 / dec), mode="same")
    Z = np.empty((n_t, n_f))
    for i, ti in enumerate(t):
        a = int(ti * fs)
        Z[i] = np.abs(kern @ (pre[a:a + len(win)] * win)[::dec])
    Z = 20 * np.log10(Z + 1e-12)
    return t, f, Z - Z.max()


def _onset(ir: np.ndarray) -> int:
    a = np.abs(ir)
    return int(np.argmax(a > a.max() * 0.1))


METRIC_BANDS = (125, 250, 500, 1000, 2000, 4000)
METRICS = (("EDT", "s"), ("T20", "s"), ("T30", "s"), ("C50", "dB"), ("C80", "dB"), ("D50", "%"), ("Ts", "ms"))


def metrics(ir: np.ndarray, fs: float, measured: bool = False, valid=None) -> dict[str, np.ndarray]:
    """ISO 3382 measures per octave band. measured=True finds and cuts the noise floor (Lundeby).
    valid: (lowest, highest) frequency of the sweep; bands outside it are left empty."""
    import pyfar as pf
    import pyrato as ra
    from pyrato import parameters as par

    out = {k: np.full(len(METRIC_BANDS), np.nan) for k, _ in METRICS}
    x = np.asarray(ir, dtype=float)
    x = x[max(_onset(x) - int(0.002 * fs), 0):]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, fc in enumerate(METRIC_BANDS):
            if fc * math.sqrt(2) > fs / 2.1 or (valid and (fc / math.sqrt(2) < valid[0] * 0.9
                                                           or fc * math.sqrt(2) > valid[1] * 1.1)):
                continue
            try:
                y = _octave(x, fs, fc)
                y = y[_onset(y):]
                sig = pf.Signal(y, fs)
                if measured:
                    edc = ra.edc.energy_decay_curve_lundeby(sig, smoothing_parameter=float(fc))
                else:
                    edc = ra.edc.schroeder_integration(sig)
                    edc = pf.TimeData(edc.time / edc.time[..., :1], edc.times)
                for name in ("EDT", "T20", "T30"):
                    out[name][i] = float(np.squeeze(par.reverberation_time_linear_regression(edc, name)))
                out["C50"][i] = float(np.squeeze(par.clarity(edc, 50)))
                out["C80"][i] = float(np.squeeze(par.clarity(edc, 80)))
                out["D50"][i] = 100 * float(np.squeeze(par.definition(edc, 50)))
                out["Ts"][i] = 1000 * float(np.squeeze(par.center_time(edc)))
            except (ValueError, IndexError, FloatingPointError):
                continue
    for v in out.values():
        v[~np.isfinite(v)] = np.nan
    return out


def _octave(x, fs, fc):
    from scipy.signal import butter, sosfilt
    sos = butter(4, [fc / math.sqrt(2), fc * math.sqrt(2)], btype="bandpass", fs=fs, output="sos")
    return sosfilt(sos, x)


# ---------------------------------------------------------------- listening

def load_audio(path: str, max_seconds: float = 60.0) -> np.ndarray:
    """Read a sound file as mono at FS."""
    import soundfile as sf
    from scipy.signal import resample_poly
    with sf.SoundFile(path) as fh:
        x = fh.read(int(max_seconds * fh.samplerate), dtype="float64", always_2d=True).mean(axis=1)
        rate = fh.samplerate
    if not len(x):
        raise ValueError("The sound file is empty.")
    g = math.gcd(rate, FS)
    return x if rate == FS else resample_poly(x, FS // g, rate // g)


def test_sound() -> np.ndarray:
    """A few dry percussive hits: easy to hear the room in."""
    rng = np.random.default_rng(0)
    out = np.zeros(int(3.2 * FS))
    t = np.arange(int(0.25 * FS)) / FS
    kick = np.sin(2 * np.pi * (50 * t + 90 * 0.03 * (1 - np.exp(-t / 0.03)))) * np.exp(-t / 0.07)
    snap = rng.standard_normal(len(t)) * np.exp(-t / 0.012) * 0.5
    for i, hit in enumerate((kick, snap, kick, snap)):
        a = int(0.7 * i * FS)
        out[a:a + len(hit)] += hit
    return out


test_sound.__test__ = False       # not a pytest test


def auralise(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    """The sound as heard in the room, normalised to -3 dBFS."""
    from scipy.signal import fftconvolve
    return normalise(fftconvolve(x, ir[max(_onset(ir) - 48, 0):]))


def normalise(y: np.ndarray) -> np.ndarray:
    return y / max(float(np.abs(y).max()), 1e-12) * 10 ** (-3 / 20)
