"""The wave simulation, reflections and impulse response against known answers."""

import math

import numpy as np
import pytest

from rumsakustik.geometry import Room, Slope
from rumsakustik.impulse import METRIC_BANDS, decay_map, high_band, impulse_response, low_band, metrics
from rumsakustik.modes import C, Source, analytic_modes, modal_response
from rumsakustik.rays import paths
from rumsakustik.reverb import BANDS, Acoustics, Treatment, band_alphas, reverb
from rumsakustik.wave import _ALPHA, admittance, pulse, simulate, transfer, wave_grid

BOX = Room(5.0, 4.0, 2.5)


def even(poly, a):
    return {f.key: a for f in poly.faces}


def decay_time(t, p, lo=-5, hi=-25):
    e = np.cumsum(p[::-1] ** 2)[::-1]
    db = 10 * np.log10(e / e[0])
    sel = (db < lo) & (db > hi)
    return -60 / np.polyfit(t[sel], db[sel], 1)[0]


def test_free_field_level_and_arrival():
    """1 m from the source, before any reflection, the pressure equals the source signal."""
    room = Room(6, 6, 6)
    wg = wave_grid(room, room.polyhedron(), {}, 400, ppw=16)
    sig = pulse(400, wg.dt)
    r = simulate(wg, [((3, 3, 3), sig)], [(4, 3, 3), (3, 4.2, 3)], 0.012)
    assert np.abs(r.receivers[0]).max() == pytest.approx(np.abs(sig).max(), rel=0.05)
    assert np.abs(r.receivers[1]).max() == pytest.approx(np.abs(sig).max() / 1.2, rel=0.05)
    lag = r.t[np.argmax(r.receivers[0])] - np.argmax(sig) * wg.dt
    assert lag == pytest.approx(1 / C, abs=2 * wg.dt)


def test_admittance_gives_table_absorption():
    for a in (0.05, 0.3, 0.8):
        b = float(admittance(a))
        th = (np.arange(4000) + 0.5) / 4000 * np.pi / 2
        z = np.cos(th) / b
        paris = np.sum(4 * z / (z + 1) ** 2 * np.sin(2 * th)) * np.pi / 2 / 4000
        assert paris == pytest.approx(a, abs=0.005)
    assert _ALPHA[-1] > 0.94


def test_wave_matches_modal_model():
    """Two independent methods agree on the bass response of a lightly damped box."""
    poly = BOX.polyhedron()
    a = 0.12
    src, rcv = (0.4, 0.5, 0.3), (3.3, 1.7, 1.1)
    f = np.linspace(25, 110, 120)
    wg = wave_grid(BOX, poly, even(poly, a), 220, ppw=12)
    sig = pulse(220, wg.dt)
    r = simulate(wg, [(src, sig)], [rcv], 2.5)
    wave = 20 * np.log10(np.abs(transfer(r.receivers[0], sig, wg.dt, f)))
    rt = decay_time(r.t, r.receivers[0])
    modal = modal_response(analytic_modes(BOX, 400), [Source(src)], rcv, f, rt)
    assert np.median(np.abs(wave - modal)) < 1.5
    assert f[np.argmax(wave)] == pytest.approx(f[np.argmax(modal)], abs=1.5)


@pytest.mark.parametrize("room", [BOX, Room(5.0, 4.0, 2.5, [Slope("back", 0.8, 1.5), Slope("left", 1.0, 0.9)])])
def test_wave_decay_agrees_with_statistics(room):
    poly = room.polyhedron()
    a = 0.2
    wg = wave_grid(room, poly, even(poly, a), 500, ppw=8)
    sig = pulse(500, wg.dt)
    r = simulate(wg, [((0.7, 1.4, 0.6), sig)], [(2.9, 2.6, 1.1), (2.0, 1.7, 0.7)], 0.6)
    rt = np.mean([decay_time(r.t, x) for x in r.receivers])
    eyring = 0.161 * poly.volume / (-poly.surface_area * math.log(1 - a))
    assert rt == pytest.approx(eyring, rel=0.3)


def test_wave_is_stable_in_a_rigid_room():
    room = Room(3, 2.5, 2.4, [Slope("right", 0.5, 1.0)])
    wg = wave_grid(room, room.polyhedron(), {f.key: 0.0 for f in room.polyhedron().faces}, 300)
    r = simulate(wg, [((1, 1, 1), pulse(300, wg.dt))], [(2, 1, 1)], 2.0)
    first, last = np.array_split(np.abs(r.receivers[0]), 2)
    assert np.isfinite(last).all() and last.max() < 1.5 * first.max()


def test_reflections_in_a_box():
    poly = BOX.polyhedron()
    src, rcv = np.array([1.0, 1.0, 1.0]), np.array([4.0, 2.0, 1.2])
    ps = paths(poly, src, rcv, even(poly, 0.0), max_order=1)
    assert len(ps) == 7 and ps[0].order == 0
    assert ps[0].distance == pytest.approx(np.linalg.norm(src - rcv))
    floor = next(p for p in ps if p.surfaces == ["Floor"])
    assert floor.distance == pytest.approx(math.sqrt(3**2 + 1 + 2.2**2))
    assert floor.points[1][2] == pytest.approx(0)
    # the number of images of order n in a box is 4n² + 2
    assert sum(p.order == 2 for p in paths(poly, src, rcv, {}, max_order=2)) == 18


def test_reflections_agree_with_pyroomacoustics_in_a_sloped_room():
    import pyroomacoustics as pra
    room = Room(5.0, 4.0, 2.5, [Slope("back", 0.8, 1.5)])
    poly = room.polyhedron()
    src, rcv = (0.9, 1.1, 0.9), (2.9, 2.6, 1.15)
    walls = [pra.wall_factory(f.polygon.T, np.array([0.1]), np.array([0.0])) for f in poly.faces]
    pr = pra.Room(walls, fs=8000, max_order=2)
    pr.add_source(np.array(src))
    pr.add_microphone(np.array(rcv))
    pr.image_source_model()
    vis = pr.visibility[0][0].astype(bool)
    theirs = np.sort(np.linalg.norm(pr.sources[0].images[:, vis] - np.array(rcv)[:, None], axis=0))
    ours = np.sort([p.distance for p in paths(poly, src, rcv, {}, max_order=2)])
    assert np.allclose(np.unique(theirs.round(4)), np.unique(ours.round(4)), atol=1e-3)


def test_high_band_direct_sound_is_calibrated():
    """Direct sound at 2 m is half the free-field pressure at 1 m, as in the wave simulation."""
    room = Room(12, 12, 12)
    poly = room.polyhedron()
    al = {b: even(poly, 0.99) for b in BANDS}
    h = high_band(room, poly, [Source((6, 6, 6))], (8, 6, 6), al, 0.0, 0.05)
    n = int(2 / C * 48000)
    H = np.abs(np.fft.rfft(h[n - 60:n + 120], 4096))
    f = np.fft.rfftfreq(4096, 1 / 48000)
    assert np.median(H[(f > 500) & (f < 4000)]) == pytest.approx(0.5, rel=0.1)
    assert abs(np.argmax(np.abs(h)) - n) <= 3


def test_wave_and_ray_halves_have_the_same_level():
    """Two different methods and the diffuse-field formula agree, so the crossover is seamless."""
    poly = BOX.polyhedron()
    a = 0.25
    al = even(poly, a)
    lev = []
    rng = np.random.default_rng(0)
    for _ in range(10):
        src, rcv = rng.uniform((0.5, 0.5, 0.5), (4.5, 3.5, 2.0), (2, 3))
        src = tuple(src)
        parts = (low_band(BOX, poly, [Source(src)], rcv, al, 400, 0.6),
                 high_band(BOX, poly, [Source(src)], rcv, {b: al for b in BANDS}, 0.15, 0.6))
        f = np.fft.rfftfreq(len(parts[0]), 1 / 48000)
        band = (f > 150) & (f < 300)
        lev.append([(np.abs(np.fft.rfft(h)) ** 2)[band].mean() for h in parts])
    low, high = 10 * np.log10(np.mean(lev, axis=0))
    theory = 10 * math.log10(16 * math.pi * (1 - a) / (poly.surface_area * a))
    assert abs(low - high) < 2.5
    assert abs(low - theory) < 2.5 and abs(high - theory) < 2.5


def test_impulse_response_decay_agrees_with_statistics():
    poly = BOX.polyhedron()
    ac = Acoustics(treatments=[Treatment("back", "Absorber 100 mm mineral wool", 5.0)])
    r = impulse_response(BOX, poly, ac, [(Source((0.5, 1.0, 1.0)), False)], (3.4, 2.1, 1.1), 0.7, fc=250)
    m = metrics(r.ir, r.fs)
    st = reverb(poly.faces, poly.volume, ac).eyring
    assert np.isfinite(m["T20"]).all()
    assert 0.6 < m["T20"][3] / st[3] < 2.0


def test_metrics_of_an_exponential_decay():
    fs, T = 48000, 0.5
    t = np.arange(int(fs * 1.2)) / fs
    noise = lambda seed: np.random.default_rng(seed).standard_normal(len(t))
    ms = [metrics(noise(s) * 10 ** (-3 * t / T), fs) for s in range(12)]
    assert np.allclose(np.mean([m["T30"] for m in ms], axis=0)[1:], T, rtol=0.05)
    expect = 10 * math.log10(10 ** (6 * 0.08 / T) - 1)
    assert np.allclose(np.mean([m["C80"] for m in ms], axis=0)[3:], expect, atol=0.8)
    noisy = metrics(noise(2) * 10 ** (-3 * t / T) + 1e-3 * noise(99), fs, measured=True)
    assert np.allclose(noisy["T20"][3:], T, rtol=0.1)
    cut = metrics(noise(2) * 10 ** (-3 * t / T), fs, valid=(20, 200))
    assert np.isfinite(cut["T20"][0]) and np.isnan(cut["T20"][1:]).all()
    assert len(METRIC_BANDS) == 6


def test_decay_map_finds_the_slow_mode():
    fs = 48000
    t = np.arange(fs) / fs
    ir = np.sin(2 * np.pi * 45 * t) * np.exp(-t / 0.2) + np.sin(2 * np.pi * 90 * t) * np.exp(-t / 0.03)
    tt, f, Z = decay_map(ir, fs)
    late = Z[np.searchsorted(tt, 0.3)]
    assert f[late.argmax()] == pytest.approx(45, abs=2)


def test_treatments_change_band_alphas():
    poly = BOX.polyhedron()
    a = band_alphas(poly.faces, Acoustics(treatments=[Treatment("back", "Absorber 100 mm mineral wool", 5.0)]))
    assert a[500]["back"] == pytest.approx((5 * 1.0 + 5 * 0.05) / 10)
    assert a[500]["front"] == pytest.approx(0.05)
