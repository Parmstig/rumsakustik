"""Wave simulation: the 3D wave equation solved in time on a voxel grid (FDTD).

The standard 7-point leapfrog scheme with locally reacting walls. Every boundary face
has a real specific admittance β taken from the absorption coefficient of its surface,
so walls both reflect and absorb. β is chosen so that the random-incidence (Paris)
absorption equals the table value, which makes the decay agree with statistical theory.

Sloping surfaces become steps in the grid. The admittance of each surface is scaled by
true area / stepped area, so the total absorption stays right.

Sources are scaled so that the free-field pressure 1 m from the source equals the source
signal. Levels are therefore dB relative to free field at 1 m, as in modes.py.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .geometry import Polyhedron, Room
from .modes import C, Grid, Source, make_grid

MAX_CELLS = 30_000_000
_LOCK = threading.Lock()      # numba's thread pool must only be used by one simulation at a time


# ---------------------------------------------------------------- walls

def _paris_table() -> tuple[np.ndarray, np.ndarray]:
    beta = np.concatenate([[0.0], np.geomspace(1e-4, 0.64, 400)])
    mu = (np.arange(2000) + 0.5) / 2000                      # cos θ
    a = 4 * beta[:, None] * mu / (mu + beta[:, None]) ** 2   # absorption per angle
    return (a * 2 * mu).mean(axis=1), beta


_ALPHA, _BETA = _paris_table()


def admittance(alpha) -> np.ndarray:
    """Real specific admittance with the given random-incidence absorption (at most about 0.95)."""
    return np.interp(np.asarray(alpha, dtype=float), _ALPHA, _BETA)


@dataclass
class WaveGrid:
    grid: Grid
    dt: float
    lam2: tuple[float, float, float]     # (c·dt/h)² per axis
    a: np.ndarray                        # update coefficients on the padded grid
    b: np.ndarray
    c: np.ndarray

    @property
    def fs(self) -> float:
        return 1.0 / self.dt


def wave_grid(room: Room, poly: Polyhedron, alphas: dict[str, float], fmax: float, ppw: float = 10.0) -> WaveGrid:
    """alphas: random-incidence absorption per surface key. ppw: cells per wavelength at fmax."""
    h = C / (fmax * ppw)
    if room.L * room.W * room.H / h**3 > MAX_CELLS:
        raise ValueError(f"The room is too large for {fmax:.0f} Hz. Choose a lower frequency.")
    grid = make_grid(room, min(h, room.H / 6))
    hs = grid.spacing
    dt = 0.995 / (C * math.sqrt(float(np.sum(1 / hs**2))))
    lam = C * dt / hs
    inside = np.pad(grid.inside.reshape(grid.dims), 1)

    diag = np.zeros(inside.shape)
    loss = np.zeros(inside.shape)
    for idx, axis, weight in _boundary_faces(room, poly, grid, inside, alphas):
        np.add.at(loss, tuple(idx.T), weight * lam[axis] / 2)
    for axis in range(3):
        for shift in (1, -1):
            diag += lam[axis] ** 2 * np.roll(inside, shift, axis=axis)
    b = np.where(inside, 1 / (1 + loss), 0.0)
    return WaveGrid(grid, dt, tuple(lam**2), ((2 - diag) * b).astype(np.float32), b.astype(np.float32),
                    ((1 - loss) * b).astype(np.float32))


def _boundary_faces(room, poly, grid, inside, alphas):
    """Yields (padded cell indices, axis, admittance) for all cell faces on the boundary."""
    keys = [f.key for f in poly.faces]
    normals = np.array([f.normal for f in poly.faces])
    offs = np.array([f.normal @ f.polygon[0] for f in poly.faces])
    slopes = np.array([k.startswith("slope") for k in keys])
    hs = grid.spacing
    walls = {(0, -1): "front", (0, 1): "back", (1, -1): "left", (1, 1): "right", (2, -1): "floor", (2, 1): "ceiling"}
    out, area = [], np.zeros(len(keys))
    for axis in range(3):
        for sgn in (-1, 1):
            nb = np.roll(inside, -sgn, axis=axis)
            idx = np.argwhere(inside & ~nb)
            step = np.zeros(3)
            step[axis] = sgn * 0.5
            pts = (idx - 0.5 + step) * hs
            at_box = idx[:, axis] == (1 if sgn < 0 else grid.dims[axis])
            face = np.full(len(idx), -1)
            wall = walls[axis, sgn]
            if wall in keys:
                face[at_box] = keys.index(wall)
            rest = face < 0
            if rest.any():
                dist = np.abs(pts[rest] @ normals.T - offs)
                if slopes.any():
                    dist[:, ~slopes] = np.inf
                face[rest] = dist.argmin(axis=1)
            np.add.at(area, face, float(np.prod(hs) / hs[axis]))
            out.append((idx, axis, face))
    beta = admittance([alphas.get(k, 0.05) for k in keys])
    scale = np.array([f.area for f in poly.faces]) / np.maximum(area, 1e-9)
    beta = beta * np.where(area > 0, scale, 0)
    for idx, axis, face in out:
        yield idx, axis, beta[face]


# ---------------------------------------------------------------- time stepping

@njit(parallel=True, fastmath=True, cache=True)
def _step(p, q, a, b, c, lx, ly, lz):
    """q (the previous step) is overwritten by the next step."""
    nx, ny, nz = p.shape
    for i in prange(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                s = (lx * (p[i - 1, j, k] + p[i + 1, j, k]) + ly * (p[i, j - 1, k] + p[i, j + 1, k])
                     + lz * (p[i, j, k - 1] + p[i, j, k + 1]))
                q[i, j, k] = a[i, j, k] * p[i, j, k] + b[i, j, k] * s - c[i, j, k] * q[i, j, k]


def _weights(wg: WaveGrid, pos) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """Trilinear weights on the cells inside the room around a point."""
    g = wg.grid
    u = np.asarray(pos, dtype=float) / g.spacing + 0.5       # padded index coordinates
    i0 = np.floor(u).astype(int)
    t = u - i0
    corners = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    w = np.prod(np.where(corners, t, 1 - t), axis=1)
    idx = np.clip(i0 + corners, 0, np.array(wg.b.shape) - 1)
    w = w * (wg.b[tuple(idx.T)] > 0)
    if w.sum() < 1e-9:
        raise ValueError("A source or listener is outside the room.")
    return tuple(idx.T), w / w.sum()


@dataclass
class WaveResult:
    t: np.ndarray                     # s, per step
    receivers: np.ndarray             # (R, steps)
    frames_t: np.ndarray              # s, per stored frame
    frames: list[np.ndarray]          # three planes: x, y and z, each (F, n1, n2)
    index: tuple[int, int, int]       # cell index of the planes
    wg: WaveGrid
    cloud: np.ndarray | None = None   # (F, N) pressure at the cloud points


def simulate(wg: WaveGrid, sources: list[tuple[tuple, np.ndarray]], receivers, duration: float,
             planes=None, frame_dt: float = 2.5e-4, progress=None, cloud=None) -> WaveResult:
    """sources: (position, signal sampled at wg.dt). planes: (x, y, z) to film, or None.
    cloud: points (N, 3) inside the room whose pressure is filmed too.
    progress(fraction) may return False to stop."""
    steps = int(math.ceil(duration / wg.dt))
    p = np.zeros(wg.b.shape, dtype=np.float32)
    q = np.zeros_like(p)
    gain = wg.dt**2 * 4 * math.pi * C**2 / wg.grid.cell_volume
    src = []
    for pos, sig in sources:
        idx, w = _weights(wg, pos)
        src.append((idx, (w * gain * wg.b[idx]).astype(np.float32), np.asarray(sig, dtype=np.float32)))
    rec = [_weights(wg, r) for r in receivers]
    out = np.zeros((len(rec), steps))
    lx, ly, lz = (np.float32(v) for v in wg.lam2)
    frames, frames_t, index = ([], [], []), [], (0, 0, 0)
    if planes is not None:
        index = tuple(int(np.clip(planes[a] / wg.grid.spacing[a], 0, wg.grid.dims[a] - 1)) for a in range(3))
    puffs, ci = [], None
    if cloud is not None:
        ci = tuple((np.clip((np.asarray(cloud) / wg.grid.spacing).astype(int), 0, np.array(wg.grid.dims) - 1) + 1).T)
    every = max(1, round(frame_dt / wg.dt))
    for n in range(steps):
        with _LOCK:
            _step(p, q, wg.a, wg.b, wg.c, lx, ly, lz)
        p, q = q, p
        for idx, w, sig in src:
            if n < len(sig):
                np.add.at(p, idx, w * sig[n])
        for r, (idx, w) in enumerate(rec):
            out[r, n] = p[idx] @ w
        if planes is not None and n % every == 0:
            i, j, k = (v + 1 for v in index)
            frames[0].append(p[i, 1:-1, 1:-1].copy())
            frames[1].append(p[1:-1, j, 1:-1].copy())
            frames[2].append(p[1:-1, 1:-1, k].copy())
            frames_t.append((n + 1) * wg.dt)
            if ci is not None:
                puffs.append(p[ci])
        if progress and n % 50 == 0 and progress(n / steps) is False:
            raise InterruptedError
    return WaveResult((np.arange(steps) + 1) * wg.dt, out, np.array(frames_t), [np.array(f) for f in frames],
                      index, wg, np.array(puffs) if ci is not None else None)


# ---------------------------------------------------------------- signals

def pulse(fmax: float, dt: float) -> np.ndarray:
    """A short pulse without DC (derivative of a Gaussian), with content up to about fmax."""
    s = 1 / (math.pi * fmax) * 1.05
    t = np.arange(0, 9 * s, dt) - 4.5 * s
    y = -t / s * np.exp(0.5 - 0.5 * (t / s) ** 2)
    return y - y.mean()


def tone(freq: float, duration: float, dt: float) -> np.ndarray:
    t = np.arange(0, duration, dt)
    return np.sin(2 * math.pi * freq * t) * np.clip(t * freq / 2, 0, 1)


def drive(s: Source, sig: np.ndarray, dt: float) -> np.ndarray:
    """The signal with the level, polarity and delay of the source."""
    g = 10 ** (s.gain_db / 20) * (-1 if s.invert else 1)
    d = s.delay_ms / 1000 / dt
    n = np.arange(len(sig) + int(math.ceil(d)))
    return g * np.interp(n - d, np.arange(len(sig)), sig, left=0, right=0)


def transfer(res: np.ndarray, sig: np.ndarray, dt: float, freqs: np.ndarray) -> np.ndarray:
    """Complex transfer function at freqs: received signal divided by the source signal."""
    def dft(x):
        n = np.arange(len(x))
        return np.array([np.dot(x, np.exp(-2j * math.pi * f * dt * n)) for f in np.atleast_1d(freqs)])
    # simulate() records sample n after the source sample n has been added, one step late
    return dft(res) / dft(sig) * np.exp(-2j * math.pi * np.atleast_1d(freqs) * dt)
