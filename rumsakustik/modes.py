"""Room modes and modal bass response.

Two methods:
  * analytic – exact for a box (no slopes)
  * numeric  – the Helmholtz equation with rigid walls solved on a voxel grid
               (finite differences, eigenvalue problem). Works for any shape,
               including leaning walls. Sloping surfaces become steps in the grid,
               which gives an error of about one cell.

The response is a sum of modes damped by the reverberation time in the bass.
Levels are in dB relative to the free-field level 1 m from a single source.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

from .geometry import Room

C = 343.0  # speed of sound, m/s (20 °C)


@dataclass
class Grid:
    origin: np.ndarray     # cell centre of cell (0,0,0)
    spacing: np.ndarray    # (hx, hy, hz)
    dims: tuple[int, int, int]
    inside: np.ndarray     # bool (Nx*Ny*Nz,), C order (ix, iy, iz)
    centers: np.ndarray    # (n_inside, 3)

    @property
    def cell_volume(self) -> float:
        return float(np.prod(self.spacing))


@dataclass
class ModeSet:
    freqs: np.ndarray       # Hz, (M,)
    shapes: np.ndarray      # (M, n_inside) float32, max |ψ| = 1
    norms: np.ndarray       # Λ = mean of ψ² over the volume, (M,)
    labels: list[str]       # e.g. "(1,0,0) axial" or "#3"
    grid: Grid
    volume: float
    method: str             # "analytic" or "numeric"
    room_dims: tuple[float, float, float] | None = None   # (L,W,H) for exact values in a box
    indices: np.ndarray | None = None                     # (M,3) mode indices for a box
    _filled: np.ndarray | None = None

    def at(self, pts: np.ndarray) -> np.ndarray:
        """Value of the mode shapes at the points, (M, P).

        Box: exact cosine shape. Numeric: trilinear interpolation in the grid,
        where cells outside the room take the value of the nearest cell inside.
        """
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        if self.indices is not None:
            L, W, H = self.room_dims
            i, j, k = (self.indices[:, a:a + 1] for a in range(3))
            return (np.cos(i * np.pi * pts[:, 0] / L) * np.cos(j * np.pi * pts[:, 1] / W)
                    * np.cos(k * np.pi * pts[:, 2] / H))
        g = self.grid
        if self._filled is None:
            dims = g.dims
            axes = [g.origin[a] + np.arange(dims[a]) * g.spacing[a] for a in range(3)]
            X, Y, Z = np.meshgrid(*axes, indexing="ij")
            allpts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
            _, near = cKDTree(g.centers).query(allpts)
            self._filled = self.shapes[:, near].reshape((len(self.freqs), *dims))
        F = self._filled
        u = (pts - g.origin) / g.spacing
        out = np.zeros((len(self.freqs), len(pts)))
        for p, uvw in enumerate(u):
            i0 = np.clip(np.floor(uvw).astype(int), 0, np.array(g.dims) - 2)
            t = np.clip(uvw - i0, 0, 1)
            acc = 0
            for dx, dy, dz in itertools.product((0, 1), repeat=3):
                wgt = (t[0] if dx else 1 - t[0]) * (t[1] if dy else 1 - t[1]) * (t[2] if dz else 1 - t[2])
                acc = acc + wgt * F[:, i0[0] + dx, i0[1] + dy, i0[2] + dz]
            out[:, p] = acc
        return out

    def full_field(self, m: int) -> np.ndarray:
        """Mode m on the whole grid (Nx,Ny,Nz) with NaN outside the room."""
        out = np.full(self.grid.inside.size, np.nan, dtype=np.float32)
        out[self.grid.inside] = self.shapes[m]
        return out.reshape(self.grid.dims)


def make_grid(room: Room, h: float) -> Grid:
    dims = tuple(max(2, math.ceil(s / h)) for s in (room.L, room.W, room.H))
    spacing = np.array([room.L / dims[0], room.W / dims[1], room.H / dims[2]])
    axes = [(np.arange(n) + 0.5) * d for n, d in zip(dims, spacing)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    inside = room.contains(pts)
    return Grid(origin=spacing / 2, spacing=spacing, dims=dims, inside=inside, centers=pts[inside])


def grid_spacing(fmax: float, quality: str = "normal") -> float:
    ppw = {"coarse": 8, "normal": 12, "fine": 18}[quality]   # cells per wavelength at fmax
    return min(C / (fmax * ppw), 0.25)


def expected_count(room: Room, fmax: float) -> int:
    """Approximate number of modes below fmax (Weyl with surface and edge terms, box)."""
    V = room.L * room.W * room.H
    S = 2 * (room.L * room.W + room.L * room.H + room.W * room.H)
    E = 4 * (room.L + room.W + room.H)
    return int(4 * math.pi * V * fmax**3 / (3 * C**3) + math.pi * S * fmax**2 / (4 * C**2) + E * fmax / (8 * C)) + 1


# ---------------------------------------------------------------- analytic

def analytic_modes(room: Room, fmax: float, h: float | None = None) -> ModeSet:
    if not room.is_box:
        raise ValueError("The analytic method only applies to a box.")
    L, W, H = room.L, room.W, room.H
    grid = make_grid(room, h or grid_spacing(fmax))
    found = []
    nmax = [int(2 * s * fmax / C) + 1 for s in (L, W, H)]
    for i, j, k in itertools.product(*(range(n + 1) for n in nmax)):
        f = C / 2 * math.sqrt((i / L) ** 2 + (j / W) ** 2 + (k / H) ** 2)
        if f <= fmax:
            found.append((f, i, j, k))
    found.sort()
    x, y, z = grid.centers.T
    shapes = np.empty((len(found), len(x)), dtype=np.float32)
    labels, norms = [], []
    kind = {0: "", 1: "axial", 2: "tangential", 3: "oblique"}
    for m, (f, i, j, k) in enumerate(found):
        shapes[m] = np.cos(i * np.pi * x / L) * np.cos(j * np.pi * y / W) * np.cos(k * np.pi * z / H)
        norms.append(1.0 / ((2 if i else 1) * (2 if j else 1) * (2 if k else 1)))
        labels.append(f"({i},{j},{k}) {kind[(i > 0) + (j > 0) + (k > 0)]}".strip())
    return ModeSet(freqs=np.array([f for f, *_ in found]), shapes=shapes, norms=np.array(norms),
                   labels=labels, grid=grid, volume=L * W * H, method="analytic",
                   room_dims=(L, W, H), indices=np.array([idx for _, *idx in found], dtype=float).reshape(-1, 3))


# ---------------------------------------------------------------- numeric

def numeric_modes(room: Room, fmax: float, quality: str = "normal", volume: float | None = None) -> ModeSet:
    grid = make_grid(room, grid_spacing(fmax, quality))
    n = len(grid.centers)
    if n < 10:
        raise ValueError("The room is too small for the grid.")
    K = _neumann_laplacian(grid)
    k = min(n - 2, max(12, int(expected_count(room, fmax) * 1.25) + 10), 800)
    vals, vecs = eigsh(K, k=k, sigma=-1e-3, which="LM")
    order = np.argsort(vals)
    vals, vecs = np.clip(vals[order], 0, None), vecs[:, order]

    # Correct the systematic frequency error of finite differences (exact for axial modes).
    h = float(np.mean(grid.spacing))
    kk = 2 / h * np.arcsin(np.clip(h * np.sqrt(vals) / 2, 0, 1))
    freqs = C * kk / (2 * np.pi)
    keep = freqs <= fmax
    freqs, vecs = freqs[keep], vecs[:, keep]
    freqs[0] = 0.0  # the zero mode (pressure chamber) is exactly 0 Hz

    peak = np.abs(vecs).max(axis=0)
    sign = np.sign(vecs[np.argmax(np.abs(vecs), axis=0), np.arange(vecs.shape[1])])
    vecs = vecs / (peak * sign)
    norms = (vecs**2).mean(axis=0)
    return ModeSet(freqs=freqs, shapes=vecs.T.astype(np.float32), norms=norms,
                   labels=[f"#{i}" for i in range(len(freqs))], grid=grid,
                   volume=volume if volume is not None else n * grid.cell_volume, method="numeric")


def _neumann_laplacian(grid: Grid) -> sp.csr_matrix:
    """−∇² with rigid walls (∂p/∂n = 0): neighbours outside the room are not counted."""
    dims = grid.dims
    full_index = -np.ones(grid.inside.size, dtype=np.int64)
    full_index[grid.inside] = np.arange(grid.inside.sum())
    idx3 = full_index.reshape(dims)
    n = int(grid.inside.sum())
    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    for axis, hd in enumerate(grid.spacing):
        w = 1.0 / hd**2
        a = np.take(idx3, range(0, dims[axis] - 1), axis=axis).ravel()
        b = np.take(idx3, range(1, dims[axis]), axis=axis).ravel()
        ok = (a >= 0) & (b >= 0)
        a, b = a[ok], b[ok]
        rows += [a, b]
        cols += [b, a]
        vals += [np.full(len(a), -w)] * 2
        np.add.at(diag, a, w)
        np.add.at(diag, b, w)
    rows.append(np.arange(n))
    cols.append(np.arange(n))
    vals.append(diag)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def compute_modes(room: Room, fmax: float, quality: str = "normal", volume: float | None = None) -> ModeSet:
    """Analytic method for a box, otherwise numeric."""
    if room.is_box:
        return analytic_modes(room, fmax, grid_spacing(fmax, quality))
    return numeric_modes(room, fmax, quality, volume)


# ---------------------------------------------------------------- response

@dataclass
class Source:
    pos: tuple[float, float, float]
    gain_db: float = 0.0
    delay_ms: float = 0.0
    invert: bool = False


def modal_response(ms: ModeSet, sources: list[Source], receiver, freqs: np.ndarray, rt60: float) -> np.ndarray:
    """Pressure at the receiver in dB relative to free field 1 m from one source."""
    if not sources:
        return np.full(len(freqs), np.nan)
    w = 2 * np.pi * np.asarray(freqs, dtype=float)
    wn = 2 * np.pi * ms.freqs
    delta = 6.91 / rt60
    psi_r = ms.at(np.asarray(receiver, dtype=float))[:, 0]          # (M,)
    psi_s = ms.at(np.array([s.pos for s in sources], dtype=float))   # (M, S)
    g = np.array([10 ** (s.gain_db / 20) * (-1 if s.invert else 1) for s in sources])
    tau = np.array([s.delay_ms / 1000 for s in sources])
    drive = psi_s[:, :, None] * (g[:, None] * np.exp(-1j * w[None, :] * tau[:, None]))[None]  # (M,S,F)
    num = psi_r[:, None] * drive.sum(axis=1)                          # (M,F)
    den = ms.norms[:, None] * (wn[:, None] ** 2 - w[None, :] ** 2 + 2j * delta * w[None, :])
    p = (num / den).sum(axis=0)
    return 20 * np.log10(np.abs(p) * 4 * np.pi * C**2 / ms.volume + 1e-12)


def pressure_field(ms: ModeSet, sources: list[Source], freq: float, rt60: float) -> np.ndarray:
    """Level in dB (as in modal_response) in every cell inside the room at one frequency."""
    w = 2 * np.pi * freq
    wn = 2 * np.pi * ms.freqs
    psi_s = ms.at(np.array([s.pos for s in sources], dtype=float))
    g = np.array([10 ** (s.gain_db / 20) * (-1 if s.invert else 1) * np.exp(-1j * w * s.delay_ms / 1000)
                  for s in sources])
    amp = (psi_s @ g) / (ms.norms * (wn**2 - w**2 + 2j * 6.91 / rt60 * w))
    p = amp.astype(np.complex64) @ ms.shapes
    return 20 * np.log10(np.abs(p) * 4 * np.pi * C**2 / ms.volume + 1e-12)
