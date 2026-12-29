"""Early reflections with the image source method, for convex rooms with any slopes.

Each reflection path is traced exactly: which surfaces it hits, where, when it arrives
and how strong it is. Specular reflections only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import Polyhedron
from .modes import C


@dataclass
class Path:
    points: np.ndarray        # source, bounce points, listener
    surfaces: list[str]       # names of the surfaces that were hit; empty = direct sound
    distance: float           # m
    level_db: float           # dB re free field 1 m
    source: str = ""
    delay_ms: float = 0.0     # electrical delay of the source

    @property
    def order(self) -> int:
        return len(self.surfaces)

    @property
    def time_ms(self) -> float:
        return self.distance / C * 1000 + self.delay_ms


def paths(poly: Polyhedron, src, rcv, alphas: dict[str, float], max_order: int = 2, gain_db: float = 0.0,
          source: str = "", delay_ms: float = 0.0) -> list[Path]:
    """All specular paths from src to rcv up to max_order, sorted by arrival time."""
    normals = [np.asarray(f.normal, dtype=float) for f in poly.faces]
    offs = [float(n @ f.polygon[0]) for n, f in zip(normals, poly.faces)]
    loss = [10 * math.log10(max(1 - alphas.get(f.key, 0.05), 1e-3)) for f in poly.faces]
    src, rcv = np.asarray(src, dtype=float), np.asarray(rcv, dtype=float)
    out: list[Path] = []
    seen: set[tuple] = set()

    def trace(images, seq):
        """Walk back from the listener through the images to find the bounce points."""
        pts, p = [rcv], rcv
        for img, s in zip(reversed(images[1:]), reversed(seq)):
            d = img - p
            den = normals[s] @ d
            if den <= 1e-12:
                return None
            t = (offs[s] - normals[s] @ p) / den
            if not 1e-9 < t < 1:
                return None
            p = p + t * d
            if any(n @ p > o + 1e-7 for n, o in zip(normals, offs)):
                return None                       # hits the plane outside the surface
            pts.append(p)
        pts.append(src)
        return np.array(pts[::-1])

    def visit(images, seq):
        pts = trace(images, seq)
        if pts is not None:
            dist = float(np.linalg.norm(images[-1] - rcv))
            # A path through an edge or corner is found once per order of the surfaces; keep one.
            key = (tuple(np.round(images[-1], 6)), len(seq))
            if key not in seen:
                seen.add(key)
                lev = gain_db - 20 * math.log10(max(dist, 0.05)) + sum(loss[s] for s in seq)
                out.append(Path(pts, [poly.faces[s].name for s in seq], dist, lev, source, delay_ms))
        if len(seq) == max_order:
            return
        for s, (n, o) in enumerate(zip(normals, offs)):
            d = o - n @ images[-1]
            if d <= 1e-9 or (seq and seq[-1] == s):
                continue                          # the image is behind this surface
            visit(images + [images[-1] + 2 * d * n], seq + [s])

    visit([src], [])
    return sorted(out, key=lambda p: p.time_ms)
