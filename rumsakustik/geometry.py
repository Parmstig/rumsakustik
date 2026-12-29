"""Room geometry: a box where sloping surfaces cut off corners.

Coordinates (metres), the same as in RoomSoundMap:
  x  from the front wall (the screen) into the room, 0..L
  y  from the left wall to the right, 0..W
  z  from the floor up, 0..H

A slope runs along the edge between a wall and the ceiling: it starts on the wall
at `start_height` (the knee wall height) and meets the ceiling `inset` metres from the wall.
With start_height = 0 the whole wall leans from the floor. With inset = the full depth of
the room it becomes a sloping ceiling that reaches the opposite wall.
Slopes keep the room convex, which keeps the geometry simple and robust.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection

WALLS = ("front", "back", "left", "right")
WALL_NAMES = {"front": "Front wall", "back": "Back wall", "left": "Left wall", "right": "Right wall"}
EPS = 1e-7


@dataclass
class Slope:
    wall: str = "back"          # one of WALLS
    start_height: float = 1.2    # m, where the slope starts on the wall
    inset: float = 1.0        # m, how far into the ceiling the slope ends

    def angle_from_vertical(self, H: float) -> float:
        """Angle of the slope from vertical, in degrees."""
        rise = H - self.start_height
        return math.degrees(math.atan2(self.inset, rise)) if rise > 0 else 90.0


@dataclass
class Room:
    L: float = 6.0
    W: float = 4.5
    H: float = 2.5
    slopes: list[Slope] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Room":
        return Room(L=d["L"], W=d["W"], H=d["H"],
                    slopes=[Slope(**s) for s in d.get("slopes", [])])

    @property
    def is_box(self) -> bool:
        return not self.slopes

    def validate(self) -> list[str]:
        errs = []
        if min(self.L, self.W, self.H) <= 0:
            errs.append("The room dimensions must be greater than zero.")
        for i, s in enumerate(self.slopes, 1):
            depth = self.L if s.wall in ("front", "back") else self.W
            if s.wall not in WALLS:
                errs.append(f"Slope {i}: unknown wall {s.wall!r}.")
            if not 0 <= s.start_height < self.H:
                errs.append(f"Slope {i}: the start height must be between 0 and the ceiling height.")
            if not 0 < s.inset <= depth:
                errs.append(f"Slope {i}: the inset must be greater than 0 and at most {depth:g} m.")
        return errs

    # ---- planes (outward normal n, n·p <= d inside the room) ----

    def planes(self) -> list[tuple[str, np.ndarray, float]]:
        L, W, H = self.L, self.W, self.H
        out = [
            ("floor", np.array([0, 0, -1.0]), 0.0),
            ("ceiling", np.array([0, 0, 1.0]), H),
            ("front", np.array([-1.0, 0, 0]), 0.0),
            ("back", np.array([1.0, 0, 0]), L),
            ("left", np.array([0, -1.0, 0]), 0.0),
            ("right", np.array([0, 1.0, 0]), W),
        ]
        for i, s in enumerate(self.slopes):
            out.append((f"slope{i + 1}", *_slope_plane(self, s)))
        return out

    def contains(self, pts: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        """Bool per point (N,3): is the point inside the room?"""
        pts = np.atleast_2d(pts)
        ok = np.ones(len(pts), dtype=bool)
        for _, n, d in self.planes():
            ok &= pts @ n <= d + tol
        return ok

    # ---- polyhedron ----

    def polyhedron(self) -> "Polyhedron":
        planes = self.planes()
        A = np.array([n for _, n, _ in planes])
        b = np.array([d for _, _, d in planes])
        interior = _chebyshev_center(A, b)
        hs = HalfspaceIntersection(np.hstack([A, -b[:, None]]), interior)
        verts = _dedupe(hs.intersections)
        volume = ConvexHull(verts).volume

        faces = []
        for key, n, d in planes:
            on = verts[np.abs(verts @ n - d) < 1e-6]
            if len(on) < 3:
                continue  # the plane only touches an edge, the surface is cut away
            poly = _order_polygon(on, n)
            area = _polygon_area(poly, n)
            if area < 1e-6:
                continue
            faces.append(Face(key=key, name=surface_name(key, self), normal=n, polygon=poly, area=area))
        return Polyhedron(vertices=verts, faces=faces, volume=volume)


@dataclass
class Face:
    key: str
    name: str
    normal: np.ndarray
    polygon: np.ndarray   # (k,3), counter-clockwise seen from outside
    area: float


@dataclass
class Polyhedron:
    vertices: np.ndarray
    faces: list[Face]
    volume: float

    @property
    def surface_area(self) -> float:
        return sum(f.area for f in self.faces)


def surface_name(key: str, room: Room | None = None) -> str:
    fixed = {"floor": "Floor", "ceiling": "Ceiling", **WALL_NAMES}
    if key in fixed:
        return fixed[key]
    if key.startswith("slope") and room is not None:
        i = int(key[len("slope"):]) - 1
        if 0 <= i < len(room.slopes):
            return f"Slope {i + 1} ({WALL_NAMES[room.slopes[i].wall].lower()})"
    return key


def _slope_plane(room: Room, s: Slope) -> tuple[np.ndarray, float]:
    """Plane through the wall edge at start_height and the ceiling edge inset metres in."""
    L, W, H = room.L, room.W, room.H
    rise = H - s.start_height
    # in the wall's local system: u = distance in from the wall, z = height.
    # Outward normal: (−rise in u, inset in z).
    # The points (u=0, z=start_height) and (u=inset, z=H) lie on the plane.
    nu, nz = -rise, s.inset
    norm = math.hypot(nu, nz)
    nu, nz = nu / norm, nz / norm
    c = nz * s.start_height  # nu*0 + nz*start_height
    if s.wall == "front":      # u = x
        n, d = np.array([nu, 0, nz]), c
    elif s.wall == "back":     # u = L - x  ⇒ nu*(L-x) = -nu*x + nu*L
        n, d = np.array([-nu, 0, nz]), c - nu * L
    elif s.wall == "left":  # u = y
        n, d = np.array([0, nu, nz]), c
    else:                      # right, u = W - y
        n, d = np.array([0, -nu, nz]), c - nu * W
    return n, float(d)


def _chebyshev_center(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(A, axis=1)
    res = linprog(c=[0, 0, 0, -1], A_ub=np.hstack([A, norms[:, None]]), b_ub=b,
                  bounds=[(None, None)] * 3 + [(0, None)], method="highs")
    if not res.success or res.x[3] <= 1e-6:
        raise ValueError("The room has no volume with these slopes.")
    return res.x[:3]


def _dedupe(pts: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    out: list[np.ndarray] = []
    for p in pts:
        if not any(np.linalg.norm(p - q) < tol for q in out):
            out.append(p)
    return np.array(out)


def _order_polygon(pts: np.ndarray, n: np.ndarray) -> np.ndarray:
    c = pts.mean(axis=0)
    a = np.cross(n, [1, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    ang = np.arctan2((pts - c) @ b, (pts - c) @ a)
    return pts[np.argsort(ang)]


def _polygon_area(poly: np.ndarray, n: np.ndarray) -> float:
    s = np.zeros(3)
    for i in range(len(poly)):
        s += np.cross(poly[i], poly[(i + 1) % len(poly)])
    return abs(float(s @ n)) / 2
