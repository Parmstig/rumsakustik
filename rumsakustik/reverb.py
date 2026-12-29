"""Materials, absorption and reverberation time (Sabine and Eyring).

The absorption coefficients are typical table values (approximate) for the octave bands
125–4000 Hz. Replace or add materials from the manufacturer's data when you have it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

BANDS = (125, 250, 500, 1000, 2000, 4000)

MATERIALS: dict[str, tuple[float, ...]] = {
    "Plasterboard on studs":            (0.29, 0.10, 0.05, 0.04, 0.07, 0.09),
    "Concrete / plaster, painted":          (0.01, 0.01, 0.02, 0.02, 0.02, 0.03),
    "Brick, unpainted":                 (0.03, 0.03, 0.03, 0.04, 0.05, 0.07),
    "Wood floor / parquet on joists":    (0.15, 0.11, 0.10, 0.07, 0.06, 0.07),
    "Tile / stone":                (0.01, 0.01, 0.01, 0.02, 0.02, 0.02),
    "Carpet on concrete":   (0.02, 0.06, 0.14, 0.37, 0.60, 0.65),
    "Thick carpet with underlay":          (0.08, 0.24, 0.57, 0.69, 0.71, 0.73),
    "Wood panelling with air gap":        (0.30, 0.25, 0.15, 0.10, 0.10, 0.10),
    "Window (glass)":                (0.35, 0.25, 0.18, 0.12, 0.07, 0.04),
    "Heavy curtain, pleated":           (0.14, 0.35, 0.55, 0.72, 0.70, 0.65),
    "Absorber 50 mm mineral wool":    (0.20, 0.70, 1.00, 1.00, 1.00, 1.00),
    "Absorber 100 mm mineral wool":   (0.60, 1.00, 1.00, 1.00, 1.00, 1.00),
    "Absorber 100 mm + 100 mm air gap": (0.85, 1.00, 1.00, 1.00, 1.00, 1.00),
    "Acoustically transparent screen":     (0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
    "Upholstered sofa / armchairs":      (0.30, 0.45, 0.60, 0.70, 0.70, 0.65),
}

# Air absorption m (1/m) at 20 °C and 50 % RH, approximate values (ISO 9613-1).
AIR_M = (0.0001, 0.0002, 0.0006, 0.0010, 0.0024, 0.0083)

DEFAULT_MATERIAL = {"floor": "Wood floor / parquet on joists", "ceiling": "Plasterboard on studs"}
FALLBACK_MATERIAL = "Plasterboard on studs"


@dataclass
class Treatment:
    """Part of a surface with another material, e.g. an absorber or a window."""
    surface: str          # key of the surface, e.g. "back" or "slope1"
    material: str
    area: float           # m²
    name: str = ""


@dataclass
class Acoustics:
    surface_materials: dict[str, str] = field(default_factory=dict)
    treatments: list[Treatment] = field(default_factory=list)

    def material_for(self, key: str) -> str:
        m = self.surface_materials.get(key)
        return m if m in MATERIALS else DEFAULT_MATERIAL.get(key, FALLBACK_MATERIAL)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Acoustics":
        return Acoustics(surface_materials=dict(d.get("surface_materials", {})),
                         treatments=[Treatment(**t) for t in d.get("treatments", [])])


@dataclass
class ReverbResult:
    bands: tuple[int, ...]
    sabine: list[float]
    eyring: list[float]
    absorption: list[float]       # equivalent absorption area A (m² sabin), without air
    mean_alpha: list[float]
    volume: float
    area: float
    warnings: list[str]

    def schroeder(self, band: int = 500) -> float:
        """Schroeder frequency: below it the room modes dominate."""
        t = self.eyring[self.bands.index(band)]
        return 2000 * math.sqrt(t / self.volume)


def band_alphas(faces, ac: Acoustics) -> dict[int, dict[str, float]]:
    """Mean absorption per surface and octave band, with treatments spread over their surface."""
    out: dict[int, dict[str, float]] = {b: {} for b in BANDS}
    for f in faces:
        treats = [t for t in ac.treatments if t.surface == f.key and t.material in MATERIALS]
        total = sum(t.area for t in treats)
        k = min(1.0, f.area / total) if total > 0 else 0.0
        base = MATERIALS[ac.material_for(f.key)]
        for i, b in enumerate(BANDS):
            a = (f.area - total * k) * base[i] + sum(t.area * k * MATERIALS[t.material][i] for t in treats)
            out[b][f.key] = a / f.area
    return out


def reverb(faces, volume: float, ac: Acoustics) -> ReverbResult:
    """faces: list of objects with .key, .name and .area (from geometry.Polyhedron)."""
    S = sum(f.area for f in faces)
    A = [0.0] * len(BANDS)
    warnings = []
    by_surface: dict[str, list[Treatment]] = {}
    for t in ac.treatments:
        by_surface.setdefault(t.surface, []).append(t)
    keys = {f.key for f in faces}
    for t in ac.treatments:
        if t.surface not in keys:
            warnings.append(f"The treatment {t.name or t.material!r} is on a surface that does not exist ({t.surface}).")
    for f in faces:
        treated = sum(t.area for t in by_surface.get(f.key, []))
        if treated > f.area + 1e-9:
            warnings.append(f"{f.name}: the treatments ({treated:.2f} m²) are larger than the surface ({f.area:.2f} m²).")
        rest = max(0.0, f.area - treated)
        base = MATERIALS[ac.material_for(f.key)]
        for b in range(len(BANDS)):
            A[b] += rest * base[b]
            for t in by_surface.get(f.key, []):
                A[b] += t.area * MATERIALS.get(t.material, base)[b]
    sab, eyr, alphas = [], [], []
    for b in range(len(BANDS)):
        air = 4 * AIR_M[b] * volume
        a_mean = min(A[b] / S, 0.999)
        alphas.append(a_mean)
        sab.append(0.161 * volume / (A[b] + air))
        eyr.append(0.161 * volume / (-S * math.log(1 - a_mean) + air))
    return ReverbResult(BANDS, sab, eyr, A, alphas, volume, S, warnings)
