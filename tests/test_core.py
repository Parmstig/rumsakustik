import math

import numpy as np
import pytest

from rumsakustik import catalog
from rumsakustik.geometry import Room, Slope
from rumsakustik.modes import Source, analytic_modes, modal_response, numeric_modes
from rumsakustik.project import Project, RoomObject, Store
from rumsakustik.reverb import Acoustics, Treatment, reverb


def test_box_geometry():
    p = Room(6, 4.5, 2.5).polyhedron()
    assert p.volume == pytest.approx(67.5)
    assert p.surface_area == pytest.approx(2 * (6 * 4.5 + 6 * 2.5 + 4.5 * 2.5))
    assert len(p.faces) == 6


def test_knee_wall_slope_removes_prism():
    r = Room(6, 4.5, 2.5, [Slope("back", 1.2, 1.0)])
    p = r.polyhedron()
    assert p.volume == pytest.approx(67.5 - 0.5 * 1.0 * 1.3 * 4.5)
    areas = {f.key: f.area for f in p.faces}
    assert areas["back"] == pytest.approx(1.2 * 4.5)
    assert areas["ceiling"] == pytest.approx(5.0 * 4.5)
    assert areas["slope1"] == pytest.approx(math.hypot(1.0, 1.3) * 4.5)
    assert r.slopes[0].angle_from_vertical(2.5) == pytest.approx(math.degrees(math.atan(1 / 1.3)))
    assert not r.contains(np.array([[5.95, 2, 2.45]]))[0]
    assert r.contains(np.array([[4.9, 2, 2.45]]))[0]


@pytest.mark.parametrize("wall", ["front", "back", "left", "right"])
def test_fully_tilted_wall_drops_original_face(wall):
    r = Room(6, 4.5, 2.5, [Slope(wall, 0.0, 0.5)])
    p = r.polyhedron()
    keys = {f.key for f in p.faces}
    assert wall not in keys and "slope1" in keys
    depth = 4.5 if wall in ("front", "back") else 6.0
    assert p.volume == pytest.approx(67.5 - 0.5 * 0.5 * 2.5 * depth)


def test_invalid_slope_reported():
    assert Room(6, 4.5, 2.5, [Slope("back", 3.0, 1.0)]).validate()
    assert Room(6, 4.5, 2.5, [Slope("back", 1.0, 7.0)]).validate()


def test_numeric_modes_match_analytic_for_box():
    r = Room(5, 4, 2.4)
    a = analytic_modes(r, 150)
    n = numeric_modes(r, 150, "coarse")
    m = min(len(a.freqs), len(n.freqs)) - 2  # the highest modes may fall on either side of the limit
    assert np.allclose(n.freqs[1:m], a.freqs[1:m], rtol=0.02)
    assert a.freqs[1] == pytest.approx(343 / 10)


def test_slope_lowers_nothing_below_zero_and_shifts_modes():
    box = analytic_modes(Room(6, 4.5, 2.5), 120)
    sl = numeric_modes(Room(6, 4.5, 2.5, [Slope("back", 0.0, 1.5)]), 120, "coarse")
    assert sl.freqs[0] == 0 and np.all(np.diff(sl.freqs) >= 0)
    # first length mode: the room is shorter on average, so it ends up higher than in the box
    assert sl.freqs[1] > box.freqs[1]


def test_two_subs_cancel_width_mode():
    r = Room(6, 4.5, 2.5)
    ms = analytic_modes(r, 120)
    f = np.array([343 / (2 * 4.5)])  # (0,1,0)
    rcv = (3.0, 0.5, 1.1)
    one = modal_response(ms, [Source((0.3, 0.3, 0.3))], rcv, f, 0.4)
    two = modal_response(ms, [Source((0.3, 0.3, 0.3)), Source((0.3, 4.2, 0.3))], rcv, f, 0.4)
    assert two[0] < one[0]  # opposite subwoofers cancel the width mode


def test_reverb_and_treatment():
    p = Room(6, 4.5, 2.5).polyhedron()
    base = reverb(p.faces, p.volume, Acoustics())
    treated = reverb(p.faces, p.volume, Acoustics(treatments=[Treatment("back", "Absorber 100 mm mineral wool", 6.0)]))
    assert all(t < b for t, b in zip(treated.eyring, base.eyring))
    over = reverb(p.faces, p.volume, Acoustics(treatments=[Treatment("back", "Absorber 100 mm mineral wool", 99)]))
    assert over.warnings
    assert 50 < base.schroeder() < 600


def test_project_roundtrip(tmp_path):
    s = Store(tmp_path / "t.db")
    p = Project(name="Test", room=Room(5, 4, 2.4, [Slope("left", 1.0, 0.8)]),
                objects=[RoomObject("L", "listener", 3, 2, 1.1)])
    pid = s.save(p)
    q = s.load(pid)
    assert q.room.slopes[0].wall == "left" and q.objects[0].name == "L"
    s.set_setting("a", "1")
    assert s.get_setting("a") == "1"
    assert s.list()[0][1] == "Test"


SYSTEM = """# X
## My system
Text.
### Projector: Example P1
- Native 4K
### Power amp: Example A2
- Fan cooled: mind the noise
### Front speakers: Example S3
- 2 pcs, horn
### Subwoofer: Example W4
- 13 inch
### Other equipment
(Not specified yet: room, screen.)
## Goals
### Not equipment
- x
"""

SWEDISH = """## Min anläggning
### Projektor: Exempel P1
- 4K
### Slutsteg: Exempel A2
- Fläktkylda
### Fronthögtalare: Exempel S3
- 2 st
"""


def test_equipment_file():
    d = catalog.parse(SYSTEM)
    kinds = {e.model: e.kind for e in d.equipment}
    assert kinds == {"Example P1": "projector", "Example A2": "power amp", "Example S3": "speaker",
                     "Example W4": "subwoofer"}
    assert d.missing == ["Not specified yet: room, screen."]
    assert [e.model for e in d.equipment if e.has_fan] == ["Example A2"]


def test_swedish_equipment_file():
    d = catalog.parse(SWEDISH)
    assert [e.kind for e in d.equipment] == ["projector", "power amp", "speaker"]
    assert d.equipment[1].has_fan
