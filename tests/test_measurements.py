"""Import of REW and ARC measurements, smoothing, averaging and RT60 from impulse responses."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from rumsakustik.measurements import (
    Measurement, average, import_file, read_text, rt60_from_ir, smooth,
)
from rumsakustik.project import Project

# Optional folder with real REW files (not in the repository)
DATA = Path(os.environ.get("RUMSAKUSTIK_TEST_DATA", "/nonexistent"))

REW_TEXT = """* Measurement data measured by REW V5.31.3
* Source: Umik-1
* Dated: 2025-aug-09 19:54:24
* Measurement: Front sub
* Smoothing: None
*
* Freq(Hz) SPL(dB) Phase(degrees)
20.0 70.0 10.0
40.0 75.0 20.0
80.0 72.5 30.0
160.0 68.0 40.0
"""


def test_rew_text():
    m = read_text(REW_TEXT, "file")
    assert m.name == "Front sub" and m.source == "REW"
    assert list(m.freqs) == [20, 40, 80, 160]
    assert m.phase is not None and m.phase[-1] == 40


def test_csv_with_decimal_comma():
    m = read_text("Frequency;dB\n20,5;70,25\n40;71\n80;72\n", "csv")
    assert m.freqs[0] == pytest.approx(20.5) and m.spl[0] == pytest.approx(70.25)
    assert m.phase is None


def test_text_without_data_fails():
    with pytest.raises(ValueError):
        read_text("only text\nno numbers\n", "x")


def _arc_curve(f, db):
    return {"m_Text": "Res", "m_cvData": {"RealVect": list(db), "ImagVect": [0.0] * len(f), "format": 2},
            "m_ivIndex": {"domain": 0, "values": list(f)}}


def test_arc_file(tmp_path):
    f = 5 * 2 ** (np.arange(200) / 100)
    doc = {
        "info": {"model_name": "Example AVR"},
        "measurement_metadata": {"measurement_date": 1752256132412},
        "speaker_mapping": {"profile_names": [{"key": "Profile 1", "value": "MLP"}]},
        "delays_ms": [{"key": "Profile 1", "value": [{"key": "Subwoofer 1", "value": -3.2}]}],
        "levels": [{"key": "Profile 1", "value": {"speaker_level": [
            {"key": "Subwoofer 1", "value": {"db_offset": 2.5, "db_spl": 72.3}}]}}],
        "measurements": [{"key": "Profile 1", "value": [{"key": "Subwoofer 1", "value": [
            {"key": "Position 1", "value": _arc_curve(f, np.full(200, 70.0))},
            {"key": "Position 2", "value": _arc_curve(f, np.full(200, 80.0))},
        ]}]}],
    }
    p = tmp_path / "test.arc3"
    p.write_text(json.dumps(doc))
    r = import_file(p)
    assert r.kind == "ARC"
    items = r.groups[0].items
    assert [m.name for m, _ in items] == ["Subwoofer 1 · average 2 pos", "Subwoofer 1 · pos 1", "Subwoofer 1 · pos 2"]
    avg, pre = items[0]
    assert pre and avg.spl[0] == pytest.approx(10 * np.log10((1e7 + 1e8) / 2))
    assert avg.meta["arc_delay_ms"] == -3.2 and avg.meta["arc_level_db"] == 2.5
    assert r.groups[0].title == "Profile MLP"


def test_smoothing_and_average():
    f = np.geomspace(10, 1000, 400)
    flat = Measurement("a", "Text", f, np.full_like(f, 75.0))
    _, y = smooth(f, flat.spl, 3)
    assert np.allclose(y, 75.0)
    b = Measurement("b", "Text", f, np.full_like(f, 75.0))
    avg = average([flat, b])
    assert np.allclose(avg.spl, 75.0, atol=1e-6)
    with pytest.raises(ValueError):
        average([flat])


def test_rt60_from_synthetic_decay():
    fs, T = 8000, 0.5
    t = np.arange(int(fs * 1.6)) / fs
    rng = np.random.default_rng(1)
    ir = rng.standard_normal(len(t)) * 10 ** (-3 * t / T) + rng.standard_normal(len(t)) * 1e-4
    d = rt60_from_ir(ir, fs, bands=(125, 250, 500, 1000))
    assert np.all(np.isfinite(d.t20))
    assert np.allclose(d.t20, T, rtol=0.12)


def test_measurements_saved_in_project():
    f = np.geomspace(20, 200, 50)
    m = Measurement("x", "REW", f, 70 + np.sin(f), ir=np.arange(100.0), ir_fs=48000, valid=(20, 200), color=3)
    p = Project(measurements=[m])
    q = Project.from_json(p.to_json())
    n = q.measurements[0]
    assert n.name == "x" and n.color == 3 and n.valid == (20, 200) and n.has_ir
    assert np.allclose(n.spl, m.spl, atol=1e-4) and np.allclose(n.freqs, f, rtol=1e-6)
    assert q.meas_view["smoothing"] == 12


@pytest.mark.skipif(not (DATA / "rew/subs2025.mdat").exists(), reason="real REW file not available")
def test_real_rew_mdat():
    r = import_file(DATA / "rew/subs2025.mdat")
    ms = [m for g in r.groups for m, _ in g.items]
    assert len(ms) == 8 and all(m.has_ir for m in ms)
    d = rt60_from_ir(ms[0].ir, ms[0].ir_fs, ms[0].valid)
    assert 0.1 < d.t20[0] < 1.0


@pytest.mark.skipif(not (DATA / "rew/RearLeft.txt").exists(), reason="real REW files not available")
def test_rew_text_matches_mdat():
    a = import_file(DATA / "rew/RearLeft.txt").groups[0].items[0][0]
    b = next(m for m, _ in import_file(DATA / "rew/miniDSP/miniDSP.mdat").groups[0].items if m.name == "RL")
    assert np.allclose(a.freqs, b.freqs, atol=1e-4) and np.allclose(a.spl, b.spl, atol=1e-2)
