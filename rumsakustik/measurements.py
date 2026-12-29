"""Measurements: import from REW and Anthem ARC Genesis, smoothing, averaging and RT60 from impulse responses.

Formats:
  *.mdat   REW's own measurement files (serialised Java). Frequency response, phase and impulse response.
  *.txt    REW "Export → Measurement as text" and other text files with frequency, dB and optional phase
  *.frd    same as text
  *.csv    same as text, with comma or semicolon
  *.arc3   ARC Genesis project file (JSON). One curve per profile, speaker and microphone position.
  *.zip    zipped .mdat or text files
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import uuid
import zipfile
import zlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

IMPORT_FILTER = ("Measurements (*.mdat *.arc3 *.txt *.frd *.csv *.zip);;REW (*.mdat *.txt);;"
                 "ARC Genesis (*.arc3);;All files (*)")

# Octave bands for measured RT60. 63 Hz is included because the bass is what matters most.
RT_BANDS = (63, 125, 250, 500, 1000, 2000, 4000)


# ===================================================================== data model

@dataclass
class Measurement:
    name: str
    source: str                         # "REW", "ARC" or "Text"
    freqs: np.ndarray                   # Hz, ascending
    spl: np.ndarray                     # dB
    phase: np.ndarray | None = None     # degrees
    ir: np.ndarray | None = None        # impulse response, optional
    ir_fs: float = 0.0                  # sample rate of ir
    valid: tuple[float, float] | None = None  # frequency range covered by the sweep
    meta: dict = field(default_factory=dict)
    visible: bool = True
    color: int = 0                      # index into the colour palette
    listener: str = ""                  # name of the listening position where the microphone stood
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])

    @property
    def has_ir(self) -> bool:
        return self.ir is not None and self.ir_fs > 0 and len(self.ir) > 64

    def describe(self) -> str:
        f0, f1 = self.freqs[0], self.freqs[-1]
        parts = [self.source, f"{_hz(f0)}–{_hz(f1)}", f"{len(self.freqs)} points"]
        if self.has_ir:
            parts.append("impulse response")
        return " · ".join(parts)

    def to_dict(self) -> dict:
        d = {"name": self.name, "source": self.source, "freqs": _pack(self.freqs), "spl": _pack(self.spl),
             "phase": _pack(self.phase), "ir": _pack(self.ir), "ir_fs": self.ir_fs,
             "valid": list(self.valid) if self.valid else None, "meta": self.meta, "visible": self.visible,
             "color": self.color, "listener": self.listener, "id": self.id}
        return d

    @staticmethod
    def from_dict(d: dict) -> "Measurement":
        return Measurement(
            name=d["name"], source=d.get("source", "Text"), freqs=_unpack(d["freqs"]), spl=_unpack(d["spl"]),
            phase=_unpack(d.get("phase")), ir=_unpack(d.get("ir")), ir_fs=d.get("ir_fs", 0.0),
            valid=tuple(d["valid"]) if d.get("valid") else None, meta=d.get("meta", {}),
            visible=d.get("visible", True), color=d.get("color", 0), listener=d.get("listener", ""),
            id=d.get("id") or uuid.uuid4().hex[:10])


def _hz(f: float) -> str:
    return f"{f / 1000:.1f} kHz" if f >= 1000 else f"{f:.0f} Hz"


def _pack(a: np.ndarray | None) -> str | None:
    if a is None:
        return None
    return base64.b64encode(zlib.compress(np.asarray(a, dtype="<f4").tobytes(), 6)).decode("ascii")


def _unpack(s: str | None) -> np.ndarray | None:
    if not s:
        return None
    return np.frombuffer(zlib.decompress(base64.b64decode(s)), dtype="<f4").astype(float)


@dataclass
class ImportGroup:
    """A group in the import dialog, for example an ARC profile or a REW file."""
    title: str
    items: list[tuple[Measurement, bool]]   # measurement and whether it is preselected


@dataclass
class ImportResult:
    path: Path
    kind: str
    groups: list[ImportGroup]
    info: str = ""

    @property
    def count(self) -> int:
        return sum(len(g.items) for g in self.groups)


# ===================================================================== import

def import_file(path: str | Path) -> ImportResult:
    path = Path(path)
    data = path.read_bytes()
    ext = path.suffix.lower()
    if ext == ".zip" or data[:4] == b"PK\x03\x04":
        return _import_zip(path, data)
    if ext == ".mdat" or data[:2] == b"\xac\xed":
        ms = read_mdat(data, path.stem)
        return ImportResult(path, "REW", [ImportGroup(path.name, [(m, True) for m in ms])],
                            f"{len(ms)} measurements from REW")
    if ext in (".arc3", ".arc", ".json") or data.lstrip()[:1] == b"{":
        return read_arc(data, path)
    m = read_text(data.decode("utf-8", errors="replace"), path.stem)
    return ImportResult(path, m.source, [ImportGroup(path.name, [(m, True)])], "Text file")


def _import_zip(path: Path, data: bytes) -> ImportResult:
    groups = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            if info.is_dir() or info.file_size > 200_000_000:
                continue
            name = Path(info.filename)
            ext = name.suffix.lower()
            raw = z.read(info)
            try:
                if ext == ".mdat":
                    ms = read_mdat(raw, name.stem)
                elif ext in (".txt", ".frd", ".csv"):
                    ms = [read_text(raw.decode("utf-8", errors="replace"), name.stem)]
                elif ext == ".arc3":
                    groups += read_arc(raw, name).groups
                    continue
                else:
                    continue
            except ValueError:
                continue
            groups.append(ImportGroup(name.name, [(m, True) for m in ms]))
    if not groups:
        raise ValueError("The zip file contains no readable measurements.")
    return ImportResult(path, "zip", groups, f"{sum(len(g.items) for g in groups)} measurements from the zip file")


# --------------------------------------------------------------------- text

_NUM = r"[-+]?(?:\d+[.,]?\d*|[.,]\d+)(?:[eE][-+]?\d+)?"


def read_text(text: str, name: str) -> Measurement:
    """REW export or other text file: frequency, dB and optional phase, one line per frequency."""
    meta: dict = {}
    rows = []
    title = name
    for line in text.splitlines():
        s = line.strip().strip("﻿")
        if not s:
            continue
        if s[0] in "*#;\"'/" or s[0].isalpha():
            body = s.lstrip("*#;/ ").strip('"')
            if ":" in body:
                k, _, v = body.partition(":")
                k, v = k.strip(), v.strip()
                if k == "Measurement" and v:
                    title = v
                elif k in ("Dated", "Source", "Note", "Smoothing", "Format") and v:
                    meta[k.lower()] = v
            if "REW" in body and "measured by" in body:
                meta["rew"] = body.split("by", 1)[1].strip()
            continue
        if ";" in s:
            parts = [p.replace(",", ".") for p in s.split(";")]
        elif "\t" in s or " " in s:
            parts = s.replace(",", ".").split() if s.count(",") and not s.count(".") else re.split(r"[\s,]+", s)
        else:
            parts = s.split(",")
        try:
            vals = [float(p) for p in parts if p != ""]
        except ValueError:
            continue
        if len(vals) >= 2:
            rows.append(vals[:3])
    if len(rows) < 3:
        raise ValueError("Found no lines with frequency and level in the file.")
    width = min(len(r) for r in rows)
    a = np.array([r[:width] for r in rows], dtype=float)
    a = a[np.isfinite(a).all(axis=1) & (a[:, 0] > 0)]
    a = a[np.argsort(a[:, 0], kind="stable")]
    a = a[np.concatenate([[True], np.diff(a[:, 0]) > 0])]
    if len(a) < 3:
        raise ValueError("Too few valid lines in the file.")
    if a[:, 1].max() < 20 and a[:, 1].min() > -40 and "rew" not in meta:
        meta["notice"] = "The levels look like a calibration file (dB deviation), not a measurement."
    return Measurement(name=title, source="REW" if "rew" in meta else "Text", freqs=a[:, 0], spl=a[:, 1],
                       phase=a[:, 2] if width >= 3 else None, meta=meta)


# --------------------------------------------------------------------- REW .mdat

def read_mdat(data: bytes, name: str = "") -> list[Measurement]:
    """REW's measurement file. It is a Java serialisation, parsed without REW or Java."""
    from javaobj.v2.core import JavaStreamParser
    from javaobj.v2.transformers import DefaultObjectTransformer

    try:
        contents = JavaStreamParser(io.BytesIO(data), [DefaultObjectTransformer()]).run()
    except Exception as e:
        raise ValueError(f"Could not read the REW file: {e}") from e
    if not contents or "REW" not in str(contents[0]):
        raise ValueError("The file is not a REW measurement file (.mdat).")
    out = []
    for obj in contents:
        cd = getattr(obj, "classdesc", None)
        if cd is None or not cd.name.endswith(".MeasData"):
            continue
        try:
            m = _meas_from_rew(obj)
        except (KeyError, TypeError, ValueError):
            continue
        if m is not None:
            out.append(m)
    if not out:
        raise ValueError("The REW file contains no readable frequency responses.")
    return out


def _fields(obj) -> dict:
    if obj is None or not hasattr(obj, "field_data"):
        return {}
    return {f.name: v for fs in obj.field_data.values() for f, v in fs.items()}


def _boxed(v, default=None):
    """Unpack java.lang.Double and similar to a number."""
    if v is None:
        return default
    if isinstance(v, (int, float)):
        return v
    return _fields(v).get("value", default)


def _arr(v) -> np.ndarray | None:
    if v is None:
        return None
    try:
        a = np.asarray(list(v), dtype=float)
    except (TypeError, ValueError):
        return None
    return a if a.size else None


def _meas_from_rew(obj) -> Measurement | None:
    f = _fields(obj)
    spl = _arr(f.get("splValues"))
    if spl is None:
        return None
    n = len(spl)
    start = float(f["startFreq"])
    if f.get("isLogSpaced"):
        step = float(f.get("logStep") or 0)
        if step <= 1:
            ppo = f.get("ppo") or 96
            step = 2 ** (1 / ppo)
        freqs = start * step ** np.arange(n)
    else:
        freqs = start + float(f["freqStep"]) * np.arange(n)
    phase = _arr(f.get("phaseValues"))
    if phase is not None and len(phase) != n:
        phase = None
    meta = {}
    notes = f.get("measNotes")
    if notes:
        meta["notes"] = str(notes)
    if f.get("sourceFileDate"):
        meta["date"] = datetime.fromtimestamp(f["sourceFileDate"] / 1000).isoformat(timespec="minutes")
    for k_src, k_dst in (("sourceFileFormat", "format"), ("sourceFileName", "source"), ("eqName", "eq")):
        if f.get(k_src):
            meta[k_dst] = str(f[k_src]).replace("\n", " ")
    if f.get("rewVersion") is not None:
        meta["rew"] = f"V{f['rewVersion']}.{f.get('rewSubVersion', '')}{f.get('versionSt') or ''}"
    room = [f.get("roomLength"), f.get("roomWidth"), f.get("roomHeight")]
    if all(isinstance(x, (int, float)) and x > 0 for x in room):
        meta["rew_room"] = [round(x, 2) for x in room]
    valid = None
    v0, v1 = f.get("validStartFreq"), f.get("validEndFreq")
    if isinstance(v0, (int, float)) and isinstance(v1, (int, float)) and v1 > v0 > 0:
        valid = (float(v0), float(v1))

    ir, fs = None, 0.0
    ird = _fields(f.get("irData"))
    sd = _fields(ird.get("ir"))
    data = _arr(sd.get("data"))
    if data is not None and sd.get("T"):
        fs = 1.0 / float(sd["T"])
        # Keep from just before the peak; what comes earlier is not needed and takes space.
        start = max(int(np.argmax(np.abs(data))) - int(0.02 * fs), 0)
        ir = data[start:].astype(np.float32)
        if ird.get("startFreq") and ird.get("endFreq"):
            valid = (float(ird["startFreq"]), float(ird["endFreq"]))
        peak = _boxed(ird.get("refPeakIndex"))
        if peak is not None:
            meta["ir_peak"] = float(peak)
        meta["ir_start"] = float(sd.get("startTime") or 0.0)

    name = str(f.get("shortDesc") or f.get("title") or "REW measurement")
    return Measurement(name=name, source="REW", freqs=freqs, spl=spl, phase=phase, ir=ir, ir_fs=fs,
                       valid=valid, meta=meta)


# --------------------------------------------------------------------- ARC Genesis .arc3

def _kv(lst) -> dict:
    """ARC stores dictionaries as lists of {"key": …, "value": …}."""
    if isinstance(lst, dict):
        return lst
    return {d["key"]: d["value"] for d in (lst or []) if isinstance(d, dict) and "key" in d}


def read_arc(data: bytes, path: Path) -> ImportResult:
    try:
        j = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"The file is not an ARC Genesis file: {e}") from e
    if "measurements" not in j:
        raise ValueError("The ARC file has no measurements.")
    names = _kv(j.get("speaker_mapping", {}).get("profile_names"))
    delays = {p: _kv(v) for p, v in _kv(j.get("delays_ms")).items()}
    levels = {p: _kv((v or {}).get("speaker_level")) for p, v in _kv(j.get("levels")).items()}
    md = j.get("measurement_metadata", {})
    date = ""
    if md.get("measurement_date"):
        date = datetime.fromtimestamp(md["measurement_date"] / 1000).isoformat(timespec="minutes")
    device = j.get("info", {}).get("model_name") or md.get("model_name") or "Anthem"

    groups = []
    for gi, (prof, speakers) in enumerate(_kv(j["measurements"]).items()):
        pname = names.get(prof, prof)
        items = []
        for spk, positions in _kv(speakers).items():
            curves = []
            for pos, val in _kv(positions).items():
                try:
                    f, spl, ph = _arc_curve(val)
                except (KeyError, TypeError, ValueError):
                    continue
                curves.append((pos, f, spl, ph))
            if not curves:
                continue
            meta = {"device": device, "profile": pname, "speaker": spk, "date": date}
            if spk in delays.get(prof, {}):
                meta["arc_delay_ms"] = round(float(delays[prof][spk]), 3)
            lv = levels.get(prof, {}).get(spk)
            if isinstance(lv, dict):
                meta["arc_level_db"] = round(float(lv.get("db_offset", 0.0)), 2)
                meta["arc_spl_db"] = round(float(lv.get("db_spl", 0.0)), 1)
            if len(curves) > 1 and all(len(c[1]) == len(curves[0][1]) for c in curves):
                f = curves[0][1]
                avg = 10 * np.log10(np.mean([10 ** (c[2] / 10) for c in curves], axis=0))
                m = Measurement(f"{spk} · average {len(curves)} pos", "ARC", f, avg,
                                meta={**meta, "position": f"average of {len(curves)}"}, valid=(15.0, 20000.0))
                items.append((m, gi == 0))
            for pos, f, spl, ph in curves:
                pos_s = pos.replace("Position", "pos")
                m = Measurement(f"{spk} · {pos_s}", "ARC", f, spl, ph, meta={**meta, "position": pos},
                                valid=(15.0, 20000.0))
                items.append((m, gi == 0 and len(curves) == 1))
        if items:
            groups.append(ImportGroup(f"Profile {pname}", items))
    if not groups:
        raise ValueError("Found no curves in the ARC file.")
    info = f"{device} · {len(groups)} profile{'s' if len(groups) > 1 else ''}" + (f" · measured {date[:10]}" if date else "")
    return ImportResult(path, "ARC", groups, info)


def _arc_curve(v: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    f = np.asarray(v["m_ivIndex"]["values"], dtype=float)
    cv = v["m_cvData"]
    re_, im = np.asarray(cv["RealVect"], dtype=float), np.asarray(cv["ImagVect"], dtype=float)
    if not (len(f) == len(re_) == len(im)) or len(f) < 3:
        raise ValueError("different lengths")
    if cv.get("format", 2) == 2:          # level in dB and phase in radians
        spl, ph = re_, np.degrees(im)
    else:                                  # complex number
        z = re_ + 1j * im
        spl, ph = 20 * np.log10(np.abs(z) + 1e-12), np.degrees(np.angle(z))
    return f, spl, ph


# ===================================================================== processing

def log_grid(f0: float, f1: float, ppo: int = 48) -> np.ndarray:
    n = max(int(math.log2(f1 / f0) * ppo) + 1, 2)
    return np.geomspace(f0, f1, n)


def smooth(f: np.ndarray, spl: np.ndarray, frac: float, out: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Smoothing over 1/frac octave (power average), as in REW. frac = 0 means no smoothing."""
    if out is None:
        out = log_grid(max(f[0], 1.0), f[-1], 96 if len(f) > 300 else 48)
        out = out[(out >= f[0]) & (out <= f[-1])]
    if not frac:
        return out, np.interp(np.log(out), np.log(f), spl)
    p = 10 ** (spl / 10)
    cs = np.concatenate([[0.0], np.cumsum(p)])
    half = 2 ** (1 / (2 * frac))
    lo = np.searchsorted(f, out / half, side="left")
    hi = np.searchsorted(f, out * half, side="right")
    cnt = hi - lo
    y = np.interp(np.log(out), np.log(f), spl)
    ok = cnt >= 2
    y[ok] = 10 * np.log10((cs[hi[ok]] - cs[lo[ok]]) / cnt[ok])
    return out, y


def average(ms: list[Measurement], name: str | None = None) -> Measurement:
    """Power average of several measurements on a common logarithmic grid."""
    if len(ms) < 2:
        raise ValueError("Select at least two measurements to average.")
    f0 = max(m.freqs[0] for m in ms)
    f1 = min(m.freqs[-1] for m in ms)
    if f1 <= f0 * 1.05:
        raise ValueError("The measurements have no common frequency range.")
    f = log_grid(max(f0, 1.0), f1, 96)
    p = np.mean([10 ** (np.interp(np.log(f), np.log(m.freqs), m.spl) / 10) for m in ms], axis=0)
    return Measurement(name or f"Average of {len(ms)}", "Average", f, 10 * np.log10(p),
                       meta={"parts": [m.name for m in ms]})


def band_level(m: Measurement, f0: float, f1: float) -> float | None:
    sel = (m.freqs >= f0) & (m.freqs <= f1)
    if sel.sum() < 2:
        return None
    return float(10 * np.log10(np.mean(10 ** (m.spl[sel] / 10))))


# ===================================================================== RT60 from impulse responses

@dataclass
class DecayResult:
    bands: tuple[int, ...]
    t20: np.ndarray            # s, nan where it was not possible
    edt: np.ndarray
    dyn_range: np.ndarray      # dB the Schroeder curve fell before the noise


def rt60_from_ir(ir: np.ndarray, fs: float, valid: tuple[float, float] | None = None,
                 bands=RT_BANDS) -> DecayResult:
    """T20 and EDT per octave band by Schroeder integration with noise correction (simplified Lundeby)."""
    from scipy.signal import butter, sosfiltfilt

    ir = np.asarray(ir, dtype=float)
    t20 = np.full(len(bands), np.nan)
    edt = np.full(len(bands), np.nan)
    dr = np.full(len(bands), np.nan)
    for i, fc in enumerate(bands):
        lo_f, hi_f = fc / math.sqrt(2), fc * math.sqrt(2)
        if hi_f >= fs * 0.45:
            continue
        if valid and (lo_f < valid[0] * 0.9 or hi_f > valid[1] * 1.1):
            continue
        sos = butter(3, [lo_f, hi_f], btype="bandpass", fs=fs, output="sos")
        y = sosfiltfilt(sos, ir)
        res = _decay(y ** 2, fs, fc)
        if res is not None:
            t20[i], edt[i], dr[i] = res
    return DecayResult(tuple(bands), t20, edt, dr)


def _decay(e: np.ndarray, fs: float, fc: float):
    peak = int(np.argmax(e))
    e = e[peak:]
    if len(e) < fs * 0.05:
        return None
    # Envelope in blocks of a few periods, to find the noise floor and where the decay ends.
    blk = max(int(fs * max(0.01, 3 / fc)), 1)
    nb = len(e) // blk
    if nb < 8:
        return None
    env = e[: nb * blk].reshape(nb, blk).mean(axis=1)
    env_db = 10 * np.log10(env / env.max() + 1e-30)
    noise = float(np.mean(env[-max(nb // 10, 2):]))
    noise_db = 10 * np.log10(noise / env.max() + 1e-30)
    above = np.nonzero(env_db > noise_db + 5)[0]
    if len(above) < 4:
        return None
    end = (above[-1] + 1) * blk
    sig = e[:end] - noise              # subtract the noise before integrating
    sig = np.clip(sig, 0, None)
    edc = np.cumsum(sig[::-1])[::-1]
    if edc[0] <= 0:
        return None
    edc_db = 10 * np.log10(edc / edc[0] + 1e-30)
    t = np.arange(len(edc_db)) / fs
    span = -float(edc_db[int(len(edc_db) * 0.95)])

    def fit(a, b):
        sel = (edc_db <= a) & (edc_db >= b)
        if sel.sum() < 8:
            return np.nan
        k = np.polyfit(t[sel], edc_db[sel], 1)[0]
        return -60 / k if k < 0 else np.nan

    t20 = fit(-5, -25) if span >= 27 else (fit(-5, -20) if span >= 22 else np.nan)
    edt_v = fit(0, -10) if span >= 12 else np.nan
    if not (0.03 < (t20 if np.isfinite(t20) else 1) < 10):
        t20 = np.nan
    return t20, edt_v, span
