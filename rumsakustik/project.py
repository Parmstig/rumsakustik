"""The project model and its storage in SQLite.

The database is $XDG_DATA_HOME/rumsakustik/rumsakustik.db
(normally ~/.local/share/rumsakustik/rumsakustik.db).
"""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

from .geometry import Room
from .measurements import Measurement
from .reverb import Acoustics

SCHEMA_VERSION = 1

OBJECT_KINDS = ("listener", "speaker", "subwoofer", "equipment")


@dataclass
class RoomObject:
    name: str
    kind: str                       # one of OBJECT_KINDS
    x: float
    y: float
    z: float
    active: bool = True             # sources: part of the response; listeners: shown in the graph
    gain_db: float = 0.0
    delay_ms: float = 0.0
    invert: bool = False
    catalog: str = ""                # heading in the equipment file, if the object came from there

    @property
    def pos(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


@dataclass
class Project:
    name: str = "My room"
    room: Room = field(default_factory=Room)
    acoustics: Acoustics = field(default_factory=Acoustics)
    objects: list[RoomObject] = field(default_factory=list)
    bass_rt60: float | None = None  # None = use the calculated value in the 125 Hz band
    mode_fmax: float = 200.0
    quality: str = "normal"
    measurements: list[Measurement] = field(default_factory=list)
    meas_view: dict = field(default_factory=lambda: {"smoothing": 12, "overlay": True, "match": True})
    id: int | None = None

    def to_json(self) -> str:
        return json.dumps({
            "version": SCHEMA_VERSION,
            "name": self.name,
            "room": self.room.to_dict(),
            "acoustics": self.acoustics.to_dict(),
            "objects": [asdict(o) for o in self.objects],
            "bass_rt60": self.bass_rt60,
            "mode_fmax": self.mode_fmax,
            "quality": self.quality,
            "measurements": [m.to_dict() for m in self.measurements],
            "meas_view": self.meas_view,
        }, ensure_ascii=False, indent=1)

    @staticmethod
    def from_json(text: str, pid: int | None = None) -> "Project":
        d = json.loads(text)
        return Project(
            name=d.get("name", "Untitled"),
            room=Room.from_dict(d["room"]),
            acoustics=Acoustics.from_dict(d.get("acoustics", {})),
            objects=[RoomObject(**o) for o in d.get("objects", [])],
            bass_rt60=d.get("bass_rt60"),
            mode_fmax=d.get("mode_fmax", 200.0),
            quality=d.get("quality", "normal"),
            measurements=[Measurement.from_dict(m) for m in d.get("measurements", [])],
            meas_view={"smoothing": 12, "overlay": True, "match": True, **d.get("meas_view", {})},
            id=pid,
        )


def example_project() -> Project:
    room = Room(L=6.2, W=4.4, H=2.5)
    return Project(name="My room", room=room, objects=[
        RoomObject("Main seat", "listener", 3.8, 2.2, 1.1),
        RoomObject("Front left", "speaker", 0.5, 0.9, 1.0),
        RoomObject("Front right", "speaker", 0.5, 3.5, 1.0),
        RoomObject("Sub 1", "subwoofer", 0.35, 0.35, 0.3),
        RoomObject("Sub 2", "subwoofer", 0.35, 4.05, 0.3),
    ])


def default_db_path() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return base / "rumsakustik" / "rumsakustik.db"


class Store:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS projects (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                data TEXT NOT NULL,
                created TEXT NOT NULL,
                updated TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
        """)
        self.db.commit()

    def save(self, p: Project) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        if p.id is None:
            cur = self.db.execute("INSERT INTO projects (name, data, created, updated) VALUES (?,?,?,?)",
                                  (p.name, p.to_json(), now, now))
            p.id = cur.lastrowid
        else:
            self.db.execute("UPDATE projects SET name=?, data=?, updated=? WHERE id=?",
                            (p.name, p.to_json(), now, p.id))
        self.db.commit()
        return p.id

    def load(self, pid: int) -> Project:
        row = self.db.execute("SELECT data FROM projects WHERE id=?", (pid,)).fetchone()
        if row is None:
            raise KeyError(pid)
        return Project.from_json(row[0], pid)

    def list(self) -> list[tuple[int, str, str]]:
        return self.db.execute("SELECT id, name, updated FROM projects ORDER BY updated DESC").fetchall()

    def delete(self, pid: int) -> None:
        self.db.execute("DELETE FROM projects WHERE id=?", (pid,))
        self.db.commit()

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        row = self.db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def set_setting(self, key: str, value: str) -> None:
        self.db.execute("INSERT INTO settings (key, value) VALUES (?,?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))
        self.db.commit()
