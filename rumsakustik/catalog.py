"""Reads your equipment from a Markdown file.

Every "### Heading" under the section "## My system" (or "## Min anläggning") becomes
an entry, and the bullet list below it becomes its details. Headings of the form
"Type: Model" are split into type and model. English and Swedish type words both work.

The Claude skill "hembio" uses this layout, so its SKILL.md is found automatically.
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

SECTIONS = ("my system", "equipment", "min anläggning")

# The order matters: the first match wins.
KIND_RULES = [
    ("subwoofer", ("subwoofer", "sub ", "subbas", "bas-")),
    ("speaker", ("speaker", "högtalare", "front", "center", "centre", "surround", "atmos", "height", "höjd",
                 "presence")),
    ("projector", ("projector", "projektor")),
    ("screen", ("screen", "display", "duk", "skärm")),
    ("power amp", ("power amp", "slutsteg")),
    ("receiver", ("receiver", "amplifier", "processor", "preamp", "förstärkare")),
    ("source", ("source", "player", "källa", "spelare", "playstation", "zidoo", "apple tv")),
]

SOUND_SOURCES = {"speaker", "subwoofer"}
NOISE_HINTS = ("fan", "fläkt")
NOT_GIVEN = re.compile(r"^\(?(not specified|ej angivet)", re.I)


@dataclass
class Equipment:
    name: str                       # the whole heading
    kind: str                       # e.g. "projector", "speaker", "other"
    model: str
    details: list[str] = field(default_factory=list)

    @property
    def is_sound_source(self) -> bool:
        return self.kind in SOUND_SOURCES

    @property
    def has_fan(self) -> bool:
        text = " ".join(self.details).lower()
        return any(re.search(rf"\b{h}", text) for h in NOISE_HINTS)


@dataclass
class Catalog:
    path: Path
    equipment: list[Equipment]
    missing: list[str]              # what the file says is missing, e.g. "Not specified yet: room"


def candidate_paths() -> list[Path]:
    """Places where the hembio skill may be, newest first."""
    home = Path.home()
    patterns = [
        str(home / ".claude/skills/hembio/SKILL.md"),
        str(home / ".claude/plugins/**/skills/hembio/SKILL.md"),
        str(home / ".config/Claude/**/skills/hembio/SKILL.md"),
    ]
    found: dict[str, Path] = {}
    for pat in patterns:
        for p in glob.glob(pat, recursive=True):
            found.setdefault(os.path.realpath(p), Path(p))
    return sorted(found.values(), key=lambda p: p.stat().st_mtime, reverse=True)


def find_file(preferred: str | None = None) -> Path | None:
    for p in (preferred, os.environ.get("RUMSAKUSTIK_EQUIPMENT")):
        if p and Path(p).is_file():
            return Path(p)
    c = candidate_paths()
    return c[0] if c else None


def classify(heading: str) -> str:
    h = heading.lower() + " "
    for kind, words in KIND_RULES:
        if any(w in h for w in words):
            return kind
    return "other"


def parse(text: str, path: Path | str = "") -> Catalog:
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines)
                  if l.startswith("## ") and l[3:].strip().lower().startswith(SECTIONS)), None)
    equipment: list[Equipment] = []
    missing: list[str] = []
    if start is None:
        return Catalog(Path(path), equipment, missing)
    cur: Equipment | None = None
    for line in lines[start + 1:]:
        if line.startswith("## "):
            break
        if line.startswith("### "):
            heading = line[4:].strip()
            kind_word, colon, model = heading.partition(":")
            cur = Equipment(name=heading, kind=classify(kind_word if colon else heading),
                            model=model.strip() or heading)
            equipment.append(cur)
            continue
        s = line.strip()
        if cur is None or not s:
            continue
        m = re.match(r"^[-*]\s+(.*)", s)
        item = _clean(m.group(1) if m else s)
        if NOT_GIVEN.match(item):
            missing.append(item.strip("()"))
            continue
        cur.details.append(item)
    # Headings that only held "not specified" are not equipment.
    return Catalog(Path(path), [e for e in equipment if e.details], missing)


def load(path: Path | str) -> Catalog:
    p = Path(path)
    return parse(p.read_text(encoding="utf-8"), p)


def _clean(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"`(.+?)`", r"\1", s)
    return s.strip()
