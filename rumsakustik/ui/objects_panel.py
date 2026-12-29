"""The object list on the left (like the measurement list in REW): one card per object and
a property box for the selected object below the list."""

from __future__ import annotations

import copy

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout, QWidget,
)

from ..project import OBJECT_KINDS, RoomObject
from . import theme
from .common import card, combo, fields, icon, icon_button, label, section, spin

KIND_LABEL = {"listener": "Listener", "speaker": "Speaker", "subwoofer": "Subwoofer", "equipment": "Equipment"}


class ObjCard(QFrame):
    toggled = Signal(bool)

    def __init__(self, o: RoomObject, outside: bool):
        super().__init__()
        self.setObjectName("ObjCard")
        self.setProperty("selected", False)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 10, 0)
        h.setSpacing(10)
        bar = QFrame()
        bar.setFixedWidth(4)
        bar.setStyleSheet(f"background:{theme.kind_color(o.kind)}; border-top-left-radius:6px;"
                          f"border-bottom-left-radius:6px;")
        h.addWidget(bar)
        ic = QLabel()
        ic.setPixmap(icon(o.kind, theme.kind_color(o.kind)).pixmap(QSize(22, 22)))
        h.addWidget(ic)
        v = QVBoxLayout()
        v.setContentsMargins(0, 7, 0, 7)
        v.setSpacing(1)
        self.name = label(o.name or "(unnamed)", "CardName")
        self.meta = label("", "Mono")
        v.addWidget(self.name)
        v.addWidget(self.meta)
        h.addLayout(v, 1)
        self.check = QCheckBox()
        self.check.setChecked(o.active)
        self.check.setToolTip("Include in the calculation" if o.kind != "equipment" else "Show in 3D")
        self.check.toggled.connect(self.toggled)
        h.addWidget(self.check)
        self.update_from(o, outside)

    def update_from(self, o: RoomObject, outside: bool):
        self.name.setText(o.name or "(unnamed)")
        pos = f"{o.x:.2f}  {o.y:.2f}  {o.z:.2f} m"
        extra = ""
        if o.kind in ("speaker", "subwoofer"):
            parts = []
            if abs(o.gain_db) > 1e-9:
                parts.append(f"{o.gain_db:+.1f} dB")
            if o.delay_ms > 1e-9:
                parts.append(f"{o.delay_ms:.2f} ms")
            if o.invert:
                parts.append("inv")
            extra = ("  ·  " + "  ".join(parts)) if parts else ""
        self.meta.setText(pos + extra)
        self.meta.setStyleSheet(f"color:{theme.T.danger};" if outside else "")
        self.setToolTip("Outside the room" if outside else (f"From equipment: {o.catalog}" if o.catalog else ""))

    def set_selected(self, on: bool):
        self.setProperty("selected", on)
        self.style().unpolish(self)
        self.style().polish(self)


class ObjectsPanel(QWidget):
    changed = Signal()             # objects changed (position, active, level …)
    selection_changed = Signal(int)

    def __init__(self, get_project, is_inside):
        super().__init__()
        self.get_project = get_project
        self.is_inside = is_inside
        self.loading = False
        self.cards: list[ObjCard] = []

        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 10)
        v.setSpacing(8)

        tools = QWidget()
        th = QHBoxLayout(tools)
        th.setContentsMargins(0, 0, 0, 0)
        th.setSpacing(0)
        for kind, tip in (("listener", "Add a listener"), ("speaker", "Add a speaker"),
                          ("subwoofer", "Add a subwoofer")):
            th.addWidget(icon_button(kind, tip, lambda _=False, k=kind: self.add(k)))
        th.addSpacing(6)
        th.addWidget(icon_button("duplicate", "Duplicate the selected object", self.duplicate))
        th.addWidget(icon_button("up", "Move up", lambda: self.move(-1)))
        th.addWidget(icon_button("down", "Move down", lambda: self.move(1)))
        th.addWidget(icon_button("remove", "Remove the selected object", self.remove))
        self.count = label("", "Mono")
        v.addWidget(section("Objects", self.count))
        v.addWidget(tools)

        self.list = QListWidget()
        self.list.setObjectName("Cards")
        self.list.setSpacing(0)
        self.list.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.list.currentRowChanged.connect(self._row_changed)
        v.addWidget(self.list, 3)

        # ---- properties of the selected object
        self.name = QLineEdit()
        self.kind = combo([(k, KIND_LABEL[k]) for k in OBJECT_KINDS], "listener")
        self.x, self.y, self.z = (spin(0, -1, 40, suffix=" m") for _ in range(3))
        self.gain = spin(0, -30, 20, 0.5, 1, " dB")
        self.delay = spin(0, 0, 50, 0.1, 2, " ms")
        self.invert = QCheckBox("Inverted polarity")
        self.active = QCheckBox("Include in the calculation")
        self.source = label("", "Hint", wrap=True)
        name_row = fields([("Name", self.name), ("Type", self.kind)], 2)
        name_row.setColumnStretch(0, 3)
        name_row.setColumnStretch(1, 2)
        self.audio_box = QWidget()
        ab = QVBoxLayout(self.audio_box)
        ab.setContentsMargins(0, 0, 0, 0)
        ab.addLayout(fields([("Level", self.gain), ("Delay", self.delay)], 2))
        ab.addWidget(self.invert)
        self.editor = card(section("Properties"), name_row,
                           fields([("x  from screen", self.x), ("y  from left", self.y), ("z  height", self.z)]),
                           self.audio_box, self.active, self.source)
        v.addWidget(self.editor, 0)
        self.warn = label("", "Warn", wrap=True)
        v.addWidget(self.warn)

        self.name.textEdited.connect(self._edited)
        self.kind.currentIndexChanged.connect(self._edited)
        for w in (self.x, self.y, self.z, self.gain, self.delay):
            w.valueChanged.connect(self._edited)
        self.invert.toggled.connect(self._edited)
        self.active.toggled.connect(self._edited)

    # ---------------------------------------------------------------- data

    @property
    def objects(self) -> list[RoomObject]:
        return self.get_project().objects

    def current(self) -> int:
        return self.list.currentRow()

    def rebuild(self, keep: int | None = None):
        keep = self.current() if keep is None else keep
        self.loading = True
        self.list.clear()
        self.cards = []
        for i, o in enumerate(self.objects):
            c = ObjCard(o, not self.is_inside(o))
            c.toggled.connect(lambda on, i=i: self._card_toggled(i, on))
            it = QListWidgetItem()
            it.setSizeHint(QSize(10, c.sizeHint().height() + 6))
            self.list.addItem(it)
            self.list.setItemWidget(it, c)
            self.cards.append(c)
        self.loading = False
        n = len(self.objects)
        self.count.setText(f"{n}")
        self.list.setCurrentRow(min(max(keep, 0), n - 1) if n else -1)
        if not n:
            self._load_editor(None)
        self.refresh_warnings()

    def refresh_cards(self):
        for c, o in zip(self.cards, self.objects):
            c.update_from(o, not self.is_inside(o))
        self.refresh_warnings()

    def refresh_warnings(self):
        bad = [o.name for o in self.objects if not self.is_inside(o)]
        self.warn.setText(("Outside the room: " + ", ".join(bad)) if bad else "")

    def _row_changed(self, row: int):
        for i, c in enumerate(self.cards):
            c.set_selected(i == row)
        if self.loading:
            return
        self._load_editor(self.objects[row] if 0 <= row < len(self.objects) else None)
        self.selection_changed.emit(row)

    def _load_editor(self, o: RoomObject | None):
        self.loading = True
        self.editor.setEnabled(o is not None)
        if o is not None:
            self.name.setText(o.name)
            self.kind.setCurrentIndex(max(self.kind.findData(o.kind), 0))
            self.x.setValue(o.x)
            self.y.setValue(o.y)
            self.z.setValue(o.z)
            self.gain.setValue(o.gain_db)
            self.delay.setValue(o.delay_ms)
            self.invert.setChecked(o.invert)
            self.active.setChecked(o.active)
            self.audio_box.setVisible(o.kind in ("speaker", "subwoofer"))
            self.active.setText({"listener": "Show in the bass response", "equipment": "Show in 3D"}.get(
                o.kind, "Include in the calculation"))
            self.source.setText(f"From equipment: {o.catalog}" if o.catalog else "")
            self.source.setVisible(bool(o.catalog))
        self.loading = False

    def _edited(self, *_):
        if self.loading:
            return
        row = self.current()
        if not 0 <= row < len(self.objects):
            return
        o = self.objects[row]
        kind_before = o.kind
        o.name = self.name.text()
        o.kind = self.kind.currentData()
        o.x, o.y, o.z = self.x.value(), self.y.value(), self.z.value()
        o.gain_db, o.delay_ms, o.invert = self.gain.value(), self.delay.value(), self.invert.isChecked()
        o.active = self.active.isChecked()
        if o.kind != kind_before:
            self.rebuild(row)
            self._load_editor(o)
        else:
            self.cards[row].update_from(o, not self.is_inside(o))
            self.cards[row].check.blockSignals(True)
            self.cards[row].check.setChecked(o.active)
            self.cards[row].check.blockSignals(False)
            self.refresh_warnings()
        self.changed.emit()

    def _card_toggled(self, i: int, on: bool):
        if self.loading:
            return
        self.objects[i].active = on
        if i == self.current():
            self.loading = True
            self.active.setChecked(on)
            self.loading = False
        self.changed.emit()

    # ---------------------------------------------------------------- actions

    def add(self, kind: str, name: str | None = None, catalog_name: str = ""):
        r = self.get_project().room
        n = sum(o.kind == kind for o in self.objects) + 1
        defaults = {"listener": (r.L * 0.62, r.W / 2, 1.1), "speaker": (0.4, r.W / 2, 1.0),
                    "subwoofer": (0.35, 0.35, 0.3), "equipment": (r.L / 2, r.W / 2, 0.5)}
        x, y, z = defaults[kind]
        self.objects.append(RoomObject(name or f"{KIND_LABEL[kind]} {n}", kind, round(x, 2), round(y, 2),
                                       round(z, 2), active=True, catalog=catalog_name))
        self.rebuild(len(self.objects) - 1)
        self.changed.emit()

    def duplicate(self):
        row = self.current()
        if 0 <= row < len(self.objects):
            o = copy.deepcopy(self.objects[row])
            o.name = f"{o.name} (copy)"
            o.catalog = ""
            o.y = round(o.y + 0.3, 2)
            self.objects.insert(row + 1, o)
            self.rebuild(row + 1)
            self.changed.emit()

    def remove(self):
        row = self.current()
        if 0 <= row < len(self.objects):
            del self.objects[row]
            self.rebuild(min(row, len(self.objects) - 1))
            self.changed.emit()

    def move(self, d: int):
        row = self.current()
        j = row + d
        if 0 <= row < len(self.objects) and 0 <= j < len(self.objects):
            self.objects[row], self.objects[j] = self.objects[j], self.objects[row]
            self.rebuild(j)
            self.changed.emit()
