"""Your equipment, read from a Markdown file."""

from __future__ import annotations

import os

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QHeaderView, QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from .. import catalog
from . import theme
from .common import card, icon, icon_button, label, section

KIND_ICON = {"projector": "equipment", "receiver": "room", "power amp": "bass", "source": "file",
             "speaker": "speaker", "subwoofer": "subwoofer", "screen": "screen"}


class EquipmentPanel(QWidget):
    place_requested = Signal(object)   # catalog.Equipment

    def __init__(self, store, get_project):
        super().__init__()
        self.store = store
        self.get_project = get_project
        self.data: catalog.Catalog | None = None
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 10)
        v.setSpacing(10)

        tools = QWidget()
        th = QHBoxLayout(tools)
        th.setContentsMargins(0, 0, 0, 0)
        th.setSpacing(0)
        th.addWidget(icon_button("file", "Choose a file…", self.pick))
        th.addWidget(icon_button("reload", "Read again", self.reload))
        self.path = label("", "Mono", wrap=True)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setIconSize(QSize(18, 18))
        self.tree.setWordWrap(True)
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        place = QPushButton(icon("place"), " Place in the room")
        place.setObjectName("Primary")
        place.clicked.connect(self._place)
        self.notes = label("", "Hint", wrap=True)
        v.addWidget(card(section("My system", tools), self.path, self.tree, place, self.notes), 1)

    def pick(self):
        start = self.store.get_setting("equipment_path") or os.path.expanduser("~")
        path, _ = QFileDialog.getOpenFileName(self, "Choose your equipment file", start, "Markdown (*.md)")
        if path:
            self.store.set_setting("equipment_path", path)
            self.reload()

    def reload(self):
        path = catalog.find_file(self.store.get_setting("equipment_path"))
        self.tree.clear()
        if not path:
            self.data = None
            self.path.setText("No equipment file chosen. Pick a Markdown file with the file button. It needs a "
                              "section <code>## My system</code> with headings like <code>### Speaker: Model</code>.")
            self.notes.setText("")
            return
        try:
            self.data = catalog.load(path)
        except OSError as e:
            self.path.setText(f"Could not read {path}: {e}")
            return
        home = os.path.expanduser("~")
        shown = str(path).replace(home, "~")
        self.path.setText(f"…/{'/'.join(shown.split('/')[-3:])}")
        self.path.setToolTip(str(path))
        placed = {o.catalog for o in self.get_project().objects if o.catalog}
        for e in self.data.equipment:
            top = QTreeWidgetItem([f"{e.model}"])
            top.setIcon(0, icon(KIND_ICON.get(e.kind, "equipment"),
                                theme.T.accent if e.name in placed else theme.T.muted))
            top.setToolTip(0, f"{e.name}{' · placed in the room' if e.name in placed else ''}")
            top.setData(0, Qt.UserRole, e.name)
            f = top.font(0)
            f.setWeight(f.Weight.Medium)
            top.setFont(0, f)
            for d in e.details:
                c = QTreeWidgetItem([d])
                c.setToolTip(0, d)
                c.setForeground(0, QColor(theme.T.muted))
                top.addChild(c)
            self.tree.addTopLevelItem(top)
        notes = []
        fans = [e.model for e in self.data.equipment if e.has_fan]
        if fans:
            notes.append("<b>Fan cooled:</b> " + ", ".join(fans) + " – mind the noise and placement.")
        if not any(e.is_sound_source for e in self.data.equipment):
            notes.append("The file lists no speakers or subwoofers yet. Add them under Objects, or in the "
                         "file as <code>### Subwoofer: Model</code>.")
        notes += [f"Note: {m}" for m in self.data.missing]
        n = sum(e.name in placed for e in self.data.equipment)
        notes.append(f"{n} of {len(self.data.equipment)} items are placed in the room.")
        self.notes.setText("<br>".join(notes))

    def _place(self):
        it = self.tree.currentItem()
        if it is None or self.data is None:
            return
        while it.parent():
            it = it.parent()
        name = it.data(0, Qt.UserRole)
        e = next((e for e in self.data.equipment if e.name == name), None)
        if e:
            self.place_requested.emit(e)
