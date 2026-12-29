"""The room's dimensions and slopes, and the materials and treatments of its surfaces."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QHeaderView, QLineEdit, QPushButton, QTableWidget, QVBoxLayout, QWidget,
)

from ..geometry import Slope, WALLS, WALL_NAMES
from ..reverb import MATERIALS, Treatment
from . import theme
from .common import card, combo, fields, icon, icon_button, label, ro_item, scroll, section, spin


class RoomPanel(QWidget):
    changed = Signal()

    def __init__(self, get_project):
        super().__init__()
        self.get_project = get_project
        self.loading = False
        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(10, 8, 10, 10)
        v.setSpacing(10)

        self.L = spin(6, 0.5, 40, suffix=" m")
        self.W = spin(4.5, 0.5, 40, suffix=" m")
        self.H = spin(2.5, 0.5, 15, suffix=" m")
        for s in (self.L, self.W, self.H):
            s.valueChanged.connect(self._dims)
        self.info = label("", "Mono", wrap=True)
        self.err = label("", "Warn", wrap=True)
        v.addWidget(card(section("The room"),
                         fields([("Length  x", self.L), ("Width  y", self.W), ("Height  z", self.H)]),
                         self.info, self.err,
                         label("Origin in the front left corner on the floor. x runs from the screen into the room.",
                               "Hint", wrap=True)))

        add = QPushButton(icon("slope"), " Add")
        add.clicked.connect(self.add_slope)
        self.slope_box = QVBoxLayout()
        self.slope_box.setSpacing(6)
        v.addWidget(card(section("Slopes and sloping ceilings", add), self.slope_box,
                         label("The slope starts on the wall at the <i>start height</i> and meets the ceiling <i>inset</i> "
                               "metres in. Start height 0 = the whole wall leans. Inset = full depth = sloping ceiling.",
                               "Hint", wrap=True)))
        v.addStretch()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll(inner))

    def load(self):
        r = self.get_project().room
        self.loading = True
        self.L.setValue(r.L)
        self.W.setValue(r.W)
        self.H.setValue(r.H)
        self.loading = False
        self.rebuild_slopes()

    def set_info(self, poly, errors: str = ""):
        r = self.get_project().room
        self.err.setText(errors)
        if poly is not None:
            self.info.setText(f"V {poly.volume:.1f} m³   floor {r.L * r.W:.1f} m²   surfaces {poly.surface_area:.1f} m²")

    def _dims(self):
        if self.loading:
            return
        r = self.get_project().room
        r.L, r.W, r.H = self.L.value(), self.W.value(), self.H.value()
        self.refresh_angles()
        self.changed.emit()

    def rebuild_slopes(self):
        while self.slope_box.count():
            it = self.slope_box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.slope_rows = []
        slopes = self.get_project().room.slopes
        if not slopes:
            self.slope_box.addWidget(label("No slopes: the room is a box.", "Hint"))
        for i, s in enumerate(slopes):
            w = QWidget()
            h = QVBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(2)
            wall = combo([(k, WALL_NAMES[k]) for k in WALLS], s.wall)
            a, b = spin(s.start_height, 0, 15, suffix=" m"), spin(s.inset, 0.01, 40, suffix=" m")
            ang = label("", "Mono")
            top = QHBoxLayout()
            top.addWidget(label(f"SLOPE {i + 1}", "FieldLabel"))
            top.addStretch()
            top.addWidget(ang)
            top.addWidget(icon_button("remove", "Remove the slope", lambda _=False, i=i: self.remove_slope(i)))
            h.addLayout(top)
            h.addLayout(fields([("Wall", wall), ("Start height", a), ("Inset", b)]))
            wall.currentIndexChanged.connect(self._slopes)
            a.valueChanged.connect(self._slopes)
            b.valueChanged.connect(self._slopes)
            self.slope_box.addWidget(w)
            self.slope_rows.append((wall, a, b, ang))
        self.refresh_angles()

    def refresh_angles(self):
        H = self.get_project().room.H
        for (_, _, _, ang), s in zip(self.slope_rows, self.get_project().room.slopes):
            ang.setText(f"{s.angle_from_vertical(H):.1f}° from vertical")

    def _slopes(self, *_):
        if self.loading:
            return
        self.get_project().room.slopes = [Slope(w.currentData(), a.value(), b.value())
                                          for w, a, b, _ in self.slope_rows]
        self.refresh_angles()
        self.changed.emit()

    def add_slope(self):
        r = self.get_project().room
        r.slopes.append(Slope("back", round(min(1.2, r.H / 2), 2), round(min(1.0, r.L / 3), 2)))
        self.rebuild_slopes()
        self.changed.emit()

    def remove_slope(self, i: int):
        del self.get_project().room.slopes[i]
        self.rebuild_slopes()
        self.changed.emit()


class SurfacesPanel(QWidget):
    changed = Signal()

    def __init__(self, get_project):
        super().__init__()
        self.get_project = get_project
        self.poly = None
        self.loading = False
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 10)
        v.setSpacing(10)

        self.faces = QTableWidget(0, 3)
        self.faces.setHorizontalHeaderLabels(["SURFACE", "AREA", "MATERIAL"])
        self._style_table(self.faces)
        self.faces.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        v.addWidget(card(section("Surfaces"), self.faces), 3)

        add = QPushButton(icon("treatment"), " Add")
        add.clicked.connect(self.add_treatment)
        self.treat = QTableWidget(0, 5)
        self.treat.setHorizontalHeaderLabels(["NAME", "SURFACE", "MATERIAL", "AREA", ""])
        self._style_table(self.treat)
        self.treat.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        v.addWidget(card(section("Treatments", add), self.treat,
                         label("Absorbers, windows, curtains and so on covering part of a surface. The absorption values are "
                               "typical table values.", "Hint", wrap=True)), 2)

    @staticmethod
    def _style_table(t: QTableWidget):
        t.verticalHeader().setVisible(False)
        t.setShowGrid(False)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.verticalHeader().setDefaultSectionSize(34)

    def set_poly(self, poly):
        self.poly = poly
        ac = self.get_project().acoustics
        self.loading = True
        t = self.faces
        t.setRowCount(0)
        for f in poly.faces:
            r = t.rowCount()
            t.insertRow(r)
            name = ro_item(f.name)
            if f.key.startswith("slope"):
                name.setForeground(QColor(theme.T.slope))
            t.setItem(r, 0, name)
            t.setItem(r, 1, ro_item(f"{f.area:.2f} m²", mono=True, align_right=True))
            c = combo([(m, m) for m in MATERIALS], ac.material_for(f.key))
            c.currentIndexChanged.connect(lambda _i, key=f.key, c=c: self._material(key, c.currentData()))
            t.setCellWidget(r, 2, c)
        t.resizeColumnToContents(0)
        t.resizeColumnToContents(1)
        self.loading = False
        self.rebuild_treatments()

    def _material(self, key, mat):
        if self.loading:
            return
        self.get_project().acoustics.surface_materials[key] = mat
        self.changed.emit()

    def rebuild_treatments(self):
        self.loading = True
        t = self.treat
        t.setRowCount(0)
        faces = [(f.key, f.name) for f in self.poly.faces] if self.poly else []
        for i, tr in enumerate(self.get_project().acoustics.treatments):
            t.insertRow(i)
            nm = QLineEdit(tr.name)
            opts = list(faces)
            if tr.surface not in {k for k, _ in opts}:
                opts.append((tr.surface, f"{tr.surface} (missing)"))
            cs = combo(opts, tr.surface)
            cm = combo([(m, m) for m in MATERIALS], tr.material)
            ar = spin(tr.area, 0, 500, 0.1, suffix=" m²")
            nm.textEdited.connect(self._treat_edited)
            cs.currentIndexChanged.connect(self._treat_edited)
            cm.currentIndexChanged.connect(self._treat_edited)
            ar.valueChanged.connect(self._treat_edited)
            t.setCellWidget(i, 0, nm)
            t.setCellWidget(i, 1, cs)
            t.setCellWidget(i, 2, cm)
            t.setCellWidget(i, 3, ar)
            t.setCellWidget(i, 4, icon_button("remove", "Remove", lambda _=False, i=i: self.remove_treatment(i)))
        t.setColumnWidth(0, 110)
        t.setColumnWidth(3, 80)
        t.setColumnWidth(4, 34)
        self.loading = False

    def _treat_edited(self, *_):
        if self.loading:
            return
        t = self.treat
        self.get_project().acoustics.treatments = [
            Treatment(surface=t.cellWidget(r, 1).currentData(), material=t.cellWidget(r, 2).currentData(),
                      area=t.cellWidget(r, 3).value(), name=t.cellWidget(r, 0).text())
            for r in range(t.rowCount())]
        self.changed.emit()

    def add_treatment(self):
        if not self.poly:
            return
        f = max(self.poly.faces, key=lambda f: f.area if f.key not in ("floor", "ceiling") else 0)
        ac = self.get_project().acoustics
        ac.treatments.append(Treatment(surface=f.key, material="Absorber 100 mm mineral wool", area=1.2,
                                       name=f"Absorber {len(ac.treatments) + 1}"))
        self.rebuild_treatments()
        self.changed.emit()

    def remove_treatment(self, i: int):
        del self.get_project().acoustics.treatments[i]
        self.rebuild_treatments()
        self.changed.emit()
