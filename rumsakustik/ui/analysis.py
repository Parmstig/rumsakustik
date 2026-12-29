"""The analysis views (main tabs) and their control panels on the right."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QGridLayout, QHeaderView, QPushButton, QTableWidget, QVBoxLayout, QWidget,
    QHBoxLayout,
)

from ..reverb import BANDS
from . import theme
from .common import card, combo, db_text, fields, icon, label, ro_item, scroll, section, spin

FREQ_TICKS = [10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300]


def style_plot(p: pg.PlotWidget, xlabel: str, ylabel: str):
    t = theme.T
    p.setBackground(t.surface)
    pi = p.getPlotItem()
    pi.showGrid(x=True, y=True, alpha=0.18)
    font = theme.mono_font(8.5)
    for name in ("bottom", "left"):
        ax = pi.getAxis(name)
        ax.setPen(pg.mkPen(t.line))
        ax.setTextPen(pg.mkPen(t.muted))
        ax.setTickFont(font)
        ax.setStyle(tickLength=-5)
    pi.setLabel("bottom", xlabel, color=t.muted, **{"font-size": "9pt"})
    pi.setLabel("left", ylabel, color=t.muted, **{"font-size": "9pt"})
    pi.getViewBox().setBorder(pg.mkPen(t.line))


def table(cols: list[str]) -> QTableWidget:
    tb = QTableWidget(0, len(cols))
    tb.setHorizontalHeaderLabels([c.upper() for c in cols])
    tb.verticalHeader().setVisible(False)
    tb.setShowGrid(False)
    tb.setAlternatingRowColors(True)
    tb.setSelectionBehavior(QAbstractItemView.SelectRows)
    tb.setEditTriggers(QAbstractItemView.NoEditTriggers)
    tb.verticalHeader().setDefaultSectionSize(28)
    return tb


# ===================================================================== bass response

class BassView(QWidget):
    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 12)
        self.title = section("Bass response at the listening positions")
        self.plot = pg.PlotWidget()
        self.plot.setLogMode(x=True, y=False)
        self.legend = label("", "Hint", wrap=True)
        self.note = label("", "Hint", wrap=True)
        c = card(self.title, self.plot, self.legend, self.note)
        v.addWidget(c, 1)
        self.apply_theme()

    def apply_theme(self):
        style_plot(self.plot, "Frequency (Hz)", "dB re free field 1 m")
        self.plot.getAxis("bottom").setTicks([[(math.log10(f), str(f)) for f in FREQ_TICKS], []])

    def set_curves(self, f, curves: list[tuple[str, np.ndarray]], schroeder: float | None, note: str,
                   measured: list[tuple[str, np.ndarray, np.ndarray, str]] | None = None):
        """measured: measured curves (name, f, dB, colour) drawn dashed on top of the model."""
        self.plot.clear()
        keys = []
        t = theme.T
        if schroeder and f is not None and schroeder < f[-1]:
            line = pg.InfiniteLine(math.log10(schroeder), angle=90, pen=pg.mkPen(t.muted, style=Qt.DashLine),
                                   label=f"Schroeder {schroeder:.0f} Hz",
                                   labelOpts={"position": 0.95, "color": t.muted, "anchors": [(1, 0), (1, 0)]})
            self.plot.addItem(line)
        for i, (name, y) in enumerate(curves):
            col = t.curves[i % len(t.curves)]
            self.plot.plot(f, y, pen=pg.mkPen(col, width=2.2))
            keys.append(f"<span style='color:{col}; font-size:14pt'>━</span>&nbsp;{name}".replace(" ", "&nbsp;").replace("<span&nbsp;", "<span "))
        for name, mf, my, col in measured or []:
            self.plot.plot(mf, my, pen=pg.mkPen(col, width=1.6, style=Qt.DashLine))
            keys.append(f"<span style='color:{col}; font-size:14pt'>┅</span>&nbsp;{name}".replace(" ", "&nbsp;").replace("<span&nbsp;", "<span "))
        if f is None and measured:
            lo = min(m[1][0] for m in measured)
            hi = max(m[1][-1] for m in measured)
            self.plot.setXRange(math.log10(max(lo, 10)), math.log10(min(hi, 300)), padding=0.02)
        more = len(keys) - 16
        self.legend.setText(" &nbsp; ".join(keys[:16]) + (f" &nbsp; and {more} more" if more > 0 else ""))
        self.note.setText(note)


class BassControls(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 10)
        v.setSpacing(10)
        self.rt_auto = QCheckBox("Calculated from the surfaces (125 Hz)")
        self.rt = spin(0.4, 0.1, 3, 0.05, suffix=" s")
        self.rt_auto.toggled.connect(lambda on: (self.rt.setEnabled(not on), self.changed.emit()))
        self.rt.valueChanged.connect(lambda _: self.changed.emit())
        v.addWidget(card(section("Damping"), fields([("RT60 in the bass", self.rt)], 1), self.rt_auto,
                         label("Import a REW measurement (.mdat) under Measurements to take the bass RT60 from its impulse response.",
                               "Hint", wrap=True)))
        self.stats = label("", "Mono", wrap=True)
        v.addWidget(card(section("Evenness 30–120 Hz"), self.stats))
        v.addWidget(card(section("About the model"), label(
            "Sum of the room modes with rigid walls and damping from RT60. The speakers' own frequency response "
            "and the bass management filters are not included. Valid below the Schroeder frequency.", "Hint", wrap=True)))
        v.addStretch()


# ===================================================================== modes

class ModesView(QWidget):
    mode_selected = Signal(int)

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 12)
        self.count = label("", "Mono")
        self.table = table(["Frequency", "Mode", "At listener", "Driven by sources"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._sel)
        v.addWidget(card(section("Room modes", self.count), self.table, label(
            "<b>At listener</b>: pressure of the mode at the first listening position (0 dB = maximum, <i>null</i> = "
            "close to a nodal plane). <b>Driven by sources</b>: how strongly the active sources together excite the mode, "
            "with level, delay and polarity. Green = the sources cancel the mode. Select a row to see it in 3D.",
            "Hint", wrap=True)), 1)

    def _sel(self):
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.mode_selected.emit(rows[0].row())

    def fill(self, ms, at_listener, drive):
        t = self.table
        t.blockSignals(True)
        t.setRowCount(0)
        if ms is None:
            self.count.setText("")
            t.blockSignals(False)
            return
        t.setRowCount(len(ms.freqs))
        for i, f in enumerate(ms.freqs):
            t.setItem(i, 0, ro_item(f"{f:7.1f} Hz", mono=True))
            lab = ms.labels[i] if ms.method == "analytic" else ("pressure chamber" if i == 0 else f"mode {i}")
            t.setItem(i, 1, ro_item(lab))
            t.setItem(i, 2, ro_item("–" if at_listener is None else db_text(abs(at_listener[i])), mono=True))
            d = ro_item("–" if drive is None else db_text(drive[i]), mono=True)
            if drive is not None and i > 0 and drive[i] < 0.1:
                d.setForeground(QColor(theme.T.k_speaker))
            t.setItem(i, 3, d)
        self.count.setText(f"{len(ms.freqs)} st · {ms.method}")
        t.blockSignals(False)


class ModeControls(QWidget):
    settings_changed = Signal()
    compute = Signal()
    chip_clicked = Signal(int)
    hide_mode = Signal()

    def __init__(self):
        super().__init__()
        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(10, 8, 10, 10)
        v.setSpacing(10)
        self.fmax = spin(200, 60, 400, 10, 0, " Hz")
        self.quality = combo([("coarse", "Coarse – fast"), ("normal", "Normal"), ("fine", "Fine – slow")], "normal")
        self.fmax.valueChanged.connect(lambda _: self.settings_changed.emit())
        self.quality.currentIndexChanged.connect(lambda _: self.settings_changed.emit())
        self.button = QPushButton(icon("compute", theme.T.accent_ink), " Calculate modes")
        self.button.setObjectName("Primary")
        self.button.clicked.connect(self.compute)
        self.status = label("", "Hint", wrap=True)
        v.addWidget(card(section("Calculation"), fields([("Up to", self.fmax), ("Grid", self.quality)], 2),
                         self.button, self.status))

        hide = QPushButton(icon("hide"), " Hide")
        hide.clicked.connect(self.hide_mode)
        self.chips = QGridLayout()
        self.chips.setSpacing(4)
        v.addWidget(card(section("Show mode in 3D", hide), self.chips,
                         label("Bold = axial mode (strongest).", "Hint")))
        v.addStretch()
        self.buttons: list[QPushButton] = []
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll(inner))

    def set_modes(self, ms, fmax_chips: float = 160):
        for b in self.buttons:
            b.deleteLater()
        self.buttons = []
        self.chip_modes: list[int] = []
        if ms is None:
            return
        for i, f in enumerate(ms.freqs):
            if i == 0 or f > fmax_chips:
                continue
            lab = ms.labels[i].split(" ")[0] if ms.method == "analytic" else f"#{i}"
            b = QPushButton(f"{f:5.1f}  {lab}")
            b.setObjectName("ModeChip")
            b.setCheckable(True)
            b.setProperty("axial", ms.method == "analytic" and "axial" in ms.labels[i])
            b.clicked.connect(lambda _=False, i=i: self.chip_clicked.emit(i))
            n = len(self.buttons)
            self.chips.addWidget(b, n // 2, n % 2)
            self.buttons.append(b)
            self.chip_modes.append(i)

    def mark(self, m: int | None):
        for b, i in zip(self.buttons, getattr(self, "chip_modes", [])):
            b.setChecked(i == m)


# ===================================================================== reverberation

class ReverbView(QWidget):
    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 12)
        v.setSpacing(10)
        self.plot = pg.PlotWidget()
        self.table = table(["", *[f"{b} Hz" if b < 1000 else f"{b // 1000} kHz" for b in BANDS]])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.setFixedHeight(4 * 28 + 34)
        self.plot.setMinimumHeight(170)
        v.addWidget(card(section("Reverberation time per octave band"), self.plot), 3)
        v.addWidget(card(section("Values"), self.table), 0)
        self.apply_theme()

    def apply_theme(self):
        style_plot(self.plot, "Octave band", "RT60 (s)")
        self.plot.getAxis("bottom").setTicks([[(i, f"{b}" if b < 1000 else f"{b // 1000}k")
                                                for i, b in enumerate(BANDS)], []])

    def fill(self, res, target: tuple[float, float], measured: tuple[str, np.ndarray] | None = None):
        """measured: (description, T20 per band in BANDS) from measured impulse responses."""
        t = theme.T
        self.plot.clear()
        x = np.arange(len(BANDS))
        lo, hi = target
        zone = pg.LinearRegionItem((lo, hi), orientation="horizontal", movable=False,
                                   brush=pg.mkBrush(pg.mkColor(t.accent).lighter(100).name() + "28"),
                                   pen=pg.mkPen(None))
        self.plot.addItem(zone)
        self.plot.addItem(pg.BarGraphItem(x=x - 0.17, height=res.eyring, width=0.32, brush=t.accent, pen=None,
                                          name="Eyring"))
        self.plot.addItem(pg.BarGraphItem(x=x + 0.17, height=res.sabine, width=0.32, brush=t.line, pen=None,
                                          name="Sabine"))
        top = max(max(res.sabine), hi)
        rows = [("Eyring RT60 (s)", res.eyring), ("Sabine RT60 (s)", res.sabine)]
        if measured is not None:
            mv = np.asarray(measured[1], dtype=float)
            ok = np.isfinite(mv)
            if ok.any():
                pen = pg.mkPen(t.warn, width=2)
                self.plot.plot(x[ok], mv[ok], pen=pen, symbol="o", symbolSize=9, symbolBrush=t.warn,
                               symbolPen=pg.mkPen(t.surface, width=1.5))
                top = max(top, float(np.nanmax(mv)))
            rows.append(("Measured T20 (s)", mv))
        rows += [("Absorption A (m²)", res.absorption), ("Mean α", res.mean_alpha)]
        self.plot.setYRange(0, top * 1.12)
        self.table.setFixedHeight(len(rows) * 28 + 34)
        self.table.setRowCount(len(rows))
        for r, (name, vals) in enumerate(rows):
            self.table.setItem(r, 0, ro_item(name))
            for c, val in enumerate(vals):
                txt = f"{val:.2f}" if np.isfinite(val) else "–"
                self.table.setItem(r, c + 1, ro_item(txt, mono=True, align_right=True))


class ReverbControls(QWidget):
    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 10)
        v.setSpacing(10)
        self.summary = label("", "Mono", wrap=True)
        self.target = label("", "Hint", wrap=True)
        self.warn = label("", "Warn", wrap=True)
        self.key = label("", "Hint", wrap=True)
        self.measured = label("", "Hint", wrap=True)
        self.apply_theme()
        v.addWidget(card(section("Summary"), self.summary, self.key))
        v.addWidget(card(section("Target"), self.target, self.warn))
        v.addWidget(card(section("Measured"), self.measured))
        v.addWidget(card(section("About the calculation"), label(
            "Eyring is more reliable than Sabine in damped rooms. Both assume evenly spread absorption; "
            "absorption gathered on a few surfaces gives a longer real decay. Add absorbers under Surfaces.",
            "Hint", wrap=True)))
        v.addStretch()

    def apply_theme(self):
        t = theme.T
        self.key.setText(f"<span style='color:{t.accent}'>■</span> Eyring &nbsp; "
                         f"<span style='color:{t.line}'>■</span> Sabine &nbsp; "
                         f"<span style='color:{t.warn}'>●</span> measured &nbsp; "
                         f"<span style='color:{t.accent}'>▒</span> target")

