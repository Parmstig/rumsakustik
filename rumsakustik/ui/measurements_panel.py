"""Measurements: main tab with frequency response, control panel with the list, and the import dialog."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView, QLineEdit, QListWidget,
    QListWidgetItem, QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ..measurements import RT_BANDS, DecayResult, ImportResult, Measurement, smooth
from . import theme
from .analysis import style_plot, table
from .common import card, fields, icon, icon_button, label, ro_item, scroll, section

SMOOTHING = [(0, "None"), (48, "1/48 octave"), (24, "1/24 octave"), (12, "1/12 octave"), (6, "1/6 octave"),
             (3, "1/3 octave"), (1, "1/1 octave")]
WIDE_TICKS = [10, 20, 30, 50, 100, 200, 300, 500, 1000, 2000, 5000, 10000, 20000]


def tick_text(f: float) -> str:
    return f"{f // 1000:.0f}k" if f >= 1000 else f"{f:.0f}"


def swatch(color: str, size: int = 14) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(color))
    p.drawRoundedRect(1, 3, size - 2, size - 6, 2, 2)
    p.end()
    return QIcon(pm)


def plot_range(m: Measurement) -> tuple[np.ndarray, np.ndarray]:
    """The curve within the range covered by the sweep (outside it there is only noise)."""
    f, y = m.freqs, m.spl
    if m.valid:
        sel = (f >= m.valid[0] * 0.98) & (f <= m.valid[1] * 1.02)
        if sel.sum() >= 3:
            f, y = f[sel], y[sel]
    return f, y


# ===================================================================== main tab

class MeasView(QWidget):
    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 12)
        self.count = label("", "Mono")
        self.plot = pg.PlotWidget()
        self.plot.setLogMode(x=True, y=False)
        self.note = label("", "Hint", wrap=True)
        v.addWidget(card(section("Measured frequency response", self.count), self.plot, self.note), 1)
        self.apply_theme()

    def apply_theme(self):
        style_plot(self.plot, "Frequency (Hz)", "SPL (dB)")
        self.plot.getAxis("bottom").setTicks([[(math.log10(f), tick_text(f)) for f in WIDE_TICKS], []])

    def set_curves(self, curves: list[tuple[Measurement, np.ndarray, np.ndarray]], total: int, frac: int):
        self.plot.clear()
        if not curves:
            self.count.setText(f"{total}" if total else "")
            self.note.setText("Import measurements from REW (.mdat or text export) or ARC Genesis (.arc3) with "
                              "File → Import measurements (Ctrl+I), or drop the files on the window." if not total else
                              "No measurements are ticked for display.")
            return
        lo, hi = [], []
        for m, f, y in curves:
            self.plot.plot(f, y, pen=pg.mkPen(theme.meas_color(m.color), width=1.8))
            lo.append(f[0])
            hi.append(f[-1])
        self.plot.setXRange(math.log10(max(min(lo), 5)), math.log10(min(max(hi), 24000)), padding=0.02)
        ys = np.concatenate([y for _, _, y in curves])
        top = math.ceil(np.nanpercentile(ys, 99.5) / 5) * 5 + 5
        self.plot.setYRange(max(top - 60, np.nanmin(ys) - 3), top, padding=0)
        sm = dict(SMOOTHING)[frac]
        self.count.setText(f"{len(curves)} of {total} shown · smoothing {sm.lower()}")
        self.note.setText("The curves are shown within the frequency range covered by the sweep.")


# ===================================================================== controls

class MeasControls(QWidget):
    changed = Signal()               # something that affects the graphs; the project is changed
    import_requested = Signal()
    use_rt = Signal(float)

    def __init__(self, get_project):
        super().__init__()
        self.get_project = get_project
        self._loading = False
        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(10, 8, 10, 10)
        v.setSpacing(10)

        imp = QPushButton(icon("import", theme.T.accent_ink), " Import…")
        imp.setObjectName("Primary")
        imp.clicked.connect(self.import_requested)
        self.import_button = imp
        tools = QWidget()
        th = QHBoxLayout(tools)
        th.setContentsMargins(0, 0, 0, 0)
        th.setSpacing(2)
        th.addWidget(icon_button("select_all", "Show all / hide all", self._toggle_all))
        th.addWidget(icon_button("average", "Average of the shown measurements", self._average))
        th.addWidget(icon_button("remove", "Remove the selected measurement", self._remove))
        self.list = QListWidget()
        self.list.setIconSize(QSize(14, 14))
        self.list.setMinimumHeight(220)
        self.list.itemChanged.connect(self._item_changed)
        self.list.currentRowChanged.connect(self._row_changed)
        self.count = label("", "Mono")
        v.addWidget(card(section("Measurements", tools), imp, self.list, self.count))

        self.smoothing = QComboBox()
        for k, text in SMOOTHING:
            self.smoothing.addItem(text, k)
        self.overlay = QCheckBox("Show in the bass response")
        self.match = QCheckBox("Match the level to the model")
        self.smoothing.currentIndexChanged.connect(self._view_changed)
        self.overlay.toggled.connect(self._view_changed)
        self.match.toggled.connect(self._view_changed)
        v.addWidget(card(section("Display"), fields([("Smoothing", self.smoothing)], 1), self.overlay, self.match,
                         label("Measured curves are dashed in the bass response. The level is moved so that "
                               "the mean level 30–120 Hz agrees with the model.", "Hint", wrap=True)))

        self.name = QLineEdit()
        self.name.editingFinished.connect(self._name_edited)
        self.listener = QComboBox()
        self.listener.currentIndexChanged.connect(self._listener_changed)
        self.info = label("", "Hint", wrap=True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.rt_table = table(["Band", "T20", "EDT"])
        self.rt_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.rt_table.setFixedHeight(len(RT_BANDS) * 28 + 34)
        self.rt_button = QPushButton(icon("rt_use"), " Use as bass RT60")
        self.rt_button.clicked.connect(self._use_rt)
        self.rt_box = QWidget()
        rb = QVBoxLayout(self.rt_box)
        rb.setContentsMargins(0, 4, 0, 0)
        rb.addWidget(label("DECAY FROM THE IMPULSE RESPONSE", "FieldLabel"))
        rb.addWidget(self.rt_table)
        rb.addWidget(self.rt_button)
        self.detail = card(section("Selected measurement"), fields([("Name", self.name), ("Microphone at", self.listener)], 1),
                           self.info, self.rt_box)
        v.addWidget(self.detail)
        v.addStretch()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll(inner))
        self.decays: dict[str, DecayResult] = {}
        self._bass_rt: float | None = None

    # ----------------------------------------------------------------- data

    def measurements(self) -> list[Measurement]:
        return self.get_project().measurements

    def current(self) -> Measurement | None:
        r = self.list.currentRow()
        ms = self.measurements()
        return ms[r] if 0 <= r < len(ms) else None

    def load(self):
        """Load the project's measurements and display settings."""
        p = self.get_project()
        self._loading = True
        self.smoothing.setCurrentIndex(max(self.smoothing.findData(p.meas_view.get("smoothing", 12)), 0))
        self.overlay.setChecked(p.meas_view.get("overlay", True))
        self.match.setChecked(p.meas_view.get("match", True))
        self._loading = False
        self.rebuild(0)

    def rebuild(self, keep: int | None = None):
        row = self.list.currentRow() if keep is None else keep
        self._loading = True
        self.list.clear()
        for m in self.measurements():
            it = QListWidgetItem(swatch(theme.meas_color(m.color)), f"{m.name}\n{m.describe()}")
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if m.visible else Qt.Unchecked)
            it.setSizeHint(QSize(10, 40))
            it.setToolTip(m.name)
            self.list.addItem(it)
        self._loading = False
        n = len(self.measurements())
        vis = sum(m.visible for m in self.measurements())
        self.count.setText(f"{n} measurements · {vis} shown" if n else "No measurements yet")
        self.list.setCurrentRow(min(row, n - 1) if n else -1)
        self._row_changed(self.list.currentRow())

    def refresh_listeners(self):
        self._load_detail(self.current())

    def set_bass_rt(self, rt: float | None):
        self._bass_rt = rt

    # ----------------------------------------------------------------- events

    def _view_changed(self, *_):
        if self._loading:
            return
        p = self.get_project()
        p.meas_view.update(smoothing=self.smoothing.currentData(), overlay=self.overlay.isChecked(),
                           match=self.match.isChecked())
        self.changed.emit()

    def _item_changed(self, it: QListWidgetItem):
        if self._loading:
            return
        r = self.list.row(it)
        ms = self.measurements()
        if 0 <= r < len(ms):
            ms[r].visible = it.checkState() == Qt.Checked
            vis = sum(m.visible for m in ms)
            self.count.setText(f"{len(ms)} measurements · {vis} shown")
            self.changed.emit()

    def _row_changed(self, r: int):
        self._load_detail(self.current())

    def _toggle_all(self):
        ms = self.measurements()
        if not ms:
            return
        on = not all(m.visible for m in ms)
        for m in ms:
            m.visible = on
        self.rebuild()
        self.changed.emit()

    def _average(self):
        from PySide6.QtWidgets import QMessageBox
        from ..measurements import average
        sel = [m for m in self.measurements() if m.visible]
        try:
            avg = average(sel)
        except ValueError as e:
            QMessageBox.information(self, "Average", str(e))
            return
        avg.color = self.next_color()
        avg.listener = sel[0].listener if len({m.listener for m in sel}) == 1 else ""
        for m in sel:
            m.visible = False
        self.measurements().append(avg)
        self.rebuild(len(self.measurements()) - 1)
        self.changed.emit()

    def _remove(self):
        r = self.list.currentRow()
        ms = self.measurements()
        if 0 <= r < len(ms):
            self.decays.pop(ms[r].id, None)
            del ms[r]
            self.rebuild(max(r - 1, 0))
            self.changed.emit()

    def _name_edited(self):
        m = self.current()
        if m and self.name.text().strip() and self.name.text().strip() != m.name:
            m.name = self.name.text().strip()
            self.rebuild()
            self.changed.emit()

    def _listener_changed(self, *_):
        m = self.current()
        if self._loading or m is None:
            return
        m.listener = self.listener.currentData() or ""
        self.changed.emit()

    def _use_rt(self):
        if self._bass_rt:
            self.use_rt.emit(self._bass_rt)

    def next_color(self) -> int:
        used = [m.color for m in self.measurements()]
        return (max(used) + 1) if used else 0

    # ----------------------------------------------------------------- details

    def decay(self, m: Measurement) -> DecayResult | None:
        if not m.has_ir:
            return None
        if m.id not in self.decays:
            from ..measurements import rt60_from_ir
            self.decays[m.id] = rt60_from_ir(m.ir, m.ir_fs, m.valid)
        return self.decays[m.id]

    def _load_detail(self, m: Measurement | None):
        self.detail.setVisible(m is not None)
        if m is None:
            return
        self._loading = True
        self.name.setText(m.name)
        self.listener.clear()
        self.listener.addItem("First listening position", "")
        for o in self.get_project().objects:
            if o.kind == "listener":
                self.listener.addItem(icon("listener"), o.name, o.name)
        self.listener.setCurrentIndex(max(self.listener.findData(m.listener), 0))
        self._loading = False

        md = m.meta
        rows = []
        if m.source == "ARC":
            rows.append(f"<b>{md.get('device', 'ARC Genesis')}</b> · profile {md.get('profile', '')}")
            rows.append(f"{md.get('speaker', '')} · {md.get('position', '')}")
            if "arc_delay_ms" in md:
                rows.append(f"ARC: delay {md['arc_delay_ms']:+.2f} ms · level {md.get('arc_level_db', 0):+.1f} dB "
                            f"({md.get('arc_spl_db', 0):.1f} dB SPL)")
        elif m.source == "Average":
            rows.append(f"Average of {len(md.get('parts', []))}: " + ", ".join(md.get("parts", []))[:300])
        else:
            if md.get("rew"):
                rows.append(f"<b>REW {md['rew']}</b>")
            for k in ("format", "source"):
                if md.get(k):
                    rows.append(md[k][:160])
        if md.get("date"):
            rows.append(f"Measured {md['date'].replace('T', ' ')}")
        if md.get("notes"):
            rows.append(md["notes"].replace("\n", " ")[:240])
        if md.get("notice"):
            rows.append(f"<span style='color:{theme.T.warn}'>{md['notice']}</span>")
        rows.append(f"<span style='font-family:\"IBM Plex Mono\"'>{m.describe()}</span>")
        self.info.setText("<br>".join(rows))

        d = self.decay(m)
        self.rt_box.setVisible(d is not None)
        self._bass_rt = None
        if d is None:
            return
        self.rt_table.setRowCount(len(d.bands))
        for r, b in enumerate(d.bands):
            self.rt_table.setItem(r, 0, ro_item(f"{b} Hz" if b < 1000 else f"{b // 1000} kHz"))
            for c, val in ((1, d.t20[r]), (2, d.edt[r])):
                self.rt_table.setItem(r, c, ro_item("–" if not np.isfinite(val) else f"{val:.2f} s",
                                                    mono=True, align_right=True))
        bass = [x for x in d.t20[:2] if np.isfinite(x)]
        self._bass_rt = float(np.mean(bass)) if bass else None
        self.rt_button.setEnabled(self._bass_rt is not None)
        self.rt_button.setText(f" Use {self._bass_rt:.2f} s as bass RT60" if self._bass_rt
                               else " No bass RT60 in the measurement")

    def apply_theme(self):
        self.import_button.setIcon(icon("import", theme.T.accent_ink))
        self.rt_button.setIcon(icon("rt_use"))
        self.rebuild()


# ===================================================================== import dialog

class ImportDialog(QDialog):
    """Choose which curves to import. ARC files have one curve per profile, speaker and position."""

    def __init__(self, results: list[ImportResult], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Import measurements")
        self.resize(560, 620)
        v = QVBoxLayout(self)
        v.setSpacing(8)
        v.addWidget(label("Choose curves", "SectionTitle"))
        info = [f"<b>{r.path.name}</b> – {r.info}" for r in results]
        v.addWidget(label("<br>".join(info), "Hint", wrap=True))
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setUniformRowHeights(True)
        self.items: list[tuple[QTreeWidgetItem, Measurement]] = []
        for r in results:
            for g in r.groups:
                top = QTreeWidgetItem([g.title if len(results) == 1 else f"{r.path.name} · {g.title}"])
                top.setFlags(top.flags() | Qt.ItemIsAutoTristate | Qt.ItemIsUserCheckable)
                top.setIcon(0, icon("measurement"))
                self.tree.addTopLevelItem(top)
                for m, pre in g.items:
                    it = QTreeWidgetItem([m.name])
                    it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                    it.setCheckState(0, Qt.Checked if pre else Qt.Unchecked)
                    it.setToolTip(0, m.describe())
                    top.addChild(it)
                    self.items.append((it, m))
                top.setExpanded(len(g.items) <= 20 or any(p for _, p in g.items))
        v.addWidget(self.tree, 1)
        row = QHBoxLayout()
        for text, fn in (("All", lambda: self._set_all(True)), ("None", lambda: self._set_all(False)),
                         ("Averages only", self._only_avg)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch()
        self.sel_label = label("", "Mono")
        row.addWidget(self.sel_label)
        v.addLayout(row)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Import")
        bb.button(QDialogButtonBox.Cancel).setText("Cancel")
        for b in bb.buttons():
            b.setIcon(QIcon())
        bb.button(QDialogButtonBox.Ok).setObjectName("Primary")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        self.ok = bb.button(QDialogButtonBox.Ok)
        v.addWidget(bb)
        self.tree.itemChanged.connect(lambda *_: self._count())
        self._count()

    def _set_all(self, on: bool):
        for it, _ in self.items:
            it.setCheckState(0, Qt.Checked if on else Qt.Unchecked)

    def _only_avg(self):
        for it, m in self.items:
            it.setCheckState(0, Qt.Checked if "average" in m.name else Qt.Unchecked)

    def _count(self):
        n = len(self.selected())
        self.sel_label.setText(f"{n} of {len(self.items)} selected")
        self.ok.setEnabled(n > 0)

    def selected(self) -> list[Measurement]:
        return [m for it, m in self.items if it.checkState(0) == Qt.Checked]
