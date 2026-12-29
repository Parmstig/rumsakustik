"""Views and controls for the pressure map, sound waves, reflections and impulse response."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QHeaderView, QProgressBar, QPushButton, QSlider, QStackedWidget, QVBoxLayout,
    QWidget,
)

from ..impulse import METRIC_BANDS, METRICS
from . import theme
from .analysis import style_plot, table
from .common import card, combo, fields, icon, label, ro_item, scroll, section, spin

ALL = "*"


class Task(QThread):
    """Runs fn(progress) in the background. progress(fraction) returns False once cancelled."""
    done = Signal(object, str)
    progress = Signal(float)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.cancelled = False

    def _progress(self, x: float) -> bool:
        self.progress.emit(x)
        return not self.cancelled

    def run(self):
        try:
            res, err = self.fn(self._progress), ""
        except InterruptedError:
            res, err = None, "Stopped."
        except Exception as e:  # shown to the user in the panel
            res, err = None, f"{e or type(e).__name__}"
        self.done.emit(res, err)


def _panel(*cards) -> QWidget:
    inner = QWidget()
    v = QVBoxLayout(inner)
    v.setContentsMargins(10, 8, 10, 10)
    v.setSpacing(10)
    for c in cards:
        v.addWidget(c)
    v.addStretch()
    return scroll(inner)


def _slider(lo: int, hi: int, val: int = 0) -> QSlider:
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(val)
    return s


def refill(box: QComboBox, items: list[tuple[str, str]]):
    """New items in a combo box, keeping the selection when it still exists."""
    cur = box.currentData()
    box.blockSignals(True)
    box.clear()
    for key, text in items:
        box.addItem(text, key)
    box.setCurrentIndex(max(box.findData(cur), 0) if items else -1)
    box.blockSignals(False)


class _Controls(QWidget):
    def _wrap(self, *cards):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(_panel(*cards))


def _view(widget: QWidget, *items):
    v = QVBoxLayout(widget)
    v.setContentsMargins(12, 10, 12, 12)
    v.setSpacing(10)
    for w, stretch in items:
        v.addWidget(w, stretch)


# ===================================================================== pressure map

def _upsample(z: np.ndarray, k: int = 6) -> np.ndarray:
    """Smooth a coarse map for display; cells outside the room stay empty."""
    from scipy.ndimage import distance_transform_edt, zoom
    out = np.isnan(z)
    near = distance_transform_edt(out, return_distances=False, return_indices=True)
    big = zoom(z[tuple(near)], k, order=1, mode="nearest", grid_mode=True)
    big[np.kron(out, np.ones((k, k), dtype=bool))] = np.nan
    return big


class MapView(QWidget):
    def __init__(self):
        super().__init__()
        self.info = label("", "Mono")
        self.plot = pg.PlotWidget()
        self.plot.setAspectLocked(True)
        self.img = pg.ImageItem()
        self.dots = pg.ScatterPlotItem()
        self.bar = pg.ColorBarItem(values=(-30, 0), colorMap=pg.colormap.get("inferno"), label="dB", interactive=False)
        self.note = label("", "Hint", wrap=True)
        _view(self, (card(section("Sound level across the room", self.info), self.plot, self.note), 1))
        self.plot.addItem(self.img)
        self.plot.addItem(self.dots)
        self.bar.setImageItem(self.img, insert_in=self.plot.getPlotItem())
        self.apply_theme()

    def apply_theme(self):
        style_plot(self.plot, "x from the screen (m)", "y from the left (m)")

    def show_map(self, z, room, objects, top: float, title: str, note: str):
        self.info.setText(title)
        self.note.setText(note)
        self.img.setVisible(z is not None)
        self.dots.setVisible(z is not None)
        if z is None:
            return
        self.img.setImage(_upsample(z), autoLevels=False)
        self.img.setRect(QRectF(0, 0, room.L, room.W))
        self.bar.setLevels((top - 30, top))
        self.dots.setData([{"pos": (o.x, o.y), "brush": theme.kind_color(o.kind), "size": 12,
                            "pen": pg.mkPen("#ffffff", width=1.5),
                            "symbol": "o" if o.kind == "listener" else "s"} for o in objects
                           if o.active and o.kind != "equipment"])


class MapControls(_Controls):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.freq = spin(40, 15, 320, 1, 1, " Hz")
        self.slider = _slider(150, 3200, 400)
        self.levels = label("", "Mono", wrap=True)
        self.freq.valueChanged.connect(self._from_spin)
        self.slider.valueChanged.connect(lambda v: self.freq.setValue(v / 10))
        self._wrap(card(section("Frequency"), fields([("Show", self.freq)], 1), self.slider),
                   card(section("At the listeners"), self.levels),
                   card(section("About the map"), label(
                       "Level at every point when all active speakers and subwoofers play this frequency. Dark areas "
                       "are nulls that no EQ can fix: move the seat or the subwoofer. It uses the same modal model "
                       "as the bass response.", "Hint", wrap=True)))

    def _from_spin(self, v: float):
        self.slider.blockSignals(True)
        self.slider.setValue(round(v * 10))
        self.slider.blockSignals(False)
        self.changed.emit()

    def set_max(self, f: float):
        self.freq.setMaximum(f)
        self.slider.setMaximum(int(f * 10))


# ===================================================================== sound waves

class WaveView(QWidget):
    """Transport row (play, position, speed) and the pressure at the listener."""
    play_clicked = Signal()
    frame_changed = Signal(int)

    def __init__(self):
        super().__init__()
        self.play = QPushButton(icon("play", theme.T.accent_ink), " Play")
        self.play.setObjectName("Primary")
        self.play.setMinimumWidth(130)
        self.play.setToolTip("Send the sound through the room (Space)")
        self.play.setShortcut("Space")
        self.play.clicked.connect(self.play_clicked)
        self.pos = _slider(0, 0)
        self.pos.valueChanged.connect(self.frame_changed)
        self.time = label("", "Mono")
        self.time.setMinimumWidth(70)
        self.speed = combo([(0.25, "Very slow"), (0.5, "Slow"), (1.0, "Normal"), (2.0, "Fast")], 0.5)
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(self.play)
        row.addWidget(self.pos, 1)
        row.addWidget(self.time)
        row.addWidget(self.speed)
        self.plot = pg.PlotWidget()
        self.note = label("Press Play to send a sound through the room.", "Hint", wrap=True)
        self.cursor = pg.InfiniteLine(0, angle=90)
        _view(self, (card(row, section("Sound pressure at the listener"), self.plot, self.note), 1))
        self.set_ready(False)
        self.apply_theme()

    def apply_theme(self):
        style_plot(self.plot, "Time (ms)", "Pressure re 1 m")
        self.cursor.setPen(pg.mkPen(theme.T.warn, width=2))
        self.set_state("play")

    def set_state(self, state: str):
        """play, pause or busy"""
        text = {"play": " Play", "pause": " Pause", "busy": " Stop"}[state]
        self.play.setText(text)
        self.play.setIcon(icon("stop" if state == "busy" else state, theme.T.accent_ink))

    def set_ready(self, on: bool):
        self.pos.setEnabled(on)
        if not on:
            self.time.setText("")

    def show_result(self, t, curves, note: str):
        self.plot.clear()
        self.note.setText(note)
        for i, (name, y) in enumerate(curves):
            self.plot.plot(t * 1000, y, pen=pg.mkPen(theme.T.curves[i % len(theme.T.curves)], width=1.6))
        self.plot.addItem(self.cursor)
        self.plot.setXRange(0, t[-1] * 1000, padding=0.01)

    def set_time(self, ms: float):
        self.cursor.setValue(ms)
        self.time.setText(f"{ms:5.1f} ms")


class WaveControls(_Controls):
    sound_changed = Signal()       # needs a new calculation
    look_changed = Signal()

    def __init__(self):
        super().__init__()
        self.signal = combo([("pulse", "Pulse"), ("tone", "Steady tone")], "pulse")
        self.freq = spin(700, 30, 2000, 50, 0, " Hz")
        self.length = spin(30, 5, 300, 5, 0, " ms")
        self.source = combo([], "")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.hide()
        self.status = label("", "Hint", wrap=True)
        self.signal.currentIndexChanged.connect(self._signal_changed)
        self.freq.valueChanged.connect(lambda _: self.sound_changed.emit())
        self.length.valueChanged.connect(lambda _: self.sound_changed.emit())
        self.source.currentIndexChanged.connect(lambda _: self.sound_changed.emit())
        self.look = combo([("cloud", "Cloud of dots"), ("planes", "Slices")], "cloud")
        self.look.currentIndexChanged.connect(self._look)
        self.planes = [QCheckBox(t) for t in ("Across (at the listener)", "Along (at the listener)",
                                              "Floor plan (ear height)")]
        for i, c in enumerate(self.planes):
            c.setChecked(i == 2)
            c.setVisible(False)
            c.toggled.connect(self.look_changed)
        self._wrap(
            card(section("Sound"), fields([("Sound", self.signal), ("Frequency up to", self.freq),
                                           ("Length", self.length), ("Source", self.source)], 2),
                 self.bar, self.status),
            card(section("Show as"), self.look, *self.planes),
            card(section("About the simulation"), label(
                "Solves the wave equation in the whole room (FDTD), with slopes and with walls that absorb "
                "according to their material. Orange is overpressure and blue is underpressure. The brightness "
                "follows the sound as it fades, so late sound looks as strong as early sound. Twice the frequency "
                "takes about 16 times longer.", "Hint", wrap=True)))

    def _signal_changed(self, _):
        pulse = self.signal.currentData() == "pulse"
        for w, v in ((self.freq, 700 if pulse else 60), (self.length, 30 if pulse else 150)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.sound_changed.emit()

    def _look(self, _):
        for c in self.planes:
            c.setVisible(self.look.currentData() == "planes")
        self.look_changed.emit()

    def set_busy(self, on: bool):
        self.bar.setVisible(on)


# ===================================================================== reflections

class RaysView(QWidget):
    selected = Signal(int)

    def __init__(self):
        super().__init__()
        self.info = label("", "Mono")
        self.plot = pg.PlotWidget()
        self.plot.setMinimumHeight(130)
        self.table = table(["Delay", "Level", "Detour", "Surfaces", "Source"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._sel)
        h = QHBoxLayout()
        h.addWidget(self.plot, 1)
        h.addWidget(self.table, 1)
        _view(self, (card(section("Reflections at the listener", self.info), h), 1))
        self.apply_theme()

    def apply_theme(self):
        style_plot(self.plot, "Time after the direct sound (ms)", "dB re direct sound")

    def _sel(self):
        rows = self.table.selectionModel().selectedRows()
        self.selected.emit(rows[0].row() if rows else -1)

    def fill(self, ps, note: str = ""):
        """ps: paths, with the direct sound as reference."""
        self.plot.clear()
        t = self.table
        t.blockSignals(True)
        t.setRowCount(len(ps))
        self.info.setText(note)
        t.setColumnHidden(4, len({p.source for p in ps}) < 2)
        if ps:
            ref = next((p for p in ps if p.order == 0), ps[0])
            floor = min(-30.0, min(p.level_db - ref.level_db for p in ps) - 3)
            for i, p in enumerate(ps):
                dt, dl = p.time_ms - ref.time_ms, p.level_db - ref.level_db
                col = order_color(p.order)
                self.plot.plot([dt, dt], [floor, dl], pen=pg.mkPen(col, width=2.5))
                self.plot.plot([dt], [dl], pen=None, symbol="o", symbolSize=8, symbolBrush=col, symbolPen=None)
                cells = (f"{dt:+.1f} ms", f"{dl:+.1f} dB", f"{p.distance - ref.distance:+.2f} m",
                         " → ".join(p.surfaces) or "Direct sound", p.source)
                for c, txt in enumerate(cells):
                    it = ro_item(txt, mono=c < 3, align_right=c < 3)
                    if c == 3:
                        it.setForeground(QColor(col))
                    t.setItem(i, c, it)
            self.plot.setYRange(floor, 5, padding=0)
        t.blockSignals(False)


def order_color(order: int) -> str:
    return (theme.T.ink, theme.T.accent, theme.T.warn, theme.T.k_sub)[min(order, 3)]


class RaysControls(_Controls):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.source = combo([], "")
        self.listener = combo([], "")
        self.order = combo([(1, "1 bounce"), (2, "2 bounces"), (3, "3 bounces")], 1)
        self.window = spin(30, 2, 200, 5, 0, " ms")
        for w in (self.source, self.listener, self.order):
            w.currentIndexChanged.connect(lambda _: self.changed.emit())
        self.window.valueChanged.connect(lambda _: self.changed.emit())
        self.advice = label("", "Hint", wrap=True)
        self._wrap(
            card(section("Paths"), fields([("Source", self.source), ("Listener", self.listener),
                                           ("Up to", self.order), ("Within", self.window)], 2)),
            card(section("Strongest reflections"), self.advice),
            card(section("About reflections"), label(
                "Exact mirror paths, including slopes. The level counts distance and absorption at 1 kHz, "
                "not the speaker's directivity. Select a row to highlight the path in 3D; the points where it "
                "bounces are where an absorber or diffuser does the most.", "Hint", wrap=True)))


# ===================================================================== impulse response

class IRView(QWidget):
    GRAPHS = (("decay", "Bass decay over time"), ("freq", "Frequency response"), ("ir", "Impulse response"))

    def __init__(self):
        super().__init__()
        self.graph = combo(self.GRAPHS, "decay")
        self.graph.currentIndexChanged.connect(lambda i: self.stack.setCurrentIndex(i))
        self.decay, self.freq, self.ir = (pg.PlotWidget() for _ in range(3))
        self.img = pg.ImageItem()
        self.decay.addItem(self.img)
        self.bar = pg.ColorBarItem(values=(-40, 0), colorMap=pg.colormap.get("inferno"), label="dB", interactive=False)
        self.bar.setImageItem(self.img, insert_in=self.decay.getPlotItem())
        self.freq.setLogMode(x=True, y=False)
        self.stack = QStackedWidget()
        for p in (self.decay, self.freq, self.ir):
            p.setMinimumHeight(130)
            self.stack.addWidget(p)
        self.table = table(["Hz", *[str(b) if b < 1000 else f"{b // 1000}k" for b in METRIC_BANDS]])
        self.table.setObjectName("Dense")
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.note = label("Calculate the impulse response, or choose a measurement that has one.", "Hint", wrap=True)
        h = QHBoxLayout()
        h.addWidget(self.stack, 1)
        h.addWidget(self.table, 1)
        _view(self, (card(section("Impulse response", self.graph), h, self.note), 1))
        self.apply_theme()

    def apply_theme(self):
        style_plot(self.decay, "Frequency (Hz)", "Time (ms)")
        style_plot(self.freq, "Frequency (Hz)", "Level (dB)")
        style_plot(self.ir, "Time (ms)", "Level (dB)")
        self.freq.getAxis("bottom").setTicks([[(math.log10(f), f"{f // 1000}k" if f >= 1000 else str(f))
                                               for f in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)], []])

    def clear(self, note: str):
        self.img.clear()
        self.freq.clear()
        self.ir.clear()
        self.table.setRowCount(0)
        self.note.setText(note)

    def fill(self, decay, curves, ir, fs, vals, note: str):
        """curves: (f, dB, colour, dashed)."""
        self.note.setText(note)
        t, f, Z = decay
        self.img.setImage(Z.T, autoLevels=False)
        x0, x1 = math.log10(f[0]), math.log10(f[-1])
        self.img.setRect(QRectF(x0, 0, x1 - x0, t[-1] * 1000))
        self.bar.setLevels((-40, 0))
        self.decay.getAxis("bottom").setTicks([[(math.log10(v), str(v)) for v in (20, 30, 40, 50, 70, 100, 150, 200, 300)
                                                if v <= f[-1]], []])
        self.decay.setXRange(x0, x1, padding=0)
        self.decay.setYRange(0, t[-1] * 1000, padding=0)
        self.freq.clear()
        for cf, cy, col, dashed in curves:
            self.freq.plot(cf, cy, pen=pg.mkPen(col, width=1.6, style=Qt.DashLine if dashed else Qt.SolidLine))
        self.freq.setXRange(math.log10(20), math.log10(20000), padding=0.01)
        self.ir.clear()
        n = max(int(fs / 2000), 1)                 # peak level in half-millisecond blocks
        a = np.abs(ir[: len(ir) // n * n]).reshape(-1, n).max(axis=1)
        self.ir.plot(np.arange(len(a)) * n / fs * 1000, 20 * np.log10(a / a.max() + 1e-6),
                     pen=pg.mkPen(theme.T.accent, width=1.2))
        self.ir.setYRange(-70, 3, padding=0)
        self.table.setRowCount(len(METRICS))
        for r, (name, unit) in enumerate(METRICS):
            self.table.setItem(r, 0, ro_item(f"{name} ({unit})"))
            for c, v in enumerate(vals[name]):
                txt = "–" if not np.isfinite(v) else f"{v:.2f}" if unit == "s" else f"{v:.0f}" if unit in ("%", "ms") \
                    else f"{v:+.1f}"
                self.table.setItem(r, c + 1, ro_item(txt, mono=True, align_right=True))


class IRControls(_Controls):
    run = Signal()
    shown_changed = Signal()
    choose_sound = Signal()
    listen = Signal(bool)          # True = in the room, False = the dry sound
    silence = Signal()
    save = Signal()

    def __init__(self):
        super().__init__()
        self.source = combo([(ALL, "All active sources")], ALL)
        self.listener = combo([], "")
        self.fc = spin(300, 120, 600, 20, 0, " Hz")
        self.scatter = spin(15, 0, 90, 5, 0, " %")
        self.button = QPushButton(icon("impulse", theme.T.accent_ink), " Calculate")
        self.button.setObjectName("Primary")
        self.button.clicked.connect(self.run)
        self.status = label("", "Hint", wrap=True)
        self.shown = combo([("", "Simulation")], "")
        self.shown.currentIndexChanged.connect(lambda _: self.shown_changed.emit())
        self.sound = label("Built-in test sound", "Mono", wrap=True)
        pick = QPushButton(icon("file"), " Choose a sound file…")
        pick.clicked.connect(self.choose_sound)
        self.wet = QPushButton(icon("play"), " Hear it in the room")
        self.wet.clicked.connect(lambda: self.listen.emit(True))
        dry = QPushButton(icon("play"), " Hear the original")
        dry.clicked.connect(lambda: self.listen.emit(False))
        stop = QPushButton(icon("stop"), " Stop")
        stop.clicked.connect(self.silence)
        self.export = QPushButton(icon("save"), " Save as WAV…")
        self.export.clicked.connect(self.save)
        row = QHBoxLayout()
        row.addWidget(stop)
        row.addWidget(self.export)
        self._wrap(
            card(section("Calculation"), fields([("Source", self.source), ("Listener", self.listener),
                                                 ("Waves below", self.fc), ("Scattering", self.scatter)], 2),
                 self.button, self.status),
            card(section("Show"), fields([("Impulse response from", self.shown)], 1)),
            card(section("Listen"), self.sound, pick, self.wet, dry, row,
                 label("Best with headphones. One channel, without the direction of the sound.", "Hint", wrap=True)),
            card(section("The measures"), label(
                "<b>EDT, T20, T30</b> reverberation time from different parts of the decay. <b>C50, D50</b> how "
                "clear speech is, <b>C80</b> how clear music is (higher = clearer). <b>Ts</b> centre of gravity of "
                "the sound in time. ISO 3382.", "Hint", wrap=True)))
