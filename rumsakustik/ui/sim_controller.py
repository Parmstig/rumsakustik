"""Connects the simulation views to the project: runs the calculations and draws in the 3D view."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QFileDialog, QMessageBox

from .. import impulse, rays, wave
from ..measurements import smooth
from ..modes import pressure_field
from ..reverb import BANDS, band_alphas
from . import theme
from .measurements_panel import plot_range
from .simulation import (
    ALL, IRControls, IRView, MapControls, MapView, RaysControls, RaysView, Task, WaveControls, WaveView, order_color,
    refill,
)

STALE = "The room or its objects have changed. Calculate again to update."
FRAME_MS = 33
FRAME_STEP = 2          # stored frames per picture at normal speed
CLOUD_DOTS = 60_000
WAVE_COLORS = "RdBu_r"
WAVE_OPACITY = [0.97, 0.9, 0.55, 0.12, 0.55, 0.9, 0.97]


def cloud_points(room, n: int) -> np.ndarray:
    """About n evenly but irregularly spread points inside the room."""
    size = np.array([room.L, room.W, room.H])
    h = (size.prod() / n) ** (1 / 3)
    axes = [(np.arange(max(int(s / h), 1)) + 0.5) * s / max(int(s / h), 1) for s in size]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    pts = pts + np.random.default_rng(0).uniform(-0.45, 0.45, pts.shape) * h
    return pts[room.contains(pts, tol=-0.01)]


class SimController(QObject):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.map_view, self.map_ctl = MapView(), MapControls()
        self.wave_view, self.wave_ctl = WaveView(), WaveControls()
        self.rays_view, self.rays_ctl = RaysView(), RaysControls()
        self.ir_view, self.ir_ctl = IRView(), IRControls()
        self.tasks: list[Task] = []
        self.wave: wave.WaveResult | None = None
        self.wave_curves: list[tuple[str, np.ndarray]] = []
        self.wave_scale = np.array([])
        self.wave_shown = False
        self.frame_pos = 0.0
        self.wave_task: Task | None = None
        self.cloud = np.empty((0, 3))
        self.paths: list[rays.Path] = []
        self.ir: impulse.ImpulseResponse | None = None
        self.sound = impulse.test_sound()
        self.ir_shown_key = None

        self.timer = QTimer(self, interval=FRAME_MS, timeout=self._advance)
        self.map_ctl.changed.connect(self.update_map)
        self.wave_ctl.sound_changed.connect(self.forget_wave)
        self.wave_view.play_clicked.connect(self.play_clicked)
        self.wave_view.frame_changed.connect(self._show_frame)
        self.wave_ctl.look_changed.connect(self._wave_overlay)
        self.rays_ctl.changed.connect(self.update_rays)
        self.rays_view.selected.connect(lambda _: self._draw_paths())
        self.ir_ctl.run.connect(self.run_ir)
        self.ir_ctl.shown_changed.connect(self.show_ir)
        self.ir_ctl.choose_sound.connect(self.choose_sound)
        self.ir_ctl.listen.connect(self.listen)
        self.ir_ctl.silence.connect(self.silence)
        self.ir_ctl.save.connect(self.save_wav)

    # ---------------------------------------------------------------- shared

    def active(self, name: str) -> bool:
        """Is the tab with this view the visible one?"""
        return self.win.tabs.currentWidget() is getattr(self, f"{name}_view")

    def source_objects(self, key: str = ALL):
        return [(i, o) for i, o in enumerate(self.win.project.objects)
                if o.kind in ("speaker", "subwoofer") and o.active and key in (ALL, str(i))]

    def listener(self, key: str):
        ls = self.listeners()
        return next((o for i, o in ls if str(i) == key), ls[0][1] if ls else None)

    def listeners(self):
        return [(i, o) for i, o in enumerate(self.win.project.objects) if o.kind == "listener" and o.active]

    @staticmethod
    def as_source(o):
        from ..modes import Source
        return Source(o.pos, o.gain_db, o.delay_ms, o.invert)

    def alphas(self, freq: float) -> dict[str, float]:
        """Absorption per surface at freq. In the bass it is scaled to the RT60 chosen for the bass."""
        by_band = band_alphas(self.win.poly.faces, self.win.project.acoustics)
        band = min(BANDS, key=lambda b: abs(math.log(b / freq)))
        k = self.bass_scale() if band == BANDS[0] else 1.0
        return {key: min(a * k, 0.95) for key, a in by_band[band].items()}

    def bass_scale(self) -> float:
        p, res = self.win.project, self.win.reverb_res
        if p.bass_rt60 is None or res is None:
            return 1.0
        # Eyring: the logarithm of (1 - α) is what scales with 1/RT60
        a = res.mean_alpha[0]
        target = 1 - (1 - a) ** (res.eyring[0] / p.bass_rt60)
        return float(target / max(a, 1e-3))

    def start(self, fn, done, on_progress=None):
        t = Task(fn)
        t.done.connect(done)
        if on_progress:
            t.progress.connect(on_progress)
        t.finished.connect(lambda t=t: self.tasks.remove(t))
        self.tasks.append(t)
        t.start()
        return t

    def cancel(self):
        for t in self.tasks:
            t.cancelled = True

    def shutdown(self):
        self.timer.stop()
        self.silence()
        self.cancel()
        for t in list(self.tasks):
            t.wait(20000)

    def model_changed(self):
        """Room, surfaces or objects changed."""
        if self.win.poly is None:
            return
        srcs = [(str(i), o.name) for i, o in self.source_objects()]
        lis = [(str(i), o.name) for i, o in self.listeners()]
        refill(self.ir_ctl.source, [(ALL, "All active sources"), *srcs])
        # one source at a time gives the clearest picture, so the first one is the default
        speakers = sorted(self.source_objects(), key=lambda x: x[1].kind != "speaker")
        refill(self.wave_ctl.source, [*((str(i), o.name) for i, o in speakers), (ALL, "All active sources")]
               if srcs else [])
        refill(self.rays_ctl.source, [*srcs, (ALL, "All active sources")] if srcs else [])
        refill(self.rays_ctl.listener, lis)
        refill(self.ir_ctl.listener, lis)
        self.forget_wave()
        if self.ir is not None:
            self.ir_ctl.status.setText(STALE)
        if self.active("map"):
            self.update_map()
        if self.active("rays"):
            self.update_rays()

    def modes_ready(self, ms):
        self.map_ctl.set_max(max(float(ms.freqs.max()) / 1.25, 20))
        if self.active("map"):
            self.update_map()

    def measurements_changed(self):
        ms = [m for m in self.win.project.measurements if m.has_ir]
        refill(self.ir_ctl.shown, [("", "Simulation"), *[(m.id, f"{m.name} (measured)") for m in ms]])
        self.show_ir()

    def tab_changed(self, _):
        self.pause()
        self.win.clear_mode()
        if self.active("map"):
            self.update_map()
        elif self.active("wave"):
            self._wave_overlay()
        elif self.active("rays"):
            self.update_rays()
        elif self.active("ir"):
            self.show_ir()

    def overlay_hidden(self):
        self.pause()
        self.wave_shown = False

    def apply_theme(self):
        for v in (self.map_view, self.wave_view, self.rays_view, self.ir_view):
            v.apply_theme()
        self.ir_shown_key = None
        self.tab_changed(None)

    # ---------------------------------------------------------------- pressure map

    def update_map(self):
        if not self.active("map"):
            return
        w = self.win
        srcs = [self.as_source(o) for _, o in self.source_objects()]
        ls = self.listeners()
        if w.modes is None or w.modes_stale or not srcs:
            self.map_view.show_map(None, None, [], 0, "", "Calculate the room modes first (F5)." if srcs else
                                   "Add at least one active speaker or subwoofer.")
            w.view.clear_overlay()
            return
        ms, f = w.modes, self.map_ctl.freq.value()
        g = ms.grid
        field = np.full(g.inside.size, np.nan, dtype=np.float32)
        field[g.inside] = pressure_field(ms, srcs, f, w.bass_rt())
        vol = field.reshape(g.dims)
        r = w.project.room
        c = ls[0][1].pos if ls else (r.L / 2, r.W / 2, min(1.1, r.H / 2))
        idx = tuple(int(np.clip(c[a] / g.spacing[a], 0, g.dims[a] - 1)) for a in range(3))
        planes = [np.take(vol, idx[a], axis=a) for a in range(3)]
        top = math.ceil(float(np.nanpercentile(field, 99.5)) / 3) * 3
        self.map_view.show_map(planes[2], r, w.project.objects, top, f"{f:.1f} Hz · height {c[2]:.2f} m",
                               "Floor plan at the first listener's ear height. The scale covers 30 dB.")
        w.view.show_planes(g, idx, (1, 2), "inferno", (top - 30, top), "dB", 0.9)
        w.view.update_planes([np.nan_to_num(p, nan=top - 30) for p in planes], f"PRESSURE  {f:.1f} Hz")
        lines = []
        for _, o in ls:
            j = tuple(int(np.clip(o.pos[a] / g.spacing[a], 0, g.dims[a] - 1)) for a in range(3))
            lines.append(f"{o.name[:18]:<18} {vol[j]:+5.1f} dB".replace(" ", "&nbsp;"))
        self.map_ctl.levels.setText("<br>".join(lines) or "No active listener")

    # ---------------------------------------------------------------- waves

    def play_clicked(self):
        """The one button: calculates when needed, then plays; pauses or stops when running."""
        if self.wave_task is not None:
            self.wave_task.cancelled = True
        elif self.timer.isActive():
            self.pause()
        elif self.wave is None:
            self.run_wave()
        else:
            self.play()

    def play(self):
        if self.wave_view.pos.value() >= self.wave_view.pos.maximum():
            self.wave_view.pos.setValue(0)
        self.frame_pos = float(self.wave_view.pos.value())
        if not self.wave_shown:
            self._wave_overlay()
        self.timer.start()
        self.wave_view.set_state("pause")

    def pause(self):
        self.timer.stop()
        if self.wave_task is None:
            self.wave_view.set_state("play")

    def forget_wave(self):
        """The sound, the room or the objects changed: the next Play calculates again."""
        if self.wave_task is not None:
            self.wave_task.cancelled = True
        self.pause()
        if self.wave is None:
            return
        self.wave = None
        self.wave_view.set_ready(False)
        self.wave_ctl.status.setText("Changed. Press Play to calculate again.")
        if self.wave_shown:
            self.wave_shown = False
            self.win.view.clear_overlay()

    def run_wave(self):
        w, ctl = self.win, self.wave_ctl
        srcs = [self.as_source(o) for _, o in self.source_objects(ctl.source.currentData() or ALL)]
        ls = [o for _, o in self.listeners()]
        if not srcs or w.poly is None:
            ctl.status.setText("Add at least one active speaker or subwoofer.")
            return
        room, poly = copy.deepcopy(w.project.room), w.poly
        f, dur, kind = ctl.freq.value(), ctl.length.value() / 1000, ctl.signal.currentData()
        alphas = self.alphas(f)
        centre = ls[0].pos if ls else (room.L / 2, room.W / 2, min(1.1, room.H / 2))
        rcv = [o.pos for o in ls]
        # a low tone needs few cells per wavelength, but the picture needs a fair resolution
        fgrid = f if kind == "pulse" else max(f, 250)
        cloud = cloud_points(room, CLOUD_DOTS)

        def work(progress):
            wg = wave.wave_grid(room, poly, alphas, fgrid, ppw=10)
            sig = wave.pulse(f, wg.dt) if kind == "pulse" else wave.tone(f, dur, wg.dt)
            return cloud, wave.simulate(wg, [(s.pos, wave.drive(s, sig, wg.dt)) for s in srcs], rcv, dur,
                                        planes=centre, frame_dt=max(1.25e-4, dur / 600), progress=progress,
                                        cloud=cloud)

        ctl.bar.setValue(0)
        ctl.set_busy(True)
        ctl.status.setText("Calculating…")
        self.wave_names = [o.name for o in ls]
        self.wave_task = self.start(work, self._wave_done, lambda x: ctl.bar.setValue(int(100 * x)))
        self.wave_view.set_state("busy")

    def _wave_done(self, out, err):
        ctl, view = self.wave_ctl, self.wave_view
        cancelled = self.wave_task is not None and self.wave_task.cancelled
        self.wave_task = None
        ctl.set_busy(False)
        view.set_state("play")
        if out is None or cancelled:
            ctl.status.setText(err or "Stopped.")
            return
        self.cloud, res = out
        self.wave = res
        peak = np.abs(res.cloud).max(axis=1)
        rms = np.sqrt(np.mean(res.cloud**2, axis=1))
        # brightness per frame: follows the sound as it spreads and fades, without flicker
        level = np.minimum(peak, 4 * rms) + 1e-9
        k = min(9, len(level))
        self.wave_scale = np.convolve(np.pad(level, k // 2, mode="edge"), np.ones(k) / k, "valid")[: len(level)]
        n = int(np.prod(res.wg.grid.dims))
        ctl.status.setText(f"{n / 1000:,.0f} thousand cells of {res.wg.grid.spacing.mean() * 100:.1f} cm · "
                           f"{len(res.t)} time steps")
        view.show_result(res.t, list(zip(self.wave_names, res.receivers)),
                         " · ".join(self.wave_names) if self.wave_names else "No active listener.")
        view.pos.blockSignals(True)
        view.pos.setRange(0, len(res.frames_t) - 1)
        view.pos.setValue(0)
        view.pos.blockSignals(False)
        view.set_ready(True)
        if self.active("wave"):
            self.play()

    def _wave_overlay(self):
        if self.wave is None or not self.active("wave"):
            return
        if self.wave_ctl.look.currentData() == "cloud":
            r = self.win.project.room
            self.win.view.show_cloud(self.cloud, 0.17 * (r.L * r.W * r.H / CLOUD_DOTS) ** (1 / 3))
        else:
            which = [a for a, c in enumerate(self.wave_ctl.planes) if c.isChecked()]
            self.win.view.show_planes(self.wave.wg.grid, self.wave.index, which, WAVE_COLORS, (-1, 1), "Pressure",
                                      WAVE_OPACITY)
        self.wave_shown = True
        self._show_frame(self.wave_view.pos.value())

    def _advance(self):
        last = self.wave_view.pos.maximum()
        self.frame_pos = min(self.frame_pos + self.wave_view.speed.currentData() * FRAME_STEP, last)
        self.wave_view.pos.setValue(int(self.frame_pos))
        if self.frame_pos >= last:
            self.pause()

    def _show_frame(self, i: int):
        if self.wave is None or i >= len(self.wave.frames_t):
            return
        if not self.wave_shown:
            self._wave_overlay()
            return
        ms = self.wave.frames_t[i] * 1000
        self.wave_view.set_time(ms)
        text = f"TIME  {ms:5.1f} ms"
        if self.wave_ctl.look.currentData() == "cloud":
            self.win.view.update_cloud(self.wave.cloud[i] / self.wave_scale[i], text)
        else:
            self.win.view.update_planes([p[i] / self.wave_scale[i] for p in self.wave.frames], text)

    # ---------------------------------------------------------------- reflections

    def update_rays(self):
        if not self.active("rays") or self.win.poly is None:
            return
        ctl = self.rays_ctl
        srcs = self.source_objects(ctl.source.currentData() or ALL)
        o = self.listener(ctl.listener.currentData())
        if not srcs or o is None:
            self.paths = []
            self.rays_view.fill([], "Add an active speaker and an active listener.")
            self.win.view.clear_overlay()
            return
        alphas = band_alphas(self.win.poly.faces, self.win.project.acoustics)[1000]
        ps = []
        for _, s in srcs:
            ps += rays.paths(self.win.poly, s.pos, o.pos, alphas, ctl.order.currentData(), s.gain_db, s.name,
                             s.delay_ms)
        ps.sort(key=lambda p: p.time_ms)
        if ps:
            ref = next((p for p in ps if p.order == 0), ps[0])
            ps = [p for p in ps if p.time_ms <= ref.time_ms + ctl.window.value()]
            top = sorted((p for p in ps if p.order), key=lambda p: -p.level_db)[:4]
            ctl.advice.setText("<br>".join(
                f"<b>{' → '.join(p.surfaces)}</b> {p.level_db - ref.level_db:+.1f} dB, "
                f"{p.time_ms - ref.time_ms:.1f} ms after the direct sound" for p in top) or "None in this time.")
        self.paths = ps
        self.rays_view.fill(ps, f"{len(ps)} paths")
        self._draw_paths()

    def _draw_paths(self):
        if not self.active("rays"):
            return
        rows = self.rays_view.table.selectionModel().selectedRows()
        self.win.view.show_paths(self.paths, [order_color(p.order) for p in self.paths],
                                 rows[0].row() if rows else -1)

    # ---------------------------------------------------------------- impulse response

    def run_ir(self):
        w, ctl = self.win, self.ir_ctl
        srcs = [(self.as_source(o), o.kind == "subwoofer") for _, o in self.source_objects(ctl.source.currentData())]
        o = self.listener(ctl.listener.currentData())
        if not srcs or o is None or w.poly is None:
            ctl.status.setText("Add an active speaker and an active listener.")
            return
        room, poly, ac = copy.deepcopy(w.project.room), w.poly, copy.deepcopy(w.project.acoustics)
        rt = max([*w.reverb_res.eyring, w.bass_rt()])
        dur = float(np.clip(1.3 * rt, 0.4, 4.0))
        args = dict(fc=ctl.fc.value(), scattering=ctl.scatter.value() / 100, bass_scale=self.bass_scale())
        ctl.button.setEnabled(False)
        ctl.status.setText("Calculating waves and rays. This takes from a few seconds up to a minute…")
        self.start(lambda progress: impulse.impulse_response(room, poly, ac, srcs, o.pos, dur, progress=progress,
                                                             **args), self._ir_done)

    def _ir_done(self, res, err):
        self.ir_ctl.button.setEnabled(True)
        if res is None:
            self.ir_ctl.status.setText(err)
            return
        self.ir = res
        self.ir_ctl.status.setText(f"{len(res.ir) / res.fs:.1f} s. {res.note}")
        self.ir_shown_key = None
        self.ir_ctl.shown.setCurrentIndex(0)
        self.show_ir()

    def current_ir(self):
        """(impulse response, sample rate, measurement or None) that is chosen for display."""
        key = self.ir_ctl.shown.currentData()
        if key:
            m = next((m for m in self.win.project.measurements if m.id == key), None)
            if m is not None and m.has_ir:
                return m.ir, m.ir_fs, m
        return (self.ir.ir, self.ir.fs, None) if self.ir else (None, 0, None)

    def show_ir(self):
        if not self.active("ir"):
            return
        ir, fs, m = self.current_ir()
        ready = ir is not None
        self.ir_ctl.wet.setEnabled(ready)
        self.ir_ctl.export.setEnabled(ready)
        if not ready:
            self.ir_shown_key = None
            self.ir_view.clear("Calculate the impulse response, or choose a measurement that has one.")
            return
        key = (id(ir), tuple(x.id for x in self.win.visible_measurements()))
        if key == self.ir_shown_key:
            return
        self.ir_shown_key = key
        f, y = impulse.response(ir, fs)
        f, y = smooth(f, y, 12)
        if m is not None and m.valid:
            sel = (f >= m.valid[0]) & (f <= m.valid[1])
            f, y = f[sel], y[sel]
        vals = impulse.metrics(ir, fs, measured=m is not None, valid=m.valid if m else None)
        curves = [(f, y, theme.T.accent, False)]
        note = "Measured impulse response." if m else (self.ir.note or "Simulated impulse response.")
        if m is None:
            for x in self.win.visible_measurements():
                mf, my = plot_range(x)
                if len(mf) < 10:
                    continue
                mf, my = smooth(mf, my, 12)
                # match in the midrange, or in the bass for measurements of subwoofers
                bands = [(mf > lo) & (mf < hi) for lo, hi in ((200, 2000), (30, 120))]
                lev = [my[b].mean() if b.sum() > 5 else -np.inf for b in bands]
                lo, hi = (200, 2000) if lev[0] > lev[1] - 15 else (30, 120)
                if np.isfinite(max(lev)):
                    b = (f > lo) & (f < hi)
                    curves.append((mf, my - lev[lo == 30] + y[b].mean(), theme.meas_color(x.color), True))
            if len(curves) > 1:
                note += " Shown measurements are dashed and level matched."
        self.ir_view.fill(impulse.decay_map(ir, fs), curves, ir, fs, vals, note)

    # ---------------------------------------------------------------- listening

    def choose_sound(self):
        store = self.win.store
        path, _ = QFileDialog.getOpenFileName(self.win, "Choose a sound file", store.get_setting("sound_dir")
                                              or str(Path.home()), "Sound (*.wav *.flac *.ogg *.mp3 *.aiff)")
        if not path:
            return
        store.set_setting("sound_dir", str(Path(path).parent))
        try:
            self.sound = impulse.load_audio(path)
        except Exception as e:  # soundfile raises its own error types
            QMessageBox.warning(self.win, "Sound file", f"Could not read the file: {e}")
            return
        self.ir_ctl.sound.setText(Path(path).name + " (first minute)" * (len(self.sound) >= 60 * impulse.FS))

    def _wet(self):
        ir, fs, _ = self.current_ir()
        if ir is None:
            return None
        if round(fs) != impulse.FS:
            from scipy.signal import resample_poly
            g = math.gcd(round(fs), impulse.FS)
            ir = resample_poly(ir, impulse.FS // g, round(fs) // g)
        return impulse.auralise(self.sound, np.asarray(ir, dtype=float))

    def listen(self, room: bool):
        y = self._wet() if room else impulse.normalise(self.sound)
        if y is None:
            return
        try:
            import sounddevice as sd
            sd.play(y.astype(np.float32), impulse.FS)
        except Exception as e:  # PortAudio missing or no sound card
            QMessageBox.warning(self.win, "Playback", f"Could not play the sound: {e}<br><br>Save it as WAV instead.")

    def silence(self):
        import sys
        if "sounddevice" in sys.modules:
            sys.modules["sounddevice"].stop()

    def save_wav(self):
        y = self._wet()
        if y is None:
            return
        path, _ = QFileDialog.getSaveFileName(self.win, "Save as WAV", str(Path.home() / "room.wav"), "WAV (*.wav)")
        if path:
            import soundfile as sf
            sf.write(path if path.lower().endswith(".wav") else path + ".wav", y, impulse.FS, subtype="PCM_24")
            self.win.statusBar().showMessage(f"Saved {Path(path).name}", 4000)
