"""The main window.

Layout (inspired by REW):
  menu bar
  large toolbar with icons and text
  left panel: Objects (cards + properties) · Room · Surfaces · Equipment
  centre: key figures, the 3D view and the analysis tabs
  right panel: controls for the selected analysis tab
  status bar
"""

from __future__ import annotations

import copy
import math
import sys

import numpy as np
from PySide6.QtCore import QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QDockWidget, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QSplitter, QStackedWidget, QTabWidget, QToolBar,
    QToolButton, QVBoxLayout, QWidget,
)

from ..measurements import IMPORT_FILTER, ImportResult, import_file, smooth
from ..modes import ModeSet, Source, compute_modes, modal_response
from ..project import Project, Store, example_project
from ..reverb import ReverbResult, reverb
from . import theme
from .sim_controller import SimController
from .analysis import BassControls, BassView, ModeControls, ModesView, ReverbControls, ReverbView
from .common import Stat, icon, label
from .equipment_panel import EquipmentPanel
from .measurements_panel import ImportDialog, MeasControls, MeasView, plot_range
from .objects_panel import ObjectsPanel
from .room_panel import RoomPanel, SurfacesPanel
from .view3d import VIEWS, View3D

TABS = (("bass", "Bass response"), ("modes", "Modes"), ("map", "Pressure map"), ("wave", "Sound waves"),
        ("rays", "Reflections"), ("impulse", "Impulse response"), ("reverb", "Reverberation"),
        ("measurement", "Measurements"))
TAB_BASS, TAB_MODES, TAB_MAP, TAB_WAVE, TAB_RAYS, TAB_IR, TAB_REVERB, TAB_MEAS = range(8)


class ModeWorker(QThread):
    done = Signal(int, object, str)

    def __init__(self, gen, room, fmax, quality, volume):
        super().__init__()
        self.args = (gen, room, fmax, quality, volume)

    def run(self):
        gen, room, fmax, quality, volume = self.args
        try:
            self.done.emit(gen, compute_modes(room, fmax, quality, volume), "")
        except Exception as e:  # shown in the interface
            self.done.emit(gen, None, str(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.store = Store()
        self.project = self._initial_project()
        self.poly = None
        self.reverb_res: ReverbResult | None = None
        self.modes: ModeSet | None = None
        self.modes_stale = True
        self.gen = 0
        self.workers: list[ModeWorker] = []
        self.dirty = False
        self.selected_mode: int | None = None
        self.action_icons: dict[str, str] = {}

        self.setWindowTitle("Rumsakustik")
        self.resize(1680, 980)
        self.setDockNestingEnabled(True)
        self.setAcceptDrops(True)
        self.sim = SimController(self)

        self._build_actions()
        self._build_menus()
        self._build_main_toolbar()
        self._build_center()
        self._build_docks()
        self._build_statusbar()

        self.mode_timer = QTimer(self, singleShot=True, interval=500, timeout=self._auto_modes)
        self.load_project()
        self.catalog.reload()

    # ================================================================== construction

    def _act(self, key, text, fn, shortcut=None, icon_key=None, checkable=False, checked=False, tip=""):
        a = QAction(text, self)
        if icon_key:
            a.setIcon(icon(icon_key))
            self.action_icons[key] = icon_key
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        if checkable:
            a.setCheckable(True)
            a.setChecked(checked)
            a.toggled.connect(fn)
        else:
            a.triggered.connect(lambda _=False: fn())
        sc = a.shortcut().toString(QKeySequence.NativeText)
        a.setToolTip(f"{tip or text}{f'  ({sc})' if sc else ''}")
        a.setStatusTip(tip or text)
        self.act[key] = a
        return a

    def _build_actions(self):
        self.act: dict[str, QAction] = {}
        A = self._act
        A("new", "New", self.new_project, QKeySequence.New, "new", tip="New room")
        A("open", "Open…", self.open_project, QKeySequence.Open, "open", tip="Open a saved room")
        A("save", "Save", self.save_project, QKeySequence.Save, "save")
        A("save_as", "Save as…", self.save_project_as, "Ctrl+Shift+S", "save_as")
        A("import", "Import measurements…", self.import_measurements, "Ctrl+I", "import",
          tip="Import measurements from REW (.mdat, text) or ARC Genesis (.arc3)")
        A("delete_project", "Delete project…", self.delete_project, None, "delete_project")
        A("quit", "Quit", self.close, QKeySequence.Quit, "quit")

        A("listener", "Listener", lambda: self._add_object("listener"), None, "listener", tip="Add a listening position")
        A("add_speaker", "Speaker", lambda: self._add_object("speaker"), None, "speaker", tip="Add a speaker")
        A("add_sub", "Sub", lambda: self._add_object("subwoofer"), None, "subwoofer", tip="Add a subwoofer")
        A("slope", "Slope", self._add_slope, None, "slope", tip="Add a leaning wall or sloping ceiling")
        A("treatment", "Absorber", self._add_treatment, None, "treatment", tip="Add an absorber or other treatment")

        A("reset", "Reset view", lambda: self.set_view("standard"), "Home", "reset",
          tip="Back to the standard view, however the model has been turned")
        sc = {"to_screen": "Ctrl+1", "from_screen": "Ctrl+2", "left": "Ctrl+3", "right": "Ctrl+4",
              "top": "Ctrl+5", "bottom": "Ctrl+6"}
        for key, (text, _, _) in VIEWS.items():
            if key != "standard":
                A(f"view_{key}", text, lambda k=key: self.set_view(k), sc.get(key),
                  "iso" if key.startswith("iso") else key)
        A("zoom", "Zoom to the room", lambda: self.view.zoom_to_room(), "Ctrl+0", "zoom")
        A("ortho", "Orthographic projection", lambda on: self.view.set_orthographic(on), "Ctrl+9", "ortho", True,
          tip="Parallel projection as in a CAD program")
        A("show_screen", "Show the screen", lambda on: self._flag("screen", on), None, "screen", True, True)
        A("show_labels", "Show names", lambda on: self._flag("labels", on), None, "labels", True, True)
        A("show_axes", "Show axes", lambda on: self._flag("axes", on), None, "axes", True, True)
        A("hide_mode", "Hide overlay", self.clear_mode, "Esc", "hide")

        A("compute", "Calculate", self.start_modes, "F5", "compute", tip="Calculate the room modes")
        for i, (ic, text) in enumerate(TABS):
            A(f"tab_{ic}", text, lambda i=i: self.show_tab(i), f"Alt+{i + 1}", ic, tip=f"Show {text.lower()}")
        A("catalog", "Equipment", lambda: self.show_left(3), None, "catalog", tip="Equipment from your equipment file")
        A("help", "Help", self.show_help, "F1", "help", tip="Coordinates and shortcuts")
        A("om", "About Rumsakustik", self.show_about, None, "om")

        self.theme_group = QActionGroup(self)
        current = self.store.get_setting("theme", "system")
        for mode, text in (("system", "Follow the system"), ("dark", "Dark"), ("light", "Light")):
            a = QAction(text, self, checkable=True)
            a.setChecked(mode == current)
            a.triggered.connect(lambda _=False, m=mode: self.set_theme(m))
            self.theme_group.addAction(a)

    def _build_menus(self):
        mb = self.menuBar()
        a = self.act

        def menu(title, keys, parent=None):
            m = (parent or mb).addMenu(title)
            for k in keys:
                m.addSeparator() if k == "-" else m.addAction(a[k])
            return m

        menu("&File", ["new", "open", "-", "save", "save_as", "-", "import", "-", "delete_project", "-",
                        "quit"])
        menu("&Edit", ["listener", "add_speaker", "add_sub", "-", "slope", "treatment"])
        vm = menu("&View", ["reset", "zoom", "-", "view_to_screen", "view_from_screen", "view_left", "view_right",
                            "view_top", "view_bottom"])
        menu("Isometric views", ["view_iso_bl", "view_iso_br", "view_iso_fl", "view_iso_fr"], vm).setIcon(icon("iso"))
        vm.addSeparator()
        for k in ("ortho", "-", "show_screen", "show_labels", "show_axes", "hide_mode", "-"):
            vm.addSeparator() if k == "-" else vm.addAction(a[k])
        self.panels_menu = vm.addMenu("Panels")
        tm = vm.addMenu("Theme")
        tm.setIcon(icon("theme"))
        tm.addActions(self.theme_group.actions())
        menu("&Analysis", ["compute", "-", *[f"tab_{k}" for k, _ in TABS], "-", "catalog"])
        menu("&Help", ["help", "-", "om"])

    def _build_main_toolbar(self):
        tb = QToolBar("Tools")
        tb.setObjectName("MainToolBar")
        tb.setMovable(False)
        tb.setIconSize(QSize(26, 26))
        tb.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.addToolBar(Qt.TopToolBarArea, tb)
        title = QLabel("Rumsakustik")
        title.setObjectName("AppTitle")
        tb.addWidget(title)
        a = self.act
        short = {"import": "Import", "add_speaker": "Speaker", "treatment": "Absorber",
                 "tab_wave": "Waves", "tab_impulse": "Impulse"}
        for k, text in short.items():
            a[k].setIconText(text)
        for k in ("new", "open", "save", "import"):
            tb.addAction(a[k])
        tb.addSeparator()
        for k in ("listener", "add_speaker", "add_sub", "slope", "treatment"):
            tb.addAction(a[k])
        tb.addSeparator()
        tb.addAction(a["compute"])
        tb.widgetForAction(a["compute"]).setObjectName("Primary")
        tb.addSeparator()
        for k in ("tab_wave", "tab_rays", "tab_impulse", "catalog"):
            tb.addAction(a[k])
        spacer = QWidget()
        spacer.setSizePolicy(spacer.sizePolicy().horizontalPolicy().Expanding,
                             spacer.sizePolicy().verticalPolicy().Preferred)
        tb.addWidget(spacer)
        box = QWidget()
        bl = QVBoxLayout(box)
        bl.setContentsMargins(0, 0, 8, 0)
        bl.setSpacing(0)
        bl.addWidget(label("PROJECT", "FieldLabel"))
        row = QHBoxLayout()
        self.name_edit = QLineEdit()
        self.name_edit.setObjectName("ProjectName")
        self.name_edit.textEdited.connect(self._name_changed)
        self.dirty_label = label("", "Dirty")
        row.addWidget(self.name_edit)
        row.addWidget(self.dirty_label)
        bl.addLayout(row)
        tb.addWidget(box)
        tb.addAction(a["help"])
        self.main_toolbar = tb

    def _build_center(self):
        center = QWidget()
        v = QVBoxLayout(center)
        v.setContentsMargins(0, 10, 0, 0)
        v.setSpacing(10)
        stats = QHBoxLayout()
        stats.setContentsMargins(12, 0, 12, 0)
        stats.setSpacing(10)
        self.st_volume, self.st_schroeder = Stat("Volume"), Stat("Schroeder frequency")
        self.st_mode, self.st_spread = Stat("Lowest mode"), Stat("Bass evenness")
        for s in (self.st_volume, self.st_schroeder, self.st_mode, self.st_spread):
            stats.addWidget(s)
        v.addLayout(stats)

        self.view = View3D(self.act)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("MainTabs")
        self.tabs.setDocumentMode(True)
        self.bass_view, self.modes_view, self.reverb_view = BassView(), ModesView(), ReverbView()
        self.tabs.addTab(self.bass_view, icon("bass"), "Bass response")
        self.tabs.addTab(self.modes_view, icon("modes"), "Modes")
        self.meas_view = MeasView()
        sim = self.sim
        for w, (ic, text) in list(zip((self.bass_view, self.modes_view, sim.map_view, sim.wave_view, sim.rays_view,
                                       sim.ir_view, self.reverb_view, self.meas_view), TABS))[2:]:
            self.tabs.addTab(w, icon(ic), text)
        for i, short in enumerate(("Bass", "Modes", "Map", "Waves", "Reflections", "Impulse", "Reverb", "Measured")):
            self.tabs.setTabText(i, short)
            self.tabs.setTabToolTip(i, f"{TABS[i][1]}  (Alt+{i + 1})")
        self.tabs.currentChanged.connect(self._tab_changed)
        self.modes_view.mode_selected.connect(self.show_mode)

        split = QSplitter(Qt.Vertical)
        split.setChildrenCollapsible(False)
        split.addWidget(self.view)
        split.addWidget(self.tabs)
        split.setSizes([560, 380])
        v.addWidget(split, 1)
        self.setCentralWidget(center)

    def _build_docks(self):
        get = lambda: self.project
        self.objects = ObjectsPanel(get, self._inside)
        self.room_panel = RoomPanel(get)
        self.surfaces = SurfacesPanel(get)
        self.catalog = EquipmentPanel(self.store, get)
        self.objects.changed.connect(self._objects_edited)
        self.objects.selection_changed.connect(lambda _: self.draw_objects())
        self.room_panel.changed.connect(self._room_edited)
        self.surfaces.changed.connect(self._acoustics_edited)
        self.catalog.place_requested.connect(self._place_equipment)

        self.left_tabs = QTabWidget()
        self.left_tabs.setObjectName("LeftTabs")
        self.left_tabs.setDocumentMode(True)
        self.left_tabs.tabBar().setExpanding(True)
        self.left_tabs.setIconSize(QSize(15, 15))
        self.left_tabs.addTab(self.objects, icon("listener"), "Objects")
        self.left_tabs.addTab(self.room_panel, icon("room"), "Room")
        self.left_tabs.addTab(self.surfaces, icon("treatment"), "Surfaces")
        self.left_tabs.addTab(self.catalog, icon("catalog"), "Equipment")
        left = QDockWidget("Setup", self)
        left.setObjectName("LeftDock")
        left.setWidget(self.left_tabs)
        left.setFeatures(QDockWidget.DockWidgetClosable | QDockWidget.DockWidgetMovable)
        left.setTitleBarWidget(QWidget())
        left.setMinimumWidth(380)
        self.addDockWidget(Qt.LeftDockWidgetArea, left)

        self.bass_ctl, self.mode_ctl, self.reverb_ctl = BassControls(), ModeControls(), ReverbControls()
        self.meas_ctl = MeasControls(get)
        self.meas_ctl.changed.connect(self._measurements_edited)
        self.meas_ctl.import_requested.connect(self.import_measurements)
        self.meas_ctl.use_rt.connect(self._use_measured_rt)
        self.bass_ctl.changed.connect(self._rt_changed)
        self.mode_ctl.settings_changed.connect(self._mode_settings_changed)
        self.mode_ctl.compute.connect(self.start_modes)
        self.mode_ctl.chip_clicked.connect(self.show_mode)
        self.mode_ctl.hide_mode.connect(self.clear_mode)
        self.right_stack = QStackedWidget()
        for w in (self.bass_ctl, self.mode_ctl, self.sim.map_ctl, self.sim.wave_ctl, self.sim.rays_ctl, self.sim.ir_ctl,
                  self.reverb_ctl, self.meas_ctl):
            self.right_stack.addWidget(w)
        right = QDockWidget("Controls", self)
        right.setObjectName("RightDock")
        right.setWidget(self.right_stack)
        right.setFeatures(QDockWidget.DockWidgetClosable | QDockWidget.DockWidgetMovable)
        right.setTitleBarWidget(QWidget())
        right.setMinimumWidth(300)
        self.addDockWidget(Qt.RightDockWidgetArea, right)
        self.resizeDocks([left, right], [400, 320], Qt.Horizontal)
        for d, text, ic, sc in ((left, "Setup (left)", "panel_l", "Ctrl+["),
                                (right, "Controls (right)", "panel_r", "Ctrl+]")):
            ta = d.toggleViewAction()
            ta.setText(text)
            ta.setIcon(icon(ic))
            ta.setShortcut(QKeySequence(sc))
            self.panels_menu.addAction(ta)
        self.left_dock, self.right_dock = left, right

    def _build_statusbar(self):
        sb = self.statusBar()
        self.sb_room, self.sb_modes, self.sb_db = QLabel(), QLabel(), QLabel()
        for w in (self.sb_room, self.sb_modes, self.sb_db):
            sb.addPermanentWidget(w)
        self.sb_db.setText(str(self.store.path).replace(str(__import__("pathlib").Path.home()), "~"))

    def dragEnterEvent(self, ev):
        if any(u.isLocalFile() for u in ev.mimeData().urls()):
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        paths = [u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()]
        ev.acceptProposedAction()
        QTimer.singleShot(0, lambda: self.import_paths(paths))

    # ================================================================== project

    def _initial_project(self) -> Project:
        last = self.store.get_setting("last_project")
        if last:
            try:
                return self.store.load(int(last))
            except (KeyError, ValueError):
                pass
        return example_project()

    def _name_changed(self, text):
        self.project.name = text
        self.mark_dirty()

    def mark_dirty(self):
        self.dirty = True
        self._update_title()

    def _update_title(self):
        self.setWindowTitle(f"{self.project.name}{' •' if self.dirty else ''} – Rumsakustik")
        self.dirty_label.setText("● unsaved" if self.dirty else "")

    def _confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        r = QMessageBox.question(self, "Unsaved changes", f"Save the changes to {self.project.name!r}?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Save:
            return self.save_project()
        return r == QMessageBox.Discard

    def new_project(self):
        if self._confirm_discard():
            self.project = example_project()
            self.project.name = "New room"
            self.load_project()

    def open_project(self):
        if not self._confirm_discard():
            return
        rows = self.store.list()
        if not rows:
            QMessageBox.information(self, "Open", "There are no saved projects yet.")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Open project")
        dlg.resize(460, 380)
        lay = QVBoxLayout(dlg)
        lay.addWidget(label("Saved rooms", "SectionTitle"))
        lst = QListWidget()
        for pid, name, updated in rows:
            it = QListWidgetItem(icon("room"), f"{name}\n{updated.replace('T', '  ')}")
            it.setData(Qt.UserRole, pid)
            it.setSizeHint(QSize(10, 46))
            lst.addItem(it)
        lst.setCurrentRow(0)
        lay.addWidget(lst)
        bb = QDialogButtonBox(QDialogButtonBox.Open | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Open).setObjectName("Primary")
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lst.itemDoubleClicked.connect(dlg.accept)
        lay.addWidget(bb)
        if dlg.exec() and lst.currentItem():
            self.project = self.store.load(lst.currentItem().data(Qt.UserRole))
            self.store.set_setting("last_project", str(self.project.id))
            self.load_project()

    def save_project(self) -> bool:
        self.store.save(self.project)
        self.store.set_setting("last_project", str(self.project.id))
        self.dirty = False
        self._update_title()
        self.statusBar().showMessage("Saved", 3000)
        return True

    def save_project_as(self):
        name, ok = QInputDialog.getText(self, "Save as", "Name:", text=f"{self.project.name} (copy)")
        if ok and name.strip():
            self.project.id = None
            self.project.name = name.strip()
            self.name_edit.setText(self.project.name)
            self.save_project()

    def delete_project(self):
        if self.project.id is None:
            QMessageBox.information(self, "Remove", "The project is not saved.")
            return
        if QMessageBox.question(self, "Delete project", f"Delete {self.project.name!r} from the database? "
                                "This cannot be undone.") == QMessageBox.Yes:
            self.store.delete(self.project.id)
            self.project.id = None
            self.mark_dirty()

    def closeEvent(self, ev):
        if self._confirm_discard():
            self.sim.shutdown()
            self.view.close()
            ev.accept()
        else:
            ev.ignore()

    def load_project(self):
        p = self.project
        self.name_edit.setText(p.name)
        for w, val in ((self.mode_ctl.fmax, p.mode_fmax),):
            w.blockSignals(True)
            w.setValue(val)
            w.blockSignals(False)
        self.mode_ctl.quality.blockSignals(True)
        self.mode_ctl.quality.setCurrentIndex(max(0, self.mode_ctl.quality.findData(p.quality)))
        self.mode_ctl.quality.blockSignals(False)
        for w in (self.bass_ctl.rt_auto, self.bass_ctl.rt):
            w.blockSignals(True)
        self.bass_ctl.rt_auto.setChecked(p.bass_rt60 is None)
        self.bass_ctl.rt.setEnabled(p.bass_rt60 is not None)
        if p.bass_rt60 is not None:
            self.bass_ctl.rt.setValue(p.bass_rt60)
        for w in (self.bass_ctl.rt_auto, self.bass_ctl.rt):
            w.blockSignals(False)
        self.room_panel.load()
        self.objects.rebuild(0)
        self.meas_ctl.decays.clear()
        self.meas_ctl.load()
        self.geometry_changed()
        self.update_measurements()
        self.catalog.reload()
        self.dirty = False
        self._update_title()

    # ================================================================== events from the panels

    def _inside(self, o) -> bool:
        return bool(self.project.room.contains(np.array([o.pos]))[0])

    def _room_edited(self):
        self.mark_dirty()
        self.geometry_changed()

    def _objects_edited(self):
        self.mark_dirty()
        self.objects_changed()
        self.meas_ctl.refresh_listeners()

    def _measurements_edited(self):
        self.mark_dirty()
        self.update_measurements()

    def _use_measured_rt(self, rt: float):
        self.project.bass_rt60 = round(rt, 2)
        for w in (self.bass_ctl.rt_auto, self.bass_ctl.rt):
            w.blockSignals(True)
        self.bass_ctl.rt_auto.setChecked(False)
        self.bass_ctl.rt.setEnabled(True)
        self.bass_ctl.rt.setValue(self.project.bass_rt60)
        for w in (self.bass_ctl.rt_auto, self.bass_ctl.rt):
            w.blockSignals(False)
        self.mark_dirty()
        self.update_response()
        self.statusBar().showMessage(f"Bass RT60 set to {rt:.2f} s from the measurement", 4000)

    def _acoustics_edited(self):
        self.mark_dirty()
        self.update_reverb()
        self.sim.model_changed()

    def _add_object(self, kind):
        self.show_left(0)
        self.objects.add(kind)

    def _add_slope(self):
        self.show_left(1)
        self.room_panel.add_slope()

    def _add_treatment(self):
        self.show_left(2)
        self.surfaces.add_treatment()

    def _place_equipment(self, e):
        if any(o.catalog == e.name for o in self.project.objects):
            self.statusBar().showMessage(f"{e.model} is already in the room.", 4000)
            return
        kind = e.kind if e.kind in ("speaker", "subwoofer") else "equipment"
        self.objects.add(kind, name=e.model, catalog_name=e.name)
        self.catalog.reload()
        self.show_left(0)

    def _rt_changed(self):
        self.project.bass_rt60 = None if self.bass_ctl.rt_auto.isChecked() else self.bass_ctl.rt.value()
        self.mark_dirty()
        self.update_response()

    def _mode_settings_changed(self):
        self.project.mode_fmax = self.mode_ctl.fmax.value()
        self.project.quality = self.mode_ctl.quality.currentData()
        self.mark_dirty()
        self.invalidate_modes()

    def _flag(self, key, on):
        self.view.set_flag(key, on, self.poly, self.project.objects, self.objects.current())

    def _tab_changed(self, i):
        self.right_stack.setCurrentIndex(i)
        self.sim.tab_changed(i)

    def show_tab(self, i):
        self.tabs.setCurrentIndex(i)
        self.right_dock.show()

    def show_left(self, i):
        self.left_dock.show()
        self.left_tabs.setCurrentIndex(i)

    def set_view(self, key):
        self.view.set_view(key)
        self.statusBar().showMessage(VIEWS[key][0], 2000)

    # ================================================================== calculations

    def geometry_changed(self):
        errs = self.project.room.validate()
        try:
            if errs:
                raise ValueError(" ".join(errs))
            self.poly = self.project.room.polyhedron()
        except ValueError as e:
            self.room_panel.set_info(None, str(e))
            return
        self.room_panel.set_info(self.poly)
        self.surfaces.set_poly(self.poly)
        self.view.draw_room(self.poly, self.project.room)
        self.update_reverb()
        self.invalidate_modes()
        self.objects.refresh_cards()
        self.objects_changed()

    def draw_objects(self):
        self.view.draw_objects(self.project.objects, self.objects.current())

    def objects_changed(self):
        self.draw_objects()
        self.update_response()
        self.fill_modes()
        self.sim.model_changed()
        if self.selected_mode is not None:
            self.show_mode(self.selected_mode)

    def update_reverb(self):
        if not self.poly:
            return
        res = self.reverb_res = reverb(self.poly.faces, self.poly.volume, self.project.acoustics)
        lo = 0.2 + 0.1 * math.log10(max(self.poly.volume, 10) / 50)
        self.reverb_view.fill(res, (lo, lo + 0.15), self.measured_rt())
        fs = res.schroeder()
        mid = (res.eyring[2] + res.eyring[3]) / 2
        self.reverb_ctl.summary.setText(
            f"Volume     {res.volume:7.1f} m³<br>Surfaces   {res.area:7.1f} m²<br>"
            f"RT60 mid   {mid:7.2f} s<br>Schroeder  {fs:7.0f} Hz".replace(" ", "&nbsp;"))
        verdict = ("too long – add absorption" if mid > lo + 0.15 else
                   "too short – the room may sound dead" if mid < lo else "within the target")
        self.reverb_ctl.target.setText(f"About <b>{lo:.2f}–{lo + 0.15:.2f} s</b> in the midrange for a "
                                       f"home cinema of this size. Now: {mid:.2f} s, {verdict}.")
        self.reverb_ctl.warn.setText("<br>".join(res.warnings))
        r = self.project.room
        self.st_volume.set(f"{res.volume:.1f} m³", f"{r.L:.2f} × {r.W:.2f} × {r.H:.2f} m"
                           + (f" · {len(r.slopes)} slope" + ("s" if len(r.slopes) > 1 else "") if r.slopes else ""))
        self.st_schroeder.set(f"{fs:.0f} Hz", f"RT60 {mid:.2f} s at 500–1000 Hz")
        self.sb_room.setText(f"V {res.volume:.1f} m³ · fs {fs:.0f} Hz")
        self.update_response()

    def bass_rt(self) -> float:
        if self.project.bass_rt60 is not None:
            return self.project.bass_rt60
        return float(np.clip(self.reverb_res.eyring[0], 0.1, 3)) if self.reverb_res else 0.4

    def invalidate_modes(self):
        self.modes_stale = True
        self.gen += 1
        self.clear_mode()
        self.mode_ctl.set_modes(None)
        self.modes_view.fill(None, None, None)
        self.st_mode.set("–", "calculating…" if self.project.room.is_box else "press F5 to calculate")
        if self.project.room.is_box:
            self.mode_ctl.status.setText("Box: exact solution, calculated automatically.")
            self.mode_timer.start()
        else:
            self.mode_ctl.status.setText("The room has slopes and is calculated numerically. Press <b>Calculate</b> "
                                         "(F5). It takes from a few seconds up to a minute.")
            self.mode_ctl.button.setEnabled(True)
        self.sb_modes.setText("modes: out of date")
        self.update_response()

    def _auto_modes(self):
        if self.project.room.is_box and self.modes_stale:
            self.start_modes()

    def start_modes(self):
        if not self.poly:
            return
        self.gen += 1
        self.mode_ctl.button.setEnabled(False)
        self.act["compute"].setEnabled(False)
        how = "exactly" if self.project.room.is_box else "numerically"
        self.mode_ctl.status.setText(f"Calculating {how} up to {self.project.mode_fmax:.0f} Hz…")
        self.sb_modes.setText("modes: calculating…")
        wk = ModeWorker(self.gen, copy.deepcopy(self.project.room), self.project.mode_fmax,
                        self.project.quality, self.poly.volume)
        wk.done.connect(self._modes_done)
        wk.finished.connect(lambda wk=wk: self.workers.remove(wk))
        self.workers.append(wk)
        wk.start()

    def _modes_done(self, gen, ms, err):
        self.mode_ctl.button.setEnabled(True)
        self.act["compute"].setEnabled(True)
        if gen != self.gen:
            return  # the room changed in the meantime
        if ms is None:
            self.mode_ctl.status.setText(f"Error: {err}")
            return
        self.modes, self.modes_stale = ms, False
        self.sim.modes_ready(ms)
        g = ms.grid
        self.mode_ctl.status.setText(f"{len(ms.freqs)} modes ≤ {self.project.mode_fmax:.0f} Hz · {ms.method} · "
                                     f"grid {g.spacing.mean() * 100:.0f} cm")
        self.sb_modes.setText(f"{len(ms.freqs)} modes ≤ {self.project.mode_fmax:.0f} Hz")
        self.mode_ctl.set_modes(ms)
        if len(ms.freqs) > 1:
            lab = ms.labels[1] if ms.method == "analytic" else "numeric"
            self.st_mode.set(f"{ms.freqs[1]:.1f} Hz", lab)
        self.fill_modes()
        self.update_response()

    def sources(self) -> list[Source]:
        return [Source(o.pos, o.gain_db, o.delay_ms, o.invert) for o in self.project.objects
                if o.kind in ("speaker", "subwoofer") and o.active]

    def listeners(self):
        return [o for o in self.project.objects if o.kind == "listener" and o.active]

    def fill_modes(self):
        ms = self.modes
        if ms is None or self.modes_stale:
            self.modes_view.fill(None, None, None)
            return
        lis, srcs = self.listeners(), self.sources()
        at_l = ms.at(np.array([lis[0].pos]))[:, 0] if lis else None
        drive = None
        if srcs:
            psi = ms.at(np.array([s.pos for s in srcs]))
            g = np.array([10 ** (s.gain_db / 20) * (-1 if s.invert else 1) for s in srcs])
            tau = np.array([s.delay_ms / 1000 for s in srcs])
            ph = np.exp(-2j * np.pi * ms.freqs[:, None] * tau[None, :])
            drive = np.abs((psi * g * ph).sum(axis=1)) / np.abs(g).sum()
        self.modes_view.fill(ms, at_l, drive)

    def update_response(self):
        ms = self.modes
        fs = self.reverb_res.schroeder() if self.reverb_res else None
        overlay = self.bass_overlay
        if ms is None or self.modes_stale:
            self.bass_view.set_curves(None, [], None, "The modes have not been calculated for this room yet.",
                                      self.bass_overlay(None, None))
            self.st_spread.set("–", "")
            self.bass_ctl.stats.setText("")
            return
        srcs, lis = self.sources(), self.listeners()
        if not srcs or not lis:
            self.bass_view.set_curves(None, [], None, "Add at least one active listener and one active speaker "
                                                      "or subwoofer under Objects.", self.bass_overlay(None, None))
            self.st_spread.set("–", "no source or listener")
            self.bass_ctl.stats.setText("")
            return
        fhi = min(ms.freqs.max() / 1.25, 300)
        f = np.geomspace(15, fhi, 600)
        rt = self.bass_rt()
        curves, lines = [], []
        band = (f >= 30) & (f <= min(120, fhi))
        for o in lis:
            y = modal_response(ms, srcs, o.pos, f, rt)
            curves.append((o.name, y))
            lines.append((o.name, float(np.std(y[band])), float(y[band].max() - y[band].min())))
        model = {name: y for name, y in curves}
        meas = overlay(f, model)
        note = f"{len(srcs)} sources · bass RT60 {rt:.2f} s"
        if meas:
            note += f" · {len(meas)} measured curves dashed" + (", level matched 30–120 Hz"
                                                                    if self.project.meas_view.get("match") else "")
        self.bass_view.set_curves(f, curves, fs, note, meas)
        name, sd, pp = lines[0]
        self.st_spread.set(f"± {sd:.1f} dB", f"30–120 Hz at {name}")
        self.bass_ctl.stats.setText("<br>".join(
            f"{n[:18]:<18} ±{s:4.1f} dB  {p:4.0f} dB t-t".replace(" ", "&nbsp;") for n, s, p in lines))

    # ================================================================== measurements

    def import_measurements(self):
        start = self.store.get_setting("import_dir") or str(__import__("pathlib").Path.home())
        paths, _ = QFileDialog.getOpenFileNames(self, "Import measurements", start, IMPORT_FILTER)
        if not paths:
            return
        self.store.set_setting("import_dir", str(__import__("pathlib").Path(paths[0]).parent))
        self.import_paths(paths)

    def import_paths(self, paths, ask: bool = True) -> int:
        results: list[ImportResult] = []
        errors = []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for p in paths:
                try:
                    results.append(import_file(p))
                except (OSError, ValueError) as e:
                    errors.append(f"<b>{__import__('pathlib').Path(p).name}</b>: {e}")
        finally:
            QApplication.restoreOverrideCursor()
        if errors:
            QMessageBox.warning(self, "Import", "Some files could not be read:<br><br>" + "<br>".join(errors))
        if not results:
            return 0
        pick = [m for r in results for g in r.groups for m, pre in g.items if pre]
        needs_choice = any(r.kind == "ARC" for r in results) or sum(r.count for r in results) > 8
        if ask and needs_choice:
            dlg = ImportDialog(results, self)
            if not dlg.exec():
                return 0
            pick = dlg.selected()
        listeners = self.listeners()
        for m in pick:
            m.color = self.meas_ctl.next_color()
            if len(listeners) == 1:
                m.listener = listeners[0].name
            self.project.measurements.append(m)
        self.meas_ctl.rebuild(len(self.project.measurements) - 1)
        self.mark_dirty()
        self.update_measurements()
        self.show_tab(TAB_MEAS)
        self.statusBar().showMessage(f"Imported {len(pick)} measurements", 4000)
        return len(pick)

    def visible_measurements(self):
        return [m for m in self.project.measurements if m.visible]

    def update_measurements(self):
        frac = self.project.meas_view.get("smoothing", 12)
        curves = []
        for m in self.visible_measurements():
            f, y = plot_range(m)
            if len(f) >= 3:
                f, y = smooth(f, y, frac)
                curves.append((m, f, y))
        self.meas_view.set_curves(curves, len(self.project.measurements), frac)
        self.sim.measurements_changed()
        if self.poly is not None:
            self.update_reverb()      # also redraws the bass response
        else:
            self.update_response()

    def measured_rt(self):
        """Mean T20 from the impulse responses of the shown measurements, in the octave bands of the tab."""
        from ..measurements import RT_BANDS
        from ..reverb import BANDS
        decs = [d for m in self.visible_measurements() if (d := self.meas_ctl.decay(m)) is not None]
        txt = ""
        if not decs:
            vals = None
            txt = ("None of the shown measurements has an impulse response. Import REW files (.mdat) to get measured "
                   "reverberation. ARC and text files only contain the frequency response.")
        else:
            arr = np.array([d.t20 for d in decs])
            cnt = np.isfinite(arr).sum(axis=0)
            mean = np.where(cnt > 0, np.nansum(arr, axis=0) / np.maximum(cnt, 1), np.nan)
            idx = {b: i for i, b in enumerate(RT_BANDS)}
            vals = np.array([mean[idx[b]] if b in idx else np.nan for b in BANDS])
            parts = [f"{b if b < 1000 else str(b // 1000) + 'k'}: {mean[i]:.2f} s"
                     for i, b in enumerate(RT_BANDS) if np.isfinite(mean[i])]
            txt = (f"T20 ur {len(decs)} impulse responses (mean).<br><span style='font-family:\"IBM Plex Mono\"'>"
                   + " · ".join(parts) + "</span>") if parts else "The impulse responses were not good enough to measure RT60."
        self.reverb_ctl.measured.setText(txt)
        return None if vals is None else (f"Measured ({len(decs)})", vals)

    def bass_overlay(self, f=None, model=None):
        """Measured curves for the bass graph, optionally level matched to the model at the same position."""
        if not self.project.meas_view.get("overlay", True):
            return []
        frac = self.project.meas_view.get("smoothing", 12)
        lo, hi = (15, 300) if f is None else (f[0], f[-1])
        out = []
        first = next(iter(model)) if model else None
        for m in self.visible_measurements():
            mf, my = plot_range(m)
            sel = (mf >= lo / 1.05) & (mf <= hi * 1.05)
            if sel.sum() < 3:
                continue
            gf, gy = smooth(mf, my, frac)
            keep = (gf >= lo) & (gf <= hi)
            gf, gy = gf[keep], gy[keep]
            if len(gf) < 3:
                continue
            if model and self.project.meas_view.get("match", True):
                ref = model.get(m.listener) if m.listener in model else model[first]
                band = (gf >= 30) & (gf <= 120)
                if band.sum() >= 3:
                    gy = gy - gy[band].mean() + np.interp(gf[band], f, ref).mean()
            out.append((m.name, gf, gy, theme.meas_color(m.color)))
        return out

    # ================================================================== mode display

    def show_mode(self, m: int):
        ms = self.modes
        if ms is None or self.modes_stale or m >= len(ms.freqs):
            return
        self.selected_mode = m
        lis = self.listeners()
        r = self.project.room
        c = lis[0].pos if lis else (r.L / 2, r.W / 2, 1.1)
        self.view.show_mode(ms, m, c)
        self.mode_ctl.mark(m)
        t = self.modes_view.table
        t.blockSignals(True)
        t.selectRow(m)
        t.blockSignals(False)

    def clear_mode(self):
        self.selected_mode = None
        self.sim.overlay_hidden()
        self.view.clear_overlay()
        self.mode_ctl.mark(None)
        self.modes_view.table.clearSelection()

    # ================================================================== theme and help

    def set_theme(self, mode: str):
        self.store.set_setting("theme", mode)
        theme.apply(QApplication.instance(), mode)
        for k, ic in self.action_icons.items():
            self.act[k].setIcon(icon(ic))
        for i, (ic, _) in enumerate(TABS):
            self.tabs.setTabIcon(i, icon(ic))
        for i, ic in enumerate(("listener", "room", "treatment", "catalog")):
            self.left_tabs.setTabIcon(i, icon(ic))
        self.mode_ctl.button.setIcon(icon("compute", theme.T.accent_ink))
        self.view.apply_theme()
        self.bass_view.apply_theme()
        self.reverb_view.apply_theme()
        self.reverb_ctl.apply_theme()
        self.meas_view.apply_theme()
        self.sim.apply_theme()
        self.meas_ctl.apply_theme()
        self.objects.rebuild()
        self.catalog.reload()
        self.geometry_changed()
        if not self.modes_stale:
            self.mode_ctl.set_modes(self.modes)
            self.fill_modes()
            self.update_response()
        self.update_measurements()

    def show_help(self):
        QMessageBox.information(self, "Coordinates and shortcuts", (
            "<h3>Coordinates</h3>Metres, origin in the front left corner on the floor. "
            "<b>x</b> from the screen into the room, <b>y</b> from left to right, <b>z</b> up."
            "<h3>3D view</h3>Left mouse: rotate · Shift + left or middle: pan · wheel: zoom"
            "<h3>Views</h3>"
            "<b>Home</b> reset · <b>Ctrl+0</b> zoom to the room<br>"
            "<b>Ctrl+1</b> towards the screen · <b>Ctrl+2</b> from the screen · <b>Ctrl+3</b> left · <b>Ctrl+4</b> right<br>"
            "<b>Ctrl+5</b> top · <b>Ctrl+6</b> bottom · <b>Ctrl+9</b> orthographic<br>"
            "<b>Esc</b> hide overlay · <b>Ctrl+[</b> / <b>Ctrl+]</b> panels"
            "<h3>Analysis</h3><b>F5</b> calculate modes · <b>Alt+1–8</b> the analysis tabs"
            "<h3>Measurements</h3><b>Ctrl+I</b> import from REW (.mdat, text export) or ARC Genesis (.arc3), or drop the "
            "files on the window. Measurements with an impulse response (REW .mdat) give measured RT60 under Reverberation."))

    def show_about(self):
        QMessageBox.about(self, "About Rumsakustik",
                          "<h3>Rumsakustik</h3>Room acoustics in 3D: modes, sound waves, reflections, reverberation.<br><br>"
                          f"<span style='color:{theme.T.muted}'>Database: {self.store.path}<br>"
                          "Fonts: IBM Plex and Barlow (SIL Open Font License). "
                          "Ikoner: Material Design Icons via QtAwesome.</span>")


def main():
    import os
    os.environ.setdefault("QT_API", "pyside6")
    app = QApplication(sys.argv)
    app.setApplicationName("Rumsakustik")
    app.setDesktopFileName("rumsakustik")
    theme.load_fonts()
    store = Store()
    theme.apply(app, store.get_setting("theme", "system"))
    store.db.close()
    import pyqtgraph as pg
    pg.setConfigOptions(antialias=True)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
