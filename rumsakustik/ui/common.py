"""Small building blocks: icons, fields, cards and section headings."""

from __future__ import annotations

import numpy as np
import qtawesome as qta
from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QTableWidgetItem, QToolButton,
    QVBoxLayout, QWidget,
)

from . import theme

# Material Design Icons (via qtawesome). The one place to change an icon.
ICONS = {
    "map": "gradient-horizontal", "wave": "waves", "rays": "vector-polyline", "impulse": "pulse", "play": "play",
    "pause": "pause", "stop": "stop",
    "new": "file-plus-outline", "open": "folder-open-outline", "save": "content-save-outline",
    "save_as": "content-save-edit-outline", "delete_project": "delete-outline", "quit": "exit-to-app",
    "listener": "sofa-single-outline", "speaker": "speaker", "subwoofer": "speaker-wireless",
    "equipment": "projector", "slope": "home-roof", "treatment": "texture-box", "room": "cube-outline",
    "compute": "sine-wave", "bass": "chart-bell-curve-cumulative", "modes": "waveform", "reverb": "timer-sand",
    "catalog": "theater", "help": "help-circle-outline", "om": "information-outline",
    "reset": "home", "zoom": "fit-to-screen-outline", "to_screen": "projector-screen-outline",
    "from_screen": "eye-outline", "left": "arrow-collapse-right", "right": "arrow-collapse-left",
    "top": "floor-plan", "bottom": "arrow-collapse-up", "iso": "cube-scan", "ortho": "grid",
    "screen": "projector-screen", "labels": "label-outline", "axes": "axis-arrow", "hide": "eye-off-outline",
    "remove": "delete-outline", "duplicate": "content-copy", "up": "arrow-up", "down": "arrow-down",
    "place": "map-marker-plus-outline", "reload": "refresh", "file": "file-document-outline",
    "theme": "theme-light-dark", "panel_l": "dock-left", "panel_r": "dock-right",
    "import": "file-import-outline", "measurement": "microphone-outline", "average": "sigma",
    "select_all": "check-all", "rt_use": "timer-check-outline",
}


def icon(key: str, color: str | None = None, active: str | None = None) -> QIcon:
    name = ICONS.get(key, key)
    try:
        return qta.icon(f"mdi6.{name}", color=color or theme.T.ink, color_active=active or theme.T.accent,
                        color_disabled=theme.T.muted)
    except Exception:
        return QIcon()


def spin(value: float, lo: float, hi: float, step: float = 0.05, decimals: int = 2, suffix: str = "") -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    if suffix:
        s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    s.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return s


def combo(items, current: str) -> QComboBox:
    c = QComboBox()
    for key, label in items:
        c.addItem(label, key)
    c.setCurrentIndex(max(c.findData(current), 0))
    return c


def ro_item(text: str, mono: bool = False, align_right: bool = False) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    if mono:
        it.setFont(theme.mono_font(9.5))
    if align_right:
        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return it


def db_text(v: float) -> str:
    db = 20 * np.log10(v + 1e-12)
    return "null" if db < -40 else f"{db:+.0f} dB"


def label(text: str, name: str = "", wrap: bool = False) -> QLabel:
    lb = QLabel(text)
    if name:
        lb.setObjectName(name)
    lb.setWordWrap(wrap)
    if wrap:
        lb.setTextFormat(Qt.RichText)
    return lb


def section(title: str, extra: QWidget | None = None) -> QWidget:
    """Heading in capitals with an optional widget on the right (counter, buttons)."""
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(2, 6, 2, 2)
    h.addWidget(label(title, "SectionTitle"))
    h.addStretch()
    if extra is not None:
        h.addWidget(extra)
    return w


def card(*widgets, margins=(12, 10, 12, 12), spacing=8) -> QFrame:
    f = QFrame()
    f.setObjectName("Card")
    v = QVBoxLayout(f)
    v.setContentsMargins(*margins)
    v.setSpacing(spacing)
    for w in widgets:
        if isinstance(w, QWidget):
            v.addWidget(w)
        else:
            v.addLayout(w)
    return f


def fields(pairs, columns: int = 3) -> QGridLayout:
    """Fields with a small capital label above, as in RoomSoundMap."""
    g = QGridLayout()
    g.setHorizontalSpacing(8)
    g.setVerticalSpacing(3)
    for i, (text, w) in enumerate(pairs):
        r, c = divmod(i, columns)
        g.addWidget(label(text.upper(), "FieldLabel"), r * 2, c)
        g.addWidget(w, r * 2 + 1, c)
    return g


def icon_button(key: str, tip: str, fn=None) -> QToolButton:
    b = QToolButton()
    b.setObjectName("Icon")
    b.setIcon(icon(key, theme.T.muted, theme.T.ink))
    b.setToolTip(tip)
    b.setAutoRaise(True)
    if fn:
        b.clicked.connect(fn)
    return b


def scroll(widget: QWidget):
    from PySide6.QtWidgets import QScrollArea
    s = QScrollArea()
    s.setWidgetResizable(True)
    s.setFrameShape(QFrame.NoFrame)
    s.setWidget(widget)
    s.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    return s


class Stat(QFrame):
    """Key figure: small capital heading, large value, short explanation."""

    def __init__(self, key: str):
        super().__init__()
        self.setObjectName("Stat")
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 8, 12, 9)
        v.setSpacing(0)
        v.addWidget(label(key.upper(), "StatKey"))
        self.value = label("–", "StatValue")
        self.sub = label("", "StatSub")
        v.addWidget(self.value)
        v.addWidget(self.sub)

    def set(self, value: str, sub: str = ""):
        self.value.setText(value)
        self.sub.setText(sub)
