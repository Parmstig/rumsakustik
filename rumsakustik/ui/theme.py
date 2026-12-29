"""Colours, fonts and style sheet. Same design language as RoomSoundMap:
calm greys, a petrol blue accent, IBM Plex for text and numbers and
Barlow Semi Condensed in capitals for headings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"

BODY = "IBM Plex Sans"
MONO = "IBM Plex Mono"
DISPLAY = "Barlow Semi Condensed SemiBold"


@dataclass(frozen=True)
class Tokens:
    name: str
    bg: str
    surface: str
    raise_: str
    ink: str
    muted: str
    line: str
    accent: str
    accent_soft: str
    accent_ink: str
    scene: str
    wire: str
    warn: str
    warn_soft: str
    danger: str
    # object colours: listener, speaker, sub, equipment
    k_listener: str
    k_speaker: str
    k_sub: str
    k_gear: str
    slope: str
    wall: str
    curves: tuple[str, ...]


LIGHT = Tokens(
    "light", bg="#eceee9", surface="#f8f9f6", raise_="#ffffff", ink="#1b2126", muted="#5b666d",
    line="#d2d7d2", accent="#0c6b75", accent_soft="#d5e8e8", accent_ink="#ffffff", scene="#dde1db",
    wire="#3f4a51", warn="#8a5300", warn_soft="#f6e8cf", danger="#b3261e",
    k_listener="#0c6b75", k_speaker="#2f7d3a", k_sub="#6d3fa8", k_gear="#7a858c",
    slope="#c98a2b", wall="#c9cfc8",
    curves=("#0c6b75", "#c0532b", "#2f7d3a", "#6d3fa8", "#8a5300", "#3f4a51"),
)

DARK = Tokens(
    "dark", bg="#101417", surface="#171c20", raise_="#1d2328", ink="#e2e7ea", muted="#8f9ba3",
    line="#2b333a", accent="#4cb8c2", accent_soft="#163a3e", accent_ink="#06282c", scene="#0b0f12",
    wire="#9fb0ba", warn="#e8b35e", warn_soft="#3a2c14", danger="#f0726a",
    k_listener="#4cb8c2", k_speaker="#6cc47a", k_sub="#b08ae6", k_gear="#8f9ba3",
    slope="#e8a33d", wall="#5c6870",
    curves=("#4cb8c2", "#f08a5d", "#6cc47a", "#b08ae6", "#e8b35e", "#c7d0d6"),
)

T: Tokens = DARK


def kind_color(kind: str) -> str:
    return {"listener": T.k_listener, "speaker": T.k_speaker, "subwoofer": T.k_sub}.get(kind, T.k_gear)


def load_fonts() -> None:
    for f in sorted(FONT_DIR.glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(f))


def body_font(size: float = 10.0) -> QFont:
    f = QFont(BODY)
    f.setPointSizeF(size)
    return f


def mono_font(size: float = 9.5) -> QFont:
    f = QFont(MONO)
    f.setPointSizeF(size)
    f.setStyleHint(QFont.Monospace)
    return f


def display_font(size: float = 12.0) -> QFont:
    f = QFont(DISPLAY)
    f.setPointSizeF(size)
    f.setCapitalization(QFont.AllUppercase)
    f.setLetterSpacing(QFont.PercentageSpacing, 104)
    return f


def system_prefers_dark() -> bool:
    app = QApplication.instance()
    try:
        from PySide6.QtCore import Qt
        return app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except AttributeError:
        return True


def apply(app: QApplication, mode: str = "system") -> Tokens:
    """mode: 'system', 'dark' or 'light'."""
    global T
    dark = system_prefers_dark() if mode == "system" else mode == "dark"
    T = DARK if dark else LIGHT
    app.setStyle("Fusion")
    pal = QPalette()
    roles = {
        QPalette.Window: T.bg, QPalette.WindowText: T.ink, QPalette.Base: T.raise_,
        QPalette.AlternateBase: T.surface, QPalette.Text: T.ink, QPalette.Button: T.surface,
        QPalette.ButtonText: T.ink, QPalette.Highlight: T.accent, QPalette.HighlightedText: T.accent_ink,
        QPalette.ToolTipBase: T.ink, QPalette.ToolTipText: T.bg, QPalette.PlaceholderText: T.muted,
        QPalette.Link: T.accent, QPalette.Mid: T.line, QPalette.Dark: T.line, QPalette.Light: T.raise_,
    }
    for role, c in roles.items():
        pal.setColor(role, QColor(c))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(T.muted))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(T.muted))
    pal.setColor(QPalette.Disabled, QPalette.WindowText, QColor(T.muted))
    app.setPalette(pal)
    app.setFont(body_font(10))
    app.setStyleSheet(stylesheet(T))
    return T


def stylesheet(t: Tokens) -> str:
    return f"""
* {{ outline: 0; }}
QMainWindow, QDialog {{ background: {t.bg}; }}
QWidget {{ color: {t.ink}; }}
QToolTip {{ background: {t.ink}; color: {t.bg}; border: 0; padding: 5px 8px;
            font-family: "{MONO}"; font-size: 9pt; }}

/* ---- menu bar and menus ---- */
QMenuBar {{ background: {t.surface}; border-bottom: 1px solid {t.line}; padding: 2px 6px; }}
QMenuBar::item {{ padding: 5px 10px; border-radius: 4px; background: transparent; }}
QMenuBar::item:selected {{ background: {t.accent_soft}; }}
QMenu {{ background: {t.raise_}; border: 1px solid {t.line}; padding: 5px; border-radius: 6px; }}
QMenu::item {{ padding: 6px 28px 6px 12px; border-radius: 4px; }}
QMenu::item:selected {{ background: {t.accent_soft}; color: {t.ink}; }}
QMenu::item:disabled {{ color: {t.muted}; }}
QMenu::separator {{ height: 1px; background: {t.line}; margin: 5px 6px; }}
QMenu::icon {{ padding-left: 8px; }}

/* ---- main toolbar (large buttons with text below, as in REW) ---- */
QToolBar#MainToolBar {{ background: {t.surface}; border: 0; border-bottom: 1px solid {t.line};
                        padding: 6px 10px; spacing: 2px; }}
QToolBar#MainToolBar QToolButton {{ padding: 5px 9px 4px; border-radius: 6px; border: 1px solid transparent;
                                     color: {t.ink}; font-size: 9pt; min-width: 54px; }}
QToolBar#MainToolBar QToolButton:hover {{ background: {t.raise_}; border-color: {t.line}; }}
QToolBar#MainToolBar QToolButton:pressed, QToolBar#MainToolBar QToolButton:checked {{
    background: {t.accent_soft}; border-color: {t.accent}; }}
QToolBar#MainToolBar QToolButton#Primary {{ background: {t.accent}; color: {t.accent_ink}; border-color: {t.accent}; }}
QToolBar#MainToolBar QToolButton#Primary:hover {{ background: {t.accent}; border-color: {t.ink}; }}
QToolBar::separator {{ width: 1px; background: {t.line}; margin: 6px 8px; }}
QLabel#AppTitle {{ font-family: "{DISPLAY}"; font-size: 17pt; letter-spacing: 1px; color: {t.ink};
                   padding: 0 14px 0 4px; }}
QLineEdit#ProjectName {{ font-family: "{BODY}"; font-size: 10.5pt; background: transparent;
                         border: 1px solid transparent; border-radius: 4px; padding: 3px 6px; min-width: 180px; }}
QLineEdit#ProjectName:hover {{ border-color: {t.line}; }}
QLineEdit#ProjectName:focus {{ border-color: {t.accent}; background: {t.raise_}; }}
QLabel#Dirty {{ color: {t.warn}; font-family: "{MONO}"; font-size: 9pt; }}

/* ---- view toolbar above the 3D view ---- */
QToolBar#ViewToolBar {{ background: transparent; border: 0; spacing: 4px; padding: 0; }}
QToolBar#ViewToolBar QToolButton {{ padding: 4px 9px; border: 1px solid {t.line}; border-radius: 5px;
                                     background: {t.surface}; font-size: 9pt; }}
QToolBar#ViewToolBar QToolButton:hover {{ border-color: {t.muted}; }}
QToolBar#ViewToolBar QToolButton:checked {{ background: {t.accent}; color: {t.accent_ink}; border-color: {t.accent}; }}
QToolBar#ViewToolBar QToolButton::menu-indicator {{ image: none; width: 0; }}

/* ---- docked panels ---- */
QMainWindow::separator {{ background: {t.bg}; width: 8px; height: 8px; }}
QMainWindow::separator:hover {{ background: {t.accent_soft}; }}
QDockWidget {{ titlebar-close-icon: none; font-family: "{DISPLAY}"; }}
QDockWidget::title {{ background: transparent; padding: 8px 10px 4px; text-align: left; }}

/* ---- tabs ---- */
QTabWidget::pane {{ border: 1px solid {t.line}; border-radius: 8px; background: {t.surface}; top: -1px; }}
QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{ background: transparent; color: {t.muted}; padding: 7px 14px; margin-right: 2px;
               border: 1px solid transparent; border-bottom: 2px solid transparent;
               font-family: "{DISPLAY}"; font-size: 11pt; letter-spacing: 1px; }}
QTabBar::tab:hover {{ color: {t.ink}; }}
QTabBar::tab:selected {{ color: {t.ink}; border-bottom: 2px solid {t.accent}; }}
QTabWidget#MainTabs::pane {{ background: {t.bg}; border: 0; }}
QTabWidget#LeftTabs > QTabBar::tab {{ font-size: 10.5pt; padding: 7px 9px; margin-right: 0; }}
QTabWidget#MainTabs > QTabBar::tab {{ font-size: 11.5pt; padding: 8px 9px; margin-right: 0; }}
QTableWidget#Dense::item {{ padding: 2px 3px; }}

/* ---- sections/cards ---- */
QFrame#Card {{ background: {t.surface}; border: 1px solid {t.line}; border-radius: 6px; }}
QFrame#Viewport {{ background: {t.scene}; border: 1px solid {t.line}; border-radius: 8px; }}
QLabel#SectionTitle {{ font-family: "{DISPLAY}"; font-size: 11.5pt; letter-spacing: 1px; color: {t.ink}; }}
QLabel#FieldLabel {{ font-size: 8pt; letter-spacing: 1px; color: {t.muted}; }}
QLabel#Hint, QLabel[hint="true"] {{ color: {t.muted}; font-size: 9pt; }}
QLabel#Warn {{ color: {t.danger}; font-size: 9pt; }}
QLabel#Mono {{ font-family: "{MONO}"; font-size: 9pt; color: {t.muted}; }}
QFrame#Stat {{ background: {t.surface}; border: 1px solid {t.line}; border-radius: 6px; }}
QLabel#StatKey {{ font-size: 8pt; letter-spacing: 1px; color: {t.muted}; }}
QLabel#StatValue {{ font-family: "{DISPLAY}"; font-size: 18pt; color: {t.ink}; }}
QLabel#StatSub {{ font-size: 8.5pt; color: {t.muted}; }}

/* ---- input ---- */
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {{
    background: {t.raise_}; border: 1px solid {t.line}; border-radius: 4px; padding: 4px 6px;
    selection-background-color: {t.accent}; selection-color: {t.accent_ink}; min-height: 18px; }}
QDoubleSpinBox, QSpinBox {{ font-family: "{MONO}"; font-size: 9.5pt; padding-right: 16px; }}
QDoubleSpinBox::up-button, QSpinBox::up-button {{ subcontrol-origin: border; subcontrol-position: top right;
    width: 15px; border: 0; background: transparent; margin-top: 2px; }}
QDoubleSpinBox::down-button, QSpinBox::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right;
    width: 15px; border: 0; background: transparent; margin-bottom: 2px; }}
QDoubleSpinBox::up-arrow, QSpinBox::up-arrow {{ image: url("{_chevron_svg(t.muted, True)}"); width: 8px; height: 8px; }}
QDoubleSpinBox::down-arrow, QSpinBox::down-arrow {{ image: url("{_chevron_svg(t.muted, False)}"); width: 8px; height: 8px; }}
QDoubleSpinBox::up-arrow:hover, QSpinBox::up-arrow:hover {{ image: url("{_chevron_svg(t.accent, True)}"); }}
QDoubleSpinBox::down-arrow:hover, QSpinBox::down-arrow:hover {{ image: url("{_chevron_svg(t.accent, False)}"); }}
QComboBox::down-arrow {{ image: url("{_chevron_svg(t.muted, False)}"); width: 9px; height: 9px; }}
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus {{ border-color: {t.accent}; }}
QLineEdit:hover, QDoubleSpinBox:hover, QComboBox:hover {{ border-color: {t.muted}; }}
QComboBox::drop-down {{ border: 0; width: 18px; }}
QComboBox QAbstractItemView {{ background: {t.raise_}; border: 1px solid {t.line}; padding: 4px;
                               selection-background-color: {t.accent_soft}; selection-color: {t.ink}; }}
QCheckBox {{ spacing: 7px; }}
QCheckBox::indicator, QTreeView::indicator, QListView::indicator {{ width: 15px; height: 15px;
    border: 1px solid {t.muted}; border-radius: 3px; background: {t.raise_}; }}
QCheckBox::indicator:checked, QTreeView::indicator:checked, QListView::indicator:checked {{
    background: {t.accent}; border-color: {t.accent}; image: url("{_check_svg(t.accent_ink)}"); }}
QTreeView::indicator:indeterminate {{ background: {t.accent_soft}; border-color: {t.accent}; }}
QCheckBox::indicator:hover, QTreeView::indicator:hover, QListView::indicator:hover {{ border-color: {t.accent}; }}

/* ---- buttons ---- */
QPushButton {{ background: {t.raise_}; border: 1px solid {t.line}; border-radius: 4px; padding: 6px 12px; }}
QPushButton:hover {{ border-color: {t.muted}; }}
QPushButton:pressed {{ background: {t.accent_soft}; }}
QPushButton:disabled {{ color: {t.muted}; }}
QPushButton#Primary {{ background: {t.accent}; color: {t.accent_ink}; border-color: {t.accent}; font-weight: 500; }}
QPushButton#Primary:hover {{ border-color: {t.ink}; }}
QPushButton#Primary:disabled {{ background: {t.accent_soft}; color: {t.muted}; border-color: {t.line}; }}
QToolButton#Icon {{ border: 1px solid transparent; border-radius: 4px; padding: 3px; background: transparent; }}
QToolButton#Icon:hover {{ border-color: {t.line}; background: {t.raise_}; }}
QPushButton#ModeChip {{ font-family: "{MONO}"; font-size: 9pt; padding: 4px 7px; text-align: left; }}
QPushButton#ModeChip:checked {{ background: {t.accent_soft}; border-color: {t.accent}; }}
QPushButton#ModeChip[axial="true"] {{ font-weight: 600; }}

/* ---- tables and lists ---- */
QTableWidget, QTreeWidget, QListWidget {{ background: {t.raise_}; border: 1px solid {t.line}; border-radius: 6px;
    gridline-color: {t.line}; alternate-background-color: {t.surface};
    selection-background-color: {t.accent_soft}; selection-color: {t.ink}; }}
QTableWidget::item, QTreeWidget::item {{ padding: 3px 6px; }}
QHeaderView::section {{ background: {t.surface}; color: {t.muted}; border: 0; border-bottom: 1px solid {t.line};
    padding: 6px; font-size: 8pt; letter-spacing: 1px; }}
QTableCornerButton::section {{ background: {t.surface}; border: 0; }}
QListWidget#Cards {{ background: transparent; border: 0; }}
QListWidget#Cards::item {{ border: 0; padding: 0; margin: 0 0 6px 0; background: transparent; }}
QListWidget#Cards::item:selected {{ background: transparent; }}
QFrame#ObjCard {{ background: {t.raise_}; border: 1px solid {t.line}; border-radius: 6px; }}
QFrame#ObjCard[selected="true"] {{ border: 1px solid {t.accent}; background: {t.accent_soft}; }}
QLabel#CardName {{ font-weight: 500; }}

/* ---- scroll bars ---- */
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {t.line}; border-radius: 3px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {t.muted}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {t.line}; border-radius: 3px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QScrollArea {{ background: transparent; border: 0; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}

/* ---- status bar ---- */
QStatusBar {{ background: {t.surface}; border-top: 1px solid {t.line}; color: {t.muted}; }}
QStatusBar QLabel {{ font-family: "{MONO}"; font-size: 9pt; color: {t.muted}; padding: 0 10px;
                     border-left: 1px solid {t.line}; }}
QStatusBar::item {{ border: 0; }}
QSplitter::handle {{ background: {t.bg}; }}
"""


_SVG_CACHE: dict[str, str] = {}


def _chevron_svg(color: str, up: bool) -> str:
    key = f"chev-{'up' if up else 'down'}-{color}"
    if key not in _SVG_CACHE:
        d = "M3 10l5-5 5 5" if up else "M3 6l5 5 5-5"
        _SVG_CACHE[key] = _write_svg(key, f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" '
                                          f'stroke-linecap="round" stroke-linejoin="round"/>')
    return _SVG_CACHE[key]


def _write_svg(key: str, body: str) -> str:
    import tempfile
    d = Path(tempfile.gettempdir()) / "rumsakustik-ui"
    d.mkdir(exist_ok=True)
    p = d / f"{key.replace('#', '')}.svg"
    p.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">{body}</svg>')
    return p.as_posix()


def _check_svg(color: str) -> str:
    """Tick icon as a file (Qt style sheets cannot embed SVG directly)."""
    if color in _SVG_CACHE:
        return _SVG_CACHE[color]
    import tempfile
    d = Path(tempfile.gettempdir()) / "rumsakustik-ui"
    d.mkdir(exist_ok=True)
    p = d / f"check-{color.strip('#')}.svg"
    p.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><path d="M3.5 8.5l3 3 6-7" '
                 f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>')
    _SVG_CACHE[color] = p.as_posix()
    return _SVG_CACHE[color]


_MEAS_EXTRA = {"light": ("#b5446e", "#1f6fb2", "#6f7d00", "#9a5b2e"),
               "dark": ("#ef7fa8", "#6aa9ec", "#c3d45a", "#d79a6a")}


def meas_color(i: int) -> str:
    """Colour of measurement number i. The theme's curve colours first, then four more."""
    pal = T.curves + _MEAS_EXTRA.get(T.name, _MEAS_EXTRA["dark"])
    return pal[i % len(pal)]
