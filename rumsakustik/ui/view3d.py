"""The 3D view: the room, the objects and the overlays, with view buttons as in a CAD program."""

from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyside6")

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QFrame, QMenu, QToolBar, QToolButton, QVBoxLayout, QWidget, QHBoxLayout

from ..rays import Path
from . import theme
from .common import icon, label

# Direction from the room centre to the camera, and what is up in the picture.
VIEWS = {
    "standard":   ("Standard view",             (0.9, -0.75, 0.9), (0, 0, 1)),
    "to_screen":  ("Towards the screen",              (1, 0, 0), (0, 0, 1)),
    "from_screen": ("From the screen",             (-1, 0, 0), (0, 0, 1)),
    "left":    ("From the left",           (0, -1, 0), (0, 0, 1)),
    "right":      ("From the right",             (0, 1, 0), (0, 0, 1)),
    "top":   ("Top (floor plan)", (0, 0, 1), (-1, 0, 0)),
    "bottom": ("From below",             (0, 0, -1), (-1, 0, 0)),
    "iso_bl":     ("Iso back–left",        (1, -1, 0.8), (0, 0, 1)),
    "iso_br":     ("Iso back–right",          (1, 1, 0.8), (0, 0, 1)),
    "iso_fl":     ("Iso front–left",       (-1, -1, 0.8), (0, 0, 1)),
    "iso_fr":     ("Iso front–right",         (-1, 1, 0.8), (0, 0, 1)),
}


class View3D(QWidget):
    def __init__(self, actions: dict):
        super().__init__()
        self.flags = {"screen": True, "labels": True, "axes": True}
        self.obj_actors: list[str] = []
        self.room = None
        self._camera_set = False
        self._planes: list = []
        self._cloud = None
        self._path_actors: list[str] = []

        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 12)
        v.setSpacing(8)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self.toolbar = self._toolbar(actions)
        top.addWidget(self.toolbar)
        top.addStretch()
        self.caption = label("", "Mono")
        top.addWidget(self.caption)
        v.addLayout(top)

        frame = QFrame()
        frame.setObjectName("Viewport")
        fl = QVBoxLayout(frame)
        fl.setContentsMargins(1, 1, 1, 1)
        self.plotter = QtInteractor(frame)
        fl.addWidget(self.plotter.interactor)
        v.addWidget(frame, 1)
        self.legend = label("", "Hint")
        self.legend.setTextFormat(Qt.RichText)
        v.addWidget(self.legend)
        self.apply_theme()

    def _toolbar(self, a: dict) -> QToolBar:
        tb = QToolBar("Vy")
        tb.setObjectName("ViewToolBar")
        tb.setIconSize(QSize(16, 16))
        tb.setMovable(False)

        def btn(key, text):
            b = QToolButton()
            a[key].setIconText(text)          # survives icon changes, unlike the text of the button
            b.setDefaultAction(a[key])
            b.setToolButtonStyle(tb.toolButtonStyle().ToolButtonTextBesideIcon)
            tb.addWidget(b)
            return b

        btn("reset", "Reset")
        btn("zoom", "Zoom")
        tb.addSeparator()
        for k, text in (("view_to_screen", "To screen"), ("view_from_screen", "From screen"), ("view_left", "Left"),
                        ("view_right", "Right"), ("view_top", "Top")):
            btn(k, text)
        iso = QToolButton()
        iso.setText("Iso")
        iso.setIcon(icon("iso"))
        iso.setToolButtonStyle(tb.toolButtonStyle().ToolButtonTextBesideIcon)
        iso.setPopupMode(QToolButton.InstantPopup)
        m = QMenu(iso)
        for k in ("view_iso_bl", "view_iso_br", "view_iso_fl", "view_iso_fr"):
            m.addAction(a[k])
        iso.setMenu(m)
        tb.addWidget(iso)
        tb.addSeparator()
        btn("ortho", "Ortho")
        tb.addSeparator()
        for k in ("show_screen", "show_labels", "show_axes"):
            b = QToolButton()
            b.setDefaultAction(a[k])
            b.setToolButtonStyle(tb.toolButtonStyle().ToolButtonIconOnly)
            tb.addWidget(b)
        return tb

    # ---------------------------------------------------------------- theme

    def apply_theme(self):
        self.plotter.set_background(theme.T.scene)
        self.plotter.add_axes(color=theme.T.muted, line_width=2, labels_off=False,
                              xlabel="x", ylabel="y", zlabel="z")
        if not self.flags["axes"]:
            self.plotter.hide_axes()
        dot = lambda c, ch="●": f"<span style='color:{c}; font-size:12pt'>{ch}</span>"
        self.legend.setText("&nbsp;&nbsp;&nbsp;".join([
            f"{dot(theme.T.k_listener)} Listener", f"{dot(theme.T.k_speaker, '■')} Speaker",
            f"{dot(theme.T.k_sub, '■')} Subwoofer", f"{dot(theme.T.k_gear, '■')} Equipment",
            f"{dot(theme.T.slope, '▰')} Sloping surface",
            "<span style='opacity:.7'>· Left mouse rotates · Shift pans · wheel zooms · Home resets</span>"]))

    # ---------------------------------------------------------------- drawing

    def draw_room(self, poly, room):
        self.room = room
        pts, faces, slope = [], [], []
        for fc in poly.faces:
            base = len(pts)
            pts.extend(fc.polygon)
            faces.extend([len(fc.polygon), *range(base, base + len(fc.polygon))])
            slope.append(fc.key.startswith("slope"))
        mesh = pv.PolyData(np.array(pts), np.array(faces))
        mesh.cell_data["colour"] = np.array([pv.Color(theme.T.slope if s else theme.T.wall).int_rgb for s in slope],
                                          dtype=np.uint8)
        self.plotter.add_mesh(mesh, scalars="colour", rgb=True, opacity=0.22, show_edges=False, name="room",
                              smooth_shading=False, ambient=0.35)
        edges = mesh.extract_feature_edges(boundary_edges=True, feature_edges=True, manifold_edges=False,
                                           non_manifold_edges=False, feature_angle=10)
        self.plotter.add_mesh(edges, color=theme.T.wire, line_width=2, name="room_edges")
        floor = pv.Plane(center=(room.L / 2, room.W / 2, 0.001), direction=(0, 0, 1),
                         i_size=room.L, j_size=room.W, i_resolution=max(1, round(room.L)),
                         j_resolution=max(1, round(room.W)))
        self.plotter.add_mesh(floor, style="wireframe", color=theme.T.line, line_width=1, name="floor_grid")
        if self.flags["screen"]:
            h = room.H * 0.45
            w = min(room.W * 0.8, h * 16 / 9)
            screen = pv.Plane(center=(0.02, room.W / 2, room.H * 0.52), direction=(1, 0, 0), i_size=h, j_size=w)
            self.plotter.add_mesh(screen, color=theme.T.raise_, ambient=0.6, name="screen")
            self.plotter.add_point_labels([[0.03, room.W / 2, room.H * 0.52 + h / 2 + 0.12]], ["SCREEN"],
                                          font_size=10, text_color=theme.T.muted, shape_opacity=0.0,
                                          name="screen_label", always_visible=True, show_points=False)
        else:
            self.plotter.remove_actor("screen")
            self.plotter.remove_actor("screen_label")
        if not self._camera_set:
            self._camera_set = True
            self.set_view("standard")
        self.plotter.render()

    def draw_objects(self, objects, selected: int = -1):
        for n in self.obj_actors:
            self.plotter.remove_actor(n)
        self.obj_actors = []
        pts, labels, colors = [], [], []
        for i, o in enumerate(objects):
            if o.kind == "subwoofer":
                geom = pv.Cube(center=o.pos, x_length=0.38, y_length=0.38, z_length=0.38)
            elif o.kind == "speaker":
                geom = pv.Cube(center=o.pos, x_length=0.3, y_length=0.22, z_length=0.42)
            elif o.kind == "listener":
                geom = pv.Sphere(radius=0.13, center=o.pos, theta_resolution=24, phi_resolution=24)
            else:
                geom = pv.Cube(center=o.pos, x_length=0.32, y_length=0.42, z_length=0.14)
            col = theme.kind_color(o.kind)
            name = f"obj{i}"
            self.plotter.add_mesh(geom, color=col, opacity=1.0 if o.active else 0.3, name=name,
                                  smooth_shading=True, specular=0.2, ambient=0.25)
            self.obj_actors.append(name)
            # a plumb line to the floor makes the height easier to read
            stem = pv.Line((o.x, o.y, 0), (o.x, o.y, max(o.z - 0.15, 0)))
            self.plotter.add_mesh(stem, color=col, line_width=1, opacity=0.6, name=f"stem{i}")
            self.obj_actors.append(f"stem{i}")
            if i == selected:
                ring = pv.Disc(center=(o.x, o.y, 0.005), inner=0.24, outer=0.3, normal=(0, 0, 1), c_res=48)
                self.plotter.add_mesh(ring, color=theme.T.accent, name="sel_ring")
                self.obj_actors.append("sel_ring")
            pts.append([o.x, o.y, o.z + 0.32])
            labels.append(o.name)
        if pts and self.flags["labels"]:
            self.plotter.add_point_labels(pts, labels, font_size=10, text_color=theme.T.ink, shape_opacity=0.85,
                                          shape_color=theme.T.surface, name="obj_labels", always_visible=True,
                                          show_points=False, margin=4, font_family="arial")
            self.obj_actors.append("obj_labels")
        self.plotter.render()

    def show_mode(self, ms, m: int, center):
        self.clear_overlay()
        g = ms.grid
        img = pv.ImageData(dimensions=np.array(g.dims) + 1, spacing=g.spacing, origin=(0, 0, 0))
        img.cell_data["pressure"] = ms.full_field(m).ravel(order="F")
        inside = img.extract_cells(np.flatnonzero(g.inside.reshape(g.dims).ravel(order="F")))
        slices = inside.cell_data_to_point_data().slice_orthogonal(x=center[0], y=center[1], z=center[2])
        self.plotter.add_mesh(slices, scalars="pressure", cmap="RdBu_r", clim=[-1, 1], name="mode", opacity=0.92,
                              ambient=0.5,
                              scalar_bar_args={"title": "Relative pressure", "n_labels": 3, "color": theme.T.muted,
                                               "vertical": True, "position_x": 0.9, "position_y": 0.22,
                                               "height": 0.5, "width": 0.045, "fmt": "%.0f",
                                               "title_font_size": 12, "label_font_size": 11})
        lab = ms.labels[m] if ms.method == "analytic" else ("pressure chamber" if m == 0 else f"mode {m}")
        self.caption.setText(f"MODE  {ms.freqs[m]:.1f} Hz  ·  {lab}")
        self.plotter.render()

    def clear_overlay(self):
        """Remove whatever is drawn in the room: mode shape, pressure map, waves or reflections."""
        self.plotter.remove_actor("mode")
        for i in range(3):
            self.plotter.remove_actor(f"plane{i}")
        self.plotter.remove_actor("cloud")
        self._cloud = None
        for n in self._path_actors:
            self.plotter.remove_actor(n)
        self._planes, self._path_actors = [], []
        for title in list(self.plotter.scalar_bars.keys()):
            self.plotter.remove_scalar_bar(title)
        self.caption.setText("")
        self.plotter.render()

    def show_planes(self, grid, index, which, cmap: str, clim, title: str, opacity=0.95):
        """Planes through the room whose values are set with update_planes(). which: axes to show."""
        self.clear_overlay()
        inside = grid.inside.reshape(grid.dims)
        bar = {"title": title, "n_labels": 3, "color": theme.T.muted, "vertical": True, "position_x": 0.9,
               "position_y": 0.22, "height": 0.5, "width": 0.045, "fmt": "%.0f", "title_font_size": 12,
               "label_font_size": 11}
        for axis in which:
            others = [a for a in range(3) if a != axis]
            mask = np.take(inside, index[axis], axis=axis)
            dims, origin = np.ones(3, dtype=int), np.zeros(3)
            dims[others] = mask.shape
            origin[others] = grid.spacing[others] / 2
            origin[axis] = (index[axis] + 0.5) * grid.spacing[axis]
            img = pv.ImageData(dimensions=dims, spacing=grid.spacing, origin=origin)
            full = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]
            if not full.any():
                continue
            mesh = img.extract_cells(np.flatnonzero(full.ravel(order="F")))
            ids = np.asarray(mesh.point_data["vtkOriginalPointIds"])
            mesh.point_data["value"] = np.zeros(mesh.n_points, dtype=np.float32)
            mesh.set_active_scalars("value")
            self.plotter.add_mesh(mesh, scalars="value", cmap=cmap, clim=clim, opacity=opacity, name=f"plane{axis}",
                                  lighting=False, show_scalar_bar=not self._planes, scalar_bar_args=bar,
                                  interpolate_before_map=True)
            self._planes.append((axis, mesh, ids))

    def update_planes(self, values, caption: str = ""):
        """values: one 2D array per axis (x, y, z)."""
        for axis, mesh, ids in self._planes:
            mesh.point_data["value"][:] = values[axis].ravel(order="F")[ids]
            mesh.GetPointData().GetScalars().Modified()
        self.caption.setText(caption)
        self.plotter.render()

    def show_cloud(self, points: np.ndarray, size: float):
        """Dots spread through the room; update_cloud() makes them light up. size: radius in metres."""
        self.clear_overlay()
        cloud = pv.PolyData(np.asarray(points, dtype=np.float32))
        cloud.point_data["rgba"] = np.zeros((len(points), 4), dtype=np.uint8)
        self.plotter.add_mesh(cloud, scalars="rgba", rgba=True, style="points_gaussian", emissive=False,
                              point_size=1, name="cloud", lighting=False, show_scalar_bar=False)
        mapper = self.plotter.actors["cloud"].mapper
        mapper.SetScaleFactor(size)
        self._cloud = cloud

    def update_cloud(self, values: np.ndarray, caption: str = ""):
        """values: pressure per dot, about -1..1. Quiet dots are invisible."""
        if self._cloud is None:
            return
        v = np.clip(values, -1, 1)
        a = np.clip((np.abs(v) - 0.22) / 0.6, 0, 1)
        warm, cool = ((255, 120, 70), (70, 170, 255)) if theme.T.name == "dark" else ((200, 50, 20), (20, 80, 190))
        rgba = self._cloud.point_data["rgba"]
        rgba[:, :3] = np.where(v[:, None] > 0, warm, cool)
        rgba[:, 3] = (a**1.2 * 210).astype(np.uint8)
        self._cloud.GetPointData().GetScalars().Modified()
        self._cloud.Modified()
        self.caption.setText(caption)
        self.plotter.render()

    def show_paths(self, paths: list[Path], colors: list[str], selected: int = -1):
        self.clear_overlay()
        for i, (p, col) in enumerate(zip(paths, colors)):
            hit = i == selected
            line = pv.lines_from_points(p.points)
            self.plotter.add_mesh(line, color=col, line_width=5 if hit else 2, name=f"path{i}",
                                  opacity=1.0 if hit or selected < 0 else 0.25, lighting=False)
            self._path_actors.append(f"path{i}")
        if 0 <= selected < len(paths) and len(paths[selected].points) > 2:
            self.plotter.add_mesh(pv.PolyData(paths[selected].points[1:-1]), color=colors[selected], point_size=16,
                                  render_points_as_spheres=True, name="bounces")
            self._path_actors.append("bounces")
        self.plotter.render()

    # ---------------------------------------------------------------- camera

    def set_view(self, key: str):
        if self.room is None:
            return
        _, vec, up = VIEWS[key]
        r = self.room
        c = np.array([r.L / 2, r.W / 2, r.H / 2])
        v = np.array(vec, dtype=float)
        v /= np.linalg.norm(v)
        self.plotter.camera_position = [tuple(c + v * 3 * max(r.L, r.W, r.H)), tuple(c), up]
        self.plotter.reset_camera()
        self.plotter.render()

    def zoom_to_room(self):
        self.plotter.reset_camera()
        self.plotter.render()

    def set_orthographic(self, on: bool):
        if on:
            self.plotter.enable_parallel_projection()
        else:
            self.plotter.disable_parallel_projection()
        self.plotter.reset_camera()
        self.plotter.render()

    def set_flag(self, key: str, on: bool, poly=None, objects=None, selected=-1):
        self.flags[key] = on
        if key == "axes":
            self.plotter.show_axes() if on else self.plotter.hide_axes()
            self.plotter.render()
        elif key == "screen" and poly is not None:
            self.draw_room(poly, self.room)
        elif key == "labels" and objects is not None:
            self.draw_objects(objects, selected)

    def close(self):
        self.plotter.close()
