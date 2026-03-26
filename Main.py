"""
MEG & MRI Joint Viewer — PyQt6 edition
======================================
MEG является ведущим датасетом. МРТ подгружается опционально как фоновый анатомический слой.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Optional

import numpy as np
import pyvista as pv

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QObject, pyqtSlot, QEvent
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QPushButton, QLabel, QFileDialog,
    QStatusBar, QGroupBox, QProgressBar,
    QMessageBox, QFrame, QDoubleSpinBox
)
from PyQt6.QtGui import QPalette, QColor, QMouseEvent

from pyvistaqt import QtInteractor

from Probe_mri import MRI
from Probe_meg import MEG
from Probe_sensors import Sensors


# ─────────────────────────────────────────────────────────────────────────────
# Workers
# ─────────────────────────────────────────────────────────────────────────────

class MegLoader(QObject):
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool, str)

    def __init__(self, meg: MEG, sensors: Sensors, meg_path: str):
        super().__init__()
        self._meg = meg
        self._sensors = sensors
        self._meg_path = meg_path
        self.sensors_ok = False

    @pyqtSlot()
    def run(self):
        try:
            self.progress.emit("Загрузка MEG-данных…")
            ok = self._meg.load_data(self._meg_path)
            if not ok:
                self.finished.emit(False, "Не удалось загрузить MEG")
                return
            self.progress.emit("Загрузка датчиков…")
            self.sensors_ok = self._sensors.load_data(self._meg_path)
            self.finished.emit(True, "")
        except Exception as exc:
            self.finished.emit(False, str(exc))


class MriLoader(QObject):
    finished = pyqtSignal(bool, str)

    def __init__(self, mri: MRI, path: str):
        super().__init__()
        self._mri = mri
        self._path = path

    @pyqtSlot()
    def run(self):
        try:
            ok = self._mri.load_data(self._path)
            self.finished.emit(ok, self._path if ok else "")
        except Exception as exc:
            self.finished.emit(False, str(exc))


class MegFilterWorker(QObject):
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool, str)

    def __init__(self, meg: MEG, fmin: float, fmax: float):
        super().__init__()
        self._meg = meg
        self.fmin = fmin
        self.fmax = fmax

    @pyqtSlot()
    def run(self):
        try:
            self.progress.emit(f"Применение фильтра {self.fmin}-{self.fmax} Гц...")
            self._meg.update_power_grid(self.fmin, self.fmax)
            self.finished.emit(True, "")
        except Exception as exc:
            self.finished.emit(False, str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# Viewer
# ─────────────────────────────────────────────────────────────────────────────

class Viewer(QWidget):
    # Сигнал: координаты изменились (cx, cy, cz)
    coords_changed = pyqtSignal(float, float, float)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.meg: Optional[MEG] = None
        self.mri: Optional[MRI] = None
        self.meg_sensors = None
        self.sensors_obj: Optional[Sensors] = None  # Сохраняем объект для проекций

        self.log_max: Optional[float] = None
        self.log_min: Optional[float] = None

        self.ix = self.iy = self.iz = 0
        self.first_render = True

        # Флаг для отслеживания перетаскивания в 2D-окнах
        self._is_2d_drag = False

        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(self, shape=(2, 2), border=False)
        self.plotter.set_background("#121212")

        # Одиночный левый клик — навигация по 2D-срезам
        self.plotter.enable_point_picking(
            callback=self._on_click_2d,
            show_message=False,
            show_point=False,
            left_clicking=True,
        )

        # Двойной клик и блокировку перетаскивания перехватываем через eventFilter
        self.plotter.interactor.installEventFilter(self)

        layout.addWidget(self.plotter.interactor)

    # ── eventFilter: защита 2D-окон от вращения и двойной клик ───────────────

    def eventFilter(self, obj, event: QEvent) -> bool:
        if obj is self.plotter.interactor:
            etype = event.type()

            # 1. Блокировка 3D-вращения для 2D-видов
            if etype == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                x = event.position().x()
                y = event.position().y()
                w = self.plotter.interactor.width()
                h = self.plotter.interactor.height()
                # 3D окно у нас (1,1) — правый нижний квадрант.
                # Если клик НЕ в нём — значит мы в 2D-окне.
                if not (x > w / 2 and y > h / 2):
                    self._is_2d_drag = True

            elif etype == QEvent.Type.MouseMove:
                if self._is_2d_drag and (event.buttons() & Qt.MouseButton.LeftButton):
                    # Разрешаем панорамирование (стандартное поведение PyVista: Shift + LeftClick)
                    if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                        return False
                    # В противном случае блокируем вращение камеры
                    return True

            elif etype == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                self._is_2d_drag = False

            # 2. Обработка двойного клика в 3D (как было)
            if (etype == QEvent.Type.MouseButtonDblClick
                    and event.button() == Qt.MouseButton.LeftButton):   # type: ignore[attr-defined]
                self._pick_3d_at(event.position().x(), event.position().y())
                return True   # событие обработано, вращение не запускаем

        return super().eventFilter(obj, event)

    def _pick_3d_at(self, win_x: float, win_y: float):
        """Определяет, попал ли двойной клик в квадрант (1,1), и выполняет пикинг."""
        if self.meg is None:
            return

        # Размеры окна рендера
        w = self.plotter.interactor.width()
        h = self.plotter.interactor.height()
        half_w = w / 2
        half_h = h / 2

        # Квадрант (1,1) — правый нижний
        if win_x < half_w or win_y < half_h:
            return  # клик не в 3D-квадранте

        # Переводим в координаты VTK (origin = bottom-left)
        vtk_x = int(win_x)
        vtk_y = int(h - win_y)

        picker = self.plotter.renderer.GetRenderWindow().GetInteractor()
        picker  # noqa — используем vtkCellPicker напрямую

        import vtk
        cell_picker = vtk.vtkCellPicker()
        cell_picker.SetTolerance(0.005)
        cell_picker.Pick(vtk_x, vtk_y, 0, self.plotter.renderers[3])  # renderer subplot(1,1)

        pos = cell_picker.GetPickPosition()
        if pos == (0.0, 0.0, 0.0) and cell_picker.GetCellId() == -1:
            return  # промах

        cx, cy, cz = pos
        self.ix = int(np.argmin(np.abs(self.meg.meg_x - cx)))
        self.iy = int(np.argmin(np.abs(self.meg.meg_y - cy)))
        self.iz = int(np.argmin(np.abs(self.meg.meg_z - cz)))
        self.update_view()

    # ── Публичные методы ─────────────────────────────────────────────────────

    def init_meg(self, meg: MEG, sensors: Optional[Sensors]):
        self.meg = meg
        self.sensors_obj = sensors
        if sensors:
            self.meg_sensors = sensors.sensors_mesh
        self.ix = len(meg.meg_x) // 2
        self.iy = len(meg.meg_y) // 2
        self.iz = len(meg.meg_z) // 2
        self.first_render = True
        self.log_max = self.log_min = None
        self.update_view()

    def set_mri(self, mri: MRI):
        self.mri = mri
        self.update_view()

    def update_meg_filter(self):
        self.log_max = self.log_min = None
        self.update_view()

    def reset_all(self):
        self.meg = self.mri = self.meg_sensors = self.sensors_obj = None
        self.log_max = self.log_min = None
        self.plotter.clear()
        gc.collect()

    # ── Колбэки ─────────────────────────────────────────────────────────────

    def _on_click_2d(self, point):
        if point is None or len(point) != 3 or self.meg is None:
            return
        cx, cy, cz = point
        self.ix = int(np.argmin(np.abs(self.meg.meg_x - cx)))
        self.iy = int(np.argmin(np.abs(self.meg.meg_y - cy)))
        self.iz = int(np.argmin(np.abs(self.meg.meg_z - cz)))
        self.update_view()

    # ── Рендер ───────────────────────────────────────────────────────────────

    def update_view(self):
        if self.meg is None or self.meg.meg_x is None:
            return

        cx = self.meg.meg_x[self.ix]
        cy = self.meg.meg_y[self.iy]
        cz = self.meg.meg_z[self.iz]

        if self.log_max is None:
            pows = self.meg.meg_grid.point_data["Power"]
            valid = pows[pows > 0]
            if len(valid) > 0:
                log_all = np.log10(valid + 1e-15)
                self.log_min = float(log_all.min())
                self.log_max = float(log_all.max())
            else:
                self.log_min, self.log_max = 0.0, 1.0

        self._draw_sagittal(cx, cy, cz)
        self._draw_coronal(cx, cy, cz)
        self._draw_axial(cx, cy, cz)
        self._draw_3d(cx, cy, cz)

        self.first_render = False
        self.plotter.render()

        # Уведомляем MainWindow об изменении координат
        self.coords_changed.emit(cx, cy, cz)

    def _meg_slice_mesh(self, grid, scalars_name: str):
        return grid.threshold(self.log_min, scalars=scalars_name)

    def _draw_sagittal(self, cx, cy, cz):
        self.plotter.subplot(0, 0)

        if self.mri is not None:
            mri_iy = int(np.argmin(np.abs(self.mri.y_vals - cy)))
            mri_cy = self.mri.y_vals[mri_iy]
            sag_mri = pv.RectilinearGrid(self.mri.x_vals, np.array([mri_cy]), self.mri.z_vals)
            sag_mri.point_data["MRI"] = self.mri.mri_data[:, mri_iy, :].flatten(order="F")
            self.plotter.add_mesh(sag_mri, scalars="MRI", cmap="gray", name="sag_mri",
                                  show_scalar_bar=False, pickable=True)
        else:
            self.plotter.remove_actor("sag_mri")

        nx, ny, nz = len(self.meg.meg_x), len(self.meg.meg_y), len(self.meg.meg_z)
        raw_power = self.meg.meg_grid.point_data["Power"].reshape((nx, ny, nz), order="F")
        raw_slice = raw_power[:, self.iy, :]
        sag_meg = pv.RectilinearGrid(self.meg.meg_x, np.array([cy]), self.meg.meg_z)
        sag_meg.point_data["LogPower"] = np.log10(raw_slice + 1e-15).flatten(order="F")
        threshed = self._meg_slice_mesh(sag_meg, "LogPower")
        if threshed.n_points > 0:
            self.plotter.add_mesh(threshed, scalars="LogPower", cmap="hot",
                                  clim=[self.log_min, self.log_max], name="sag_meg",
                                  show_scalar_bar=False, pickable=True, opacity=0.8)
        else:
            self.plotter.remove_actor("sag_meg")

        cross_y = cy + 1.0
        x_min, x_max = self.meg.meg_x[0], self.meg.meg_x[-1]
        z_min, z_max = self.meg.meg_z[0], self.meg.meg_z[-1]
        self.plotter.add_mesh(pv.Line((cx, cross_y, z_min), (cx, cross_y, z_max)),
                              color="cyan", name="sag_v", line_width=2)
        self.plotter.add_mesh(pv.Line((x_min, cross_y, cz), (x_max, cross_y, cz)),
                              color="cyan", name="sag_h", line_width=2)
        self.plotter.add_text(f"Y: {cy:.1f} mm", name="sag_coord",
                              color="#888888", font_size=7, position="upper_left")

        # Отрисовка проекции датчиков (неактивные для кликов)
        if self.sensors_obj is not None:
            sag_sensors = self.sensors_obj.project_to_plane(axis='y', coord=cy)
            if sag_sensors is not None:
                self.plotter.add_mesh(sag_sensors, color="cyan", name="sensors_2d_sag",
                                      render_points_as_spheres=True, point_size=5,
                                      pickable=False)

        if self.first_render:
            self.plotter.camera.position = (cx, cy + 500, cz)
            self.plotter.camera.focal_point = (cx, cy, cz)
            self.plotter.camera.up = (0, 0, 1)
            self.plotter.camera.parallel_projection = True
        self.plotter.reset_camera_clipping_range()

    def _draw_coronal(self, cx, cy, cz):
        self.plotter.subplot(0, 1)

        if self.mri is not None:
            mri_ix = int(np.argmin(np.abs(self.mri.x_vals - cx)))
            mri_cx = self.mri.x_vals[mri_ix]
            cor_mri = pv.RectilinearGrid(np.array([mri_cx]), self.mri.y_vals, self.mri.z_vals)
            cor_mri.point_data["MRI"] = self.mri.mri_data[mri_ix, :, :].flatten(order="F")
            self.plotter.add_mesh(cor_mri, scalars="MRI", cmap="gray", name="cor_mri",
                                  show_scalar_bar=False, pickable=True)
        else:
            self.plotter.remove_actor("cor_mri")

        nx, ny, nz = len(self.meg.meg_x), len(self.meg.meg_y), len(self.meg.meg_z)
        raw_power = self.meg.meg_grid.point_data["Power"].reshape((nx, ny, nz), order="F")
        raw_slice = raw_power[self.ix, :, :]
        cor_meg = pv.RectilinearGrid(np.array([cx]), self.meg.meg_y, self.meg.meg_z)
        cor_meg.point_data["LogPower"] = np.log10(raw_slice + 1e-15).flatten(order="F")
        threshed = self._meg_slice_mesh(cor_meg, "LogPower")
        if threshed.n_points > 0:
            self.plotter.add_mesh(threshed, scalars="LogPower", cmap="hot",
                                  clim=[self.log_min, self.log_max], name="cor_meg",
                                  show_scalar_bar=False, pickable=True, opacity=0.8)
        else:
            self.plotter.remove_actor("cor_meg")

        cross_x = cx - 1.0
        y_min, y_max = self.meg.meg_y[0], self.meg.meg_y[-1]
        z_min, z_max = self.meg.meg_z[0], self.meg.meg_z[-1]
        self.plotter.add_mesh(pv.Line((cross_x, cy, z_min), (cross_x, cy, z_max)),
                              color="cyan", name="cor_v", line_width=2)
        self.plotter.add_mesh(pv.Line((cross_x, y_min, cz), (cross_x, y_max, cz)),
                              color="cyan", name="cor_h", line_width=2)
        self.plotter.add_text(f"X: {cx:.1f} mm", name="cor_coord",
                              color="#888888", font_size=7, position="upper_left")

        # Отрисовка проекции датчиков (неактивные для кликов)
        if self.sensors_obj is not None:
            cor_sensors = self.sensors_obj.project_to_plane(axis='x', coord=cx)
            if cor_sensors is not None:
                self.plotter.add_mesh(cor_sensors, color="cyan", name="sensors_2d_cor",
                                      render_points_as_spheres=True, point_size=5,
                                      pickable=False)

        if self.first_render:
            self.plotter.camera.position = (cx - 500, cy, cz)
            self.plotter.camera.focal_point = (cx, cy, cz)
            self.plotter.camera.up = (0, 0, 1)
            self.plotter.camera.parallel_projection = True
        self.plotter.reset_camera_clipping_range()

    def _draw_axial(self, cx, cy, cz):
        self.plotter.subplot(1, 0)

        if self.mri is not None:
            mri_iz = int(np.argmin(np.abs(self.mri.z_vals - cz)))
            mri_cz = self.mri.z_vals[mri_iz]
            axi_mri = pv.RectilinearGrid(self.mri.x_vals, self.mri.y_vals, np.array([mri_cz]))
            axi_mri.point_data["MRI"] = self.mri.mri_data[:, :, mri_iz].flatten(order="F")
            self.plotter.add_mesh(axi_mri, scalars="MRI", cmap="gray", name="axi_mri",
                                  show_scalar_bar=False, pickable=True)
        else:
            self.plotter.remove_actor("axi_mri")

        nx, ny, nz = len(self.meg.meg_x), len(self.meg.meg_y), len(self.meg.meg_z)
        raw_power = self.meg.meg_grid.point_data["Power"].reshape((nx, ny, nz), order="F")
        raw_slice = raw_power[:, :, self.iz]
        axi_meg = pv.RectilinearGrid(self.meg.meg_x, self.meg.meg_y, np.array([cz]))
        axi_meg.point_data["LogPower"] = np.log10(raw_slice + 1e-15).flatten(order="F")
        threshed = self._meg_slice_mesh(axi_meg, "LogPower")
        if threshed.n_points > 0:
            self.plotter.add_mesh(threshed, scalars="LogPower", cmap="hot",
                                  clim=[self.log_min, self.log_max], name="axi_meg",
                                  show_scalar_bar=False, pickable=True, opacity=0.8)
        else:
            self.plotter.remove_actor("axi_meg")

        cross_z = cz + 1.0
        x_min, x_max = self.meg.meg_x[0], self.meg.meg_x[-1]
        y_min, y_max = self.meg.meg_y[0], self.meg.meg_y[-1]
        self.plotter.add_mesh(pv.Line((cx, y_min, cross_z), (cx, y_max, cross_z)),
                              color="cyan", name="axi_v", line_width=2)
        self.plotter.add_mesh(pv.Line((x_min, cy, cross_z), (x_max, cy, cross_z)),
                              color="cyan", name="axi_h", line_width=2)
        self.plotter.add_text(f"Z: {cz:.1f} mm", name="axi_coord",
                              color="#888888", font_size=7, position="upper_left")

        # Отрисовка проекции датчиков (неактивные для кликов)
        if self.sensors_obj is not None:
            axi_sensors = self.sensors_obj.project_to_plane(axis='z', coord=cz)
            if axi_sensors is not None:
                self.plotter.add_mesh(axi_sensors, color="cyan", name="sensors_2d_axi",
                                      render_points_as_spheres=True, point_size=5,
                                      pickable=False)

        if self.first_render:
            self.plotter.view_xy()
            self.plotter.camera.up = (1, 0, 0)
            self.plotter.camera.parallel_projection = True
        self.plotter.reset_camera_clipping_range()

    def _draw_3d(self, cx, cy, cz):
        self.plotter.subplot(1, 1)

        x_min, x_max = self.meg.meg_x[0], self.meg.meg_x[-1]
        y_min, y_max = self.meg.meg_y[0], self.meg.meg_y[-1]
        z_min, z_max = self.meg.meg_z[0], self.meg.meg_z[-1]

        for name, p0, p1 in [
            ("3d_line_x", (x_min, cy, cz), (x_max, cy, cz)),
            ("3d_line_y", (cx, y_min, cz), (cx, y_max, cz)),
            ("3d_line_z", (cx, cy, z_min), (cx, cy, z_max)),
        ]:
            self.plotter.add_mesh(pv.Line(p0, p1), color="cyan", name=name)

        if self.meg.voxels_mesh is not None:
            pows = self.meg.voxels_mesh.point_data["Power"]
            self.meg.voxels_mesh.point_data["LogPower"] = np.log10(pows + 1e-15)
            self.plotter.add_mesh(
                self.meg.voxels_mesh, scalars="LogPower", cmap="hot",
                clim=[self.log_min, self.log_max], opacity=0.8,
                name="meg_3d", show_scalar_bar=False,
            )
        else:
            self.plotter.remove_actor("meg_3d")

        if self.meg_sensors is not None:
            self.plotter.add_mesh(self.meg_sensors, color="cyan", name="sensors_3d",
                                  render_points_as_spheres=True, point_size=8, opacity=0.8)

        # Подсказка двойного клика — мелко, ненавязчиво
        self.plotter.add_text("2×click — выбрать точку", name="3d_hint",
                              color="#555555", font_size=7, position="upper_left")

        if self.first_render:
            self.plotter.view_isometric()
        self.plotter.reset_camera_clipping_range()

    def cleanup(self):
        try:
            self.plotter.close()
        except Exception:
            pass
        self.meg = self.mri = self.meg_sensors = self.sensors_obj = None
        gc.collect()


# ─────────────────────────────────────────────────────────────────────────────
# Главное окно
# ─────────────────────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    DARK          = "#1e1e1e"
    PANEL         = "#2a2a2a"
    ACCENT_GREEN  = "#4CAF50"
    ACCENT_BLUE   = "#2196F3"
    ACCENT_ORANGE = "#FF9800"
    TEXT          = "#e0e0e0"
    MUTED         = "#888888"

    def __init__(self):
        super().__init__()
        self.setWindowTitle("MEG & MRI Joint Viewer")
        self.resize(1280, 800)

        self.mri = MRI()
        self.meg = MEG()
        self.sensors = Sensors()

        self._mask_path: Optional[str] = None
        self._worker: Optional[QObject] = None
        self._thread: Optional[QThread] = None

        self._build_ui()
        self._apply_dark_style()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # ════════════════════════════════════════════════════════════════
        # Сайдбар
        # ════════════════════════════════════════════════════════════════
        sidebar = QFrame()
        sidebar.setFixedWidth(260)
        sidebar.setObjectName("sidebar")
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(16, 24, 16, 24)
        side_layout.setSpacing(12)

        title = QLabel("MEG Viewer\n+ MRI Overlay")
        title.setObjectName("app_title")
        title.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        side_layout.addWidget(title)

        div = QFrame(); div.setFrameShape(QFrame.Shape.HLine); div.setObjectName("divider")
        side_layout.addWidget(div)

        # ── Загрузка данных ─────────────────────────────────────────────
        grp = QGroupBox("Загрузка данных")
        grp_layout = QVBoxLayout(grp); grp_layout.setSpacing(8)

        self.btn_meg = self._make_btn("1.  Загрузить ФТ + датчики", self.ACCENT_BLUE, self._load_meg)
        self.btn_mri = self._make_btn("2.  Загрузить МРТ (фон)", self.ACCENT_GREEN, self._load_mri)
        self.btn_mri.setEnabled(False)
        self.lbl_meg = self._make_status_label("ФТ не загружена")
        self.lbl_mri = self._make_status_label("МРТ не загружена")

        grp_layout.addWidget(self.btn_meg); grp_layout.addWidget(self.lbl_meg)
        grp_layout.addWidget(self.btn_mri); grp_layout.addWidget(self.lbl_mri)
        side_layout.addWidget(grp)

        # ── Маска координат ─────────────────────────────────────────────
        mask_grp = QGroupBox("Маска координат")
        mask_layout = QVBoxLayout(mask_grp); mask_layout.setSpacing(8)
        self.btn_mask = self._make_btn("Загрузить маску…", self.ACCENT_ORANGE, self._load_mask)
        self.lbl_mask = self._make_status_label("Маска не загружена")
        mask_layout.addWidget(self.btn_mask); mask_layout.addWidget(self.lbl_mask)
        side_layout.addWidget(mask_grp)

        # ── Активные виды — название + текущая координата ───────────────
        views_grp = QGroupBox("Активные виды")
        views_layout = QVBoxLayout(views_grp); views_layout.setSpacing(6)

        # Структура строки: [координата (моно, серый)] [название (голубой)]
        self._view_coord_labels: dict[str, QLabel] = {}
        for key, name in [("sag", "Сагиттальный"), ("cor", "Корональный"), ("axi", "Аксиальный")]:
            row = QHBoxLayout(); row.setSpacing(6)

            lbl_coord = QLabel("—")
            lbl_coord.setStyleSheet(
                "font-size: 11px; color: #aaaaaa; font-family: monospace; min-width: 72px;"
            )
            lbl_coord.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

            lbl_name = QLabel(name)
            lbl_name.setStyleSheet("font-size: 11px; color: #4fc3f7;")
            lbl_name.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

            row.addWidget(lbl_coord)
            row.addWidget(lbl_name)
            row.addStretch()
            views_layout.addLayout(row)
            self._view_coord_labels[key] = lbl_coord

        side_layout.addWidget(views_grp)

        # ── Фильтр частот ───────────────────────────────────────────────
        filter_grp = QGroupBox("Фильтр частот (Гц)")
        filter_layout = QVBoxLayout(filter_grp)
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Min:"))
        self.spin_fmin = QDoubleSpinBox()
        self.spin_fmin.setRange(0, 1000); self.spin_fmin.setValue(1.0); self.spin_fmin.setDecimals(1)
        row1.addWidget(self.spin_fmin)
        row1.addWidget(QLabel("Max:"))
        self.spin_fmax = QDoubleSpinBox()
        self.spin_fmax.setRange(0, 1000); self.spin_fmax.setValue(100.0); self.spin_fmax.setDecimals(1)
        row1.addWidget(self.spin_fmax)
        filter_layout.addLayout(row1)
        self.btn_apply_filter = self._make_btn("Применить фильтр", self.ACCENT_BLUE, self._apply_filter)
        self.btn_apply_filter.setEnabled(False)
        filter_layout.addWidget(self.btn_apply_filter)
        side_layout.addWidget(filter_grp)

        # ── Прогресс и Сброс ────────────────────────────────────────────
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(False)
        side_layout.addWidget(self.progress_bar)

        self.btn_reset = self._make_btn("Сбросить всё", "#555555", self._reset_all)
        self.btn_reset.setEnabled(False)
        side_layout.addWidget(self.btn_reset)

        side_layout.addStretch()

        root_layout.addWidget(sidebar)

        self.viewer = Viewer(self)
        # Подключаем сигнал обновления координат
        self.viewer.coords_changed.connect(self._on_coords_changed)
        root_layout.addWidget(self.viewer)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Готово. Загрузите файл Функциональной томограммы.")

    @pyqtSlot(float, float, float)
    def _on_coords_changed(self, cx: float, cy: float, cz: float):
        """Обновляет координаты в блоке 'Активные виды'."""
        self._view_coord_labels["sag"].setText(f"Y: {cy:.1f} мм")
        self._view_coord_labels["cor"].setText(f"X: {cx:.1f} мм")
        self._view_coord_labels["axi"].setText(f"Z: {cz:.1f} мм")

    @staticmethod
    def _make_btn(text: str, color: str, slot) -> QPushButton:
        btn = QPushButton(text)
        btn.setFixedHeight(38)
        btn.setStyleSheet(
            f"QPushButton {{ background:{color}; color:#fff; border:none; border-radius:6px;"
            f" font-size:13px; font-weight:500; }}"
            f"QPushButton:hover {{ background:{color}cc; }}"
            f"QPushButton:disabled {{ background:#3a3a3a; color:#666; }}"
        )
        btn.clicked.connect(slot)
        return btn

    @staticmethod
    def _make_status_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("font-size: 11px; color: #888; padding-left: 4px;")
        return lbl

    def _apply_dark_style(self):
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{ background:{self.DARK}; color:{self.TEXT}; }}
            #sidebar {{ background:{self.PANEL}; border-right:1px solid #333; }}
            #app_title {{ font-size:20px; font-weight:700; color:{self.TEXT}; }}
            #divider {{ color:#444; }}
            QGroupBox {{
                border:1px solid #3a3a3a; border-radius:8px;
                font-size:12px; color:{self.MUTED};
                padding-top:8px; margin-top:10px;
            }}
            QGroupBox::title {{ subcontrol-origin:margin; left:10px; }}
            QDoubleSpinBox {{
                background:#333; border:1px solid #555;
                border-radius:4px; color:white; padding:2px;
            }}
            QStatusBar {{ background:{self.PANEL}; color:{self.MUTED}; font-size:12px; }}
            QProgressBar {{
                border:1px solid #444; border-radius:4px;
                background:#333; height:6px;
            }}
            QProgressBar::chunk {{ background:{self.ACCENT_BLUE}; border-radius:3px; }}
        """)

    # ── Слоты ────────────────────────────────────────────────────────────────

    @pyqtSlot()
    def _load_meg(self):
        path, _ = QFileDialog.getOpenFileName(self, "Файл MEG / ФТ", "", "MATLAB Files (*.mat)")
        if not path: return
        self._set_busy(True)
        self.status_bar.showMessage("Загрузка MEG…")
        self._worker = MegLoader(self.meg, self.sensors, path)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self.status_bar.showMessage)
        self._worker.finished.connect(self._on_meg_loaded)
        self._worker.finished.connect(self._thread.quit)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    @pyqtSlot(bool, str)
    def _on_meg_loaded(self, ok: bool, msg: str):
        self._set_busy(False)
        if not ok:
            QMessageBox.critical(self, "Ошибка", msg or "Не удалось загрузить MEG!")
            self.status_bar.showMessage("Ошибка загрузки MEG.")
            return
        worker: MegLoader = self._worker
        self.viewer.init_meg(self.meg, self.sensors if worker.sensors_ok else None)
        self.btn_meg.setText("✓  ФТ загружена")
        self.lbl_meg.setText(f"Датчики: {'✓' if worker.sensors_ok else '–'}")
        self.btn_mri.setEnabled(True)
        self.btn_apply_filter.setEnabled(True)
        self.btn_reset.setEnabled(True)
        self.status_bar.showMessage("ФТ загружена. Вы можете опционально загрузить МРТ.")

    @pyqtSlot()
    def _load_mri(self):
        path = QFileDialog.getExistingDirectory(self, "Папка с файлами МРТ")
        if not path: return
        self._set_busy(True)
        self.status_bar.showMessage("Загрузка МРТ…")
        self._worker = MriLoader(self.mri, path)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_mri_loaded)
        self._worker.finished.connect(self._thread.quit)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    @pyqtSlot(bool, str)
    def _on_mri_loaded(self, ok: bool, path: str):
        self._set_busy(False)
        if ok:
            self.btn_mri.setText("✓  МРТ (фон) загружен")
            self.lbl_mri.setText(Path(path).name)
            self.viewer.set_mri(self.mri)
            self.status_bar.showMessage("МРТ наложен как фон.")
        else:
            QMessageBox.critical(self, "Ошибка", "Не удалось загрузить МРТ!")
            self.status_bar.showMessage("Ошибка загрузки МРТ.")

    @pyqtSlot()
    def _load_mask(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Файл маски координат", "",
            "Все файлы (*);;MATLAB Files (*.mat);;NumPy Files (*.npy);;Text Files (*.txt *.csv)",
        )
        if not path: return
        self._mask_path = path
        short = Path(path).name
        self.lbl_mask.setText(f"✓ {short}")
        self.lbl_mask.setStyleSheet("font-size:11px; color:#aaffaa; padding-left:4px;")
        self.btn_mask.setText("↺  Сменить маску")
        self.status_bar.showMessage(f"Маска выбрана: {short}")

    @pyqtSlot()
    def _apply_filter(self):
        fmin, fmax = self.spin_fmin.value(), self.spin_fmax.value()
        if fmin >= fmax:
            QMessageBox.warning(self, "Внимание", "Min частота должна быть меньше Max!")
            return
        self._set_busy(True)
        self.status_bar.showMessage("Применение фильтра...")
        self._worker = MegFilterWorker(self.meg, fmin, fmax)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self.status_bar.showMessage)
        self._worker.finished.connect(self._on_filter_done)
        self._worker.finished.connect(self._thread.quit)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    @pyqtSlot(bool, str)
    def _on_filter_done(self, ok: bool, msg: str):
        self._set_busy(False)
        if not ok:
            QMessageBox.critical(self, "Ошибка", msg or "Ошибка фильтрации!")
            self.status_bar.showMessage("Ошибка применения фильтра.")
            return
        self.viewer.update_meg_filter()
        if self.meg.v_max == 0:
            self.status_bar.showMessage(
                f"Фильтр применён. В диапазоне {self.spin_fmin.value()}-{self.spin_fmax.value()} Гц нет данных."
            )
        else:
            self.status_bar.showMessage("Фильтр успешно применён.")

    @pyqtSlot()
    def _reset_all(self):
        self.viewer.reset_all()
        self.mri = MRI(); self.meg = MEG(); self.sensors = Sensors()
        self._mask_path = None

        self.btn_meg.setText("1.  Загрузить ФТ + датчики")
        self.btn_mri.setText("2.  Загрузить МРТ (фон)")
        self.btn_mask.setText("Загрузить маску…")
        self.lbl_meg.setText("ФТ не загружена")
        self.lbl_mri.setText("МРТ не загружена")
        self.lbl_mask.setText("Маска не загружена")
        self.lbl_mask.setStyleSheet("font-size:11px; color:#888; padding-left:4px;")
        for lbl in self._view_coord_labels.values():
            lbl.setText("—")

        self.btn_mri.setEnabled(False)
        self.btn_apply_filter.setEnabled(False)
        self.btn_reset.setEnabled(False)
        self.status_bar.showMessage("Сцена очищена.")

    def _set_busy(self, busy: bool):
        has_meg = self.meg.meg_x is not None
        self.progress_bar.setVisible(busy)
        self.btn_meg.setEnabled(not busy)
        self.btn_mri.setEnabled(not busy and has_meg)
        self.btn_reset.setEnabled(not busy and has_meg)
        self.btn_apply_filter.setEnabled(not busy and has_meg)
        self.spin_fmin.setEnabled(not busy)
        self.spin_fmax.setEnabled(not busy)

    def closeEvent(self, event):
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(3000)
        self.viewer.cleanup()
        super().closeEvent(event)


def main():
    import sys
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window,          QColor("#1e1e1e"))
    palette.setColor(QPalette.ColorRole.WindowText,      QColor("#e0e0e0"))
    palette.setColor(QPalette.ColorRole.Base,            QColor("#2a2a2a"))
    palette.setColor(QPalette.ColorRole.AlternateBase,   QColor("#333333"))
    palette.setColor(QPalette.ColorRole.Text,            QColor("#e0e0e0"))
    palette.setColor(QPalette.ColorRole.Button,          QColor("#3a3a3a"))
    palette.setColor(QPalette.ColorRole.ButtonText,      QColor("#e0e0e0"))
    palette.setColor(QPalette.ColorRole.Highlight,       QColor("#2196F3"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app.setPalette(palette)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()