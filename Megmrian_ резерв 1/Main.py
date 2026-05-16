"""
ФТ & МРТ Joint Viewer — PyQt6 edition
======================================
ФТ является ведущим датасетом. МРТ подгружается опционально как фоновый анатомический слой.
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
    QMessageBox, QFrame, QDoubleSpinBox, QStackedWidget,
    QToolButton, QMenu, QSlider
)
from PyQt6.QtGui import QPalette, QColor, QMouseEvent, QPainter, QFont

from pyvistaqt import QtInteractor

from mri import MRI
from functional_tomogram import FT
from Probe_sensors import Sensors


# ─────────────────────────────────────────────────────────────────────────────
# Workers
# ─────────────────────────────────────────────────────────────────────────────

class FTLoader(QObject):
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool, str)

    def __init__(self, ft: FT, sensors: Sensors, ft_path: str):
        super().__init__()
        self._ft = ft
        self._sensors = sensors
        self._ft_path = ft_path
        self.sensors_ok = False

    @pyqtSlot()
    def run(self):
        try:
            self.progress.emit("Загрузка ФТ-данных…")
            ok = self._ft.load_data(self._ft_path)
            if not ok:
                self.finished.emit(False, "Не удалось загрузить ФТ")
                return
            self.progress.emit("Загрузка датчиков…")
            self.sensors_ok = self._sensors.load_data(self._ft_path)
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


class FTFilterWorker(QObject):
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool, str)

    def __init__(self, ft: FT, fmin: float, fmax: float):
        super().__init__()
        self._ft = ft
        self.fmin = fmin
        self.fmax = fmax

    @pyqtSlot()
    def run(self):
        try:
            self.progress.emit(f"Применение фильтра {self.fmin}-{self.fmax} Гц...")
            self._ft.update_power_grid(self.fmin, self.fmax)
            self.finished.emit(True, "")
        except Exception as exc:
            self.finished.emit(False, str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# Placeholder widget — универсальная заглушка с подписью
# ─────────────────────────────────────────────────────────────────────────────

class PlaceholderWidget(QWidget):
    """Серый прямоугольник с подписью — заглушка до реализации."""

    def __init__(self, label: str, parent=None):
        super().__init__(parent)
        self._label = label
        self.setMinimumSize(100, 60)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#1e1e1e"))
        p.setPen(QColor("#555555"))
        p.drawRect(self.rect().adjusted(1, 1, -2, -2))
        font = QFont()
        font.setPixelSize(13)
        p.setFont(font)
        p.setPen(QColor("#666666"))
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._label)



# ─────────────────────────────────────────────────────────────────────────────
# SpectrumViewer — окно «Анализ спектров»
# ─────────────────────────────────────────────────────────────────────────────

class SpectrumViewer(QWidget):
    """
    Окно анализа точных многоканальных спектров Фурье (рис. 8 ТЗ).

    Структура:
      • Верхняя панель (большой рисунок) — графики амплитуды спектра МЭГ
        по активным каналам. Если отсчётов > 2000, отображается только
        средняя амплитуда.
      • Нижняя панель — три маленьких рисунка:
          – слева:  маска активных каналов (выбор каналов)
          – центр:  амплитуда спектра МЭГ на выбранной частоте
          – справа: восстановленная одночастотная МЭГ в момент максимума
                    мгновенной мощности + значение согласованности фаз

    Пользователь выбирает частоту на большом графике → программа
    восстанавливает МЭГ и переключается в окно МЭГ-анализа.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # ── Большой верхний рисунок: амплитуда спектра ──────────────────
        self.spectrum_panel = PlaceholderWidget(
            "Графики амплитуды спектра МЭГ в активных каналах\n"
            "(заглушка — данные не загружены)\n\n"
            "При числе отсчётов > 2000 отображается средняя амплитуда"
        )
        self.spectrum_panel.setMinimumHeight(220)
        root.addWidget(self.spectrum_panel, stretch=3)

        # ── Три маленьких рисунка внизу ─────────────────────────────────
        bottom = QHBoxLayout()
        bottom.setSpacing(6)

        self.panel_mask = PlaceholderWidget(
            "Маска\nдля активных\nканалов МЭГ"
        )
        self.panel_amplitude = PlaceholderWidget(
            "Амплитуда\nспектра\nМЭГ"
        )
        self.panel_restored = PlaceholderWidget(
            "Восстановленная\nодночастотная МЭГ,\nсогласованность фаз"
        )

        for w in (self.panel_mask, self.panel_amplitude, self.panel_restored):
            w.setMinimumHeight(140)
            bottom.addWidget(w, stretch=1)

        bottom_widget = QWidget()
        bottom_widget.setLayout(bottom)
        root.addWidget(bottom_widget, stretch=1)

# ─────────────────────────────────────────────────────────────────────────────
# RawSignalViewer — окно сырых МЭГ-сигналов (заглушки)
# ─────────────────────────────────────────────────────────────────────────────

class RawSignalViewer(QWidget):
    """
    Окно просмотра сырых МЭГ-данных.
    Верхняя панель: временные ряды каналов.
    Нижняя панель: 3 топографических карты (расположение датчиков / топоплот / топоплот).
    Все панели — заглушки до подключения реальных данных.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        # ── Верхняя панель: временные ряды ──────────────────────────────
        self.waveform_panel = PlaceholderWidget(
            "Временны́е ряды МЭГ-каналов\n(заглушка — данные не загружены)"
        )
        self.waveform_panel.setMinimumHeight(200)
        root.addWidget(self.waveform_panel, stretch=2)

        # ── Нижняя панель: три топокарты ────────────────────────────────
        bottom = QHBoxLayout()
        bottom.setSpacing(4)

        self.topo_sensors = PlaceholderWidget("Датчики\n(расположение)")
        self.topo_left    = PlaceholderWidget("Исходные значения\n(компонент A)")
        self.topo_right   = PlaceholderWidget("МЭГ, построенная по датчикам \n(компонент B)")

        for w in (self.topo_sensors, self.topo_left, self.topo_right):
            w.setMinimumHeight(120)
            bottom.addWidget(w, stretch=1)

        bottom_widget = QWidget()
        bottom_widget.setLayout(bottom)
        root.addWidget(bottom_widget, stretch=1)


# ─────────────────────────────────────────────────────────────────────────────
# MRI3DViewer — интерактивный 3D-вид МРТ с вращением
# ─────────────────────────────────────────────────────────────────────────────

class MRI3DViewer(QWidget):
    """
    Отдельный виджет для трёхмерного просмотра МРТ с возможностью вращения.

    Возможности:
      • Изоповерхность МРТ (метод marching cubes) — можно вращать мышью
      • Три ортогональных полупрозрачных среза (сагиттальный, корональный, аксиальный)
      • Слайдеры для сдвига каждого среза
      • Кнопки сброса камеры и переключения видимости объектов
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._mri: Optional[MRI] = None
        self._ft = None                       # FT-объект с данными источников
        self._iso_value: float = 0.85         # перцентиль ненулевых вокселей — высокий для кожи
        self._show_iso   = True
        self._show_slices = False             # срезы по умолчанию выключены
        self._show_sources = True             # источники ФТ внутри головы
        self._ix = self._iy = self._iz = 0   # индексы срезов
        self._build_ui()

    # ── Построение интерфейса ─────────────────────────────────────────────────

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Панель управления (сверху) ───────────────────────────────────
        ctrl = QWidget()
        ctrl.setFixedHeight(46)
        ctrl.setStyleSheet("background:#2a2a2a; border-bottom:1px solid #333;")
        ctrl_layout = QHBoxLayout(ctrl)
        ctrl_layout.setContentsMargins(10, 4, 10, 4)
        ctrl_layout.setSpacing(8)

        self._lbl_status = QLabel("МРТ не загружено")
        self._lbl_status.setStyleSheet("color:#888; font-size:12px;")
        ctrl_layout.addWidget(self._lbl_status)
        ctrl_layout.addStretch()

        # Кнопка изоповерхность вкл/выкл
        self._btn_iso = QPushButton("🧠 Изоповерхность")
        self._btn_iso.setCheckable(True)
        self._btn_iso.setChecked(True)
        self._btn_iso.setFixedHeight(30)
        self._btn_iso.setStyleSheet(
            "QPushButton{background:#37474f;color:#fff;border:none;border-radius:5px;padding:0 10px;font-size:12px;}"
            "QPushButton:checked{background:#1976D2;}"
            "QPushButton:hover{background:#455a64;}"
        )
        self._btn_iso.toggled.connect(self._on_toggle_iso)
        ctrl_layout.addWidget(self._btn_iso)

        # Кнопка срезы вкл/выкл
        self._btn_slices = QPushButton("🔲 Срезы")
        self._btn_slices.setCheckable(True)
        self._btn_slices.setChecked(False)    # по умолчанию выключены
        self._btn_slices.setFixedHeight(30)
        self._btn_slices.setStyleSheet(
            "QPushButton{background:#37474f;color:#fff;border:none;border-radius:5px;padding:0 10px;font-size:12px;}"
            "QPushButton:checked{background:#2e7d32;}"
            "QPushButton:hover{background:#455a64;}"
        )
        self._btn_slices.toggled.connect(self._on_toggle_slices)
        ctrl_layout.addWidget(self._btn_slices)

        # Кнопка источники ФТ вкл/выкл
        self._btn_sources = QPushButton("✨ Источники ФТ")
        self._btn_sources.setCheckable(True)
        self._btn_sources.setChecked(True)
        self._btn_sources.setFixedHeight(30)
        self._btn_sources.setStyleSheet(
            "QPushButton{background:#37474f;color:#fff;border:none;border-radius:5px;padding:0 10px;font-size:12px;}"
            "QPushButton:checked{background:#7b1fa2;}"
            "QPushButton:hover{background:#455a64;}"
        )
        self._btn_sources.toggled.connect(self._on_toggle_sources)
        ctrl_layout.addWidget(self._btn_sources)

        # Кнопка сброс камеры
        btn_reset_cam = QPushButton("⟳ Камера")
        btn_reset_cam.setFixedHeight(30)
        btn_reset_cam.setStyleSheet(
            "QPushButton{background:#4a4a4a;color:#ccc;border:none;border-radius:5px;padding:0 10px;font-size:12px;}"
            "QPushButton:hover{background:#5a5a5a;}"
        )
        btn_reset_cam.clicked.connect(self._reset_camera)
        ctrl_layout.addWidget(btn_reset_cam)

        root.addWidget(ctrl)

        # ── Основная область: 3D-плоттер + правая панель срезов ─────────
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        # 3D PyVista виджет
        self._plotter = QtInteractor(self, border=False)
        self._plotter.set_background("#0d0d0d")
        body.addWidget(self._plotter.interactor, stretch=1)

        # Правая панель — слайдеры срезов
        right = QWidget()
        right.setFixedWidth(160)
        right.setStyleSheet("background:#222;")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 12, 8, 12)
        right_layout.setSpacing(14)

        lbl_sliders = QLabel("Положение срезов")
        lbl_sliders.setStyleSheet("color:#666;font-size:11px;")
        lbl_sliders.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        right_layout.addWidget(lbl_sliders)

        for axis, label, color in [("x", "Корональный\n(X)", "#ef5350"),
                                    ("y", "Сагиттальный\n(Y)", "#42a5f5"),
                                    ("z", "Аксиальный\n(Z)", "#66bb6a")]:
            lbl = QLabel(label)
            lbl.setStyleSheet(f"color:{color};font-size:11px;")
            lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            right_layout.addWidget(lbl)

            sld = QSlider(Qt.Orientation.Vertical)
            sld.setRange(0, 100)
            sld.setValue(50)
            sld.setFixedHeight(120)
            sld.setStyleSheet(f"""
                QSlider::groove:vertical {{
                    background:#333; width:6px; border-radius:3px;
                }}
                QSlider::handle:vertical {{
                    background:{color}; height:14px; width:14px;
                    margin:-4px -4px; border-radius:7px;
                }}
                QSlider::sub-page:vertical {{ background:{color}88; border-radius:3px; }}
            """)
            sld.valueChanged.connect(lambda v, a=axis: self._on_slice_changed(a, v))
            right_layout.addWidget(sld, alignment=Qt.AlignmentFlag.AlignHCenter)
            setattr(self, f"_sld_{axis}", sld)

        # Порог изоповерхности
        right_layout.addSpacing(8)
        lbl_iso = QLabel("Порог\nизоповерхности")
        lbl_iso.setStyleSheet("color:#aaa;font-size:11px;")
        lbl_iso.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        right_layout.addWidget(lbl_iso)

        self._sld_iso_thresh = QSlider(Qt.Orientation.Horizontal)
        self._sld_iso_thresh.setRange(50, 99)  # 50–99% перцентиль — зона ткани
        self._sld_iso_thresh.setValue(85)       # 85% — хороший старт для кожи
        self._sld_iso_thresh.setStyleSheet("""
            QSlider::groove:horizontal{background:#333;height:6px;border-radius:3px;}
            QSlider::handle:horizontal{background:#fff;width:14px;height:14px;margin:-4px 0;border-radius:7px;}
            QSlider::sub-page:horizontal{background:#aaa;border-radius:3px;}
        """)
        self._sld_iso_thresh.valueChanged.connect(self._on_iso_thresh_changed)
        right_layout.addWidget(self._sld_iso_thresh)

        right_layout.addStretch()
        body.addWidget(right)

        body_widget = QWidget()
        body_widget.setLayout(body)
        root.addWidget(body_widget, stretch=1)

        # ── Placeholder при отсутствии данных ────────────────────────────
        self._placeholder = PlaceholderWidget(
            "3D-визуализация МРТ\n\nЗагрузите МРТ через боковую панель,\n"
            "затем это окно отобразит\nинтерактивную 3D-модель мозга.\n\n"
            "🖱 Вращение — левая кнопка мыши\n"
            "🔍 Масштаб — колесо мыши\n"
            "✋ Перемещение — правая кнопка мыши"
        )
        root.addWidget(self._placeholder)
        self._placeholder.setVisible(True)
        body_widget.setVisible(False)
        self._body_widget = body_widget

    # ── Публичный API ─────────────────────────────────────────────────────────

    def set_mri(self, mri: MRI):
        """Вызывается после загрузки МРТ — перерисовывает всю сцену."""
        self._mri = mri
        # Инициализируем индексы в центре
        self._ix = len(mri.x_vals) // 2
        self._iy = len(mri.y_vals) // 2
        self._iz = len(mri.z_vals) // 2
        # Обновляем слайдеры
        for sld, n in [(self._sld_x, len(mri.x_vals)),
                       (self._sld_y, len(mri.y_vals)),
                       (self._sld_z, len(mri.z_vals))]:
            sld.blockSignals(True)
            sld.setRange(0, n - 1)
            sld.setValue(n // 2)
            sld.blockSignals(False)

        self._lbl_status.setText(
            f"МРТ: {len(mri.x_vals)}×{len(mri.y_vals)}×{len(mri.z_vals)} вокселей"
        )
        self._lbl_status.setStyleSheet("color:#66bb6a; font-size:12px;")
        self._placeholder.setVisible(False)
        self._body_widget.setVisible(True)
        self._rebuild_scene()

    def set_ft(self, ft):
        """Вызывается после загрузки ФТ — обновляет источники в 3D-сцене."""
        self._ft = ft
        if self._mri is not None:
            self._rebuild_scene()

    def reset(self):
        self._mri = None
        self._plotter.clear()
        self._placeholder.setVisible(True)
        self._body_widget.setVisible(False)
        self._lbl_status.setText("МРТ не загружено")
        self._lbl_status.setStyleSheet("color:#888; font-size:12px;")

    def cleanup(self):
        try:
            self._plotter.close()
        except Exception:
            pass

    # ── Приватные методы ──────────────────────────────────────────────────────

    def _make_grid(self):
        """Строит PyVista RectilinearGrid и возвращает (grid, data)."""
        mri = self._mri
        data = mri.mri_data  # (nx, ny, nz)
        grid = pv.RectilinearGrid(mri.x_vals, mri.y_vals, mri.z_vals)
        grid.point_data["MRI"] = data.flatten(order="F")
        return grid, data

    def _rebuild_scene(self):
        """Полностью перерисовывает 3D-сцену."""
        if self._mri is None:
            return
        self._plotter.clear()
        self._plotter.set_background("#111118", top="#1e2030")

        mri = self._mri
        data = mri.mri_data.astype(np.float32)  # (nx, ny, nz)

        # ── Шаг 1: Otsu-порог для отделения головы от фона ──────────────
        # Otsu работает по гистограмме — находит оптимальный порог между
        # двумя пиками (фон=воздух и ткань=голова).
        try:
            from scipy import ndimage as ndi
            _has_scipy = True
        except ImportError:
            _has_scipy = False

        vmax = float(data.max())
        if vmax == 0:
            return

        # Простой Otsu через numpy (не требует sklearn/skimage)
        hist, bin_edges = np.histogram(data.ravel(), bins=256)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        total = hist.sum()
        best_thresh = bin_centers[1]
        best_icv = 0.0
        w0_sum = 0.0
        mu0_sum = 0.0
        for i in range(1, len(hist)):
            w0 = hist[:i].sum() / total
            w1 = 1.0 - w0
            if w0 == 0 or w1 == 0:
                continue
            mu0 = (hist[:i] * bin_centers[:i]).sum() / (hist[:i].sum() + 1e-9)
            mu1 = (hist[i:] * bin_centers[i:]).sum() / (hist[i:].sum() + 1e-9)
            icv = w0 * w1 * (mu0 - mu1) ** 2
            if icv > best_icv:
                best_icv = icv
                best_thresh = bin_centers[i]

        # Слайдер позволяет смещать порог ±: _iso_value=0.85 → без сдвига,
        # ниже — захватываем больше ткани, выше — только плотные структуры.
        # Диапазон слайдера 50–99 → переводим в коэф. 0.5–1.5 от Otsu
        scale = self._iso_value / 0.85          # 0.85 — нейтральная точка
        iso_val = float(np.clip(best_thresh * scale, vmax * 0.02, vmax * 0.98))

        # ── Шаг 2: Бинарная маска головы + заполнение дыр ───────────────
        mask = (data >= iso_val).astype(np.uint8)

        if _has_scipy:
            # binary_fill_holes заполняет полости внутри черепа (мозг, ЦСЖ)
            # → получаем сплошной шар головы без «дырок»
            mask_filled = ndi.binary_fill_holes(mask).astype(np.uint8)
            # Лёгкая морфологическая эрозия — убираем поверхностный шум
            struct = ndi.generate_binary_structure(3, 1)
            mask_clean = ndi.binary_erosion(mask_filled, structure=struct,
                                            iterations=1).astype(np.uint8)
            mask_clean = ndi.binary_dilation(mask_clean, structure=struct,
                                             iterations=1).astype(np.uint8)
        else:
            mask_clean = mask

        # Применяем маску к данным
        data_clean = data * mask_clean

        # ── Шаг 3: Строим сетку и изоповерхность ────────────────────────
        grid = pv.RectilinearGrid(mri.x_vals, mri.y_vals, mri.z_vals)
        grid.point_data["MRI"] = data_clean.flatten(order="F")

        if self._show_iso:
            try:
                # contour по маскированным данным — порог чуть выше нуля
                # (берём границу маски, а не исходной интенсивности)
                contour_val = iso_val * 0.5
                iso = grid.contour([contour_val], scalars="MRI")

                if iso.n_points > 100:
                    # Оставляем только крупнейший связный компонент (голова)
                    iso = iso.connectivity(largest=True)
                    # Агрессивное сглаживание — убирает воксельную ступенчатость
                    iso = iso.smooth(n_iter=200, relaxation_factor=0.05)
                    iso = iso.compute_normals(auto_orient_normals=True,
                                             consistent_normals=True)
                    self._plotter.add_mesh(
                        iso,
                        color="#d8b99a",       # тёплый кожный цвет
                        opacity=0.95,
                        name="mri_iso",
                        show_scalar_bar=False,
                        smooth_shading=True,
                        pbr=True,
                        metallic=0.0,
                        roughness=0.7,
                        ambient=0.25,
                        diffuse=0.8,
                        specular=0.2,
                        specular_power=15,
                    )
            except Exception:
                try:
                    iso2 = grid.contour([iso_val * 0.5], scalars="MRI")
                    if iso2.n_points > 0:
                        iso2 = iso2.connectivity(largest=True)
                        self._plotter.add_mesh(iso2, color="#d8b99a", opacity=0.95,
                                               name="mri_iso", show_scalar_bar=False,
                                               smooth_shading=True)
                except Exception:
                    pass

        # ── Ортогональные срезы ──────────────────────────────────────────
        if self._show_slices:
            # Для срезов используем оригинальные данные (без маски)
            grid_orig = pv.RectilinearGrid(mri.x_vals, mri.y_vals, mri.z_vals)
            grid_orig.point_data["MRI"] = data.flatten(order="F")
            self._add_slice(grid_orig, "x", self._ix)
            self._add_slice(grid_orig, "y", self._iy)
            self._add_slice(grid_orig, "z", self._iz)

        # ── Источники ФТ внутри головы ───────────────────────────────────
        if self._show_sources:
            self._draw_sources()

        # ── Освещение ────────────────────────────────────────────────────
        self._plotter.remove_all_lights()
        l1 = pv.Light(position=(1, 1, 2), focal_point=(0, 0, 0),
                      color="white", intensity=1.1)
        l1.positional = False
        self._plotter.add_light(l1)
        l2 = pv.Light(position=(-1, -0.5, -0.5), focal_point=(0, 0, 0),
                      color="#e09060", intensity=0.3)
        l2.positional = False
        self._plotter.add_light(l2)
        l3 = pv.Light(position=(-1.5, 1, 0), focal_point=(0, 0, 0),
                      color="#5070b0", intensity=0.18)
        l3.positional = False
        self._plotter.add_light(l3)

        self._plotter.add_text(
            "ЛКМ — вращение  |  Колесо — зум  |  ПКМ — перемещение  "
            "|  Слайдер: порог поверхности",
            name="hint_3d", color="#2a3a5a", font_size=7, position="lower_left"
        )

        self._plotter.view_isometric()
        self._plotter.reset_camera_clipping_range()
        self._plotter.render()

    def _draw_sources(self):
        """
        Рисует объём ФТ-источников внутри головы:
        • Светящиеся точки — топ-5% мощности (самые яркие активные зоны)
        • Объёмное облако — threshold по логарифму мощности, cmap hot/plasma
        """
        ft = self._ft
        if ft is None or ft.ft_grid is None:
            return

        try:
            pows = ft.ft_grid.point_data["Power"]
            valid = pows[pows > 0]
            if len(valid) == 0:
                return

            log_pows = np.log10(valid + 1e-15)
            log_min = float(log_pows.min())
            # Обрезаем верхний хвост — топ-1% задаёт максимум цвета
            log_max = float(np.percentile(log_pows, 99))

            # ── Объёмное облако источников ───────────────────────────────
            # Логарифмируем всю сетку
            all_log = np.log10(ft.ft_grid.point_data["Power"] + 1e-15)
            source_grid = ft.ft_grid.copy()
            source_grid.point_data["LogPower"] = all_log.astype(np.float32)

            # Порог: отображаем только верхние 30% по мощности (яркие источники)
            thresh_val = float(np.percentile(log_pows, 70))
            cloud = source_grid.threshold(thresh_val, scalars="LogPower")
            if cloud.n_points > 0:
                self._plotter.add_mesh(
                    cloud,
                    scalars="LogPower",
                    cmap="plasma",           # фиолетово-жёлтый, хорошо виден на коже
                    clim=[thresh_val, log_max],
                    opacity=0.55,
                    name="ft_cloud",
                    show_scalar_bar=False,
                    ambient=0.5,             # высокий ambient → источники светятся сами
                    diffuse=0.5,
                    specular=0.0,
                )

            # ── Светящиеся "горячие точки" — топ 2% мощности ────────────
            hot_thresh = float(np.percentile(log_pows, 98))
            nx = len(ft.ft_x); ny = len(ft.ft_y); nz = len(ft.ft_z)
            power_3d = pows.reshape((nx, ny, nz), order="F")
            log_3d   = np.log10(power_3d + 1e-15)

            hot_mask = log_3d >= hot_thresh
            hi, hj, hk = np.where(hot_mask)
            if len(hi) > 0:
                pts = np.column_stack([
                    ft.ft_x[hi], ft.ft_y[hj], ft.ft_z[hk]
                ])
                vals = log_3d[hi, hj, hk].astype(np.float32)

                hot_cloud = pv.PolyData(pts.astype(np.float64))
                hot_cloud.point_data["LogPower"] = vals

                self._plotter.add_mesh(
                    hot_cloud,
                    scalars="LogPower",
                    cmap="hot",
                    clim=[hot_thresh, log_max],
                    opacity=1.0,
                    name="ft_hot",
                    show_scalar_bar=False,
                    render_points_as_spheres=True,
                    point_size=8,
                    ambient=1.0,             # полностью самосветящиеся
                    diffuse=0.0,
                    specular=0.0,
                )

            # ── Тонкая подпись ───────────────────────────────────────────
            self._plotter.add_text(
                "🔴 Горячие зоны (топ 2%)   🟣 Облако источников (топ 30%)",
                name="ft_legend", color="#9060c0", font_size=7,
                position="upper_left"
            )

        except Exception:
            pass

    def _add_slice(self, grid: pv.RectilinearGrid, axis: str, idx: int):
        """Добавляет один полупрозрачный срез вдоль заданной оси."""
        mri = self._mri
        axis_map = {
            "x": (mri.x_vals, "cor_slice"),
            "y": (mri.y_vals, "sag_slice"),
            "z": (mri.z_vals, "axi_slice"),
        }
        vals, name = axis_map[axis]
        idx = max(0, min(idx, len(vals) - 1))
        coord = float(vals[idx])

        normal_map = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
        color_map  = {"x": "#ff6060", "y": "#60aaff", "z": "#60dd80"}

        cx = float(mri.x_vals[self._ix])
        cy = float(mri.y_vals[self._iy])
        cz = float(mri.z_vals[self._iz])
        origin = (
            coord if axis == "x" else cx,
            coord if axis == "y" else cy,
            coord if axis == "z" else cz,
        )
        slc = grid.slice(normal=normal_map[axis], origin=origin)
        if slc.n_points > 0:
            # opacity=0.40 — срез виден, но не перекрывает изоповерхность
            self._plotter.add_mesh(
                slc, scalars="MRI", cmap="gray",
                opacity=0.40, name=name,
                show_scalar_bar=False,
                ambient=0.4,
            )
            try:
                edges = slc.extract_feature_edges(
                    boundary_edges=True, feature_edges=False,
                    manifold_edges=False, non_manifold_edges=False,
                )
                if edges.n_points > 0:
                    self._plotter.add_mesh(
                        edges, color=color_map[axis],
                        line_width=2.0, name=f"{name}_edge",
                        show_scalar_bar=False,
                    )
            except Exception:
                pass

    # ── Слоты ─────────────────────────────────────────────────────────────────

    def _on_slice_changed(self, axis: str, value: int):
        if self._mri is None:
            return
        if axis == "x":
            self._ix = value
        elif axis == "y":
            self._iy = value
        else:
            self._iz = value
        # Перерисовываем только срезы (без изоповерхности) для скорости
        if self._show_slices:
            mri = self._mri
            grid = pv.RectilinearGrid(mri.x_vals, mri.y_vals, mri.z_vals)
            grid.point_data["MRI"] = mri.mri_data.flatten(order="F")
            self._add_slice(grid, axis, value)
            self._plotter.render()

    def _on_toggle_sources(self, checked: bool):
        self._show_sources = checked
        self._rebuild_scene()

    def _on_toggle_iso(self, checked: bool):
        self._show_iso = checked
        self._rebuild_scene()

    def _on_toggle_slices(self, checked: bool):
        self._show_slices = checked
        self._rebuild_scene()

    def _on_iso_thresh_changed(self, value: int):
        # value = 50–99; нейтраль = 85 (→ scale=1.0 от Otsu-порога)
        # < 85: меньше порог → больше ткани (жир, кожа)
        # > 85: выше порог → только плотные структуры (кость, хрящ)
        self._iso_value = value / 100.0
        if self._show_iso and self._mri is not None:
            self._rebuild_scene()

    def _reset_camera(self):
        if self._mri is not None:
            self._plotter.view_isometric()
            self._plotter.reset_camera_clipping_range()
            self._plotter.render()


# ─────────────────────────────────────────────────────────────────────────────
# Viewer — ФТ + МРТ (основной)
# ─────────────────────────────────────────────────────────────────────────────

class Viewer(QWidget):
    coords_changed = pyqtSignal(float, float, float)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.ft: Optional[FT] = None
        self.mri: Optional[MRI] = None
        self.ft_sensors = None
        self.sensors_obj: Optional[Sensors] = None

        self.log_max: Optional[float] = None
        self.log_min: Optional[float] = None

        self.ix = self.iy = self.iz = 0
        self.first_render = True
        self._is_2d_drag = False
        self.brightness_pct: float = 95.0  # % — верхняя граница clim (90–100)

        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(self, shape=(2, 2), border=False)
        self.plotter.set_background("#121212")

        self.plotter.enable_point_picking(
            callback=self._on_click_2d,
            show_message=False,
            show_point=False,
            left_clicking=True,
        )
        self.plotter.interactor.installEventFilter(self)
        layout.addWidget(self.plotter.interactor)

    def eventFilter(self, obj, event: QEvent) -> bool:
        if obj is self.plotter.interactor:
            etype = event.type()
            if etype == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                x = event.position().x()
                y = event.position().y()
                w = self.plotter.interactor.width()
                h = self.plotter.interactor.height()
                if not (x > w / 2 and y > h / 2):
                    self._is_2d_drag = True
            elif etype == QEvent.Type.MouseMove:
                if self._is_2d_drag and (event.buttons() & Qt.MouseButton.LeftButton):
                    if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                        return False
                    return True
            elif etype == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                self._is_2d_drag = False
            if (etype == QEvent.Type.MouseButtonDblClick
                    and event.button() == Qt.MouseButton.LeftButton):
                self._pick_3d_at(event.position().x(), event.position().y())
                return True
        return super().eventFilter(obj, event)

    def _pick_3d_at(self, win_x: float, win_y: float):
        if self.ft is None:
            return
        w = self.plotter.interactor.width()
        h = self.plotter.interactor.height()
        if win_x < w / 2 or win_y < h / 2:
            return
        vtk_x = int(win_x)
        vtk_y = int(h - win_y)
        import vtk
        cell_picker = vtk.vtkCellPicker()
        cell_picker.SetTolerance(0.005)
        cell_picker.Pick(vtk_x, vtk_y, 0, self.plotter.renderers[3])
        pos = cell_picker.GetPickPosition()
        if pos == (0.0, 0.0, 0.0) and cell_picker.GetCellId() == -1:
            return
        cx, cy, cz = pos
        self.ix = int(np.argmin(np.abs(self.ft.ft_x - cx)))
        self.iy = int(np.argmin(np.abs(self.ft.ft_y - cy)))
        self.iz = int(np.argmin(np.abs(self.ft.ft_z - cz)))
        self.update_view()

    def init_ft(self, ft: FT, sensors: Optional[Sensors]):
        self.ft = ft
        self.sensors_obj = sensors
        if sensors:
            self.ft_sensors = sensors.sensors_mesh
        self.ix = len(ft.ft_x) // 2
        self.iy = len(ft.ft_y) // 2
        self.iz = len(ft.ft_z) // 2
        self.first_render = True
        self.log_max = self.log_min = None
        self.update_view()

    def set_mri(self, mri: MRI):
        self.mri = mri
        self.update_view()

    def update_ft_filter(self):
        self.log_max = self.log_min = None
        self.update_view()

    def reset_all(self):
        self.ft = self.mri = self.ft_sensors = self.sensors_obj = None
        self.log_max = self.log_min = None
        self.plotter.clear()
        gc.collect()

    def _on_click_2d(self, point):
        if point is None or len(point) != 3 or self.ft is None:
            return
        cx, cy, cz = point
        self.ix = int(np.argmin(np.abs(self.ft.ft_x - cx)))
        self.iy = int(np.argmin(np.abs(self.ft.ft_y - cy)))
        self.iz = int(np.argmin(np.abs(self.ft.ft_z - cz)))
        self.update_view()

    def update_view(self):
        if self.ft is None or self.ft.ft_x is None:
            return
        cx = self.ft.ft_x[self.ix]
        cy = self.ft.ft_y[self.iy]
        cz = self.ft.ft_z[self.iz]
        if self.log_max is None:
            pows = self.ft.ft_grid.point_data["Power"]
            valid = pows[pows > 0]
            if len(valid) > 0:
                log_all = np.log10(valid + 1e-15)
                self.log_min = float(log_all.min())
                # brightness_pct обрезает верхний хвост — чем меньше %, тем ярче
                self.log_max = float(np.percentile(log_all, self.brightness_pct))
            else:
                self.log_min, self.log_max = 0.0, 1.0
        self._draw_sagittal(cx, cy, cz)
        self._draw_coronal(cx, cy, cz)
        self._draw_axial(cx, cy, cz)
        self._draw_3d(cx, cy, cz)
        self.first_render = False
        self.plotter.render()
        self.coords_changed.emit(cx, cy, cz)

    def _ft_slice_mesh(self, grid, scalars_name: str):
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
        nx, ny, nz = len(self.ft.ft_x), len(self.ft.ft_y), len(self.ft.ft_z)
        raw_power = self.ft.ft_grid.point_data["Power"].reshape((nx, ny, nz), order="F")
        raw_slice = raw_power[:, self.iy, :]
        sag_meg = pv.RectilinearGrid(self.ft.ft_x, np.array([cy]), self.ft.ft_z)
        sag_meg.point_data["LogPower"] = np.log10(raw_slice + 1e-15).flatten(order="F")
        threshed = self._ft_slice_mesh(sag_meg, "LogPower")
        if threshed.n_points > 0:
            self.plotter.add_mesh(threshed, scalars="LogPower", cmap="hot",
                                  clim=[self.log_min, self.log_max], name="sag_meg",
                                  show_scalar_bar=False, pickable=True, opacity=0.8)
        else:
            self.plotter.remove_actor("sag_meg")
        cross_y = cy + 1.0
        x_min, x_max = self.ft.ft_x[0], self.ft.ft_x[-1]
        z_min, z_max = self.ft.ft_z[0], self.ft.ft_z[-1]
        self.plotter.add_mesh(pv.Line((cx, cross_y, z_min), (cx, cross_y, z_max)),
                              color="cyan", name="sag_v", line_width=2)
        self.plotter.add_mesh(pv.Line((x_min, cross_y, cz), (x_max, cross_y, cz)),
                              color="cyan", name="sag_h", line_width=2)
        self.plotter.add_text(f"Y: {cy:.1f} mm", name="sag_coord",
                              color="#888888", font_size=7, position="upper_left")
        if self.sensors_obj is not None:
            sag_sensors = self.sensors_obj.project_to_plane(axis='y', coord=cy)
            if sag_sensors is not None:
                self.plotter.add_mesh(sag_sensors, color="cyan", name="sensors_2d_sag",
                                      render_points_as_spheres=True, point_size=5, pickable=False)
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
        nx, ny, nz = len(self.ft.ft_x), len(self.ft.ft_y), len(self.ft.ft_z)
        raw_power = self.ft.ft_grid.point_data["Power"].reshape((nx, ny, nz), order="F")
        raw_slice = raw_power[self.ix, :, :]
        cor_meg = pv.RectilinearGrid(np.array([cx]), self.ft.ft_y, self.ft.ft_z)
        cor_meg.point_data["LogPower"] = np.log10(raw_slice + 1e-15).flatten(order="F")
        threshed = self._ft_slice_mesh(cor_meg, "LogPower")
        if threshed.n_points > 0:
            self.plotter.add_mesh(threshed, scalars="LogPower", cmap="hot",
                                  clim=[self.log_min, self.log_max], name="cor_meg",
                                  show_scalar_bar=False, pickable=True, opacity=0.8)
        else:
            self.plotter.remove_actor("cor_meg")
        cross_x = cx - 1.0
        y_min, y_max = self.ft.ft_y[0], self.ft.ft_y[-1]
        z_min, z_max = self.ft.ft_z[0], self.ft.ft_z[-1]
        self.plotter.add_mesh(pv.Line((cross_x, cy, z_min), (cross_x, cy, z_max)),
                              color="cyan", name="cor_v", line_width=2)
        self.plotter.add_mesh(pv.Line((cross_x, y_min, cz), (cross_x, y_max, cz)),
                              color="cyan", name="cor_h", line_width=2)
        self.plotter.add_text(f"X: {cx:.1f} mm", name="cor_coord",
                              color="#888888", font_size=7, position="upper_left")
        if self.sensors_obj is not None:
            cor_sensors = self.sensors_obj.project_to_plane(axis='x', coord=cx)
            if cor_sensors is not None:
                self.plotter.add_mesh(cor_sensors, color="cyan", name="sensors_2d_cor",
                                      render_points_as_spheres=True, point_size=5, pickable=False)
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
        nx, ny, nz = len(self.ft.ft_x), len(self.ft.ft_y), len(self.ft.ft_z)
        raw_power = self.ft.ft_grid.point_data["Power"].reshape((nx, ny, nz), order="F")
        raw_slice = raw_power[:, :, self.iz]
        axi_meg = pv.RectilinearGrid(self.ft.ft_x, self.ft.ft_y, np.array([cz]))
        axi_meg.point_data["LogPower"] = np.log10(raw_slice + 1e-15).flatten(order="F")
        threshed = self._ft_slice_mesh(axi_meg, "LogPower")
        if threshed.n_points > 0:
            self.plotter.add_mesh(threshed, scalars="LogPower", cmap="hot",
                                  clim=[self.log_min, self.log_max], name="axi_meg",
                                  show_scalar_bar=False, pickable=True, opacity=0.8)
        else:
            self.plotter.remove_actor("axi_meg")
        cross_z = cz + 1.0
        x_min, x_max = self.ft.ft_x[0], self.ft.ft_x[-1]
        y_min, y_max = self.ft.ft_y[0], self.ft.ft_y[-1]
        self.plotter.add_mesh(pv.Line((cx, y_min, cross_z), (cx, y_max, cross_z)),
                              color="cyan", name="axi_v", line_width=2)
        self.plotter.add_mesh(pv.Line((x_min, cy, cross_z), (x_max, cy, cross_z)),
                              color="cyan", name="axi_h", line_width=2)
        self.plotter.add_text(f"Z: {cz:.1f} mm", name="axi_coord",
                              color="#888888", font_size=7, position="upper_left")
        if self.sensors_obj is not None:
            axi_sensors = self.sensors_obj.project_to_plane(axis='z', coord=cz)
            if axi_sensors is not None:
                self.plotter.add_mesh(axi_sensors, color="cyan", name="sensors_2d_axi",
                                      render_points_as_spheres=True, point_size=5, pickable=False)
        if self.first_render:
            self.plotter.view_xy()
            self.plotter.camera.up = (1, 0, 0)
            self.plotter.camera.parallel_projection = True
        self.plotter.reset_camera_clipping_range()

    def _draw_3d(self, cx, cy, cz):
        self.plotter.subplot(1, 1)
        x_min, x_max = self.ft.ft_x[0], self.ft.ft_x[-1]
        y_min, y_max = self.ft.ft_y[0], self.ft.ft_y[-1]
        z_min, z_max = self.ft.ft_z[0], self.ft.ft_z[-1]
        for name, p0, p1 in [
            ("3d_line_x", (x_min, cy, cz), (x_max, cy, cz)),
            ("3d_line_y", (cx, y_min, cz), (cx, y_max, cz)),
            ("3d_line_z", (cx, cy, z_min), (cx, cy, z_max)),
        ]:
            self.plotter.add_mesh(pv.Line(p0, p1), color="cyan", name=name)
        if self.ft.voxels_mesh is not None:
            pows = self.ft.voxels_mesh.point_data["Power"]
            self.ft.voxels_mesh.point_data["LogPower"] = np.log10(pows + 1e-15)
            self.plotter.add_mesh(
                self.ft.voxels_mesh, scalars="LogPower", cmap="hot",
                clim=[self.log_min, self.log_max], opacity=0.8,
                name="ft_3d", show_scalar_bar=False,
            )
        else:
            self.plotter.remove_actor("ft_3d")
        if self.ft_sensors is not None:
            self.plotter.add_mesh(self.ft_sensors, color="cyan", name="sensors_3d",
                                  render_points_as_spheres=True, point_size=8, opacity=0.8)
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
        self.ft = self.mri = self.ft_sensors = self.sensors_obj = None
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

    # Индексы страниц QStackedWidget
    PAGE_FT       = 0
    PAGE_RAW      = 1
    PAGE_SPECTRUM = 2
    PAGE_MRI3D    = 3

    def __init__(self):
        super().__init__()
        self.setWindowTitle("ФТ & МРТ Joint Viewer")
        self.resize(1280, 800)

        self.mri = MRI()
        self.ft = FT()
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

        title = QLabel("ФТ Viewer\n+ МРТ Overlay")
        title.setObjectName("app_title")
        title.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        side_layout.addWidget(title)

        div = QFrame(); div.setFrameShape(QFrame.Shape.HLine); div.setObjectName("divider")
        side_layout.addWidget(div)

        # ── Переключатель режима просмотра ──────────────────────────────
        mode_grp = QGroupBox("Режим просмотра")
        mode_layout = QVBoxLayout(mode_grp)
        mode_layout.setContentsMargins(8, 8, 8, 8)

        self._view_menu = QMenu(self)
        self._view_menu.setStyleSheet("""
            QMenu {
                background: #2a2a2a; color: #e0e0e0;
                border: 1px solid #444; border-radius: 6px;
                padding: 4px 0px;
            }
            QMenu::item { padding: 8px 20px; font-size: 13px; }
            QMenu::item:selected { background: #2196F3; color: #fff; border-radius: 4px; }
            QMenu::item:checked { color: #4fc3f7; font-weight: bold; }
        """)

        self._pages = [
            (self.PAGE_FT,       " ФТ / МРТ"),
            (self.PAGE_RAW,      "  Сырые МЭГ"),
            (self.PAGE_SPECTRUM, "  Анализ спектров"),
            (self.PAGE_MRI3D,    "🧠  МРТ 3D (вращение)"),
        ]
        self._mode_actions = []
        for page_id, label in self._pages:
            act = self._view_menu.addAction(label)
            act.setCheckable(True)
            act.setData(page_id)
            act.triggered.connect(lambda checked, pid=page_id: self._switch_view(pid))
            self._mode_actions.append(act)
        self._mode_actions[0].setChecked(True)

        self.btn_view_mode = QToolButton()
        self.btn_view_mode.setText("🧠  ФТ / МРТ  ▾")
        self.btn_view_mode.setMenu(self._view_menu)
        self.btn_view_mode.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_view_mode.setFixedHeight(36)
        self.btn_view_mode.setMinimumWidth(220)
        self.btn_view_mode.setStyleSheet("""
            QToolButton {
                background: #2196F3; color: #fff;
                border: none; border-radius: 6px;
                font-size: 13px; font-weight: 500;
                padding: 0 12px;
                text-align: left;
            }
            QToolButton:hover { background: #1976D2; }
            QToolButton::menu-indicator { image: none; }
        """)

        mode_layout.addWidget(self.btn_view_mode)
        side_layout.addWidget(mode_grp)

        # ── Загрузка данных ─────────────────────────────────────────────
        grp = QGroupBox("Загрузка данных")
        grp_layout = QVBoxLayout(grp); grp_layout.setSpacing(8)

        self.btn_meg = self._make_btn("1.  Загрузить ФТ + датчики", self.ACCENT_BLUE, self._load_ft)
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

        # ── Активные виды ───────────────────────────────────────────────
        views_grp = QGroupBox("Активные виды")
        views_layout = QVBoxLayout(views_grp); views_layout.setSpacing(6)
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
            row.addWidget(lbl_coord); row.addWidget(lbl_name); row.addStretch()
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

        # ── Яркость среза источников ────────────────────────────────
        bright_grp = QGroupBox("Яркость источников")
        bright_layout = QVBoxLayout(bright_grp)
        bright_layout.setSpacing(4)

        bright_row = QHBoxLayout()
        bright_row.addWidget(QLabel("Ярче"))
        self.slider_brightness = QSlider(Qt.Orientation.Horizontal)
        self.slider_brightness.setRange(90, 100)   # 90% = ярче, 100% = как есть
        self.slider_brightness.setValue(95)
        self.slider_brightness.setTickInterval(1)
        self.slider_brightness.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider_brightness.valueChanged.connect(self._on_brightness_changed)
        bright_row.addWidget(self.slider_brightness)
        bright_row.addWidget(QLabel("Норма"))
        bright_layout.addLayout(bright_row)

        self.lbl_brightness = QLabel("Порог: 95%")
        self.lbl_brightness.setStyleSheet("font-size:11px; color:#888; text-align:center;")
        self.lbl_brightness.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        bright_layout.addWidget(self.lbl_brightness)
        side_layout.addWidget(bright_grp)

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

        # ════════════════════════════════════════════════════════════════
        # Центральная область: стек страниц
        # ════════════════════════════════════════════════════════════════
        self.stack = QStackedWidget()

        self.viewer = Viewer(self)
        self.viewer.coords_changed.connect(self._on_coords_changed)

        self.raw_viewer      = RawSignalViewer(self)
        self.spectrum_viewer = SpectrumViewer(self)
        self.mri3d_viewer    = MRI3DViewer(self)

        self.stack.addWidget(self.viewer)           # PAGE_FT       = 0
        self.stack.addWidget(self.raw_viewer)       # PAGE_RAW      = 1
        self.stack.addWidget(self.spectrum_viewer)  # PAGE_SPECTRUM = 2
        self.stack.addWidget(self.mri3d_viewer)     # PAGE_MRI3D    = 3
        self.stack.setCurrentIndex(self.PAGE_FT)

        root_layout.addWidget(self.stack)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Готово. Загрузите файл Функциональной томограммы.")

    # ── Переключение страниц ─────────────────────────────────────────────────

    def _switch_view(self, page: int):
        self.stack.setCurrentIndex(page)
        # Обновляем галочку и текст кнопки
        for act in self._mode_actions:
            act.setChecked(act.data() == page)
        label = next(lbl for pid, lbl in self._pages if pid == page)
        self.btn_view_mode.setText(f"{label}  ▾")
        self.status_bar.showMessage(f"Режим: {label.strip()}")

    # ── Вспомогательные фабрики виджетов ────────────────────────────────────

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

    @pyqtSlot(float, float, float)
    def _on_coords_changed(self, cx: float, cy: float, cz: float):
        self._view_coord_labels["sag"].setText(f"Y: {cy:.1f} мм")
        self._view_coord_labels["cor"].setText(f"X: {cx:.1f} мм")
        self._view_coord_labels["axi"].setText(f"Z: {cz:.1f} мм")

    @pyqtSlot()
    def _load_ft(self):
        path, _ = QFileDialog.getOpenFileName(self, "Файл ФТ", "", "MATLAB Files (*.mat)")
        if not path: return
        self._set_busy(True)
        self.status_bar.showMessage("Загрузка ФТ…")
        self._worker = FTLoader(self.ft, self.sensors, path)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self.status_bar.showMessage)
        self._worker.finished.connect(self._on_ft_loaded)
        self._worker.finished.connect(self._thread.quit)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    @pyqtSlot(bool, str)
    def _on_ft_loaded(self, ok: bool, msg: str):
        self._set_busy(False)
        if not ok:
            QMessageBox.critical(self, "Ошибка", msg or "Не удалось загрузить ФТ!")
            self.status_bar.showMessage("Ошибка загрузки ФТ.")
            return
        worker: FTLoader = self._worker
        self.viewer.init_ft(self.ft, self.sensors if worker.sensors_ok else None)
        self.mri3d_viewer.set_ft(self.ft)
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
            self.mri3d_viewer.set_mri(self.mri)
            self.status_bar.showMessage("МРТ наложен как фон. Доступна вкладка «МРТ 3D».")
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
        self._worker = FTFilterWorker(self.ft, fmin, fmax)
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
        self.viewer.update_ft_filter()
        self.mri3d_viewer.set_ft(self.ft)
        if self.ft.v_max == 0:
            self.status_bar.showMessage(
                f"Фильтр применён. В диапазоне {self.spin_fmin.value()}-{self.spin_fmax.value()} Гц нет данных."
            )
        else:
            self.status_bar.showMessage("Фильтр успешно применён.")

    @pyqtSlot()
    def _reset_all(self):
        self.viewer.reset_all()
        self.mri3d_viewer.reset()
        self.mri = MRI(); self.ft = FT(); self.sensors = Sensors()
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

    @pyqtSlot(int)
    def _on_brightness_changed(self, value: int):
        self.lbl_brightness.setText(f"Порог: {value}%")
        self.viewer.brightness_pct = float(value)
        self.viewer.log_max = None  # сбрасываем кэш — пересчитается в update_view
        self.viewer.update_view()

    def _set_busy(self, busy: bool):
        has_ft = self.ft.ft_x is not None
        self.progress_bar.setVisible(busy)
        self.btn_meg.setEnabled(not busy)
        self.btn_mri.setEnabled(not busy and has_ft)
        self.btn_reset.setEnabled(not busy and has_ft)
        self.btn_apply_filter.setEnabled(not busy and has_ft)
        self.spin_fmin.setEnabled(not busy)
        self.spin_fmax.setEnabled(not busy)

    def closeEvent(self, event):
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(3000)
        self.viewer.cleanup()
        self.mri3d_viewer.cleanup()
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