import os
import h5py
import numpy as np
import pyvista as pv
from tkinter import filedialog, Tk


class MEGVisualizerPyVista:
    def __init__(self):
        self.grid_x = None
        self.grid_y = None
        self.grid_z = None
        self.rt = None
        self.tr = None
        self.ft_cells = None
        self.sensor_pnts = None

    def load_file(self):
        root = Tk()
        root.withdraw()
        file_path = filedialog.askopenfilename(
            title="Выберите файл MEG (FT_*.mat)",
            filetypes=[("MATLAB v7.3 files", "*.mat")]
        )
        root.destroy()

        if not file_path:
            return False

        try:
            with h5py.File(file_path, 'r') as f:
                # Сетка
                self.grid_x = f['x_precise'][()].flatten()
                self.grid_y = f['y_precise'][()].flatten()
                self.grid_z = f['z_precise'][()].flatten()

                # Трансформация
                if 'rt' in f: self.rt = f['rt'][()]
                if 'tr' in f: self.tr = f['tr'][()].flatten()

                # Данные источников
                if 'ft_cells_q' in f:
                    cells = f['ft_cells_q'][()]
                    self.ft_cells = cells.T if cells.shape[0] < cells.shape[1] else cells

                # Датчики (только шлем)
                if 'grad' in f:
                    pnt = f['grad']['pnt'][()]
                    pnts_all = pnt.T if pnt.shape[0] == 3 else pnt
                    self.sensor_pnts = pnts_all[:275, :]

            print(f"Загружено: {os.path.basename(file_path)}")
            return True
        except Exception as e:
            print(f"Ошибка загрузки: {e}")
            return False

    def visualize(self):
        if self.ft_cells is None: return

        print("Расчет вокселей и применение контрастной палитры...")

        # 1. ТОЧНЫЙ РАЗМЕР ВОКСЕЛЯ
        dx = abs(self.grid_x[1] - self.grid_x[0]) if len(self.grid_x) > 1 else 0.005
        dy = abs(self.grid_y[1] - self.grid_y[0]) if len(self.grid_y) > 1 else 0.005
        dz = abs(self.grid_z[1] - self.grid_z[0]) if len(self.grid_z) > 1 else 0.005

        flat_indices = self.ft_cells[:, 2].astype(int) - 1
        powers = self.ft_cells[:, 4]

        # 2. ПОРОГ (Отсекаем фоновый шум, оставляем только топ 50% активности)
        threshold = np.percentile(powers, 50)
        mask = powers > threshold
        active_powers = powers[mask]

        # Перевод в 3D координаты
        shape = (len(self.grid_x), len(self.grid_y), len(self.grid_z))
        ix, iy, iz = np.unravel_index(flat_indices[mask], shape, order='F')
        points = np.c_[self.grid_x[ix], self.grid_y[iy], self.grid_z[iz]]

        # Создаем облако
        cloud = pv.PolyData(points)
        cloud["Power"] = active_powers

        # Строим кубики (воксели)
        voxel_geom = pv.Cube(x_length=dx, y_length=dy, z_length=dz)
        voxels_mesh = cloud.glyph(geom=voxel_geom, scale=False, orient=False)

        # 3. ВИЗУАЛИЗАЦИЯ
        plotter = pv.Plotter(title="MEG Voxel Visualizer (ftviewer style)")
        plotter.set_background("black")

        # --- РЕШЕНИЕ ПРОБЛЕМЫ ЦВЕТА И КОНТРАСТА ---
        # Высчитываем верхнюю границу цвета без учета сумасшедших выбросов
        v_min = threshold
        v_max = np.percentile(active_powers, 95)  # Топ-5% мощности будут чисто красными

        # Используем палитру 'turbo' - это современная версия 'jet'.
        # Она сохраняет ту же радугу (от синего к красному), но синий в ней
        # более яркий и голубоватый, поэтому он НИКОГДА не сливается с черным фоном.
        plotter.add_mesh(voxels_mesh,
                         scalars="Power",
                         cmap="turbo",  # Заменил jet на turbo для лучшей читаемости
                         clim=[v_min, v_max],  # МАГИЯ КОНТРАСТА (распределяет цвета равномерно)
                         lighting=True,
                         smooth_shading=False,
                         name="sources")

        # Отрисовка датчиков
        if self.sensor_pnts is not None and self.rt is not None:
            sensors_mri = np.dot(self.sensor_pnts, self.rt) + self.tr
            plotter.add_mesh(pv.PolyData(sensors_mri),
                             color="white",
                             point_size=12,
                             render_points_as_spheres=True,
                             opacity=0.2)

        plotter.add_scalar_bar("Spectral Power (Contrast Adjusted)")
        plotter.add_axes()

        print("Запуск окна...")
        plotter.show()


if __name__ == "__main__":
    app = MEGVisualizerPyVista()
    if app.load_file():
        app.visualize()