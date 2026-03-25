import os
import h5py
import numpy as np
import pyvista as pv
from tkinter import filedialog, Tk


class MRI:
    def __init__(self):
        self.mri_data = None
        self.x_vals = self.y_vals = self.z_vals = None

        # Индексы текущего среза
        self.ix = self.iy = self.iz = 0
        self.Nx = self.Ny = self.Nz = 0
        self.first_render = True

    """def load_data(self):
        root = Tk()
        root.withdraw()
        path = filedialog.askdirectory(title="Выберите папку с файлами МРТ")
        root.destroy()

        if not path: return False

        try:
            with h5py.File(os.path.join(path, 'sub0006_mri_001.mat'), 'r') as f:
                self.mri_data = np.array(f['mricut']).T

            with h5py.File(os.path.join(path, 'sub0006_mri_000.mat'), 'r') as f:
                self.x_vals = np.array(f['x']).flatten() * 1000
                self.y_vals = np.array(f['y']).flatten() * 1000
                self.z_vals = np.array(f['z']).flatten() * 1000

            self.Nx, self.Ny, self.Nz = self.mri_data.shape
            self.ix, self.iy, self.iz = self.Nx // 2, self.Ny // 2, self.Nz // 2

            # Создаем мастер-сетку один раз при загрузке
            self._init_grid()
            return True
        except Exception as e:
            print(f"Ошибка загрузки: {e}")
            return False"""

    def load_data(self, path):
        """ Загружает .mat файлы (HDF5 формат) по переданному пути """
        try:
            with h5py.File(os.path.join(path, 'sub0006_mri_001.mat'), 'r') as f:
                self.mri_data = np.array(f['mricut']).T

            with h5py.File(os.path.join(path, 'sub0006_mri_000.mat'), 'r') as f:
                self.x_vals = np.array(f['x']).flatten() * 1000
                self.y_vals = np.array(f['y']).flatten() * 1000
                self.z_vals = np.array(f['z']).flatten() * 1000

            self.Nx, self.Ny, self.Nz = self.mri_data.shape
            self.ix, self.iy, self.iz = self.Nx // 2, self.Ny // 2, self.Nz // 2

            self._init_grid()
            return True
        except Exception as e:
            print(f"Ошибка загрузки МРТ: {e}")
            return False

    def _init_grid(self):
        """ Загружает все данные в единую 3D-матрицу VTK (избавляет от искажений памяти) """
        dx = abs(self.x_vals[1] - self.x_vals[0]) if len(self.x_vals) > 1 else 1.0
        dy = abs(self.y_vals[1] - self.y_vals[0]) if len(self.y_vals) > 1 else 1.0
        dz = abs(self.z_vals[1] - self.z_vals[0]) if len(self.z_vals) > 1 else 1.0

        self.grid = pv.ImageData(
            dimensions=(self.Nx, self.Ny, self.Nz),
            spacing=(dx, dy, dz),
            origin=(self.x_vals[0], self.y_vals[0], self.z_vals[0])
        )
        self.grid.point_data["MRI"] = self.mri_data.flatten(order="F")

    def on_click(self, point):
        """ Обработка клика и поиск ближайшего индекса (мгновенно) """
        if point is None or len(point) != 3: return
        cx, cy, cz = point

        # Находим индексы
        self.ix = np.argmin(np.abs(self.x_vals - cx))
        self.iy = np.argmin(np.abs(self.y_vals - cy))
        self.iz = np.argmin(np.abs(self.z_vals - cz))

        self.update_view()

    def update_view(self):
        """ Мгновенно вырезаем подмножество (subset) из сетки и обновляем окна """
        cx, cy, cz = self.x_vals[self.ix], self.y_vals[self.iy], self.z_vals[self.iz]

        # === 0,0: Sagittal (Бок) -> X фиксирован ===
        self.plotter.subplot(0, 0)
        sag = self.grid.extract_subset((0, self.Nx - 1, self.iy, self.iy, 0, self.Nz - 1))
        self.plotter.add_mesh(sag, scalars="MRI", cmap="gray", name="sag_mesh", show_scalar_bar=False, pickable=True)
        self.plotter.add_mesh(pv.Line((cx, cy, self.z_vals[0]), (cx, cy, self.z_vals[-1])), color='cyan', name='sag_v')
        self.plotter.add_mesh(pv.Line((self.x_vals[0], cy, cz), (self.x_vals[-1], cy, cz)), color='cyan', name='sag_h')
        self.plotter.add_text(f"Sagittal (Side) | Y: {cy:.1f}mm", name="sag_text", color='white', font_size=10,
                              position='upper_left')

        if self.first_render:
            self.plotter.view_xz()
            self.plotter.camera.parallel_projection = True
        self.plotter.reset_camera_clipping_range()  # <--- Фикс исчезновения

        # === 0,1: Coronal (Перед) -> Y фиксирован ===
        self.plotter.subplot(0, 1)
        cor = self.grid.extract_subset((self.ix, self.ix, 0, self.Ny - 1, 0, self.Nz - 1))
        self.plotter.add_mesh(cor, scalars="MRI", cmap="gray", name="cor_mesh", show_scalar_bar=False, pickable=True)
        self.plotter.add_mesh(pv.Line((cx, cy, self.z_vals[0]), (cx, cy, self.z_vals[-1])), color='cyan', name='cor_v')
        self.plotter.add_mesh(pv.Line((cx, self.y_vals[0], cz), (cx, self.y_vals[-1], cz)), color='cyan', name='cor_h')
        self.plotter.add_text(f"Coronal (Front) | X: {cx:.1f}mm", name="cor_text", color='white', font_size=10,
                              position='upper_left')

        if self.first_render:
            self.plotter.view_yz()
            self.plotter.camera.parallel_projection = True
        self.plotter.reset_camera_clipping_range()  # <--- Фикс исчезновения

        # === 1,0: Axial (Верх) -> Z фиксирован ===
        self.plotter.subplot(1, 0)
        axi = self.grid.extract_subset((0, self.Nx - 1, 0, self.Ny - 1, self.iz, self.iz))
        self.plotter.add_mesh(axi, scalars="MRI", cmap="gray", name="axi_mesh", show_scalar_bar=False, pickable=True)
        self.plotter.add_mesh(pv.Line((cx, self.y_vals[0], cz), (cx, self.y_vals[-1], cz)), color='cyan', name='axi_v')
        self.plotter.add_mesh(pv.Line((self.x_vals[0], cy, cz), (self.x_vals[-1], cy, cz)), color='cyan', name='axi_h')
        self.plotter.add_text(f"Axial (Top) | Z: {cz:.1f}mm", name="axi_text", color='white', font_size=10,
                              position='upper_left')

        if self.first_render:
            self.plotter.view_xy()
            self.plotter.camera.parallel_projection = True
        self.plotter.reset_camera_clipping_range()  # <--- Фикс исчезновения

        self.first_render = False
        self.plotter.render()

    def show(self):
        """ Подготовка окон и запуск интерфейса """
        self.plotter = pv.Plotter(shape=(2, 2), title="MRI Fast Viewer", border=False)
        self.plotter.set_background("#121212")

        # Четвертое окно оставляем пустым
        self.plotter.subplot(1, 1)
        self.plotter.set_background("#121212")

        # Запускаем первую отрисовку
        self.update_view()

        # Слушатель кликов
        self.plotter.enable_point_picking(callback=self.on_click, show_message=False, show_point=False,
                                          left_clicking=True)

        self.plotter.show()


if __name__ == "__main__":
    app = MRI()
    if app.load_data():
        app.show()