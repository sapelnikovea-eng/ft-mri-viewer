import os
import h5py
import numpy as np
import pyvista as pv


class MRI:
    def __init__(self):
        self.mri_data = None
        self.x_vals = self.y_vals = self.z_vals = None
        self.Nx = self.Ny = self.Nz = 0

    def load_data(self, path):
        try:
            # 1. Загрузка воксельных данных
            with h5py.File(os.path.join(path, 'sub0006_mri_001.mat'), 'r') as f:
                raw = np.array(f['mricut'])
                # Из порядка Matlab (Z, Y, X) в (X, Y, Z)
                data = np.transpose(raw, (2, 1, 0))

            # 2. Загрузка координат
            with h5py.File(os.path.join(path, 'sub0006_mri_000.mat'), 'r') as f:
                x = np.array(f['x']).flatten() * 1000
                y = np.array(f['y']).flatten() * 1000
                z = np.array(f['z']).flatten() * 1000

            # --- ПРИВЕДЕНИЕ К СТАНДАРТУ ТЗ (RAS: L->R, P->A, I->S) ---
            # Проверяем монотонность: если ось убывает, переворачиваем её и данные

            # X: должен расти Слева направо
            if x[0] > x[-1]:
                x = x[::-1]
                data = np.flip(data, axis=0)

            # Y: должен расти от Затылка к Носу
            if y[0] > y[-1]:
                y = y[::-1]
                data = np.flip(data, axis=1)

            # Z: должен расти от Шеи к Макушке
            if z[0] > z[-1]:
                z = z[::-1]
                data = np.flip(data, axis=2)

            self.mri_data = data
            self.x_vals, self.y_vals, self.z_vals = x, y, z

            self.Nx, self.Ny, self.Nz = len(x), len(y), len(z)

            print(f"[MRI] Данные загружены по стандарту RAS (NIfTI)")
            print(f"[MRI] X (L->R): {x[0]:.1f}..{x[-1]:.1f} мм")
            print(f"[MRI] Y (P->A): {y[0]:.1f}..{y[-1]:.1f} мм")
            print(f"[MRI] Z (I->S): {z[0]:.1f}..{z[-1]:.1f} мм")
            return True
        except Exception as e:
            print(f"Ошибка загрузки МРТ: {e}")
            return False

    def get_slice_sagittal(self, iy):
        """ Сагиттальный (плоскость XZ) — взгляд сбоку """
        cy = self.y_vals[iy]
        grid = pv.RectilinearGrid(self.x_vals, np.array([cy]), self.z_vals)
        # order="F" важен для корректной передачи данных из массива в VTK
        grid.point_data["MRI"] = self.mri_data[:, iy, :].flatten(order="F")
        return grid

    def get_slice_coronal(self, ix):
        """ Корональный (плоскость YZ) — взгляд в лицо """
        cx = self.x_vals[ix]
        grid = pv.RectilinearGrid(np.array([cx]), self.y_vals, self.z_vals)
        grid.point_data["MRI"] = self.mri_data[ix, :, :].flatten(order="F")
        return grid

    def get_slice_axial(self, iz):
        """ Аксиальный (плоскость XY) — взгляд сверху """
        cz = self.z_vals[iz]
        grid = pv.RectilinearGrid(self.x_vals, self.y_vals, np.array([cz]))
        grid.point_data["MRI"] = self.mri_data[:, :, iz].flatten(order="F")
        return grid