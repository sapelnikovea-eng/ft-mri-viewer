import h5py
import numpy as np
import pyvista as pv
import scipy.ndimage as ndimage


class MEG:
    def __init__(self):
        self.voxels_mesh = None
        self.meg_grid = None
        self.threshold = 0  # Всегда 0
        self.v_max = 0
        self.meg_x = self.meg_y = self.meg_z = None

        # Переменная для хранения сырых данных из HDF5
        self.ft_cells = None

    def load_data(self, file_path, mri_path=None):
        try:
            with h5py.File(file_path, 'r') as f:
                grid_x = np.array(f['x_precise'][()].flatten()) * 1000
                grid_y = np.array(f['y_precise'][()].flatten()) * 1000
                grid_z = np.array(f['z_precise'][()].flatten()) * 1000

                cells = f['ft_cells_q'][()]
                ft_cells = cells.T if cells.shape[0] < cells.shape[1] else cells

                # Сохраняем исходные данные, чтобы фильтр мог с ними работать!
                self.ft_cells = ft_cells

                # Фильтрация только по частоте (> 1 Гц)
                mask_freq = ft_cells[:, 0] >= 1.0
                filtered = ft_cells[mask_freq]

                if len(filtered) == 0:
                    print("[MEG] Нет данных выше 1 Гц")
                    return False

                flat_indices = filtered[:, 2].astype(int) - 1
                powers = filtered[:, 4]

            self.meg_x, self.meg_y, self.meg_z = grid_x, grid_y, grid_z
            shape = (len(grid_x), len(grid_y), len(grid_z))
            n_total = shape[0] * shape[1] * shape[2]

            valid = (flat_indices >= 0) & (flat_indices < n_total)
            flat_indices, powers = flat_indices[valid], powers[valid]

            # Суммирование мощностей в одном вокселе
            powers_summed = np.bincount(flat_indices, weights=powers, minlength=n_total)

            # Находим все воксели, где мощность > 0
            unique_idx = np.where(powers_summed > 0)[0]
            active_powers = powers_summed[unique_idx]

            self.v_max = float(np.max(active_powers)) if len(active_powers) else 1.0
            self.threshold = 0  # ПОРОГ УБРАН

            # Сетка для 2D срезов
            self.meg_grid = pv.RectilinearGrid(grid_x, grid_y, grid_z)
            self.meg_grid.point_data["Power"] = powers_summed

            # 3D Облако (отображаем ВСЕ активные воксели)
            if len(unique_idx) > 0:
                ix, iy, iz = np.unravel_index(unique_idx, shape, order='F')
                points = np.c_[grid_x[ix], grid_y[iy], grid_z[iz]]
                cloud = pv.PolyData(points)
                cloud["Power"] = active_powers

                dx = abs(np.median(np.diff(grid_x))) if len(grid_x) > 1 else 5.0
                dy = abs(np.median(np.diff(grid_y))) if len(grid_y) > 1 else 5.0
                dz = abs(np.median(np.diff(grid_z))) if len(grid_z) > 1 else 5.0

                self.voxels_mesh = cloud.glyph(
                    geom=pv.Cube(x_length=dx, y_length=dy, z_length=dz),
                    scale=False, orient=False
                )

            print(f"[MEG] Загружено источников: {len(filtered)}")
            print(f"[MEG] Отображается вокселей: {len(unique_idx)} (порог 0)")
            return True
        except Exception as e:
            print(f"Ошибка МЭГ: {e}")
            return False

    def interpolate_to_mri(self, mri_shape):
        meg_nx = len(self.meg_x)
        meg_ny = len(self.meg_y)
        meg_nz = len(self.meg_z)

        raw_power = self.meg_grid.point_data["Power"].reshape(
            (meg_nx, meg_ny, meg_nz), order="F"
        )
        return raw_power

    def get_log_overlay(self, power_3d, axis, ix, iy, iz, mri):
        epsilon = 1e-15

        if axis == 'y':
            raw_slice = power_3d[:, iy, :]
            sl = pv.RectilinearGrid(
                mri.x_vals, np.array([mri.y_vals[iy]]), mri.z_vals
            )
        elif axis == 'x':
            raw_slice = power_3d[ix, :, :]
            sl = pv.RectilinearGrid(
                np.array([mri.x_vals[ix]]), mri.y_vals, mri.z_vals
            )
        else:  # 'z'
            raw_slice = power_3d[:, :, iz]
            sl = pv.RectilinearGrid(
                mri.x_vals, mri.y_vals, np.array([mri.z_vals[iz]])
            )

        log_slice = np.log10(raw_slice + epsilon)
        sl.point_data["LogPower"] = log_slice.flatten(order="F")

        # Если 3D-облако не пустое (есть источники)
        if self.voxels_mesh is not None:
            pows = self.voxels_mesh.point_data["Power"]
            log_pows = np.log10(pows + epsilon)
            self.voxels_mesh.point_data["LogPower"] = log_pows

            log_max = float(np.max(log_pows))
            log_min = float(np.min(log_pows))
        else:
            log_max = 0.0
            log_min = -15.0

        threshold_value = 0
        threshed = sl.threshold(threshold_value, scalars="LogPower")

        if threshed.n_points > 0:
            return threshed, log_min, log_max

        return None, log_min, log_max

    def frequency_filter(self, numin=None, numax=None, quality=None, powerline=None):
        """
        Фильтрация частот: оставляет заданный диапазон (numin - numax).
        """
        cells = self.ft_cells.copy()

        if numin is None:
            numin = getattr(self, 'numin_', 0.0)
        if numax is None:
            numax = getattr(self, 'numax_', 100.0)
        if quality is None:
            quality = 0.0

        if powerline:
            line_freqs = powerline * np.arange(1, np.floor_divide(self.numax_, powerline) + 1)
            nw2 = 0.25
            idx = [np.logical_and(cells[:, 1] > lf - nw2, cells[:, 1] < lf + nw2) for lf in line_freqs]

            if len(idx) > 0:
                idx2 = np.where(np.any(np.array(idx), axis=0))[0]
                cells = np.delete(cells, idx2, axis=0)

        # Полосовой фильтр (по частоте) и фильтр по качеству
        idx_freq = np.logical_and(cells[:, 1] >= numin, cells[:, 1] <= numax)
        idx_qual = cells[:, 5] >= quality

        cells = cells[np.logical_and(idx_freq, idx_qual), :]
        return cells

    def update_power_grid(self, fmin, fmax):
        """
        Метод-связка. Вызывает frequency_filter и физически пересобирает
        3D-сетки, чтобы GUI мог их отрисовать.
        """
        # 1. Получаем отфильтрованные данные
        filtered = self.frequency_filter(numin=fmin, numax=fmax)

        shape = (len(self.meg_x), len(self.meg_y), len(self.meg_z))
        n_total = shape[0] * shape[1] * shape[2]

        # Если после фильтрации не осталось данных
        if len(filtered) == 0:
            self.meg_grid.point_data["Power"] = np.zeros(n_total)
            self.voxels_mesh = None
            self.v_max = 0.0
            print(f"[MEG] В диапазоне {fmin}-{fmax} Гц нет данных.")
            return

        # 2. Извлекаем индексы и мощности
        flat_indices = filtered[:, 2].astype(int) - 1
        powers = filtered[:, 4]

        # 3. Отбрасываем мусорные индексы
        valid = (flat_indices >= 0) & (flat_indices < n_total)
        flat_indices, powers = flat_indices[valid], powers[valid]

        # 4. Суммируем мощности вокселей
        powers_summed = np.bincount(flat_indices, weights=powers, minlength=n_total)

        # 5. Обновляем 2D-сетку (для МРТ-срезов)
        self.meg_grid.point_data["Power"] = powers_summed

        # 6. Обновляем 3D-облако
        unique_idx = np.where(powers_summed > 0)[0]
        active_powers = powers_summed[unique_idx]
        self.v_max = float(np.max(active_powers)) if len(active_powers) else 1.0

        if len(unique_idx) > 0:
            ix, iy, iz = np.unravel_index(unique_idx, shape, order='F')
            points = np.c_[self.meg_x[ix], self.meg_y[iy], self.meg_z[iz]]

            cloud = pv.PolyData(points)
            cloud["Power"] = active_powers

            dx = abs(np.median(np.diff(self.meg_x))) if len(self.meg_x) > 1 else 5.0
            dy = abs(np.median(np.diff(self.meg_y))) if len(self.meg_y) > 1 else 5.0
            dz = abs(np.median(np.diff(self.meg_z))) if len(self.meg_z) > 1 else 5.0

            self.voxels_mesh = cloud.glyph(
                geom=pv.Cube(x_length=dx, y_length=dy, z_length=dz),
                scale=False, orient=False
            )
        else:
            self.voxels_mesh = None

        print(f"[MEG] Сетка обновлена. Диапазон: {fmin}-{fmax} Гц. Оставшихся источников: {len(filtered)}")