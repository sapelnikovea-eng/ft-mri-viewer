import h5py
import numpy as np
import pyvista as pv
import scipy.ndimage as ndimage


class FT:
    def __init__(self):
        self.voxels_mesh = None
        self.ft_grid = None
        self.threshold = 0
        self.v_max = 0
        self.ft_x = self.ft_y = self.ft_z = None
        self.ft_cells = None

    def load_data(self, file_path, mri_path=None):
        try:
            with h5py.File(file_path, 'r') as f:
                # 1. Безопасно читаем координаты (проверяем оба варианта названий)
                if 'x_precise' in f:
                    grid_x = np.array(f['x_precise'][()].flatten()) * 1000
                    grid_y = np.array(f['y_precise'][()].flatten()) * 1000
                    grid_z = np.array(f['z_precise'][()].flatten()) * 1000
                elif 'x' in f:
                    grid_x = np.array(f['x'][()].flatten()) * 1000
                    grid_y = np.array(f['y'][()].flatten()) * 1000
                    grid_z = np.array(f['z'][()].flatten()) * 1000
                else:
                    print("[ФТ] Ошибка: В файле не найдены координатные сетки (x/x_precise)")
                    return False

                self.ft_x, self.ft_y, self.ft_z = grid_x, grid_y, grid_z
                shape = (len(grid_x), len(grid_y), len(grid_z))
                n_total = shape[0] * shape[1] * shape[2]

                # 2. ПРОВЕРКА НА НАЛИЧИЕ ДАННЫХ ТОМОГРАММЫ
                if 'ft_cells_q' not in f:
                    print("[ФТ] Предупреждение: В файле нет данных 'ft_cells_q'. Создаем пустую заглушку.")

                    # Инициализируем пустую заглушку (0 строк, 7 колонок)
                    self.ft_cells = np.empty((0, 7))
                    self.v_max = 1.0
                    self.threshold = 0

                    # Создаем пустую 3D сетку, заполненную нулями
                    self.ft_grid = pv.RectilinearGrid(grid_x, grid_y, grid_z)
                    self.ft_grid.point_data["Power"] = np.zeros(n_total)
                    self.voxels_mesh = None  # Вокселей для отображения нет

                    return True

                # 3. Если данные есть — выполняем стандартный алгоритм
                cells = f['ft_cells_q'][()]
                ft_cells = cells.T if cells.shape[0] < cells.shape[1] else cells
                self.ft_cells = ft_cells

                # ИСПРАВЛЕНО: Индекс изменен с 0 на 1, так как частота находится в колонке 1
                mask_freq = ft_cells[:, 1] >= 1.0
                filtered = ft_cells[mask_freq]

                if len(filtered) == 0:
                    print("[ФТ] Нет данных выше 1 Гц")
                    self.ft_grid = pv.RectilinearGrid(grid_x, grid_y, grid_z)
                    self.ft_grid.point_data["Power"] = np.zeros(n_total)
                    self.voxels_mesh = None
                    return True

                flat_indices = filtered[:, 2].astype(int) - 1
                powers = filtered[:, 4]

                valid = (flat_indices >= 0) & (flat_indices < n_total)
                flat_indices, powers = flat_indices[valid], powers[valid]

                powers_summed = np.bincount(flat_indices, weights=powers, minlength=n_total)
                unique_idx = np.where(powers_summed > 0)[0]
                active_powers = powers_summed[unique_idx]

                self.v_max = float(np.max(active_powers)) if len(active_powers) else 1.0
                self.threshold = 0

                self.ft_grid = pv.RectilinearGrid(grid_x, grid_y, grid_z)
                self.ft_grid.point_data["Power"] = powers_summed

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

                print(f"[ФТ] Загружено источников: {len(filtered)}")
                print(f"[ФТ] Отображается вокселей: {len(unique_idx)} (порог 0)")
                return True

        except Exception as e:
            print(f"Ошибка МЭГ: {e}")
            return False

    def interpolate_to_mri(self, mri_shape):
        meg_nx = len(self.ft_x)
        meg_ny = len(self.ft_y)
        meg_nz = len(self.ft_z)
        raw_power = self.ft_grid.point_data["Power"].reshape(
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
        else:
            raw_slice = power_3d[:, :, iz]
            sl = pv.RectilinearGrid(
                mri.x_vals, mri.y_vals, np.array([mri.z_vals[iz]])
            )

        log_slice = np.log10(raw_slice + epsilon)
        sl.point_data["LogPower"] = log_slice.flatten(order="F")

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

    def Do_filter(self, numin=None, numax=None, quality=None, powerline=None,
                         ampmin=None, ampmax=None,
                         discard_amp_min=False, discard_amp_max=False,
                         powmin=None, powmax=None,
                         discard_pow_min=False, discard_pow_max=False,
                         ampsum_min=None, ampsum_max=None,
                         discard_ampsum_min=False, discard_ampsum_max=False,
                         powsum_min=None, powsum_max=None,
                         discard_powsum_min=False, discard_powsum_max=False):
        """
        Все 5 фильтров из FTViewer в одном методе.

        Структура ft_cells (колонки):
          [:, 1] — частота (Гц)
          [:, 2] — индекс вокселя
          [:, 4] — мощность
          [:, 5] — качество сигнала
          [:, 6] — амплитуда
        """
        cells = self.ft_cells.copy()

        # Если данных изначально нет, сразу возвращаем пустой массив
        if len(cells) == 0:
            return cells

        if numin is None:
            numin = 0.0
        if numax is None:
            numax = float(cells[:, 1].max())
        if quality is None:
            quality = 0.0

        # ── 1. Notch: вырезаем гармоники сетевой помехи ─────────────────
        if powerline and powerline > 0:
            numax_all = float(cells[:, 1].max())
            harmonics = powerline * np.arange(1, int(numax_all / powerline) + 1)
            nw2 = 0.25
            masks = [
                np.logical_and(cells[:, 1] > f - nw2, cells[:, 1] < f + nw2)
                for f in harmonics
            ]
            if masks:
                bad = np.where(np.any(np.array(masks), axis=0))[0]
                cells = np.delete(cells, bad, axis=0)

        # ── 2. Полоса частот + минимальное качество ──────────────────────
        if len(cells) > 0:
            idx_freq = np.logical_and(cells[:, 1] >= numin, cells[:, 1] <= numax)
            idx_qual = cells[:, 5] >= quality
            cells = cells[np.logical_and(idx_freq, idx_qual)]

        if len(cells) == 0:
            return cells

        # Делаем независимые копии: амплитудная и мощностная ветки
        cellsa = cells.copy()
        cellsp = cells.copy()

        # ── 3. Порог амплитуд ────────────────────────────────────────────
        if ampmin and ampmin > 0:
            ind = np.nonzero(cellsa[:, 6] < ampmin)[0]
            if discard_amp_min:
                cellsa = np.delete(cellsa, ind, axis=0)
            else:
                cellsa[ind, 6] = ampmin

        if ampmax and ampmax > 0:
            ind = np.nonzero(cellsa[:, 6] > ampmax)[0]
            if discard_amp_max:
                cellsa = np.delete(cellsa, ind, axis=0)
            else:
                cellsa[ind, 6] = ampmax

        # ── 4. Порог мощностей ───────────────────────────────────────────
        if powmin and powmin > 0:
            ind = np.nonzero(cellsp[:, 4] < powmin)[0]
            if discard_pow_min:
                cellsp = np.delete(cellsp, ind, axis=0)
            else:
                cellsp[ind, 4] = powmin

        if powmax and powmax > 0:
            ind = np.nonzero(cellsp[:, 4] > powmax)[0]
            if discard_pow_max:
                cellsp = np.delete(cellsp, ind, axis=0)
            else:
                cellsp[ind, 4] = powmax

        if len(cellsa) == 0 or len(cellsp) == 0:
            return np.empty((0, cells.shape[1]))

        # ── 5. Суммы по вокселям ─────────────────────────────────────────
        max_idx_a = int(cellsa[:, 2].max()) + 1
        max_idx_p = int(cellsp[:, 2].max()) + 1
        amps2 = np.zeros(max_idx_a)
        pows2 = np.zeros(max_idx_p)
        np.add.at(amps2, cellsa[:, 2].astype(int), cellsa[:, 6] ** 2)
        np.add.at(pows2, cellsp[:, 2].astype(int), cellsp[:, 4])

        uniqa = np.unique(cellsa[:, 2].astype(int))
        uniqp = np.unique(cellsp[:, 2].astype(int))
        ampsums = amps2[uniqa]
        powsums = pows2[uniqp]

        if ampsum_min and ampsum_min > 0:
            bad_voxels = uniqa[ampsums < ampsum_min]
            if discard_ampsum_min:
                cellsa = cellsa[~np.isin(cellsa[:, 2].astype(int), bad_voxels)]
            else:
                ampsums[ampsums < ampsum_min] = ampsum_min

        if ampsum_max and ampsum_max > 0:
            bad_voxels = uniqa[ampsums > ampsum_max]
            if discard_ampsum_max:
                cellsa = cellsa[~np.isin(cellsa[:, 2].astype(int), bad_voxels)]
            else:
                ampsums[ampsums > ampsum_max] = ampsum_max

        if powsum_min and powsum_min > 0:
            bad_voxels = uniqp[powsums < powsum_min]
            if discard_powsum_min:
                cellsp = cellsp[~np.isin(cellsp[:, 2].astype(int), bad_voxels)]
            else:
                powsums[powsums < powsum_min] = powsum_min

        if powsum_max and powsum_max > 0:
            bad_voxels = uniqp[powsums > powsum_max]
            if discard_powsum_max:
                cellsp = cellsp[~np.isin(cellsp[:, 2].astype(int), bad_voxels)]
            else:
                powsums[powsums > powsum_max] = powsum_max

        # Оставляем только воксели, прошедшие обе ветки фильтрации
        voxels_a = set(cellsa[:, 2].astype(int))
        voxels_p = set(cellsp[:, 2].astype(int))
        common = voxels_a & voxels_p

        return cellsp[np.isin(cellsp[:, 2].astype(int), list(common))]

    def update_power_grid(self, fmin, fmax,
                          powerline=0.0, quality=0.0,
                          ampmin=0.0, ampmax=0.0,
                          discard_amp_min=False, discard_amp_max=False,
                          powmin=0.0, powmax=0.0,
                          discard_pow_min=False, discard_pow_max=False,
                          ampsum_min=0.0, ampsum_max=0.0,
                          discard_ampsum_min=False, discard_ampsum_max=False,
                          powsum_min=0.0, powsum_max=0.0,
                          discard_powsum_min=False, discard_powsum_max=False,
                          view_mode='power'):  # Выбор ветки для отрисовки: 'power', 'amplitude' или 'frequency'

        shape = (len(self.ft_x), len(self.ft_y), len(self.ft_z))
        n_total = shape[0] * shape[1] * shape[2]

        # Сбрасываем сетку перед новой фильтрацией
        self.ft_grid.point_data["Power"] = np.zeros(n_total)
        self.voxels_mesh = None
        self.v_max = 0.0

        if self.ft_cells is None or len(self.ft_cells) == 0:
            return

        cells = self.ft_cells.copy()

        # ── 1. Notch-фильтр: вырезаем гармоники сетевой помехи ──
        if powerline and powerline > 0:
            numax_all = float(cells[:, 1].max())
            harmonics = powerline * np.arange(1, int(numax_all / powerline) + 1)
            nw2 = 0.25
            masks = [np.logical_and(cells[:, 1] > f - nw2, cells[:, 1] < f + nw2) for f in harmonics]
            if masks:
                bad = np.where(np.any(np.array(masks), axis=0))[0]
                cells = np.delete(cells, bad, axis=0)

        if len(cells) == 0: return

        # ── 2. Полоса частот + минимальное качество ──
        idx_freq = np.logical_and(cells[:, 1] >= fmin, cells[:, 1] <= fmax)
        idx_qual = cells[:, 5] >= quality
        cells = cells[np.logical_and(idx_freq, idx_qual)]

        if len(cells) == 0: return

        # ── 3. Разделение на независимые ветки (Амплитуды и Мощности) ──
        cellsa = cells.copy()
        cellsp = cells.copy()

        # ── 4. Порог сырых амплитуд ──
        if ampmin > 0:
            ind = np.nonzero(cellsa[:, 6] < ampmin)[0]
            if discard_amp_min:
                cellsa = np.delete(cellsa, ind, axis=0)
            else:
                cellsa[ind, 6] = ampmin  # Клиппинг теперь работает!

        if ampmax > 0:
            ind = np.nonzero(cellsa[:, 6] > ampmax)[0]
            if discard_amp_max:
                cellsa = np.delete(cellsa, ind, axis=0)
            else:
                cellsa[ind, 6] = ampmax

        # ── 4. Порог сырых мощностей ──
        if powmin > 0:
            ind = np.nonzero(cellsp[:, 4] < powmin)[0]
            if discard_pow_min:
                cellsp = np.delete(cellsp, ind, axis=0)
            else:
                cellsp[ind, 4] = powmin

        if powmax > 0:
            ind = np.nonzero(cellsp[:, 4] > powmax)[0]
            if discard_pow_max:
                cellsp = np.delete(cellsp, ind, axis=0)
            else:
                cellsp[ind, 4] = powmax

        # ── 5. Агрегация (Суммирование в вокселях) ──
        max_idx_a = int(cellsa[:, 2].max()) + 1 if len(cellsa) > 0 else 0
        max_idx_p = int(cellsp[:, 2].max()) + 1 if len(cellsp) > 0 else 0

        ampsums = np.zeros(max_idx_a)
        powsums = np.zeros(max_idx_p)

        if len(cellsa) > 0:
            np.add.at(ampsums, cellsa[:, 2].astype(int), cellsa[:, 6] ** 2)
        if len(cellsp) > 0:
            np.add.at(powsums, cellsp[:, 2].astype(int), cellsp[:, 4])

        # ── 5а. Доминирующая частота на воксель — режим 'frequency' ──
        # Если в воксель попадает несколько частот, берём частоту компоненты
        # с максимальной мощностью (а не средневзвешенное значение).
        freq_dominant_full = np.zeros(max_idx_p)
        if len(cellsp) > 0:
            voxel_ids = cellsp[:, 2].astype(int)
            freqs = cellsp[:, 1]
            powers = cellsp[:, 4]
            # Сортируем сначала по вокселю, затем по мощности (по возрастанию) —
            # тогда для каждого вокселя последняя запись в группе имеет максимальную мощность.
            order = np.lexsort((powers, voxel_ids))
            sorted_voxel = voxel_ids[order]
            # Индекс последнего вхождения каждого вокселя в отсортированном массиве
            _, first_idx_rev = np.unique(sorted_voxel[::-1], return_index=True)
            last_idx = len(sorted_voxel) - 1 - first_idx_rev
            best_rows = order[last_idx]
            freq_dominant_full[voxel_ids[best_rows]] = freqs[best_rows]

        # Извлекаем только активные воксели и их суммы
        uniqa = np.unique(cellsa[:, 2].astype(int)) if len(cellsa) > 0 else np.array([], dtype=int)
        uniqp = np.unique(cellsp[:, 2].astype(int)) if len(cellsp) > 0 else np.array([], dtype=int)

        amps_vals = ampsums[uniqa]
        pows_vals = powsums[uniqp]

        # ── 6. Порог СУММ вокселей ──
        # Теперь изменения сохраняются, так как мы будем использовать amps_vals и pows_vals напрямую
        if ampsum_min > 0 and len(amps_vals) > 0:
            mask = amps_vals < ampsum_min
            if discard_ampsum_min:
                amps_vals = amps_vals[~mask]
                uniqa = uniqa[~mask]
            else:
                amps_vals[mask] = ampsum_min  # ОШИБКА 1 ИСПРАВЛЕНА

        if ampsum_max > 0 and len(amps_vals) > 0:
            mask = amps_vals > ampsum_max
            if discard_ampsum_max:
                amps_vals = amps_vals[~mask]
                uniqa = uniqa[~mask]
            else:
                amps_vals[mask] = ampsum_max

        if powsum_min > 0 and len(pows_vals) > 0:
            mask = pows_vals < powsum_min
            if discard_powsum_min:
                pows_vals = pows_vals[~mask]
                uniqp = uniqp[~mask]
            else:
                pows_vals[mask] = powsum_min

        if powsum_max > 0 and len(pows_vals) > 0:
            mask = pows_vals > powsum_max
            if discard_powsum_max:
                pows_vals = pows_vals[~mask]
                uniqp = uniqp[~mask]
            else:
                pows_vals[mask] = powsum_max

        # ── 7. Запись результата в сетку (Выбор ветки) ──
        if view_mode == 'amplitude':
            target_indices = uniqa - 1
            target_vals = amps_vals
        elif view_mode == 'frequency':
            # Воксели те же, что и в ветке мощности (после порогов/отбросов по сумме мощности),
            # но значение — доминирующая (наиболее мощная) частота, а не сумма мощности.
            target_indices = uniqp - 1
            target_vals = freq_dominant_full[uniqp]
        else:
            target_indices = uniqp - 1
            target_vals = pows_vals

        # Защита от выхода индексов за пределы 3D сетки
        valid_mask = (target_indices >= 0) & (target_indices < n_total)
        target_indices = target_indices[valid_mask]
        target_vals = target_vals[valid_mask]

        if len(target_indices) == 0:
            return

        # Напрямую записываем вычисленные и обрезанные суммы
        self.ft_grid.point_data["Power"][target_indices] = target_vals
        self.v_max = float(np.max(target_vals))

        # ── 8. Сборка 3D Вокселей для PyVista ──
        ix, iy, iz = np.unravel_index(target_indices, shape, order='F')
        points = np.c_[self.ft_x[ix], self.ft_y[iy], self.ft_z[iz]]
        cloud = pv.PolyData(points)
        cloud["Power"] = target_vals

        dx = abs(np.median(np.diff(self.ft_x))) if len(self.ft_x) > 1 else 5.0
        dy = abs(np.median(np.diff(self.ft_y))) if len(self.ft_y) > 1 else 5.0
        dz = abs(np.median(np.diff(self.ft_z))) if len(self.ft_z) > 1 else 5.0

        self.voxels_mesh = cloud.glyph(
            geom=pv.Cube(x_length=dx, y_length=dy, z_length=dz),
            scale=False, orient=False
        )