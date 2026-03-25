import h5py
import numpy as np
import pyvista as pv

class Sensors:
    def __init__(self):
        self.sensors_mesh = None
        self.nchannels = None

    def load_data(self, file_path):
        """
        offset: np.array([dx, dy, dz]) в мм — то же смещение что применяется к вокселям ФТ.
        Датчики трансформируются rt·P+tr (CTF→МРТ)
        """
        try:
            with h5py.File(file_path, 'r') as f:
                if 'grad' not in f or 'pnt' not in f['grad']:
                    print("[Sensors] grad.pnt не найден")
                    return False

                # 1. Считываем реальное количество каналов
                if 'nchannels' in f['grad']:
                    # HDF5 из MATLAB часто отдает числа как массив [[N]], поэтому flatten()[0]
                    nchan_data = f['grad']['nchannels'][()]
                    self.nchannels = int(np.array(nchan_data).flatten()[0])
                else:
                    # Фоллбэк на случай старых файлов, где этого поля вдруг нет
                    self.nchannels = 275
                    print("[Sensors] grad.nchannels не найден, используем 275 по умолчанию")

                rt = f['rt'][()].T if 'rt' in f else None
                tr = f['tr'][()].flatten() if 'tr' in f else None

                pnt = f['grad']['pnt'][()]

                # 2. Используем self.nchannels вместо жесткого лимита 275
                pnts = pnt[:self.nchannels, :] if pnt.shape[1] == 3 else pnt.T[:self.nchannels, :]

                if rt is not None and tr is not None:
                    pnts = (rt @ pnts.T).T + tr

                pnts_mm = pnts * 1000

                self.sensors_mesh = pv.PolyData(pnts_mm)

                print(f"[Sensors] загружено {len(pnts_mm)} датчиков (заявлено: {self.nchannels})")
                print(f"[Sensors] X: {pnts_mm[:, 0].min():.1f}..{pnts_mm[:, 0].max():.1f} мм  "
                      f"Y: {pnts_mm[:, 1].min():.1f}..{pnts_mm[:, 1].max():.1f} мм  "
                      f"Z: {pnts_mm[:, 2].min():.1f}..{pnts_mm[:, 2].max():.1f} мм")
                return True

        except Exception as e:
            print(f"Ошибка загрузки датчиков: {e}")
            return False
    # ------------------------------------------------------------------
    # Проекция датчиков на плоскость среза
    # (перенесено из Viewer._draw_sagittal / _draw_coronal / _draw_axial
    # в Main.py)
    #
    # В каждом 2D-виде датчики "прижимаются" к плоскости среза:
    # все точки сдвигаются по нужной оси так, чтобы лежать в одной
    # плоскости с МРТ-срезом. Это геометрическая операция над данными
    # датчиков, поэтому она живёт здесь, а не во Viewer.
    # ------------------------------------------------------------------

    def project_to_plane(self, axis, coord):
        """
        Возвращает копию меша датчиков, спроецированную на плоскость среза.

        Параметры
        ---------
        axis : str
            Нормаль к плоскости среза: 'x', 'y' или 'z'.
            'y' → сагиттальная плоскость (XZ),
            'x' → корональная плоскость (YZ),
            'z' → аксиальная плоскость (XY).
        coord : float
            Координата плоскости в мм (cx, cy или cz текущего среза).

        Возвращает
        ----------
        pv.PolyData
            Копия sensors_mesh, в которой все точки по оси `axis`
            установлены в `coord`. Готова к plotter.add_mesh().

        Примечания
        ----------
        Делается именно копия (.copy()), чтобы не испортить исходный
        sensors_mesh для других срезов и 3D-вида.
        Небольшой сдвиг +0.6 мм по оси X в корональном виде сохранён
        намеренно — он гарантирует, что датчики рисуются поверх МРТ,
        а не в той же плоскости (z-fighting).
        """
        if self.sensors_mesh is None:
            return None

        projected = self.sensors_mesh.copy()

        axis_map = {'x': 0, 'y': 1, 'z': 2}
        axis_idx = axis_map[axis]

        projected.points[:, axis_idx] = coord

        # Небольшой сдвиг для корональной плоскости (ось X) —
        # датчики чуть ближе к камере, чтобы не сливаться с МРТ-срезом
        if axis == 'x':
            projected.points[:, axis_idx] += 0.6

        return projected