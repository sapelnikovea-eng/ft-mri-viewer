import h5py
import numpy as np

with h5py.File(r'D:\Megmrian_part_1\FT_sub0006_eeg_001.mat', 'r') as f:
    print("=== КЛЮЧИ ФАЙЛА ===")
    print(list(f.keys()))

    print("\n=== x_precise ===")
    x = f['x_precise'][()].flatten()
    print(f"shape raw: {f['x_precise'][()].shape}, min={x.min():.4f}, max={x.max():.4f}")

    print("\n=== rt ===")
    rt_raw = f['rt'][()]
    print(f"shape raw: {rt_raw.shape}")
    print("значения:\n", rt_raw)

    print("\n=== tr ===")
    tr_raw = f['tr'][()]
    print(f"shape raw: {tr_raw.shape}, values: {tr_raw.flatten()}")

    print("\n=== grad.pnt (первые 3 датчика) ===")
    pnt = f['grad']['pnt'][()]
    print(f"shape raw: {pnt.shape}")
    print("первые 3:\n", pnt[:, :3] if pnt.shape[0] == 3 else pnt[:3, :])

    print("\n=== ft_cells_q (первые 5 строк) ===")
    cells = f['ft_cells_q'][()]
    ft = cells.T if cells.shape[0] < cells.shape[1] else cells
    print(f"shape после транспонирования: {ft.shape}")
    print(ft[:5, :])