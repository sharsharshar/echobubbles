# D10: what the gpu code shares: constants and geometry as float32 (algo.py's are float64)

import cupy as cp

from algo import *

# python floats on purpose: numpy float64 scalars would promote every float32 array they touch to float64
C, FS, F0, T0, F_NUMBER = float(c), float(fs), float(f0), float(t0), float(cfg["f_number"])

rx = cp.asarray(el_pos.reshape(-1, 3), dtype=cp.float32)             # (N, 3)
delays = cp.asarray(tx_el_delays.reshape(n_ang, -1), dtype=cp.float32)  # (A, N)


def tx_arrivals_gpu(pts, chunk=4096):
    # (P, 3) -> (A, P), once per grid
    out = cp.empty((n_ang, len(pts)), dtype=cp.float32)
    for i in range(0, len(pts), chunk):
        dist = cp.sqrt(((pts[i:i + chunk, None, :] - rx[None]) ** 2).sum(axis=-1)) / C
        out[:, i:i + chunk] = (delays[:, None, :] + dist[None]).min(axis=2)
    return out
