# D10: cupy versions of the expensive stages. algo.py stays the cpu reference these are checked against
# float32 / complex64 on the gpu (algo.py's geometry is float64)

import cupy as cp

from algo import *

# python floats on purpose: numpy float64 scalars would promote every float32 array they touch to float64
C, FS, F0, T0, F_NUMBER = float(c), float(fs), float(f0), float(t0), float(cfg["f_number"])

rx = cp.asarray(el_pos.reshape(-1, 3), dtype=cp.float32)             # (N, 3)
delays = cp.asarray(tx_el_delays.reshape(n_ang, -1), dtype=cp.float32)  # (A, N)
a_i = cp.arange(n_ang)[:, None, None]
n_i = cp.arange(len(rx))[None, None, :]


def tukey_gpu(r, alpha=0.5):
    taper = 0.5 * (1 + cp.cos(cp.pi * (r - (1 - alpha)) / alpha))
    return cp.where(r <= 1 - alpha, cp.float32(1), cp.where(r <= 1, taper, cp.float32(0)))


def das_loop(ch, rx_pos, t_tx, pts):
    # algo.das with np -> cp and nothing else changed
    # still a python loop over channels, each pass is ~25 small gpu calls on (P,) arrays
    out = cp.zeros(len(pts), dtype=cp.complex64)
    for n in range(len(rx_pos)):
        d = pts - rx_pos[n]
        tau = t_tx + cp.linalg.norm(d, axis=1) / C
        idx = (tau - T0) * FS
        i0 = cp.floor(idx).astype(int)
        w = idx - i0
        ok = (i0 >= 0) & (i0 < n_s - 1)
        i0 = cp.clip(i0, 0, n_s - 2)
        s = (1 - w) * ch[n, i0] + w * ch[n, i0 + 1]
        r = cp.hypot(d[:, 0], d[:, 1]) / (pts[:, 2] / (2 * F_NUMBER))
        out += cp.where(ok, tukey_gpu(r) * s * cp.exp(2j * cp.pi * F0 * tau), 0)
    return out


def beamform_loop(iq_frame, pts, t_tx):
    # (A, R, E, S), (P, 3), (A, P) -> (P,)
    out = cp.zeros(len(pts), dtype=cp.complex64)
    for a in range(n_ang):
        out += das_loop(iq_frame[a].reshape(-1, n_s), rx, t_tx[a], pts)
    return out


def das_gpu(iq_frame, pts, t_tx=None, chunk=2048):
    # (A, R, E, S) complex64, (P, 3) float32, (A, P) float32 or None -> (P,) complex64
    # same sum, but every (angle, point, channel) in one go instead of a python loop over channels
    # chunked over points to bound memory: each temporary is A x chunk x N values (~70 MB at 2048)
    # t_tx None works it out here, fine for a few points (refinement patches)
    ch = iq_frame.reshape(n_ang, -1, n_s)
    out = cp.empty(len(pts), dtype=cp.complex64)
    for i in range(0, len(pts), chunk):
        p = pts[i:i + chunk]
        d = p[:, None, :] - rx[None]                 # (P, N, 3)
        dist = cp.sqrt((d * d).sum(axis=-1)) / C     # (P, N) seconds
        tx = t_tx[:, i:i + chunk] if t_tx is not None else (delays[:, None, :] + dist[None]).min(axis=2)
        tau = tx[:, :, None] + dist[None]            # (A, P, N)
        idx = (tau - T0) * FS
        i0 = cp.floor(idx)
        w = idx - i0
        i0 = i0.astype(cp.int32)
        ok = (i0 >= 0) & (i0 < n_s - 1)
        i0 = cp.clip(i0, 0, n_s - 2)
        s = (1 - w) * ch[a_i, n_i, i0] + w * ch[a_i, n_i, i0 + 1]
        apod = tukey_gpu(cp.hypot(d[..., 0], d[..., 1]) / (p[:, 2:3] / (2 * F_NUMBER)))  # (P, N)
        out[i:i + chunk] = (cp.where(ok, s * cp.exp(2j * cp.pi * F0 * tau), 0) * apod).sum(axis=(0, 2))
    return out


def tx_arrivals_gpu(pts, chunk=4096):
    # (P, 3) -> (A, P), once per grid
    out = cp.empty((n_ang, len(pts)), dtype=cp.float32)
    for i in range(0, len(pts), chunk):
        dist = cp.sqrt(((pts[i:i + chunk, None, :] - rx[None]) ** 2).sum(axis=-1)) / C
        out[:, i:i + chunk] = (delays[:, None, :] + dist[None]).min(axis=2)
    return out


def svd_weights_gpu(window, c=13):
    # (n, ...) -> (n,) weights for the newest frame of the window, same maths as algo.svd_weights
    # complex128 for the decomposition, like theirs (complex64 gram matrices have near-degenerate eigenvalues)
    M = window.reshape(len(window), -1).astype(cp.complex128)
    ev, u = cp.linalg.eigh(M @ M.conj().T)
    keep = u[:, cp.argsort(ev)[::-1][c:]]
    return keep[-1] @ keep.conj().T


def apply_weights_gpu(window, w):
    # (n, ...), (n,) -> (...), the filtered newest frame
    return cp.tensordot(w.astype(cp.complex64), window, axes=1)
