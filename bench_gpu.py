# D10/D11: cupy and triton vs numpy, same stages and sizes as bench.py (one y plane, coarse 0.4 mm grid)
# every gpu result is checked against the cpu one before it's timed

import time

from gpu import *
from kernels import apply_weights_triton, das_triton


def timed(fn, repeats=5, gpu=True):
    # gpu calls return before the work is done, so wait for the gpu before stopping the clock
    # first call is thrown away: it includes compiling cupy's kernels
    if gpu:
        fn()
    best = np.inf
    for _ in range(repeats):
        if gpu:
            cp.cuda.Device().synchronize()
        start = time.perf_counter()
        out = fn()
        if gpu:
            cp.cuda.Device().synchronize()
        best = min(best, time.perf_counter() - start)
    return best, out


def close(a, b):
    # largest difference relative to the typical size of the values
    a, b = cp.asnumpy(a), np.asarray(b)
    return f"max diff {np.abs(a - b).max() / np.abs(b).mean():.1e}"


k, n = 100, 64
pts, gx, gy, gz = build_grid([12])
coarse = pts.reshape(len(gz), 1, len(gx), 3)[::2, :, ::2].reshape(-1, 3)
images = h5py.File("reference_y0_acq0.h5", "r")["compound_image"][()][:, :, ::2, ::2][k - n + 1:k + 1]
window = iq[k - n + 1:k + 1]
patch = coarse[5000] + np.stack(np.meshgrid(np.arange(-4, 5) * 2e-4, [0.0], np.arange(-4, 5) * 2e-4), -1).reshape(-1, 3)

rows = []

# cpu side
t_c_tx, t_tx = timed(lambda: tx_arrivals(coarse), 1, gpu=False)
t_c_das, img = timed(lambda: beamform_frame(iq[k], coarse, t_tx), 1, gpu=False)
t_c_w, W = timed(lambda: svd_weights(images, n=n, min_hist=n), 3, gpu=False)
t_c_ai, filt_img = timed(lambda: apply_weights(images, W, n - 1), 3, gpu=False)
t_c_ac, filt_ch = timed(lambda: apply_weights(window, W, n - 1), 3, gpu=False)
t_c_p, patch_img = timed(lambda: das_points(filt_ch.astype(np.complex64), patch), 3, gpu=False)

# move to the gpu
t_up, frame_g = timed(lambda: cp.asarray(iq[k]))
coarse_g, patch_g = cp.asarray(coarse, dtype=cp.float32), cp.asarray(patch, dtype=cp.float32)
images_g, window_g = cp.asarray(images), cp.asarray(window)
rows.append(("copy one frame of channels to gpu", None, t_up, f"{iq[k].nbytes / 1e6:.1f} MB"))

t, t_tx_g = timed(lambda: tx_arrivals_gpu(coarse_g))
rows.append(("tx_arrivals (once per grid)", t_c_tx, t, close(t_tx_g, t_tx)))

t, out = timed(lambda: beamform_loop(frame_g, coarse_g, t_tx_g), 1)
rows.append(("beamform, np -> cp only", t_c_das, t, close(out, img)))

t, out = timed(lambda: das_gpu(frame_g, coarse_g, t_tx_g))
rows.append(("beamform, cupy vectorized", t_c_das, t, close(out, img)))

t, out = timed(lambda: das_triton(frame_g, coarse_g, t_tx_g, fast=False))
rows.append(("beamform, triton simple", t_c_das, t, close(out, img)))

t, out = timed(lambda: das_triton(frame_g, coarse_g, t_tx_g))
rows.append(("beamform, triton fast", t_c_das, t, close(out, img)))
t_das = t

t, w_g = timed(lambda: svd_weights_gpu(images_g))
rows.append(("svd_weights", t_c_w, t, close(w_g, W[n - 1])))

t, out = timed(lambda: apply_weights_gpu(images_g, w_g))
rows.append(("apply_weights, images", t_c_ai, t, close(out, filt_img)))

t, filt_g = timed(lambda: apply_weights_gpu(window_g, w_g))
rows.append(("apply_weights, channels", t_c_ac, t, close(filt_g, filt_ch)))

t, out = timed(lambda: apply_weights_triton(window_g, w_g))
rows.append(("apply_weights, channels, triton", t_c_ac, t, close(out, filt_ch)))

t, out = timed(lambda: das_gpu(filt_g, patch_g))
rows.append(("fine patch, 81 points", t_c_p, t, close(out, patch_img)))

print(f"{'stage':36s} {'cpu ms':>9s} {'gpu ms':>9s} {'speedup':>8s}   check vs cpu")
for name, cpu, gpu_t, note in rows:
    cpu_s = f"{cpu * 1e3:9.2f}" if cpu else f"{'':9s}"
    speed = f"{cpu / gpu_t:7.0f}x" if cpu else f"{'':8s}"
    print(f"{name:36s} {cpu_s} {gpu_t * 1e3:9.2f} {speed}   {note}")

reads = len(coarse) * n_rows * n_el * n_ang
print(f"\nbeamform, one plane: {t_das / reads * 1e12:.0f} ps per read (cpu was {t_c_das / reads * 1e9:.0f} ns). budget for 25 planes in 4.5 ms: {4.5e-3 / (25 * reads) * 1e12:.1f} ps")

# the real size: all 25 planes. bigger grids keep the gpu busier, so time per read drops
all_pts, *_ = build_grid()
for name, grid_pts, block in [("coarse 0.4 mm", all_pts.reshape(len(gz), -1, len(gx), 3)[::2, :, ::2].reshape(-1, 3), 256), ("full 0.2 mm (their grid)", all_pts, 128)]:
    g = cp.asarray(grid_pts, dtype=cp.float32)
    tx = tx_arrivals_gpu(g)
    t, _ = timed(lambda: das_triton(frame_g, g, tx, block=block))
    print(f"beamform, 25 planes, {name}: {len(g)} points, {t * 1e3:.1f} ms = {1 / t:.0f} fps (need {cfg['frame_rate_hz']:.0f}), {t / (len(g) * n_rows * n_el * n_ang) * 1e12:.1f} ps per read")
print(f"gpu memory in use: {cp.get_default_memory_pool().used_bytes() / 1e6:.0f} MB, pool holds {cp.get_default_memory_pool().total_bytes() / 1e6:.0f} MB")
