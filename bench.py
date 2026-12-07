# D9: where does the time go, per frame, on the cpu
# one frame of the pipeline as decided: coarse 0.4 mm grid -> sliding svd -> detect -> fine patch
# one y plane only (the real thing is 25), budget is 4.5 ms per frame

import time

from algo import *


def timed(fn, repeats=3):
    # best of a few runs, not the mean: other programs running can only make it slower
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - start)
    return best, out


# setup, not timed
k, n = 100, 64
pts, gx, gy, gz = build_grid([12])
coarse = pts.reshape(len(gz), 1, len(gx), 3)[::2, :, ::2].reshape(-1, 3)  # every 2nd pixel in z and x
r0 = h5py.File("reference_y0_acq0.h5", "r")
images = r0["compound_image"][()][:, :, ::2, ::2]  # mach's coarse images stand in for the 64 frames of history
x, y, z = r0["grid/x"][0, 0], r0["grid/y"][0, :, 0], r0["grid/z"][:, 0, 0]
mag = np.abs(sliding_svd(images)).astype(np.float32)
coarse_params = dict(sigma=0.5, min_distance=1, window=3, min_peaks=250)

rows = []

t, _ = timed(lambda: preprocess(iq_raw, cfg), repeats=2)
rows.append(("preprocess", t / n_frames, "whole acquisition / 240"))

t, t_tx = timed(lambda: tx_arrivals(coarse), repeats=1)
rows.append(("tx_arrivals (once, not per frame)", t, f"{len(coarse)} points"))

t, _ = timed(lambda: beamform_frame(iq[k], coarse, t_tx), repeats=1)
rows.append(("beamform_frame", t, f"{len(coarse)} points x {n_rows * n_el} channels x {n_ang} angles"))

t, W = timed(lambda: svd_weights(images[k - n + 1:k + 1], n=n, min_hist=n))
rows.append(("svd_weights", t, f"{n} frames x {len(coarse)} pixels"))

t, _ = timed(lambda: apply_weights(images[k - n + 1:k + 1], W, n - 1))
rows.append(("apply_weights, images", t, f"{n} frames x {len(coarse)} pixels"))

t, dets = timed(lambda: detect(mag, x[::2], y, z[::2], **coarse_params))
rows.append(("detect", t / n_frames, "all frames / 240"))

t, ch = timed(lambda: apply_weights(iq[k - n + 1:k + 1], W, n - 1))
rows.append(("apply_weights, channels", t, f"{n} frames x {iq[0].size} samples"))

n_dets = np.mean([len(d) for d in dets[40:]])
p = dets[k][0] if len(dets[k]) else np.array([0.0, 0.0, 25.0])
t, _ = timed(lambda: refine_patch(ch, p, x, z))
rows.append(("refine_patch, one detection", t, f"81 points, ~{n_dets:.1f} detections per frame in this plane"))

print(f"{'stage':36s} {'ms':>10s}   size")
for name, seconds, size in rows:
    print(f"{name:36s} {seconds * 1e3:10.2f}   {size}")
