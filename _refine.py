# scratch: detect on a coarse grid, then refine each detection's position from the filtered channel data
import sys
import time
from glob import glob

import h5py
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from ultratrace_ulm.tracking import kalman_tracking_3d

src = open("algo.py").read().split("# checks")[0]
exec(src)
fr = cfg["frame_rate_hz"]
startup = 24

# das_points agrees with the grid beamformer
pts, *_ = build_grid([12])
sel = pts[::997]
print("das_points matches beamform_frame:", np.allclose(das_points(iq[100], sel), beamform_frame(iq[100], sel, tx_arrivals(sel)), rtol=1e-3, atol=1e-2))


def find_tracks(dets):
    dets = [d if k >= startup else d[:0] for k, d in enumerate(dets)]
    return kalman_tracking_3d(dets, max_distance_mm=(0.4,) * 3, max_gap=3, min_track_length=5, max_cost=10)


def fine_patch(ch, p_mm, x, z, half=4, window=5):
    # beamform a small full-resolution patch around the coarse position, centroid around its peak (their method)
    ix, iz = np.argmin(np.abs(x - p_mm[0] * 1e-3)), np.argmin(np.abs(z - p_mm[2] * 1e-3))
    xs, zs = np.arange(max(0, ix - half), min(len(x), ix + half + 1)), np.arange(max(0, iz - half), min(len(z), iz + half + 1))
    Z, Xg = np.meshgrid(z[zs], x[xs], indexing="ij")
    mag = np.abs(das_points(ch, np.stack([Xg.ravel(), np.zeros(Xg.size), Z.ravel()], axis=1))).reshape(Z.shape)
    h = window // 2
    inner = mag[h:-h, h:-h]
    pz, px = np.unravel_index(np.argmax(inner), inner.shape)
    box = mag[pz:pz + window, px:px + window]
    w = box - box.min()
    gz, gx = np.meshgrid(z[zs][pz:pz + window], x[xs][px:px + window], indexing="ij")
    return np.array([(gx * w).sum() / w.sum(), 0.0, (gz * w).sum() / w.sum()]) * 1e3, mag.size


def arch_fit(ch, p_mm):
    # slide the point until its predicted arches line up best with the data = maximize the das sum
    n_eval = [0]

    def cost(q):
        n_eval[0] += 1
        return -np.abs(das_points(ch, np.array([[q[0] * 1e-3, 0.0, q[1] * 1e-3]]))[0])

    start = np.array([p_mm[0], p_mm[2]])
    res = minimize(cost, start, method="Nelder-Mead",
                   options=dict(initial_simplex=start + np.array([[0, 0], [0.15, 0], [0, 0.15]]), xatol=0.005, fatol=np.inf, maxfev=150))
    q = res.x if np.linalg.norm(res.x - start) < 0.6 else start
    return np.array([q[0], 0.0, q[1]]), n_eval[0]


s = 2
params = dict(sigma=1 / s, min_distance=1, window=3, min_peaks=250)
methods = ["coarse centroid", "fine patch", "arch fit", "full grid"]
tracks_out = []  # per track: frames, {method: (L, 3)}
n_patch = n_fit = n_pts = 0
t_start = time.time()
for acq in [int(a) for a in sys.argv[1:]] or [0, 40, 80]:
    iq_a = iq if acq == 0 else preprocess(f[f"acquisitions/{acq}/iq_frames"][()], cfg)
    assert np.array_equal(f[f"acquisitions/{acq}/tx_delays"][()], tx_delays)
    r = h5py.File(f"reference_y0_acq{acq}.h5", "r")
    X = r["compound_image"][()]
    x, y, z = r["grid/x"][0, 0], r["grid/y"][0, :, 0], r["grid/z"][:, 0, 0]
    Xc = X[:, :, ::s, ::s]
    W = svd_weights(Xc)
    mag_c = np.abs(np.stack([apply_weights(Xc, W, k) for k in range(len(Xc))])).astype(np.float32)
    tracks = find_tracks(detect(mag_c, x[::s], y, z[::s], **params))
    full = detect(np.abs(sliding_svd(X)).astype(np.float32), x, y, z)

    by_frame = {}
    for ti, t in enumerate(tracks):
        for pi, k in enumerate(t["frames"].astype(int)):
            by_frame.setdefault(k, []).append((ti, pi))
    pos = [{m: np.full((t["length"], 3), np.nan) for m in methods} for t in tracks]
    for k, items in sorted(by_frame.items()):
        ch = apply_weights(iq_a, W, k).astype(np.complex64)  # filtered channels for this frame (A, R, E, S)
        tree = cKDTree(full[k][:, [0, 2]]) if len(full[k]) else None
        for ti, pi in items:
            p = tracks[ti]["positions"][pi]
            pos[ti]["coarse centroid"][pi] = p
            pos[ti]["fine patch"][pi], n1 = fine_patch(ch, p, x, z)
            pos[ti]["arch fit"][pi], n2 = arch_fit(ch, p)
            n_patch, n_fit, n_pts = n_patch + n1, n_fit + n2, n_pts + 1
            if tree is not None:
                dist, j = tree.query(p[[0, 2]])
                if dist < 0.4:
                    pos[ti]["full grid"][pi] = full[k][j]
    tracks_out += [(t["frames"].astype(int), pos[ti]) for ti, t in enumerate(tracks)]
    print(f"acq {acq}: {len(tracks)} tracks, {sum(t['length'] for t in tracks)} points ({time.time() - t_start:.0f}s)", flush=True)

print(f"\n{n_pts} track points. das points per detection: fine patch {n_patch / n_pts:.0f}, arch fit {n_fit / n_pts:.0f}")
cat = lambda m: np.concatenate([p[m] for _, p in tracks_out])
has_full = np.isfinite(cat("full grid")[:, 0])
print(f"points with a full-grid detection within 0.4 mm: {has_full.mean():.0%}")
print("\ndistance to the full-grid chain's position (um)      median    90th pct")
for m in methods[:3]:
    dd = np.linalg.norm((cat(m) - cat("full grid"))[has_full][:, [0, 2]], axis=1) * 1e3
    print(f"  {m:18s}                                 {np.median(dd):6.0f}     {np.percentile(dd, 90):6.0f}")
dd = np.linalg.norm((cat("arch fit") - cat("fine patch"))[:, [0, 2]], axis=1) * 1e3
print(f"  arch fit vs fine patch                             {np.median(dd):6.0f}     {np.percentile(dd, 90):6.0f}")


def jitter(m, need):
    # wobble around a smooth path: second difference along the track over 3 consecutive frames, / sqrt(6)
    out = []
    for frames, p in tracks_out:
        ok = np.all([np.isfinite(p[q][:, 0]) for q in need], axis=0)
        for i in range(1, len(frames) - 1):
            if frames[i + 1] - frames[i] == 1 and frames[i] - frames[i - 1] == 1 and ok[i - 1:i + 2].all():
                out.append(p[m][i - 1] - 2 * p[m][i] + p[m][i + 1])
    out = np.array(out)[:, [0, 2]] * 1e3
    return np.sqrt((out ** 2).mean(axis=0) / 6), len(out)


print("\njitter along tracks (um)          x      z     triples")
for need, label in [(methods[:3], "all track points"), (methods, "points that also have a full-grid detection")]:
    print(f"  {label}")
    for m in need:
        (jx, jz), n = jitter(m, need)
        print(f"    {m:18s}         {jx:6.0f} {jz:6.0f}     {n}")
