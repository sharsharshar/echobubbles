# checks for algo.py, run top to bottom (about 10 min) or block by block

from algo import *

# compare against mach's output (reference_slice.h5 from fetch_reference.py, frames 99-101)
# reference has their spatial tgc applied, so magnitudes differ by a smooth map

ref = h5py.File("reference_slice.h5", "r")
ref_img = lambda k, planes: ref["compound_image"][k - ref.attrs["frame_start"]][planes].transpose(1, 0, 2)  # -> (z, y, x)

def corr(a, b):
    # complex and log-magnitude correlation, ignoring pixels with no data
    m = (np.abs(a) > 0) & (np.abs(b) > 0)
    cplx = np.abs(np.vdot(a[m], b[m])) / (np.linalg.norm(a[m]) * np.linalg.norm(b[m]))
    logm = np.corrcoef(np.log(np.abs(a[m])), np.log(np.abs(b[m])))[0, 1]
    return round(float(cplx), 3), round(float(logm), 3)

db = lambda x: 20 * np.log10(np.abs(x) / np.abs(x).max() + 1e-12)

# D3/D4: a few y planes of frame 100 (all 25 takes ~20 min on cpu)
k = 100
planes = [0, 6, 12, 18]
pts, gx_img, gy_img, gz_img = build_grid(planes)
shape = (len(gz_img), len(planes), len(gx_img))
print("grid matches:", all(np.allclose(ref[f"grid/{a}"][:, planes].ravel(), pts[:, i]) for i, a in enumerate("xyz")))

t_tx = tx_arrivals(pts)
vol = beamform_frame(iq[k], pts, t_tx).reshape(shape)
R = ref_img(k, planes)
for i, p in enumerate(planes):
    print(f"plane {p:2d} (y = {gy_img[i] * 1e3:+.2f} mm)  complex, log-mag corr:", corr(vol[:, i], R[:, i]))

# D5: differencing the channels then beamforming vs mach's frame k+1 minus frame k
d = remove_clutter(iq, 1)  # (F - 1, A, R, E, S)
i0 = planes.index(12)
vol_d = beamform_frame(d[k], pts, t_tx).reshape(shape)
R_d = ref_img(k + 1, planes) - R
print("diff, y = 0  complex, log-mag corr:", corr(vol_d[:, i0], R_d[:, i0]))
print("diff survives:", np.abs(vol_d).mean() / np.abs(vol).mean())

ext = [gx_img[0] * 1e3, gx_img[-1] * 1e3, gz_img[-1] * 1e3, gz_img[0] * 1e3]
fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharex=True, sharey=True)
for row, (a, b, name) in enumerate([(vol, R, "frame"), (vol_d, R_d, "diff")]):
    axes[row, 0].imshow(db(a[:, i0]), cmap="gray", vmin=-40, extent=ext)
    axes[row, 0].set_title(f"ours, {name} {k}, y = 0")
    axes[row, 1].imshow(db(b[:, i0]), cmap="gray", vmin=-40, extent=ext)
    axes[row, 1].set_title(f"mach, {name} {k}, y = 0")
    axes[row, 0].set_ylabel("z (mm)")
axes[0, 2].imshow(db(vol[:, 0]), cmap="gray", vmin=-40, extent=ext)
axes[0, 2].set_title(f"ours, frame {k}, y = {gy_img[0] * 1e3:+.1f} mm (edge plane)")
m = (np.abs(vol_d[:, i0]) > 0) & (np.abs(R_d[:, i0]) > 0)
im = axes[1, 2].imshow(np.log10(np.where(m, np.abs(R_d[:, i0]) / np.maximum(np.abs(vol_d[:, i0]), 1e-9), np.nan)), extent=ext)
axes[1, 2].set_title("log10 |mach diff / ours|  (smooth = their tgc)")
plt.colorbar(im, ax=axes[1, 2])
plt.show()

# D6/D7: clutter filters and the detector, scored by tracks against their pipeline
# y = 0 plane of mach's output for every acq fetched (reference_y0_acq*.h5), their tracker on everything
# every frame counts, motion included
# power maps were misleading here: highpass matched svd's at 0.99 and still missed most of its tracks
# their svd with a different cutoff doesn't find all of the reference's track points either, that row is the ceiling
from glob import glob
from scipy.spatial import cKDTree
from ultratrace_ulm.svd import filtered_magnitude
from ultratrace_ulm.tracking import compute_zscore_knee, detect_batch, kalman_tracking_3d

fr = cfg["frame_rate_hz"]
startup = 24  # sliding_svd has no output before this, so nobody gets these frames

def their_detect(mag, x, y, z):
    # their detector: background stats and knee over the whole acquisition (not causal)
    peaks = detect_batch(mag, 2.0, 2, 1.0)
    threshold = compute_zscore_knee(np.concatenate([zs for _, _, zs in peaks]))
    return [localize(mag[k], p[zs >= threshold], x, y, z) for k, (p, _, zs) in enumerate(peaks)]

def find_tracks(dets):
    dets = [d if k >= startup else d[:0] for k, d in enumerate(dets)]
    return kalman_tracking_3d(dets, max_distance_mm=(0.4, 0.4, 0.4), max_gap=3, min_track_length=5, max_cost=10.0)

def near(a, b, r=0.5, dt=3):
    # fraction of a's track points within ~r mm and ~dt frames of one of b's
    if not a or not b:
        return 0.0
    P = lambda T: np.concatenate([np.c_[t["positions"], t["frames"] * (r / dt)] for t in T])
    return float((cKDTree(P(b)).query(P(a))[0] <= 1.5 * r).mean())

speed = lambda t: np.linalg.norm(t["positions"][-1] - t["positions"][0]) / ((t["frames"][-1] - t["frames"][0]) / fr)

filters = {
    "batch svd": lambda X: filtered_magnitude(X, method="adaptive", frame_rate_hz=fr),
    "batch svd, cut 30": lambda X: filtered_magnitude(X, method="fast", n_components=30),
    "lag-1 diff": lambda X: np.abs(np.concatenate([X[:1] * 0, remove_clutter(X, 1)])),
    "highpass 50hz": lambda X: np.abs(highpass(X)),
    "sliding svd": lambda X: np.abs(sliding_svd(X)),
}
runs = [  # first one is the reference
    ("batch svd", their_detect), ("batch svd, cut 30", their_detect), ("lag-1 diff", their_detect),
    ("highpass 50hz", their_detect), ("sliding svd", their_detect), ("sliding svd", detect),
]
label = lambda f, d: f"{f} + {'their detector' if d is their_detect else 'detect (all causal)'}"
results = {label(*run): [] for run in runs}
paths = sorted(glob("reference_y0_acq*.h5"))
for path in paths:
    r0 = h5py.File(path, "r")
    X = r0["compound_image"][()]  # (F, 1, Z, X)
    x, y, z = r0["grid/x"][0, 0], r0["grid/y"][0, :, 0], r0["grid/z"][:, 0, 0]
    mags = {name: fn(X).astype(np.float32) for name, fn in filters.items()}
    tracks = {label(f, d): find_tracks(d(mags[f], x, y, z)) for f, d in runs}
    for name, tr in tracks.items():
        results[name].append((tr, tracks[label(*runs[0])]))

print(f"{len(paths)} acqs{'':36s}tracks  median mm/s  stationary  near ref track  ref track points found")
for name, rows in results.items():
    ours = [t for tr, _ in rows for t in tr]
    sp = np.array([speed(t) for t in ours])
    n_ours, n_ref = sum(t["length"] for t in ours), sum(t["length"] for _, ref_tr in rows for t in ref_tr)
    a = sum(near(tr, ref_tr) * sum(t["length"] for t in tr) for tr, ref_tr in rows) / max(n_ours, 1)
    b = sum(near(ref_tr, tr) * sum(t["length"] for t in ref_tr) for tr, ref_tr in rows) / n_ref
    print(f"  {name:38s} {len(ours):4d}     {np.median(sp):6.1f}      {np.mean(sp < 1):5.0%}        {a:5.0%}            {b:5.0%}")

# D7.5: how coarse can the grid be
# das works out each pixel on its own, so beamforming a coarser grid == keeping every s-th pixel of these images
# detector sizes are in pixels and have to shrink with the grid (unscaled, every 2nd pixel drops to ~53%)
print("\ncausal chain on coarser x/z grids    pixels  tracks  ref track points found")
for s in [1, 2, 3, 4]:
    params = dict(sigma=1 / s, min_distance=max(1, round(2 / s)), window=5 if s == 1 else 3, min_peaks=max(200, 1000 // s ** 2))
    n_tracks = found = n_ref = 0
    for path in paths:
        r0 = h5py.File(path, "r")
        X = r0["compound_image"][()][:, :, ::s, ::s]
        x, y, z = r0["grid/x"][0, 0, ::s], r0["grid/y"][0, :, 0], r0["grid/z"][::s, 0, 0]
        tr = find_tracks(detect(np.abs(sliding_svd(X)).astype(np.float32), x, y, z, **params))
        ref_tr = results[label(*runs[0])][paths.index(path)][0]
        n = sum(t["length"] for t in ref_tr)
        n_tracks, found, n_ref = n_tracks + len(tr), found + near(ref_tr, tr) * n, n_ref + n
    print(f"  every {s} px ({0.2 * s:.1f} mm)                {X.shape[2] * X.shape[3]:6d}    {n_tracks:4d}        {found / n_ref:5.0%}")

# D7.6: detect on the 0.4 mm grid, refine each track point from the channel data (acq 0, the one loaded above)
# no ground truth for position, so two measures:
#   distance to where the full-grid chain puts the same detection
#   jitter along tracks: a bubble's path is smooth, so wobble over 3 consecutive frames is localization noise
r0 = h5py.File("reference_y0_acq0.h5", "r")
X = r0["compound_image"][()]
x, y, z = r0["grid/x"][0, 0], r0["grid/y"][0, :, 0], r0["grid/z"][:, 0, 0]
Xc = X[:, :, ::2, ::2]
W = svd_weights(Xc)
mag_c = np.abs(np.stack([apply_weights(Xc, W, k) for k in range(len(Xc))])).astype(np.float32)
coarse_tracks = find_tracks(detect(mag_c, x[::2], y, z[::2], sigma=0.5, min_distance=1, window=3, min_peaks=250))
full_dets = detect(np.abs(sliding_svd(X)).astype(np.float32), x, y, z)

methods = ["coarse centroid", "fine patch", "arch fit", "full grid"]
pos = {m: [np.full((t["length"], 3), np.nan) for t in coarse_tracks] for m in methods}
for k in sorted({int(k) for t in coarse_tracks for k in t["frames"]}):
    ch = apply_weights(iq, W, k)  # this frame's filtered channels
    for ti, t in enumerate(coarse_tracks):
        for pi in np.flatnonzero(t["frames"] == k):
            p = t["positions"][pi]
            pos["coarse centroid"][ti][pi] = p
            pos["fine patch"][ti][pi] = refine_patch(ch, p, x, z)
            pos["arch fit"][ti][pi] = arch_fit(ch, p)
            dist = np.linalg.norm(full_dets[k] - p, axis=1)
            if len(dist) and dist.min() < 0.4:
                pos["full grid"][ti][pi] = full_dets[k][dist.argmin()]

def jitter(m):
    # second difference over 3 consecutive frames is sqrt(6) x the per-point noise, (x, z) in um
    d2 = []
    for ti, t in enumerate(coarse_tracks):
        ok = np.all([np.isfinite(pos[q][ti][:, 0]) for q in methods], axis=0)
        for i in range(1, t["length"] - 1):
            if t["frames"][i + 1] - t["frames"][i - 1] == 2 and ok[i - 1:i + 2].all():
                d2.append(pos[m][ti][i - 1] - 2 * pos[m][ti][i] + pos[m][ti][i + 1])
    return np.sqrt((np.array(d2)[:, [0, 2]] ** 2).mean(axis=0) / 6) * 1e3

full_pos = np.concatenate(pos["full grid"])
print(f"\n{len(full_pos)} track points from the 0.4 mm grid   um to full-grid position (median, 90th pct)   jitter x, z (um)")
for m in methods:
    dist = np.linalg.norm(np.concatenate(pos[m]) - full_pos, axis=1) * 1e3
    dist = dist[np.isfinite(dist)]
    print(f"  {m:18s}                          {np.median(dist):5.0f}  {np.percentile(dist, 90):5.0f}                        {jitter(m)[0]:5.0f} {jitter(m)[1]:5.0f}")
