from collections import deque

import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter
from scipy.optimize import minimize
from scipy.signal import butter, lfilter, lfilter_zi

f = h5py.File("sample_ultratrace.h5", "r")
cfg = dict(f["config"].attrs)
acq = f["acquisitions/0"]
iq_raw = acq["iq_frames"][()]
tx_delays = acq["tx_delays"][()]
tx_delays_elev = acq["tx_delays_elev"][()]

c = cfg["speed_of_sound_m_s"]
fs = cfg["sampling_rate_hz"]
f0 = cfg["tx_freq_hz"]
t0 = cfg["rx_offset_s"]  # time of sample 0

n_frames, n_ang, n_rows, n_el, n_s = iq_raw.shape

# element positions (r, e, xyz) in meters, probe surface at z = 0
x_el = (np.arange(n_el) - (n_el - 1) / 2) * cfg["element_pitch_x_m"]
y_el = (np.arange(n_rows) - (n_rows - 1) / 2) * cfg["element_pitch_y_m"]
gx, gy = np.meshgrid(x_el, y_el)
el_pos = np.stack([gx, gy, np.zeros_like(gx)], axis=-1)

# transmit delay of every element per angle (a, r, e)
# file has 140 x delays, the middle 134 line up with our elements
start = (tx_delays.shape[1] - n_el) // 2
tx_el_delays = tx_delays[:, None, start:start + n_el] + tx_delays_elev[:, :, None]


# D1: preprocessing
# adapted from microbubbles/ultratrace_ulm/beamform_core.py::preprocess (MIT)
# xp is np or cupy so the same code runs on cpu and gpu

def unwrap_12bit(x, xp=np):
    # undo 12-bit adc wraparound along samples
    x = x.astype(xp.int32)
    jumps = xp.round(xp.diff(x, axis=-1) / 4096).astype(xp.int32)
    out = x.copy()
    out[..., 1:] -= xp.cumsum(jumps, axis=-1) * 4096
    return out

def preprocess(iq, cfg, xp=np):
    # (F, A, R, E, S) -> (F - noise_loops, A, R, E, S)
    if not cfg["en_saturation"]:
        iq = (unwrap_12bit(iq.real, xp) + 1j * unwrap_12bit(iq.imag, xp)).astype(xp.complex64)
    iq = xp.flip(iq, axis=3)  # tx delays run opposite to channel order
    iq = iq[int(cfg["num_noise_loops"]):]
    if cfg["mean_subtract_channels"]:
        iq = iq - iq.mean(axis=3, keepdims=True)  # removes what hits every element at once
    return xp.ascontiguousarray(iq)

iq = preprocess(iq_raw, cfg)


# D4: geometry (3d grid, transmit arrivals from the real per-element delays)

def build_grid(planes=None):
    # same grid as microbubbles build_grid, points in (z, y, x) order -> pts (P, 3), axes x, y, z
    # spacing lambda/2 * coarseness, x spans twice the array (large_fov), y spans the rows' height
    # planes picks a subset of the y planes (all 25 is ~1M points)
    lam_half = c / (2 * f0)
    fov = 4 if cfg["xlarge_fov"] else 2 if cfg["large_fov"] else 1
    x_half = 208e-6 * cfg["tx_az_half_aperture"] * fov
    y_half = 208e-6 * 8 * 4 / 2 ** cfg["elev_switch_matrix_mode"]
    z0, z1 = cfg["start_depth_m"], cfg["end_depth_m"]
    x = np.linspace(-x_half, x_half, round(2 * x_half / (lam_half * cfg["x_coarseness"])))
    y = np.linspace(-y_half, y_half, cfg["num_elev_planes"]) + cfg["y_offset"]
    z = np.linspace(z0, z1, round((z1 - z0) / (lam_half * cfg["z_coarseness"])))
    if planes is not None:
        y = y[planes]
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    return pts, x, y, z

def tx_arrival(pts, el_pos, delays):
    # (P, 3), (N, 3), (N,) -> (P,)
    # first moment any element's pulse reaches each point, works for any wave shape
    t = np.full(len(pts), np.inf)
    for n in range(len(el_pos)):  # one element at a time keeps memory at (P,)
        t = np.minimum(t, delays[n] + np.linalg.norm(pts - el_pos[n], axis=1) / c)
    return t

def tx_arrivals(pts):
    # (P, 3) -> (A, P), geometry only, same for every frame so compute once per grid
    rx = el_pos.reshape(-1, 3)
    return np.stack([tx_arrival(pts, rx, tx_el_delays[a].ravel()) for a in range(n_ang)])


# D2: delay and sum

def tukey(r, alpha=0.5):
    # 1 in the middle, cosine taper to 0 at r = 1
    taper = 0.5 * (1 + np.cos(np.pi * (r - (1 - alpha)) / alpha))
    return np.where(r <= 1 - alpha, 1.0, np.where(r <= 1, taper, 0.0))

def das(ch, rx_pos, t_tx, pts, f_number=cfg["f_number"]):
    # ch (N, S) complex, one frame and angle; rx_pos (N, 3); t_tx (P,); pts (P, 3) -> (P,)
    # guess and check: for every point read each element where its echo would land, sum
    out = np.zeros(len(pts), dtype=np.complex64)
    for n in range(len(rx_pos)):
        d = pts - rx_pos[n]
        tau = t_tx + np.linalg.norm(d, axis=1) / c  # tx + rx travel time
        idx = (tau - t0) * fs
        i0 = np.floor(idx).astype(int)
        w = idx - i0
        ok = (i0 >= 0) & (i0 < n_s - 1)  # echo lands inside the recording
        i0 = np.clip(i0, 0, n_s - 2)
        s = (1 - w) * ch[n, i0] + w * ch[n, i0 + 1]  # linear interp between samples
        # apodization: only elements within the f-number aperture count, tapered at the edge
        r = np.hypot(d[:, 0], d[:, 1]) / (pts[:, 2] / (2 * f_number))
        out += np.where(ok, tukey(r) * s * np.exp(2j * np.pi * f0 * tau), 0)  # iq phase correction
    return out

def beamform_frame(iq_frame, pts, t_tx):
    # (A, R, E, S), (P, 3), (A, P) -> (P,), all angles compounded
    rx = el_pos.reshape(-1, 3)
    out = np.zeros(len(pts), dtype=np.complex64)
    for a in range(len(iq_frame)):
        out += das(iq_frame[a].reshape(-1, n_s), rx, t_tx[a], pts)
    return out

def das_points(iq_frame, pts, f_number=cfg["f_number"]):
    # (A, R, E, S), (P, 3) -> (P,), all angles compounded
    # same sum as beamform_frame but for a handful of points anywhere (memory is A x P x N), no grid needed
    rx = el_pos.reshape(-1, 3)
    ch = iq_frame.reshape(len(iq_frame), -1, n_s)  # (A, N, S)
    d = pts[:, None, :] - rx[None]  # (P, N, 3)
    dist = np.linalg.norm(d, axis=-1) / c  # (P, N) seconds
    t_tx = (tx_el_delays.reshape(n_ang, 1, -1) + dist[None]).min(axis=2)  # (A, P)
    tau = t_tx[:, :, None] + dist[None]  # (A, P, N)
    idx = (tau - t0) * fs
    i0 = np.floor(idx).astype(int)
    w = idx - i0
    ok = (i0 >= 0) & (i0 < n_s - 1)
    i0 = np.clip(i0, 0, n_s - 2)
    a_i, n_i = np.arange(n_ang)[:, None, None], np.arange(len(rx))[None, None, :]
    s = (1 - w) * ch[a_i, n_i, i0] + w * ch[a_i, n_i, i0 + 1]
    apod = tukey(np.hypot(d[..., 0], d[..., 1]) / (pts[:, 2:3] / (2 * f_number)))  # (P, N)
    return (np.where(ok, s * np.exp(2j * np.pi * f0 * tau), 0) * apod[None]).sum(axis=(0, 2))


# D5: clutter filter on channels, before das
# das is linear and differencing only touches frames, so das(diff) == diff(das)
# but the diff runs on ~1M channel samples per frame instead of ~1M voxels x angles

def remove_clutter(block, lag):
    # (F, ...) -> (F - lag, ...)
    # lag is essentially a bubble speed filter
    return block[lag:] - block[:-lag]


# D6: causal clutter filter
# filtering each pixel along frames doesn't work. scored by tracks against their batch svd (3 acqs, y = 0):
#   lag-1 diff     tracks tissue, finds ~3% of svd's track points
#   highpass 50hz  only the fast bubbles, finds ~37% (lower cutoffs let tissue back in)
#   sliding svd    finds ~70%, their own svd with a different cutoff finds ~76%
# their svd keeps signal down to ~10-20 hz and tells tissue apart by its pattern across the image instead
# so: same svd, on a sliding window of past frames

def highpass(block, fc=50.0, order=4, fr=cfg["frame_rate_hz"]):
    # (F, ...) -> (F, ...), causal iir along frames, kept for comparison
    # state starts as if the first frame had been there forever, so no startup transient
    b, a = butter(order, fc / (fr / 2), btype="high")
    zi = lfilter_zi(b, a).reshape(-1, *[1] * (block.ndim - 1)) * block[0]
    return lfilter(b, a, block, axis=0, zi=zi)[0]

def svd_weights(block, n=64, c=13, min_hist=24):
    # (F, ...) -> (F, n), filtered frame k = sum over j of weights[k, j] * frame k-n+1+j
    # frame k only uses frames k-n+1..k, first min_hist-1 rows are 0
    # removes the c strongest components of the window (tissue) and keeps the newest frame,
    # which works out to a weighted sum of the window's frames (weights from an n x n eigendecomposition)
    # c ~ 20% of the window, only lightly tuned. the window has to include the current frame:
    # subtracting patterns learned from past frames only left mostly tissue
    M = block.reshape(len(block), -1).astype(np.complex128)
    W = np.zeros((len(M), n), dtype=np.complex128)
    for k in range(min_hist - 1, len(M)):
        w = M[max(0, k - n + 1):k + 1]
        ev, u = np.linalg.eigh(w @ w.conj().T)
        keep = u[:, np.argsort(ev)[::-1][max(1, round(c * len(w) / n)):]]
        W[k, n - len(w):] = keep[-1] @ keep.conj().T
    return W

def apply_weights(block, W, k):
    # filtered frame k of anything recorded on the same frames: the images the weights came from,
    # or the channel data, since das is linear (das of filtered channels == filtered image)
    lo = max(0, k - W.shape[1] + 1)
    return np.tensordot(W[k, W.shape[1] - (k + 1 - lo):], block[lo:k + 1], axes=1)

def sliding_svd(block, n=64, c=13, min_hist=24):
    # (F, ...) -> (F, ...), per frame it costs ~2n passes over the data (weights, then the sum)
    W = svd_weights(block, n, c, min_hist)
    return np.stack([apply_weights(block, W, k) for k in range(len(block))]).astype(np.complex64)


# D7: detection
# their detector (smooth, z-score, local maxima, keep the ones above the knee, centroid)
# minus the two parts that need the whole acquisition:
#   background mean/std over all frames  -> running averages
#   knee over every frame's peaks        -> knee over the last 64 frames' peaks

def knee(zs):
    # sorted z-scores are a few strong peaks then a long flat bulk of noise, this is where it bends
    # same rule as microbubbles compute_zscore_knee: max 2nd derivative, skipping the top 5%
    zs = np.sort(zs)[::-1]
    n = len(zs)
    bend = np.gradient(np.gradient(gaussian_filter1d(zs, sigma=max(1, n // 100))))
    return zs[n // 20 + int(np.argmax(bend[n // 20:]))]

def localize(frame, peaks, x, y, z, window=5):
    # frame (Y, Z, X) magnitude, peaks (N, 3) indices (y, z, x), axes in meters -> (N, 3) mm (x, y, z)
    # brightness-weighted centroid in a small box around each peak, gives positions finer than the grid
    h = window // 2
    out = np.empty((len(peaks), 3))
    for i, peak in enumerate(peaks):
        box = tuple(slice(max(0, p - h), p + h + 1) for p in peak)
        w = frame[box] - frame[box].min()
        idx = np.meshgrid(*[np.arange(s.start, s.start + n) for s, n in zip(box, w.shape)], indexing="ij")
        cy, cz, cx = [(g * w).sum() / w.sum() if w.sum() > 0 else p for g, p in zip(idx, peak)]
        out[i] = [np.interp(c, np.arange(len(ax)), ax) for c, ax in [(cx, x), (cy, y), (cz, z)]]
    return out * 1e3

def detect(mag, x, y, z, knee_frames=64, min_peaks=1000, alpha=0.05, min_distance=2, sigma=1.0, window=5):
    # mag (F, Y, Z, X) filtered magnitude -> list of (N, 3) positions in mm (x, y, z), one per frame
    # frame k only uses frames <= k
    # sigma, min_distance and window are in pixels, so they need shrinking on a coarser grid
    m1 = m2 = None  # running mean and mean square per y plane
    recent = deque(maxlen=knee_frames)
    out = []
    for frame in mag:
        sm = gaussian_filter(frame, sigma=(0, sigma, sigma))
        valid = sm > 0
        if not valid.any():  # filter still starting up
            out.append(np.empty((0, 3)))
            continue
        n = np.maximum(valid.sum(axis=(1, 2)), 1)
        f1, f2 = sm.sum(axis=(1, 2)) / n, (sm ** 2).sum(axis=(1, 2)) / n
        m1, m2 = (f1, f2) if m1 is None else ((1 - alpha) * m1 + alpha * f1, (1 - alpha) * m2 + alpha * f2)
        zs = (sm - m1[:, None, None]) / np.sqrt(np.maximum(m2 - m1 ** 2, 1e-20))[:, None, None]
        peaks = np.argwhere((zs == maximum_filter(zs, size=2 * min_distance + 1)) & (zs > 2))
        peak_zs = zs[tuple(peaks.T)]
        recent.append(peak_zs)
        pooled = np.concatenate(recent)
        threshold = knee(pooled) if len(pooled) >= min_peaks else np.inf
        out.append(localize(frame, peaks[peak_zs >= threshold], x, y, z, window))
    return out


# D7.6: coarse to fine
# beamform + detect on a coarse grid, then go back to the channel data only around each detection
# ch below is one frame of clutter-filtered channels (A, R, E, S) = apply_weights(iq, W, k), W from the coarse images
# both stay in the detection's y plane for now
# the pipeline uses refine_patch: same jitter as arch_fit (~90 um x, ~65 um z, and so is the coarse centroid),
# fixed-size batch of points, and it lands on the full-grid pipeline's position so results compare directly
# arch_fit stays as an experiment. might matter in y, where planes are 0.55 mm apart (untested)

def refine_patch(ch, p, x, z, half=4, window=5):
    # p (3,) mm, x/z full-resolution axes in meters -> (3,) mm
    # beamform a (2 half + 1)^2 patch of the fine grid around p, centroid around its peak
    # gives the full-grid pipeline's position (median 2 um apart) from 81 points per detection
    ix, iz = np.argmin(np.abs(x - p[0] * 1e-3)), np.argmin(np.abs(z - p[2] * 1e-3))
    xs, zs = x[max(0, ix - half):ix + half + 1], z[max(0, iz - half):iz + half + 1]
    Z, X = np.meshgrid(zs, xs, indexing="ij")
    mag = np.abs(das_points(ch, np.stack([X.ravel(), np.full(X.size, p[1] * 1e-3), Z.ravel()], axis=1))).reshape(Z.shape)
    h = window // 2
    pz, px = np.unravel_index(np.argmax(mag[h:-h, h:-h]), mag[h:-h, h:-h].shape)
    w = mag[pz:pz + window, px:px + window]
    w = w - w.min()
    cx, cz = (X[pz:pz + window, px:px + window] * w).sum() / w.sum(), (Z[pz:pz + window, px:px + window] * w).sum() / w.sum()
    return np.array([cx * 1e3, p[1], cz * 1e3])

def arch_fit(ch, p, max_move=0.6):
    # p (3,) mm -> (3,) mm
    # not in the pipeline. the original idea: slide the point until its predicted arches line up best with the data,
    # which is the same as maximizing the das sum at that point. ~30 das points per detection
    cost = lambda q: -np.abs(das_points(ch, np.array([[q[0], p[1], q[1]]]) * 1e-3)[0])
    start = p[[0, 2]]
    fit = minimize(cost, start, method="Nelder-Mead",
                   options=dict(initial_simplex=start + np.array([[0, 0], [0.15, 0], [0, 0.15]]), xatol=0.005, fatol=np.inf))
    q = fit.x if np.linalg.norm(fit.x - start) < max_move else start
    return np.array([q[0], p[1], q[1]])


# checks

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
    return kalman_tracking_3d(dets, max_distance_mm=(0.4, 0.4, 0.4), max_gap=3, min_track_length=5, max_cost=10)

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
