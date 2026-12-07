import h5py
import numpy as np
import matplotlib.pyplot as plt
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


# D5: clutter filter on channels, before das
# das is linear and differencing only touches frames, so das(diff) == diff(das)
# but the diff runs on ~1M channel samples per frame instead of ~1M voxels x angles

def remove_clutter(block, lag):
    # (F, ...) -> (F - lag, ...)
    # lag is essentially a bubble speed filter
    return block[lag:] - block[:-lag]


# D6: causal clutter filter
# filtering each pixel along frames doesn't work. scored by tracks against their batch svd (3 acqs, y = 0):
#   lag-1 diff     tracks tissue, finds ~1% of svd's track points
#   highpass 50hz  only the fast bubbles, finds ~24% (lower cutoffs let tissue back in)
# their svd keeps signal down to ~10-20 hz and tells tissue apart by its pattern across the image instead
# so: same svd, on a sliding window of past frames

def highpass(block, fc=50.0, order=4, fr=cfg["frame_rate_hz"]):
    # (F, ...) -> (F, ...), causal iir along frames, kept for comparison
    # state starts as if the first frame had been there forever, so no startup transient
    b, a = butter(order, fc / (fr / 2), btype="high")
    zi = lfilter_zi(b, a).reshape(-1, *[1] * (block.ndim - 1)) * block[0]
    return lfilter(b, a, block, axis=0, zi=zi)[0]

def sliding_svd(block, n=64, c=13, min_hist=24):
    # (F, ...) -> (F, ...), frame k only uses frames k-n+1..k, first min_hist-1 frames come out 0
    # removes the c strongest components of the window (tissue) and keeps the newest frame
    # the newest frame's output is a weighted sum of the n frames in the window (weights from an
    # n x n eigendecomposition), so per frame it costs ~2n passes over the data
    # c ~ 20% of the window, only lightly tuned. the window has to include the current frame:
    # subtracting patterns learned from past frames only left mostly tissue
    M = block.reshape(len(block), -1).astype(np.complex128)
    out = np.zeros_like(M)
    for k in range(min_hist - 1, len(M)):
        w = M[max(0, k - n + 1):k + 1]
        ev, u = np.linalg.eigh(w @ w.conj().T)
        keep = u[:, np.argsort(ev)[::-1][max(1, round(c * len(w) / n)):]]
        out[k] = (keep[-1] @ keep.conj().T) @ w
    return out.reshape(block.shape).astype(np.complex64)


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

# D6: clutter filters scored by tracks, against their batch svd
# y = 0 plane of mach's output for every acq fetched (reference_y0_acq*.h5), their detector + tracker on each
# power maps were misleading here: highpass matched svd's at 0.99 and still missed most of its tracks
# batch svd with a different cutoff only finds ~70% of the reference's track points, so that's the ceiling
from glob import glob
from scipy.spatial import cKDTree
from ultratrace_ulm.svd import filtered_magnitude
from ultratrace_ulm.tracking import compute_zscore_knee, detect_batch, kalman_tracking_3d

fr = cfg["frame_rate_hz"]

def motion_frames(X, before=3, after=8, startup=24):
    # (F, Z, X) -> (F,) bool, frames where a big part of the image changed at once, padded for ringing
    D = np.abs(X[1:] - X[:-1])
    med = np.median(D, axis=0)
    frac = np.r_[0, (D[:, med > 0] > 4 * med[med > 0]).mean(axis=1)]
    bad = np.zeros(len(X), bool)
    for k in np.flatnonzero(frac > 0.02):
        bad[max(0, k - before):k + after + 1] = True
    bad[:startup] = True
    return bad

def find_tracks(mag, bad, x_mm, z_mm):
    # (F, 1, Z, X) magnitude -> their tracks, detections in mm (x, y, z)
    dets = detect_batch(mag.astype(np.float32), 2.0, 2, 1.0)
    knee = compute_zscore_knee(np.concatenate([z for k, (_, _, z) in enumerate(dets) if not bad[k]]))
    pos = []
    for k, (p, _, z) in enumerate(dets):
        p = p[z >= knee] if not bad[k] else p[:0]
        pos.append(np.stack([x_mm[p[:, 2]], np.zeros(len(p)), z_mm[p[:, 1]]], axis=1))
    return kalman_tracking_3d(pos, max_distance_mm=(0.4, 0.4, 0.4), max_gap=3, min_track_length=5, max_cost=10)

def near(a, b, r=0.5, dt=3):
    # fraction of a's track points within ~r mm and ~dt frames of one of b's
    if not a or not b:
        return 0.0
    P = lambda T: np.concatenate([np.c_[t["positions"], t["frames"] * (r / dt)] for t in T])
    return float((cKDTree(P(b)).query(P(a))[0] <= 1.5 * r).mean())

speed = lambda t: np.linalg.norm(t["positions"][-1] - t["positions"][0]) / ((t["frames"][-1] - t["frames"][0]) / fr)

filters = {
    "svd (batch, reference)": lambda X: filtered_magnitude(X, method="adaptive", frame_rate_hz=fr),
    "svd (batch, cut 30)": lambda X: filtered_magnitude(X, method="fast", n_components=30),
    "lag-1 diff": lambda X: np.abs(np.concatenate([X[:1] * 0, remove_clutter(X, 1)])),
    "highpass 50hz": lambda X: np.abs(highpass(X)),
    "sliding svd": lambda X: np.abs(sliding_svd(X)),
}
results = {name: [] for name in filters}
for path in sorted(glob("reference_y0_acq*.h5")):
    r0 = h5py.File(path, "r")
    X = r0["compound_image"][()]  # (F, 1, Z, X)
    bad = motion_frames(X[:, 0])
    x_mm, z_mm = r0["grid/x"][0, 0] * 1e3, r0["grid/z"][:, 0, 0] * 1e3
    tracks = {name: find_tracks(fn(X), bad, x_mm, z_mm) for name, fn in filters.items()}
    for name, tr in tracks.items():
        results[name].append((tr, tracks["svd (batch, reference)"]))

print(f"{len(results['lag-1 diff'])} acqs                   tracks  median mm/s  stationary  near svd track  svd track points found")
for name, rows in results.items():
    ours = [t for tr, _ in rows for t in tr]
    sp = np.array([speed(t) for t in ours])
    n_ours, n_ref = sum(t["length"] for t in ours), sum(t["length"] for _, ref_tr in rows for t in ref_tr)
    a = sum(near(tr, ref_tr) * sum(t["length"] for t in tr) for tr, ref_tr in rows) / n_ours
    b = sum(near(ref_tr, tr) * sum(t["length"] for t in ref_tr) for tr, ref_tr in rows) / n_ref
    print(f"  {name:24s} {len(ours):4d}     {np.median(sp):6.1f}      {np.mean(sp < 1):5.0%}        {a:5.0%}            {b:5.0%}")
