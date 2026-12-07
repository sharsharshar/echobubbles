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
