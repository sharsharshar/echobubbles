import h5py
import numpy as np
import matplotlib.pyplot as plt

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
