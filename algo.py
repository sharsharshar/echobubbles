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


# D2: delay and sum

def build_grid(y=0.0):
    # same x/z grid as microbubbles build_grid, one y plane
    # spacing lambda/2 * coarseness, x spans twice the array (large_fov)
    lam_half = c / (2 * f0)
    fov = 4 if cfg["xlarge_fov"] else 2 if cfg["large_fov"] else 1
    x_half = 208e-6 * cfg["tx_az_half_aperture"] * fov
    z0, z1 = cfg["start_depth_m"], cfg["end_depth_m"]
    x = np.linspace(-x_half, x_half, round(2 * x_half / (lam_half * cfg["x_coarseness"])))
    z = np.linspace(z0, z1, round((z1 - z0) / (lam_half * cfg["z_coarseness"])))
    Z, X = np.meshgrid(z, x, indexing="ij")
    pts = np.stack([X.ravel(), np.full(X.size, y), Z.ravel()], axis=-1)  # (P, 3)
    return pts, x, z

def tx_arrival(pts, el_pos, delays):
    # (P, 3), (N, 3), (N,) -> (P,)
    # first moment any element's pulse reaches each point, works for any wave shape
    t = np.full(len(pts), np.inf)
    for i in range(0, len(el_pos), n_el):  # one row at a time to keep memory at (P, E)
        dist = np.linalg.norm(pts[:, None, :] - el_pos[None, i:i + n_el, :], axis=-1)
        t = np.minimum(t, (delays[i:i + n_el] + dist / c).min(axis=1))
    return t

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

def beamform_frame(iq_frame, pts):
    # (A, R, E, S) -> (P,), all angles compounded
    rx = el_pos.reshape(-1, 3)
    out = np.zeros(len(pts), dtype=np.complex64)
    for a in range(len(iq_frame)):
        t_tx = tx_arrival(pts, rx, tx_el_delays[a].ravel())
        out += das(iq_frame[a].reshape(-1, n_s), rx, t_tx, pts)
    return out


# checks

# D3: compare against mach's output for the same frame (reference_slice.h5, from fetch_reference.py)
# reference is the y = 0 plane (index 12 of 25) with spatial tgc applied, so magnitudes differ by a smooth map

ref = h5py.File("reference_slice.h5", "r")
k = 100
R = ref["compound_image"][k - ref.attrs["frame_start"], 12]  # (Z, X)

pts, gx_img, gz_img = build_grid()
print("grid matches:", np.allclose(ref["grid/x"][0, 12], gx_img), np.allclose(ref["grid/z"][:, 12, 0], gz_img))

img = beamform_frame(iq[k], pts).reshape(R.shape)

m = (np.abs(img) > 0) & (np.abs(R) > 0)
print("complex corr:", np.abs(np.vdot(img[m], R[m])) / (np.linalg.norm(img[m]) * np.linalg.norm(R[m])))
print("log-mag corr:", np.corrcoef(np.log(np.abs(img[m])), np.log(np.abs(R[m])))[0, 1])

ext = [gx_img[0] * 1e3, gx_img[-1] * 1e3, gz_img[-1] * 1e3, gz_img[0] * 1e3]
db = lambda x: 20 * np.log10(np.abs(x) / np.abs(x).max() + 1e-12)
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5), sharey=True)
axes[0].imshow(db(img), cmap="gray", vmin=-40, extent=ext)
axes[0].set_title(f"ours, frame {k}")
axes[1].imshow(db(R), cmap="gray", vmin=-40, extent=ext)
axes[1].set_title("mach")
im = axes[2].imshow(np.log10(np.where(m, np.abs(R) / np.maximum(np.abs(img), 1e-9), np.nan)), extent=ext)
axes[2].set_title("log10 |mach / ours|  (should be smooth = their tgc)")
plt.colorbar(im, ax=axes[2])
axes[0].set_ylabel("z (mm)")
plt.show()
