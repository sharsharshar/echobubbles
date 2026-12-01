# %pip install matplotlib

import h5py
import numpy as np
import matplotlib.pyplot as plt


f = h5py.File("sample_ultratrace.h5", "r")
list(f.keys())

cfg = dict(f["config"].attrs)
for k, v in cfg.items():
    print(k, "=", v)


f.visititems(lambda name, obj: print(name, obj))

# plot a single acq
cfg = dict(f["config"].attrs)
iq = f["acquisitions/0/iq_frames"]
n_el, n_s = iq.shape[3], iq.shape[4]

width_mm = n_el * cfg["element_pitch_x_m"] * 1e3
extent = [-width_mm / 2, width_mm / 2, cfg["end_depth_m"] * 1e3, cfg["start_depth_m"] * 1e3]

def show(ax, x):
    x = np.abs(x).T                       # -> (depth, element)
    ax.imshow(20 * np.log10(x / x.max() + 1e-12), cmap="gray", vmin=-40,
              extent=extent, aspect="auto")

# %% frame 0, all 4 angles, elevation row 4
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ang, ax in enumerate(axes):
    show(ax, iq[0, ang, 4])
plt.show()

# %% one channel over the acquisition: element 67, row 4, angle 0
m = np.abs(iq[:, 0, 4, 67, :]).T          # (depth, frame)
plt.imshow(20 * np.log10(m / m.max() + 1e-12), cmap="gray", vmin=-40, aspect="auto",
           extent=[0, iq.shape[0] / cfg["frame_rate_hz"], extent[2], extent[3]])
plt.show()

# %% first 6 pulses, one element, side by side
n = 6
ch = np.abs(iq[:n, 0, 4, 67, :])          # (6 pulses, 120 samples)
plt.figure(figsize=(16, 3))
plt.plot(ch.reshape(-1), lw=0.8)
for k in range(1, n):
    plt.axvline(k * n_s, color="gray", lw=0.5)
plt.show()
# %% every 40th pulse, overlaid
plt.plot(depth_mm, np.abs(iq[::40, 0, 4, 67, :]).T, lw=0.8)
plt.show()
# %% differenced frame: fast-time vs sensor index
k, lag = 100, 1        # which frame, and how many frames apart to subtract
ang, row = 0, 4        # transmit angle, elevation row

d = iq[k + lag, ang, row] - iq[k, ang, row]     # complex difference, (134 elements, 120 samples)
m = np.abs(d).T                                 # -> (samples, elements)

plt.imshow(20 * np.log10(m / ref + 1e-12), cmap="gray", vmin=-30,
           extent=extent, aspect="auto")
plt.show()

# how much survived the subtraction, relative to the raw frame
print(np.abs(d).mean() / np.abs(iq[k, ang, row]).mean())
# %% the same difference at 6 consecutive frames
fig, axes = plt.subplots(1, 6, figsize=(20, 4))
ref = np.abs(iq[k, ang, row]).max()
for i, ax in enumerate(axes):
    d = iq[k + i + lag, ang, row] - iq[k + i, ang, row]
    m = np.abs(d).T
    ax.imshow(20 * np.log10(m / ref + 1e-12), cmap="gray", vmin=-30,
              extent=extent, aspect="auto")
    ax.axis("off")
plt.show()
# %% every 40th pulse, overlaid
# %% every 40th pulse, overlaid
dz = cfg["speed_of_sound_m_s"] / (2 * cfg["sampling_rate_hz"])    # 0.256 mm per sample
depth_mm = (cfg["start_depth_m"] + np.arange(n_s) * dz) * 1e3
plt.plot(depth_mm, np.abs(iq[::40, 0, 4, 67, :]).T, lw=0.8)
plt.show()

# %% differenced frame: fast-time vs sensor index
k, lag = 100, 1        # which frame, and how many frames apart to subtract
ang, row = 0, 4        # transmit angle, elevation row

ref = np.abs(iq[k, ang, row]).max()             # define BEFORE using it
d = iq[k + lag, ang, row] - iq[k, ang, row]     # (134 elements, 120 samples)
m = np.abs(d).T                                 # -> (samples, elements)

plt.imshow(20 * np.log10(m / ref + 1e-12), cmap="gray", vmin=-30,
           extent=extent, aspect="auto")
plt.show()

# how much survived the subtraction, relative to the raw frame
print(np.abs(d).mean() / np.abs(iq[k, ang, row]).mean())

# %% the same difference at 6 consecutive frames
k, lag = 100, 1        # restated so this cell doesn't rely on stale loop variables
ang, row = 0, 4

fig, axes = plt.subplots(1, 6, figsize=(20, 4))
ref = np.abs(iq[k, ang, row]).max()
for i, ax in enumerate(axes):
    d = iq[k + i + lag, ang, row] - iq[k + i, ang, row]
    m = np.abs(d).T
    ax.imshow(20 * np.log10(m / ref + 1e-12), cmap="gray", vmin=-30,
              extent=extent, aspect="auto")
    ax.axis("off")
plt.show()
# %% phase of the same channel, every 40th pulse, overlaid
plt.plot(depth_mm, np.angle(iq[::40, 0, 4, 67, :]).T, lw=0.8)
plt.xlabel("depth (mm)")
plt.ylabel("phase (rad)")
plt.show()




# We want to measure how much the echo's phase changes between
# two consecutive pulses at each depth, because that is where bubble movement
# shows up, but subtracting raw angles breaks when the phase wraps at plus minus pi,
# so we multiply one pulse by the conjugate of the other and take the angle of the
# result.
#

# z2 * z1* = r1r2e^{i(theta2 - theta1)}

k = 100

# frame 1
a = iq[k, 0, 4, 67, :]

# frame 2
b = iq[k + 1, 0, 4, 67, :]

res = b * np.conj(a)
angle = np.angle(res)
