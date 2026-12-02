import h5py
import numpy as np
import matplotlib.pyplot as plt

f = h5py.File("sample_ultratrace.h5", "r")
cfg = dict(f["config"].attrs)
iq = f["acquisitions/0/iq_frames"]

n_frames, n_ang, n_rows, n_el, n_s = iq.shape
c = cfg["speed_of_sound_m_s"]
dz = c / (2 * cfg["sampling_rate_hz"])
# depth_m = cfg["start_depth_m"] + np.arange(n_s) * dz

n_skip = 5
depth_m = cfg["start_depth_m"] + np.arange(n_skip, n_s) * dz


print(iq.shape, iq.dtype)

def show_grid(x, ax=None, ref=None, floor_db=-30, title=None):
    """dB magnitude of one (element, sample) grid, depth pointing down."""
    ax = ax or plt.gca()
    m = np.abs(x).T
    ref = m.max() if ref is None else ref
    ax.imshow(20 * np.log10(m / ref + 1e-12), cmap="gray", vmin=floor_db, vmax=0,
              aspect="auto", extent=[0, x.shape[0], depth_m[-1] * 1e3, depth_m[0] * 1e3])
    ax.set_xlabel("element")
    ax.set_ylabel("depth (mm)")
    if title:
        ax.set_title(title)

# element positions; (x,y) position of every element in meters
pitch_x = cfg["element_pitch_x_m"]
pitch_y = cfg["element_pitch_y_m"]

x_lat_positions = (np.arange(n_el) - (n_el - 1) / 2) * pitch_x
# assuming rows are a flat physical row of elements (needs to be verified)
y_elevation_positions = (np.arange(n_rows) - (n_rows - 1) / 2) * pitch_y

gx, gy = np.meshgrid(x_lat_positions, y_elevation_positions)
element_positions = np.stack([gx, gy], axis=-1)


# remove clutter (static/slow moving tissue)
def remove_clutter(block, lag):
    # (f, ...), returns (f - lag, ...)
    # lag is essentially a bubble speed filter...
    return block[lag:] - block[:-lag]

# block = iq[:, 0, 4] # angle 0 row 4
block = iq[:, 0, 4, :, n_skip:]   # (240, 134, 115): angle 0, row 4, empty samples cropped

def detection_score(diffs):
    # takes diff array and outputs a probability of a bubble existing
    # d is essentially contributed by bubble + noise + small leftover tissue
    magnitudes = np.abs(diffs)
    return magnitudes / np.maximum(np.median(magnitudes, axis=0), 1e-12)

def motion_frames(score, threshold=4, max_frac=0.02):
   return (score > threshold).mean(axis=(1, 2)) > max_frac

d = remove_clutter(block, 1)
score = detection_score(d)
print(score.shape, score.dtype, "finite:", np.isfinite(score).all())
print("median score:", np.median(score))             # should be exactly ~1

moving = motion_frames(score)
kept = np.flatnonzero(~moving)     # original frame indices of clean frames
score_kept = score[kept]
print("rejected", moving.sum(), "of", len(moving), "frames")
for t in [2, 3, 4, 5]:
    print(f"t={t}  measured {np.mean(score_kept > t):.2e}  predicted {2.0 ** -(t**2):.2e}")

# tail vs the Rayleigh prediction 2^(-t^2)
for t in [2, 3, 4, 5]:
    print(f"t={t}  measured {np.mean(score > t):.2e}  predicted {2.0 ** -(t**2):.2e}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.hist(score.ravel(), bins=200, range=(0, 10), log=True)
ax1.set_xlabel("score")
ax2.imshow(score[100].T, cmap="gray", vmin=0, vmax=10, aspect="auto",
           extent=[0, n_el, depth_m[-1] * 1e3, depth_m[0] * 1e3])
ax2.set_xlabel("element")
ax2.set_ylabel("depth (mm)")
plt.show()
# 1. integer data?
print("integer-valued:", np.all(block.real == np.round(block.real)) and np.all(block.imag == np.round(block.imag)))
bg = np.median(np.abs(d), axis=0)
print("background percentiles (1, 10, 50):", np.percentile(bg, [1, 10, 50]))

# 2. top rows
print("background by sample, first 5 rows:", bg[:, :5].mean(axis=0))

# 3. does the background change over time?
frac = (score > 4).mean(axis=(1, 2))          # fraction of pixels above 4, per frame
plt.plot(np.arange(len(frac)) / cfg["frame_rate_hz"], frac)
plt.xlabel("time (s)")
plt.ylabel("fraction of pixels with score > 4")
plt.show()
hits = score_kept > 5                              # (F_kept, E, S)
bg = np.median(np.abs(d), axis=0)                  # (E, S), same background the score used

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
ax1.imshow(hits.sum(axis=0).T, cmap="magma", aspect="auto",
           extent=[0, n_el, depth_m[-1] * 1e3, depth_m[0] * 1e3])
ax1.set_title("how often each pixel scores > 5")
ax1.set_xlabel("element")
ax1.set_ylabel("depth (mm)")

ax2.plot(depth_m * 1e3, hits.mean(axis=(0, 1)))
ax2.set_xlabel("depth (mm)")
ax2.set_title("hit rate by depth")

levels = np.unique(np.round(bg, 2))[:8]
rates = [hits[:, np.isclose(bg, lv, atol=0.01)].mean() for lv in levels]
ax3.bar([f"{lv:.2f}" for lv in levels], rates)
ax3.set_xlabel("background (counts)")
ax3.set_title("hit rate by background level")
plt.show()
band = (depth_m > 0.017) & (depth_m < 0.021)      # around the 18 mm arch
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.imshow(score[100].T, cmap="gray", vmin=0, vmax=4, aspect="auto",
           extent=[0, n_el, depth_m[-1] * 1e3, depth_m[0] * 1e3])
ax2.plot(score[100][:, band].max(axis=1))
ax2.axhline(5, color="r", lw=0.5)
ax2.set_xlabel("element")
ax2.set_ylabel("max score in 17-21 mm")
plt.show()
