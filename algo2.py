import h5py
import numpy as np
import matplotlib.pyplot as plt

f = h5py.File("sample_ultratrace.h5", "r")
cfg = dict(f["config"].attrs)
iq = f["acquisitions/0/iq_frames"]

n_frames, n_ang, n_rows, n_el, n_s = iq.shape
c = cfg["speed_of_sound_m_s"]
dz = c / (2 * cfg["sampling_rate_hz"])
depth_m = cfg["start_depth_m"] + np.arange(n_s) * dz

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

block = iq[:, 0, 4] # angle 0 row 4


def detection_score(diffs):
    # takes diff array and outputs a probability of a bubble existing
    # d is essentially contributed by bubble + noise + small leftover tissue
