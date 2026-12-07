# pull small pieces of mach's beamformed output out of the 444 gb reference file
# reads only the needed byte ranges over http, skips outputs that already exist

import os

import h5py

from remote_h5 import REFERENCE_URL, HTTPRangeFile


def fetch(path, acq, frames, planes, block_size):
    if os.path.exists(path):
        print(f"{path} exists, skipping")
        return
    src = HTTPRangeFile(REFERENCE_URL, block_size=block_size)
    r = h5py.File(src, "r")
    g = r[f"acquisitions/{acq}/meta"]
    tmp = path + ".part"  # only renamed once complete, so an interrupted run doesn't look finished
    with h5py.File(tmp, "w") as out:
        out.attrs.update(r.attrs)
        out.attrs["acq"] = acq
        out.attrs["frame_start"] = frames.start or 0
        out.attrs["planes"] = planes
        out["compound_image"] = g["compound_image"][frames, planes]  # (F, Y, Z, X) complex64
        for k in "xyz":
            out[f"grid/{k}"] = g[f"grid/{k}"][:, planes]             # (Z, Y, X) meters
    os.replace(tmp, path)
    print(f"{path}: fetched {src.bytes_fetched / 1e6:.0f} MB")


# every plane of a few frames of acq 0, for checking the beamformer
fetch("reference_slice.h5", 0, slice(99, 102), list(range(25)), block_size=1 << 20)

# y = 0 plane of every frame, for clutter filter work, spread across the recording
# (each frame's plane is a separate 339 kB run, so small blocks keep the download close to the data size)
for acq in [0, 40, 80, 120, 160, 200]:
    fetch(f"reference_y0_acq{acq}.h5", acq, slice(None), [12], block_size=1 << 16)
