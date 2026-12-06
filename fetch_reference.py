# pull a few frames of mach's beamformed output for acq 0 out of the 444 gb reference file
# reads only the needed byte ranges over http

import h5py

from remote_h5 import REFERENCE_URL, HTTPRangeFile

acq, frames = 0, slice(99, 102)

src = HTTPRangeFile(REFERENCE_URL)
r = h5py.File(src, "r")
g = r[f"acquisitions/{acq}/meta"]
with h5py.File("reference_slice.h5", "w") as out:
    out.attrs.update(r.attrs)
    out.attrs["acq"] = acq
    out.attrs["frame_start"] = frames.start
    out["compound_image"] = g["compound_image"][frames]  # (3, 25, 154, 275) complex64
    for k in "xyz":
        out[f"grid/{k}"] = g[f"grid/{k}"][()]             # (154, 25, 275) meters
print(f"fetched {src.bytes_fetched / 1e6:.0f} MB, saved reference_slice.h5")
