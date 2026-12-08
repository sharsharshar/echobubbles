# pull small pieces of mach's beamformed output out of the 444 gb reference file
# reads only the needed byte ranges over http, skips outputs that already exist

import os
import sys
import time
import urllib.request

import h5py
import numpy as np

from remote_h5 import HEADERS, REFERENCE_URL, HTTPRangeFile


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


def fetch_full(path, acq, frames_per_request=8):
    # a whole acquisition, every plane of every frame (2 GB). the data sits in one run in the remote file,
    # so this streams it straight to disk a few frames at a time instead of going through the block cache
    if os.path.exists(path):
        print(f"{path} exists, skipping")
        return
    r = h5py.File(HTTPRangeFile(REFERENCE_URL), "r")
    g = r[f"acquisitions/{acq}/meta"]
    ds = g["compound_image"]
    start, frame_bytes = ds.id.get_offset(), ds[0].nbytes
    assert start is not None and ds.id.get_storage_size() == frame_bytes * len(ds), "expected one contiguous run"
    tmp = path + ".part"
    t0 = time.time()
    with h5py.File(tmp, "w") as out:
        out.attrs.update(r.attrs)
        out.attrs["acq"] = acq
        local = out.create_dataset("compound_image", shape=ds.shape, dtype=ds.dtype)  # (F, Y, Z, X) complex64
        for k in "xyz":
            out[f"grid/{k}"] = g[f"grid/{k}"][()]                                    # (Z, Y, X) meters
        for f0 in range(0, len(ds), frames_per_request):
            f1 = min(f0 + frames_per_request, len(ds))
            rng = f"bytes={start + f0 * frame_bytes}-{start + f1 * frame_bytes - 1}"
            with urllib.request.urlopen(urllib.request.Request(REFERENCE_URL, headers={**HEADERS, "Range": rng})) as resp:
                local[f0:f1] = np.frombuffer(resp.read(), dtype=ds.dtype).reshape(f1 - f0, *ds.shape[1:])
            print(f"\r{path}: frame {f1} of {len(ds)}, {f1 * frame_bytes / 1e6 / (time.time() - t0):.0f} MB/s", end="", flush=True)
    os.replace(tmp, path)
    print(f"\n{path}: {len(ds) * frame_bytes / 1e9:.1f} GB in {time.time() - t0:.0f} s")


# python fetch_reference.py full 0 80   ->  whole acquisitions 0 and 80, for 3d comparisons with their pipeline
if len(sys.argv) > 1 and sys.argv[1] == "full":
    for acq in sys.argv[2:]:
        fetch_full(f"reference_full_acq{int(acq)}.h5", int(acq))
    sys.exit()

# every plane of a few frames of acq 0, for checking the beamformer
fetch("reference_slice.h5", 0, slice(99, 102), list(range(25)), block_size=1 << 20)

# y = 0 plane of every frame, for clutter filter work, spread across the recording
# (each frame's plane is a separate 339 kB run, so small blocks keep the download close to the data size)
for acq in [0, 40, 80, 120, 160, 200]:
    fetch(f"reference_y0_acq{acq}.h5", acq, slice(None), [12], block_size=1 << 16)
