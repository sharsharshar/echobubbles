# why does the sliding svd filter score lower than their batch one, and much lower on some acquisitions?
#   python filter_study.py 80 0     (needs reference_full_acq80.h5 etc, ~10 min per acquisition)
# our beamformed frames and our detector throughout, only the clutter filter changes, scored against their tracks
import sys

from vs_reference import *

startup = 40


def gram_of(images):
    M = cp.asarray(images)
    g = cp.zeros((len(M), len(M)), dtype=cp.complex128)
    for i in range(0, M.shape[1], 50_000):
        m = M[:, i:i + 50_000].astype(cp.complex128)
        g += m @ m.conj().T
    return cp.asnumpy(g)


def block_filter(images, G, size, cut, shape):
    # one decomposition per block of `size` frames, drop the `cut` strongest components, every frame of the block read out
    out = np.zeros((len(images), *shape(images[0]).shape), dtype=np.float32)
    for lo in range(0, len(images), size):
        hi = min(lo + size, len(images))
        if hi - lo < 16:
            lo = hi - 16
        ev, u = np.linalg.eigh(G[lo:hi, lo:hi])
        keep = u[:, np.argsort(ev)[::-1][max(1, round(cut * (hi - lo) / size)):]]
        proj = keep @ keep.conj().T
        for k in range(lo, hi):
            out[k] = shape(np.abs(proj[k - lo] @ images[lo:hi]))
    return out


def sliding_filter(images, G, n, cut, back, shape):
    # a fresh decomposition for every frame: window of n frames, frame k sits `back` frames from its newest end
    out = np.zeros((len(images), *shape(images[0]).shape), dtype=np.float32)
    for k in range(len(images)):
        hi = min(k + back + 1, len(images))
        lo = max(0, hi - n)
        if hi - lo < 24:
            continue
        ev, u = np.linalg.eigh(G[lo:hi, lo:hi])
        keep = u[:, np.argsort(ev)[::-1][max(1, round(cut * (hi - lo) / n)):]]
        out[k] = shape(np.abs((keep[k - lo] @ keep.conj().T) @ images[lo:hi]))
    return out


def tracks_from(mag):
    q = Pipeline()
    dets = []
    for k in range(len(mag)):
        g = cp.asarray(mag[k])
        pk = q.detect(g)
        dets.append(q.centroid(g, pk) if k >= startup and len(pk) else np.empty((0, 3)))
    return after(track(dets), startup)


for acq in [int(a) for a in sys.argv[1:]]:
    ref = after(their_tracks(f"reference_full_acq{acq}.h5")[0], startup)
    raw = f[f"acquisitions/{acq}/iq_frames"][()]
    p = Pipeline()
    images = []
    for k in range(len(raw)):
        p.step(raw[k])
        images.append(cp.asnumpy(p.img_hist[k % p.n]))
    images = np.array(images)
    shape = lambda v: np.ascontiguousarray(v.reshape(p.coarse_shape).transpose(2, 0, 1))
    G = gram_of(images)
    print(f"\n===== acq {acq}, {len(ref)} of their tracks. our beamformed frames, our causal detector, only the filter changes")
    print("  filter                                                  tracks  finds theirs  its points near theirs")
    rows = [("one decomposition of all 240 frames, remove 13", lambda: block_filter(images, G, 240, 13, shape)),
            ("one decomposition of all 240 frames, remove 24 (theirs)", lambda: block_filter(images, G, 240, 24, shape)),
            ("one decomposition of all 240 frames, remove 36", lambda: block_filter(images, G, 240, 36, shape)),
            ("blocks of 120 frames, remove 12", lambda: block_filter(images, G, 120, 12, shape)),
            ("blocks of 120 frames, remove 24", lambda: block_filter(images, G, 120, 24, shape)),
            ("blocks of 64 frames, remove 6", lambda: block_filter(images, G, 64, 6, shape)),
            ("blocks of 64 frames, remove 13", lambda: block_filter(images, G, 64, 13, shape)),
            ("every frame: 64-frame window, newest frame, remove 13 (ours)", lambda: sliding_filter(images, G, 64, 13, 0, shape)),
            ("every frame: 64-frame window, middle frame, remove 13", lambda: sliding_filter(images, G, 64, 13, 32, shape)),
            ("every frame: 64-frame window, middle frame, remove 6", lambda: sliding_filter(images, G, 64, 6, 32, shape)),
            ("every frame: 120-frame window, middle frame, remove 12", lambda: sliding_filter(images, G, 120, 12, 60, shape)),
            ("every frame: 120-frame window, newest frame, remove 12", lambda: sliding_filter(images, G, 120, 12, 0, shape)),
            ("every frame: 240-frame window, newest frame, remove 24", lambda: sliding_filter(images, G, 240, 24, 0, shape))]
    for name, fn in rows:
        T = tracks_from(fn())
        print(f"  {name:60s} {len(T):4d}      {near(ref, T):4.0%}          {near(T, ref):4.0%}", flush=True)
