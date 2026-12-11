# our gpu pipeline against their whole pipeline, in 3d
# their side: mach's beamformed volumes (reference_full_acq*.h5, from `python fetch_reference.py full 0`)
# -> their adaptive svd -> their detector -> their tracker, with the settings their README recommends.
# our side: raw channel data -> pipeline.py -> their tracker.
# this is their result, not physical truth: nobody knows where the bubbles really were

import sys
from glob import glob

from scipy.spatial import cKDTree
from ultratrace_ulm.svd import filter_svd_3d, spectral_centroid_cutoff
from ultratrace_ulm.tracking import compute_zscore_knee, detect_batch, indices_to_mm, kalman_tracking_3d, subpixel_localize_3d

from pipeline import *

fr = cfg["frame_rate_hz"]
gate = (0.4, 1.11, 0.4)  # their default gate for this grid: 2 pixels per frame in x, y, z
track = lambda dets: kalman_tracking_3d(dets, max_distance_mm=gate, max_gap=3, min_track_length=5, max_cost=10.0)


def their_svd_magnitude(X, chunk=100_000):
    # filter_svd_3d(method="adaptive") then abs, same formulas, but a slice of voxels at a time:
    # theirs builds several (frames x voxels) complex128 copies, ~14 GB for a full acquisition
    n = len(X)
    M = X.reshape(n, -1)
    gram = np.zeros((n, n), dtype=np.complex128)        # frames against frames
    gram0 = np.zeros((n, n), dtype=np.complex128)       # same with each voxel's mean over frames removed
    for i in range(0, M.shape[1], chunk):
        m = M[:, i:i + chunk].astype(np.complex128)
        gram += m @ m.conj().T
        m -= m.mean(axis=0, keepdims=True)
        gram0 += m @ m.conj().T
    # cutoff: first component whose mean frequency is over 100 hz, else 10% of the frames (their rule)
    ev, u = np.linalg.eigh(gram0)
    u = u[:, np.argsort(ev)[::-1]]
    freqs = np.abs(np.fft.fftfreq(n, d=1 / fr))
    power = np.abs(np.fft.fft(u, axis=0)) ** 2
    power[0] = 0
    centroid = (freqs[:, None] * power).sum(axis=0) / np.maximum(power.sum(axis=0), 1e-300)
    above = np.flatnonzero(centroid > 100.0)
    low = int(above[0]) if len(above) else max(1, round(n * 0.1))
    ev, u = np.linalg.eigh(gram)
    keep = u[:, np.argsort(ev)[::-1][low:]]
    proj = keep @ keep.conj().T
    out = np.empty(M.shape, dtype=np.float32)
    for i in range(0, M.shape[1], chunk):
        out[:, i:i + chunk] = np.abs(proj @ M[:, i:i + chunk].astype(np.complex128))
    return out.reshape(X.shape), low


def their_tracks(path):
    # cached, the svd + detection take a few minutes and ~8 GB
    cache = path.replace("reference_full", "reference_tracks").replace(".h5", ".npz")
    if not glob(cache):
        with h5py.File(path, "r") as r:
            X = r["compound_image"][()]                                        # (F, Y, Z, X)
            gx, gy, gz = [r[f"grid/{k}"][()].transpose(1, 0, 2) * 1e3 for k in "xyz"]  # (Y, Z, X) mm
        mag, low = their_svd_magnitude(X)
        del X
        peaks = detect_batch(mag, sigma_threshold=2.0, min_distance=2, smoothing_sigma=1.0)
        knee_z = compute_zscore_knee(np.concatenate([zs for _, _, zs in peaks]))
        dets = []
        for k, (p, _, zs) in enumerate(peaks):
            sub = subpixel_localize_3d(mag[k], p[zs >= knee_z], "centroid", 5)
            dets.append(indices_to_mm(sub, gx, gy, gz).astype(np.float64))
        T = track(dets)
        np.savez(cache, low=low, knee=knee_z, n_dets=sum(len(d) for d in dets),
                 lengths=[t["length"] for t in T], positions=np.concatenate([t["positions"] for t in T]),
                 frames=np.concatenate([t["frames"] for t in T]))
    c = np.load(cache)
    ends = np.cumsum(c["lengths"])
    T = [dict(positions=c["positions"][e - n:e], frames=c["frames"][e - n:e], length=int(n)) for e, n in zip(ends, c["lengths"])]
    return T, int(c["low"]), float(c["knee"]), int(c["n_dets"])


def near(a, b, r=0.75, dt=3, y_scale=gate[0] / gate[1]):
    # fraction of a's track points with one of b's within r mm in x/z, r / y_scale in y, dt frames
    if not a or not b:
        return 0.0
    scale = np.array([1, y_scale, 1, r / dt])
    P = lambda T: np.concatenate([np.c_[t["positions"], t["frames"]] for t in T]) * scale
    return float((cKDTree(P(b)).query(P(a))[0] <= r).mean())


def after(T, k):
    # only the part of each track from frame k on (our pipeline has nothing before its warm-up)
    out = []
    for t in T:
        m = t["frames"] >= k
        if m.sum() >= 2:
            out.append(dict(positions=t["positions"][m], frames=t["frames"][m], length=int(m.sum())))
    return out


speed = lambda t: np.linalg.norm(t["positions"][-1] - t["positions"][0]) / ((t["frames"][-1] - t["frames"][0]) / fr)

def main():
    if "check" in sys.argv:
        # the sliced svd gives what their function gives (4 planes, small enough for theirs)
        with h5py.File("reference_full_acq0.h5", "r") as r:
            X = r["compound_image"][:, 10:14]
        mine, low = their_svd_magnitude(X, chunk=30_000)
        theirs = np.abs(filter_svd_3d(X, method="adaptive", frame_rate_hz=fr))
        print(f"sliced svd vs filter_svd_3d on 4 planes: cutoff {low} vs {spectral_centroid_cutoff(X.reshape(len(X), -1), fr)}, "
              f"largest difference {np.abs(mine - theirs).max() / theirs.mean():.1e} of the mean")
        sys.exit()

    startup = 40
    ours = {"ours, 25 planes": dict(planes=None), "ours, 13 planes (default)": dict()}
    rows = {name: [] for name in ["their pipeline", *ours]}
    for path in sorted(glob("reference_full_acq*.h5")):
        acq = int(path.split("acq")[1].split(".")[0])
        ref, low, knee_z, n_dets = their_tracks(path)
        print(f"acq {acq}: their svd cut {low} components, knee z {knee_z:.2f}, {n_dets / n_frames:.1f} detections per frame, {len(ref)} tracks", flush=True)
        ref = after(ref, startup)
        rows["their pipeline"].append((ref, ref, n_dets / n_frames))
        raw = f[f"acquisitions/{acq}/iq_frames"][()]
        for name, kw in ours.items():
            p = Pipeline(**kw)
            dets = [p.step(raw[k]) for k in range(len(raw))]
            T = after(track([d if k >= startup else d[:0] for k, d in enumerate(dets)]), startup)
            rows[name].append((T, ref, np.mean([len(d) for d in dets[startup:]])))
            print(f"   {name}: {len(T)} tracks, finds {near(ref, T):.0%} of their track points, {near(T, ref):.0%} of its points near one of theirs", flush=True)

    print(f"\n{len(rows['their pipeline'])} acquisition(s), frames {startup}+      dets/frame  tracks  median mm/s  stationary   finds their track points (strict y)   its points near one of theirs (strict y)")
    for name, rs in rows.items():
        T = [t for tr, *_ in rs for t in tr]
        sp = np.array([speed(t) for t in T])
        n_ref, n_own = sum(t["length"] for _, b, _ in rs for t in b), sum(t["length"] for t in T)
        w = lambda fn, tot: sum(fn(tr, b) for tr, b, _ in rs) / tot
        pts = lambda X: sum(t["length"] for t in X)
        found = w(lambda tr, b: near(b, tr) * pts(b), n_ref)
        found_s = w(lambda tr, b: near(b, tr, y_scale=1) * pts(b), n_ref)
        agree = w(lambda tr, b: near(tr, b) * pts(tr), n_own)
        agree_s = w(lambda tr, b: near(tr, b, y_scale=1) * pts(tr), n_own)
        print(f"  {name:22s}       {np.mean([r[2] for r in rs]):5.1f}    {len(T):5d}     {np.median(sp):6.1f}      {np.mean(sp < 1):5.0%}              {found:5.0%} ({found_s:4.0%})                          {agree:5.0%} ({agree_s:4.0%})")


if __name__ == "__main__":
    main()
