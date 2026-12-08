# the honest score: acquisitions nobody has looked at while choosing settings
#   python heldout.py        (first run downloads 2 GB per acquisition and takes ~6 min each for their side)
# six acquisitions picked at random (fixed seed) from the 216, leaving out every one used so far.
# for each: our beamformed volume against mach's, and our tracks against the tracks their code makes from mach's volumes.
# DON'T tune anything against these. if that happens they stop being a fair test: change the seed and say so

import os
import subprocess
import sys

from vs_reference import *

used_for_tuning = {0, 40, 80, 120, 160, 200}
rng = np.random.default_rng(2026)
acqs = sorted(int(a) for a in rng.choice([a for a in range(216) if a not in used_for_tuning], size=6, replace=False))
startup = 40
ours = {"ours, default": dict(), "ours, exact svd-matrix update": dict(exact_gram=True)}


def main():
    missing = [str(a) for a in acqs if not os.path.exists(f"reference_full_acq{a}.h5")]
    if missing:
        subprocess.run([sys.executable, "fetch_reference.py", "full", *missing], check=True)

    def corr(a, b):
        m = (np.abs(a) > 0) & (np.abs(b) > 0)
        return abs(np.vdot(a[m], b[m])) / (np.linalg.norm(a[m]) * np.linalg.norm(b[m]))

    full = Pipeline(planes=None)  # only for its fine grid = their grid
    rows = {name: [] for name in ["their pipeline", *ours]}
    print(f"held-out acquisitions: {acqs}")
    for acq in acqs:
        path = f"reference_full_acq{acq}.h5"
        raw = f[f"acquisitions/{acq}/iq_frames"][()]
        with h5py.File(path, "r") as r:
            mach = r["compound_image"][100]                                       # (Y, Z, X)
        frame = preprocess(cp.asarray(raw[100])[None], cfg, xp=cp)[0]
        img = cp.asnumpy(das_triton(frame, full.fine_pts, full.fine_ttx)).reshape(full.nz, full.ny, full.nx).transpose(1, 0, 2)
        ref, low, knee_z, n_dets = their_tracks(path)
        line = f"acq {acq:3d}: beamformed volume vs mach's {corr(img, mach):.4f} | their pipeline {len(ref)} tracks"
        ref = after(ref, startup)
        rows["their pipeline"].append((ref, ref))
        for name, kw in ours.items():
            p = Pipeline(**kw)
            dets = [p.step(raw[k]) for k in range(len(raw))]
            T = after(track([d if k >= startup else d[:0] for k, d in enumerate(dets)]), startup)
            rows[name].append((T, ref))
            line += f" | {name}: {len(T)} tracks, finds {near(ref, T):.0%}, {near(T, ref):.0%} near theirs"
        print(line, flush=True)

    pts = lambda X: sum(t["length"] for t in X)
    print(f"\n{len(acqs)} held-out acquisitions, frames {startup}+   tracks  median mm/s   finds their track points   its points near theirs")
    for name, rs in rows.items():
        T = [t for tr, _ in rs for t in tr]
        sp = np.array([speed(t) for t in T])
        found = sum(near(r, tr) * pts(r) for tr, r in rs) / sum(pts(r) for _, r in rs)
        agree = sum(near(tr, r) * pts(tr) for tr, r in rs) / max(pts(T), 1)
        print(f"  {name:32s}         {len(T):5d}     {np.median(sp):6.1f}              {found:4.0%}                     {agree:4.0%}")
    print("for comparison, the four acquisitions settings were chosen on: finds 62%, 75% near theirs")


if __name__ == "__main__":
    main()
