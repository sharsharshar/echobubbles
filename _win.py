# scratch: newest-frame window vs longer windows with the frame held back, real pipeline, 4 acquisitions
from vs_reference import *

lo_f, hi_f = 64, 179   # frames every variant can output: after warm-up, and before the longest delay runs out of data


def clip(T):
    out = []
    for t in T:
        m = (t["frames"] >= lo_f) & (t["frames"] <= hi_f)
        if m.sum() >= 2:
            out.append(dict(positions=t["positions"][m], frames=t["frames"][m], length=int(m.sum())))
    return out


def run(raw, **kw):
    p = Pipeline(**kw)
    dets = [np.empty((0, 3))] * len(raw)
    for k in range(len(raw)):
        d = p.step(raw[k])
        if p.frame_out >= 40:
            dets[p.frame_out] = d
    return clip(track(dets))


variants = [("64 frames, newest, remove 13 (current)", dict()),
            ("64 frames, middle, remove 13", dict(delay=32)),
            ("64 frames, middle, remove 6", dict(c=6, delay=32)),
            ("120 frames, newest, remove 12", dict(n=120, c=12)),
            ("120 frames, 16 back, remove 12", dict(n=120, c=12, delay=16)),
            ("120 frames, 30 back, remove 12", dict(n=120, c=12, delay=30)),
            ("120 frames, middle, remove 12", dict(n=120, c=12, delay=60)),
            ("120 frames, middle, remove 9", dict(n=120, c=9, delay=60)),
            ("120 frames, middle, remove 16", dict(n=120, c=16, delay=60)),
            ("120 frames, middle, remove 24", dict(n=120, c=24, delay=60))]
acqs = [0, 80, 120, 200]
res = {name: [] for name, _ in variants}
for acq in acqs:
    ref = clip(their_tracks(f"reference_full_acq{acq}.h5")[0])
    raw = f[f"acquisitions/{acq}/iq_frames"][()]
    for name, kw in variants:
        T = run(raw, **kw)
        res[name].append((T, ref))
    print("acq", acq, "done", flush=True)

pts = lambda X: sum(t["length"] for t in X)
print(f"\nframes {lo_f}-{hi_f}, 13 planes. each cell: finds their track points / its points near theirs")
print(f"{'window, frame cleaned, components':40s} delay    " + "   ".join(f"acq {a:<8d}" for a in acqs) + "   all four      tracks")
for name, kw in variants:
    rs = res[name]
    cells = "   ".join(f"{near(r, T):4.0%} / {near(T, r):4.0%}" for T, r in rs)
    found = sum(near(r, T) * pts(r) for T, r in rs) / sum(pts(r) for _, r in rs)
    agree = sum(near(T, r) * pts(T) for T, r in rs) / max(sum(pts(T) for T, _ in rs), 1)
    print(f"{name:40s} {kw.get('delay', 0) / fr * 1e3:4.0f} ms  {cells}   {found:4.0%} / {agree:4.0%}   {sum(len(T) for T, _ in rs):5d}")
print(f"{'their pipeline':40s}                                                                                    {sum(len(r) for _, r in res[variants[0][0]]):5d}")
