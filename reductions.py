# what does each way of doing less work cost in tracks? (~10 min)
# every variant runs the whole gpu pipeline on the same raw acquisitions, then their tracker.
# tracks are compared with the full version's (25 planes, 0.4 mm grid, every element, 4 angles).
# (13 planes has since become the pipeline's default, so every row here sets planes itself)
# there's no ground truth, so "agrees with the current pipeline" is the measure, and the
# "other set of pixels" row shows how much two equally good runs disagree anyway

import time

from scipy.spatial import cKDTree
from ultratrace_ulm.tracking import kalman_tracking_3d

from pipeline import *

fr = cfg["frame_rate_hz"]
acqs = [0, 40, 80, 120, 160, 200]
gate = (0.4, 1.11, 0.4)  # mm per frame in x, y, z: their default for this grid (2 pixels)
startup = 40             # filter + knee warm-up, nobody gets detections before this

variants = {
    "25 planes, nothing reduced": dict(planes=None),
    "other set of pixels (control)": dict(planes=None, offset=1),
    "13 y planes (every 2nd)": dict(planes=list(range(0, 25, 2))),
    "9 y planes (every 3rd)": dict(planes=list(range(0, 25, 3))),
    "every 2nd element": dict(planes=None, elem_step=2),
    "every 3rd element": dict(planes=None, elem_step=3),
    "2 angles (0 and 3)": dict(planes=None, angles=[0, 3]),
    "2 angles (1 and 2)": dict(planes=None, angles=[1, 2]),
    "0.6 mm grid": dict(planes=None, step=3),
}


def run(raw, **kw):
    p = Pipeline(**kw)
    dets, times = [], []
    for k in range(len(raw)):
        cp.cuda.Device().synchronize()
        start = time.perf_counter()
        dets.append(p.step(raw[k]))
        cp.cuda.Device().synchronize()
        times.append(time.perf_counter() - start)
    dets = [d if k >= startup else d[:0] for k, d in enumerate(dets)]
    tracks = kalman_tracking_3d(dets, max_distance_mm=gate, max_gap=3, min_track_length=5, max_cost=10)
    return tracks, np.mean([len(d) for d in dets[100:]]), np.mean(times[100:]), len(p.coarse_pts)


def near(a, b, r=0.75, dt=3):
    # fraction of a's track points with one of b's within ~r mm in x/z, ~2 mm in y (planes are far apart), ~dt frames
    if not a or not b:
        return 0.0
    scale = np.array([1, gate[0] / gate[1], 1, r / dt])
    P = lambda T: np.concatenate([np.c_[t["positions"], t["frames"]] for t in T]) * scale
    return float((cKDTree(P(b)).query(P(a))[0] <= r).mean())


speed = lambda t: np.linalg.norm(t["positions"][-1] - t["positions"][0]) / ((t["frames"][-1] - t["frames"][0]) / fr)

rows = {name: [] for name in variants}
for acq in acqs:
    raw = f[f"acquisitions/{acq}/iq_frames"][()]
    base = None
    for name, kw in variants.items():
        tracks, n_det, t_frame, n_pts = run(raw, **kw)
        base = tracks if base is None else base
        rows[name].append((tracks, base, n_det, t_frame, n_pts))
    print(f"acq {acq} done", flush=True)

print(f"\n{len(acqs)} acquisitions{'':20s} points  ms/frame  dets/frame  tracks  median mm/s  stationary  finds current's  agrees with current")
for name, rs in rows.items():
    ours = [t for tr, *_ in rs for t in tr]
    sp = np.array([speed(t) for t in ours])
    n_ours, n_base = sum(t["length"] for t in ours), sum(t["length"] for _, b, *_ in rs for t in b)
    found = sum(near(b, tr) * sum(t["length"] for t in b) for tr, b, *_ in rs) / n_base
    agrees = sum(near(tr, b) * sum(t["length"] for t in tr) for tr, b, *_ in rs) / max(n_ours, 1)
    print(f"  {name:30s} {rs[0][4]:7d}   {np.mean([r[3] for r in rs]) * 1e3:6.2f}     {np.mean([r[2] for r in rs]):5.1f}    {len(ours):5d}     {np.median(sp):6.1f}      {np.mean(sp < 1):5.0%}        {found:5.0%}              {agrees:5.0%}")
