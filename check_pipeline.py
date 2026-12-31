# pipeline.py checked against the cpu chain, then timed
#   python check_pipeline.py 2d   one plane: same detections as algo.py on the same images? tracks vs their pipeline (~3 min)
#   python check_pipeline.py 3d   the default 13 planes: time per stage and end to end
#   python check_pipeline.py live with tracking, frames in page-locked memory: as fast as possible, then at the scanner's rate (~7 min).
#                                 "live 5" does the second part five times (~15 min). adds to sweeps/live.csv and live_paced.csv
#   python check_pipeline.py long 10 minutes at the scanner's rate with the gpu's temperature, and how much slower the hot
#                                 laptop is afterwards (~13 min). "long 5": 5 minutes. writes sweeps/live_long.csv
import sys
import time

from scipy.spatial import cKDTree
from ultratrace_ulm.svd import filtered_magnitude
from ultratrace_ulm.tracking import compute_zscore_knee, detect_batch, kalman_tracking_3d

from pipeline import *

fr = cfg["frame_rate_hz"]
startup = 24


def find_tracks(dets, gate=(0.4, 0.4, 0.4)):
    dets = [d if k >= startup else d[:0] for k, d in enumerate(dets)]
    return kalman_tracking_3d(dets, max_distance_mm=gate, max_gap=3, min_track_length=5, max_cost=10.0)


def near(a, b, r=0.5, dt=3):
    if not a or not b:
        return 0.0
    P = lambda T: np.concatenate([np.c_[t["positions"], t["frames"] * (r / dt)] for t in T])
    return float((cKDTree(P(b)).query(P(a))[0] <= 1.5 * r).mean())


speed = lambda t: np.linalg.norm(t["positions"][-1] - t["positions"][0]) / ((t["frames"][-1] - t["frames"][0]) / fr)

if "2d" in sys.argv:
    # one plane, so the cpu chain can keep up as a reference
    # without the default's shortcuts, and with algo.py's fixed filter and background, so this stays a strict check
    strict = dict(planes=[12], exact_gram=True, gram_step=1, knee_every=1, floor=None, depth_mm=None, knee_scale=1)
    p = Pipeline(refine=True, **strict)  # refined, so positions can be compared with algo.refine_patch
    q = Pipeline(**strict)               # coarse only
    gpu_dets, gpu_coarse, images = [], [], []
    for k in range(n_frames):
        gpu_dets.append(p.step(iq_raw[k]))
        gpu_coarse.append(q.step(iq_raw[k]))
        images.append(cp.asnumpy(p.img_hist[k % p.n]))
    images = np.array(images).reshape(n_frames, *p.coarse_shape).transpose(0, 3, 1, 2)  # (F, Zc, Xc, 1) -> (F, 1, Zc, Xc)
    x, y, z = p.x, p.y, p.z

    # weights: streaming gram vs algo.svd_weights on the same images
    W = svd_weights(images)
    mag = np.abs(np.stack([apply_weights(images, W, k) for k in range(n_frames)])).astype(np.float32)
    cpu_coarse = detect(mag, x[::2], y, z[::2], sigma=0.5, min_distance=1, window=3, min_peaks=250)
    n_gpu, n_cpu = sum(len(d) for d in gpu_dets), sum(len(d) for d in cpu_coarse)
    same = sum(len(a) == len(b) for a, b in zip(gpu_dets, cpu_coarse))
    print(f"detections: gpu {n_gpu}, cpu chain on the same images {n_cpu}; frames with the same count: {same} of {n_frames}", flush=True)

    worst = max(np.abs(a - b).max() for a, b in zip(gpu_coarse, cpu_coarse) if len(a) and len(a) == len(b))
    print(f"coarse-only positions, gpu vs cpu: {sum(len(d) for d in gpu_coarse)} detections, largest difference {worst * 1e3:.2f} um")

    dist_coarse, dist_ref = [], []
    for k in range(n_frames):
        if not len(cpu_coarse[k]) or not len(gpu_dets[k]):
            continue
        ch = apply_weights(iq, W, k).astype(np.complex64)
        cpu_ref = np.array([refine_patch(ch, q, x, z) for q in cpu_coarse[k]])
        dist_coarse += cKDTree(cpu_coarse[k]).query(gpu_dets[k])[0].tolist()
        dist_ref += cKDTree(cpu_ref).query(gpu_dets[k])[0].tolist()
    dc, dr = np.array(dist_coarse) * 1e3, np.array(dist_ref) * 1e3
    print(f"gpu refined vs cpu coarse centroid: median {np.median(dc):.0f} um, 90th {np.percentile(dc, 90):.0f} um")
    print(f"gpu refined vs cpu refined:         median {np.median(dr):.1f} um, 90th {np.percentile(dr, 90):.1f} um, max {dr.max():.0f} um, over 50 um: {(dr > 50).sum()} of {len(dr)}")

    # tracks against their pipeline on mach's full-resolution images of the same plane
    r0 = h5py.File("reference_y0_acq0.h5", "r")
    X = r0["compound_image"][()]
    ref_mag = filtered_magnitude(X, method="adaptive", frame_rate_hz=fr)
    pk = detect_batch(ref_mag, 2.0, 2, 1.0)
    th = compute_zscore_knee(np.concatenate([zs for _, _, zs in pk]))
    ref_tr = find_tracks([localize(ref_mag[k], q[zs >= th], x, y, z) for k, (q, _, zs) in enumerate(pk)])
    mach_coarse = X[:, :, ::2, ::2]
    cpu_mach = find_tracks(detect(np.abs(sliding_svd(mach_coarse)).astype(np.float32), x[::2], y, z[::2], sigma=0.5, min_distance=1, window=3, min_peaks=250))
    print(f"\nacq 0, y = 0 plane            tracks  median mm/s  ref track points found  its points near a ref track")
    for name, tr in [("their pipeline (reference)", ref_tr), ("cpu chain on mach's images", cpu_mach),
                     ("gpu pipeline, coarse only", find_tracks(gpu_coarse)), ("gpu pipeline, refined", find_tracks(gpu_dets))]:
        sp = np.array([speed(t) for t in tr])
        print(f"  {name:28s} {len(tr):4d}     {np.median(sp):6.1f}        {near(ref_tr, tr):5.0%}                  {near(tr, ref_tr):5.0%}")

if "3d" in sys.argv:
    for refine in [False, True]:
        p = Pipeline(refine=refine, profile=True)
        dets = [p.step(iq_raw[k]) for k in range(n_frames)]
        steady = n_frames - 80
        p.times = {}
        for k in range(80):  # second pass over some frames just for steady-state timings (history is full, kernels compiled)
            p.step(iq_raw[k])
        print(f"\n3d, coarse grid (z, x, y) = {p.coarse_shape}, refine={refine}: {np.mean([len(d) for d in dets[100:]]):.0f} detections per frame")
        for name, t in p.times.items():
            print(f"  {name:24s} {t / 80 * 1e3:7.2f} ms")
        print(f"  {'sum':24s} {sum(p.times.values()) / 80 * 1e3:7.2f} ms")

        q = Pipeline(refine=refine)
        for k in range(100):
            q.step(iq_raw[k])
        per_frame = []
        for k in range(100, n_frames):
            cp.cuda.Device().synchronize()
            t0_ = time.perf_counter()
            q.step(iq_raw[k])
            cp.cuda.Device().synchronize()
            per_frame.append(time.perf_counter() - t0_)
        per = np.mean(per_frame)
        print(f"  end to end, no profiling:  {per * 1e3:.2f} ms per frame = {1 / per:.0f} fps (need {fr:.0f})")
        print(f"  slowest frame {np.max(per_frame) * 1e3:.1f} ms, 99th pct {np.percentile(per_frame, 99) * 1e3:.1f} ms")

        q = Pipeline(refine=refine)
        ahead, done = [], []
        for k in range(n_frames):
            ahead.append(q.step_ahead(iq_raw[k]))
            done.append(time.perf_counter())
        ahead = ahead[1:] + [q.step_ahead(None)]
        per_frame = np.diff(done)[100:]
        same = all(np.array_equal(a, b) for a, b in zip(ahead, dets))
        print(f"  overlapped (step_ahead):   {per_frame.mean() * 1e3:.2f} ms per frame = {1 / per_frame.mean():.0f} fps, "
              f"99th pct {np.percentile(per_frame, 99) * 1e3:.1f} ms, same detections as step: {same}")
        if refine:
            t0_ = time.perf_counter()
            tr = find_tracks(dets, gate=(0.4, 1.11, 0.4))
            t_track = time.perf_counter() - t0_
            sp = np.array([speed(t) for t in tr])
            print(f"  their tracker on all frames: {len(tr)} tracks, median {np.median(sp):.1f} mm/s, {np.mean(sp < 1):.0%} stationary, {t_track / n_frames * 1e3:.2f} ms per frame")
    print(f"gpu memory: {cp.get_default_memory_pool().used_bytes() / 1e6:.0f} MB in use")

if "live" in sys.argv or "long" in sys.argv:
    import csv

    from bench_versions import cool, power_plan
    from tracker import Tracker, TrackerProcess

    when, rows = time.strftime("%Y-%m-%d %H:%M"), {}
    pin = cupyx.empty_pinned(iq_raw.shape, iq_raw.dtype)
    pin[...] = iq_raw
    warm, now = 240, time.perf_counter

    def live(seconds, own_process, even=False, paced=False):
        # -> ms from one frame's tracks to the next one's, ms from a frame existing to its tracks, number of tracks,
        #    clock time of the first frame that counts
        p, t = Pipeline(), TrackerProcess() if own_process else Tracker()
        if even:
            p.pieces = [(len(p.zc) * k // 4, len(p.zc) * (k + 1) // 4) for k in range(4)]
        ready, k, start = [], 0, now()
        while k < warm or now() - start < seconds:
            if k == warm:
                start = now()
            while paced and k > warm and now() < start + (k - warm) / fr:
                pass
            d = p.step_ahead(pin[k % n_frames])
            if d is not None:  # the frame before this one
                t.update(d)
                ready.append(now())
            k += 1
        began = time.time() - (now() - start)
        tracks = t.finish()
        ready = np.array(t.ready if own_process else ready)
        return np.diff(ready[warm:]) * 1e3, (ready[warm:] - start - np.arange(len(ready) - warm) / fr) * 1e3, len(tracks), began

if "live" in sys.argv:
    # tracker in the loop or in its own process, step_ahead's pieces as they are or all the same size (as before 2026-12-30)
    ways = {"even pieces, tracker in the loop": (False, True), "tracker in the loop": (False, False),
            "even pieces, tracker in its own process": (True, True), "tracker in its own process": (True, False)}
    ms, temps = {name: [] for name in ways}, {name: [] for name in ways}
    for name in ways:  # compiles
        live(0.1, *ways[name])
    for r in range(4):  # every other round backwards, so heat and slow spells hit them alike
        for name in list(ways)[::1 if r % 2 == 0 else -1]:
            temps[name].append(cool())
            ms[name].append(live(4, *ways[name])[0])
    print("\nas fast as possible, 4 passes of 4 s each, cooled down before each")
    for name, passes in ms.items():
        m, every = [x.mean() for x in passes], np.concatenate(passes)
        rows[name] = [f"{v:.2f}" for v in (np.mean(m), min(m), max(m))] + [f"{np.percentile(every, q):.1f}" for q in (95, 99, 0, 100)] + [f"{max(temps[name]):.0f}"]
        print(f"  {name:42s} {np.mean(m):.2f} ms per frame = {1e3 / np.mean(m):.0f} fps, passes {min(m):.2f} to {max(m):.2f}, "
              f"95th pct {np.percentile(every, 95):.1f}, 99th {np.percentile(every, 99):.1f}, best {every.min():.1f}, worst {every.max():.1f}, "
              f"started at {min(temps[name]):.0f} to {max(temps[name]):.0f} C")
    runs = int(next((a for a in sys.argv[1:] if a.isdigit()), 1))
    stats = lambda x: (np.mean(x), np.median(x), np.percentile(x, 95), np.percentile(x, 99), np.max(x))
    paced, late = [], {"tracker in the loop": [], "tracker in its own process": []}
    for r in range(runs):
        for name in list(late)[::1 if r % 2 == 0 else -1]:
            late[name].append(live(60, *ways[name], paced=True)[1])
            paced.append([when, name, r + 1, 60, *(f"{v:.1f}" for v in (*stats(late[name][-1]), np.median(late[name][-1][-222:]), late[name][-1].min()))])
    print(f"\nframes at {fr:.0f} per second for 60 s, ms from a frame to its tracks, {runs} runs each")
    for name, x in late.items():
        mean, median, p95, p99, worst = stats(np.concatenate(x))
        m, ends = [y.mean() for y in x], [np.median(y[-222:]) for y in x]
        print(f"  {name:28s} mean {mean:.1f}, runs {min(m):.1f} to {max(m):.1f} | median {median:.1f} | 95th pct {p95:.1f} | 99th {p99:.1f} | best {min(y.min() for y in x):.1f} | worst {worst:.0f}, "
              f"runs {min(y.max() for y in x):.0f} to {max(y.max() for y in x):.0f} | at the end {min(ends):.1f} to {max(ends):.1f}")
        paced.append([when, name, "all", 60 * runs, *(f"{v:.1f}" for v in (mean, median, p95, p99, worst)), "", f"{min(y.min() for y in x):.1f}"])
    for path, new in (("sweeps/live.csv", [[when, name, *r] for name, r in rows.items()]), ("sweeps/live_paced.csv", paced)):
        with open(path, "a", newline="") as file:
            csv.writer(file, lineterminator="\n").writerows(new)

if "long" in sys.argv:
    # tracker in its own process. as fast as possible three times rested, then at the scanner's rate for minutes, then
    # three times again right away, with the laptop as hot as that made it
    import shutil
    import subprocess

    minutes = int(next((a for a in sys.argv[1:] if a.isdigit()), 10))
    live(0.1, True)  # compiles
    rested, hot = [], []
    for _ in range(3):
        cool()
        rested.append(live(4, True)[0].mean())
    cool()
    every = 10  # seconds
    smi = subprocess.Popen([shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=temperature.gpu,clocks.gr,power.draw",
                            "--format=csv,noheader,nounits", "-l", str(every)], stdout=subprocess.PIPE, text=True)
    _, late, _, began = live(60 * minutes, True, paced=True)
    smi.terminate()
    gpu = [line.split(", ") for line in smi.communicate()[0].splitlines()]
    for _ in range(3):
        hot.append(live(4, True)[0].mean())

    stats = lambda x: [f"{v:.1f}" for v in (np.mean(x), np.median(x), *np.percentile(x, [95, 99]), np.min(x), np.max(x))]
    per = round(every * fr)
    rows = [[k * every, *stats(late[k * per:(k + 1) * per]), *(gpu[k] if k < len(gpu) else ["", "", ""])] for k in range(len(late) // per)]
    with open("sweeps/live_long.csv", "w", newline="") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(["second", "mean_ms_late", "median", "p95", "p99", "best", "worst", "gpu_C", "gpu_MHz", "gpu_W"])
        w.writerows(rows)
    print(f"\n{minutes} minutes at {fr:.0f} frames per second, {len(late)} frames, ms from a frame to its tracks")
    for name, x in (("all of it", late), ("first minute", late[:round(60 * fr)]), ("last minute", late[-round(60 * fr):])):
        print(f"  {name:13s} mean {{}}, median {{}}, 95th pct {{}}, 99th {{}}, best {{}}, worst {{}}".format(*stats(x)))
    print(f"  frames over 20 ms: {(late > 20).sum()}, over 50 ms: {(late > 50).sum()}, power plan: {power_plan()}")
    slow = np.flatnonzero(late > 20)
    for x in np.split(slow, np.flatnonzero(np.diff(slow) > fr) + 1) if len(slow) else []:  # within a second = one hitch
        print(f"    {time.strftime('%H:%M:%S', time.localtime(began + x[0] / fr))}, {x[0] / fr:.1f} s in: {len(x)} frames, up to {late[x].max():.0f} ms")
    print("  gpu C, MHz, W at each minute: " + " | ".join(" ".join(g) for g in gpu[::60 // every]))
    print(f"as fast as possible: rested {np.mean(rested):.2f} ms per frame ({min(rested):.2f} to {max(rested):.2f}), right after "
          f"{np.mean(hot):.2f} ({min(hot):.2f} to {max(hot):.2f}), {np.mean(hot) / np.mean(rested) - 1:+.0%}")
