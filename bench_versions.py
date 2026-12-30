# every version of the pipeline that's in git, timed again under the same conditions
#   python bench_versions.py            10 rounds, writes sweeps/rerun.csv, sweeps/rerun_paced.csv and sweeps/rerun_frames.npz
#   python bench_versions.py 1 1 5      quick: 1 round, 1 s per version, 5 s paced
# each round goes through all versions once, every other round backwards, so slow spells hit them alike, and the laptop
# cools down before every pass. that takes longer than the passes: count on 1.5 hours for the 10 rounds.
# a frame's time = from one frame's positions (tracks, where tracking is on) to the next one's, so it counts everything.
# acquisition 0 on a loop, after 240 frames of warm-up. steps that were never committed can't be run again.

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOW = "working tree"
ahead = dict(call="step_ahead")
live = dict(call="step_ahead", pinned=True, tracker=True)
# commit, name, Pipeline settings, how it's called, ms per frame in timeline.csv
VERSIONS = [
    ("4c87572", "fixed-size fft for the threshold", {}, {}, 23.80),
    ("87ded4b", "polynomial sin and cos, one-call positions", dict(planes=None, cupy_detect=True), {}, 13.76),
    ("87ded4b", "13 slices", dict(cupy_detect=True), {}, 9.49),
    ("87ded4b", "detection in triton", {}, {}, 9.11),
    ("ab42410", "end of the first round, quicker svd matrix update", {}, {}, 6.89),
    ("73da188", "one cpu thread, matrix from 1 in 16 points", dict(linear=True, knee_every=1), {}, 6.09),
    ("73da188", "step_ahead", dict(linear=True, knee_every=1), ahead, 5.59),
    ("73da188", "new beamforming kernel", dict(knee_every=1), ahead, 4.40),
    ("73da188", "page-locked memory", dict(knee_every=1), dict(call="step_ahead", pinned=True), 4.10),
    ("73da188", "tracking", dict(knee_every=1), live, 4.47),
    ("73da188", "threshold every 4th frame", {}, live, 3.81),
    ("7e6b48f", "adaptive filter, background per depth", {}, live, 4.32),
    ("29724b8", "detector tuned", {}, live, 4.27),
    (NOW, "bigger first piece", {}, live, None),
]
PACED = ["29724b8", NOW]  # also fed at the recording's frame rate


def gpu_temp():
    for smi in ["nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"]:
        try:
            return float(subprocess.run([smi, "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout)
        except (FileNotFoundError, ValueError):
            pass
    return float("nan")


def cool(limit=40, least=10, most=30):
    # a warm laptop is about 4% slower, so every pass starts rested. -> gpu temperature it starts at
    time.sleep(least)
    start = time.perf_counter()
    while gpu_temp() > limit and time.perf_counter() - start < most - least:
        time.sleep(1)
    return gpu_temp()


def child(commit, seconds, paced_seconds):
    sys.path.insert(0, os.getcwd())  # this version's files, not the ones next to this script
    import cupyx
    import pipeline
    from pipeline import Pipeline, cfg, cp, iq_raw, n_frames, np
    assert Path(pipeline.__file__).parent == Path.cwd()
    out = dict(frames={}, paced=None, plane={})
    pin = cupyx.empty_pinned(iq_raw.shape, iq_raw.dtype)
    pin[...] = iq_raw

    def start(kw, call="step", pinned=False, tracker=False):
        p, frames = Pipeline(**kw), pin if pinned else iq_raw
        if tracker:
            from tracker import Tracker
            t = Tracker()
        run = getattr(p, call)

        def one(k):
            d = run(frames[k % n_frames])
            if tracker and d is not None:
                t.update(d)
        for k in range(240):
            one(k)
        return one

    for c, name, kw, how, _ in VERSIONS:
        if c == commit:
            cool()
            one, at = start(kw, **how), [time.perf_counter()]
            while at[-1] - at[0] < seconds or len(at) <= 200:
                one(len(at) - 1)
                at.append(time.perf_counter())
            out["frames"][name] = (np.diff(at) * 1e3).round(4).tolist()

    if commit in PACED and paced_seconds:
        one, period = start({}, **live), 1 / cfg["frame_rate_hz"]
        n = int(paced_seconds / period)
        late, s0 = np.empty(n), time.perf_counter() + 0.01
        for k in range(n):
            while time.perf_counter() < s0 + k * period:
                pass
            one(k)  # gives the tracks of the frame before
            late[k] = time.perf_counter() - (s0 + (k - 1) * period)
        out["paced"] = (late * 1e3).round(3).tolist()

    if commit == "4c87572":  # one plane, numpy to triton, from that commit's bench_gpu.py
        from gpu import beamform_frame, beamform_loop, build_grid, das_gpu, iq, tx_arrivals, tx_arrivals_gpu
        from kernels import das_triton
        pts, gx, gy, gz = build_grid([12])
        coarse = pts.reshape(len(gz), 1, len(gx), 3)[::2, :, ::2].reshape(-1, 3)
        g, frame = cp.asarray(coarse, dtype=cp.float32), cp.asarray(iq[100])
        t_tx, t_tx_g = tx_arrivals(coarse), tx_arrivals_gpu(g)
        for name, fn, reps in [("numpy", lambda: beamform_frame(iq[100], coarse, t_tx), 1),
                               ("cupy, np swapped for cp", lambda: beamform_loop(frame, g, t_tx_g), 1),
                               ("cupy, vectorized", lambda: das_gpu(frame, g, t_tx_g), 10),
                               ("triton, simple", lambda: das_triton(frame, g, t_tx_g, fast=False), 100),
                               ("triton, fast", lambda: das_triton(frame, g, t_tx_g), 100)]:
            if name != "numpy":
                fn()  # compiles
            ts = []
            for _ in range(reps):
                cp.cuda.Device().synchronize()
                s = time.perf_counter()
                fn()
                cp.cuda.Device().synchronize()
                ts.append(round((time.perf_counter() - s) * 1e3, 4))
            out["plane"][name] = ts
    print("RESULT" + json.dumps(out))


def gpu_state():
    q = "temperature.gpu,power.draw,clocks.gr"
    for smi in ["nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"]:
        try:
            return subprocess.run([smi, f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        except FileNotFoundError:
            pass
    return ""


def main(rounds=10, seconds=5.0, paced_seconds=60.0):
    import csv

    import numpy as np
    commits = list(dict.fromkeys(v[0] for v in VERSIONS))
    frames, paced, plane = {v[1]: [] for v in VERSIONS}, {c: [] for c in PACED}, {}
    with tempfile.TemporaryDirectory() as tmp:
        where = {NOW: HERE}
        for c in commits:
            if c != NOW:
                where[c] = Path(tmp).resolve() / c
                where[c].mkdir()
                tar = subprocess.run(["git", "archive", c], cwd=HERE, capture_output=True, check=True).stdout
                subprocess.run(["tar", "-x", "-C", where[c]], input=tar, check=True)
                (where[c] / "sample_ultratrace.h5").symlink_to((HERE / "sample_ultratrace.h5").resolve())
        for r in range(rounds):
            for c in commits if r % 2 == 0 else commits[::-1]:
                # paced runs take a minute each, so only in the first half of the rounds
                done = subprocess.run([sys.executable, "-W", "ignore", __file__, "child", c, str(seconds), str(paced_seconds if r < (rounds + 1) // 2 else 0)],
                                      cwd=where[c], capture_output=True, text=True, env={**os.environ, "MPLBACKEND": "Agg"})
                line = [x for x in done.stdout.splitlines() if x.startswith("RESULT")]
                if not line:
                    sys.exit(f"{c} failed:\n{done.stderr[-3000:]}")
                res = json.loads(line[0][6:])
                for name, ms in res["frames"].items():
                    frames[name].append(ms)
                if res["paced"]:
                    paced[c].append(res["paced"])
                for name, ms in res["plane"].items():
                    plane.setdefault(name, []).append(ms)
            print(f"round {r + 1} of {rounds} | load {os.getloadavg()[0]:.1f} | gpu {gpu_state()} | " +
                  "  ".join(f"{np.mean(frames[v[1]][-1]):.2f}" for v in VERSIONS), flush=True)

    def stats(passes):
        a, m = np.concatenate(passes), np.array([np.mean(x) for x in passes])
        return [f"{x:.2f}" for x in (m.mean(), np.median(a), np.percentile(a, 95), np.percentile(a, 99), a.max(), m.min(), m.max())]

    head = ["mean", "median", "p95", "p99", "worst", "lowest_pass", "highest_pass"]
    (HERE / "sweeps").mkdir(exist_ok=True)
    with open(HERE / "sweeps/rerun.csv", "w", newline="") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(["what", "commit", "version", "memory", "tracker", *head, "passes", "frames", "first_logged"])
        for c, name, _, how, logged in VERSIONS:
            w.writerow(["whole pipeline", c, name, "page-locked" if how.get("pinned") else "ordinary", "yes" if how.get("tracker") else "no",
                        *stats(frames[name]), len(frames[name]), sum(map(len, frames[name])), logged or ""])
        for name, first in zip(plane, [2528, 1798, 72.6, 1.17, 0.84]):
            w.writerow(["beamform one slice", "4c87572", name, "", "", *stats(plane[name]), len(plane[name]), sum(map(len, plane[name])), first])
    with open(HERE / "sweeps/rerun_paced.csv", "w", newline="") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(["commit", "run", "seconds", "median_ms_late", "p95", "p99", "worst", "late_at_the_end"])
        for c in PACED:
            for i, x in enumerate(paced[c]):
                w.writerow([c, i + 1, paced_seconds, *(f"{v:.1f}" for v in (np.median(x), *np.percentile(x, [95, 99]), np.max(x), np.median(x[-222:])))])
    np.savez_compressed(HERE / "sweeps/rerun_frames.npz", **{f"{v[0]} {v[1]} pass {i}": np.array(x, dtype=np.float32) for v in VERSIONS for i, x in enumerate(frames[v[1]])})
    print((HERE / "sweeps/rerun.csv").read_text())
    print((HERE / "sweeps/rerun_paced.csv").read_text())


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        child(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
    else:
        main(*(t(x) for t, x in zip((int, float, float), sys.argv[1:])))
