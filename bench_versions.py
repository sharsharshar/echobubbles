# every version of the pipeline that's in git, timed again under the same conditions
#   python bench_versions.py            10 rounds, writes sweeps/rerun.csv, sweeps/rerun_paced.csv and sweeps/rerun_frames.npz
#   python bench_versions.py 1 1 5      quick: 1 round, 1 s per version, 5 s paced
#   python bench_versions.py recent     only the steps since 12-28, tracker in the loop and in its own process, 6 rounds
#                                       of 4 s passes (~30 min). adds to sweeps/dec28_to_now.csv
# each round goes through all versions once, every other round backwards, so slow spells hit them alike, and the laptop
# cools down before every pass. that takes longer than the passes: count on 1.5 hours for the 10 rounds.
# a frame's time = from one frame's positions (tracks, where tracking is on) to the next one's, so it counts everything.
# acquisition 0 on a loop, after 240 frames of warm-up. steps that were never committed can't be run again.

import importlib.util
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
    ("be338ec", "bigger first piece", {}, live, None),
    ("9abea27", "float32 detector, re and im in one read", {}, live, None),
    (NOW, "arrays wrapped once, 4 x 8 tiles, two pieces", {}, live, None),
]
PACED = ["29724b8", NOW]  # also fed at the recording's frame rate
# commit, name, 16-bit frames
RECENT = [
    ("29724b8", "12-28", False),
    ("be338ec", "+ bigger first piece", False),
    ("9abea27", "+ float32 detector, re and im in one read", False),
    ("d4bfb0f", "+ arrays wrapped once, 4 x 8 tiles, two pieces", False),
    ("d4bfb0f", "+ 16-bit frames", True),
]


def gpu_temp():
    for smi in ["nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"]:
        try:
            return float(subprocess.run([smi, "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout)
        except (FileNotFoundError, ValueError):
            pass
    return float("nan")


def power_plan():
    # windows' power plan, asked from wsl. it changes the speed, see notes.md
    try:
        out = subprocess.run(["/mnt/c/Windows/System32/powercfg.exe", "/getactivescheme"], capture_output=True, text=True, cwd="/mnt/c/Windows").stdout
        return out[out.index("(") + 1:out.index(")")]
    except (OSError, ValueError):
        return ""


def cool(limit=40, least=10, most=30):
    # a warm laptop can be a few % slower, so every pass starts rested. -> gpu temperature it starts at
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


def recent_child(commit, seconds, backwards):
    # one pass for each of this commit's rows in RECENT, tracker in the loop and in its own process
    sys.path.insert(0, os.getcwd())
    import cupyx
    import pipeline
    from pipeline import Pipeline, iq_raw, n_frames, np
    assert Path(pipeline.__file__).parent == Path.cwd()
    # today's tracker for every version, 12-28 had none in its own process
    spec = importlib.util.spec_from_file_location("todays_tracker", HERE / "tracker.py")
    tracker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tracker)
    out, frames = [], {}
    for int16 in {row[2] for row in RECENT if row[0] == commit}:
        frames[int16] = cupyx.empty_pinned((*iq_raw.shape, 2), np.int16) if int16 else cupyx.empty_pinned(iq_raw.shape, iq_raw.dtype)
        for k in range(n_frames):
            frames[int16][k] = pipeline.as_int16(iq_raw[k]) if int16 else iq_raw[k]
    ways = [(name, int16, own) for c, name, int16 in RECENT if c == commit for own in (False, True)]
    for name, int16, own in ways[::-1] if backwards else ways:
        temp, p, t = cool(), Pipeline(), tracker.TrackerProcess() if own else tracker.Tracker()
        warm, k, start, ready = 240, 0, 0, []
        while k <= warm or time.perf_counter() - start < seconds:
            if k == warm:
                start = time.perf_counter()
            d = p.step_ahead(frames[int16][k % n_frames])
            k += 1
            if d is not None:  # the frame before this one
                t.update(d)
                ready.append(time.perf_counter())
        t.finish()
        ms = np.diff((t.ready if own else ready)[warm:]) * 1e3
        out.append([name, "own process" if own else "in the loop", temp, ms.round(4).tolist()])
    print("RESULT" + json.dumps(out))


def recent(rounds=6, seconds=4.0):
    import csv

    import numpy as np
    commits, passes, temps = list(dict.fromkeys(row[0] for row in RECENT)), {}, {}
    when, plan = time.strftime("%Y-%m-%d %H:%M"), power_plan()
    with tempfile.TemporaryDirectory() as tmp:
        where = unpack(commits, tmp)
        for r in range(rounds):
            for c in commits[::-1] if r % 2 else commits:
                for name, way, temp, ms in run(["recent_child", c, str(seconds), str(r % 2)], where[c]):
                    passes.setdefault((way, name), []).append(ms)
                    temps.setdefault((way, name), []).append(temp)
            print(f"round {r + 1} of {rounds} | " + "  ".join(f"{np.mean(passes[way, name][-1]):.2f}" for way in ("in the loop", "own process") for _, name, _ in RECENT), flush=True)
            # everything so far, so an interrupted run isn't lost
            rows = []
            for way in ("in the loop", "own process"):
                for c, name, _ in RECENT:
                    m, a = [np.mean(x) for x in passes[way, name]], np.concatenate(passes[way, name])
                    rows.append([when, c, name, way, f"{np.mean(m):.2f}", f"{1e3 / np.mean(m):.0f}", f"{min(m):.2f}", f"{max(m):.2f}",
                                 *(f"{v:.1f}" for v in (np.percentile(a, 95), np.percentile(a, 99), a.min(), a.max())), len(m), len(a), f"{max(temps[way, name]):.0f}", plan])
            path = HERE / "sweeps/dec28_to_now.csv"
            old = [line for line in csv.reader(path.open()) if line[0] != when]
            with open(path, "w", newline="") as file:
                csv.writer(file, lineterminator="\n").writerows(old + rows)
    print("\n".join(",".join(map(str, row)) for row in [old[0], *rows]))


def gpu_state():
    q = "temperature.gpu,power.draw,clocks.gr"
    for smi in ["nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"]:
        try:
            return subprocess.run([smi, f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        except FileNotFoundError:
            pass
    return ""


def unpack(commits, tmp):
    # -> the folder each version runs in
    where = {NOW: HERE}
    for c in commits:
        if c != NOW:
            where[c] = Path(tmp).resolve() / c
            where[c].mkdir()
            tar = subprocess.run(["git", "archive", c], cwd=HERE, capture_output=True, check=True).stdout
            subprocess.run(["tar", "-x", "-C", where[c]], input=tar, check=True)
            (where[c] / "sample_ultratrace.h5").symlink_to((HERE / "sample_ultratrace.h5").resolve())
    return where


def run(args, folder):
    # this script in that folder, in a python of its own -> what it prints after RESULT
    done = subprocess.run([sys.executable, "-W", "ignore", __file__, *args], cwd=folder, capture_output=True, text=True,
                          env={**os.environ, "MPLBACKEND": "Agg"})
    line = [x for x in done.stdout.splitlines() if x.startswith("RESULT")]
    if not line:
        sys.exit(f"{args} failed:\n{done.stderr[-3000:]}")
    return json.loads(line[0][6:])


def main(rounds=10, seconds=5.0, paced_seconds=60.0):
    import csv

    import numpy as np
    commits = list(dict.fromkeys(v[0] for v in VERSIONS))
    frames, paced, plane = {v[1]: [] for v in VERSIONS}, {c: [] for c in PACED}, {}
    with tempfile.TemporaryDirectory() as tmp:
        where = unpack(commits, tmp)
        for r in range(rounds):
            for c in commits if r % 2 == 0 else commits[::-1]:
                # paced runs take a minute each, so only in the first half of the rounds
                res = run(["child", c, str(seconds), str(paced_seconds if r < (rounds + 1) // 2 else 0)], where[c])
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
    elif sys.argv[1:2] == ["recent_child"]:
        recent_child(sys.argv[2], float(sys.argv[3]), sys.argv[4] == "1")
    elif sys.argv[1:2] == ["recent"]:
        recent(*(t(x) for t, x in zip((int, float), sys.argv[2:])))
    else:
        main(*(t(x) for t, x in zip((int, float, float), sys.argv[1:])))
