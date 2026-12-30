# every committed version scored again against their tracks, next to what was logged at the time
#   python bench_accuracy.py      writes sweeps/rerun_accuracy.csv. needs the reference_* files, see fetch_reference.py
# scoring is vs_reference.py's: frames 40+, their tracker with max_cost=10.0, weighted by track points
# every setup runs twice from scratch, to see whether the detections come out the same

import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOW = "working tree"
GROUPS = {"four": [0, 80, 120, 200],
          "thirty": [2, 7, 16, 19, 23, 25, 28, 54, 59, 72, 81, 88, 92, 96, 103, 114, 117, 126, 129, 134, 140, 150, 152, 178, 183, 190, 207, 208, 210, 215],
          "six": [6, 37, 78, 101, 137, 179]}  # heldout.py's
ALL, FOUR = list(GROUPS), ["four"]
both = dict(elem_step=2, step=3)
nine = list(range(0, 25, 3))
# commit, name, Pipeline settings, groups, logged (found %, near %, tracks) per group
# int = logged with max_cost=10, which rounded their costs down
SETUPS = [
    ("4c87572", "25 slices, refined", {}, FOUR, {}),
    ("87ded4b", "25 slices", dict(planes=None), FOUR, dict(four=(63, 72, 854))),
    ("87ded4b", "13 slices", {}, FOUR, dict(four=(62, 75, 728, "int"))),
    ("ab42410", "end of the first round", {}, ALL, dict(four=(61.7, 75.1, 741), thirty=(60.6, 72.4, 4784), six=(54, 72, 850))),
    ("ab42410", "+ every 2nd element", dict(elem_step=2, exact_gram=True), FOUR, dict(four=(53, 80, 583, "int"))),
    ("ab42410", "+ 0.6 mm grid", dict(step=3, exact_gram=True), FOUR, dict(four=(44, 82, 480, "int"))),
    ("ab42410", "+ both", dict(**both, exact_gram=True), FOUR, dict(four=(36, 87, 348, "int"))),
    ("ab42410", "+ both, 9 slices", dict(**both, planes=nine, exact_gram=True), FOUR, dict(four=(31, 88, 285, "int"))),
    ("ab42410", "+ both, 9 slices, 2 angles", dict(**both, planes=nine, angles=[1, 2]), FOUR, dict(four=(22, 86, 228, "int"))),
    ("73da188", "matrix from 1 in 16 points", dict(linear=True, knee_every=1), ALL, dict(four=(61.7, 75.4, 740), thirty=(61.0, 72.6, 4847), six=(54, 73, 853))),
    ("73da188", "new beamforming kernel", dict(knee_every=1), ALL, dict(four=(61.9, 74.4, 751), thirty=(61.8, 71.8, 4983), six=(56, 71, 905))),
    ("73da188", "threshold every 4th frame", {}, ALL, dict(four=(62.0, 74.4, 755), thirty=(61.7, 71.7, 4983), six=(55, 71, 911))),
    ("7e6b48f", "adaptive filter, background per depth", {}, ALL, dict(four=(59.7, 72.7, 751), thirty=(62.5, 71.4, 5182), six=(57, 67, 967))),
    ("29724b8", "detector tuned", {}, ALL, dict(four=(60.2, 71.7, 785), thirty=(63.1, 69.5, 5500), six=(57, 65, 1043))),
    (NOW, "bigger first piece", {}, ALL, {}),
]
LONGER = {7: (52, 82), 10: (42, 88), 14: (32, 93)}  # "end of the first round", four, only tracks of at least this many frames


def child(commit, out):
    sys.path.insert(0, os.getcwd())  # this version's files, not the ones next to this script
    import pipeline
    from pipeline import Pipeline, f, np
    assert Path(pipeline.__file__).parent == Path.cwd()
    mine = [(i, s) for i, s in enumerate(SETUPS) if s[0] == commit]
    same = {i: [0, 0] for i, _ in mine}

    def run(kw, raw):
        p = Pipeline(**kw)
        if hasattr(p, "step_ahead"):
            return [p.step_ahead(x) for x in raw][1:] + [p.step_ahead(None)]
        return [p.step(x) for x in raw]

    for acq in sorted({a for _, s in mine for g in s[3] for a in GROUPS[g]}):
        raw = f[f"acquisitions/{acq}/iq_frames"][()]
        for i, (_, _, kw, groups, _) in mine:
            if not any(acq in GROUPS[g] for g in groups):
                continue
            a, b = run(kw, raw), run(kw, raw)
            same[i][0] += sum(np.array_equal(x, y) for x, y in zip(a, b))
            same[i][1] += len(a)
            np.savez(Path(out) / f"{i}_{acq}.npz", n=[len(d) for d in a], d=np.concatenate(a))
    print("RESULT" + json.dumps(same))


def main():
    from vs_reference import after, near, np, their_tracks, track
    start = 40
    pts = lambda T: sum(t["length"] for t in T)
    ref = {a: after(their_tracks(str(HERE / f"reference_full_acq{a}.h5"))[0], start) for g in GROUPS.values() for a in g}

    def score(tracks):
        found = sum(near(ref[a], T) * pts(ref[a]) for a, T in tracks.items()) / sum(pts(ref[a]) for a in tracks)
        return 100 * found, 100 * sum(near(T, ref[a]) * pts(T) for a, T in tracks.items()) / sum(map(pts, tracks.values())), sum(map(len, tracks.values()))

    rows, same, dets = [], {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp).resolve()
        (tmp / "dets").mkdir()
        for c in dict.fromkeys(s[0] for s in SETUPS):
            where = HERE
            if c != NOW:
                where = tmp / c
                where.mkdir()
                tar = subprocess.run(["git", "archive", c], cwd=HERE, capture_output=True, check=True).stdout
                subprocess.run(["tar", "-x", "-C", where], input=tar, check=True)
                (where / "sample_ultratrace.h5").symlink_to((HERE / "sample_ultratrace.h5").resolve())
            done = subprocess.run([sys.executable, "-W", "ignore", __file__, "child", c, str(tmp / "dets")], cwd=where, capture_output=True, text=True,
                                  env={**os.environ, "MPLBACKEND": "Agg"})
            line = [x for x in done.stdout.splitlines() if x.startswith("RESULT")]
            if not line:
                sys.exit(f"{c} failed:\n{done.stderr[-3000:]}")
            same.update({int(i): v for i, v in json.loads(line[0][6:]).items()})
            print(f"{c}: detections done", flush=True)
        for i, (c, name, _, groups, logged) in enumerate(SETUPS):
            for g in groups:
                T = {}
                for a in GROUPS[g]:
                    z = np.load(tmp / "dets" / f"{i}_{a}.npz")
                    d = np.split(z["d"], np.cumsum(z["n"])[:-1])
                    dets[i, a] = d
                    T[a] = after(track([x if k >= start else x[:0] for k, x in enumerate(d)]), start)
                was = logged.get(g, ())
                rows.append([c, name, g, 5, *score(T), *was[:3], *[""] * (3 - len(was[:3])), "yes" if "int" in was else "", f"{same[i][0]} of {same[i][1]}"])
                if name == "end of the first round" and g == "four":
                    for n, (fo, ne) in LONGER.items():
                        rows.append([c, name, g, n, *score({a: [t for t in x if t["length"] >= n] for a, x in T.items()}), fo, ne, "", "yes", ""])
        last, prev = len(SETUPS) - 1, len(SETUPS) - 2
        accs = [a for g in ALL for a in GROUPS[g]]
        eq = sum(np.array_equal(x, y) for a in accs for x, y in zip(dets[last, a], dets[prev, a]))
        print(f"{NOW} gives {SETUPS[prev][0]}'s detections in {eq} of {sum(len(dets[last, a]) for a in accs)} frames")

    with open(HERE / "sweeps/rerun_accuracy.csv", "w", newline="") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(["commit", "version", "acquisitions", "min_track_length", "found", "near", "tracks", "logged_found", "logged_near", "logged_tracks",
                    "logged_with_int_max_cost", "frames_identical_in_two_runs"])
        for r in rows:
            w.writerow([*r[:4], f"{r[4]:.1f}", f"{r[5]:.1f}", *r[6:]])
    print(f"{'':50s}  found  near  tracks | logged")
    for r in rows:
        print(f"{r[0]:12s} {r[1][:37]:37s} {r[2]:6s} {r[3]:2d}  {r[4]:5.1f} {r[5]:5.1f} {r[6]:6d} | {r[7]!s:>5} {r[8]!s:>5} {r[9]!s:>5} {'int' if r[10] else '':3s} | same twice {r[11]}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        child(*sys.argv[2:4])
    else:
        main()
