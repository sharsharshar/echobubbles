# D15: their kalman tracker, one frame at a time
# ported from microbubbles/ultratrace_ulm/tracking.py::kalman_tracking_3d (MIT). theirs is already a loop over
# frames that only looks backwards, it just wants the whole list up front. this keeps the same state between
# calls and does the same arithmetic in the same order, so it gives exactly their tracks:
#   python tracker.py     checks that on real detections and times it
# two things it adds, both needed to steer beamforming from the tracks:
#   update() says which track each detection went to
#   live() gives where the tracks that can still be continued were last seen
# TrackerProcess is the same tracker in a process of its own, so the pipeline doesn't wait for it

import os
import subprocess
import sys
import time
from multiprocessing import Pipe
from multiprocessing.connection import Connection

import numpy as np
from scipy.optimize import linear_sum_assignment


class Tracker:
    def __init__(self, gate=(0.4, 1.11, 0.4), max_gap=3, min_length=5, process_noise=0.5, measurement_noise=0.5,
                 reversal_penalty=10.0, max_cost=10.0):
        # gate: how far (mm in x, y, z) a detection may be from where the track was LAST SEEN, however long ago
        self.gate, self.max_gap, self.min_length = np.array(gate), max_gap, min_length
        self.reversal_penalty, self.max_cost = reversal_penalty, max_cost
        self.Q = np.diag([process_noise] * 3 + [process_noise * 2] * 3)
        self.R = np.eye(3) * measurement_noise
        self.H = np.eye(3, 6)
        self.frame = -1          # number of the last frame given to update()
        self.next_id = 0
        self.done = []           # finished tracks of at least min_length, in their format
        self.pos_last = np.empty((0, 3))                # where each active track was last seen
        self.frame_last = np.empty(0, dtype=np.int64)   # and when
        self.ages = np.empty(0, dtype=np.int64)         # frames since then
        self.lengths = np.empty(0, dtype=np.int64)
        self.states = np.empty((0, 6))                  # x, y, z, vx, vy, vz (mm, mm per frame)
        self.covs = np.empty((0, 6, 6))
        self.ids = np.empty(0, dtype=np.int64)
        self.hist_pos, self.hist_fr = [], []

    def _retire(self):
        # drop tracks not seen for more than max_gap frames, keeping the long enough ones
        old = self.ages > self.max_gap
        if not old.any():
            return
        for i in np.flatnonzero(old):
            if self.lengths[i] >= self.min_length:
                self.done.append(dict(positions=np.array(self.hist_pos[i]), frames=np.array(self.hist_fr[i]),
                                      length=int(self.lengths[i]), id=int(self.ids[i])))
        keep = ~old
        self.pos_last, self.frame_last, self.ages = self.pos_last[keep], self.frame_last[keep], self.ages[keep]
        self.lengths, self.states, self.covs, self.ids = self.lengths[keep], self.states[keep], self.covs[keep], self.ids[keep]
        self.hist_pos = [h for h, k in zip(self.hist_pos, keep) if k]
        self.hist_fr = [h for h, k in zip(self.hist_fr, keep) if k]

    def _spawn(self, positions):
        n = len(positions)
        states = np.zeros((n, 6))
        states[:, :3] = positions
        ids = np.arange(self.next_id, self.next_id + n)
        self.next_id += n
        self.pos_last = np.concatenate([self.pos_last, positions])
        self.frame_last = np.concatenate([self.frame_last, np.full(n, self.frame, dtype=np.int64)])
        self.ages = np.concatenate([self.ages, np.zeros(n, dtype=np.int64)])
        self.lengths = np.concatenate([self.lengths, np.ones(n, dtype=np.int64)])
        self.states = np.concatenate([self.states, states])
        self.covs = np.concatenate([self.covs, np.tile(np.eye(6) * 100.0, (n, 1, 1))])
        self.ids = np.concatenate([self.ids, ids])
        self.hist_pos += [[p.copy()] for p in positions]
        self.hist_fr += [[self.frame] for _ in range(n)]
        return ids

    def _predict(self, states, covs, gaps):
        # constant velocity over `gaps` frames -> predicted states, covariances
        x = states.copy()
        x[:, :3] += gaps[:, None] * states[:, 3:]
        FP = covs.copy()
        FP[:, :3, :] += gaps[:, None, None] * covs[:, 3:, :]
        P = FP.copy()
        P[:, :, :3] += gaps[:, None, None] * FP[:, :, 3:]
        P += self.Q[None] * gaps[:, None, None]
        return x, P

    def update(self, dets):
        # dets: (N, 3) mm (x, y, z), this frame's detections -> (N,) the id of the track each one joined or started
        self.frame += 1
        dets = np.empty((0, 3)) if dets is None else np.asarray(dets, dtype=np.float64).reshape(-1, 3)
        n_tracks, n_dets = len(self.ages), len(dets)
        out = np.full(n_dets, -1, dtype=np.int64)
        if n_dets == 0:
            self.ages += 1
            self._retire()
            return out
        if n_tracks == 0:
            return self._spawn(dets)

        # which (track, detection) pairs are allowed at all
        gaps = self.frame - self.frame_last
        diffs = np.abs(self.pos_last[:, None, :] - dets[None, :, :])
        pairs = np.argwhere(np.all(diffs <= self.gate, axis=2) & (gaps[:, None] <= self.max_gap))
        if len(pairs) == 0:
            self.ages += 1
            self._retire()
            return self._spawn(dets)
        vi, vj = pairs[:, 0], pairs[:, 1]

        # cost of each pair: distance from the kalman prediction in units of its uncertainty,
        # plus a penalty for turning back on itself (and a small bonus for carrying straight on)
        twv = np.unique(vi)
        x_pred, P_pred = self._predict(self.states[twv], self.covs[twv], gaps[twv].astype(float))
        cov_inv = np.linalg.inv(P_pred[:, :3, :3])
        local = np.empty(n_tracks, dtype=np.int64)
        local[twv] = np.arange(len(twv))
        li = local[vi]
        dm = dets[vj] - x_pred[li, :3]
        maha = np.sqrt(np.maximum(np.einsum("ki,ki->k", dm, np.einsum("ki,kij->kj", dm, cov_inv[li])), 0.0))
        implied = (dets[vj] - self.pos_last[vi]) / gaps[vi].astype(float)[:, None]
        v_old = self.states[twv][:, 3:][li]
        sp_old, sp_new = np.linalg.norm(v_old, axis=1), np.linalg.norm(implied, axis=1)
        denom = sp_old * sp_new
        denom[denom < 1e-30] = 1e-30
        dot = np.sum(v_old * implied, axis=1) / denom
        momentum = np.where(dot < 0, self.reversal_penalty * np.abs(dot), -0.5 * dot)
        momentum[~((sp_old >= 0.1) & (sp_new >= 0.1) & (self.lengths[twv][li] >= 2))] = 0.0

        # best one-to-one pairing among the tracks and detections that have an allowed pair
        tr, de = np.unique(vi), np.unique(vj)
        t2r, d2r = np.empty(n_tracks, dtype=np.int64), np.empty(n_dets, dtype=np.int64)
        t2r[tr], d2r[de] = np.arange(len(tr)), np.arange(len(de))
        cost = np.full((len(tr), len(de)), self.max_cost * 10)
        cost[t2r[vi], d2r[vj]] = maha + momentum
        rows, cols = linear_sum_assignment(cost)
        good = cost[rows, cols] < self.max_cost
        m_rows, m_cols = tr[rows[good]], de[cols[good]]

        if len(m_rows):
            md = dets[m_cols]
            xp, Pp = self._predict(self.states[m_rows], self.covs[m_rows], gaps[m_rows].astype(float))
            K = np.einsum("mij,mjk->mik", Pp[:, :, :3], np.linalg.inv(Pp[:, :3, :3] + self.R))
            self.states[m_rows] = xp + np.einsum("mij,mj->mi", K, md - xp[:, :3])
            self.covs[m_rows] = np.einsum("mij,mjk->mik", np.eye(6)[None] - np.einsum("mij,jk->mik", K, self.H), Pp)
            self.pos_last[m_rows], self.frame_last[m_rows], self.ages[m_rows] = md, self.frame, 0
            self.lengths[m_rows] += 1
            for row, d in zip(m_rows, md):
                self.hist_pos[row].append(d.copy())
                self.hist_fr[row].append(self.frame)
            out[m_cols] = self.ids[m_rows]

        unmatched = np.ones(n_tracks, dtype=bool)
        unmatched[m_rows] = False
        self.ages[unmatched] += 1
        new = out < 0
        if new.any():
            out[new] = self._spawn(dets[new])
        self._retire()
        return out

    def live(self, min_length=1):
        # tracks a detection in the NEXT frame could still join -> last seen positions (T, 3) mm, lengths (T,), ids (T,)
        # (a track unseen for max_gap frames is still held until the next update, but nothing can join it any more)
        m = (self.ages < self.max_gap) & (self.lengths >= min_length)
        return self.pos_last[m], self.lengths[m], self.ids[m]

    def seen(self):
        # the bubbles in the frame just given to update(), (N, 8): track id, detections in it so far, x, y, z (mm),
        # and its velocity in x, y, z (mm per frame, from the kalman filter)
        m = self.ages == 0
        return np.c_[self.ids[m], self.lengths[m], self.pos_last[m], self.states[m, 3:]]

    def finish(self):
        # end of the recording: close every track -> all tracks of at least min_length
        self.ages[:] = self.max_gap + 1
        self._retire()
        return self.done


class TrackerProcess:
    # update() hands the positions over and doesn't wait for their tracks. it returns the frames that got done since the
    # last call, usually just the one before: a list of (frame number, Tracker.seen() of that frame).
    # finish() waits for the rest -> all tracks, the same ones Tracker gives. after it, ready[k] is when frame k's
    # tracks were done, on time.perf_counter()'s clock. takes Tracker's settings
    def __init__(self, **settings):
        self.conn, theirs = Pipe()
        # a fresh python, not a fork (this one is using the gpu) and not multiprocessing's (it would run your script again)
        self.process = subprocess.Popen([sys.executable, os.path.abspath(__file__), "serve", str(theirs.fileno())],
                                        pass_fds=[theirs.fileno()], env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
        theirs.close()
        self.conn.send(settings)
        self.conn.recv()  # it's up
        self.ready = None

    def update(self, dets):
        out = []
        while self.conn.poll():
            out.append(self.conn.recv())
        self.conn.send(np.empty((0, 3)) if dets is None else dets)
        return out

    def finish(self):
        self.conn.send(None)
        while (last := self.conn.recv())[0] != "end":  # frames nobody asked for any more
            pass
        _, tracks, self.ready = last
        self.conn.close()
        self.process.wait()
        return tracks


def serve(conn):
    # the other end of TrackerProcess
    tracker, ready = Tracker(**conn.recv()), []
    conn.send("ready")
    try:
        while (dets := conn.recv()) is not None:
            tracker.update(dets)
            ready.append(time.perf_counter())
            conn.send((tracker.frame, tracker.seen()))
        conn.send(("end", tracker.finish(), np.array(ready)))
    except (EOFError, ConnectionError):  # the pipeline is gone
        pass


if __name__ == "__main__" and sys.argv[1:2] == ["serve"]:
    serve(Connection(int(sys.argv[2])))
elif __name__ == "__main__":
    from ultratrace_ulm.tracking import kalman_tracking_3d

    from pipeline import *

    gate = (0.4, 1.11, 0.4)
    worst, n_tracks, n_cut, per_frame = 0.0, 0, 0, []
    for acq in [0, 120]:
        raw = f[f"acquisitions/{acq}/iq_frames"][()]
        p = Pipeline()
        dets = [p.step(raw[k]) for k in range(len(raw))]
        # max_cost has to be a float: theirs makes its cost matrix with np.full(shape, max_cost * 10), so an int
        # gives an integer matrix and every cost is cut to a whole number (their cli passes 10.0)
        theirs = kalman_tracking_3d(dets, max_distance_mm=gate, max_gap=3, min_track_length=5, max_cost=10.0)
        cut = kalman_tracking_3d(dets, max_distance_mm=gate, max_gap=3, min_track_length=5, max_cost=10)
        n_cut += len(cut)
        t = Tracker(gate)
        for d in dets:
            start = time.perf_counter()
            t.update(d)
            per_frame.append(time.perf_counter() - start)
        mine = t.finish()
        own = TrackerProcess(gate=gate)
        for d in dets:
            own.update(d)
        for a, b in zip(own.finish(), mine, strict=True):
            assert np.array_equal(a["frames"], b["frames"]) and np.array_equal(a["positions"], b["positions"]) and a["id"] == b["id"]
        assert len(own.ready) == len(dets)
        assert len(mine) == len(theirs), (len(mine), len(theirs))
        for a, b in zip(mine, theirs):  # both lists are in the order the tracks ended
            assert np.array_equal(a["frames"], b["frames"])
            worst = max(worst, np.abs(a["positions"] - b["positions"]).max())
        n_tracks += len(mine)
    per_frame = np.array(per_frame[50:]) * 1e3
    print(f"{n_tracks} tracks on 2 acquisitions, same frames as their batch tracker, largest position difference {worst} mm")
    print("TrackerProcess gives the same tracks as Tracker")
    print(f"(their tracker called with max_cost=10 instead of 10.0 gives {n_cut} tracks)")
    print(f"per frame: mean {per_frame.mean():.2f} ms, 99th pct {np.percentile(per_frame, 99):.2f} ms, slowest {per_frame.max():.2f} ms")
