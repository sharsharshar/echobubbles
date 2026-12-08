# D16: steer the beamforming from the tracks. simulated, to see if it's worth building
#   python guided.py          quality of each variant on the 4 tuning acquisitions (~6 min, the first run ~5 more)
#   python guided.py 2 6      only those rows of the table (and the default)
#   python guided.py cost     what the parts of a real version would take on this gpu (~1 min)
# the idea: a bubble found in one frame is close by in the next. so each frame only look
#   - in a small box around where every live track was last seen, and
#   - in one slab of the volume, a different one each frame, so every place is visited once per `period` frames
#     and new bubbles get picked up
# what a real version would do each frame: beamform a thin sample of the grid from the new frame (the svd filter's
# weights come from that), clean the CHANNEL data with those weights, then beamform only the slab and the boxes.
# beamforming is linear, so those values are exactly the full filtered volume's values at the same points.
# that's what lets this be simulated: make the full volume the usual way, then only let the detector see the
# points a real version would have. `points` counts everything it would beamform, halo included:
# deciding if a pixel is a peak needs its neighbours smoothed (1 pixel each way, planes too), and smoothing
# needs 2 more pixels in z and x
# their side is tracked here from cached detections with max_cost=10.0, see tracker.py for why
#
# 4 acquisitions (0, 80, 120, 200), frames 40+, against their pipeline:
#
#                                                   points beamformed  tracks  finds their track points  near theirs
#   default: whole volume every frame                     100%           741          62%                 75%
#   scan 1/4 per frame + boxes                             34%           580          55%                 79%
#   scan 1/8 per frame + boxes                             20%           459          47%                 82%
#   scan 1/4 per frame, no boxes                           28%             0           0%
#   scan 1/4 + boxes + look back                           37%           692          60%                 77%
#   scan 1/8 + boxes + look back                           22%           584          55%                 80%
#   scan 1/16 + boxes + look back                          15%           463          48%                 82%
#   whole volume, weights from 1/16 of the points         100%           740          62%                 75%
#   scan 1/4 + boxes + look back, weights from 1/16        43%           685          60%                 77%
#   scan 1/8 + boxes + look back, weights from 1/16        29%           586          55%                 79%
#   default, only tracks of 6+ points                     100%           535          56%                 79%
#   default, only tracks of 7+ points                     100%           412          51%                 82%
#   their pipeline                                                       925
#
# - detection works on boxes, and the boxes do all the following (without them: no tracks at all). past the
#   first period - 1 points of each of the default's tracks, the guided tracks have 88-94% of its points
# - what a sparse scan loses is the start of each track: of those first period - 1 points it has 60% at 1/4 and
#   51% at 1/8. that matters because tracks are short here (theirs average about 10 points). looking back
#   brings it to 84% and 72%
# - what's still lost is mostly the shortest tracks. the last two rows are the default with those thrown away:
#   scan 1/8 with look back does about what the default does at the same share of points near theirs (55% at
#   80% vs 56% at 79%), from under a third of the points. the reduced pipeline (fewer elements, coarser grid)
#   fell below that line, 36% against 42%
# - the filter's weights don't need the whole grid, 1/16 of the points scores the same
# - time is another matter (python guided.py cost, rtx 5060 laptop, everything but the detector and tracker):
#   the pipeline as it is 6.4 ms, guided 1/4 about 5.3, guided 1/8 about 4.5. so 1 to 2 ms of the 8, not the
#   3x the point count suggests: scattered points cost more each (31 ns vs 24), cleaning the channel data is a
#   new 0.7 ms, and upload, weights and positions (2 ms) don't shrink. those figures are parts added up, not a
#   pipeline that ran. the detector for slabs and boxes doesn't exist (now 1.9 ms on the whole volume), and
#   look back means the tracks come out period - 1 frames late (13 ms at 1/4, 31 ms at 1/8)
# - all of this is on the acquisitions settings were chosen on, and it's a simulation

import sys

from cupyx.scipy.ndimage import gaussian_filter as gaussian_filter_gpu
from cupyx.scipy.ndimage import maximum_filter as maximum_filter_gpu
from scipy.ndimage import maximum_filter

from tracker import Tracker
from vs_reference import *

startup = 40
acqs = [0, 80, 120, 200]  # the ones settings were chosen on. NOT the held-out six, nothing here has earned those yet


def volumes(raw, gram_step=1):
    # the default pipeline up to the filtered magnitude, every frame -> pipeline, (F, Y, Zc, Xc) float32
    # gram_step: make the svd filter's weights from every gram_step-th coarse point instead of all of them
    p = Pipeline()
    sub = cp.arange(0, p.img_hist.shape[1], gram_step)
    hist = cp.zeros((p.n, len(sub)), dtype=cp.complex64)
    n_z, n_x, n_y = p.coarse_shape
    mags = np.zeros((len(raw), n_y, n_z, n_x), dtype=np.float32)
    for k in range(len(raw)):
        frame = preprocess(cp.asarray(raw[k])[None], cfg, xp=cp)[0]
        img = das_triton(frame, p.coarse_pts, p.coarse_ttx, p.block, warps=p.warps, geom=p.geom)
        slot, m = k % p.n, min(k + 1, p.n)
        p.img_hist[slot], hist[slot] = img, img[sub]
        row = cp.asnumpy(gram_row_triton(hist, hist[slot], exact=p.exact_gram))
        p.gram[slot, :], p.gram[:, slot] = row, row.conj()
        if m >= p.min_hist:
            mags[k] = cp.asnumpy(filtered_magnitude_triton(p.img_hist[:m], p.weights(m, slot), p.coarse_shape))
    return p, mags


def their_detections(acq):
    # their_tracks up to the detections, cached per frame so the tracker can be rerun on them
    cache = f"reference_dets_acq{acq}.npz"
    if not glob(cache):
        with h5py.File(f"reference_full_acq{acq}.h5", "r") as r:
            X = r["compound_image"][()]
            gx, gy, gz = [r[f"grid/{k}"][()].transpose(1, 0, 2) * 1e3 for k in "xyz"]
        mag, _ = their_svd_magnitude(X)
        del X
        peaks = detect_batch(mag, sigma_threshold=2.0, min_distance=2, smoothing_sigma=1.0)
        knee_z = compute_zscore_knee(np.concatenate([zs for _, _, zs in peaks]))
        dets = [indices_to_mm(subpixel_localize_3d(mag[k], q[zs >= knee_z], "centroid", 5), gx, gy, gz).astype(np.float64)
                for k, (q, _, zs) in enumerate(peaks)]
        np.savez(cache, counts=[len(d) for d in dets], positions=np.concatenate(dets))
    c = np.load(cache)
    return np.split(c["positions"], np.cumsum(c["counts"])[:-1])


def run_tracker(dets):
    t = Tracker(gate)
    for d in dets:
        t.update(d)
    return t.finish()


def guided(p, mags, period=1, reach=(1, 1, 1), axis=2, boxes=True, ease=1.0, look_back=False, min_length=5):
    # period  every place is scanned once per this many frames (1 = the whole volume every frame = the default)
    # reach   half size of the box around each live track, in coarse pixels (y, z, x).
    #         the tracker's gate is 1 pixel in z and x and 1 plane in y, from a position that's between pixels
    # axis    slabs are cut along z (1) or x (2)
    # boxes   off = scan only, to see what the tracks add
    # ease    inside the boxes, accept peaks down to this fraction of the knee threshold
    # look_back  a bubble the scan finds was probably there before the scan came round. follow it back through the
    #         frames since its place was last scanned, one box per frame. a real version can do this by keeping the
    #         last period - 1 cleaned channel frames (plus each one's background levels and threshold) and beamforming
    #         the box from those. the price is that a frame's detections are only complete period - 1 frames later,
    #         so the tracks that come out are made by a second tracker running that far behind
    # min_length  only keep tracks of at least this many points
    # -> tracks, points beamformed per frame (mean, frames after startup), live tracks per frame
    shape = mags.shape[1:]
    length = shape[axis]
    phase = np.arange(length) * period // length                      # which turn each row of the axis is scanned on
    scans = [np.broadcast_to(np.expand_dims(phase == ph, [a for a in (0, 1, 2) if a != axis]), shape) for ph in range(period)]
    scans_gpu = [cp.asarray(s) for s in scans]
    offsets = np.stack(np.meshgrid(*[np.arange(-r, r + 1) for r in reach], indexing="ij"), axis=-1).reshape(-1, 3)
    dz, dx = p.zc[1] - p.zc[0], p.xc[1] - p.xc[0]
    sigma = 1 / p.step_xz
    in_plane = p.min_distance + len(p.smooth_wts) // 2
    halo = [2 * h + 1 for h in (p.min_distance, in_plane, in_plane)]

    tracker = Tracker(gate)
    box = np.zeros(shape, dtype=bool)
    sums = cp.zeros((period, 3, shape[0]))   # per slab and y plane: pixels counted, sum, sum of squares (last time it was scanned)
    m1 = m2 = None
    recent = deque(maxlen=p.knee_frames)
    n_points, n_live = [], []
    out = [np.empty((0, 3))] * len(mags)   # every frame's detections, the ones added by looking back included
    past = deque(maxlen=period - 1)        # per earlier frame: its number, volume, peaks over its threshold, which of those are already detections
    box_size = np.prod([2 * r + h for r, h in zip(reach, halo)])
    for k, mag in enumerate(mags):
        if not mag.any():  # filter still starting up
            tracker.update(None)
            continue
        mag = cp.asarray(mag)
        scan = scans_gpu[k % period]
        sm = gaussian_filter_gpu(mag, sigma=(0, sigma, sigma))
        # background level per y plane, from scanned pixels only (the boxes are where the bubbles are, they'd bias it).
        # a slab is only part of each plane, so the plane's figure is put together from every slab's latest visit
        ok = scan & (sm > 0)
        v = cp.where(ok, sm, 0).astype(cp.float64)
        sums[k % period] = cp.stack([ok.sum(axis=(1, 2)), v.sum(axis=(1, 2)), (v * v).sum(axis=(1, 2))])
        n, s1, s2 = sums.sum(axis=0)
        f1, f2 = s1 / cp.maximum(n, 1), s2 / cp.maximum(n, 1)
        a = p.alpha
        m1, m2 = (f1, f2) if m1 is None else ((1 - a) * m1 + a * f1, (1 - a) * m2 + a * f2)
        zs = (sm - m1[:, None, None]) / cp.sqrt(cp.maximum(m2 - m1 ** 2, 1e-20))[:, None, None]
        is_peak = (zs == maximum_filter_gpu(zs, size=2 * p.min_distance + 1)) & (zs > 2)
        recent.append(zs[is_peak & scan])  # the knee comes from scanned peaks only, same reason
        pooled = cp.concatenate(list(recent))

        cand = scans[k % period] | box                                   # where the detector is allowed to look
        if k >= startup:
            n_points.append(int(maximum_filter(cand.astype(np.uint8), size=halo, mode="constant").sum()))
        pos, peaks = np.empty((0, 3)), np.empty((0, 3), dtype=int)
        strong = found = np.zeros(shape, dtype=bool)
        if len(pooled) >= p.min_peaks and k >= startup:
            knee_z = knee_gpu(pooled)
            strong = is_peak & (zs >= knee_z)        # what looking everywhere would have reported
            found = is_peak & ((scan & (zs >= knee_z)) | (cp.asarray(box) & (zs >= ease * knee_z)))
            peaks = cp.asnumpy(cp.argwhere(found))
            strong, found = cp.asnumpy(strong), cp.asnumpy(found)
            if len(peaks):
                pos = p.centroid(mag, peaks)
        first_new = tracker.next_id
        ids = tracker.update(pos)
        out[k] = pos
        n_back = 0
        if look_back:
            for cur in peaks[ids >= first_new]:      # detections no track could take
                for j, mag_j, strong_j, found_j in reversed(past):
                    n_back += box_size
                    lo = np.maximum(cur - reach, 0)
                    q = np.argwhere(strong_j[tuple(slice(a, b + 1) for a, b in zip(lo, cur + reach))]) + lo
                    if not len(q):
                        break
                    cur = q[np.abs(q - cur).sum(axis=1).argmin()]
                    if found_j[tuple(cur)]:          # joined something already known
                        break
                    found_j[tuple(cur)] = True
                    out[j] = np.concatenate([out[j], p.centroid(mag_j, cur[None])])
            if k >= startup:
                past.append((k, mag, strong, found))
                n_points[-1] += n_back

        # next frame's boxes: around where each track that can still be continued was last seen (that's what the tracker gates on)
        box = np.zeros(shape, dtype=bool)
        last = tracker.live()[0]
        if k >= startup:
            n_live.append(len(last))
        if boxes and len(last):
            centre = np.stack([np.abs(p.y[None] * 1e3 - last[:, 1:2]).argmin(axis=1),
                               np.rint((last[:, 2] * 1e-3 - p.zc[0]) / dz), np.rint((last[:, 0] * 1e-3 - p.xc[0]) / dx)], axis=1).astype(int)
            idx = np.clip(centre[:, None, :] + offsets[None], 0, np.array(shape) - 1).reshape(-1, 3)
            box[tuple(idx.T)] = True
    tracks = run_tracker(out) if look_back else tracker.finish()
    return after([t for t in tracks if t["length"] >= min_length], startup), np.mean(n_points), np.mean(n_live)


def cost():
    # the parts of a real guided version that don't exist in the pipeline yet, timed with the kernels there are.
    # everything is timed in one go, next to the pipeline's own stages, because the gpu's speed drifts with its temperature
    import time

    def ms(fn, reps=200):
        for _ in range(20):
            fn()
        cp.cuda.Device().synchronize()
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        cp.cuda.Device().synchronize()
        return (time.perf_counter() - start) / reps * 1e3

    raw = f[f"acquisitions/{acqs[0]}/iq_frames"][:100]
    p = Pipeline(profile=True)
    for k in range(100):
        p.step(raw[k])
    p.times = {}
    for k in range(100):
        p.step(raw[k])
    print("the pipeline as it is, per frame:")
    for name, t in p.times.items():
        print(f"  {name:22s} {t / 100 * 1e3:5.2f} ms")
    print(f"  {'sum':22s} {sum(p.times.values()) / 100 * 1e3:5.2f} ms")

    frames = cp.stack([preprocess(cp.asarray(raw[k])[None], cfg, xp=cp)[0] for k in range(p.n)])  # (64, A, R, E, S)
    w = p.weights(p.n, 0).astype(cp.complex64)
    n_z, n_x, n_y = p.coarse_shape
    P = len(p.coarse_pts)
    das = lambda idx: (lambda pts, ttx: lambda: das_triton(frames[0], pts, ttx, p.block, warps=p.warps, geom=p.geom))(
        cp.ascontiguousarray(p.coarse_pts[idx]), cp.ascontiguousarray(p.coarse_ttx[:, idx]))
    flat = lambda mask: cp.asarray(np.flatnonzero(mask.transpose(1, 2, 0)))  # (Y, Zc, Xc) mask -> coarse point numbers, in the grid's order
    rng = np.random.default_rng(0)

    def box_points(n, reach=(1, 1, 1), halo=(1, 3, 3)):
        # n boxes at random places, halo included -> point numbers box after box, and as one sorted set without repeats
        size = [r + h for r, h in zip(reach, halo)]
        c = np.stack([rng.integers(s, d - s, n) for s, d in zip(size, (n_y, n_z, n_x))], axis=1)
        o = np.stack(np.meshgrid(*[np.arange(-s, s + 1) for s in (size[1], size[2], size[0])], indexing="ij"), axis=-1).reshape(-1, 3)  # z, x, y
        idx = ((c[:, None, 1] + o[None, :, 0]) * n_x + c[:, None, 2] + o[None, :, 1]) * n_y + c[:, None, 0] + o[None, :, 2]
        return cp.asarray(idx.ravel()), cp.asarray(np.unique(idx))

    print(f"\nnew fixed cost: clean one frame of channel data with the filter's weights ({p.n} frames of {frames[0].size} samples)")
    print(f"  {ms(lambda: apply_weights_triton(frames, w)):5.2f} ms")
    print(f"\nbeamforming, by which points (the whole coarse grid is {P}):")
    rows = [("whole coarse grid", cp.arange(P))]
    for period in (4, 8, 16):
        slab = np.zeros((n_y, n_z, n_x), dtype=bool)
        slab[:, :, :n_x // period + 2 * 3] = True
        rows.append((f"one x slab of {period}, with its halo", flat(slab)))
    for g in (8, 16, 64):
        rows.append((f"thin sample, every {g}th point", cp.arange(0, P, g)))
        thin = np.zeros((n_y, n_z, n_x), dtype=bool)
        thin[:, (np.arange(n_z) % g == 0)] = True
        rows.append((f"thin sample, every {g}th z row", flat(thin)))
    for n in (20, 40, 80):
        each, merged = box_points(n)
        rows += [(f"{n} boxes, box after box", each), (f"{n} boxes, merged and sorted", merged)]
    # what one frame of a guided version would beamform, in one call: the thin sample, the slab, a box per live track
    # and the look-back boxes (live tracks and look-back boxes per frame are what main() counted on 4 acquisitions).
    # the look-back boxes read older frames, which this kernel can't do in the same call yet. timed as if it could
    combined = {}
    for period, n_boxes in ((4, 39 + 10), (8, 25 + 7)):
        slab = np.zeros((n_y, n_z, n_x), dtype=bool)
        slab[:, :, :n_x // period + 2 * 3] = True
        idx = cp.concatenate([cp.arange(0, P, 16), flat(slab), box_points(n_boxes)[0]])
        combined[period] = len(rows)
        rows.append((f"guided, scan 1/{period}: all of it", idx))
    times = []
    for name, idx in rows:
        times.append(ms(das(idx)))
        print(f"  {name:34s} {len(idx):7d} points  {times[-1]:5.2f} ms  {times[-1] / len(idx) * 1e6:5.1f} ns per point")

    hist = cp.ascontiguousarray(p.img_hist[:, ::16])
    t_gram = ms(lambda: cp.asnumpy(gram_row_triton(hist, hist[0], exact=p.exact_gram)))
    t_filter = ms(lambda: apply_weights_triton(frames, w))
    print(f"\nsvd matrix row from the thin sample (every 16th point): {t_gram:.2f} ms")
    now = {k: v / 100 * 1e3 for k, v in p.times.items()}
    kept = now["upload + preprocess"] + now["svd weights"] + now["positions"]
    print("\nper frame, without the detector and the tracker (measured parts added up, nothing here was run as a pipeline):")
    print(f"  the pipeline as it is             {sum(now.values()) - now['detect']:5.2f} ms  (+ detect {now['detect']:.2f} ms on the whole volume)")
    for period, i in combined.items():
        print(f"  guided, scan 1/{period} + look back      {kept + times[i] + t_filter + t_gram:5.2f} ms  (+ a detector for slabs and boxes, which doesn't exist yet)")


def main():
    # name, how the volumes are made, what the detector gets to see
    variants = [("default: whole volume every frame", dict(), dict()),
                ("scan 1/2 per frame + boxes", dict(), dict(period=2)),
                ("scan 1/4 per frame + boxes", dict(), dict(period=4)),
                ("scan 1/8 per frame + boxes", dict(), dict(period=8)),
                ("scan 1/16 per frame + boxes", dict(), dict(period=16)),
                ("scan 1/4 + boxes + look back", dict(), dict(period=4, look_back=True)),
                ("scan 1/8 + boxes + look back", dict(), dict(period=8, look_back=True)),
                ("scan 1/16 + boxes + look back", dict(), dict(period=16, look_back=True)),
                ("scan 1/4 per frame, no boxes", dict(), dict(period=4, boxes=False)),
                ("scan 1/4 + bigger boxes (1, 2, 2)", dict(), dict(period=4, reach=(1, 2, 2))),
                ("scan 1/4 + flat boxes (0, 1, 1)", dict(), dict(period=4, reach=(0, 1, 1))),
                ("scan 1/4 + boxes, z slabs", dict(), dict(period=4, axis=1)),
                ("scan 1/4 + boxes, 0.8 x threshold in boxes", dict(), dict(period=4, ease=0.8)),
                ("whole volume, 0.8 x threshold in boxes", dict(), dict(ease=0.8)),
                ("whole volume, weights from 1/4 of the points", dict(gram_step=4), dict()),
                ("whole volume, weights from 1/8 of the points", dict(gram_step=8), dict()),
                ("whole volume, weights from 1/16 of the points", dict(gram_step=16), dict()),
                ("whole volume, weights from 1/64 of the points", dict(gram_step=64), dict()),
                ("scan 1/4 + boxes + look back, weights from 1/16", dict(gram_step=16), dict(period=4, look_back=True)),
                ("scan 1/8 + boxes + look back, weights from 1/16", dict(gram_step=16), dict(period=8, look_back=True)),
                ("default, only tracks of 6+ points", dict(), dict(min_length=6)),
                ("default, only tracks of 7+ points", dict(), dict(min_length=7)),
                ("default, only tracks of 8+ points", dict(), dict(min_length=8))]
    only = [a for a in sys.argv[1:] if a.isdigit()]
    variants = [v for i, v in enumerate(variants) if not only or i == 0 or str(i) in only]
    res = {name: [] for name, *_ in variants}
    refs = {acq: their_detections(acq) for acq in acqs}  # before any raw data is loaded, the first run needs ~8 GB
    for acq in acqs:
        ref = after(run_tracker(refs[acq]), startup)
        if acq == acqs[0]:
            cut = after(track(refs[acq]), startup)
            cached = after(their_tracks(f"reference_full_acq{acq}.h5")[0], startup)
            print(f"acq {acq}, their side: {len(ref)} tracks with max_cost=10.0, {len(cut)} with max_cost=10 (cached file: {len(cached)}), "
                  f"{near(ref, cut):.0%} of the first near the second, {near(cut, ref):.0%} the other way")
        raw = f[f"acquisitions/{acq}/iq_frames"][()]
        made = {}
        for name, vol_kw, kw in variants:
            key = tuple(vol_kw.items())
            if key not in made:
                made[key] = volumes(raw, **vol_kw)
            p, mags = made[key]
            T, n_points, n_live = guided(p, mags, **kw)
            # a real guided version also beamforms the thin sample the weights come from (some of it twice, so this is an upper bound)
            sample = len(p.coarse_pts) / vol_kw["gram_step"] if "gram_step" in vol_kw and kw.get("period", 1) > 1 else 0
            base = T if name == variants[0][0] else res[variants[0][0]][-1][0]
            res[name].append((T, ref, base, (n_points + sample) / len(p.coarse_pts), n_live))
        del raw, made
        print(f"acq {acq} done", flush=True)

    pts = lambda X: sum(t["length"] for t in X)
    print(f"\n{len(acqs)} acquisitions, frames {startup}+{'':24s} points beamformed  live tracks  tracks  finds their track points  near theirs  finds the default's")
    for name, *_ in variants:
        rs = res[name]
        found = sum(near(r, T) * pts(r) for T, r, *_ in rs) / sum(pts(r) for _, r, *_ in rs)
        agree = sum(near(T, r) * pts(T) for T, r, *_ in rs) / max(sum(pts(T) for T, *_ in rs), 1)
        same = sum(near(d, T) * pts(d) for T, _, d, *_ in rs) / sum(pts(d) for _, _, d, *_ in rs)
        print(f"  {name:48s} {np.mean([r[3] for r in rs]):8.0%}        {np.mean([r[4] for r in rs]):6.0f}    {sum(len(T) for T, *_ in rs):5d}          {found:4.0%}              {agree:4.0%}          {same:4.0%}")
    print(f"  {'their pipeline':48s}                           {sum(len(r) for _, r, *_ in res[variants[0][0]]):5d}")


if __name__ == "__main__":
    cost() if "cost" in sys.argv else main()
