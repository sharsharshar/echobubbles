# D14: one frame at a time on the gpu, only using frames already seen
#   preprocess -> beamform coarse grid -> svd clutter filter (last 64 frames) -> detect -> positions
# no tracking in here: tracker.py links the positions frame by frame. the comparisons run their tracker over all the
# frames afterwards (vs_reference.py)

import ctypes
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cupyx
import scipy.linalg

from gpu import *
from kernels import (GRAM_BLOCK, PITCH_X, X_FIRST, apply_weights_triton, boxes_triton, das_grid_triton, das_triton,
                     depth_stats_triton, filtered_magnitude_triton, gram_row_triton, peak_list_triton, rx_xy,
                     smooth_partial_triton, upsample_triton, wrap)


def one_blas_thread():
    # scipy's blas only, numpy has its own copy. its threads cost ~0.8 ms per frame on a 64 x 64 matrix
    for path in Path(scipy.__file__).parent.parent.glob("scipy.libs/*openblas*"):
        lib = ctypes.CDLL(str(path))
        if hasattr(lib, "scipy_openblas_set_num_threads"):
            lib.scipy_openblas_set_num_threads(1)


one_blas_thread()


def as_int16(raw):
    # complex64 (A, R, E, S) -> int16 (A, R, E, S, 2). samples are whole numbers, half as much to upload
    return np.ascontiguousarray(raw.view(np.float32).reshape(*raw.shape, 2).astype(np.int16))


def knee_gpu(zs):
    # algo.knee, same thresholds. smoothing by fft of a fixed size: cupyx's gaussian_filter1d
    # compiles a new kernel for every filter length, and the length changes nearly every frame
    rising = cp.sort(zs).astype(cp.float64)  # sorting them as float32 is quicker, same order
    n = len(rising)
    sigma = max(1, n // 100)
    r = int(4.0 * sigma + 0.5)  # scipy's filter radius
    size = next(s for s in FFT_SIZES if s >= n + 2 * r)
    if (sigma, size) not in WTS_FFT:
        if len(WTS_FFT) > 200:
            WTS_FFT.clear()
        t = cp.arange(-r, r + 1, dtype=cp.float64)
        wts = cp.exp(-0.5 * (t / sigma) ** 2)
        WTS_FFT[sigma, size] = cp.fft.rfft(wts / wts.sum(), size)
    if size not in PADDED:
        PADDED[size] = cp.empty(size, dtype=cp.float64)
    padded = mirror_padded(rising, n, r, PADDED[size])
    smooth = cp.fft.irfft(cp.fft.rfft(padded) * WTS_FFT[sigma, size], size)[2 * r:2 * r + n]
    bend = second_gradient(smooth, n, size=n)
    return rising[n - 1 - n // 20 - cp.argmax(bend[n // 20:])]  # 0-d gpu array


FFT_SIZES = sorted(m << k for k in range(15, 24) for m in (2, 3))
WTS_FFT, PADDED = {}, {}

# sorted values largest first, r mirrored values each side (scipy's edge mode), zeros after
mirror_padded = cp.ElementwiseKernel(
    "raw float64 rising, int64 n, int64 r", "float64 out",
    """
    long long j = i - r;
    if (j < 0) j = -j - 1;
    if (i >= n + 2 * r) out = 0;
    else out = rising[n - 1 - (j >= n ? 2 * n - 1 - j : j)];
    """, "mirror_padded")

# cp.gradient(cp.gradient(f)) in one call
second_gradient = cp.ElementwiseKernel(
    "raw float64 f, int64 n", "float64 out",
    """
    #define G(j) ((j) == 0 ? f[1] - f[0] : ((j) == n - 1 ? f[n - 1] - f[n - 2] : (f[(j) + 1] - f[(j) - 1]) * 0.5))
    out = i == 0 ? G(1) - G(0) : (i == n - 1 ? G(n - 1) - G(n - 2) : (G(i + 1) - G(i - 1)) * 0.5);
    """, "second_gradient")


# every 2nd of the 25 y planes, see notes.md
PLANES = tuple(range(0, int(cfg["num_elev_planes"]), 2))

# a frame has ~1,050 peaks before the threshold, 1 in 100 has over 1,900. reading back room for this many costs less than
# asking how many first
MAX_PEAKS = 4096
MAX_BOXES = 2048  # and the values around this many. 4 of 1,302 frames had more, detect() goes back for those


class Pipeline:
    def __init__(self, planes=PLANES, n=64, c=13, min_hist=24, block=64, warps=1, refine=False, profile=False,
                 knee_frames=64, min_peaks=250, alpha=0.05, step=2, offset=0, elem_step=1, angles=None, exact_gram=False,
                 gram_step=16, linear=False, knee_every=4, floor=3.0, depth_mm=1.0, knee_scale=0.95,
                 delay=0):
        # floor       the svd filter removes every component over floor x the noise floor, so more when tissue moves.
        #             None: always c of n
        # depth_mm    the detector's background is per depth, smoothed over this much. None: one per y plane
        # knee_scale  the detection threshold as a share of their knee
        # planes      which y planes to image, None for all 25
        # step        coarse grid = every step-th fine point in z and x, starting at offset
        # elem_step   receive on every elem_step-th element along x
        # angles      which transmit angles to use (2 or 4)
        # refine      fine patch around each detection, moves x/z onto the full-grid position
        # exact_gram  svd matrix products all in float64 (slower, see gram_row_kernel)
        # gram_step   svd matrix from every gram_step-th coarse point, 1 for all of them
        # linear      beamform by interpolating between two samples like mach does, not from 2x upsampled ones (slower)
        # knee_every  work out the detection threshold every knee_every-th frame, the last one holds in between
        # delay       clean the frame `delay` back from the newest, step() then returns frame self.frame_out
        self.n, self.c, self.min_hist, self.block, self.refine, self.profile = n, c, min_hist, block, refine, profile
        self.warps = warps
        self.knee_frames, self.min_peaks, self.alpha = knee_frames, min_peaks, alpha
        self.knee_every, self.threshold = knee_every, None
        self.floor, self.removed, self.knee_scale = floor, 0, knee_scale
        self.step_xz, self.offset, self.elem_step, self.exact_gram = step, offset, elem_step, exact_gram
        self.gram_step, self.delay, self.frame_out = gram_step, delay, -1
        self.angles = list(range(n_ang)) if angles is None else list(angles)
        e = cp.arange(0, n_el, elem_step)
        self.geom = (cp.ascontiguousarray(rx_xy.reshape(n_rows, n_el, 2)[:, e].reshape(-1, 2)), n_rows, len(e), X_FIRST, PITCH_X * elem_step)

        # fine = their 0.2 mm grid in (z, y, x) order
        pts, self.x, self.y, self.z = build_grid(None if planes is None else list(planes))
        self.nz, self.ny, self.nx = len(self.z), len(self.y), len(self.x)
        self.fine_pts = cp.asarray(pts, dtype=cp.float32)   # (Z * Y * X, 3)
        self.fine_ttx = tx_arrivals_gpu(self.fine_pts)      # (A, Z * Y * X)
        # coarse points in (z, x, y) order so a block of them is narrow in x (das_kernel_fast's column skipping)
        self.zc, self.xc = self.z[offset::step], self.x[offset::step]
        zi, xi, yi = np.meshgrid(np.arange(offset, self.nz, step), np.arange(offset, self.nx, step), np.arange(self.ny), indexing="ij")
        self.coarse_shape = zi.shape                         # (Zc, Xc, Y)
        idx = cp.asarray((zi * self.ny + yi) * self.nx + xi).ravel()
        self.coarse_pts = cp.ascontiguousarray(self.fine_pts[idx])
        self.coarse_ttx = cp.ascontiguousarray(self.fine_ttx[self.angles][:, idx])
        axes = [cp.asarray(a, dtype=cp.float32) for a in (self.xc, self.y, self.zc)]
        row_y = cp.ascontiguousarray(self.geom[0][::len(e), 1])
        self.grid = [wrap(a) for a in (*axes, row_y, self.coarse_ttx)]
        # the upsampled kernel does planes y and -y together, so it needs both
        self.linear = linear or not np.allclose(self.y, -self.y[::-1])

        # last n frames, slot = frame number % n
        self.img_hist = cp.zeros((n, len(idx)), dtype=cp.complex64)
        if refine:
            self.ch_hist = cp.zeros((n, n_ang, n_rows, n_el, n_s), dtype=cp.complex64)
        # the points the svd matrix is made from, side by side in memory
        self.gram_hist = self.img_hist if gram_step == 1 else cp.zeros((n, len(range(0, len(idx), gram_step))), dtype=cp.complex64)
        self.gram_parts = cp.empty((n, -(-self.gram_hist.shape[1] // GRAM_BLOCK)), dtype=cp.complex128)
        self.gram = np.zeros((n, n), dtype=np.complex128)
        self.count = 0

        # step_ahead: the frame being beamformed ahead, in two pieces because finish() waits for the gpu twice: for the
        # svd matrix row and for the peaks. the first is the biggest, it has to last while the cpu works out the svd
        # weights. cut at whole tiles (4 rows). the second keeps the gpu busy after we return, while the caller does
        # something with the positions. frames that work out the threshold wait a third time, see detect()
        cuts = [0, 4 * round(len(self.zc) * 0.6 / 4), len(self.zc)]
        self.pieces = list(zip(cuts[:-1], cuts[1:]))
        self.ahead, self.todo = None, []

        # detector sizes are in fine-grid pixels (sigma 1, min distance 2), scaled to the coarse grid
        sigma, self.min_distance = 1 / step, max(1, round(2 / step))
        taps = np.arange(-int(4 * sigma + 0.5), int(4 * sigma + 0.5) + 1)
        wts = np.exp(-0.5 * (taps / sigma) ** 2)
        self.smooth_wts = cp.asarray(wts / wts.sum(), dtype=cp.float32)
        # row i: how much every depth counts towards the background at depth i
        rows = np.eye(len(self.zc))
        self.depth_mix = cp.asarray(np.ones_like(rows) if depth_mm is None else
                                    gaussian_filter1d(rows, depth_mm * 1e-3 / (self.zc[1] - self.zc[0]), axis=0),
                                    dtype=cp.float32)
        self.pool, self.pool_sizes = None, deque()

        # the filtered image and what the detector works in, the same memory every frame
        n_z, n_x, n_y = self.coarse_shape
        self.mag, self.sm = [cp.empty((n_y, n_z, n_x), dtype=cp.float32) for _ in range(2)]
        self.partial = cp.empty((n_y, n_z, 3), dtype=cp.float32)
        self.stats_state, self.stats = [cp.zeros((2, n_y, n_z), dtype=cp.float32) for _ in range(2)]
        self.alphas = [wrap(cp.array([a], dtype=cp.float32)) for a in (1.0, self.alpha)]  # first frame, later frames
        self.first = True
        self.n_peaks = cp.zeros(1, dtype=cp.int32)
        self.peak_idx, self.peak_z = cp.empty(self.mag.size, dtype=cp.int32), cp.empty(self.mag.size, dtype=cp.float32)
        self.boxes = cp.empty((MAX_BOXES, 27), dtype=cp.float32)

        # self.wrapped.mag is self.mag the way the kernels take it, and so on
        self.wrapped = SimpleNamespace(**{name: wrap(getattr(self, name)) for name in (
            "img_hist", "gram_hist", "gram_parts", "mag", "smooth_wts", "sm", "partial", "depth_mix", "stats_state",
            "stats", "n_peaks", "peak_idx", "peak_z", "boxes")})
        self.times = {}

    def tick(self, name):
        if self.profile:
            cp.cuda.Device().synchronize()
            now = time.perf_counter()
            self.times[name] = self.times.get(name, 0.0) + now - self.clock
            self.clock = now

    def fetch(self, *arrays, queue=True):
        # gpu arrays -> numpy. a piece of the next frame is queued behind the copies, so the gpu has work
        # while we wait for them and while the cpu uses them. queue=False: not this time
        out = [cupyx.empty_pinned(a.shape, a.dtype) for a in arrays]
        for a, o in zip(arrays, out):
            a.get(out=o, blocking=False)
        copied = cp.cuda.get_current_stream().record()
        if queue:
            self.work_ahead()
        copied.synchronize()
        return out

    def work_ahead(self):
        if self.todo:
            img, _, ch = self.ahead
            self.beamform(ch, img, *self.todo.pop(0))

    def weights(self, m, slot):
        # algo.svd_weights for one frame: (identity - top top^H)[slot], top = the strongest eigenvectors, tissue
        if self.floor is None:
            c = max(1, round(self.c * m / self.n))
            _, top = scipy.linalg.eigh(self.gram[:m, :m], subset_by_index=[m - c, m - 1])
        else:
            # noise floor = average eigenvalue below the strongest `most`
            most = min(round(0.47 * self.n), m // 2)
            ev, top = scipy.linalg.eigh(self.gram[:m, :m], subset_by_index=[m - most, m - 1])
            noise = (np.trace(self.gram[:m, :m]).real - ev.sum()) / (m - most)
            c = min(max(int((ev > self.floor * noise).sum()), round(m / 8), 1), most)
            top = top[:, most - c:]
        self.removed = c
        w = -top[slot] @ top.conj().T
        w[slot] += 1
        return cp.asarray(w.astype(np.complex64))

    def detect(self):
        # algo.detect for one frame, self.mag (Y, Zc, Xc) -> peak indices (N, 3) numpy, as (y, z, x), and the
        # values around each peak (N, 3, 3, 3), which centroid() needs
        t = self.wrapped
        smooth_partial_triton(t.mag, t.smooth_wts, t.sm, t.partial)
        depth_stats_triton(t.partial, t.depth_mix, t.stats_state, t.stats, self.alphas[0 if self.first else 1])
        self.first = False
        self.n_peaks.fill(0)
        peak_list_triton(t.sm, t.stats, t.n_peaks, t.peak_idx, t.peak_z, self.min_distance)
        boxes_triton(t.mag, t.n_peaks, t.peak_idx, t.boxes)
        # when the threshold is due, the next frame's piece goes behind that instead, or it would wait for the piece
        due = self.threshold is None or self.count % self.knee_every == 0
        n, flat, peak_zs, boxes = self.fetch(self.n_peaks, self.peak_idx[:MAX_PEAKS], self.peak_z[:MAX_PEAKS], self.boxes, queue=not due)
        n = int(n[0])
        if n > len(flat):
            flat, peak_zs = cp.asnumpy(self.peak_idx[:n]), cp.asnumpy(self.peak_z[:n])
        if n > len(boxes):
            more = cp.empty((n, 27), dtype=cp.float32)
            boxes_triton(t.mag, t.n_peaks, t.peak_idx, wrap(more))
            boxes = cp.asnumpy(more)
        # pool = the last knee_frames frames' peaks
        drop = self.pool_sizes.popleft() if len(self.pool_sizes) == self.knee_frames else 0
        self.pool_sizes.append(n)
        new = self.peak_z[:n]
        self.pool = new.copy() if self.pool is None else cp.concatenate([self.pool[drop:], new])
        if len(self.pool) < self.min_peaks:
            return np.empty((0, 3), dtype=np.int64), np.empty((0, 3, 3, 3), dtype=np.float32)
        if due:
            self.threshold = self.knee_scale * float(self.fetch(knee_gpu(self.pool))[0])
        keep = np.flatnonzero(peak_zs[:n] >= self.threshold)
        keep = keep[np.argsort(flat[keep])]  # the peak list is unordered
        return np.stack(np.unravel_index(flat[keep], self.mag.shape), axis=1), boxes[keep].reshape(-1, 3, 3, 3)

    def centroid(self, peaks, box):
        # algo.localize with window 3, all peaks at once, both from detect() -> (N, 3) mm (x, y, z)
        p = peaks
        d = np.arange(-1, 2)
        raw = [p[:, i, None] + d for i in range(3)]                          # y, z, x indices, (N, 3) each
        inside = [(i >= 0) & (i < s) for i, s in zip(raw, self.mag.shape)]
        iy, iz, ix = [np.clip(i, 0, s - 1) for i, s in zip(raw, self.mag.shape)]
        ok = inside[0][:, :, None, None] & inside[1][:, None, :, None] & inside[2][:, None, None, :]
        w = np.where(ok, box - np.where(ok, box, np.inf).min(axis=(1, 2, 3), keepdims=True), 0)
        total = w.sum(axis=(1, 2, 3))
        safe = np.where(total > 0, total, 1)
        out = np.empty((len(p), 3))
        for col, axis, idx, sums, peak in [(0, self.xc, ix, (1, 2), p[:, 2]), (1, self.y, iy, (2, 3), p[:, 0]), (2, self.zc, iz, (1, 3), p[:, 1])]:
            c = (w.sum(axis=sums) * axis[idx]).sum(axis=1) / safe
            out[:, col] = np.where(total > 0, c, axis[peak]) * 1e3
        return out

    def refine_patches(self, filt_ch, peaks, half=4, window=5):
        # algo.refine_patch, all detections at once: 9x9 fine patch in each one's y plane -> x, z in mm
        peaks = cp.asarray(peaks)
        iy = peaks[:, 0]
        iz = cp.clip(self.step_xz * peaks[:, 1] + self.offset, half, self.nz - half - 1)  # coarse -> fine index
        ix = cp.clip(self.step_xz * peaks[:, 2] + self.offset, half, self.nx - half - 1)
        d = cp.arange(-half, half + 1)
        flat = (((iz[:, None, None] + d[None, :, None]) * self.ny + iy[:, None, None]) * self.nx + ix[:, None, None] + d[None, None, :]).ravel()
        patch = cp.abs(das_triton(filt_ch, self.fine_pts[flat], cp.ascontiguousarray(self.fine_ttx[:, flat]), self.block, warps=self.warps))
        patch = cp.asnumpy(patch).reshape(len(peaks), 2 * half + 1, 2 * half + 1)   # (N, z, x)
        iz, ix = cp.asnumpy(iz), cp.asnumpy(ix)

        h = window // 2
        inner = patch[:, h:-h, h:-h].reshape(len(patch), -1)
        pz, px = np.unravel_index(inner.argmax(axis=1), (2 * half + 1 - 2 * h,) * 2)
        rows, cols = pz[:, None] + np.arange(window), px[:, None] + np.arange(window)
        w = patch[np.arange(len(patch))[:, None, None], rows[:, :, None], cols[:, None, :]]
        w = w - w.min(axis=(1, 2), keepdims=True)
        total = np.maximum(w.sum(axis=(1, 2)), 1e-30)
        z_mm = (w.sum(axis=2) * self.z[iz[:, None] - half + rows]).sum(axis=1) / total * 1e3
        x_mm = (w.sum(axis=1) * self.x[ix[:, None] - half + cols]).sum(axis=1) / total * 1e3
        return x_mm, z_mm

    def upload(self, raw):
        # -> the preprocessed frame, and what beamform() takes: the elements and angles in use, upsampled
        frame = cp.asarray(raw)
        if frame.dtype == cp.int16:
            frame = frame.astype(cp.float32).view(cp.complex64)[..., 0]
        frame = preprocess(frame[None], cfg, xp=cp)[0]
        ch = frame if (self.elem_step == 1 and len(self.angles) == n_ang) else frame[self.angles][:, :, ::self.elem_step]
        # as int64 so the kernel reads re and im together
        return frame, ch if self.linear else wrap(upsample_triton(ch).view(cp.int64))

    def beamform(self, ch, img, z_from, z_to):
        # rows z_from to z_to of the coarse grid, into their place in img
        if self.linear:
            row = len(self.xc) * self.ny
            at = slice(z_from * row, z_to * row)
            img[at] = das_triton(ch, self.coarse_pts[at], self.coarse_ttx[:, at], self.block, warps=self.warps, geom=self.geom)
        else:
            das_grid_triton(ch, *self.grid, wrap(img), self.geom, z_from, z_to)

    def step(self, raw):
        # raw: one frame, numpy, (A, R, E, S) complex64 or (A, R, E, S, 2) int16 -> (N, 3) positions in mm (x, y, z)
        if self.profile:
            cp.cuda.Device().synchronize()
            self.clock = time.perf_counter()
        frame, ch = self.upload(raw)
        self.tick("upload + preprocess")
        img = cp.empty(len(self.coarse_pts), dtype=cp.complex64)
        self.beamform(ch, img, 0, len(self.zc))
        self.tick("beamform coarse grid")
        return self.finish(img, frame)

    def step_ahead(self, raw):
        # step(), overlapped: starts beamforming this frame and meanwhile finishes the one before.
        # returns the PREVIOUS call's positions (None the first time), the same ones step() gives.
        # after the last frame, step_ahead(None) returns what's left. don't mix with step() on one Pipeline
        before, self.ahead = self.ahead, None
        if raw is not None:
            frame, ch = self.upload(raw)
            self.ahead, self.todo = (cp.empty(len(self.coarse_pts), dtype=cp.complex64), frame, ch), list(self.pieces)
        if before is None:
            cp.cuda.get_current_stream().synchronize()  # raw can be reused once we return
        out = None if before is None else self.finish(*before[:2])
        while self.todo:  # frames that finish early (filter still filling, no detections)
            self.work_ahead()
        return out

    def finish(self, img, frame):
        # beamformed coarse image -> positions
        slot = self.count % self.n
        self.count += 1
        m = min(self.count, self.n)
        self.img_hist[slot] = img
        if self.refine:
            self.ch_hist[slot] = frame
        if self.gram_step > 1:
            self.gram_hist[slot] = img[::self.gram_step]
        t = self.wrapped
        gram_row_triton(t.gram_hist, t.gram_hist[slot], t.gram_parts, exact=self.exact_gram)
        row = self.fetch(self.gram_parts)[0].sum(axis=1)
        self.gram[slot, :], self.gram[:, slot] = row, row.conj()
        self.tick("history + gram row")
        self.frame_out = self.count - 1 - self.delay
        if m < self.min_hist or self.delay >= m:
            return np.empty((0, 3))

        w = self.weights(m, self.frame_out % self.n)
        self.tick("svd weights")

        filtered_magnitude_triton(t.img_hist[:m], w, t.mag)
        self.tick("filter image")

        peaks, boxes = self.detect()
        self.tick("detect")
        if len(peaks) == 0:
            return np.empty((0, 3))

        pos = self.centroid(peaks, boxes)
        self.tick("positions")
        if self.refine:
            filt_ch = apply_weights_triton(self.ch_hist[:m], w)
            self.tick("filter channels")
            pos[:, 0], pos[:, 2] = self.refine_patches(filt_ch, peaks)  # y stays from the coarse centroid
            self.tick("fine patches")
        return pos
