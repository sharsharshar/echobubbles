# D14: the whole thing, one frame at a time, on the gpu
# raw frame in -> bubble positions out, only ever using frames already seen
#   preprocess -> beamform coarse grid -> svd clutter filter (last 64 frames) -> detect
# refine=True adds a fine patch per detection. off by default: it costs ~3 ms a frame, moves positions onto
# where the full-grid pipeline puts them (median 60-80 um), and doesn't change jitter or which bubbles are found
# tracking isn't in here yet, their tracker still wants every frame at once

import time
from collections import deque

import scipy.linalg
from cupyx.scipy.ndimage import gaussian_filter as gaussian_filter_gpu
from cupyx.scipy.ndimage import maximum_filter as maximum_filter_gpu

from gpu import *
from kernels import (PITCH_X, X_FIRST, apply_weights_triton, das_triton, gram_row_triton, peaks_triton, rx_xy,
                     smooth_stats_triton)


def knee_gpu(zs):
    # algo.knee on the gpu, same thresholds
    # the gaussian smoothing is done with a fixed-size fft instead of cupyx's gaussian_filter1d:
    # cupyx compiles a new gpu kernel for every filter length (600-900 ms each), and the length here
    # is 1% of the pool size, which changes nearly every frame
    zs = cp.sort(zs.astype(cp.float64))[::-1]
    n = len(zs)
    sigma = max(1, n // 100)
    r = int(4.0 * sigma + 0.5)  # scipy's default filter radius
    size = next(s for s in FFT_SIZES if s >= n + 2 * r)
    if (sigma, size) not in WTS_FFT:  # the filter's transform only depends on these two, and they repeat
        if len(WTS_FFT) > 200:
            WTS_FFT.clear()
        t = cp.arange(-r, r + 1, dtype=cp.float64)
        wts = cp.exp(-0.5 * (t / sigma) ** 2)
        WTS_FFT[sigma, size] = cp.fft.rfft(wts / wts.sum(), size)
    padded = cp.concatenate([zs[:r][::-1], zs, zs[-r:][::-1]])  # mirrored ends, scipy's default
    smooth = cp.fft.irfft(cp.fft.rfft(padded, size) * WTS_FFT[sigma, size], size)[2 * r:2 * r + n]
    bend = cp.gradient(cp.gradient(smooth))
    return float(zs[n // 20 + int(cp.argmax(bend[n // 20:]))])


FFT_SIZES = sorted(m << k for k in range(15, 24) for m in (2, 3))  # 65536, 98304, 131072, ...: a short list, quick to transform
WTS_FFT = {}


# every 2nd of the 25 y planes. against their pipeline on 4 acquisitions this finds 62% of their track points
# (all 25: 64%) for about 2/3 of the time per frame. y positions move by a median 0.15 mm, y jitter is unchanged
PLANES = tuple(range(0, int(cfg["num_elev_planes"]), 2))


class Pipeline:
    def __init__(self, planes=PLANES, n=64, c=13, min_hist=24, block=128, refine=False, profile=False,
                 knee_frames=64, min_peaks=250, alpha=0.05, step=2, offset=0, elem_step=1, angles=None, exact_gram=True,
                 cupy_detect=False, delay=0):
        # ways to do less work, each one changes the result (see reductions.py):
        #   planes     which of the 25 y planes to image, None for all of them
        #   step       coarse grid = every step-th fine point in z and x, starting at offset
        #   elem_step  receive on every elem_step-th element along x
        #   angles     which transmit angles to use (2 or 4 of them)
        self.n, self.c, self.min_hist, self.block, self.refine, self.profile = n, c, min_hist, block, refine, profile
        self.knee_frames, self.min_peaks, self.alpha = knee_frames, min_peaks, alpha
        self.step_xz, self.offset, self.elem_step, self.exact_gram, self.cupy_detect = step, offset, elem_step, exact_gram, cupy_detect
        # delay: clean the frame `delay` back from the newest instead of the newest itself, so the filter has
        # frames on both sides of it. step(k) then returns the detections of frame k - delay (self.frame_out)
        self.delay, self.frame_out = delay, -1
        self.angles = list(range(n_ang)) if angles is None else list(angles)
        e = cp.arange(0, n_el, elem_step)
        self.geom = (cp.ascontiguousarray(rx_xy.reshape(n_rows, n_el, 2)[:, e].reshape(-1, 2)), n_rows, len(e), X_FIRST, PITCH_X * elem_step)

        # grids. fine = their 0.2 mm grid, coarse = every 2nd point of it in z and x
        pts, self.x, self.y, self.z = build_grid(None if planes is None else list(planes))
        self.nz, self.ny, self.nx = len(self.z), len(self.y), len(self.x)
        self.fine_pts = cp.asarray(pts, dtype=cp.float32)   # (Z * Y * X, 3)
        self.fine_ttx = tx_arrivals_gpu(self.fine_pts)      # (A, Z * Y * X), once, looked up by index for patches
        # coarse points are kept in (z, x, y) order, not the fine grid's (z, y, x): neighbours in memory are then
        # neighbours in x, which is what lets the beamforming kernel skip element columns per block
        self.zc, self.xc = self.z[offset::step], self.x[offset::step]
        zi, xi, yi = np.meshgrid(np.arange(offset, self.nz, step), np.arange(offset, self.nx, step), np.arange(self.ny), indexing="ij")
        self.coarse_shape = zi.shape                         # (Zc, Xc, Y)
        idx = cp.asarray((zi * self.ny + yi) * self.nx + xi).ravel()
        self.coarse_pts = cp.ascontiguousarray(self.fine_pts[idx])
        self.coarse_ttx = cp.ascontiguousarray(self.fine_ttx[self.angles][:, idx])

        # the last n frames, written round-robin: slot = frame number % n
        self.img_hist = cp.zeros((n, len(idx)), dtype=cp.complex64)
        if refine:  # channel history is only needed for the fine patches
            self.ch_hist = cp.zeros((n, n_ang, n_rows, n_el, n_s), dtype=cp.complex64)
        self.gram = np.zeros((n, n), dtype=np.complex128)    # frame-against-frame products, small, lives on the cpu
        self.count = 0

        # detector. its sizes are in fine-grid pixels (sigma 1, min distance 2), scaled down for the coarse grid
        sigma, self.min_distance = 1 / step, max(1, round(2 / step))
        taps = np.arange(-int(4 * sigma + 0.5), int(4 * sigma + 0.5) + 1)  # scipy's gaussian_filter weights
        wts = np.exp(-0.5 * (taps / sigma) ** 2)
        self.smooth_wts = cp.asarray(wts / wts.sum())
        self.m1 = self.m2 = None
        self.recent = deque(maxlen=knee_frames)
        self.times = {}

    def tick(self, name):
        if self.profile:
            cp.cuda.Device().synchronize()
            now = time.perf_counter()
            self.times[name] = self.times.get(name, 0.0) + now - self.clock
            self.clock = now

    def weights(self, m, slot):
        # same filter as algo.svd_weights: drop the c strongest components of the window, keep the newest frame
        # only the strongest c eigenvectors are needed: weights = (identity - top top^H)[slot]
        # asking for just those c is ~6x quicker than the full decomposition (0.3 ms vs 1.7 ms)
        c = max(1, round(self.c * m / self.n))
        _, top = scipy.linalg.eigh(self.gram[:m, :m], subset_by_index=[m - c, m - 1])
        w = -top[slot] @ top.conj().T
        w[slot] += 1
        return cp.asarray(w)

    def detect(self, mag):
        # algo.detect for one frame. mag (Y, Zc, Xc) gpu -> peak indices (N, 3) numpy, as (y, z, x)
        # smoothing and the peak test are triton kernels, the per-plane running averages are a few numbers on the cpu
        sm, stats = smooth_stats_triton(mag, self.smooth_wts)
        n_valid = np.maximum(stats[:, 2], 1)
        f1, f2 = stats[:, 0] / n_valid, stats[:, 1] / n_valid
        a = self.alpha
        self.m1, self.m2 = (f1, f2) if self.m1 is None else ((1 - a) * self.m1 + a * f1, (1 - a) * self.m2 + a * f2)
        std = np.sqrt(np.maximum(self.m2 - self.m1 ** 2, 1e-20))
        z_at_peaks = peaks_triton(sm, cp.asarray(self.m1), cp.asarray(1 / std), self.min_distance)
        flat = cp.flatnonzero(z_at_peaks)
        peak_zs = z_at_peaks[flat]
        self.recent.append(peak_zs)
        pooled = cp.concatenate(list(self.recent))
        if len(pooled) < self.min_peaks:
            return np.empty((0, 3), dtype=np.int64)
        threshold = knee_gpu(pooled)
        flat, peak_zs = cp.asnumpy(flat), cp.asnumpy(peak_zs)  # ~1000 values, the rest is quicker on the cpu
        return np.stack(np.unravel_index(flat[peak_zs >= threshold], mag.shape), axis=1)

    def detect_cupy(self, mag):
        # the same thing with cupy calls, what detect was before the kernels. kept to check them against
        sm = gaussian_filter_gpu(mag, sigma=(0, 1 / self.step_xz, 1 / self.step_xz))
        n_valid = cp.maximum((sm > 0).sum(axis=(1, 2)), 1)
        f1, f2 = sm.sum(axis=(1, 2)) / n_valid, (sm * sm).sum(axis=(1, 2)) / n_valid
        a = self.alpha
        self.m1, self.m2 = (f1, f2) if self.m1 is None else ((1 - a) * self.m1 + a * f1, (1 - a) * self.m2 + a * f2)
        zs = (sm - self.m1[:, None, None]) / cp.sqrt(cp.maximum(self.m2 - self.m1 ** 2, 1e-20))[:, None, None]
        is_peak = (zs == maximum_filter_gpu(zs, size=2 * self.min_distance + 1)) & (zs > 2)
        peaks, peak_zs = cp.argwhere(is_peak), zs[is_peak]
        self.recent.append(peak_zs)
        pooled = cp.concatenate(list(self.recent))
        if len(pooled) < self.min_peaks:
            return np.empty((0, 3), dtype=np.int64)
        return cp.asnumpy(peaks[peak_zs >= knee_gpu(pooled)])

    def centroid(self, mag, peaks):
        # algo.localize with window 3, every peak at once: brightness-weighted centre of the 3x3x3 box
        # around each peak (smaller at the edges of the grid). -> (N, 3) mm (x, y, z)
        # the index sums run on the cpu (a few dozen peaks), the gpu only does one gather of the boxes
        p = peaks
        d = np.arange(-1, 2)
        raw = [p[:, i, None] + d for i in range(3)]                          # y, z, x indices, (N, 3) each
        inside = [(i >= 0) & (i < s) for i, s in zip(raw, mag.shape)]
        iy, iz, ix = [np.clip(i, 0, s - 1) for i, s in zip(raw, mag.shape)]
        flat = (iy[:, :, None, None] * mag.shape[1] + iz[:, None, :, None]) * mag.shape[2] + ix[:, None, None, :]
        box = cp.asnumpy(mag.ravel()[cp.asarray(flat.ravel())]).reshape(flat.shape)  # (N, 3, 3, 3)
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
        # algo.refine_patch for every detection at once: beamform a 9x9 patch of the fine grid around each one
        # (in its own y plane), then centroid around the patch's peak. -> x, z in mm, each (N,)
        peaks = cp.asarray(peaks)
        iy = peaks[:, 0]
        iz = cp.clip(self.step_xz * peaks[:, 1] + self.offset, half, self.nz - half - 1)  # coarse index -> fine index
        ix = cp.clip(self.step_xz * peaks[:, 2] + self.offset, half, self.nx - half - 1)
        d = cp.arange(-half, half + 1)
        flat = (((iz[:, None, None] + d[None, :, None]) * self.ny + iy[:, None, None]) * self.nx + ix[:, None, None] + d[None, None, :]).ravel()
        patch = cp.abs(das_triton(filt_ch, self.fine_pts[flat], cp.ascontiguousarray(self.fine_ttx[:, flat]), self.block))
        patch = cp.asnumpy(patch).reshape(len(peaks), 2 * half + 1, 2 * half + 1)   # (N, z, x), small, finish on the cpu
        iz, ix = cp.asnumpy(iz), cp.asnumpy(ix)

        h = window // 2
        inner = patch[:, h:-h, h:-h].reshape(len(patch), -1)
        pz, px = np.unravel_index(inner.argmax(axis=1), (2 * half + 1 - 2 * h,) * 2)
        rows, cols = pz[:, None] + np.arange(window), px[:, None] + np.arange(window)   # (N, window) inside the patch
        w = patch[np.arange(len(patch))[:, None, None], rows[:, :, None], cols[:, None, :]]
        w = w - w.min(axis=(1, 2), keepdims=True)
        total = np.maximum(w.sum(axis=(1, 2)), 1e-30)
        z_mm = (w.sum(axis=2) * self.z[iz[:, None] - half + rows]).sum(axis=1) / total * 1e3
        x_mm = (w.sum(axis=1) * self.x[ix[:, None] - half + cols]).sum(axis=1) / total * 1e3
        return x_mm, z_mm

    def step(self, raw):
        # raw (A, R, E, S) complex64 numpy, one frame as recorded -> (N, 3) positions in mm (x, y, z)
        if self.profile:
            cp.cuda.Device().synchronize()
            self.clock = time.perf_counter()
        frame = preprocess(cp.asarray(raw)[None], cfg, xp=cp)[0]
        self.tick("upload + preprocess")

        ch = frame if (self.elem_step == 1 and len(self.angles) == n_ang) else frame[self.angles][:, :, ::self.elem_step]
        img = das_triton(ch, self.coarse_pts, self.coarse_ttx, self.block, geom=self.geom)
        self.tick("beamform coarse grid")

        slot = self.count % self.n
        self.count += 1
        m = min(self.count, self.n)
        self.img_hist[slot] = img
        if self.refine:
            self.ch_hist[slot] = frame
        row = cp.asnumpy(gram_row_triton(self.img_hist, img, exact=self.exact_gram))
        self.gram[slot, :], self.gram[:, slot] = row, row.conj()
        self.tick("history + gram row")
        self.frame_out = self.count - 1 - self.delay
        if m < self.min_hist or self.delay >= m:
            return np.empty((0, 3))

        w = self.weights(m, self.frame_out % self.n)
        self.tick("svd weights")

        mag = cp.abs(apply_weights_triton(self.img_hist[:m], w)).reshape(self.coarse_shape)
        mag = cp.ascontiguousarray(mag.transpose(2, 0, 1))  # (Zc, Xc, Y) -> (Y, Zc, Xc)
        self.tick("filter image")

        peaks = self.detect_cupy(mag) if self.cupy_detect else self.detect(mag)
        self.tick("detect")
        if len(peaks) == 0:
            return np.empty((0, 3))

        pos = self.centroid(mag, peaks)
        self.tick("positions")
        if self.refine:
            filt_ch = apply_weights_triton(self.ch_hist[:m], w)
            self.tick("filter channels")
            pos[:, 0], pos[:, 2] = self.refine_patches(filt_ch, peaks)  # y stays from the coarse centroid
            self.tick("fine patches")
        return pos
