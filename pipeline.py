# D14: the whole thing, one frame at a time, on the gpu
# raw frame in -> bubble positions out, only ever using frames already seen
#   preprocess -> beamform coarse grid -> svd clutter filter (last 64 frames) -> detect -> fine patch per detection
# tracking isn't in here yet, their tracker still wants every frame at once

import time
from collections import deque

import scipy.linalg
from cupyx.scipy.ndimage import gaussian_filter as gaussian_filter_gpu
from cupyx.scipy.ndimage import maximum_filter as maximum_filter_gpu

from gpu import *
from kernels import apply_weights_triton, das_triton, gram_row_triton


def knee_gpu(zs):
    # algo.knee on the gpu, same thresholds
    # the gaussian smoothing is done with a fixed-size fft instead of cupyx's gaussian_filter1d:
    # cupyx compiles a new gpu kernel for every filter length (600-900 ms each), and the length here
    # is 1% of the pool size, which changes nearly every frame
    zs = cp.sort(zs.astype(cp.float64))[::-1]
    n = len(zs)
    sigma = max(1, n // 100)
    r = int(4.0 * sigma + 0.5)  # scipy's default filter radius
    t = cp.arange(-r, r + 1, dtype=cp.float64)
    wts = cp.exp(-0.5 * (t / sigma) ** 2)
    wts /= wts.sum()
    padded = cp.concatenate([zs[:r][::-1], zs, zs[-r:][::-1]])  # mirrored ends, scipy's default
    size = max(1 << 16, 1 << int(n + 2 * r - 1).bit_length())   # power of 2, so only a couple of sizes ever occur
    smooth = cp.fft.irfft(cp.fft.rfft(padded, size) * cp.fft.rfft(wts, size), size)[2 * r:2 * r + n]
    bend = cp.gradient(cp.gradient(smooth))
    return zs[n // 20 + int(cp.argmax(bend[n // 20:]))]


class Pipeline:
    def __init__(self, planes=None, n=64, c=13, min_hist=24, block=256, refine=True, profile=False,
                 knee_frames=64, min_peaks=250, alpha=0.05):
        self.n, self.c, self.min_hist, self.block, self.refine, self.profile = n, c, min_hist, block, refine, profile
        self.knee_frames, self.min_peaks, self.alpha = knee_frames, min_peaks, alpha

        # grids. fine = their 0.2 mm grid, coarse = every 2nd point of it in z and x
        pts, self.x, self.y, self.z = build_grid(planes)
        self.nz, self.ny, self.nx = len(self.z), len(self.y), len(self.x)
        self.fine_pts = cp.asarray(pts, dtype=cp.float32)   # (Z * Y * X, 3)
        self.fine_ttx = tx_arrivals_gpu(self.fine_pts)      # (A, Z * Y * X), once, looked up by index for patches
        zi, yi, xi = np.meshgrid(np.arange(0, self.nz, 2), np.arange(self.ny), np.arange(0, self.nx, 2), indexing="ij")
        self.coarse_shape = zi.shape                         # (Zc, Y, Xc)
        idx = cp.asarray((zi * self.ny + yi) * self.nx + xi).ravel()
        self.coarse_pts = cp.ascontiguousarray(self.fine_pts[idx])
        self.coarse_ttx = cp.ascontiguousarray(self.fine_ttx[:, idx])

        # the last n frames, written round-robin: slot = frame number % n
        self.img_hist = cp.zeros((n, len(idx)), dtype=cp.complex64)
        self.ch_hist = cp.zeros((n, n_ang, n_rows, n_el, n_s), dtype=cp.complex64)
        self.gram = np.zeros((n, n), dtype=np.complex128)    # frame-against-frame products, small, lives on the cpu
        self.count = 0

        # detector state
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

    def detect(self, mag, sigma=0.5, min_distance=1):
        # algo.detect for one frame, sizes already scaled for the coarse grid. mag (Y, Zc, Xc) -> peak indices (N, 3)
        sm = gaussian_filter_gpu(mag, sigma=(0, sigma, sigma))
        n_valid = cp.maximum((sm > 0).sum(axis=(1, 2)), 1)
        f1, f2 = sm.sum(axis=(1, 2)) / n_valid, (sm * sm).sum(axis=(1, 2)) / n_valid
        a = self.alpha
        self.m1, self.m2 = (f1, f2) if self.m1 is None else ((1 - a) * self.m1 + a * f1, (1 - a) * self.m2 + a * f2)
        zs = (sm - self.m1[:, None, None]) / cp.sqrt(cp.maximum(self.m2 - self.m1 ** 2, 1e-20))[:, None, None]
        is_peak = (zs == maximum_filter_gpu(zs, size=2 * min_distance + 1)) & (zs > 2)
        peaks, peak_zs = cp.argwhere(is_peak), zs[is_peak]
        self.recent.append(peak_zs)
        pooled = cp.concatenate(list(self.recent))
        if len(pooled) < self.min_peaks:
            return peaks[:0]
        return peaks[peak_zs >= knee_gpu(pooled)]

    def y_centroid(self, mag, peaks):
        # brightness-weighted y over the 3x3x3 box around each coarse peak, mm
        if self.ny == 1:
            return self.y[cp.asnumpy(peaks[:, 0])] * 1e3
        d = cp.arange(-1, 2)
        iy = cp.clip(peaks[:, 0, None] + d, 0, self.ny - 1)
        iz = cp.clip(peaks[:, 1, None] + d, 0, mag.shape[1] - 1)
        ix = cp.clip(peaks[:, 2, None] + d, 0, mag.shape[2] - 1)
        box = cp.asnumpy(mag[iy[:, :, None, None], iz[:, None, :, None], ix[:, None, None, :]])  # (N, 3, 3, 3)
        w = box - box.min(axis=(1, 2, 3), keepdims=True)
        return (w.sum(axis=(2, 3)) * self.y[cp.asnumpy(iy)]).sum(axis=1) / np.maximum(w.sum(axis=(1, 2, 3)), 1e-30) * 1e3

    def refine_patches(self, filt_ch, peaks, half=4, window=5):
        # algo.refine_patch for every detection at once: beamform a 9x9 patch of the fine grid around each one
        # (in its own y plane), then centroid around the patch's peak. -> x, z in mm, each (N,)
        iy = peaks[:, 0]
        iz = cp.clip(2 * peaks[:, 1], half, self.nz - half - 1)  # coarse index -> fine index
        ix = cp.clip(2 * peaks[:, 2], half, self.nx - half - 1)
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

        img = das_triton(frame, self.coarse_pts, self.coarse_ttx, self.block)
        self.tick("beamform coarse grid")

        slot = self.count % self.n
        self.count += 1
        m = min(self.count, self.n)
        self.img_hist[slot] = img
        self.ch_hist[slot] = frame
        row = cp.asnumpy(gram_row_triton(self.img_hist, img))
        self.gram[slot, :], self.gram[:, slot] = row, row.conj()
        self.tick("history + gram row")
        if m < self.min_hist:
            return np.empty((0, 3))

        w = self.weights(m, slot)
        self.tick("svd weights")

        mag = cp.abs(apply_weights_triton(self.img_hist[:m], w)).reshape(self.coarse_shape).transpose(1, 0, 2)  # (Y, Zc, Xc)
        self.tick("filter image")

        peaks = self.detect(mag)
        self.tick("detect")
        if len(peaks) == 0:
            return np.empty((0, 3))

        y_mm = self.y_centroid(mag, peaks)
        if self.refine:
            filt_ch = apply_weights_triton(self.ch_hist[:m], w)
            self.tick("filter channels")
            x_mm, z_mm = self.refine_patches(filt_ch, peaks)
            self.tick("fine patches")
        else:
            p = cp.asnumpy(peaks)
            x_mm, z_mm = self.x[2 * p[:, 2]] * 1e3, self.z[2 * p[:, 1]] * 1e3
        return np.stack([x_mm, y_mm, z_mm], axis=1)
