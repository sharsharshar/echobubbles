# where does the beamforming kernel's time go (coarse grid, 25 planes), about 2 min
# a copy of das_kernel_fast (before column skipping) with switches to turn parts off
# timings drift by 1-2 ms as the gpu warms up, so only compare numbers taken back to back
# also: the knee's smoothing as a triton kernel vs the fft that pipeline.py uses
import time

from gpu import *
from kernels import *

k = 100
pts, gx, gy, gz = build_grid()
coarse_np = pts.reshape(len(gz), len(gy), len(gx), 3)[::2, :, ::2].reshape(-1, 3)
coarse = cp.asarray(coarse_np, dtype=cp.float32)
frame = cp.asarray(iq[k])
t_tx = tx_arrivals_gpu(coarse)
P, N = len(coarse), n_rows * n_el
reads = P * N * n_ang


def t(fn, reps=7):
    fn()
    best = 1e9
    for _ in range(reps):
        cp.cuda.Device().synchronize()
        s = time.perf_counter()
        fn()
        cp.cuda.Device().synchronize()
        best = min(best, time.perf_counter() - s)
    return best * 1e3


# 1. how much of the work contributes nothing
used = cp.zeros(1, dtype=cp.float64)
ok_and_used = cp.zeros(1, dtype=cp.float64)
for i in range(0, P, 8192):
    p = coarse[i:i + 8192]
    d = p[:, None, :] - rx[None]
    lateral = cp.hypot(d[..., 0], d[..., 1])
    inside = lateral / (p[:, 2:3] / (2 * F_NUMBER)) <= 1          # apodization weight is not zero
    dist = cp.sqrt((d * d).sum(-1)) / C
    idx = (t_tx[:, i:i + 8192, None] + dist[None] - T0) * FS
    ok = (idx >= 0) & (idx < n_s - 1)
    used += inside.sum()
    ok_and_used += (ok & inside[None]).sum()
print(f"(point, channel) pairs with nonzero apodization: {float(used[0]) / (P * N):.1%}")
print(f"reads that add anything (nonzero apodization and echo inside the recording): {float(ok_and_used[0]) / reads:.1%}")


# 2. switch parts of the kernel off and see what the time does
@triton.jit
def das_ablate(ch_ptr, pts_ptr, rx_ptr, ttx_ptr, out_ptr, n_points, n_channels, n_samples,
               c, fs, f0, t0, f_number, BLOCK: tl.constexpr, N_ANG: tl.constexpr,
               GATHER: tl.constexpr, TRIG: tl.constexpr, APOD: tl.constexpr, GEOM: tl.constexpr, POLY: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_points
    px = tl.load(pts_ptr + 3 * offs, mask=mask, other=0.0)
    py = tl.load(pts_ptr + 3 * offs + 1, mask=mask, other=0.0)
    pz = tl.load(pts_ptr + 3 * offs + 2, mask=mask, other=1.0)
    ang = tl.arange(0, N_ANG)[:, None]
    mask2 = mask[None, :] & (ang >= 0)
    ttx = tl.load(ttx_ptr + ang * n_points + offs[None, :], mask=mask2, other=0.0)
    angle_base = ang * (n_channels * n_samples)
    acc_re = tl.zeros([N_ANG, BLOCK], dtype=tl.float32)
    acc_im = tl.zeros([N_ANG, BLOCK], dtype=tl.float32)
    for n in range(n_channels):
        ex = tl.load(rx_ptr + 2 * n)
        ey = tl.load(rx_ptr + 2 * n + 1)
        dx = px - ex
        dy = py - ey
        lateral2 = dx * dx + dy * dy
        if GEOM:
            dist = tl.sqrt(lateral2 + pz * pz) / c
        else:
            dist = (lateral2 + pz) * 0.01
        if POLY:
            # taper = sin^2(pi (1 - r)) on r in [0.5, 1], so the angle is in [0, pi/2]
            r = tl.sqrt(lateral2) * (2.0 * f_number) / pz
            y = 3.14159265 * (1.0 - r)
            y2 = y * y
            sy = y * (1.0 + y2 * (-1.0 / 6.0 + y2 * (1.0 / 120.0 + y2 * (-1.0 / 5040.0 + y2 * (1.0 / 362880.0)))))
            apod = tl.where(r <= 0.5, 1.0, tl.where(r <= 1.0, sy * sy, 0.0))
            # phase in whole turns, keep the fraction in [-0.5, 0.5], take sin/cos of half the angle, then double it
            turns = f0 * dist
            h = 3.14159265 * (turns - tl.floor(turns + 0.5))
            h2 = h * h
            sh = h * (1.0 + h2 * (-1.0 / 6.0 + h2 * (1.0 / 120.0 + h2 * (-1.0 / 5040.0 + h2 * (1.0 / 362880.0)))))
            ch_ = 1.0 + h2 * (-0.5 + h2 * (1.0 / 24.0 + h2 * (-1.0 / 720.0 + h2 * (1.0 / 40320.0 + h2 * (-1.0 / 3628800.0)))))
            rot_re = (apod * (ch_ * ch_ - sh * sh))[None, :]
            rot_im = (apod * (2.0 * sh * ch_))[None, :]
        elif APOD:
            r = tl.sqrt(lateral2) * (2.0 * f_number) / pz
            taper = 0.5 * (1.0 + tl.cos(3.14159265 * (r - 0.5) / 0.5))
            apod = tl.where(r <= 0.5, 1.0, tl.where(r <= 1.0, taper, 0.0))
        else:
            apod = lateral2 * 0.0 + 1.0
        if POLY:
            pass
        elif TRIG:
            phase = 6.28318531 * f0 * dist
            rot_re = (apod * tl.cos(phase))[None, :]
            rot_im = (apod * tl.sin(phase))[None, :]
        else:
            rot_re = apod[None, :]
            rot_im = (apod * 0.5)[None, :]
        idx = (ttx + dist[None, :] - t0) * fs
        i0f = tl.floor(idx)
        w = idx - i0f
        i0 = i0f.to(tl.int32)
        ok = mask2 & (i0 >= 0) & (i0 < n_samples - 1)
        if GATHER:
            at = 2 * (angle_base + n * n_samples + i0)
            s_re = (1.0 - w) * tl.load(ch_ptr + at, mask=ok, other=0.0) + w * tl.load(ch_ptr + at + 2, mask=ok, other=0.0)
            s_im = (1.0 - w) * tl.load(ch_ptr + at + 1, mask=ok, other=0.0) + w * tl.load(ch_ptr + at + 3, mask=ok, other=0.0)
        else:
            s_re = tl.where(ok, 1.0 - w, 0.0)
            s_im = tl.where(ok, w, 0.0)
        acc_re += s_re * rot_re - s_im * rot_im
        acc_im += s_re * rot_im + s_im * rot_re
    phase = 6.28318531 * f0 * ttx
    co = tl.cos(phase)
    si = tl.sin(phase)
    tl.store(out_ptr + 2 * offs, tl.sum(acc_re * co - acc_im * si, axis=0), mask=mask)
    tl.store(out_ptr + 2 * offs + 1, tl.sum(acc_re * si + acc_im * co, axis=0), mask=mask)


ch = cp.ascontiguousarray(frame.reshape(n_ang, -1, n_s))
out = cp.empty(P, dtype=cp.complex64)
tt = torch.from_dlpack
args = (as_floats(ch), tt(coarse), tt(rx_xy), tt(t_tx), as_floats(out), P, N, n_s, C, FS, F0, T0, F_NUMBER)


def run(block=256, warps=None, **flags):
    f = dict(GATHER=True, TRIG=True, APOD=True, GEOM=True, POLY=False)
    f.update(flags)
    kw = dict(num_warps=warps) if warps else {}
    das_ablate[(triton.cdiv(P, block),)](*args, BLOCK=block, N_ANG=n_ang, **f, **kw)


base = t(run)
print(f"\ncoarse grid, 25 planes: {P} points, {reads / 1e9:.2f} billion reads")
print(f"full kernel                         {base:6.2f} ms   {base * 1e-3 / reads * 1e12:5.1f} ps/read")
for name, flags in [("without the sample reads", dict(GATHER=False)),
                    ("without cos/sin of the phase", dict(TRIG=False)),
                    ("without the apodization", dict(APOD=False)),
                    ("without the distance sqrt", dict(GEOM=False)),
                    ("without phase and apodization", dict(TRIG=False, APOD=False)),
                    ("without any of the four", dict(GATHER=False, TRIG=False, APOD=False, GEOM=False))]:
    ms = t(lambda: run(**flags))
    print(f"{name:35s} {ms:6.2f} ms   saves {base - ms:5.2f} ms ({(base - ms) / base:4.0%})")

# 3. cheaper sin/cos: polynomials instead of the library calls
run()
exact = out.copy()
run(POLY=True)
rel = cp.abs(out - exact) / cp.abs(exact).mean()
ms = t(lambda: run(POLY=True))
print(f"\npolynomial sin/cos                  {ms:6.2f} ms   saves {base - ms:5.2f} ms ({(base - ms) / base:4.0%})   image differs by median {float(cp.median(rel)):.1e}, max {float(rel.max()):.1e}")
print("polynomial + block size x warps (ms):")
for block in [64, 128, 256, 512]:
    print(f"  BLOCK {block:4d}: " + "  ".join(f"w{w} {t(lambda: run(block, w, POLY=True), 4):6.2f}" for w in [1, 2, 4, 8, 16]))


# 4. the knee's smoothing as a triton kernel vs the fft
@triton.jit
def smooth_kernel(z_ptr, w_ptr, out_ptr, n, r, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    acc = tl.zeros([BLOCK], dtype=tl.float64)
    for i in range(2 * r + 1):
        j = offs + i - r
        j = tl.where(j < 0, -j - 1, j)            # mirror at the ends
        j = tl.where(j >= n, 2 * n - 1 - j, j)
        acc += tl.load(w_ptr + i) * tl.load(z_ptr + j, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc, mask=mask)


def smooth_triton(zs, sigma, block=256):
    r = int(4.0 * sigma + 0.5)
    x = cp.arange(-r, r + 1, dtype=cp.float64)
    wts = cp.exp(-0.5 * (x / sigma) ** 2)
    wts /= wts.sum()
    res = cp.empty_like(zs)
    smooth_kernel[(triton.cdiv(len(zs), block),)](tt(zs), tt(wts), tt(res), len(zs), r, BLOCK=block)
    return res


def smooth_fft(zs, sigma):
    n = len(zs)
    r = int(4.0 * sigma + 0.5)
    x = cp.arange(-r, r + 1, dtype=cp.float64)
    wts = cp.exp(-0.5 * (x / sigma) ** 2)
    wts /= wts.sum()
    padded = cp.concatenate([zs[:r][::-1], zs, zs[-r:][::-1]])
    size = max(1 << 16, 1 << int(n + 2 * r - 1).bit_length())
    return cp.fft.irfft(cp.fft.rfft(padded, size) * cp.fft.rfft(wts, size), size)[2 * r:2 * r + n]


# 5. column skipping in the real kernel, on and off back to back. needs the points in (z, x, y) order
grid = pts.reshape(len(gz), len(gy), len(gx), 3)[::2, :, ::2]
zxy = cp.asarray(np.ascontiguousarray(grid.transpose(0, 2, 1, 3)).reshape(-1, 3), dtype=cp.float32)
zxy_ttx = tx_arrivals_gpu(zxy)
on, off = [], []
for _ in range(15):
    off.append(t(lambda: das_triton(frame, zxy, zxy_ttx, skip=False), 1))
    on.append(t(lambda: das_triton(frame, zxy, zxy_ttx), 1))
print(f"\ncolumn skipping, points ordered z, x, y, 15 alternating runs: off {np.median(off):.2f} ms, on {np.median(on):.2f} ms, saves {1 - np.median(on) / np.median(off):.0%}")
off_zyx = t(lambda: das_triton(frame, coarse, t_tx, skip=False), 3)
on_zyx = t(lambda: das_triton(frame, coarse, t_tx), 3)
print(f"same with the old z, y, x order: off {off_zyx:.2f} ms, on {on_zyx:.2f} ms")

print("\nknee smoothing, sorted pool of n values, filter width 8% of n:")
for n in [2000, 20000, 60000]:
    zs = cp.sort(cp.random.standard_normal(n))[::-1].copy()
    a, b = smooth_triton(zs, n // 100), smooth_fft(zs, n // 100)
    print(f"  n {n:6d}: triton {t(lambda: smooth_triton(zs, n // 100)):6.2f} ms   fft {t(lambda: smooth_fft(zs, n // 100)):6.2f} ms   max difference {float(cp.abs(a - b).max()):.1e}")
