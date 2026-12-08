# D11: triton kernels
# reference kernel: apply_weights, out[i] = sum over j of w[j] * x[j, i]  (filtered frame = weighted sum of the window)
#
# how a triton kernel differs from numpy/cupy:
#   - you write what ONE program does. a program handles one block of BLOCK outputs, and the gpu runs
#     many programs at once. tl.program_id says which block this one is
#   - there are no arrays, only pointers. you work out the offsets yourself and tl.load / tl.store them
#   - no complex numbers. a complex64 array is float32 pairs in memory (re, im, re, im, ...),
#     so value i has its real part at 2 * i and its imaginary part at 2 * i + 1
#   - everything stays in registers until the one store at the end. cupy would write a full
#     temporary array to gpu memory for every intermediate step

import cupy as cp
import torch
import triton
import triton.language as tl

from gpu import C, F0, F_NUMBER, FS, T0, n_ang, n_el, n_rows, n_s, rx


@triton.jit
def weighted_sum_kernel(x_ptr, w_ptr, out_ptr, n_frames, n_values, BLOCK: tl.constexpr):
    # which outputs this program owns
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)  # (BLOCK,) output indices
    mask = offs < n_values                                 # the last block usually hangs off the end

    acc_re = tl.zeros([BLOCK], dtype=tl.float32)
    acc_im = tl.zeros([BLOCK], dtype=tl.float32)
    for j in range(n_frames):
        w_re = tl.load(w_ptr + 2 * j)       # one weight, shared by the whole block
        w_im = tl.load(w_ptr + 2 * j + 1)
        at = 2 * (j * n_values + offs)      # where frame j's values for this block live
        x_re = tl.load(x_ptr + at, mask=mask, other=0.0)
        x_im = tl.load(x_ptr + at + 1, mask=mask, other=0.0)
        acc_re += w_re * x_re - w_im * x_im  # complex multiply written out
        acc_im += w_re * x_im + w_im * x_re

    tl.store(out_ptr + 2 * offs, acc_re, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, acc_im, mask=mask)


def as_floats(a):
    # cupy complex64 array -> torch float32 tensor over the same memory, last axis is (re, im)
    return torch.view_as_real(torch.from_dlpack(a))


def apply_weights_triton(window, w, block=1024):
    # (n, ...) complex64, (n,) complex -> (...) complex64, same as gpu.apply_weights_gpu
    window = cp.ascontiguousarray(window, dtype=cp.complex64)
    w = cp.ascontiguousarray(w, dtype=cp.complex64)
    out = cp.empty(window.shape[1:], dtype=cp.complex64)
    n_values = out.size
    grid = (triton.cdiv(n_values, block),)  # how many programs to launch
    weighted_sum_kernel[grid](as_floats(window), as_floats(w), as_floats(out), len(window), n_values, BLOCK=block)
    return out


# detection: algo.detect's per-pixel work as two kernels instead of ~20 cupy calls
# volumes are (Y, Z, X) flat, one program = one block of pixels in one y plane

@triton.jit
def smooth_stats_kernel(mag_ptr, wts_ptr, out_ptr, stats_ptr, n_z, n_x, n_blocks, radius, BLOCK: tl.constexpr):
    # gaussian smoothing within each plane, plus that plane's sum, sum of squares and count of nonzero pixels
    # done the way scipy does it so the values come out the same: along z first, round to float32,
    # then along x, sums in float64, edges mirrored
    y = tl.program_id(0)
    b = tl.program_id(1)
    offs = b * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_z * n_x
    iz = offs // n_x
    ix = offs % n_x
    acc = tl.zeros([BLOCK], dtype=tl.float64)
    for dx in range(2 * radius + 1):
        jx = ix + dx - radius
        jx = tl.where(jx < 0, -jx - 1, jx)
        jx = tl.where(jx >= n_x, 2 * n_x - 1 - jx, jx)
        along_z = tl.zeros([BLOCK], dtype=tl.float64)
        for dz in range(2 * radius + 1):
            jz = iz + dz - radius
            jz = tl.where(jz < 0, -jz - 1, jz)
            jz = tl.where(jz >= n_z, 2 * n_z - 1 - jz, jz)
            along_z += tl.load(wts_ptr + dz) * tl.load(mag_ptr + (y * n_z + jz) * n_x + jx, mask=mask, other=0.0).to(tl.float64)
        acc += tl.load(wts_ptr + dx) * along_z.to(tl.float32).to(tl.float64)
    sm = acc.to(tl.float32)
    tl.store(out_ptr + y * n_z * n_x + offs, sm, mask=mask)
    v = tl.where(mask, sm.to(tl.float64), 0.0)
    at = 3 * (y * n_blocks + b)
    tl.store(stats_ptr + at, tl.sum(v, axis=0))
    tl.store(stats_ptr + at + 1, tl.sum(v * v, axis=0))
    tl.store(stats_ptr + at + 2, tl.sum(tl.where(v > 0, 1.0, 0.0), axis=0))


@triton.jit
def peak_kernel(sm_ptr, mean_ptr, inv_std_ptr, out_ptr, n_y, n_z, n_x, reach, BLOCK: tl.constexpr):
    # z-score of every pixel against its own plane's mean and spread, kept only where it is the largest
    # within `reach` pixels in every direction (neighbouring planes included) and above 2. everything else is 0
    # multiplies by 1 / std rather than dividing: 27 float64 divisions per pixel were 2/3 of this kernel
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_y * n_z * n_x
    iy = offs // (n_z * n_x)
    iz = (offs // n_x) % n_z
    ix = offs % n_x
    best = tl.full([BLOCK], -1.0e300, dtype=tl.float64)
    own = tl.zeros([BLOCK], dtype=tl.float64)
    for dy in range(2 * reach + 1):
        jy = iy + dy - reach
        in_y = mask & (jy >= 0) & (jy < n_y)
        mean = tl.load(mean_ptr + jy, mask=in_y, other=0.0)
        inv_std = tl.load(inv_std_ptr + jy, mask=in_y, other=1.0)
        for dz in range(2 * reach + 1):
            jz = iz + dz - reach
            in_yz = in_y & (jz >= 0) & (jz < n_z)
            for dx in range(2 * reach + 1):
                jx = ix + dx - reach
                inside = in_yz & (jx >= 0) & (jx < n_x)
                z = (tl.load(sm_ptr + (jy * n_z + jz) * n_x + jx, mask=inside, other=0.0).to(tl.float64) - mean) * inv_std
                best = tl.maximum(best, tl.where(inside, z, -1.0e300))
                # the pixel's own z-score is taken from this same line, so it's compared like with like
                own = tl.where((dy == reach) & (dz == reach) & (dx == reach), z, own)
    tl.store(out_ptr + offs, tl.where((own >= best) & (own > 2.0), own, 0.0), mask=mask)


def smooth_stats_triton(mag, wts, block=1024):
    # mag (Y, Z, X) float32, wts (2 radius + 1,) float64 -> smoothed (Y, Z, X) float32 on the gpu,
    # and per-plane (Y, 3) float64 on the cpu: sum, sum of squares, number of nonzero pixels
    n_y, n_z, n_x = mag.shape
    n_blocks = triton.cdiv(n_z * n_x, block)
    out = cp.empty_like(mag)
    stats = cp.empty((n_y, n_blocks, 3), dtype=cp.float64)
    t = torch.from_dlpack
    smooth_stats_kernel[(n_y, n_blocks)](t(mag), t(wts), t(out), t(stats), n_z, n_x, n_blocks, len(wts) // 2, BLOCK=block)
    return out, cp.asnumpy(stats.sum(axis=1))


def peaks_triton(sm, mean, inv_std, reach, block=256):
    # sm (Y, Z, X) float32, mean and 1 / std (Y,) float64 -> (Y * Z * X,) float64, z-score at local maxima, else 0
    out = cp.empty(sm.size, dtype=cp.float64)
    t = torch.from_dlpack
    peak_kernel[(triton.cdiv(sm.size, block),)](t(sm), t(mean), t(inv_std), t(out), *sm.shape, reach, BLOCK=block)
    return out


# svd filter, streaming: the n x n matrix of frame-against-frame products (gram matrix) only changes in
# one row and column when a frame arrives. this computes that row: out[j] = sum over i of conj(hist[j, i]) * new[i]

@triton.jit
def gram_row_kernel(hist_ptr, new_ptr, out_ptr, n_values, n_blocks, BLOCK: tl.constexpr, EXACT: tl.constexpr):
    # one program = one stored frame j x one block of values, writes one partial sum
    # the sums have to be float64: the filter cuts between the 13th and 14th eigenvalue of this matrix,
    # which are ~7e-8 of the largest and only ~7e-9 apart. float32 sums are nowhere near that
    # EXACT off does the per-value products in float32 first (2x quicker, entries good to ~6e-10 of the largest)
    j = tl.program_id(0)
    b = tl.program_id(1)
    offs = b * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_values
    at = 2 * (j * n_values + offs)
    h_re = tl.load(hist_ptr + at, mask=mask, other=0.0)
    h_im = tl.load(hist_ptr + at + 1, mask=mask, other=0.0)
    x_re = tl.load(new_ptr + 2 * offs, mask=mask, other=0.0)
    x_im = tl.load(new_ptr + 2 * offs + 1, mask=mask, other=0.0)
    if EXACT:
        h_re, h_im, x_re, x_im = h_re.to(tl.float64), h_im.to(tl.float64), x_re.to(tl.float64), x_im.to(tl.float64)
    tl.store(out_ptr + 2 * (j * n_blocks + b), tl.sum((h_re * x_re + h_im * x_im).to(tl.float64), axis=0))
    tl.store(out_ptr + 2 * (j * n_blocks + b) + 1, tl.sum((h_re * x_im - h_im * x_re).to(tl.float64), axis=0))


def gram_row_triton(hist, new, block=4096, exact=True):
    # (n, P) complex64, (P,) complex64 -> (n,) complex128
    n, n_values = hist.shape
    n_blocks = triton.cdiv(n_values, block)
    partial = cp.empty((n, n_blocks), dtype=cp.complex128)
    gram_row_kernel[(n, n_blocks)](as_floats(hist), as_floats(new), as_floats(partial), n_values, n_blocks, BLOCK=block, EXACT=exact)
    return partial.sum(axis=1)


# beamforming: delay and sum, all angles compounded, one output per point
# flat layouts: ch (A, N, S) complex, pts (P, 3), rx (N, 2), t_tx (A, P), out (P,) complex

@triton.jit
def das_kernel(ch_ptr, pts_ptr, rx_ptr, ttx_ptr, out_ptr, n_points, n_channels, n_samples, n_angles,
               c, fs, f0, t0, f_number, BLOCK: tl.constexpr):
    # the straightforward version, one read at a time: follows algo.das line for line
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_points
    px = tl.load(pts_ptr + 3 * offs, mask=mask, other=0.0)
    py = tl.load(pts_ptr + 3 * offs + 1, mask=mask, other=0.0)
    pz = tl.load(pts_ptr + 3 * offs + 2, mask=mask, other=1.0)  # 1 not 0: pz gets divided by

    acc_re = tl.zeros([BLOCK], dtype=tl.float32)
    acc_im = tl.zeros([BLOCK], dtype=tl.float32)
    for n in range(n_channels):
        dx = px - tl.load(rx_ptr + 2 * n)
        dy = py - tl.load(rx_ptr + 2 * n + 1)
        lateral2 = dx * dx + dy * dy
        dist = tl.sqrt(lateral2 + pz * pz) / c            # receive leg, seconds
        r = tl.sqrt(lateral2) * (2.0 * f_number) / pz     # 1 = edge of the f-number aperture
        taper = 0.5 * (1.0 + tl.cos(3.14159265 * (r - 0.5) / 0.5))
        apod = tl.where(r <= 0.5, 1.0, tl.where(r <= 1.0, taper, 0.0))

        for a in range(n_angles):
            tau = tl.load(ttx_ptr + a * n_points + offs, mask=mask, other=0.0) + dist
            idx = (tau - t0) * fs
            i0f = tl.floor(idx)
            w = idx - i0f
            i0 = i0f.to(tl.int32)
            ok = mask & (i0 >= 0) & (i0 < n_samples - 1)   # echo lands inside the recording
            at = 2 * ((a * n_channels + n) * n_samples + i0)
            s_re = (1.0 - w) * tl.load(ch_ptr + at, mask=ok, other=0.0) + w * tl.load(ch_ptr + at + 2, mask=ok, other=0.0)
            s_im = (1.0 - w) * tl.load(ch_ptr + at + 1, mask=ok, other=0.0) + w * tl.load(ch_ptr + at + 3, mask=ok, other=0.0)
            phase = 6.28318531 * f0 * tau                  # iq phase correction
            co = tl.cos(phase)
            si = tl.sin(phase)
            acc_re += apod * (s_re * co - s_im * si)
            acc_im += apod * (s_re * si + s_im * co)

    tl.store(out_ptr + 2 * offs, acc_re, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, acc_im, mask=mask)


@triton.jit
def das_kernel_fast(ch_ptr, pts_ptr, rx_ptr, ttx_ptr, out_ptr, n_points, n_rows, n_el, n_samples,
                    c, fs, f0, t0, f_number, x_first, pitch_x, BLOCK: tl.constexpr, N_ANG: tl.constexpr,
                    SKIP: tl.constexpr):
    # same sum, three changes:
    #   - no angle loop. every value that depends on the angle is a 2d (N_ANG, BLOCK) tensor,
    #     so the transmit times are loaded once per program instead of once per channel
    #   - the phase 2 pi f0 (t_tx + dist) is split. the dist part only depends on (point, channel)
    #     so it's one cos/sin per channel instead of one per angle, and it absorbs the apodization.
    #     the t_tx part only depends on (angle, point) so it's applied once, after the channel loop
    #   - element columns that can't contribute to any point in this block are never visited (see below)
    #   - sin and cos are short polynomials instead of library calls (about 19% of the kernel's time).
    #     good to ~4e-6, the image moves by a median of 6 parts per million. das_kernel has the exact ones
    # needs the channels on a regular grid, row by row: channel n = row * n_el + e, x = x_first + e * pitch_x
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_points
    px = tl.load(pts_ptr + 3 * offs, mask=mask, other=0.0)
    py = tl.load(pts_ptr + 3 * offs + 1, mask=mask, other=0.0)
    pz = tl.load(pts_ptr + 3 * offs + 2, mask=mask, other=1.0)

    ang = tl.arange(0, N_ANG)[:, None]                                            # (N_ANG, 1)
    mask2 = mask[None, :] & (ang >= 0)                                            # (N_ANG, BLOCK)
    ttx = tl.load(ttx_ptr + ang * n_points + offs[None, :], mask=mask2, other=0.0)  # (N_ANG, BLOCK)
    angle_base = ang * (n_rows * n_el * n_samples)

    # which element columns matter to this block. a column is skipped only if it gives exactly 0 for every point:
    #   apodization: weight is 0 once the element is further sideways than pz / (2 f_number),
    #                and it's at least |dx| sideways, so nothing beyond the deepest point's reach counts
    #   recording:   the echo arrives at t_tx + dist, and dist^2 >= dx^2 + pz^2. if even the earliest
    #                transmit time and the shallowest point put that past the last sample, nothing is read
    # only pays off when a block's points are close together in x, so the caller orders them that way:
    # a coarse grid ordered (z, x, y) visits 70-80% of the columns, ordered (z, y, x) it visits ~100%
    # SKIP off visits every column, for measuring what this saves (about 20-25% on the coarse grid)
    x_lo = tl.min(tl.where(mask, px, 1.0e9), axis=0)
    x_hi = tl.max(tl.where(mask, px, -1.0e9), axis=0)
    z_lo = tl.min(tl.where(mask, pz, 1.0e9), axis=0)
    z_hi = tl.max(tl.where(mask, pz, 0.0), axis=0)
    t_lo = tl.min(tl.min(tl.where(mask2, ttx, 1.0e9), axis=1), axis=0)
    reach = c * (t0 + (n_samples - 1) / fs - t_lo)
    radius = tl.minimum(z_hi / (2.0 * f_number), tl.sqrt(tl.maximum(reach * reach - z_lo * z_lo, 0.0)))
    e_lo = tl.maximum(tl.floor((x_lo - radius - x_first) / pitch_x).to(tl.int32) - 1, 0)  # -1/+1: one spare column
    e_hi = tl.minimum(tl.floor((x_hi + radius - x_first) / pitch_x).to(tl.int32) + 1, n_el - 1)
    if not SKIP:
        e_lo = e_lo * 0
        e_hi = e_hi * 0 + n_el - 1

    acc_re = tl.zeros([N_ANG, BLOCK], dtype=tl.float32)
    acc_im = tl.zeros([N_ANG, BLOCK], dtype=tl.float32)
    for row in range(n_rows):
        for e in range(e_lo, e_hi + 1):
            n = row * n_el + e
            dx = px - tl.load(rx_ptr + 2 * n)
            dy = py - tl.load(rx_ptr + 2 * n + 1)
            lateral2 = dx * dx + dy * dy
            dist = tl.sqrt(lateral2 + pz * pz) / c
            r = tl.sqrt(lateral2) * (2.0 * f_number) / pz
            # tukey taper 0.5 (1 + cos(2 pi (r - 0.5))) is the same as sin^2(pi (1 - r)),
            # and on r in [0.5, 1] that angle is in [0, pi/2] where a 5-term series is enough
            y = 3.14159265 * (1.0 - r)
            y2 = y * y
            sin_y = y * (1.0 + y2 * (-1.0 / 6.0 + y2 * (1.0 / 120.0 + y2 * (-1.0 / 5040.0 + y2 * (1.0 / 362880.0)))))
            apod = tl.where(r <= 0.5, 1.0, tl.where(r <= 1.0, sin_y * sin_y, 0.0))
            # phase: count it in whole turns and keep the fraction in [-0.5, 0.5], take sin/cos of HALF
            # that angle (in [-pi/2, pi/2], series again), then double it: cos 2h = c^2 - s^2, sin 2h = 2 s c
            turns = f0 * dist
            h = 3.14159265 * (turns - tl.floor(turns + 0.5))
            h2 = h * h
            sin_h = h * (1.0 + h2 * (-1.0 / 6.0 + h2 * (1.0 / 120.0 + h2 * (-1.0 / 5040.0 + h2 * (1.0 / 362880.0)))))
            cos_h = 1.0 + h2 * (-0.5 + h2 * (1.0 / 24.0 + h2 * (-1.0 / 720.0 + h2 * (1.0 / 40320.0 + h2 * (-1.0 / 3628800.0)))))
            rot_re = (apod * (cos_h * cos_h - sin_h * sin_h))[None, :]   # receive-leg phase and apodization,
            rot_im = (apod * (2.0 * sin_h * cos_h))[None, :]             # one per (point, channel)

            idx = (ttx + dist[None, :] - t0) * fs      # (N_ANG, BLOCK) from here down
            i0f = tl.floor(idx)
            w = idx - i0f
            i0 = i0f.to(tl.int32)
            ok = mask2 & (i0 >= 0) & (i0 < n_samples - 1)
            at = 2 * (angle_base + n * n_samples + i0)
            s_re = (1.0 - w) * tl.load(ch_ptr + at, mask=ok, other=0.0) + w * tl.load(ch_ptr + at + 2, mask=ok, other=0.0)
            s_im = (1.0 - w) * tl.load(ch_ptr + at + 1, mask=ok, other=0.0) + w * tl.load(ch_ptr + at + 3, mask=ok, other=0.0)
            acc_re += s_re * rot_re - s_im * rot_im
            acc_im += s_re * rot_im + s_im * rot_re

    phase = 6.28318531 * f0 * ttx                  # transmit-leg phase, once per (angle, point)
    co = tl.cos(phase)
    si = tl.sin(phase)
    tl.store(out_ptr + 2 * offs, tl.sum(acc_re * co - acc_im * si, axis=0), mask=mask)       # sum = compounding
    tl.store(out_ptr + 2 * offs + 1, tl.sum(acc_re * si + acc_im * co, axis=0), mask=mask)


def das_triton(iq_frame, pts, t_tx, block=128, fast=True, warps=2, skip=True, geom=None):
    # (A, R, E, S) complex64, (P, 3) float32, (A, P) float32 -> (P,) complex64, same as gpu.das_gpu
    # A can be 2 or 4 (triton wants a power of 2). geom = (channel xy (N, 2), rows, elements per row, first x, pitch)
    # for receiving on a subset of the elements, default is all of them
    # the fast kernel skips element columns no point in a block can use, so it's quickest when
    # consecutive points are close together in x (order a grid as z, x, y rather than z, y, x)
    # block 128 with 2 warps, 64 with 1 and 256 with 4 all measured about the same, other mixes are slower
    xy, rows, els, x_first, pitch = geom or (rx_xy, n_rows, n_el, X_FIRST, PITCH_X)
    angles = len(iq_frame)
    ch = cp.ascontiguousarray(iq_frame.reshape(angles, -1, n_s), dtype=cp.complex64)
    pts = cp.ascontiguousarray(pts, dtype=cp.float32)
    t_tx = cp.ascontiguousarray(t_tx, dtype=cp.float32)
    out = cp.empty(len(pts), dtype=cp.complex64)
    t = torch.from_dlpack
    grid = (triton.cdiv(len(pts), block),)
    if fast:
        das_kernel_fast[grid](as_floats(ch), t(pts), t(xy), t(t_tx), as_floats(out), len(pts), rows, els, n_s,
                              C, FS, F0, T0, F_NUMBER, x_first, pitch, BLOCK=block, N_ANG=angles, SKIP=skip, num_warps=warps)
    else:
        das_kernel[grid](as_floats(ch), t(pts), t(xy), t(t_tx), as_floats(out), len(pts), ch.shape[1], n_s, angles,
                         C, FS, F0, T0, F_NUMBER, BLOCK=block)
    return out


rx_xy = cp.ascontiguousarray(rx[:, :2])  # (N, 2), channel z is 0
X_FIRST, PITCH_X = float(rx[0, 0]), float(rx[1, 0] - rx[0, 0])
    