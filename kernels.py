# D11: triton kernels
# one program handles one block of BLOCK outputs. no arrays, only pointers and offsets.
# complex64 is float32 pairs in memory: value i is re at 2 * i, im at 2 * i + 1

import cupy as cp
import numpy as np
import torch
import triton
import triton.language as tl

from gpu import C, F0, F_NUMBER, FS, T0, n_ang, n_el, n_rows, n_s, rx


# clutter filter: out[i] = sum over j of w[j] * x[j, i]

@triton.jit
def weighted_sum_kernel(x_ptr, w_ptr, out_ptr, n_frames, n_values, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_values

    acc_re = tl.zeros([BLOCK], dtype=tl.float32)
    acc_im = tl.zeros([BLOCK], dtype=tl.float32)
    for j in range(n_frames):
        w_re = tl.load(w_ptr + 2 * j)
        w_im = tl.load(w_ptr + 2 * j + 1)
        at = 2 * (j * n_values + offs)
        x_re = tl.load(x_ptr + at, mask=mask, other=0.0)
        x_im = tl.load(x_ptr + at + 1, mask=mask, other=0.0)
        acc_re += w_re * x_re - w_im * x_im
        acc_im += w_re * x_im + w_im * x_re

    tl.store(out_ptr + 2 * offs, acc_re, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, acc_im, mask=mask)


@triton.jit
def weighted_sum_mag_kernel(x_ptr, w_ptr, out_ptr, n_frames, n_values, n_last, BLOCK: tl.constexpr):
    # same sum, stores |.| with the last axis moved to the front: (..., n_last) -> (n_last, ...)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_values
    acc_re = tl.zeros([BLOCK], dtype=tl.float32)
    acc_im = tl.zeros([BLOCK], dtype=tl.float32)
    for j in range(n_frames):
        w_re = tl.load(w_ptr + 2 * j)
        w_im = tl.load(w_ptr + 2 * j + 1)
        at = 2 * (j * n_values + offs)
        x_re = tl.load(x_ptr + at, mask=mask, other=0.0)
        x_im = tl.load(x_ptr + at + 1, mask=mask, other=0.0)
        acc_re += w_re * x_re - w_im * x_im
        acc_im += w_re * x_im + w_im * x_re
    tl.store(out_ptr + (offs % n_last) * (n_values // n_last) + offs // n_last, tl.sqrt(acc_re * acc_re + acc_im * acc_im), mask=mask)


def filtered_magnitude_triton(window, w, out, block=1024):
    # wrapped (n, P) complex64 frames, each a (Z, X, Y) volume, (n,) complex64 weights -> wrapped out (Y, Z, X) float32
    n_values = window.shape[1]
    weighted_sum_mag_kernel[(triton.cdiv(n_values, block),)](window, as_floats(w), out, len(window), n_values, len(out), BLOCK=block)


def as_floats(a):
    # cupy complex64 -> torch float32 over the same memory, last axis (re, im)
    return torch.view_as_real(torch.from_dlpack(a))


def wrap(a):
    # cupy array -> torch tensor over the same memory, the form a triton launch takes. complex ones as_floats.
    # costs the cpu several us a time, so what the pipeline keeps between frames it wraps once
    return as_floats(a) if a.dtype.kind == "c" else torch.from_dlpack(a)


def apply_weights_triton(window, w, block=1024):
    # (n, ...) complex64, (n,) complex -> (...) complex64
    window = cp.ascontiguousarray(window, dtype=cp.complex64)
    w = cp.ascontiguousarray(w, dtype=cp.complex64)
    out = cp.empty(window.shape[1:], dtype=cp.complex64)
    n_values = out.size
    grid = (triton.cdiv(n_values, block),)
    weighted_sum_kernel[grid](as_floats(window), as_floats(w), as_floats(out), len(window), n_values, BLOCK=block)
    return out


# detection, volumes are (Y, Z, X) flat. all in float32: float64 took 9x as long and changed 5 frames in 9,600, by about one bubble each

@triton.jit
def smooth_stats_kernel(mag_ptr, wts_ptr, out_ptr, stats_ptr, n_z, n_x, radius, BLOCK: tl.constexpr):
    # gaussian smoothing within a plane the way scipy does it (z then x, mirrored edges),
    # plus the row's sum, sum of squares and count of nonzero pixels. one program per row (one plane, one depth)
    y = tl.program_id(0)
    iz = tl.program_id(1)
    ix = tl.arange(0, BLOCK)
    mask = ix < n_x
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for dx in range(2 * radius + 1):
        jx = ix + dx - radius
        jx = tl.where(jx < 0, -jx - 1, jx)
        jx = tl.where(jx >= n_x, 2 * n_x - 1 - jx, jx)
        along_z = tl.zeros([BLOCK], dtype=tl.float32)
        for dz in range(2 * radius + 1):
            jz = iz + dz - radius
            jz = tl.where(jz < 0, -jz - 1, jz)
            jz = tl.where(jz >= n_z, 2 * n_z - 1 - jz, jz)
            along_z += tl.load(wts_ptr + dz) * tl.load(mag_ptr + (y * n_z + jz) * n_x + jx, mask=mask, other=0.0)
        acc += tl.load(wts_ptr + dx) * along_z
    tl.store(out_ptr + (y * n_z + iz) * n_x + ix, acc, mask=mask)
    v = tl.where(mask, acc, 0.0)
    at = 3 * (y * n_z + iz)
    tl.store(stats_ptr + at, tl.sum(v, axis=0))
    tl.store(stats_ptr + at + 1, tl.sum(v * v, axis=0))
    tl.store(stats_ptr + at + 2, tl.sum(tl.where(v > 0, 1.0, 0.0), axis=0))


@triton.jit
def depth_stats_kernel(partial_ptr, mix_ptr, state_ptr, out_ptr, alpha_ptr, n_y, n_z, SLOTS: tl.constexpr):
    # one program per plane and depth: running mean and mean square (state), mean and 1 / std out
    # mix (n_z, n_z): how much every row counts towards the background at this depth
    y = tl.program_id(0)
    iz = tl.program_id(1)
    alpha = tl.load(alpha_ptr)
    b = tl.arange(0, SLOTS)
    inside = b < n_z
    mix = tl.load(mix_ptr + iz * n_z + b, mask=inside, other=0.0)
    at = 3 * (y * n_z + b)
    total = tl.sum(mix * tl.load(partial_ptr + at, mask=inside, other=0.0), axis=0)
    total_sq = tl.sum(mix * tl.load(partial_ptr + at + 1, mask=inside, other=0.0), axis=0)
    count = tl.maximum(tl.sum(mix * tl.load(partial_ptr + at + 2, mask=inside, other=0.0), axis=0), 1.0)
    here = y * n_z + iz
    m1 = (1.0 - alpha) * tl.load(state_ptr + here) + alpha * (total / count)
    m2 = (1.0 - alpha) * tl.load(state_ptr + n_y * n_z + here) + alpha * (total_sq / count)
    tl.store(state_ptr + here, m1)
    tl.store(state_ptr + n_y * n_z + here, m2)
    tl.store(out_ptr + here, m1)
    tl.store(out_ptr + n_y * n_z + here, 1.0 / tl.sqrt(tl.maximum(m2 - m1 * m1, 1.0e-20)))


@triton.jit
def peak_list_kernel(sm_ptr, stats_ptr, count_ptr, idx_ptr, z_ptr, n_y, n_z, n_x, reach, BLOCK: tl.constexpr):
    # z-score per pixel against its plane and depth (stats: n_y * n_z means, then as many 1 / std). peak = largest within
    # `reach` pixels in every direction and above 2. peaks are appended to idx / z, unordered:
    # each program reserves its stretch of the list with one atomic add on count
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_y * n_z * n_x
    iy = offs // (n_z * n_x)
    iz = (offs // n_x) % n_z
    ix = offs % n_x
    best = tl.full([BLOCK], -1.0e30, dtype=tl.float32)
    own = tl.zeros([BLOCK], dtype=tl.float32)
    for dy in range(2 * reach + 1):
        jy = iy + dy - reach
        in_y = mask & (jy >= 0) & (jy < n_y)
        for dz in range(2 * reach + 1):
            jz = iz + dz - reach
            in_yz = in_y & (jz >= 0) & (jz < n_z)
            mean = tl.load(stats_ptr + jy * n_z + jz, mask=in_yz, other=0.0)
            inv_std = tl.load(stats_ptr + (n_y + jy) * n_z + jz, mask=in_yz, other=1.0)
            for dx in range(2 * reach + 1):
                jx = ix + dx - reach
                inside = in_yz & (jx >= 0) & (jx < n_x)
                z = (tl.load(sm_ptr + (jy * n_z + jz) * n_x + jx, mask=inside, other=0.0) - mean) * inv_std
                best = tl.maximum(best, tl.where(inside, z, -1.0e30))
                # own z from this same line, so the comparison below is like with like
                own = tl.where((dy == reach) & (dz == reach) & (dx == reach), z, own)
    is_peak = mask & (own >= best) & (own > 2.0)
    ones = is_peak.to(tl.int32)
    start = tl.atomic_add(count_ptr, tl.sum(ones, axis=0))
    at = start + tl.cumsum(ones, axis=0) - 1
    tl.store(idx_ptr + at, offs, mask=is_peak)
    tl.store(z_ptr + at, own, mask=is_peak)


@triton.jit
def boxes_kernel(mag_ptr, count_ptr, idx_ptr, out_ptr, n_y, n_z, n_x, n_out, BLOCK: tl.constexpr):
    # the 3 x 3 x 3 values around every peak in the list, for the centroids. past an edge: the edge value again
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = (j < tl.load(count_ptr)) & (j < n_out)
    at = tl.load(idx_ptr + j, mask=mask, other=0)
    y = at // (n_z * n_x)
    z = (at // n_x) % n_z
    x = at % n_x
    for a in tl.static_range(3):
        iy = tl.minimum(tl.maximum(y + a - 1, 0), n_y - 1)
        for b in tl.static_range(3):
            iz = tl.minimum(tl.maximum(z + b - 1, 0), n_z - 1)
            for c in tl.static_range(3):
                ix = tl.minimum(tl.maximum(x + c - 1, 0), n_x - 1)
                tl.store(out_ptr + j * 27 + a * 9 + b * 3 + c,
                         tl.load(mag_ptr + (iy * n_z + iz) * n_x + ix, mask=mask, other=0.0), mask=mask)


# the detector's launches. every array comes in wrapped

def smooth_partial_triton(mag, wts, out, partial):
    # mag, out (Y, Z, X), partial (Y, Z, 3), all float32
    n_y, n_z, n_x = mag.shape
    smooth_stats_kernel[(n_y, n_z)](mag, wts, out, partial, n_z, n_x, len(wts) // 2, BLOCK=triton.next_power_of_2(n_x))


def depth_stats_triton(partial, mix, state, out, alpha):
    # mix (Z, Z), state and out (2, Y, Z), alpha (1,), all float32
    n_y, n_z, _ = partial.shape
    depth_stats_kernel[(n_y, n_z)](partial, mix, state, out, alpha, n_y, n_z, SLOTS=triton.next_power_of_2(n_z))


def peak_list_triton(sm, stats, count, idx, z, reach, block=256):
    # count (1,) int32, zeroed by the caller. fills idx[:count] (int32) and z[:count] (float32)
    peak_list_kernel[(triton.cdiv(sm.numel(), block),)](sm, stats, count, idx, z, *sm.shape, reach, BLOCK=block)


def boxes_triton(mag, count, idx, out, block=64):
    # count and idx from peak_list_triton. fills out[:count] (N, 27) float32, as many as fit
    boxes_kernel[(triton.cdiv(len(out), block),)](mag, count, idx, out, *mag.shape, len(out), BLOCK=block)


# svd filter: one row of the frame-against-frame matrix, out[j] = sum over i of conj(hist[j, i]) * new[i]

@triton.jit
def gram_row_kernel(hist_ptr, new_ptr, out_ptr, n_values, n_blocks, BLOCK: tl.constexpr, EXACT: tl.constexpr):
    # sums in float64: the filter cuts between eigenvalues ~7e-8 of the largest and ~7e-9 apart
    # EXACT off does the products in float32 first, 2x quicker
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


GRAM_BLOCK = 4096


def gram_row_triton(hist, new, parts, exact=True):
    # (n, P) complex64, (P,) complex64 -> parts (n, P / GRAM_BLOCK rounded up) complex128, all wrapped.
    # the row is parts.sum(axis=1), quicker on the cpu than as one more launch
    n, n_values = hist.shape[:2]
    n_blocks = parts.shape[1]
    gram_row_kernel[(n, n_blocks)](hist, new, parts, n_values, n_blocks, BLOCK=GRAM_BLOCK, EXACT=exact)


# beamforming: delay and sum, all angles compounded, one output per point
# ch (A, N, S) complex, pts (P, 3), rx (N, 2), t_tx (A, P), out (P,) complex

@triton.jit
def das_kernel(ch_ptr, pts_ptr, rx_ptr, ttx_ptr, out_ptr, n_points, n_channels, n_samples, n_angles,
               c, fs, f0, t0, f_number, BLOCK: tl.constexpr):
    # the plain version, follows algo.das line for line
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
        r = tl.sqrt(lateral2) * (2.0 * f_number) / pz     # 1 = edge of the aperture
        taper = 0.5 * (1.0 + tl.cos(3.14159265 * (r - 0.5) / 0.5))
        apod = tl.where(r <= 0.5, 1.0, tl.where(r <= 1.0, taper, 0.0))

        for a in range(n_angles):
            tau = tl.load(ttx_ptr + a * n_points + offs, mask=mask, other=0.0) + dist
            idx = (tau - t0) * fs
            i0f = tl.floor(idx)
            w = idx - i0f
            i0 = i0f.to(tl.int32)
            ok = mask & (i0 >= 0) & (i0 < n_samples - 1)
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
    # same sum as das_kernel, but:
    #   angles are a 2d (N_ANG, BLOCK) tensor, not a loop
    #   the phase is split: receive part once per (point, channel), transmit part once per (angle, point)
    #   sin/cos are short series (good to ~4e-6)
    #   element columns no point in the block can use are skipped
    # channels must be a regular grid, row by row: n = row * n_el + e, x = x_first + e * pitch_x
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_points
    px = tl.load(pts_ptr + 3 * offs, mask=mask, other=0.0)
    py = tl.load(pts_ptr + 3 * offs + 1, mask=mask, other=0.0)
    pz = tl.load(pts_ptr + 3 * offs + 2, mask=mask, other=1.0)

    ang = tl.arange(0, N_ANG)[:, None]                                            # (N_ANG, 1)
    mask2 = mask[None, :] & (ang >= 0)                                            # (N_ANG, BLOCK)
    ttx = tl.load(ttx_ptr + ang * n_points + offs[None, :], mask=mask2, other=0.0)  # (N_ANG, BLOCK)
    angle_base = ang * (n_rows * n_el * n_samples)

    # columns that give exactly 0 for every point in the block:
    #   apodization is 0 beyond pz / (2 f_number) sideways, and an element is at least |dx| sideways
    #   the echo arrives at t_tx + dist with dist^2 >= dx^2 + pz^2, past the last sample nothing is read
    # only helps when the block's points are close in x (grid ordered z, x, y)
    x_lo = tl.min(tl.where(mask, px, 1.0e9), axis=0)
    x_hi = tl.max(tl.where(mask, px, -1.0e9), axis=0)
    z_lo = tl.min(tl.where(mask, pz, 1.0e9), axis=0)
    z_hi = tl.max(tl.where(mask, pz, 0.0), axis=0)
    t_lo = tl.min(tl.min(tl.where(mask2, ttx, 1.0e9), axis=1), axis=0)
    reach = c * (t0 + (n_samples - 1) / fs - t_lo)
    radius = tl.minimum(z_hi / (2.0 * f_number), tl.sqrt(tl.maximum(reach * reach - z_lo * z_lo, 0.0)))
    e_lo = tl.maximum(tl.floor((x_lo - radius - x_first) / pitch_x).to(tl.int32) - 1, 0)  # one spare column each side
    e_hi = tl.minimum(tl.floor((x_hi + radius - x_first) / pitch_x).to(tl.int32) + 1, n_el - 1)
    if not SKIP:
        e_lo = e_lo * 0
        e_hi = e_hi * 0 + n_el - 1

    pz2 = pz * pz
    r_per_m = (2.0 * f_number) / pz
    samples_per_m = fs / c
    turns_per_m = f0 / c
    ttx_samples = (ttx - t0) * fs          # (N_ANG, BLOCK)

    acc_re = tl.zeros([N_ANG, BLOCK], dtype=tl.float32)
    acc_im = tl.zeros([N_ANG, BLOCK], dtype=tl.float32)
    for row in range(n_rows):
        dy = py - tl.load(rx_ptr + 2 * row * n_el + 1)  # a row shares one y
        dy2 = dy * dy
        dy2_pz2 = dy2 + pz2
        for e in range(e_lo, e_hi + 1):
            n = row * n_el + e
            dx = px - tl.load(rx_ptr + 2 * n)
            dx2 = dx * dx
            dist = tl.sqrt(dx2 + dy2_pz2)   # receive leg, meters
            r = tl.sqrt(dx2 + dy2) * r_per_m
            # tukey taper = sin^2(pi (1 - r)) on r in [0.5, 1]
            y = 3.14159265 * (1.0 - r)
            y2 = y * y
            sin_y = y * (1.0 + y2 * (-1.0 / 6.0 + y2 * (1.0 / 120.0 + y2 * (-1.0 / 5040.0 + y2 * (1.0 / 362880.0)))))
            apod = tl.where(r <= 0.5, 1.0, tl.where(r <= 1.0, sin_y * sin_y, 0.0))
            # phase in turns, fraction in [-0.5, 0.5], sin/cos of half the angle then doubled
            turns = dist * turns_per_m
            h = 3.14159265 * (turns - tl.floor(turns + 0.5))
            h2 = h * h
            sin_h = h * (1.0 + h2 * (-1.0 / 6.0 + h2 * (1.0 / 120.0 + h2 * (-1.0 / 5040.0 + h2 * (1.0 / 362880.0)))))
            cos_h = 1.0 + h2 * (-0.5 + h2 * (1.0 / 24.0 + h2 * (-1.0 / 720.0 + h2 * (1.0 / 40320.0 + h2 * (-1.0 / 3628800.0)))))
            rot_re = (apod * (cos_h * cos_h - sin_h * sin_h))[None, :]
            rot_im = (apod * (2.0 * sin_h * cos_h))[None, :]

            idx = ttx_samples + (dist * samples_per_m)[None, :]   # (N_ANG, BLOCK) from here down
            i0f = tl.floor(idx)
            w = idx - i0f
            i0 = i0f.to(tl.int32)
            ok = mask2 & (i0 >= 0) & (i0 < n_samples - 1)
            at = 2 * (angle_base + n * n_samples + i0)
            a_re = tl.load(ch_ptr + at, mask=ok, other=0.0)
            a_im = tl.load(ch_ptr + at + 1, mask=ok, other=0.0)
            s_re = a_re + w * (tl.load(ch_ptr + at + 2, mask=ok, other=0.0) - a_re)
            s_im = a_im + w * (tl.load(ch_ptr + at + 3, mask=ok, other=0.0) - a_im)
            acc_re += s_re * rot_re - s_im * rot_im
            acc_im += s_re * rot_im + s_im * rot_re

    phase = 6.28318531 * f0 * ttx                  # transmit-leg phase
    co = tl.cos(phase)
    si = tl.sin(phase)
    tl.store(out_ptr + 2 * offs, tl.sum(acc_re * co - acc_im * si, axis=0), mask=mask)
    tl.store(out_ptr + 2 * offs + 1, tl.sum(acc_re * si + acc_im * co, axis=0), mask=mask)


def das_triton(iq_frame, pts, t_tx, block=128, fast=True, warps=2, skip=True, geom=None):
    # (A, R, E, S) complex64, (P, 3) float32, (A, P) float32 -> (P,) complex64. A is 2 or 4
    # geom = (channel xy (N, 2), rows, elements per row, first x, pitch) for a subset of the elements
    # about 64 points per warp is quickest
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


# beamforming the pipeline's coarse grid. same sum as das_kernel, about a third quicker than das_kernel_fast:
#   the samples come 2x upsampled, so a read takes the nearest one instead of interpolating between two
#   re and im of a sample are read together
#   planes y and -y are done together. row r is as far from one as row n_rows - 1 - r is from the other, so
#   distance, taper and phase are worked out once for both

@triton.jit
def two_floats(v):
    # complex64 read as one int64 -> re, im
    return v.to(tl.int32).to(tl.float32, bitcast=True), (v >> 32).to(tl.int32).to(tl.float32, bitcast=True)


@triton.jit
def upsample_kernel(ch_ptr, wts_ptr, out_ptr, n_values, n_samples, BLOCK: tl.constexpr, TAPS: tl.constexpr):
    # value 2 i is sample i, value 2 i + 1 lies between i and i + 1: a weighted sum of the TAPS samples around it.
    # the last value of a channel has no right neighbour and stays 0, das_grid_kernel reads it for late echoes
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_values
    n = offs % n_samples
    re = tl.zeros([BLOCK], dtype=tl.float32)
    im = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(TAPS):
        s = k - TAPS // 2 + 1
        ok = mask & (n + s >= 0) & (n + s < n_samples) & (n < n_samples - 1)
        w = tl.load(wts_ptr + k)
        re += w * tl.load(ch_ptr + 2 * (offs + s), mask=ok, other=0.0)
        im += w * tl.load(ch_ptr + 2 * (offs + s) + 1, mask=ok, other=0.0)
    tl.store(out_ptr + 4 * offs, tl.load(ch_ptr + 2 * offs, mask=mask, other=0.0), mask=mask)
    tl.store(out_ptr + 4 * offs + 1, tl.load(ch_ptr + 2 * offs + 1, mask=mask, other=0.0), mask=mask)
    tl.store(out_ptr + 4 * offs + 2, re, mask=mask)
    tl.store(out_ptr + 4 * offs + 3, im, mask=mask)


@triton.jit
def das_grid_kernel(ch_ptr, x_ptr, y_ptr, z_ptr, row_y_ptr, ttx_ptr, out_ptr, z_from, z_to, n_x, n_y, n_points,
                    n_rows, n_el, n_samples, c, fs, f0, t0, f_number, x_first, pitch_x,
                    TZ: tl.constexpr, TX: tl.constexpr, N_ANG: tl.constexpr, HALF: tl.constexpr):
    # one program: a tile of TZ x TX points in plane q, and the same tile in its mirror plane m
    # ch comes in as int64, so re and im are one read
    # everything named q_ / m_ belongs to one of the two planes, the rest is shared. HALF = n_rows // 2
    q = tl.program_id(0)
    m = n_y - 1 - q
    tile = tl.program_id(1)
    tiles_x = (n_x + TX - 1) // TX
    k = tl.arange(0, TZ * TX)
    iz = z_from + (tile // tiles_x) * TZ + k // TX
    ix = (tile % tiles_x) * TX + k % TX
    mask = (iz < z_to) & (ix < n_x)
    px = tl.load(x_ptr + ix, mask=mask, other=0.0)
    pz = tl.load(z_ptr + iz, mask=mask, other=1.0)  # 1 m: far enough that masked points read the 0 at the end
    py = tl.load(y_ptr + q)
    q_at = (iz * n_x + ix) * n_y + q
    m_at = (iz * n_x + ix) * n_y + m

    ang = tl.arange(0, N_ANG)[:, None]                                                    # (N_ANG, 1)
    mask2 = mask[None, :] & (ang >= 0)                                                    # (N_ANG, TZ * TX)
    q_ttx = tl.load(ttx_ptr + ang * n_points + q_at[None, :], mask=mask2, other=0.0)
    m_ttx = tl.load(ttx_ptr + ang * n_points + m_at[None, :], mask=mask2, other=0.0)
    q_first = (q_ttx - t0) * (2.0 * fs) + 0.5                                             # + 0.5: int() then rounds
    m_first = (m_ttx - t0) * (2.0 * fs) + 0.5
    lines = ang * (n_rows * n_el)
    last = 2 * n_samples - 1

    # how far sideways an element can be and still count, see das_kernel_fast
    x_lo = tl.min(tl.where(mask, px, 1.0e9), axis=0)
    x_hi = tl.max(tl.where(mask, px, -1.0e9), axis=0)
    z_lo = tl.min(tl.where(mask, pz, 1.0e9), axis=0)
    z_hi = tl.max(tl.where(mask, pz, 0.0), axis=0)
    t_lo = tl.min(tl.min(tl.where(mask2, tl.minimum(q_ttx, m_ttx), 1.0e9), axis=1), axis=0)
    reach = c * (t0 + (n_samples - 0.75) / fs - t_lo)
    radius2 = tl.minimum(z_hi * z_hi / (4.0 * f_number * f_number), reach * reach - z_lo * z_lo)

    pz2 = pz * pz
    r_per_m = (2.0 * f_number) / pz
    values_per_m = 2.0 * fs / c
    turns_per_m = f0 / c
    q_re = tl.zeros([N_ANG, TZ * TX], dtype=tl.float32)
    q_im = tl.zeros([N_ANG, TZ * TX], dtype=tl.float32)
    m_re = tl.zeros([N_ANG, TZ * TX], dtype=tl.float32)
    m_im = tl.zeros([N_ANG, TZ * TX], dtype=tl.float32)
    halves = 2
    if q == m:  # the middle plane is its own mirror: q takes half the rows and m the others, added up at the end
        halves = 1
    for half in range(halves):
        row0 = half * HALF
        y0 = tl.load(row_y_ptr + row0)
        y1 = tl.load(row_y_ptr + row0 + HALF - 1)
        off = tl.maximum(tl.maximum(y0 - py, py - y1), 0.0)  # to the nearest of these rows
        radius = tl.sqrt(tl.maximum(radius2 - off * off, 0.0))
        e_lo = tl.maximum(tl.floor((x_lo - radius - x_first) / pitch_x).to(tl.int32), 0)
        e_hi = tl.minimum(tl.floor((x_hi + radius - x_first) / pitch_x).to(tl.int32) + 1, n_el - 1)
        if radius2 <= off * off:
            e_hi = e_lo - 1
        for e in range(e_lo, e_hi + 1):
            dx = px - (x_first + e * pitch_x)
            dx2 = dx * dx
            for part in tl.static_range(HALF):
                row = row0 + part
                dy = py - tl.load(row_y_ptr + row)
                lat2 = dx2 + dy * dy
                # distance, taper and phase as in das_kernel_fast
                dist = tl.sqrt(lat2 + pz2)
                r = tl.sqrt(lat2) * r_per_m
                y = 3.14159265 * (1.0 - r)
                y2 = y * y
                sin_y = y * (1.0 + y2 * (-1.0 / 6.0 + y2 * (1.0 / 120.0 + y2 * (-1.0 / 5040.0 + y2 * (1.0 / 362880.0)))))
                apod = tl.where(r <= 0.5, 1.0, tl.where(r <= 1.0, sin_y * sin_y, 0.0))
                turns = dist * turns_per_m
                h = 3.14159265 * (turns - tl.floor(turns + 0.5))
                h2 = h * h
                sin_h = h * (1.0 + h2 * (-1.0 / 6.0 + h2 * (1.0 / 120.0 + h2 * (-1.0 / 5040.0 + h2 * (1.0 / 362880.0)))))
                cos_h = 1.0 + h2 * (-0.5 + h2 * (1.0 / 24.0 + h2 * (-1.0 / 720.0 + h2 * (1.0 / 40320.0 + h2 * (-1.0 / 3628800.0)))))
                co = (apod * (cos_h * cos_h - sin_h * sin_h))[None, :]
                si = (apod * (2.0 * sin_h * cos_h))[None, :]
                away = (dist * values_per_m)[None, :]

                i = tl.minimum((q_first + away).to(tl.int32), last)
                at = (lines + row * n_el + e) * (last + 1) + i
                s_re, s_im = two_floats(tl.load(ch_ptr + at))
                q_re += s_re * co - s_im * si
                q_im += s_re * si + s_im * co
                i = tl.minimum((m_first + away).to(tl.int32), last)
                at = (lines + (n_rows - 1 - row) * n_el + e) * (last + 1) + i
                s_re, s_im = two_floats(tl.load(ch_ptr + at))
                m_re += s_re * co - s_im * si
                m_im += s_re * si + s_im * co

    # transmit-leg phase, then the angles together
    phase = 6.28318531 * f0 * q_ttx
    co, si = tl.cos(phase), tl.sin(phase)
    q_sum_re = tl.sum(q_re * co - q_im * si, axis=0)
    q_sum_im = tl.sum(q_re * si + q_im * co, axis=0)
    phase = 6.28318531 * f0 * m_ttx
    co, si = tl.cos(phase), tl.sin(phase)
    m_sum_re = tl.sum(m_re * co - m_im * si, axis=0)
    m_sum_im = tl.sum(m_re * si + m_im * co, axis=0)
    if q == m:
        q_sum_re += m_sum_re
        q_sum_im += m_sum_im
    else:
        tl.store(out_ptr + 2 * m_at, m_sum_re, mask=mask)
        tl.store(out_ptr + 2 * m_at + 1, m_sum_im, mask=mask)
    tl.store(out_ptr + 2 * q_at, q_sum_re, mask=mask)
    tl.store(out_ptr + 2 * q_at + 1, q_sum_im, mask=mask)


def upsample_triton(ch, block=256):
    # (..., S) complex64 -> (..., 2 S)
    ch = cp.ascontiguousarray(ch, dtype=cp.complex64)
    out = cp.empty((*ch.shape[:-1], 2 * ch.shape[-1]), dtype=cp.complex64)
    upsample_kernel[(triton.cdiv(ch.size, block),)](as_floats(ch), HALFWAY, as_floats(out), ch.size, ch.shape[-1],
                                                    BLOCK=block, TAPS=len(HALFWAY))
    return out


def das_grid_triton(ch2, x, y, z, row_y, t_tx, out, geom, z_from, z_to, tz=4, tx=8, warps=1):
    # ch2 (A, R, E, 2 S) from upsample_triton viewed as int64, axes float32 with y the same mirrored, row_y (R,) y of
    # each element row, t_tx (A, Z * X * Y), all wrapped. fills rows z_from to z_to of out (Z * X * Y,) complex64, wrapped
    _, rows, els, x_first, pitch = geom
    n_x, n_y = len(x), len(y)
    das_grid_kernel[((n_y + 1) // 2, triton.cdiv(z_to - z_from, tz) * triton.cdiv(n_x, tx))](
        ch2, x, y, z, row_y, t_tx, out, z_from, z_to, n_x, n_y, len(out), rows, els,
        ch2.shape[-1] // 2, C, FS, F0, T0, F_NUMBER, x_first, pitch, TZ=tz, TX=tx, N_ANG=len(ch2), HALF=rows // 2, num_warps=warps)


# weights for the value halfway between two samples, from the 16 around it: sinc under a kaiser window
HALFWAY = np.sinc(np.arange(16) - 7.5) * np.kaiser(33, 5.0)[1::2]
HALFWAY = wrap(cp.asarray(HALFWAY / HALFWAY.sum(), dtype=cp.float32))

rx_xy = cp.ascontiguousarray(rx[:, :2])  # (N, 2), channel z is 0
X_FIRST, PITCH_X = float(rx[0, 0]), float(rx[1, 0] - rx[0, 0])
