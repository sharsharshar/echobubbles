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

from gpu import C, F0, F_NUMBER, FS, T0, n_ang, n_s, rx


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


# svd filter, streaming: the n x n matrix of frame-against-frame products (gram matrix) only changes in
# one row and column when a frame arrives. this computes that row: out[j] = sum over i of conj(hist[j, i]) * new[i]

@triton.jit
def gram_row_kernel(hist_ptr, new_ptr, out_ptr, n_values, n_blocks, BLOCK: tl.constexpr):
    # one program = one stored frame j x one block of values, writes one partial sum
    # float64 on purpose: tissue is ~1000x the bubbles, float32 sums over 265k values would bury them
    j = tl.program_id(0)
    b = tl.program_id(1)
    offs = b * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_values
    at = 2 * (j * n_values + offs)
    h_re = tl.load(hist_ptr + at, mask=mask, other=0.0).to(tl.float64)
    h_im = tl.load(hist_ptr + at + 1, mask=mask, other=0.0).to(tl.float64)
    x_re = tl.load(new_ptr + 2 * offs, mask=mask, other=0.0).to(tl.float64)
    x_im = tl.load(new_ptr + 2 * offs + 1, mask=mask, other=0.0).to(tl.float64)
    tl.store(out_ptr + 2 * (j * n_blocks + b), tl.sum(h_re * x_re + h_im * x_im, axis=0))
    tl.store(out_ptr + 2 * (j * n_blocks + b) + 1, tl.sum(h_re * x_im - h_im * x_re, axis=0))


def gram_row_triton(hist, new, block=4096):
    # (n, P) complex64, (P,) complex64 -> (n,) complex128
    n, n_values = hist.shape
    n_blocks = triton.cdiv(n_values, block)
    partial = cp.empty((n, n_blocks), dtype=cp.complex128)
    gram_row_kernel[(n, n_blocks)](as_floats(hist), as_floats(new), as_floats(partial), n_values, n_blocks, BLOCK=block)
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
def das_kernel_fast(ch_ptr, pts_ptr, rx_ptr, ttx_ptr, out_ptr, n_points, n_channels, n_samples,
                    c, fs, f0, t0, f_number, BLOCK: tl.constexpr, N_ANG: tl.constexpr):
    # same sum, two changes:
    #   - no angle loop. every value that depends on the angle is a 2d (N_ANG, BLOCK) tensor,
    #     so the transmit times are loaded once per program instead of once per channel
    #   - the phase 2 pi f0 (t_tx + dist) is split. the dist part only depends on (point, channel)
    #     so it's one cos/sin per channel instead of one per angle, and it absorbs the apodization.
    #     the t_tx part only depends on (angle, point) so it's applied once, after the channel loop
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_points
    px = tl.load(pts_ptr + 3 * offs, mask=mask, other=0.0)
    py = tl.load(pts_ptr + 3 * offs + 1, mask=mask, other=0.0)
    pz = tl.load(pts_ptr + 3 * offs + 2, mask=mask, other=1.0)

    ang = tl.arange(0, N_ANG)[:, None]                                            # (N_ANG, 1)
    mask2 = mask[None, :] & (ang >= 0)                                            # (N_ANG, BLOCK)
    ttx = tl.load(ttx_ptr + ang * n_points + offs[None, :], mask=mask2, other=0.0)  # (N_ANG, BLOCK)
    angle_base = ang * (n_channels * n_samples)

    acc_re = tl.zeros([N_ANG, BLOCK], dtype=tl.float32)
    acc_im = tl.zeros([N_ANG, BLOCK], dtype=tl.float32)
    for n in range(n_channels):
        dx = px - tl.load(rx_ptr + 2 * n)
        dy = py - tl.load(rx_ptr + 2 * n + 1)
        lateral2 = dx * dx + dy * dy
        dist = tl.sqrt(lateral2 + pz * pz) / c
        r = tl.sqrt(lateral2) * (2.0 * f_number) / pz
        taper = 0.5 * (1.0 + tl.cos(3.14159265 * (r - 0.5) / 0.5))
        apod = tl.where(r <= 0.5, 1.0, tl.where(r <= 1.0, taper, 0.0))
        phase = 6.28318531 * f0 * dist
        rot_re = (apod * tl.cos(phase))[None, :]   # receive-leg phase and apodization, one per (point, channel)
        rot_im = (apod * tl.sin(phase))[None, :]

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


def das_triton(iq_frame, pts, t_tx, block=128, fast=True):
    # (A, R, E, S) complex64, (P, 3) float32, (A, P) float32 -> (P,) complex64, same as gpu.das_gpu
    # block 128-256 measured fastest, smaller blocks are 2x slower
    ch = cp.ascontiguousarray(iq_frame.reshape(n_ang, -1, n_s), dtype=cp.complex64)
    pts = cp.ascontiguousarray(pts, dtype=cp.float32)
    t_tx = cp.ascontiguousarray(t_tx, dtype=cp.float32)
    out = cp.empty(len(pts), dtype=cp.complex64)
    t = torch.from_dlpack
    grid = (triton.cdiv(len(pts), block),)
    if fast:
        das_kernel_fast[grid](as_floats(ch), t(pts), t(rx_xy), t(t_tx), as_floats(out), len(pts), ch.shape[1], n_s,
                              C, FS, F0, T0, F_NUMBER, BLOCK=block, N_ANG=n_ang)
    else:
        das_kernel[grid](as_floats(ch), t(pts), t(rx_xy), t(t_tx), as_floats(out), len(pts), ch.shape[1], n_s, n_ang,
                         C, FS, F0, T0, F_NUMBER, BLOCK=block)
    return out


rx_xy = cp.ascontiguousarray(rx[:, :2])  # (N, 2), channel z is 0
    