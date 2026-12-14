#!/usr/bin/env python3
"""
Fast Riemannian L-BFGS / multi-basin optimizer for PC-90014 (MIX-T2-K4) on Apple Silicon.
Uses libmix.dylib (Apple Accelerate vDSP 2D FFT + exact discrete reverse-mode adjoint).
"""
import argparse
import ctypes
import json
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

K_MAX = 4
N_SLABS = 100
MODES = [(p, q) for p in range(0, K_MAX + 1) for q in range(-K_MAX, K_MAX + 1) if p > 0 or q > 0]
assert len(MODES) == 40
K4_ARR = np.array([(p * p + q * q) ** 2 for (p, q) in MODES], dtype=np.float64)
SCALE_ARR = np.sqrt(K4_ARR * 0.5)  # z = SCALE * (A, B) => sum(z^2) = enstrophy


def load_lib(path):
    lib = ctypes.CDLL(str(path))
    lib.mix_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.mix_create.restype = ctypes.c_void_p
    lib.mix_destroy.argtypes = [ctypes.c_void_p]
    lib.mix_eval.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    lib.mix_eval.restype = ctypes.c_double
    lib.mix_eval_grad.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.mix_eval_grad.restype = ctypes.c_double
    return lib


class MixSolver:
    def __init__(self, lib, log2M=7, Nc=61, substeps=2, p_order=10):
        self.lib = lib
        self.ptr = lib.mix_create(log2M, Nc, substeps, p_order)

    def __del__(self):
        if getattr(self, "ptr", None):
            self.lib.mix_destroy(self.ptr)
            self.ptr = None

    def eval(self, ab):
        ab = np.ascontiguousarray(ab, dtype=np.float64)
        return float(self.lib.mix_eval(self.ptr, ab.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))

    def eval_grad(self, ab):
        ab = np.ascontiguousarray(ab, dtype=np.float64)
        g = np.empty_like(ab)
        val = float(
            self.lib.mix_eval_grad(
                self.ptr,
                ab.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                g.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        return val, g


def ab_from_json(path):
    data = json.load(open(path))
    ab = np.zeros((N_SLABS, 40, 2), dtype=np.float64)
    for s, sl in enumerate(data["slabs"]):
        c_a = sl["cos"]
        s_a = sl["sin"]
        for j, (p, q) in enumerate(MODES):
            ab[s, j, 0] = c_a[p + K_MAX][q + K_MAX] + c_a[-p + K_MAX][-q + K_MAX]
            ab[s, j, 1] = s_a[p + K_MAX][q + K_MAX] - s_a[-p + K_MAX][-q + K_MAX]
    return ab.reshape(N_SLABS, 80)


def json_from_ab(ab, path, comment="PC-90014 candidate"):
    ab = ab.reshape(N_SLABS, 40, 2).copy()
    slabs = []
    for s in range(N_SLABS):
        # Enforce exact rational enstrophy <= 1 with zero rescaling
        c_scale = 1.0
        while True:
            tot = Fraction(0)
            for j, (p, q) in enumerate(MODES):
                A = float(ab[s, j, 0] * c_scale)
                B = float(ab[s, j, 1] * c_scale)
                k4 = (p * p + q * q) ** 2
                tot += Fraction(k4) * (Fraction(A) ** 2 + Fraction(B) ** 2) / 2
            if tot <= 1:
                break
            c_scale *= 1.0 / math.sqrt(float(tot)) * (1.0 - 2.0 ** -48)
        cos_a = [[0.0] * (2 * K_MAX + 1) for _ in range(2 * K_MAX + 1)]
        sin_a = [[0.0] * (2 * K_MAX + 1) for _ in range(2 * K_MAX + 1)]
        for j, (p, q) in enumerate(MODES):
            cos_a[p + K_MAX][q + K_MAX] = float(ab[s, j, 0] * c_scale)
            sin_a[p + K_MAX][q + K_MAX] = float(ab[s, j, 1] * c_scale)
        slabs.append({"cos": cos_a, "sin": sin_a})
    with open(path, "w") as f:
        json.dump({"slabs": slabs, "comment": comment}, f, separators=(",", ":"))


def ab_to_z(ab):
    z = ab.reshape(N_SLABS, 40, 2) * SCALE_ARR[None, :, None]
    return z.reshape(N_SLABS, 80)


def z_to_ab(z):
    ab = z.reshape(N_SLABS, 40, 2) / SCALE_ARR[None, :, None]
    return ab.reshape(N_SLABS, 80)


def project_spheres(z):
    nrm = np.linalg.norm(z, axis=1, keepdims=True)
    return z / np.maximum(nrm, 1e-15)


def project_tangent(z, v):
    # Project each slab row onto T_{z_s} S^79
    dots = np.sum(z * v, axis=1, keepdims=True)
    return v - dots * z


def retract_geodesic(z, d):
    # Exact exponential map on (S^79)^100
    dn = np.linalg.norm(d, axis=1, keepdims=True)
    small = dn < 1e-12
    c = np.cos(dn)
    s = np.where(small, 1.0 - dn * dn / 6.0, np.sin(dn) / np.where(small, 1.0, dn))
    z_new = c * z + s * d
    return project_spheres(z_new)


def parallel_transport(z, d, v):
    # Exact parallel transport of v along geodesic Exp_z(d) on (S^79)^100
    dn = np.linalg.norm(d, axis=1, keepdims=True)
    small = dn < 1e-12
    u = d / np.where(small, 1.0, dn)
    uv = np.sum(u * v, axis=1, keepdims=True)
    return v + ((-np.sin(dn) * z + (np.cos(dn) - 1.0) * u) * uv) * (~small)


def transform_ab(ab, kind):
    """Apply exact symmetry of the 2D torus + initial condition sin(x) (up to sign) to a protocol."""
    ab3 = ab.reshape(N_SLABS, 40, 2)
    c = ab3[:, :, 0] - 1j * ab3[:, :, 1]  # psi_hat(p, q) = c/2
    mode_idx = {m: i for i, m in enumerate(MODES)}
    out = np.zeros_like(c)
    for j, (p, q) in enumerate(MODES):
        if kind == "ref_y":
            # y -> -y flips psi sign and maps (p, q) -> (p, -q)
            mp, mq, sgn = p, -q, -1.0
        elif kind == "ref_x":
            # x -> -x flips sin(x) -> -sin(x) (same H^-1 norm!) and flips psi sign, maps (p,q)->(-p,q)
            mp, mq, sgn = -p, q, -1.0
        elif kind == "rot180":
            # (x,y) -> (-x,-y): preserves orientation, flips sin(x) -> -sin(x), maps (p,q)->(-p,-q)
            mp, mq, sgn = -p, -q, +1.0
        elif kind == "shift_y_pi":
            # y -> y + pi: preserves sin(x), multiplies mode (p,q) by (-1)^q
            mp, mq, sgn = p, q, (-1.0 if (q & 1) else 1.0)
        elif kind == "shift_x_pi":
            # x -> x + pi: flips sin(x) -> -sin(x), multiplies mode (p,q) by (-1)^p
            mp, mq, sgn = p, q, (-1.0 if (p & 1) else 1.0)
        elif kind == "shift_y_half":
            # y -> y + pi/2: multiplies c by e^{-i q pi/2}
            out[:, j] = c[:, j] * ((-1j) ** q)
            continue
        else:
            raise ValueError(kind)
        if (mp, mq) in mode_idx:
            out[:, j] = sgn * c[:, mode_idx[(mp, mq)]]
        else:
            out[:, j] = sgn * np.conj(c[:, mode_idx[(-mp, -mq)]])
    res = np.stack([out.real, -out.imag], axis=2)
    return res.reshape(N_SLABS, 80)


def splice_ab(ab1, ab2, center, width=2.0):
    w = 1.0 / (1.0 + np.exp(np.clip(-(np.arange(N_SLABS) - center) / width, -35.0, 35.0)))
    return (1.0 - w[:, None]) * ab1 + w[:, None] * ab2


def rlbfgs(solver, z0, max_iter=1500, mem=40, save_prefix=None, log_every=25, tag="run"):
    t0 = time.time()
    z = project_spheres(z0.copy())

    def fg(z_cur):
        ab = z_to_ab(z_cur)
        val, g_ab = solver.eval_grad(ab)
        g_z = (g_ab.reshape(N_SLABS, 40, 2) / SCALE_ARR[None, :, None]).reshape(N_SLABS, 80)
        g_tan = project_tangent(z_cur, g_z)
        return val, g_tan, g_z

    f, g, g_full = fg(z)
    best_f = f
    best_z = z.copy()
    print(f"[{tag}] it=0  M={f:.10f}  |g_tan|={np.linalg.norm(g):.5f}  t={time.time()-t0:.1f}s", flush=True)

    S_hist, Y_hist, R_hist = [], [], []
    alpha_init = 1.0

    for it in range(1, max_iter + 1):
        # Two-loop L-BFGS on tangent space
        q = g.copy()
        m = len(S_hist)
        a_arr = [0.0] * m
        for i in range(m - 1, -1, -1):
            a_i = R_hist[i] * float(np.sum(S_hist[i] * q))
            a_arr[i] = a_i
            q = q - a_i * Y_hist[i]
        if m > 0:
            gamma = float(np.sum(S_hist[-1] * Y_hist[-1])) / max(float(np.sum(Y_hist[-1] * Y_hist[-1])), 1e-30)
            gamma = max(min(gamma, 1e3), 1e-6)
        else:
            gamma = min(0.05 / max(float(np.linalg.norm(g)), 1e-12), 1.0)
        r = gamma * q
        for i in range(m):
            b_i = R_hist[i] * float(np.sum(Y_hist[i] * r))
            r = r + S_hist[i] * (a_arr[i] - b_i)
        d = -project_tangent(z, r)
        gd = float(np.sum(g * d))
        if gd >= 0.0:
            S_hist.clear(); Y_hist.clear(); R_hist.clear()
            d = -g
            gd = float(np.sum(g * d))

        # Backtracking Armijo line search with occasional expansion
        step = 1.0
        c1 = 1e-4
        accepted = False
        f_new = f
        z_new = z
        for ls in range(18):
            z_try = retract_geodesic(z, step * d)
            f_try = solver.eval(z_to_ab(z_try))
            if math.isfinite(f_try) and f_try <= f + c1 * step * gd:
                z_new = z_try
                f_new = f_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            # Reset history and try tiny steepest descent
            S_hist.clear(); Y_hist.clear(); R_hist.clear()
            d = -g
            gd = float(np.sum(g * d))
            step = 1e-3 / max(float(np.linalg.norm(g)), 1e-12)
            for ls in range(15):
                z_try = retract_geodesic(z, step * d)
                f_try = solver.eval(z_to_ab(z_try))
                if math.isfinite(f_try) and f_try < f:
                    z_new = z_try
                    f_new = f_try
                    accepted = True
                    break
                step *= 0.4
            if not accepted:
                print(f"[{tag}] line search stalled at it={it}, M={f:.10f}", flush=True)
                break

        f_chk, g_new, g_full_new = fg(z_new)
        step_d = step * d
        s_vec = parallel_transport(z, step_d, step_d)
        g_tr = parallel_transport(z, step_d, g)
        y_vec = g_new - g_tr

        # Transport existing history
        S_hist = [parallel_transport(z, step_d, v) for v in S_hist]
        Y_hist = [parallel_transport(z, step_d, v) for v in Y_hist]

        sy = float(np.sum(s_vec * y_vec))
        if sy > 1e-18 * float(np.linalg.norm(s_vec) * np.linalg.norm(y_vec)):
            if len(S_hist) >= mem:
                S_hist.pop(0); Y_hist.pop(0); R_hist.pop(0)
            S_hist.append(s_vec)
            Y_hist.append(y_vec)
            R_hist.append(1.0 / sy)

        z, f, g, g_full = z_new, f_chk, g_new, g_full_new
        if f < best_f:
            best_f = f
            best_z = z.copy()
            if save_prefix and (it % 100 == 0 or it == max_iter):
                np.save(f"{save_prefix}_best.npy", z_to_ab(best_z))
                json_from_ab(z_to_ab(best_z), f"{save_prefix}_best.json", comment=f"{tag} it={it} M={best_f:.10f}")
        if it % log_every == 0 or it == max_iter:
            rad = np.sum(z * g_full, axis=1)
            print(
                f"[{tag}] it={it:4d} M={f:.10f} best={best_f:.10f} |g|={np.linalg.norm(g):.5f} "
                f"step={step:.3g} max_rad={rad.max():+.4e} t={time.time()-t0:.1f}s",
                flush=True,
            )

    if save_prefix:
        np.save(f"{save_prefix}_best.npy", z_to_ab(best_z))
        json_from_ab(z_to_ab(best_z), f"{save_prefix}_best.json", comment=f"{tag} final M={best_f:.10f}")
    return best_f, best_z


def self_test(lib, ref_json):
    ab = ab_from_json(ref_json)
    s128 = MixSolver(lib, log2M=7, Nc=61, substeps=2, p_order=10)
    t0 = time.time()
    v0, g0 = s128.eval_grad(ab)
    dt = time.time() - t0
    print(f"[TEST M=128 Nc=61 m=2] M={v0:.12f} (expected ~0.00663012435) |g|={np.linalg.norm(g0):.8f} time={dt*1000:.1f}ms")

    # Finite difference check on 8 random entries across slabs
    rng = np.random.default_rng(123)
    eps = 1e-6
    max_rel = 0.0
    for _ in range(8):
        s = int(rng.integers(0, N_SLABS))
        k = int(rng.integers(0, 80))
        ab_p = ab.copy(); ab_p[s, k] += eps
        ab_m = ab.copy(); ab_m[s, k] -= eps
        fd = (s128.eval(ab_p) - s128.eval(ab_m)) / (2 * eps)
        an = g0[s, k]
        rel = abs(fd - an) / max(abs(fd), abs(an), 1e-12)
        max_rel = max(max_rel, rel)
        print(f"  FD check (s={s:2d}, k={k:2d}): an={an:+.12e} fd={fd:+.12e} rel={rel:.3e}")
    assert max_rel < 1e-7, f"Adjoint gradient mismatch: {max_rel}"
    print(f"[TEST PASS] Max relative gradient error = {max_rel:.3e}")

    # Also test M=256 Nc=120 m=4
    s256 = MixSolver(lib, log2M=8, Nc=120, substeps=4, p_order=10)
    t1 = time.time()
    v256 = s256.eval(ab)
    print(f"[TEST M=256 Nc=120 m=4] M={v256:.12f} (check.py M_est=0.006630125648) time={(time.time()-t1)*1000:.1f}ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="./libmix.dylib")
    ap.add_argument("--mode", choices=["test", "opt"], default="test")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--init", default="cont")
    ap.add_argument("--center", type=float, default=50.0)
    ap.add_argument("--width", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log2M", type=int, default=7)
    ap.add_argument("--Nc", type=int, default=61)
    ap.add_argument("--substeps", type=int, default=2)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--mem", type=int, default=50)
    ap.add_argument("--out", default="out")
    args = ap.parse_args()

    lib = load_lib(args.lib)
    if args.mode == "test":
        self_test(lib, args.ref)
        return

    ab_ref = ab_from_json(args.ref)
    if args.init == "cont":
        ab0 = ab_ref
    elif args.init.startswith("splice_"):
        sym = args.init[len("splice_"):]
        ab0 = splice_ab(ab_ref, transform_ab(ab_ref, sym), args.center, args.width)
    elif args.init == "perturb":
        rng = np.random.default_rng(args.seed)
        z_ref = project_spheres(ab_to_z(ab_ref))
        z0 = project_spheres(z_ref + 0.25 * rng.normal(size=z_ref.shape))
        ab0 = z_to_ab(z0)
    elif args.init == "random_smooth":
        rng = np.random.default_rng(args.seed)
        # Smooth temporal Gaussian process over slabs + higher weight on |k|<=2
        raw = rng.normal(size=(N_SLABS, 80))
        # Temporal low-pass filter
        t = np.arange(N_SLABS)
        K_t = np.exp(-0.5 * ((t[:, None] - t[None, :]) / 4.0) ** 2)
        z0 = K_t @ raw
        # Bias slightly toward low wave numbers
        w_k = np.repeat(1.0 / np.sqrt(K4_ARR), 2)
        z0 = project_spheres(z0 * w_k[None, :])
        ab0 = z_to_ab(z0)
    elif args.init == "npy":
        ab0 = np.load(args.ref)
    else:
        raise ValueError(args.init)

    solver = MixSolver(lib, log2M=args.log2M, Nc=args.Nc, substeps=args.substeps, p_order=10)
    z0 = project_spheres(ab_to_z(ab0))
    rlbfgs(solver, z0, max_iter=args.iters, mem=args.mem, save_prefix=args.out, tag=Path(args.out).name)


if __name__ == "__main__":
    main()
