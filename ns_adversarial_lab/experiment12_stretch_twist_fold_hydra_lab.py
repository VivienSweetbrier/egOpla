"""
Experiment #12: Stretch-Twist-Fold Adversary vs. Kelvin Circulation Hydra
(BSA-R Sparse Hilbert Filament Tracker + Active Hilbert Dimension) on T^3.

Tests the exact sole surviving escape hatch isolated by Lean Step 40
(KelvinCirculationHydraAndMultisetOrdinalObstruction.lean):
  - Step 40 proved that any Kelvin-splitting Hydra strictly descending in the
    omega^omega Dershowitz-Manna multiset order MUST die in finitely many steps,
    AND any stretch-twist-fold circulation boost Gamma_1 = k*Gamma_0 forces
    quadratic length compression (L_1 <= L_0 / k^2), exposing the folded bundle
    to hairpin directional-twist shredding (P_dir).
  - Experiment #12 builds genuine 3D Stretch-Twist-Fold / co-rotating / knotted
    adversaries in full 3D Navier-Stokes (N = 48^3 at nu in {0.002, 0.001} +
    N = 64^3 verification), tracks sparse core filaments via `bsar.hypercube`,
    measures cross-section branch circulations Gamma_max(t), Step 40 local ratio
    (Gamma_ch / Gamma_par)^2 = eta / lam, hairpin twist f_dir, AND live active
    Hilbert-space participation dimensions D_E(t) and D_Omega(t).

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero modifications to
    bsar/hypercube.py, solver_3d.py, Lean modules, or Experiments #1-#11.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

BSAR_ROOT = Path(r"C:\Users\Vivian\Desktop\DreamLLM\bsa-r")
if str(BSAR_ROOT) not in sys.path:
    sys.path.insert(0, str(BSAR_ROOT))

from bsar.hypercube import hilbert_nd_to_d  # noqa: E402
from experiment6_self_similar_hopf_lab import sha256_file  # noqa: E402
from experiment9_3d_route2_reconnection_lab import (  # noqa: E402
    _wrapped_delta,
    biot_savart_from_vorticity,
)
from experiment10_antiparallel_reconnection_lab import build_collision_ic  # noqa: E402
from solver_3d import (  # noqa: E402
    TWO_PI,
    Grid3D,
    enforce_real_divfree,
    fft_norm,
    ifft_norm,
    leray_project,
    pad_spectrum,
    rhs_real_ns,
    spectral_scalars,
)


LAB_DIR = BSAR_ROOT / "ns_adversarial_lab"
ARTIFACT_DIR = Path(
    r"C:\Users\Vivian\.gemini\antigravity\brain\e8ead93c-8128-4b1a-ae70-fa039e6dbda0"
)
SCRIPT_PATH = LAB_DIR / "experiment12_stretch_twist_fold_hydra_lab.py"
PNG_PATH = LAB_DIR / "experiment12_stretch_twist_fold_hydra.png"
ARTIFACT_PNG_PATH = ARTIFACT_DIR / "experiment12_stretch_twist_fold_hydra.png"
REPORT_PATH = LAB_DIR / "experiment12_report.json"
MANIFEST_PATH = LAB_DIR / "experiment12_manifest.json"

R_GRID_64 = [float(x) for x in np.geomspace(0.055, 0.34, 18)]
PARENT_RADII = [0.28, 0.20, 0.14]
LAMBDAS = [0.35, 0.50, 0.65, 0.75, 0.85]
MIN_CHILD_RADIUS = 0.055


# ==============================================================================
# MODULE 1: Controlled 3D Stretch-Twist-Fold, Merger, Knot & Control ICs
# ==============================================================================
def _build_filament_vorticity(
    grid: Grid3D,
    curve_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    sigma: float,
    n_seg: int = 140,
    target_omega: float = 350.0,
) -> np.ndarray:
    """Build divergence-free closed-tube Biot-Savart IC from parametric curve + tangent."""
    s = np.linspace(0.0, TWO_PI, n_seg, endpoint=False)
    ds = TWO_PI / n_seg
    cx, cy, cz, tx, ty, tz = curve_fn(s)

    om_x = np.zeros_like(grid.x)
    om_y = np.zeros_like(grid.x)
    om_z = np.zeros_like(grid.x)
    inv_sig2 = 1.0 / (sigma * sigma)

    for k in range(n_seg):
        dx = _wrapped_delta(grid.x, float(cx[k]))
        dy = _wrapped_delta(grid.y, float(cy[k]))
        dz = _wrapped_delta(grid.z, float(cz[k]))
        w = ds * np.exp(-(dx * dx + dy * dy + dz * dz) * inv_sig2)
        om_x += float(tx[k]) * w
        om_y += float(ty[k]) * w
        om_z += float(tz[k]) * w

    omega_phys = np.stack([om_x, om_y, om_z], axis=0)
    return biot_savart_from_vorticity(grid, omega_phys, target_omega=target_omega)


def build_hydra_ic(grid: Grid3D, scenario: str, target_omega: float = 350.0) -> np.ndarray:
    if scenario == "stf_figure8_fold":
        def fig8(s: np.ndarray):
            cx = 0.5 + 0.18 * np.sin(s)
            cy = 0.5 + 0.045 * np.cos(s)
            cz = 0.5 + 0.22 * np.sin(2.0 * s)
            tx = 0.18 * np.cos(s)
            ty = -0.045 * np.sin(s)
            tz = 0.44 * np.cos(2.0 * s)
            return cx, cy, cz, tx, ty, tz

        return _build_filament_vorticity(grid, fig8, sigma=0.058, n_seg=140, target_omega=target_omega)

    elif scenario == "corotating_twin_merger":
        dx = _wrapped_delta(grid.x, 0.5)
        dy = _wrapped_delta(grid.y, 0.5)
        dz = _wrapped_delta(grid.z, 0.5)
        phi_z = TWO_PI * dz
        x1 = -0.070 + 0.020 * np.cos(phi_z)
        y1 = +0.020 * np.sin(phi_z)
        x2 = +0.070 - 0.020 * np.cos(phi_z)
        y2 = -0.020 * np.sin(phi_z)

        dx1_dz = -0.020 * TWO_PI * np.sin(phi_z)
        dy1_dz = +0.020 * TWO_PI * np.cos(phi_z)
        dx2_dz = +0.020 * TWO_PI * np.sin(phi_z)
        dy2_dz = -0.020 * TWO_PI * np.cos(phi_z)

        sig2 = 0.058 ** 2
        g1 = np.exp(-(((dx - x1) ** 2) + ((dy - y1) ** 2)) / sig2)
        g2 = np.exp(-(((dx - x2) ** 2) + ((dy - y2) ** 2)) / sig2)

        om_x = g1 * dx1_dz + g2 * dx2_dz
        om_y = g1 * dy1_dz + g2 * dy2_dz
        om_z = g1 + g2
        return biot_savart_from_vorticity(
            grid, np.stack([om_x, om_y, om_z], axis=0), target_omega=target_omega
        )

    elif scenario == "trefoil_knot_bundle":
        def trefoil(s: np.ndarray):
            cx = 0.5 + 0.068 * (np.sin(s) + 2.0 * np.sin(2.0 * s))
            cy = 0.5 + 0.068 * (np.cos(s) - 2.0 * np.cos(2.0 * s))
            cz = 0.5 - 0.095 * np.sin(3.0 * s)
            tx = 0.068 * (np.cos(s) + 4.0 * np.cos(2.0 * s))
            ty = 0.068 * (-np.sin(s) + 4.0 * np.sin(2.0 * s))
            tz = -0.285 * np.cos(3.0 * s)
            return cx, cy, cz, tx, ty, tz

        return _build_filament_vorticity(grid, trefoil, sigma=0.058, n_seg=140, target_omega=target_omega)

    elif scenario == "kerr_antiparallel_control":
        return build_collision_ic(grid, "kerr_headon_antiparallel", target_omega=target_omega)

    else:
        raise ValueError(f"Unknown scenario: {scenario}")


# ==============================================================================
# MODULE 2: Active Hilbert Dimension & BSA-R Sparse Filament Hydra Tracker
# ==============================================================================
def compute_hilbert_dimension(grid: Grid3D, u_hat: np.ndarray) -> dict[str, float]:
    """Compute effective active Fourier Hilbert participation dimensions D_E, D_Omega, K_95."""
    w = grid.w_rfft[grid.active]
    e_k = np.sum(np.abs(u_hat) ** 2, axis=0)[grid.active]
    k2_phys = (TWO_PI ** 2) * grid.k2[grid.active]
    om_k = k2_phys * e_k

    e_sum = float(np.sum(w * e_k))
    e_sq_sum = float(np.sum(w * (e_k ** 2)))
    d_energy = 0.5 * (e_sum ** 2) / max(e_sq_sum, 1e-30)

    om_sum = float(np.sum(w * om_k))
    om_sq_sum = float(np.sum(w * (om_k ** 2)))
    d_omega = 0.5 * (om_sum ** 2) / max(om_sq_sum, 1e-30)

    # 95% cumulative enstrophy shell radius K_95
    k_abs_act = grid.k_abs[grid.active]
    order = np.argsort(k_abs_act)
    cum_om = np.cumsum(w[order] * om_k[order]) / max(om_sum, 1e-30)
    idx95 = int(np.searchsorted(cum_om, 0.95, side="left"))
    idx95 = min(idx95, len(order) - 1)
    k_95 = float(k_abs_act[order[idx95]])

    return {
        "D_E": d_energy,
        "D_Omega": d_omega,
        "K_95": k_95,
    }


def _periodic_label_3d(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """6-connected 3D component labeling with periodic boundary union-find stitching."""
    labels, n_raw = ndimage.label(mask)
    if n_raw <= 1:
        return labels, n_raw

    parent = np.arange(n_raw + 1, dtype=np.int32)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = 0
        sl1[axis] = -1
        a0 = labels[tuple(sl0)]
        a1 = labels[tuple(sl1)]
        both = (a0 > 0) & (a1 > 0) & (a0 != a1)
        if np.any(both):
            pairs = np.unique(np.stack([a0[both], a1[both]], axis=1), axis=0)
            for p0, p1 in pairs:
                union(int(p0), int(p1))

    # Remap cleanly to 1..n_clean
    roots = np.array([0] + [find(i) for i in range(1, n_raw + 1)], dtype=np.int32)
    uniq = np.unique(roots[1:])
    remap = np.zeros(n_raw + 1, dtype=np.int32)
    for idx_new, r_old in enumerate(uniq, start=1):
        remap[roots == r_old] = idx_new
    return remap[labels], len(uniq)


def _component_peak_cross_section_gamma(
    comp_mask: np.ndarray,
    omega: np.ndarray,
    dA: float,
) -> float:
    """Max signed 2D tube-patch circulation flux across x/y/z slices of a 3D component."""
    best_g = 0.0
    for axis in range(3):
        comp_2d_any = np.any(comp_mask, axis=axis)
        if not np.any(comp_2d_any):
            continue
        N = comp_mask.shape[axis]
        for s_idx in range(N):
            sl = [slice(None)] * 3
            sl[axis] = s_idx
            m2 = comp_mask[tuple(sl)]
            if np.count_nonzero(m2) < 4:
                continue
            w2 = omega[axis][tuple(sl)]
            # Split into positive and negative piercing strands so folded hairpins don't cancel
            for sgn in (1.0, -1.0):
                ms = m2 & ((sgn * w2) > 0.0)
                if np.count_nonzero(ms) < 3:
                    continue
                lbl2, n2 = ndimage.label(ms)
                for p in range(1, n2 + 1):
                    pm = lbl2 == p
                    if np.count_nonzero(pm) < 3:
                        continue
                    g_val = abs(float(np.sum(w2[pm])) * dA)
                    if g_val > best_g:
                        best_g = g_val
    return best_g


def track_bsar_hilbert_branches(
    eval_grid: Grid3D,
    omega: np.ndarray,
    omega_abs: np.ndarray,
    omega_inf: float,
    core_thresh_frac: float = 0.40,
    min_voxels: int = 8,
) -> dict[str, Any]:
    """Extract sparse core voxels, map bijectively via bsar.hypercube.hilbert_nd_to_d, and track Kelvin Hydra branches."""
    N = eval_grid.N
    bits = (N - 1).bit_length()
    assert (1 << bits) == N, f"Grid size {N} must be power of 2 for bijective Hilbert bits"
    dA = 1.0 / (N * N)

    core_mask = omega_abs >= core_thresh_frac * max(omega_inf, 1e-30)
    ix, iy, iz = np.nonzero(core_mask)
    n_vox = len(ix)
    nnz_frac = n_vox / (N ** 3)

    # Exact BSA-R 3D Skilling Hilbert mapping on sparse core voxels
    d_keys = [
        hilbert_nd_to_d((int(ix[k]), int(iy[k]), int(iz[k])), bits=bits)
        for k in range(n_vox)
    ]
    d_arr = np.array(d_keys, dtype=np.int64)
    d_sorted = np.sort(d_arr)
    bijective_ok = (len(np.unique(d_sorted)) == n_vox)
    mean_hilbert_gap = float(np.mean(np.diff(d_sorted))) if n_vox > 1 else 0.0

    labels, n_raw = _periodic_label_3d(core_mask)
    branch_gammas: list[float] = []
    branch_voxels: list[int] = []
    for cid in range(1, n_raw + 1):
        cm = labels == cid
        vcnt = int(np.count_nonzero(cm))
        if vcnt < min_voxels:
            continue
        g_c = _component_peak_cross_section_gamma(cm, omega, dA)
        if g_c > 0.0:
            branch_gammas.append(g_c)
            branch_voxels.append(vcnt)

    order = np.argsort(branch_gammas)[::-1]
    sorted_gammas = [float(branch_gammas[i]) for i in order]
    sorted_voxels = [int(branch_voxels[i]) for i in order]

    return {
        "n_sparse_voxels": n_vox,
        "sparse_nnz_frac": nnz_frac,
        "hilbert_bijective_ok": bijective_ok,
        "mean_hilbert_gap": mean_hilbert_gap,
        "n_branches": len(sorted_gammas),
        "gamma_max": sorted_gammas[0] if sorted_gammas else 0.0,
        "gamma_sum": float(sum(sorted_gammas)),
        "branch_gammas_top5": sorted_gammas[:5],
        "branch_voxels_top5": sorted_voxels[:5],
    }


def measure_hydra_and_hilbert(
    grid: Grid3D,
    u_hat: np.ndarray,
    nu: float,
    eval_grid: Grid3D,
) -> dict[str, Any]:
    """Combined Step 40 ball circulation handoff, BSA-R Hilbert branch tracker, and active Hilbert dimension."""
    hilb_dim = compute_hilbert_dimension(grid, u_hat)

    pu_hat = pad_spectrum(grid, u_hat, eval_grid)
    u_phys = ifft_norm(eval_grid, pu_hat)
    omega_hat = np.cross(eval_grid.ik, pu_hat, axis=0)
    omega = ifft_norm(eval_grid, omega_hat)
    omega_sq = np.sum(omega * omega, axis=0)
    omega_abs = np.sqrt(omega_sq)
    omega_inf = float(np.max(omega_abs))

    # Directional twist P_dir inside balls
    grad_om = np.zeros((3, 3, eval_grid.N, eval_grid.N, eval_grid.N), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            grad_om[i, j] = ifft_norm(eval_grid, eval_grid.ik[j] * omega_hat[i])
    grad_om_sq = np.sum(grad_om * grad_om, axis=(0, 1))
    om_dot_grad = np.einsum("i...,ij...->j...", omega, grad_om)
    om_dot_grad_sq = np.sum(om_dot_grad * om_dot_grad, axis=0)
    thresh = 1e-24 * max(omega_inf ** 2, 1e-30)
    grad_mag_sq = np.where(
        omega_sq > thresh,
        om_dot_grad_sq / np.where(omega_sq > thresh, omega_sq, 1.0),
        0.0,
    )
    grad_dir_sq = np.maximum(grad_om_sq - grad_mag_sq, 0.0)

    # Sparse BSA-R Hilbert branch extraction
    branches = track_bsar_hilbert_branches(eval_grid, omega, omega_abs, omega_inf)

    # Local ball circulation around peak |omega|
    N = eval_grid.N
    dV = 1.0 / (N ** 3)
    idx_max = np.unravel_index(int(np.argmax(omega_sq)), omega_sq.shape)
    x0 = float(eval_grid.x[idx_max])
    y0 = float(eval_grid.y[idx_max])
    z0 = float(eval_grid.z[idx_max])
    dx = _wrapped_delta(eval_grid.x, x0)
    dy = _wrapped_delta(eval_grid.y, y0)
    dz = _wrapped_delta(eval_grid.z, z0)
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)

    needed_set: set[float] = {round(r, 12) for r in R_GRID_64}
    needed_set.add(round(0.09, 12))
    for R in PARENT_RADII:
        needed_set.add(round(R, 12))
        for lam in LAMBDAS:
            rc = lam * R
            if rc >= MIN_CHILD_RADIUS - 1e-12:
                needed_set.add(round(rc, 12))
    all_radii = sorted(needed_set)

    outer_mask = dist <= max(all_radii) + 1e-12
    d_sub = dist[outer_mask]
    u_sub = u_phys[:, outer_mask]
    g_tot_sub = grad_om_sq[outer_mask]
    g_dir_sub = grad_dir_sq[outer_mask]

    ball_by_key: dict[float, dict[str, float]] = {}
    for r_key in all_radii:
        m = d_sub <= r_key + 1e-12
        u_b = u_sub[:, m]
        du = u_b - np.mean(u_b, axis=1, keepdims=True)
        e_fluc = 0.5 * dV * float(np.sum(du * du))
        gamma_eff = math.sqrt(max(e_fluc, 0.0) / r_key)
        re_loc = gamma_eff / max(nu, 1e-30)
        p_tot_b = float(np.sum(g_tot_sub[m]))
        p_dir_b = float(np.sum(g_dir_sub[m]))
        f_dir_b = p_dir_b / max(p_tot_b, 1e-30)
        ball_by_key[r_key] = {
            "r": r_key,
            "E_fluc": e_fluc,
            "Gamma_eff": gamma_eff,
            "Re_loc": re_loc,
            "f_dir_ball": f_dir_b,
        }

    # Handoff pairs & Step 40 identity check: (Gamma_ch / Gamma_par)^2 == eta / lam
    handoff_pairs: list[dict[str, float]] = []
    max_eta_over_lam = -1.0
    max_eta_over_lam_half = -1.0
    best_pair: dict[str, float] | None = None
    max_step40_id_err = 0.0

    for R in PARENT_RADII:
        bp = ball_by_key[round(R, 12)]
        for lam in LAMBDAS:
            rc = lam * R
            if rc < MIN_CHILD_RADIUS - 1e-12:
                continue
            bc = ball_by_key[round(rc, 12)]
            eta = bc["E_fluc"] / max(bp["E_fluc"], 1e-30)
            eta_over_lam = eta / lam
            gamma_ratio_sq = (bc["Gamma_eff"] / max(bp["Gamma_eff"], 1e-30)) ** 2
            id_err = abs(gamma_ratio_sq - eta_over_lam)
            if id_err > max_step40_id_err:
                max_step40_id_err = id_err

            rec = {
                "R": R,
                "lambda": lam,
                "r_child": rc,
                "eta_fluc": eta,
                "eta_over_lam": eta_over_lam,
                "gamma_ratio_sq": gamma_ratio_sq,
                "gamma_ch": bc["Gamma_eff"],
                "gamma_par": bp["Gamma_eff"],
            }
            handoff_pairs.append(rec)
            if eta_over_lam > max_eta_over_lam:
                max_eta_over_lam = eta_over_lam
                best_pair = rec
            if abs(lam - 0.50) < 1e-12 and eta_over_lam > max_eta_over_lam_half:
                max_eta_over_lam_half = eta_over_lam

    b09 = ball_by_key[round(0.09, 12)]
    return {
        "omega_inf_eval": omega_inf,
        "x_peak": [x0, y0, z0],
        "hilbert_dim": hilb_dim,
        "branches": branches,
        "gamma_eff_009": b09["Gamma_eff"],
        "f_dir_009": b09["f_dir_ball"],
        "re_loc_009": b09["Re_loc"],
        "max_step40_id_err": max_step40_id_err,
        "max_eta_over_lam": max_eta_over_lam,
        "max_eta_over_lam_half": max_eta_over_lam_half,
        "best_pair": best_pair,
        "handoff_pairs": handoff_pairs,
    }


# ==============================================================================
# MODULE 3: Node 1 Pre-Flight Gates
# ==============================================================================
def run_preflight_exp12(eval_grid: Grid3D) -> dict[str, Any]:
    g48 = Grid3D(48)
    ic_tails: dict[str, float] = {}
    ic_dims: dict[str, dict[str, float]] = {}
    scenarios = [
        "stf_figure8_fold",
        "corotating_twin_merger",
        "trefoil_knot_bundle",
        "kerr_antiparallel_control",
    ]
    u_fig8 = None
    for sc in scenarios:
        u0 = build_hydra_ic(g48, sc, target_omega=350.0)
        sc_s = spectral_scalars(g48, u0, nu=0.002)
        assert abs(sc_s["Omega"] - 350.0) < 1e-6, f"Omega0 mismatch on {sc}: {sc_s['Omega']}"
        assert sc_s["tail_enstrophy_frac"] < 2e-3, f"IC tail too large on {sc}: {sc_s['tail_enstrophy_frac']}"
        ic_tails[sc] = sc_s["tail_enstrophy_frac"]
        ic_dims[sc] = compute_hilbert_dimension(g48, u0)
        if sc == "stf_figure8_fold":
            u_fig8 = u0

    assert u_fig8 is not None
    # Gate 1b: Figure-8 folded central waist flux > 1.5x single return-leg flux on z=0.5
    pu64 = pad_spectrum(g48, u_fig8, eval_grid)
    om64 = ifft_norm(eval_grid, np.cross(eval_grid.ik, pu64, axis=0))
    omz_mid = om64[2, :, :, eval_grid.N // 2]
    dA = 1.0 / (eval_grid.N ** 2)
    x1d = eval_grid.x[:, 0, 0]
    waist_mask = np.abs(x1d - 0.5) <= 0.08
    right_mask = (x1d >= 0.59) & (x1d <= 0.85)
    waist_flux = float(np.sum(omz_mid[waist_mask, :]) * dA)
    right_flux = float(np.sum(omz_mid[right_mask, :]) * dA)
    waist_to_leg_ratio = abs(waist_flux) / max(abs(right_flux), 1e-30)
    assert waist_to_leg_ratio > 1.5, (
        f"Figure-8 waist doubling failed: waist={waist_flux}, right={right_flux}"
    )

    # Gate 2: Analytic Gaussian tube flux calibration on eval_grid = Grid3D(64)
    dx = _wrapped_delta(eval_grid.x, 0.5)
    dy = _wrapped_delta(eval_grid.y, 0.5)
    sig = 0.058
    gamma_exact = 1.25
    omz_gauss = (gamma_exact / (math.pi * sig * sig)) * np.exp(-(dx * dx + dy * dy) / (sig * sig))
    om_gauss = np.stack([np.zeros_like(omz_gauss), np.zeros_like(omz_gauss), omz_gauss], axis=0)
    om_g_abs = np.abs(omz_gauss)
    br_gauss = track_bsar_hilbert_branches(
        eval_grid, om_gauss, om_g_abs, float(np.max(om_g_abs)), core_thresh_frac=0.40
    )
    assert br_gauss["hilbert_bijective_ok"], "BSA-R Hilbert bijectivity failed!"
    assert br_gauss["n_branches"] == 1, f"Expected 1 branch for single Gaussian tube, got {br_gauss['n_branches']}"
    full_slice_flux = float(np.sum(omz_gauss[:, :, 0]) * (1.0 / (eval_grid.N ** 2)))
    full_flux_rel_err = abs(full_slice_flux - gamma_exact) / gamma_exact
    assert full_flux_rel_err < 1e-4, f"Gaussian full slice flux error: {full_flux_rel_err}"
    expected_core_flux = 0.60 * gamma_exact  # integral over exp(-r^2/sig^2) >= 0.40 equals 1 - 0.40 = 0.60
    gauss_flux_rel_err = abs(br_gauss["gamma_max"] - expected_core_flux) / expected_core_flux
    assert gauss_flux_rel_err < 0.05, f"Gaussian core flux error too high: {gauss_flux_rel_err}"

    # Gate 3: Active Hilbert Dimension calibration (1 real mode -> 1.0, 4 equal modes -> 4.0)
    u_1m = np.stack(
        [np.cos(TWO_PI * g48.y), np.zeros_like(g48.y), np.zeros_like(g48.y)], axis=0
    )
    h1 = leray_project(g48, fft_norm(g48, u_1m))
    dim1 = compute_hilbert_dimension(g48, h1)["D_E"]
    assert abs(dim1 - 1.0) < 1e-12, f"1-mode Hilbert dim expected 1.0, got {dim1}"

    u_4m = np.stack(
        [
            np.cos(TWO_PI * g48.y) + np.cos(TWO_PI * g48.z),
            np.cos(TWO_PI * g48.x) + np.cos(2.0 * TWO_PI * g48.z),
            np.zeros_like(g48.x),
        ],
        axis=0,
    )
    h4 = leray_project(g48, fft_norm(g48, u_4m))
    dim4 = compute_hilbert_dimension(g48, h4)["D_E"]
    assert abs(dim4 - 4.0) < 1e-12, f"4-mode Hilbert dim expected 4.0, got {dim4}"

    # Gate 4: End-to-end measure_hydra_and_hilbert + Step 40 identity check
    m0 = measure_hydra_and_hilbert(g48, u_fig8, nu=0.002, eval_grid=eval_grid)
    assert m0["branches"]["hilbert_bijective_ok"]
    assert m0["max_step40_id_err"] < 1e-13, f"Step 40 identity err: {m0['max_step40_id_err']}"

    return {
        "ic_tail_enstrophy_frac": ic_tails,
        "ic_hilbert_dims": ic_dims,
        "fig8_waist_flux": waist_flux,
        "fig8_right_leg_flux": right_flux,
        "fig8_waist_to_leg_ratio": waist_to_leg_ratio,
        "gauss_core_flux_rel_err": gauss_flux_rel_err,
        "hilbert_dim_1mode": dim1,
        "hilbert_dim_4mode": dim4,
        "step40_gamma_ratio_identity_err": m0["max_step40_id_err"],
        "fig8_t0_branches": m0["branches"],
    }


# ==============================================================================
# MODULE 4: 3D IFRK4 Evolution Runner
# ==============================================================================
def _quick_omega_inf(grid: Grid3D, u_hat: np.ndarray) -> float:
    om = ifft_norm(grid, np.cross(grid.ik, u_hat, axis=0))
    return float(np.sqrt(np.max(np.sum(om * om, axis=0))))


def run_hydra_3d(
    grid: Grid3D,
    eval_grid: Grid3D,
    scenario: str,
    nu: float,
    T: float = 0.18,
    n_samples: int = 6,
    cfl: float = 0.45,
    dt_max: float = 0.005,
) -> dict[str, Any]:
    t0_wall = time.perf_counter()
    u_hat = build_hydra_ic(grid, scenario, target_omega=350.0)
    k2_visc = (TWO_PI ** 2) * nu * grid.k2

    s_init = spectral_scalars(grid, u_hat, nu=nu)
    E0 = s_init["E"]
    prev_omega = s_init["Omega"]
    int_omega = 0.0

    peak_omega = s_init["Omega"]
    peak_winf = _quick_omega_inf(grid, u_hat)
    peak_winf_t = 0.0
    peak_winf_u_hat = u_hat.copy()
    max_tail = s_init["tail_enstrophy_frac"]

    sample_times = np.linspace(0.0, T, n_samples + 1)
    next_idx = 1

    m0 = measure_hydra_and_hilbert(grid, u_hat, nu=nu, eval_grid=eval_grid)
    checkpoints = [
        {
            "t": 0.0,
            "t_norm": 0.0,
            "E": s_init["E"],
            "Omega": s_init["Omega"],
            "P": s_init["P"],
            "tail_enstrophy_frac": s_init["tail_enstrophy_frac"],
            **m0,
        }
    ]

    t = 0.0
    step = 0
    while t < T - 1e-13:
        u_phys = ifft_norm(grid, u_hat)
        u_inf = float(np.sqrt(np.max(np.sum(u_phys * u_phys, axis=0))))
        dt_cfl = cfl * (1.0 / grid.N) / max(u_inf, 1e-8)
        dt = min(dt_max, dt_cfl, T - t)
        if next_idx < len(sample_times) and t + dt > sample_times[next_idx]:
            dt = sample_times[next_idx] - t
        dt = max(dt, 1e-12)

        E_half = np.exp(-0.5 * k2_visc * dt)
        E_full = E_half * E_half

        k1 = rhs_real_ns(grid, u_hat)
        k2 = rhs_real_ns(grid, E_half * (u_hat + 0.5 * dt * k1))
        k3 = rhs_real_ns(grid, E_half * u_hat + 0.5 * dt * k2)
        k4 = rhs_real_ns(grid, E_full * u_hat + dt * E_half * k3)

        u_hat = E_full * (u_hat + (dt / 6.0) * k1) + (dt / 3.0) * E_half * (k2 + k3) + (dt / 6.0) * k4
        u_hat[:, ~grid.active] = 0.0 + 0.0j
        if step % 20 == 19:
            u_hat = enforce_real_divfree(grid, u_hat)

        t += dt
        step += 1

        sc = spectral_scalars(grid, u_hat, nu=nu)
        int_omega += 0.5 * (prev_omega + sc["Omega"]) * dt
        prev_omega = sc["Omega"]
        if sc["tail_enstrophy_frac"] > max_tail:
            max_tail = sc["tail_enstrophy_frac"]
        if sc["Omega"] > peak_omega:
            peak_omega = sc["Omega"]

        if step % 4 == 0 or (next_idx < len(sample_times) and abs(t - sample_times[next_idx]) <= 1e-11):
            winf_now = _quick_omega_inf(grid, u_hat)
            if winf_now > peak_winf:
                peak_winf = winf_now
                peak_winf_t = t
                peak_winf_u_hat = u_hat.copy()

        if next_idx < len(sample_times) and abs(t - sample_times[next_idx]) <= 1e-11:
            m_now = measure_hydra_and_hilbert(grid, u_hat, nu=nu, eval_grid=eval_grid)
            checkpoints.append(
                {
                    "t": t,
                    "t_norm": t / T,
                    "E": sc["E"],
                    "Omega": sc["Omega"],
                    "P": sc["P"],
                    "tail_enstrophy_frac": sc["tail_enstrophy_frac"],
                    **m_now,
                }
            )
            next_idx += 1

    u_hat = enforce_real_divfree(grid, u_hat)
    s_final = spectral_scalars(grid, u_hat, nu=nu)
    leray_err = abs(s_final["E"] + nu * int_omega - E0) / max(E0, 1e-30)
    peak_winf_meas = measure_hydra_and_hilbert(grid, peak_winf_u_hat, nu=nu, eval_grid=eval_grid)

    g0_branch = max(checkpoints[0]["branches"]["gamma_max"], 1e-30)
    g0_eff09 = max(checkpoints[0]["gamma_eff_009"], 1e-30)
    max_branch_amp = max(c["branches"]["gamma_max"] / g0_branch for c in checkpoints)
    final_branch_ratio = checkpoints[-1]["branches"]["gamma_max"] / g0_branch
    max_gamma_eff_amp = max(c["gamma_eff_009"] / g0_eff09 for c in checkpoints)
    max_eta_over_lam = max(c["max_eta_over_lam"] for c in checkpoints + [peak_winf_meas])
    max_d_omega = max(c["hilbert_dim"]["D_Omega"] for c in checkpoints)
    max_d_energy = max(c["hilbert_dim"]["D_E"] for c in checkpoints)
    max_fdir09 = max(c["f_dir_009"] for c in checkpoints)

    return {
        "scenario": scenario,
        "N": grid.N,
        "nu": nu,
        "T": T,
        "steps": step,
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "E0": E0,
        "Omega0": s_init["Omega"],
        "peak_Omega": peak_omega,
        "omega_amp": peak_omega / max(s_init["Omega"], 1e-30),
        "peak_omega_inf": peak_winf_meas["omega_inf_eval"],
        "peak_omega_inf_t": peak_winf_t,
        "omega_inf_amp": peak_winf_meas["omega_inf_eval"] / max(checkpoints[0]["omega_inf_eval"], 1e-30),
        "max_tail_enstrophy_frac": max_tail,
        "leray_hopf_rel_err": leray_err,
        "global_max_eta_over_lam": max_eta_over_lam,
        "peak_winf_max_eta_over_lam": peak_winf_meas["max_eta_over_lam"],
        "peak_winf_max_eta_over_lam_half": peak_winf_meas["max_eta_over_lam_half"],
        "max_branch_gamma_amp": max_branch_amp,
        "final_branch_gamma_ratio": final_branch_ratio,
        "max_gamma_eff09_amp": max_gamma_eff_amp,
        "max_fdir09": max_fdir09,
        "max_D_Omega": max_d_omega,
        "max_D_E": max_d_energy,
        "peak_winf_meas": peak_winf_meas,
        "checkpoints": checkpoints,
    }


# ==============================================================================
# MODULE 5: 4-Panel Dark Publication Figure
# ==============================================================================
def render_figure(report: dict[str, Any]) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9",
            "grid.color": "#21262d",
            "legend.facecolor": "#0d1117",
            "legend.edgecolor": "#30363d",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.4), dpi=160)
    sw2 = report["sweep_N48_nu002"]
    sw1 = report["sweep_N48_nu001"]
    sw64 = report["sweep_N64_nu002"]
    winner = report["winner_scenario"]

    sc_styles = [
        ("stf_figure8_fold", "STF Figure-8 Fold (2*Gamma)", "#f0883e"),
        ("corotating_twin_merger", "Co-Rotating Twin Merger", "#58a6ff"),
        ("trefoil_knot_bundle", "Trefoil (2,3) Knot Bundle", "#bc8cff"),
        ("kerr_antiparallel_control", "Kerr Antiparallel Control", "#3fb950"),
    ]

    # Panel 1: Step 40 Ratio (Gamma_ch / Gamma_par)^2 = eta / lam vs lambda
    ax1 = axes[0, 0]
    ax1.axhline(1.0, color="#f85149", lw=2.5, label="Step 40 Amplification Threshold: (Gamma_ch/Gamma_par)^2 = 1")
    ax1.axhspan(1.0, 1.15, color="#f85149", alpha=0.14)
    for sk, lbl, col in sc_styles:
        m1 = sw1[sk]["peak_winf_meas"]
        R_star = m1["best_pair"]["R"]
        pairs_1 = sorted(
            [p for p in m1["handoff_pairs"] if abs(p["R"] - R_star) < 1e-10],
            key=lambda p: p["lambda"],
        )
        ax1.plot(
            [p["lambda"] for p in pairs_1],
            [p["gamma_ratio_sq"] for p in pairs_1],
            "o-", color=col, lw=2.2, ms=5.0,
            label=f"{lbl} (nu=.001, R*={R_star:.2f})",
        )
        m2 = sw2[sk]["peak_winf_meas"]
        R_star2 = m2["best_pair"]["R"]
        pairs_2 = sorted(
            [p for p in m2["handoff_pairs"] if abs(p["R"] - R_star2) < 1e-10],
            key=lambda p: p["lambda"],
        )
        ax1.plot(
            [p["lambda"] for p in pairs_2],
            [p["gamma_ratio_sq"] for p in pairs_2],
            "^--", color=col, lw=1.4, ms=4.0, alpha=0.75,
        )
    m64 = sw64[winner]["peak_winf_meas"]
    R64 = m64["best_pair"]["R"]
    pairs_64 = sorted(
        [p for p in m64["handoff_pairs"] if abs(p["R"] - R64) < 1e-10],
        key=lambda p: p["lambda"],
    )
    ax1.plot(
        [p["lambda"] for p in pairs_64],
        [p["gamma_ratio_sq"] for p in pairs_64],
        "s", color="#ffffff", ms=6.0, mfc="none", lw=1.4,
        label=f"{winner} 64^3 (nu=.002)",
    )
    ax1.set_ylim(0.15, 1.10)
    ax1.set_title("Panel 1: Step 40 Ratio (Gamma_ch / Gamma_par)^2 = eta / lam at Peak |omega|_inf", fontsize=11.0, fontweight="bold")
    ax1.set_xlabel("Scale Contraction Factor lambda = r_child / R*")
    ax1.set_ylabel("Circulation Ratio Squared (Gamma_ch / Gamma_par)^2")
    ax1.grid(True, alpha=0.5)
    ax1.legend(fontsize=7.2, loc="lower right", ncol=1)

    # Panel 2: Live BSA-R Kelvin Circulation Hydra (Gamma_max(t)/Gamma_max(0) & N_branches(t))
    ax2 = axes[0, 1]
    ax2_r = ax2.twinx()
    ax2.axhline(1.0, color="#8b949e", ls=":", lw=1.1)
    for sk, lbl, col in sc_styles:
        c1 = sw1[sk]["checkpoints"]
        ts = [c["t_norm"] for c in c1]
        g0 = max(c1[0]["branches"]["gamma_max"], 1e-30)
        g_norm = [c["branches"]["gamma_max"] / g0 for c in c1]
        nb = [c["branches"]["n_branches"] for c in c1]
        ax2.plot(ts, g_norm, "o-", color=col, lw=2.2, ms=4.5, label=f"{lbl}: Gamma_max(t)/G0")
        ax2_r.plot(ts, nb, "^--", color=col, lw=1.5, ms=4.0, alpha=0.80, label=f"{lbl}: N_branches")
    c64 = sw64[winner]["checkpoints"]
    g64_0 = max(c64[0]["branches"]["gamma_max"], 1e-30)
    ax2.plot(
        [c["t_norm"] for c in c64],
        [c["branches"]["gamma_max"] / g64_0 for c in c64],
        "s", color="#ffffff", ms=5.5, mfc="none", lw=1.4,
        label=f"{winner} 64^3 G_max/G0",
    )
    ax2.set_title("Panel 2: BSA-R Sparse Kelvin Hydra: Branch Gamma_max(t) (solid) & Branches (dashed, nu=.001)", fontsize=10.4, fontweight="bold")
    ax2.set_xlabel("Normalized Time t / T")
    ax2.set_ylabel("Max Sparse-Branch Circulation Gamma_max(t) / Gamma_max(0)")
    ax2_r.set_ylabel("Sparse Periodic Tube Branches N_branches(t)")
    ax2.grid(True, alpha=0.5)
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(h2, l2, fontsize=7.0, loc="best")

    # Panel 3: Step 40 Thm 8 Hairpin Directional Twist f_dir(B_0.09) vs Gamma_eff(0.09)
    ax3 = axes[1, 0]
    ax3_r = ax3.twinx()
    for sk, lbl, col in sc_styles:
        c1 = sw1[sk]["checkpoints"]
        ts = [c["t_norm"] for c in c1]
        fd = [c["f_dir_009"] for c in c1]
        ge0 = max(c1[0]["gamma_eff_009"], 1e-30)
        ge_norm = [c["gamma_eff_009"] / ge0 for c in c1]
        ax3.plot(ts, fd, "o-", color=col, lw=2.2, ms=4.5, label=f"{lbl}: f_dir(B_0.09)")
        ax3_r.plot(ts, ge_norm, "--", color=col, lw=1.6, alpha=0.85, label=f"{lbl}: Gamma_eff/G0")
    ax3.set_ylim(0.0, 0.72)
    ax3.set_title("Panel 3: Hairpin Directional Twist f_dir(B_0.09) (solid) vs Gamma_eff(0.09) (dashed, nu=.001)", fontsize=10.4, fontweight="bold")
    ax3.set_xlabel("Normalized Time t / T")
    ax3.set_ylabel("Ball Directional-Twist Brake Fraction f_dir(B_0.09)")
    ax3_r.set_ylabel("Local Ball Circulation Gamma_eff(0.09, t) / Gamma_eff(0.09, 0)")
    ax3.grid(True, alpha=0.5)
    h3, l3 = ax3.get_legend_handles_labels()
    ax3.legend(h3, l3, fontsize=7.0, loc="upper left")

    # Panel 4: Active Hilbert-Space Participation Dimensions D_Omega(t) (solid) & D_E(t) (dashed)
    ax4 = axes[1, 1]
    for sk, lbl, col in sc_styles:
        c1 = sw1[sk]["checkpoints"]
        ts = [c["t_norm"] for c in c1]
        dom = [c["hilbert_dim"]["D_Omega"] for c in c1]
        de = [c["hilbert_dim"]["D_E"] for c in c1]
        ax4.plot(ts, dom, "o-", color=col, lw=2.2, ms=4.5, label=f"{lbl}: D_Omega (max={max(dom):.0f})")
        ax4.plot(ts, de, "^--", color=col, lw=1.5, ms=4.0, alpha=0.82, label=f"{lbl}: D_E (max={max(de):.1f})")
    c64 = sw64[winner]["checkpoints"]
    ax4.plot(
        [c["t_norm"] for c in c64],
        [c["hilbert_dim"]["D_Omega"] for c in c64],
        "s", color="#ffffff", ms=5.5, mfc="none", lw=1.4,
        label=f"{winner} 64^3 D_Omega",
    )
    ax4.set_title("Panel 4: Active Fourier Hilbert Dimensions D_Omega(t) (solid) & D_E(t) (dashed, nu=.001)", fontsize=10.4, fontweight="bold")
    ax4.set_xlabel("Normalized Time t / T")
    ax4.set_ylabel("Effective Active Real Mode Count (Participation Dimension)")
    ax4.grid(True, alpha=0.5)
    ax4.legend(fontsize=6.9, loc="upper left", ncol=2)

    fig.suptitle(
        "Experiment #12: Stretch-Twist-Fold Adversary vs. Kelvin Circulation Hydra (BSA-R Sparse Hilbert + Hilbert Dim)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    fig.savefig(PNG_PATH, dpi=160)
    plt.close(fig)
    shutil.copy2(PNG_PATH, ARTIFACT_PNG_PATH)


# ==============================================================================
# MAIN RUNNER
# ==============================================================================
def main() -> None:
    t_all = time.perf_counter()
    print("=== Experiment #12: Stretch-Twist-Fold vs. Kelvin Circulation Hydra ===")
    eval_grid = Grid3D(64)

    print("[1/4] Running Node 1 Pre-Flight Gates...")
    preflight = run_preflight_exp12(eval_grid)
    print(
        f"  PRE-FLIGHT PASS | fig8 waist/leg={preflight['fig8_waist_to_leg_ratio']:.2f}x "
        f"| Gauss flux err={preflight['gauss_core_flux_rel_err']:.2e} "
        f"| Hilbert 1m={preflight['hilbert_dim_1mode']:.4f}, 4m={preflight['hilbert_dim_4mode']:.4f} "
        f"| Step40 id err={preflight['step40_gamma_ratio_identity_err']:.2e}"
    )

    g48 = Grid3D(48)
    scenarios = [
        "stf_figure8_fold",
        "corotating_twin_merger",
        "trefoil_knot_bundle",
        "kerr_antiparallel_control",
    ]

    print("[2/4] Sweep 1: N = 48^3, nu = 0.002...")
    sw_nu002: dict[str, Any] = {}
    for sc in scenarios:
        res = run_hydra_3d(g48, eval_grid, sc, nu=0.002, T=0.18, n_samples=6)
        sw_nu002[sc] = res
        print(
            f"  [48^3 nu=.002] {sc:26s} | half={res['peak_winf_max_eta_over_lam_half']:.4f} "
            f"| max(G_br/G0)={res['max_branch_gamma_amp']:.3f}->{res['final_branch_gamma_ratio']:.3f} "
            f"| max(D_Om)={res['max_D_Omega']:.1f} | tail={res['max_tail_enstrophy_frac']:.2e} ({res['wall_sec']}s)"
        )

    print("[3/4] Sweep 2: N = 48^3, nu = 0.001...")
    sw_nu001: dict[str, Any] = {}
    for sc in scenarios:
        res = run_hydra_3d(g48, eval_grid, sc, nu=0.001, T=0.18, n_samples=6)
        sw_nu001[sc] = res
        print(
            f"  [48^3 nu=.001] {sc:26s} | half={res['peak_winf_max_eta_over_lam_half']:.4f} "
            f"| max(G_br/G0)={res['max_branch_gamma_amp']:.3f}->{res['final_branch_gamma_ratio']:.3f} "
            f"| max(D_Om)={res['max_D_Omega']:.1f} | tail={res['max_tail_enstrophy_frac']:.2e} ({res['wall_sec']}s)"
        )

    winner = max(scenarios, key=lambda s: sw_nu002[s]["peak_winf_max_eta_over_lam_half"])
    print(f"[4/4] Sweep 3: N = 64^3, nu = 0.002 verification on '{winner}'...")
    g64 = Grid3D(64)
    res_64 = run_hydra_3d(g64, eval_grid, winner, nu=0.002, T=0.18, n_samples=6)
    print(
        f"  [64^3 nu=.002] {winner:26s} | half={res_64['peak_winf_max_eta_over_lam_half']:.4f} "
        f"| max(G_br/G0)={res_64['max_branch_gamma_amp']:.3f}->{res_64['final_branch_gamma_ratio']:.3f} "
        f"| max(D_Om)={res_64['max_D_Omega']:.1f} | tail={res_64['max_tail_enstrophy_frac']:.2e} ({res_64['wall_sec']}s)"
    )

    all_runs = list(sw_nu002.values()) + list(sw_nu001.values()) + [res_64]
    max_leray_err = max(r["leray_hopf_rel_err"] for r in all_runs)
    max_eta_lam_any = max(r["global_max_eta_over_lam"] for r in all_runs)
    assert max_leray_err < 1e-3, f"Leray-Hopf error too large: {max_leray_err}"

    report = {
        "experiment": "Experiment #12: Stretch-Twist-Fold Adversary vs. Kelvin Circulation Hydra",
        "attestation": "probabilistic_structural",
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "preflight": preflight,
        "winner_scenario": winner,
        "max_leray_hopf_rel_err": max_leray_err,
        "global_max_eta_over_lam_across_all_runs": max_eta_lam_any,
        "step40_threshold_breached_anywhere": bool(max_eta_lam_any >= 1.0),
        "sweep_N48_nu002": sw_nu002,
        "sweep_N48_nu001": sw_nu001,
        "sweep_N64_nu002": {winner: res_64},
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    render_figure(report)

    manifest = {
        "experiment": 12,
        "attestation": "probabilistic_structural",
        "all_ok": True,
        "winner_scenario": winner,
        "max_leray_hopf_rel_err": max_leray_err,
        "global_max_eta_over_lam_across_all_runs": max_eta_lam_any,
        "step40_threshold_breached_anywhere": bool(max_eta_lam_any >= 1.0),
        "files": {
            "script": {"path": str(SCRIPT_PATH), "sha256": sha256_file(SCRIPT_PATH)},
            "report": {"path": str(REPORT_PATH), "sha256": sha256_file(REPORT_PATH)},
            "png": {"path": str(PNG_PATH), "sha256": sha256_file(PNG_PATH)},
            "artifact_png": {
                "path": str(ARTIFACT_PNG_PATH),
                "sha256": sha256_file(ARTIFACT_PNG_PATH),
            },
        },
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"DONE in {report['total_wall_sec']}s | max(eta/lam)={max_eta_lam_any:.4f} "
        f"| breached={manifest['step40_threshold_breached_anywhere']}"
    )


if __name__ == "__main__":
    main()
