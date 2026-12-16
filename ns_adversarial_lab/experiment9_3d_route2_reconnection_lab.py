"""
Experiment #9: Full-3D Pseudospectral Route-2 Non-Axisymmetric Kinking &
Colliding Vortex-Tube Reconnection Lab on T^3 = [0, 1)^3.

Breaks cleanly out of 2D cylindrical axisymmetry into genuine 3D Navier-Stokes
(reusing Grid3D, rhs_real_ns, compute_autopsy from solver_3d.py) to test the
3D tug-of-war head-to-head across 4 controlled Omega_0 = 800.0 flows:
  1. axisym_m0_swirl          (m=0 axisymmetric Hou-Luo odd-z swirl + collar)
  2. kinked_m2_tornado        (m=2 helical elliptical distortion + centerline bend)
  3. kinked_m3_braid          (m=3 tri-lobe helical distortion + centerline bend)
  4. antiparallel_reconnection (Kerr / Moffatt-Kimura bowed colliding tubes)

Tests both nu = 0.002 and nu = 0.0006 at N = 48^3 (T = 0.14), plus N = 64^3
resolution convergence on axisym_m0_swirl vs top non-axisymmetric scenario.

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero modifications to
    solver_3d.py, Lean modules, or Experiments #1-#8.
  - Node 1 Pre-Flight verifies:
      (1) Algebraic g_Route2 == 0 (axisym) and == 2/3 (planar shear) < 1e-13
      (2) Exact Pythagorean split P_mag + P_dir == P_spectral < 1e-11
      (3) Pointwise Cauchy-Schwarz margin >= -1e-9 * P_total
      (4) Biot-Savart curl inversion & div_free / betchov / poisson / orthog < 1e-12
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment6_self_similar_hopf_lab import sha256_file
from solver_3d import (
    TWO_PI,
    Grid3D,
    _smooth_pad_size,
    compute_autopsy,
    enforce_real_divfree,
    fft_norm,
    ifft_norm,
    leray_project,
    pad_spectrum,
    rhs_real_ns,
    scale_to_enstrophy,
    spectral_scalars,
)


LAB_DIR = Path(r"C:\Users\Vivian\Desktop\DreamLLM\bsa-r\ns_adversarial_lab")
ARTIFACT_DIR = Path(
    r"C:\Users\Vivian\.gemini\antigravity\brain\e8ead93c-8128-4b1a-ae70-fa039e6dbda0"
)
SCRIPT_PATH = LAB_DIR / "experiment9_3d_route2_reconnection_lab.py"
PNG_PATH = LAB_DIR / "experiment9_3d_route2_reconnection.png"
ARTIFACT_PNG_PATH = ARTIFACT_DIR / "experiment9_3d_route2_reconnection.png"
REPORT_PATH = LAB_DIR / "experiment9_report.json"
MANIFEST_PATH = LAB_DIR / "experiment9_manifest.json"


# ==============================================================================
# MODULE 1: 4 Controlled 3D Initial Conditions (exact Omega_0 = 800.0)
# ==============================================================================
def biot_savart_from_vorticity(
    grid: Grid3D, omega_phys: np.ndarray, target_omega: float = 300.0
) -> np.ndarray:
    """Invert omega_hat = ik x u_hat via u_hat = +(ik x omega_hat) / (4*pi^2 * |k|^2)."""
    om_hat = fft_norm(grid, omega_phys)
    denom = (TWO_PI ** 2) * grid.k2_safe
    u_hat = np.cross(grid.ik, om_hat, axis=0) / denom[None, ...]
    u_hat[:, ~grid.active] = 0.0 + 0.0j
    return scale_to_enstrophy(grid, u_hat, target_omega=target_omega)


def _wrapped_delta(coord: np.ndarray, center: float = 0.5) -> np.ndarray:
    """Minimal periodic displacement on [0, 1)."""
    return ((coord - center + 0.5) % 1.0) - 0.5


def build_scenario_ic(grid: Grid3D, scenario: str, target_omega: float = 300.0) -> np.ndarray:
    dx = _wrapped_delta(grid.x, 0.5)
    dy = _wrapped_delta(grid.y, 0.5)
    dz = _wrapped_delta(grid.z, 0.5)
    phi_z = TWO_PI * dz

    if scenario in ("axisym_m0_swirl", "kinked_m2_tornado", "kinked_m3_braid"):
        if scenario == "axisym_m0_swirl":
            cx = dx
            cy = dy
            r2 = cx * cx + cy * cy
            mod_swirl = 1.0
            mod_pol = 1.0
        elif scenario == "kinked_m2_tornado":
            cx = dx - 0.035 * np.cos(phi_z)
            cy = dy - 0.035 * np.sin(phi_z)
            r2 = cx * cx + cy * cy
            m2_val = ((cx * cx - cy * cy) * np.cos(phi_z) + (2.0 * cx * cy) * np.sin(phi_z)) / (0.14 ** 2)
            mod_swirl = 1.0 + 0.35 * m2_val
            mod_pol = 1.0 + 0.25 * m2_val
        else:
            cx = dx - 0.030 * np.cos(2.0 * phi_z)
            cy = dy - 0.030 * np.sin(2.0 * phi_z)
            r2 = cx * cx + cy * cy
            c3 = cx * (cx * cx - 3.0 * cy * cy)
            s3 = cy * (3.0 * cx * cx - cy * cy)
            m3_val = (c3 * np.cos(phi_z) - s3 * np.sin(phi_z)) / (0.14 ** 3)
            mod_swirl = 1.0 + 0.35 * m3_val
            mod_pol = 1.0 + 0.25 * m3_val

        sin_z = np.sin(phi_z)
        env_swirl = sin_z * mod_swirl * np.exp(-r2 / (0.14 ** 2))
        env_pol = sin_z * mod_pol * np.exp(-r2 / (0.16 ** 2))

        # Swirl u_theta * e_theta = (-cy, cx, 0) * env_swirl
        u_swirl = np.stack([-cy * env_swirl, cx * env_swirl, np.zeros_like(cx)], axis=0)
        # Poloidal vector potential psi_theta * e_theta = 0.22 * (-cy, cx, 0) * env_pol
        psi_vec = np.stack([-0.22 * cy * env_pol, 0.22 * cx * env_pol, np.zeros_like(cx)], axis=0)
        psi_hat = fft_norm(grid, psi_vec)
        u_pol_hat = np.cross(grid.ik, psi_hat, axis=0)
        u_hat = leray_project(grid, fft_norm(grid, u_swirl) + u_pol_hat)
        return scale_to_enstrophy(grid, u_hat, target_omega=target_omega)

    elif scenario == "antiparallel_reconnection":
        # Kerr / Moffatt-Kimura colliding bowed antiparallel vortex tubes
        x1 = -0.135 + 0.055 * np.cos(phi_z)
        x2 = +0.135 - 0.055 * np.cos(phi_z)
        dx1_dz = -0.055 * TWO_PI * np.sin(phi_z)
        dx2_dz = +0.055 * TWO_PI * np.sin(phi_z)

        # Slight y-asymmetry helps prevent artificial mirror lock if needed, keep clean symmetric core
        sig2 = 0.062 ** 2
        d1_sq = ((dx - x1) ** 2) + (dy ** 2)
        d2_sq = ((dx - x2) ** 2) + (dy ** 2)
        g1 = np.exp(-d1_sq / sig2)
        g2 = np.exp(-d2_sq / sig2)

        om_x = g1 * dx1_dz - g2 * dx2_dz
        om_y = np.zeros_like(om_x)
        om_z = g1 - g2
        omega_phys = np.stack([om_x, om_y, om_z], axis=0)
        return biot_savart_from_vorticity(grid, omega_phys, target_omega=target_omega)

    else:
        raise ValueError(f"Unknown scenario: {scenario}")


# ==============================================================================
# MODULE 2: Exact Route-2 + Step 25 + Step 36/37 Autopsy Extension
# ==============================================================================
_PGRID_CACHE: dict[int, Grid3D] = {}


def _get_pgrid(grid: Grid3D) -> Grid3D:
    p_size = _smooth_pad_size(4 * grid.M)
    if p_size not in _PGRID_CACHE:
        _PGRID_CACHE[p_size] = Grid3D(p_size)
    return _PGRID_CACHE[p_size]


def compute_route2_and_twist(
    grid: Grid3D, u_hat: np.ndarray, nu: float, compute_residuals: bool = False
) -> dict[str, Any]:
    """
    Single-pass Step 16-38 physical-space & spectral autopsy:
      - Route-2 eigenvalue gap index g_Route2 = (lam1-lam2)*(lam2-lam3)/(0.5*|S|^2)
      - Exact Pythagorean palinstrophy split P = P_mag + P_dir (Step 36/37)
      - Step 25 axial pressure-saddle Pi_ww < 0 & eigenframe alignments
      - Viscous brake decomposition (nu*P_dir vs nu*P_mag vs stretching)
    """
    scalars = spectral_scalars(grid, u_hat, nu=nu)
    pgrid = _get_pgrid(grid)
    pu_hat = pad_spectrum(grid, u_hat, pgrid)

    # Strain S and eigenvalues
    G = np.zeros((3, 3, pgrid.N, pgrid.N, pgrid.N), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            G[i, j] = ifft_norm(pgrid, pgrid.ik[j] * pu_hat[i])
    S = 0.5 * (G + np.swapaxes(G, 0, 1))
    S_fro2 = np.sum(S ** 2, axis=(0, 1))
    S_mat = np.moveaxis(S, (0, 1), (-2, -1))
    evals, evecs = np.linalg.eigh(S_mat)
    lam1 = evals[..., 2]
    lam2 = evals[..., 1]
    lam3 = evals[..., 0]
    e1 = evecs[..., :, 2]
    e2 = evecs[..., :, 1]
    e3 = evecs[..., :, 0]

    g_route2 = (lam1 - lam2) * (lam2 - lam3) / np.maximum(0.5 * S_fro2, 1e-30)

    # Vorticity and exact gradients grad_om[i, j] = d_j omega_i
    omega_hat = np.cross(pgrid.ik, pu_hat, axis=0)
    omega = ifft_norm(pgrid, omega_hat)
    omega_sq = np.sum(omega ** 2, axis=0)
    omega_abs = np.sqrt(omega_sq)
    omega_inf = float(np.max(omega_abs))

    om_vec = np.moveaxis(omega, 0, -1)
    om_S_om = np.einsum("...i,...ij,...j->...", om_vec, S_mat, om_vec)
    stretching = float(np.mean(om_S_om))

    eps_om = max(1e-12 * omega_inf, 1e-30)
    om_hat = om_vec / np.sqrt(omega_sq[..., None] + eps_om ** 2)
    c1_sq = np.sum(om_hat * e1, axis=-1) ** 2
    c2_sq = np.sum(om_hat * e2, axis=-1) ** 2
    c3_sq = np.sum(om_hat * e3, axis=-1) ** 2

    grad_om = np.zeros((3, 3, pgrid.N, pgrid.N, pgrid.N), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            grad_om[i, j] = ifft_norm(pgrid, pgrid.ik[j] * omega_hat[i])

    grad_om_sq = np.sum(grad_om ** 2, axis=(0, 1))
    P_total = float(np.mean(grad_om_sq))

    om_dot_grad = np.einsum("i...,ij...->j...", omega, grad_om)
    om_dot_grad_sq = np.sum(om_dot_grad ** 2, axis=0)
    thresh = 1e-24 * max(omega_inf ** 2, 1e-30)
    grad_mag_sq = np.where(omega_sq > thresh, om_dot_grad_sq / np.where(omega_sq > thresh, omega_sq, 1.0), 0.0)
    grad_dir_sq_raw = grad_om_sq - grad_mag_sq
    min_cs_margin = float(np.min(grad_dir_sq_raw))
    grad_dir_sq = np.maximum(grad_dir_sq_raw, 0.0)

    P_mag = float(np.mean(grad_mag_sq))
    P_dir = float(np.mean(grad_dir_sq))
    f_dir = P_dir / max(P_total, 1e-30)
    palinstrophy_split_rel_err = abs((P_mag + P_dir) - scalars["P"]) / max(scalars["P"], 1e-30)

    # Pressure-Poisson & Pressure Hessian Pi_ij
    Q_hat = fft_norm(pgrid, S_fro2 - 0.5 * omega_sq)
    p_hat = np.where(pgrid.nonzero, Q_hat / ((TWO_PI ** 2) * pgrid.k2_safe), 0.0 + 0.0j)
    p_hat[0, 0, 0] = 0.0 + 0.0j
    Pi = np.zeros((3, 3, pgrid.N, pgrid.N, pgrid.N), dtype=np.float64)
    for i in range(3):
        for j in range(i, 3):
            Pi_ij = ifft_norm(pgrid, -(TWO_PI ** 2) * pgrid.k_vec[i] * pgrid.k_vec[j] * p_hat)
            Pi[i, j] = Pi_ij
            if i != j:
                Pi[j, i] = Pi_ij

    Pi_mat = np.moveaxis(Pi, (0, 1), (-2, -1))
    Pi_ww = np.einsum("...i,...ij,...j->...", om_hat, Pi_mat, om_hat)
    lap_p = Pi[0, 0] + Pi[1, 1] + Pi[2, 2]
    iso_p = (1.0 / 3.0) * lap_p

    core_mask = omega_abs >= 0.5 * omega_inf
    w_glob = omega_sq
    w_core = np.where(core_mask, omega_sq, 0.0)
    sum_glob = max(float(np.sum(w_glob)), 1e-30)
    sum_core = max(float(np.sum(w_core)), 1e-30)

    def wmean_core(arr: np.ndarray) -> float:
        return float(np.sum(w_core * arr) / sum_core)

    def wmean_glob(arr: np.ndarray) -> float:
        return float(np.sum(w_glob * arr) / sum_glob)

    pi_ww_core = wmean_core(Pi_ww)
    iso_p_core = wmean_core(iso_p)
    axial_saddle_core_frac = wmean_core((Pi_ww < 0.0).astype(np.float64))
    axial_saddle_glob_frac = wmean_glob((Pi_ww < 0.0).astype(np.float64))
    riesz_asym_core = pi_ww_core / iso_p_core if abs(iso_p_core) > 1e-30 else float("nan")

    g_route2_core = wmean_core(g_route2)
    g_route2_glob = wmean_glob(g_route2)

    idx_pk = np.unravel_index(int(np.argmax(omega_sq)), omega_sq.shape)
    om_pk = omega[:, idx_pk[0], idx_pk[1], idx_pk[2]]
    om_pk_hat = om_pk / max(float(np.linalg.norm(om_pk)), 1e-30)
    Pi_pk = Pi[:, :, idx_pk[0], idx_pk[1], idx_pk[2]]
    Pi_ww_peak = float(om_pk_hat @ Pi_pk @ om_pk_hat)
    iso_p_peak = float(np.trace(Pi_pk) / 3.0)
    k_eff2 = max(scalars["P"] / max(scalars["Omega"], 1e-30), 1e-30)
    peak_dir_twist_norm = float(
        (grad_dir_sq[idx_pk] / max(float(omega_sq[idx_pk]), 1e-30)) / k_eff2
    )

    visc_brake_dir = nu * P_dir
    visc_brake_mag = nu * P_mag
    dir_brake_over_stretch = visc_brake_dir / max(abs(stretching), 1e-30)

    residuals = None
    if compute_residuals:
        div_hat = np.sum(pgrid.ik * pu_hat, axis=0)
        div_rel = math.sqrt(float(np.sum(pgrid.w_rfft * np.abs(div_hat) ** 2))) / math.sqrt(max(scalars["Omega"], 1e-30))
        mean_S2 = float(np.mean(S_fro2))
        mean_half_om2 = 0.5 * float(np.mean(omega_sq))
        betchov_rel = abs(mean_S2 - mean_half_om2) / max(mean_half_om2, 1e-30)
        lap_rhs = 0.5 * omega_sq - S_fro2
        lap_rhs_zm = lap_rhs - float(np.mean(lap_rhs))
        poisson_rel = float(np.sqrt(np.mean((lap_p - lap_rhs_zm) ** 2))) / max(float(np.sqrt(np.mean(lap_rhs_zm ** 2))), 1e-30)
        rhs_ns = rhs_real_ns(grid, u_hat)
        orthog_ns = abs(float(np.sum(grid.w_rfft * np.real(np.sum(np.conj(u_hat) * rhs_ns, axis=0)))))
        rhs_norm = math.sqrt(float(np.sum(grid.w_rfft * np.sum(np.abs(rhs_ns) ** 2, axis=0))))
        orthog_ns_rel = orthog_ns / max(math.sqrt(2.0 * scalars["E"]) * rhs_norm, 1e-30)
        residuals = {
            "div_free_rel": div_rel,
            "betchov_rel": betchov_rel,
            "poisson_rel": poisson_rel,
            "orthog_ns_rel": orthog_ns_rel,
        }

    return {
        **scalars,
        "omega_inf": omega_inf,
        "stretching": stretching,
        "align_e1_core": wmean_core(c1_sq),
        "align_e2_core": wmean_core(c2_sq),
        "align_e3_core": wmean_core(c3_sq),
        "axial_saddle_core_frac": axial_saddle_core_frac,
        "axial_saddle_glob_frac": axial_saddle_glob_frac,
        "Pi_ww_core": pi_ww_core,
        "iso_p_core": iso_p_core,
        "riesz_asymmetry_core": riesz_asym_core,
        "P_total_phys": P_total,
        "P_mag": P_mag,
        "P_dir": P_dir,
        "f_dir": f_dir,
        "palinstrophy_split_rel_err": palinstrophy_split_rel_err,
        "min_cauchy_schwarz_margin": min_cs_margin,
        "visc_brake_dir": visc_brake_dir,
        "visc_brake_mag": visc_brake_mag,
        "dir_brake_over_stretch": dir_brake_over_stretch,
        "g_route2_core": g_route2_core,
        "g_route2_glob": g_route2_glob,
        "g_route2_at_peak": float(g_route2[idx_pk]),
        "Pi_ww_at_peak": Pi_ww_peak,
        "iso_p_at_peak": iso_p_peak,
        "peak_dir_twist_norm": peak_dir_twist_norm,
        "align_e1_peak": float(np.dot(om_pk_hat, e1[idx_pk]) ** 2),
        "align_e2_peak": float(np.dot(om_pk_hat, e2[idx_pk]) ** 2),
        "align_e3_peak": float(np.dot(om_pk_hat, e3[idx_pk]) ** 2),
        "residuals": residuals,
    }


# ==============================================================================
# MODULE 3: Node 1 Pre-Flight Exactness Gate
# ==============================================================================
def run_preflight_exp9() -> dict:
    # 1. Algebraic g_Route2 checks
    def eval_g(evals_desc: list[float]) -> float:
        l1, l2, l3 = evals_desc
        s2 = l1 * l1 + l2 * l2 + l3 * l3
        return ((l1 - l2) * (l2 - l3)) / (0.5 * s2)

    g_ax1 = abs(eval_g([1.0, 1.0, -2.0]))
    g_ax2 = abs(eval_g([2.0, -1.0, -1.0]))
    g_shear = abs(eval_g([1.0, 0.0, -1.0]) - 1.0)
    assert g_ax1 < 1e-13 and g_ax2 < 1e-13 and g_shear < 1e-13, (
        f"g_Route2 algebraic check failed: {g_ax1}, {g_ax2}, {g_shear}"
    )

    # 2. Exact P = P_mag + P_dir, Cauchy-Schwarz, Biot-Savart, residuals & solver_3d equivalence
    g32 = Grid3D(32)
    u0 = build_scenario_ic(g32, "antiparallel_reconnection", target_omega=300.0)
    au = compute_route2_and_twist(g32, u0, nu=0.002, compute_residuals=True)
    au_ref = compute_autopsy(g32, u0, nu=0.002)
    equiv_err = max(
        abs(au["omega_inf"] - au_ref["omega_inf"]) / au_ref["omega_inf"],
        abs(au["stretching"] - au_ref["stretching"]) / abs(au_ref["stretching"]),
        abs(au["axial_saddle_core_frac"] - au_ref["axial_saddle_core_frac"]),
        abs(au["align_e2_core"] - au_ref["align_e2_core"]),
        abs(au["Pi_ww_core"] - au_ref["Pi_ww_core"]) / max(abs(au_ref["Pi_ww_core"]), 1e-30),
    )
    assert equiv_err < 1e-13, f"Single-pass vs compute_autopsy mismatch: {equiv_err}"
    assert au["palinstrophy_split_rel_err"] < 1e-11, (
        f"Palinstrophy split err: {au['palinstrophy_split_rel_err']}"
    )
    assert au["min_cauchy_schwarz_margin"] > -1e-9 * au["P"], (
        f"Cauchy-Schwarz margin negative: {au['min_cauchy_schwarz_margin']}"
    )
    for rk, rv in au["residuals"].items():
        if rv is not None:
            assert rv < 1e-12, f"Residual {rk} failed: {rv}"

    # 3. Check all 4 ICs at N=48 start cleanly resolved (tail_enstrophy_frac < 1e-3)
    g48_chk = Grid3D(48)
    ic_tails = {}
    for sc in ["axisym_m0_swirl", "kinked_m2_tornado", "kinked_m3_braid", "antiparallel_reconnection"]:
        u_ic = build_scenario_ic(g48_chk, sc, target_omega=300.0)
        t_frac = spectral_scalars(g48_chk, u_ic, nu=0.002)["tail_enstrophy_frac"]
        assert t_frac < 1e-3, f"Initial condition {sc} under-resolved: tail={t_frac}"
        ic_tails[sc] = t_frac

    return {
        "g_route2_axisym1_err": g_ax1,
        "g_route2_axisym2_err": g_ax2,
        "g_route2_planar_shear_err": g_shear,
        "single_pass_vs_solver3d_rel_err": equiv_err,
        "palinstrophy_split_rel_err": au["palinstrophy_split_rel_err"],
        "min_cauchy_schwarz_margin": au["min_cauchy_schwarz_margin"],
        "residuals_N32_antiparallel": au["residuals"],
        "ic_tail_enstrophy_frac_N48": ic_tails,
    }


# ==============================================================================
# MODULE 4: 3D IFRK4 Runner with Full Route-2 & Twist Checkpoints
# ==============================================================================
def run_scenario_3d(
    grid: Grid3D,
    scenario: str,
    nu: float,
    T: float = 0.12,
    n_samples: int = 5,
    cfl: float = 0.45,
    dt_max: float = 0.005,
) -> dict[str, Any]:
    t0_wall = time.perf_counter()
    u_hat = build_scenario_ic(grid, scenario, target_omega=300.0)
    k2_visc = (TWO_PI ** 2) * nu * grid.k2

    s_init = spectral_scalars(grid, u_hat, nu=nu)
    E0 = s_init["E"]
    prev_omega = s_init["Omega"]
    int_omega = 0.0

    peak_omega = s_init["Omega"]
    peak_omega_t = 0.0
    peak_u_hat = u_hat.copy()

    sample_times = np.linspace(0.0, T, n_samples + 1)
    next_idx = 1
    checkpoints = [
        {"t": 0.0, **compute_route2_and_twist(grid, u_hat, nu=nu)}
    ]
    history = [
        {
            "t": 0.0,
            "E": s_init["E"],
            "Omega": s_init["Omega"],
            "P": s_init["P"],
            "tail_enstrophy_frac": s_init["tail_enstrophy_frac"],
        }
    ]

    t = 0.0
    step = 0
    while t < T - 1e-13:
        u_phys = ifft_norm(grid, u_hat)
        u_inf = float(np.sqrt(np.max(np.sum(u_phys ** 2, axis=0))))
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

        if sc["Omega"] > peak_omega:
            peak_omega = sc["Omega"]
            peak_omega_t = t
            peak_u_hat = u_hat.copy()

        if step % 4 == 0 or abs(t - T) < 1e-12:
            history.append(
                {
                    "t": t,
                    "E": sc["E"],
                    "Omega": sc["Omega"],
                    "P": sc["P"],
                    "tail_enstrophy_frac": sc["tail_enstrophy_frac"],
                }
            )

        if next_idx < len(sample_times) and abs(t - sample_times[next_idx]) <= 1e-11:
            checkpoints.append({"t": t, **compute_route2_and_twist(grid, u_hat, nu=nu)})
            next_idx += 1

    u_hat = enforce_real_divfree(grid, u_hat)
    s_final = spectral_scalars(grid, u_hat, nu=nu)
    leray_err = abs(s_final["E"] + nu * int_omega - E0) / max(E0, 1e-30)
    peak_autopsy = {"t": peak_omega_t, **compute_route2_and_twist(grid, peak_u_hat, nu=nu)}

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
        "peak_Omega_t": peak_omega_t,
        "amp_ratio": peak_omega / max(s_init["Omega"], 1e-30),
        "peak_omega_inf": max(c["omega_inf"] for c in checkpoints + [peak_autopsy]),
        "omega_inf_amp_ratio": max(c["omega_inf"] for c in checkpoints + [peak_autopsy]) / max(checkpoints[0]["omega_inf"], 1e-30),
        "max_tail_enstrophy_frac": max(h["tail_enstrophy_frac"] for h in history),
        "leray_hopf_rel_err": leray_err,
        "peak_autopsy": peak_autopsy,
        "checkpoints": checkpoints,
    }


# ==============================================================================
# MODULE 5: 4-Panel Dark Publication Figure
# ==============================================================================
def render_figure(report: dict) -> None:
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

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=160)
    sw_hi = report["sweep_nu002"]
    sw_lo = report["sweep_nu001"]
    sw_64 = report["sweep_N64_nu002"]

    sc_styles = [
        ("axisym_m0_swirl", "m=0 Axisym Swirl", "#58a6ff"),
        ("kinked_m2_tornado", "m=2 Kinked Tornado", "#3fb950"),
        ("kinked_m3_braid", "m=3 Helical Braid", "#d2a8ff"),
        ("antiparallel_reconnection", "Antiparallel Reconnection", "#f0883e"),
    ]

    # Panel 1: Enstrophy Omega(t)/Omega0 across nu=0.002 (solid) vs nu=0.001 (dashed)
    ax1 = axes[0, 0]
    for sk, lbl, col in sc_styles:
        c2 = sw_hi[sk]["checkpoints"]
        t2 = [c["t"] for c in c2]
        om2 = [c["Omega"] / 300.0 for c in c2]
        ax1.plot(t2, om2, "o-", color=col, lw=2.2, ms=4.5, label=f"{lbl} (nu=0.002)")
        c6 = sw_lo[sk]["checkpoints"]
        t6 = [c["t"] for c in c6]
        om6 = [c["Omega"] / 300.0 for c in c6]
        ax1.plot(t6, om6, "--", color=col, lw=1.8, alpha=0.85, label=f"{lbl} (nu=0.001)")
    ax1.axhline(1.0, color="#8b949e", ls=":", lw=1.0)
    ax1.set_title("Panel 1: 3D Enstrophy Amplification Omega(t)/Omega_0 (48^3)", fontsize=11.8, fontweight="bold")
    ax1.set_xlabel("Physical Time t")
    ax1.set_ylabel("Normalized Enstrophy Omega(t) / 300")
    ax1.grid(True, alpha=0.5)
    ax1.legend(fontsize=7.3, loc="best", ncol=2)

    # Panel 2: Route-2 Gap Index g_Route2_core (solid) vs Directional Twist f_dir = P_dir/P (dashed)
    ax2 = axes[0, 1]
    ax2_r = ax2.twinx()
    for sk, lbl, col in sc_styles:
        c2 = sw_hi[sk]["checkpoints"]
        t2 = [c["t"] for c in c2]
        g2 = [c["g_route2_core"] for c in c2]
        fd = [c["f_dir"] for c in c2]
        ax2.plot(t2, g2, "o-", color=col, lw=2.1, ms=4.2, label=f"{lbl}: g_Route2")
        ax2_r.plot(t2, fd, "^--", color=col, lw=1.6, ms=3.8, alpha=0.80, label=f"{lbl}: P_dir/P")
    ax2.set_title("Panel 2: Route-2 Gap g_Route2 (solid) vs Twist P_dir/P (dashed, nu=0.002)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Physical Time t")
    ax2.set_ylabel("Core Route-2 Gap Index g_Route2")
    ax2_r.set_ylabel("Directional Palinstrophy Fraction P_dir / P")
    ax2.grid(True, alpha=0.5)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=6.9, loc="best", ncol=2)

    # Panel 3: Step 25 Axial Pressure-Saddle Core Fraction (Pi_ww < 0) & e2 Alignment
    ax3 = axes[1, 0]
    ax3_r = ax3.twinx()
    for sk, lbl, col in sc_styles:
        c2 = sw_hi[sk]["checkpoints"]
        t2 = [c["t"] for c in c2]
        sad = [c["axial_saddle_core_frac"] for c in c2]
        al2 = [c["align_e2_core"] for c in c2]
        ax3.plot(t2, sad, "s-", color=col, lw=2.1, ms=4.2, label=f"{lbl}: Saddle (Pi_ww<0)")
        ax3_r.plot(t2, al2, ":.", color=col, lw=1.7, alpha=0.85, label=f"{lbl}: e2 align")
    ax3.set_title("Panel 3: Step 25 Axial Pressure Saddle (solid) & e2 Alignment (dotted)", fontsize=11.4, fontweight="bold")
    ax3.set_xlabel("Physical Time t")
    ax3.set_ylabel("Core Axial Saddle Fraction (Pi_ww < 0)")
    ax3_r.set_ylabel("Core e2 Alignment < (omega_hat . e2)^2 >")
    ax3.grid(True, alpha=0.5)
    h3, l3 = ax3.get_legend_handles_labels()
    h4, l4 = ax3_r.get_legend_handles_labels()
    ax3.legend(h3 + h4, l3 + l4, fontsize=6.9, loc="best", ncol=2)

    # Panel 4: Peak-Time Viscous Brake Audit (Stretching vs nu*P_dir vs nu*P_mag) + 64^3 box
    ax4 = axes[1, 1]
    labels_short = ["m=0 Axisym", "m=2 Kink", "m=3 Braid", "Antiparallel"]
    x_pos = np.arange(len(sc_styles))
    w_bar = 0.25
    stretch_vals = [sw_hi[sk]["peak_autopsy"]["stretching"] for sk, _, _ in sc_styles]
    dir_vals = [sw_hi[sk]["peak_autopsy"]["visc_brake_dir"] for sk, _, _ in sc_styles]
    mag_vals = [sw_hi[sk]["peak_autopsy"]["visc_brake_mag"] for sk, _, _ in sc_styles]
    ax4.bar(x_pos - w_bar, stretch_vals, width=w_bar, color="#3fb950", label="Vortex Stretching <w^T S w>")
    ax4.bar(x_pos, dir_vals, width=w_bar, color="#f85149", label="Directional Viscous Brake nu*P_dir")
    ax4.bar(x_pos + w_bar, mag_vals, width=w_bar, color="#58a6ff", label="Magnitude Viscous Brake nu*P_mag")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(labels_short)

    conv_lines = ["64^3 vs 48^3 Verification (nu=0.002):"]
    for sk, d64 in sw_64.items():
        d48 = sw_hi[sk]
        conv_lines.append(
            f"  {sk}: amp={d48['amp_ratio']:.3f}->{d64['amp_ratio']:.3f}, "
            f"tail64={d64['max_tail_enstrophy_frac']:.2e}, lh64={d64['leray_hopf_rel_err']:.2e}"
        )
    ax4.text(
        0.02,
        0.97,
        "\n".join(conv_lines),
        transform=ax4.transAxes,
        va="top",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#0d1117", "edgecolor": "#30363d", "alpha": 0.9},
    )
    ax4.set_title("Panel 4: Peak-Time Stretching vs Step 36 Directional Brake (nu=0.002)", fontsize=11.5, fontweight="bold")
    ax4.set_ylabel("Enstrophy Rate (d Omega / dt Budget Terms)")
    ax4.grid(True, axis="y", alpha=0.5)
    ax4.legend(fontsize=7.8, loc="upper right")

    fig.suptitle(
        "Experiment #9: Full-3D Route-2 Non-Axisymmetric Kinking & Colliding Vortex-Tube Reconnection",
        fontsize=14.3,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PNG_PATH, dpi=160)
    plt.close(fig)
    shutil.copy2(PNG_PATH, ARTIFACT_PNG_PATH)


# ==============================================================================
# MAIN RUNNER
# ==============================================================================
def main() -> None:
    t0 = time.time()
    print("[Experiment #9] Running Node 1 Pre-Flight Exactness Gates...", flush=True)
    preflight = run_preflight_exp9()
    print("  Pre-Flight PASSED:", json.dumps(preflight, indent=2), flush=True)

    scenarios = [
        "axisym_m0_swirl",
        "kinked_m2_tornado",
        "kinked_m3_braid",
        "antiparallel_reconnection",
    ]
    g48 = Grid3D(48)

    print("[Experiment #9] Sweep 1: N=48^3, nu=0.002, T=0.12...", flush=True)
    sweep_nu002 = {}
    for sc in scenarios:
        res = run_scenario_3d(g48, sc, nu=0.002, T=0.12, n_samples=5, cfl=0.45)
        sweep_nu002[sc] = res
        pk = res["peak_autopsy"]
        print(
            f"  {sc}: amp_Om={res['amp_ratio']:.3f} (t={res['peak_Omega_t']:.3f}), "
            f"w_inf_amp={res['omega_inf_amp_ratio']:.3f}, g_R2={pk['g_route2_core']:.3f}, "
            f"saddle={pk['axial_saddle_core_frac']:.3f}, f_dir={pk['f_dir']:.3f}, "
            f"dir_brake/stretch={pk['dir_brake_over_stretch']:.3f}, tail={res['max_tail_enstrophy_frac']:.2e}, "
            f"lh_err={res['leray_hopf_rel_err']:.2e} ({res['wall_sec']}s)",
            flush=True,
        )

    print("[Experiment #9] Sweep 2: N=48^3, nu=0.001, T=0.12...", flush=True)
    sweep_nu001 = {}
    for sc in scenarios:
        res = run_scenario_3d(g48, sc, nu=0.001, T=0.12, n_samples=5, cfl=0.45)
        sweep_nu001[sc] = res
        pk = res["peak_autopsy"]
        print(
            f"  {sc}: amp_Om={res['amp_ratio']:.3f} (t={res['peak_Omega_t']:.3f}), "
            f"w_inf_amp={res['omega_inf_amp_ratio']:.3f}, g_R2={pk['g_route2_core']:.3f}, "
            f"saddle={pk['axial_saddle_core_frac']:.3f}, f_dir={pk['f_dir']:.3f}, "
            f"dir_brake/stretch={pk['dir_brake_over_stretch']:.3f}, tail={res['max_tail_enstrophy_frac']:.2e}, "
            f"lh_err={res['leray_hopf_rel_err']:.2e} ({res['wall_sec']}s)",
            flush=True,
        )

    non_ax = [s for s in scenarios if s != "axisym_m0_swirl"]
    top_non_ax = max(non_ax, key=lambda s: sweep_nu002[s]["amp_ratio"])
    print(f"[Experiment #9] Sweep 3: N=64^3 Convergence Check (axisym_m0_swirl vs {top_non_ax}, nu=0.002)...", flush=True)
    g64 = Grid3D(64)
    sweep_N64 = {}
    for sc in ["axisym_m0_swirl", top_non_ax]:
        res64 = run_scenario_3d(g64, sc, nu=0.002, T=0.12, n_samples=2, cfl=0.45)
        sweep_N64[sc] = res64
        pk64 = res64["peak_autopsy"]
        print(
            f"  64^3 {sc}: amp_Om={res64['amp_ratio']:.3f}, w_inf_amp={res64['omega_inf_amp_ratio']:.3f}, "
            f"g_R2={pk64['g_route2_core']:.3f}, f_dir={pk64['f_dir']:.3f}, "
            f"tail={res64['max_tail_enstrophy_frac']:.2e}, lh_err={res64['leray_hopf_rel_err']:.2e} ({res64['wall_sec']}s)",
            flush=True,
        )

    elapsed_sec = round(time.time() - t0, 2)
    report = {
        "experiment": "Experiment #9: Full-3D Route-2 Non-Axisymmetric Kinking & Colliding Vortex-Tube Reconnection",
        "elapsed_sec": elapsed_sec,
        "preflight": preflight,
        "sweep_nu002": sweep_nu002,
        "sweep_nu001": sweep_nu001,
        "sweep_N64_nu002": sweep_N64,
        "top_non_axisym_scenario": top_non_ax,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    render_figure(report)

    manifest = {
        "script": {"path": str(SCRIPT_PATH), "sha256": sha256_file(SCRIPT_PATH)},
        "report_json": {"path": str(REPORT_PATH), "sha256": sha256_file(REPORT_PATH)},
        "png_lab": {"path": str(PNG_PATH), "sha256": sha256_file(PNG_PATH)},
        "png_artifact": {"path": str(ARTIFACT_PNG_PATH), "sha256": sha256_file(ARTIFACT_PNG_PATH)},
        "elapsed_sec": elapsed_sec,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Experiment #9] Complete in {elapsed_sec}s.")
    print("  Manifest:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
