"""
Experiment #11: Local Ball Energy Handoff (eta vs. lambda) & Step 39
Cascade-Window Empirical Probe on Full-3D Navier-Stokes (T^3 = [0, 1)^3).

Empirically tests Step 39's exact Millennium cascade boundary (eta >= lambda):
  - Step 39 (ReconnectionTwistBrakeAndIterativeCascadeObstruction.lean) proved
    that any finite-time cascade maintaining Re_n >= Re_0 as nu -> 0 MUST keep
    the child-to-parent kinetic energy handoff fraction in [lambda, 1], whereas
    any subcritical handoff eta < lambda guarantees unconditional viscous arrest
    for every viscosity nu > 0.

Measures the Galilean-invariant local ball fluctuation energy
    E_fluc(B_r) = 0.5 * int_{B_r(x_peak)} |u(x,t) - u_bar(B_r,t)|^2 dx
around the live vorticity maximum x_peak = argmax |omega(x,t)| across our 4
controlled 3D flows (nu in {0.002, 0.001} at N = 48^3, plus N = 64^3 check):
  1. axisym_m0_swirl          (Exp #9, Omega_0 = 300, T = 0.14)
  2. kinked_m3_braid          (Exp #9, Omega_0 = 300, T = 0.14)
  3. kerr_headon_antiparallel (Exp #10, Omega_0 = 350, T = 0.22)
  4. orthogonal_cross_tubes   (Exp #10, Omega_0 = 350, T = 0.22)

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero modifications to
    solver_3d.py, Lean modules, or Experiments #1-#10.
  - Honest scope: empirical finite-Re probe on T^3; does not claim an
    unconditional Clay Millennium proof.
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
from experiment9_3d_route2_reconnection_lab import (
    _wrapped_delta,
    build_scenario_ic,
)
from experiment10_antiparallel_reconnection_lab import build_collision_ic
from solver_3d import (
    TWO_PI,
    Grid3D,
    enforce_real_divfree,
    ifft_norm,
    pad_spectrum,
    rhs_real_ns,
    spectral_scalars,
)


LAB_DIR = Path(r"C:\Users\Vivian\Desktop\DreamLLM\bsa-r\ns_adversarial_lab")
ARTIFACT_DIR = Path(
    r"C:\Users\Vivian\.gemini\antigravity\brain\e8ead93c-8128-4b1a-ae70-fa039e6dbda0"
)
SCRIPT_PATH = LAB_DIR / "experiment11_eta_lambda_handoff_lab.py"
PNG_PATH = LAB_DIR / "experiment11_eta_lambda_handoff.png"
ARTIFACT_PNG_PATH = ARTIFACT_DIR / "experiment11_eta_lambda_handoff.png"
REPORT_PATH = LAB_DIR / "experiment11_report.json"
MANIFEST_PATH = LAB_DIR / "experiment11_manifest.json"

R_GRID = [float(x) for x in np.geomspace(0.04, 0.34, 24)]
PARENT_RADII = [0.28, 0.20, 0.14, 0.10]
LAMBDAS = [0.25, 0.35, 0.50, 0.65, 0.75, 0.85]
MIN_CHILD_RADIUS = 0.04


# ==============================================================================
# MODULE 1: Galilean-Invariant Local Ball Energy & Handoff Diagnostic
# ==============================================================================
def _ball_integrals_from_fields(
    eval_grid: Grid3D,
    u_phys: np.ndarray,
    omega_sq: np.ndarray,
    grad_om_sq: np.ndarray | None,
    grad_dir_sq: np.ndarray | None,
    nu: float,
    r_grid: list[float],
    parent_radii: list[float],
    lambdas: list[float],
    center_coords: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Compute exact nested-ball fluctuation energy, Re_loc(r), alpha_eff(r), and eta(R, lam)."""
    N = eval_grid.N
    dV = 1.0 / (N ** 3)
    omega_inf = float(np.sqrt(np.max(omega_sq)))

    if center_coords is None:
        idx_max = np.unravel_index(int(np.argmax(omega_sq)), omega_sq.shape)
        x0 = float(eval_grid.x[idx_max])
        y0 = float(eval_grid.y[idx_max])
        z0 = float(eval_grid.z[idx_max])
    else:
        x0, y0, z0 = center_coords

    dx = _wrapped_delta(eval_grid.x, x0)
    dy = _wrapped_delta(eval_grid.y, y0)
    dz = _wrapped_delta(eval_grid.z, z0)
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)

    # Collect exact set of radii needed (no interpolation between balls)
    needed_set: set[float] = {round(r, 12) for r in r_grid}
    for R in parent_radii:
        needed_set.add(round(R, 12))
        for lam in lambdas:
            rc = lam * R
            if rc >= MIN_CHILD_RADIUS - 1e-12:
                needed_set.add(round(rc, 12))
    all_radii = sorted(needed_set)
    max_r = max(all_radii)

    # Pre-filter to outer ball to accelerate all inner-ball integrals
    outer_mask = dist <= max_r + 1e-12
    d_sub = dist[outer_mask]
    u_sub = u_phys[:, outer_mask]  # (3, K)
    om2_sub = omega_sq[outer_mask]
    g_tot_sub = grad_om_sq[outer_mask] if grad_om_sq is not None else None
    g_dir_sub = grad_dir_sq[outer_mask] if grad_dir_sq is not None else None

    ball_by_key: dict[float, dict[str, float]] = {}
    for r_key in all_radii:
        m = d_sub <= r_key + 1e-12
        cnt = int(np.count_nonzero(m))
        if cnt == 0:
            raise ValueError(f"Empty ball at radius r={r_key}")
        u_b = u_sub[:, m]
        u_mean = np.mean(u_b, axis=1, keepdims=True)
        du = u_b - u_mean
        e_fluc = 0.5 * dV * float(np.sum(du * du))
        e_raw = 0.5 * dV * float(np.sum(u_b * u_b))
        om_ball = dV * float(np.sum(om2_sub[m]))
        vol = cnt * dV
        re_loc = math.sqrt(max(e_fluc, 0.0) / r_key) / max(nu, 1e-30)

        f_dir_b = 0.0
        if g_tot_sub is not None and g_dir_sub is not None:
            p_tot_b = float(np.sum(g_tot_sub[m]))
            p_dir_b = float(np.sum(g_dir_sub[m]))
            f_dir_b = p_dir_b / max(p_tot_b, 1e-30)

        ball_by_key[r_key] = {
            "r": r_key,
            "count": cnt,
            "vol": vol,
            "vol_rel_err": abs(vol - (4.0 / 3.0) * math.pi * (r_key ** 3))
            / ((4.0 / 3.0) * math.pi * (r_key ** 3)),
            "E_fluc": e_fluc,
            "E_raw": e_raw,
            "Omega_ball": om_ball,
            "Re_loc": re_loc,
            "f_dir_ball": f_dir_b,
        }

    # Radial profile along R_GRID + finite-difference effective exponent alpha_eff
    profile = [ball_by_key[round(r, 12)] for r in r_grid]
    r_arr = np.array([p["r"] for p in profile], dtype=np.float64)
    e_arr = np.maximum(np.array([p["E_fluc"] for p in profile], dtype=np.float64), 1e-30)
    alpha_arr = np.gradient(np.log(e_arr), np.log(r_arr))
    for p, al in zip(profile, alpha_arr):
        p["alpha_eff"] = float(al)

    # Nested handoff matrix eta(R, lambda) vs Step 39 threshold eta = lambda
    handoff_pairs: list[dict[str, float]] = []
    max_eta_over_lam = -1.0
    best_pair: dict[str, float] | None = None
    max_eta_over_lam_half = -1.0
    best_half_R = parent_radii[0]
    max_re_identity_err = 0.0

    for R in parent_radii:
        b_par = ball_by_key[round(R, 12)]
        for lam in lambdas:
            rc = lam * R
            if rc < MIN_CHILD_RADIUS - 1e-12:
                continue
            b_ch = ball_by_key[round(rc, 12)]
            eta_fluc = b_ch["E_fluc"] / max(b_par["E_fluc"], 1e-30)
            eta_raw = b_ch["E_raw"] / max(b_par["E_raw"], 1e-30)
            eta_over_lam = eta_fluc / lam
            re_ratio = b_ch["Re_loc"] / max(b_par["Re_loc"], 1e-30)
            id_err = abs(re_ratio - math.sqrt(max(eta_over_lam, 0.0)))
            if id_err > max_re_identity_err:
                max_re_identity_err = id_err

            rec = {
                "R": R,
                "lambda": lam,
                "r_child": rc,
                "E_fluc_parent": b_par["E_fluc"],
                "E_fluc_child": b_ch["E_fluc"],
                "eta_fluc": eta_fluc,
                "eta_raw": eta_raw,
                "eta_over_lam": eta_over_lam,
                "Re_parent": b_par["Re_loc"],
                "Re_child": b_ch["Re_loc"],
                "Re_ratio": re_ratio,
                "f_dir_child": b_ch["f_dir_ball"],
                "f_dir_parent": b_par["f_dir_ball"],
            }
            handoff_pairs.append(rec)
            if eta_over_lam > max_eta_over_lam:
                max_eta_over_lam = eta_over_lam
                best_pair = rec
            if abs(lam - 0.50) < 1e-12 and eta_over_lam > max_eta_over_lam_half:
                max_eta_over_lam_half = eta_over_lam
                best_half_R = R

    return {
        "x_peak": [x0, y0, z0],
        "omega_inf_eval": omega_inf,
        "max_re_identity_err": max_re_identity_err,
        "max_eta_over_lam": max_eta_over_lam,
        "best_pair": best_pair,
        "max_eta_over_lam_half": max_eta_over_lam_half,
        "best_half_R": best_half_R,
        "min_alpha_eff": float(np.min(alpha_arr)),
        "profile": profile,
        "handoff_pairs": handoff_pairs,
        "ball_by_key": ball_by_key,
    }


def measure_local_ball_handoff(
    grid: Grid3D,
    u_hat: np.ndarray,
    nu: float,
    eval_grid: Grid3D,
    vel_shift: tuple[float, float, float] | None = None,
    center_coords: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Pad spectrum onto eval_grid, compute velocity/vorticity/directional twist, and measure ball handoff."""
    pu_hat = pad_spectrum(grid, u_hat, eval_grid)
    u_phys = ifft_norm(eval_grid, pu_hat)
    if vel_shift is not None:
        u_phys = u_phys + np.array(vel_shift, dtype=np.float64)[:, None, None, None]

    omega_hat = np.cross(eval_grid.ik, pu_hat, axis=0)
    omega = ifft_norm(eval_grid, omega_hat)
    omega_sq = np.sum(omega ** 2, axis=0)
    omega_inf = float(np.sqrt(np.max(omega_sq)))

    grad_om = np.zeros((3, 3, eval_grid.N, eval_grid.N, eval_grid.N), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            grad_om[i, j] = ifft_norm(eval_grid, eval_grid.ik[j] * omega_hat[i])
    grad_om_sq = np.sum(grad_om ** 2, axis=(0, 1))

    om_dot_grad = np.einsum("i...,ij...->j...", omega, grad_om)
    om_dot_grad_sq = np.sum(om_dot_grad ** 2, axis=0)
    thresh = 1e-24 * max(omega_inf ** 2, 1e-30)
    grad_mag_sq = np.where(
        omega_sq > thresh,
        om_dot_grad_sq / np.where(omega_sq > thresh, omega_sq, 1.0),
        0.0,
    )
    grad_dir_sq = np.maximum(grad_om_sq - grad_mag_sq, 0.0)

    out = _ball_integrals_from_fields(
        eval_grid=eval_grid,
        u_phys=u_phys,
        omega_sq=omega_sq,
        grad_om_sq=grad_om_sq,
        grad_dir_sq=grad_dir_sq,
        nu=nu,
        r_grid=R_GRID,
        parent_radii=PARENT_RADII,
        lambdas=LAMBDAS,
        center_coords=center_coords,
    )
    # Strip raw dict for lighter JSON storage, keeping profile + handoff_pairs
    ball_lookup = {
        str(k): {
            "r": v["r"],
            "E_fluc": v["E_fluc"],
            "E_raw": v["E_raw"],
            "Re_loc": v["Re_loc"],
            "Omega_ball": v["Omega_ball"],
            "f_dir_ball": v["f_dir_ball"],
        }
        for k, v in out["ball_by_key"].items()
        if any(abs(k - R) < 1e-10 or abs(k - lam * R) < 1e-10 for R in PARENT_RADII for lam in LAMBDAS)
    }
    out["ball_lookup"] = ball_lookup
    del out["ball_by_key"]
    return out


# ==============================================================================
# MODULE 2: Node 1 Pre-Flight Gate (Quadrature, Galilean, Analytic Scaling, Re)
# ==============================================================================
def run_preflight_exp11(eval_grid: Grid3D) -> dict[str, Any]:
    g48 = Grid3D(48)
    u0 = build_scenario_ic(g48, "axisym_m0_swirl", target_omega=300.0)

    # Gate 1 & 4: Volume quadrature + Re identity on real 3D IC
    m_base = measure_local_ball_handoff(g48, u0, nu=0.002, eval_grid=eval_grid)
    vol_errs = {}
    for R_chk in [0.06, 0.12, 0.24]:
        # find closest key in profile
        closest = min(m_base["profile"], key=lambda p: abs(p["r"] - R_chk))
        vol_errs[f"r={closest['r']:.4f}"] = closest["vol_rel_err"]
        assert closest["vol_rel_err"] < 0.025, f"Ball volume error too large: {closest}"
    assert m_base["max_re_identity_err"] < 1e-13, (
        f"Re scaling identity error: {m_base['max_re_identity_err']}"
    )

    # Gate 2: Exact Galilean invariance under large constant boost c = (7.3, -11.2, 4.9)
    m_boost = measure_local_ball_handoff(
        g48, u0, nu=0.002, eval_grid=eval_grid, vel_shift=(7.3, -11.2, 4.9)
    )
    max_efluc_rel_diff = max(
        abs(a["E_fluc"] - b["E_fluc"]) / max(a["E_fluc"], 1e-30)
        for a, b in zip(m_base["profile"], m_boost["profile"])
    )
    max_eta_fluc_diff = max(
        abs(a["eta_fluc"] - b["eta_fluc"])
        for a, b in zip(m_base["handoff_pairs"], m_boost["handoff_pairs"])
    )
    max_eta_raw_diff = max(
        abs(a["eta_raw"] - b["eta_raw"])
        for a, b in zip(m_base["handoff_pairs"], m_boost["handoff_pairs"])
    )
    assert max_efluc_rel_diff < 1e-12, f"Galilean E_fluc failed: {max_efluc_rel_diff}"
    assert max_eta_fluc_diff < 1e-12, f"Galilean eta_fluc failed: {max_eta_fluc_diff}"
    assert max_eta_raw_diff > 0.05, f"Expected raw eta to be non-invariant: {max_eta_raw_diff}"

    # Gate 3a: Pure smooth linear shear u = (dy, 0, 0) -> E_fluc ~ r^5, eta(0.5) ~ 0.03125
    dx = _wrapped_delta(eval_grid.x, 0.5)
    dy = _wrapped_delta(eval_grid.y, 0.5)
    u_shear = np.stack([dy, np.zeros_like(dy), np.zeros_like(dy)], axis=0)
    om_shear_sq = np.ones_like(dy)
    shear_res = _ball_integrals_from_fields(
        eval_grid=eval_grid,
        u_phys=u_shear,
        omega_sq=om_shear_sq,
        grad_om_sq=None,
        grad_dir_sq=None,
        nu=0.002,
        r_grid=R_GRID,
        parent_radii=[0.20],
        lambdas=[0.50],
        center_coords=(0.5, 0.5, 0.5),
    )
    eta_shear_05 = shear_res["handoff_pairs"][0]["eta_fluc"]
    alpha_shear_mid = shear_res["profile"][12]["alpha_eff"]
    shear_rel_err = abs(eta_shear_05 - (0.5 ** 5)) / (0.5 ** 5)
    assert shear_rel_err < 0.05, f"Linear shear eta_0.5 mismatch: {eta_shear_05} vs 0.03125"

    # Gate 3b: Regularized 1/rho vortex filament u_theta = rho / (rho^2 + a^2)
    a_core = 0.015
    rho2 = dx * dx + dy * dy
    denom = rho2 + a_core * a_core
    u_fil = np.stack([-dy / denom, dx / denom, np.zeros_like(dx)], axis=0)
    om_fil_sq = (2.0 * (a_core ** 2) / (denom ** 2)) ** 2
    fil_res = _ball_integrals_from_fields(
        eval_grid=eval_grid,
        u_phys=u_fil,
        omega_sq=om_fil_sq,
        grad_om_sq=None,
        grad_dir_sq=None,
        nu=0.002,
        r_grid=R_GRID,
        parent_radii=[0.24],
        lambdas=[0.50],
        center_coords=(0.5, 0.5, 0.5),
    )
    eta_fil_05 = fil_res["handoff_pairs"][0]["eta_fluc"]
    min_alpha_fil = fil_res["min_alpha_eff"]
    assert eta_fil_05 > 0.20, f"1/rho filament should give eta > 0.20, got {eta_fil_05}"
    assert min_alpha_fil < 1.8, f"1/rho filament should have alpha < 1.8, got {min_alpha_fil}"

    return {
        "ball_volume_rel_errs": vol_errs,
        "max_re_identity_err": m_base["max_re_identity_err"],
        "galilean_E_fluc_max_rel_diff": max_efluc_rel_diff,
        "galilean_eta_fluc_max_diff": max_eta_fluc_diff,
        "galilean_eta_raw_max_diff": max_eta_raw_diff,
        "analytic_linear_shear_eta_05": eta_shear_05,
        "analytic_linear_shear_rel_err_vs_003125": shear_rel_err,
        "analytic_linear_shear_alpha_mid": alpha_shear_mid,
        "analytic_1_over_rho_filament_eta_05": eta_fil_05,
        "analytic_1_over_rho_filament_min_alpha": min_alpha_fil,
    }


# ==============================================================================
# MODULE 3: 3D IFRK4 Evolution + Peak/Time Handoff Tracker
# ==============================================================================
SCENARIO_SPECS = {
    "axisym_m0_swirl": ("exp9", 300.0, 0.14),
    "kinked_m3_braid": ("exp9", 300.0, 0.14),
    "kerr_headon_antiparallel": ("exp10", 350.0, 0.22),
    "orthogonal_cross_tubes": ("exp10", 350.0, 0.22),
}


def _build_ic(grid: Grid3D, scenario: str) -> np.ndarray:
    kind, target_omega, _ = SCENARIO_SPECS[scenario]
    if kind == "exp9":
        return build_scenario_ic(grid, scenario, target_omega=target_omega)
    return build_collision_ic(grid, scenario, target_omega=target_omega)


def _quick_omega_inf(grid: Grid3D, u_hat: np.ndarray) -> float:
    om = ifft_norm(grid, np.cross(grid.ik, u_hat, axis=0))
    return float(np.sqrt(np.max(np.sum(om * om, axis=0))))


def run_handoff_3d(
    grid: Grid3D,
    eval_grid: Grid3D,
    scenario: str,
    nu: float,
    n_samples: int = 6,
    cfl: float = 0.45,
    dt_max: float = 0.005,
) -> dict[str, Any]:
    t0_wall = time.perf_counter()
    _, target_omega, T = SCENARIO_SPECS[scenario]
    u_hat = _build_ic(grid, scenario)
    k2_visc = (TWO_PI ** 2) * nu * grid.k2

    s_init = spectral_scalars(grid, u_hat, nu=nu)
    E0 = s_init["E"]
    prev_omega = s_init["Omega"]
    int_omega = 0.0

    # Track peak Omega AND peak |omega|_inf on exact coarse steps
    peak_omega = s_init["Omega"]
    peak_omega_t = 0.0
    peak_omega_u_hat = u_hat.copy()

    w_inf0 = _quick_omega_inf(grid, u_hat)
    peak_winf = w_inf0
    peak_winf_t = 0.0
    peak_winf_u_hat = u_hat.copy()

    sample_times = np.linspace(0.0, T, n_samples + 1)
    next_idx = 1

    ball_t0 = measure_local_ball_handoff(grid, u_hat, nu=nu, eval_grid=eval_grid)
    checkpoints = [
        {
            "t": 0.0,
            "t_norm": 0.0,
            "E": s_init["E"],
            "Omega": s_init["Omega"],
            "P": s_init["P"],
            "tail_enstrophy_frac": s_init["tail_enstrophy_frac"],
            "omega_inf": ball_t0["omega_inf_eval"],
            "max_eta_over_lam": ball_t0["max_eta_over_lam"],
            "max_eta_over_lam_half": ball_t0["max_eta_over_lam_half"],
            "best_half_R": ball_t0["best_half_R"],
            "min_alpha_eff": ball_t0["min_alpha_eff"],
            "best_pair": ball_t0["best_pair"],
        }
    ]
    max_tail = s_init["tail_enstrophy_frac"]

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
        if sc["tail_enstrophy_frac"] > max_tail:
            max_tail = sc["tail_enstrophy_frac"]

        if sc["Omega"] > peak_omega:
            peak_omega = sc["Omega"]
            peak_omega_t = t
            peak_omega_u_hat = u_hat.copy()

        winf_now = _quick_omega_inf(grid, u_hat)
        if winf_now > peak_winf:
            peak_winf = winf_now
            peak_winf_t = t
            peak_winf_u_hat = u_hat.copy()

        if next_idx < len(sample_times) and abs(t - sample_times[next_idx]) <= 1e-11:
            bm = measure_local_ball_handoff(grid, u_hat, nu=nu, eval_grid=eval_grid)
            checkpoints.append(
                {
                    "t": t,
                    "t_norm": t / T,
                    "E": sc["E"],
                    "Omega": sc["Omega"],
                    "P": sc["P"],
                    "tail_enstrophy_frac": sc["tail_enstrophy_frac"],
                    "omega_inf": bm["omega_inf_eval"],
                    "max_eta_over_lam": bm["max_eta_over_lam"],
                    "max_eta_over_lam_half": bm["max_eta_over_lam_half"],
                    "best_half_R": bm["best_half_R"],
                    "min_alpha_eff": bm["min_alpha_eff"],
                    "best_pair": bm["best_pair"],
                }
            )
            next_idx += 1

    u_hat = enforce_real_divfree(grid, u_hat)
    s_final = spectral_scalars(grid, u_hat, nu=nu)
    leray_err = abs(s_final["E"] + nu * int_omega - E0) / max(E0, 1e-30)

    peak_winf_ball = measure_local_ball_handoff(grid, peak_winf_u_hat, nu=nu, eval_grid=eval_grid)
    peak_omega_ball = measure_local_ball_handoff(grid, peak_omega_u_hat, nu=nu, eval_grid=eval_grid)

    # Dynamic Lagrangian parent(t=0) -> pinched child(t_peak_winf) handoff
    dyn_pairs: list[dict[str, float]] = []
    max_eta_dyn_over_lam = -1.0
    max_eta_dyn_over_lam_half = -1.0
    for R in PARENT_RADII:
        e_par_0 = ball_t0["ball_lookup"][str(round(R, 12))]["E_fluc"]
        re_par_0 = ball_t0["ball_lookup"][str(round(R, 12))]["Re_loc"]
        for lam in LAMBDAS:
            rc = lam * R
            if rc < MIN_CHILD_RADIUS - 1e-12:
                continue
            ch_entry = peak_winf_ball["ball_lookup"][str(round(rc, 12))]
            eta_dyn = ch_entry["E_fluc"] / max(e_par_0, 1e-30)
            eta_dyn_over_lam = eta_dyn / lam
            dyn_pairs.append(
                {
                    "R": R,
                    "lambda": lam,
                    "r_child": rc,
                    "eta_dyn": eta_dyn,
                    "eta_dyn_over_lam": eta_dyn_over_lam,
                    "Re_child_over_Re0": ch_entry["Re_loc"] / max(re_par_0, 1e-30),
                }
            )
            if eta_dyn_over_lam > max_eta_dyn_over_lam:
                max_eta_dyn_over_lam = eta_dyn_over_lam
            if abs(lam - 0.50) < 1e-12 and eta_dyn_over_lam > max_eta_dyn_over_lam_half:
                max_eta_dyn_over_lam_half = eta_dyn_over_lam

    global_max_eta_over_lam = max(
        c["max_eta_over_lam"] for c in checkpoints + [peak_winf_ball, peak_omega_ball]
    )

    return {
        "scenario": scenario,
        "N": grid.N,
        "nu": nu,
        "T": T,
        "steps": step,
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "E0": E0,
        "Omega0": target_omega,
        "peak_Omega": peak_omega,
        "peak_Omega_t": peak_omega_t,
        "peak_omega_inf": peak_winf_ball["omega_inf_eval"],
        "peak_omega_inf_t": peak_winf_t,
        "omega_inf_amp": peak_winf_ball["omega_inf_eval"] / max(ball_t0["omega_inf_eval"], 1e-30),
        "max_tail_enstrophy_frac": max_tail,
        "leray_hopf_rel_err": leray_err,
        "global_max_eta_over_lam": global_max_eta_over_lam,
        "peak_winf_max_eta_over_lam": peak_winf_ball["max_eta_over_lam"],
        "peak_winf_max_eta_over_lam_half": peak_winf_ball["max_eta_over_lam_half"],
        "peak_winf_best_pair": peak_winf_ball["best_pair"],
        "peak_winf_min_alpha_eff": peak_winf_ball["min_alpha_eff"],
        "max_eta_dyn_over_lam": max_eta_dyn_over_lam,
        "max_eta_dyn_over_lam_half": max_eta_dyn_over_lam_half,
        "t0_ball": ball_t0,
        "peak_winf_ball": peak_winf_ball,
        "peak_omega_ball": peak_omega_ball,
        "dynamic_handoff_pairs": dyn_pairs,
        "checkpoints": checkpoints,
    }


# ==============================================================================
# MODULE 4: 4-Panel Dark Publication Figure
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
        ("axisym_m0_swirl", "Axisym m=0 Swirl", "#58a6ff"),
        ("kinked_m3_braid", "Kinked m=3 Braid", "#bc8cff"),
        ("kerr_headon_antiparallel", "Kerr Head-On", "#3fb950"),
        ("orthogonal_cross_tubes", "Orthogonal 90-deg Cross", "#f0883e"),
    ]

    # Panel 1: eta_fluc(R*, lam) vs lambda against Step 39 Red Death Line (eta = lam)
    ax1 = axes[0, 0]
    lam_dense = np.linspace(0.20, 0.90, 80)
    ax1.fill_between(
        lam_dense, lam_dense, 1.0, color="#f85149", alpha=0.14,
        label="Step 39 Loophole Zone (eta >= lam)"
    )
    ax1.plot(lam_dense, lam_dense, "-", color="#f85149", lw=2.5, label="Step 39 Critical Line: eta = lam")
    ax1.plot(lam_dense, lam_dense ** 2, "--", color="#8b949e", lw=1.2, label="Filament Ref: lam^2")
    ax1.plot(lam_dense, lam_dense ** 3, ":", color="#8b949e", lw=1.3, label="Const-Density Ref: lam^3")
    ax1.plot(lam_dense, lam_dense ** 5, "-.", color="#6e7681", lw=1.1, label="Linear-Shear Ref: lam^5")

    for sk, lbl, col in sc_styles:
        b1 = sw1[sk]["peak_winf_ball"]
        R_star = b1["best_pair"]["R"]
        pairs_1 = sorted(
            [p for p in b1["handoff_pairs"] if abs(p["R"] - R_star) < 1e-10],
            key=lambda p: p["lambda"],
        )
        ax1.plot(
            [p["lambda"] for p in pairs_1],
            [p["eta_fluc"] for p in pairs_1],
            "o-", color=col, lw=2.2, ms=5.0,
            label=f"{lbl} (nu=.001, R*={R_star:.2f})",
        )
        b2 = sw2[sk]["peak_winf_ball"]
        R_star2 = b2["best_pair"]["R"]
        pairs_2 = sorted(
            [p for p in b2["handoff_pairs"] if abs(p["R"] - R_star2) < 1e-10],
            key=lambda p: p["lambda"],
        )
        ax1.plot(
            [p["lambda"] for p in pairs_2],
            [p["eta_fluc"] for p in pairs_2],
            "^--", color=col, lw=1.4, ms=4.0, alpha=0.75,
        )

    ax1.set_xlim(0.22, 0.88)
    ax1.set_ylim(0.0, 0.92)
    ax1.set_title("Panel 1: Nested Ball Handoff eta(R*, lam) at Peak |omega|_inf vs Step 39 Red Line", fontsize=11.0, fontweight="bold")
    ax1.set_xlabel("Scale Contraction Factor lambda = r_child / R*")
    ax1.set_ylabel("Galilean Fluctuation Energy Ratio eta_fluc")
    ax1.grid(True, alpha=0.5)
    ax1.legend(fontsize=7.0, loc="upper left", ncol=2)

    # Panel 2: Scale-Critical Local Ball Reynolds Re_loc(R) vs Radius R at Peak |omega|_inf
    ax2 = axes[0, 1]
    for sk, lbl, col in sc_styles:
        p1 = sw1[sk]["peak_winf_ball"]["profile"]
        ax2.plot(
            [p["r"] for p in p1], [p["Re_loc"] for p in p1],
            "o-", color=col, lw=2.2, ms=3.5, label=f"{lbl} (nu=.001)",
        )
        p2 = sw2[sk]["peak_winf_ball"]["profile"]
        ax2.plot(
            [p["r"] for p in p2], [p["Re_loc"] for p in p2],
            "--", color=col, lw=1.5, alpha=0.80, label=f"{lbl} (nu=.002)",
        )
    p64 = sw64[winner]["peak_winf_ball"]["profile"]
    ax2.plot(
        [p["r"] for p in p64], [p["Re_loc"] for p in p64],
        "s", color="#ffffff", ms=4.2, mfc="none", lw=1.3,
        label=f"{winner} (64^3 nu=.002)",
    )
    ax2.set_title("Panel 2: Scale-Critical Ball Reynolds Re_loc(R) = sqrt(E_fluc/R)/nu (Peak |omega|_inf)", fontsize=10.8, fontweight="bold")
    ax2.set_xlabel("Ball Radius R around x_peak")
    ax2.set_ylabel("Local Ball Reynolds Number Re_loc(R)")
    ax2.grid(True, alpha=0.5)
    ax2.legend(fontsize=7.2, loc="lower right", ncol=2)

    # Panel 3: Effective Scaling Exponent alpha_eff(R) & Local Ball Twist f_dir(B_R)
    ax3 = axes[1, 0]
    ax3.axhspan(0.0, 1.0, color="#f85149", alpha=0.14)
    ax3.axhline(1.0, color="#f85149", lw=2.3, label="Step 39 Loophole Ceiling: alpha = 1 (eta >= lam)")
    ax3.axhline(3.0, color="#8b949e", ls=":", lw=1.3, label="Constant Energy Density: alpha = 3")
    ax3.axhline(5.0, color="#6e7681", ls="-.", lw=1.1, label="Smooth Linear Shear: alpha = 5")
    ax3_r = ax3.twinx()

    for sk, lbl, col in sc_styles:
        p1 = sw1[sk]["peak_winf_ball"]["profile"]
        rs = [p["r"] for p in p1]
        als = [p["alpha_eff"] for p in p1]
        fds = [p["f_dir_ball"] for p in p1]
        ax3.plot(rs, als, "o-", color=col, lw=2.1, ms=3.4, label=f"{lbl}: alpha_eff")
        ax3_r.plot(rs, fds, "^--", color=col, lw=1.4, ms=3.0, alpha=0.75, label=f"{lbl}: f_dir(B_R)")

    ax3.set_ylim(0.5, 5.6)
    ax3_r.set_ylim(0.0, 0.85)
    ax3.set_title("Panel 3: Local Scaling Exponent alpha_eff(R) (solid) & Ball Twist f_dir (dashed, nu=.001)", fontsize=10.5, fontweight="bold")
    ax3.set_xlabel("Ball Radius R around x_peak")
    ax3.set_ylabel("Effective Scaling Exponent alpha_eff = d ln E_fluc / d ln R")
    ax3_r.set_ylabel("Ball Directional Twist Fraction f_dir(B_R)")
    ax3.grid(True, alpha=0.5)
    h3, l3 = ax3.get_legend_handles_labels()
    ax3.legend(h3, l3, fontsize=7.0, loc="upper right", ncol=2)

    # Panel 4: Time Evolution of Peak Step-39 Ratio max_R [eta(R, 0.5)/0.5] + Dynamic Handoff Summary
    ax4 = axes[1, 1]
    ax4.axhline(1.0, color="#f85149", lw=2.4, label="Step 39 Cascade Threshold: eta / lam = 1.0")
    ax4.axhspan(1.0, 1.30, color="#f85149", alpha=0.12)
    for sk, lbl, col in sc_styles:
        c1 = sw1[sk]["checkpoints"]
        ax4.plot(
            [c["t_norm"] for c in c1],
            [c["max_eta_over_lam_half"] for c in c1],
            "o-", color=col, lw=2.2, ms=4.5,
            label=f"{lbl} nu=.001 (dyn={sw1[sk]['max_eta_dyn_over_lam_half']:.3f})",
        )
        c2 = sw2[sk]["checkpoints"]
        ax4.plot(
            [c["t_norm"] for c in c2],
            [c["max_eta_over_lam_half"] for c in c2],
            "--", color=col, lw=1.4, alpha=0.75,
        )
    c64 = sw64[winner]["checkpoints"]
    ax4.plot(
        [c["t_norm"] for c in c64],
        [c["max_eta_over_lam_half"] for c in c64],
        "s", color="#ffffff", ms=5.5, mfc="none", lw=1.4,
        label=f"{winner} 64^3 nu=.002",
    )

    ax4.set_xlim(-0.02, 1.04)
    ax4.set_ylim(0.0, 1.18)
    ax4.set_title("Panel 4: Time Evolution of max_R [eta(R, 0.5) / 0.5] & Dynamic Parent->Pinch Handoff", fontsize=10.6, fontweight="bold")
    ax4.set_xlabel("Normalized Time t / T")
    ax4.set_ylabel("Step 39 Handoff Ratio eta(R, 0.5) / 0.5")
    ax4.grid(True, alpha=0.5)
    ax4.legend(fontsize=7.2, loc="upper right")

    fig.suptitle(
        "Experiment #11: Local Ball Energy Handoff (eta vs. lambda) & Step 39 Cascade-Window Probe (T^3 Navier-Stokes)",
        fontsize=14.0,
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
    print("=== Experiment #11: Local Ball Energy Handoff (eta vs lambda) Probe ===")
    eval_grid = Grid3D(96)

    print("[1/4] Running Node 1 Pre-Flight Gates on Grid3D(96)...")
    preflight = run_preflight_exp11(eval_grid)
    print(
        f"  PRE-FLIGHT PASS | Galilean E_fluc err={preflight['galilean_E_fluc_max_rel_diff']:.2e} "
        f"| LinearShear eta(0.5)={preflight['analytic_linear_shear_eta_05']:.5f} "
        f"| Filament1/rho eta(0.5)={preflight['analytic_1_over_rho_filament_eta_05']:.4f} "
        f"(min_alpha={preflight['analytic_1_over_rho_filament_min_alpha']:.2f}) "
        f"| Re-id err={preflight['max_re_identity_err']:.2e}"
    )

    g48 = Grid3D(48)
    scenarios = list(SCENARIO_SPECS.keys())

    print("[2/4] Sweep 1: N = 48^3, nu = 0.002...")
    sw_nu002: dict[str, Any] = {}
    for sc in scenarios:
        res = run_handoff_3d(g48, eval_grid, sc, nu=0.002, n_samples=6)
        sw_nu002[sc] = res
        print(
            f"  [48^3 nu=.002] {sc:26s} | max(eta/lam)={res['global_max_eta_over_lam']:.4f} "
            f"| half={res['peak_winf_max_eta_over_lam_half']:.4f} "
            f"| dyn_half={res['max_eta_dyn_over_lam_half']:.4f} "
            f"| min_alpha={res['peak_winf_min_alpha_eff']:.2f} "
            f"| tail={res['max_tail_enstrophy_frac']:.2e} ({res['wall_sec']}s)"
        )

    print("[3/4] Sweep 2: N = 48^3, nu = 0.001...")
    sw_nu001: dict[str, Any] = {}
    for sc in scenarios:
        res = run_handoff_3d(g48, eval_grid, sc, nu=0.001, n_samples=6)
        sw_nu001[sc] = res
        print(
            f"  [48^3 nu=.001] {sc:26s} | max(eta/lam)={res['global_max_eta_over_lam']:.4f} "
            f"| half={res['peak_winf_max_eta_over_lam_half']:.4f} "
            f"| dyn_half={res['max_eta_dyn_over_lam_half']:.4f} "
            f"| min_alpha={res['peak_winf_min_alpha_eff']:.2f} "
            f"| tail={res['max_tail_enstrophy_frac']:.2e} ({res['wall_sec']}s)"
        )

    winner = max(scenarios, key=lambda s: sw_nu002[s]["global_max_eta_over_lam"])
    print(f"[4/4] Sweep 3: N = 64^3, nu = 0.002 verification on top scenario '{winner}'...")
    g64 = Grid3D(64)
    res_64 = run_handoff_3d(g64, eval_grid, winner, nu=0.002, n_samples=6)
    print(
        f"  [64^3 nu=.002] {winner:26s} | max(eta/lam)={res_64['global_max_eta_over_lam']:.4f} "
        f"| half={res_64['peak_winf_max_eta_over_lam_half']:.4f} "
        f"| min_alpha={res_64['peak_winf_min_alpha_eff']:.2f} "
        f"| tail={res_64['max_tail_enstrophy_frac']:.2e} ({res_64['wall_sec']}s)"
    )

    # Check global Leray-Hopf and identity gates
    all_runs = list(sw_nu002.values()) + list(sw_nu001.values()) + [res_64]
    max_leray_err = max(r["leray_hopf_rel_err"] for r in all_runs)
    max_eta_lam_any = max(r["global_max_eta_over_lam"] for r in all_runs)
    assert max_leray_err < 1e-3, f"Leray-Hopf error too large: {max_leray_err}"

    report = {
        "experiment": "Experiment #11: Local Ball Energy Handoff (eta vs. lambda) & Step 39 Probe",
        "attestation": "probabilistic_structural",
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "preflight": preflight,
        "winner_scenario": winner,
        "max_leray_hopf_rel_err": max_leray_err,
        "global_max_eta_over_lam_across_all_runs": max_eta_lam_any,
        "step39_loophole_breached_anywhere": bool(max_eta_lam_any >= 1.0),
        "sweep_N48_nu002": sw_nu002,
        "sweep_N48_nu001": sw_nu001,
        "sweep_N64_nu002": {winner: res_64},
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    render_figure(report)

    manifest = {
        "experiment": 11,
        "attestation": "probabilistic_structural",
        "all_ok": True,
        "winner_scenario": winner,
        "max_leray_hopf_rel_err": max_leray_err,
        "global_max_eta_over_lam_across_all_runs": max_eta_lam_any,
        "step39_loophole_breached_anywhere": bool(max_eta_lam_any >= 1.0),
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
        f"| breached={manifest['step39_loophole_breached_anywhere']}"
    )


if __name__ == "__main__":
    main()
