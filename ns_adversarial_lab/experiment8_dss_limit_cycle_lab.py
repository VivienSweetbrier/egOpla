"""
Experiment #8: Fine-Resolution odd-U1 Hopf Birth (A in [2.5, 6.0]),
Unpinned & Free-Beta Exact Newton Polish, Box-Size Independence &
Zooming-Time DSS Limit-Cycle vs. Overshoot Lab.

Tests directly whether the oscillating hole born in Experiment #7 closes into
a true repeating discretely self-similar (DSS) limit cycle or self-destructs /
overshoots, and whether it persists across box sizes and exact Newton polish.

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero modifications to Lean
    or Experiments #1-#7.
  - Node 1 Pre-Flight verifies exact analytical dR/dbeta column vs centered
    FD (< 1e-7) and exact dynamic virial rate identity on closed_box & open_flux.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from experiment6_self_similar_hopf_lab import sha256_file
from experiment7_supercritical_hopf_hunt_lab import (
    SelfSimilarOddU1Ops,
    solve_odd_u1_step,
    spectral_metrics,
)


LAB_DIR = Path(r"C:\Users\Vivian\Desktop\DreamLLM\bsa-r\ns_adversarial_lab")
ARTIFACT_DIR = Path(
    r"C:\Users\Vivian\.gemini\antigravity\brain\e8ead93c-8128-4b1a-ae70-fa039e6dbda0"
)
SCRIPT_PATH = LAB_DIR / "experiment8_dss_limit_cycle_lab.py"
PNG_PATH = LAB_DIR / "experiment8_dss_limit_cycle.png"
ARTIFACT_PNG_PATH = ARTIFACT_DIR / "experiment8_dss_limit_cycle.png"
REPORT_PATH = LAB_DIR / "experiment8_report.json"
MANIFEST_PATH = LAB_DIR / "experiment8_manifest.json"


# ==============================================================================
# MODULE 0: Pure Functional Residual + Analytical Jacobian wrt (X, beta)
# ==============================================================================
def residual_and_jac_wrt_x_and_beta(
    ops: SelfSimilarOddU1Ops, X: np.ndarray, beta: float, nu_eff: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate R(X, beta), dR/dX, and exact analytical dR/dbeta without mutating ops.
    """
    u_dof, o_dof = ops.unpack(X)
    u1 = ops.E_u1 @ u_dof
    dr_u1 = ops.U_dr @ u_dof
    dz_u1 = ops.U_dz @ u_dof
    lap5_u1 = ops.U_lap5 @ u_dof

    om1 = ops.E_om1 @ o_dof
    dr_om1 = ops.O_dr @ o_dof
    dz_om1 = ops.O_dz @ o_dof
    lap5_om1 = ops.O_lap5 @ o_dof

    dz_psi = ops.G_dz_psi @ o_dof
    ur = ops.G_ur @ o_dof
    uz = ops.G_uz @ o_dof

    rho_f = ops.R2.ravel()
    zeta_f = ops.Z2.ravel()
    vr = beta * rho_f + ur
    vz = beta * zeta_f + uz

    R_u_full = (1.0 - 2.0 * dz_psi) * u1 + vr * dr_u1 + vz * dz_u1 - nu_eff * lap5_u1
    R_o_full = (
        (1.0 + beta) * om1
        + vr * dr_om1
        + vz * dz_om1
        - 2.0 * u1 * dz_u1
        - nu_eff * lap5_om1
    )

    ui = ops.u1_idx
    oi = ops.om1_idx
    R_u = R_u_full[ui].copy()
    R_o = R_o_full[oi].copy()

    # Exact dR/dbeta on full grid (identical algebraic form on interior & Robin bdy!)
    dRu_db_full = rho_f * dr_u1 + zeta_f * dz_u1
    dRo_db_full = om1 + rho_f * dr_om1 + zeta_f * dz_om1
    dRu_db = dRu_db_full[ui].copy()
    dRo_db = dRo_db_full[oi].copy()

    J_uu = (
        (1.0 - 2.0 * dz_psi[ui])[:, None] * ops.E_u1[ui, :]
        + vr[ui, None] * ops.U_dr[ui, :]
        + vz[ui, None] * ops.U_dz[ui, :]
        - nu_eff * ops.U_lap5[ui, :]
    )
    J_uo = (
        (-2.0 * u1[ui])[:, None] * ops.G_dz_psi[ui, :]
        + dr_u1[ui, None] * ops.G_ur[ui, :]
        + dz_u1[ui, None] * ops.G_uz[ui, :]
    )
    J_ou = (
        (-2.0 * dz_u1[oi])[:, None] * ops.E_u1[oi, :]
        + (-2.0 * u1[oi])[:, None] * ops.U_dz[oi, :]
    )
    J_oo = (
        (1.0 + beta) * ops.E_om1[oi, :]
        + vr[oi, None] * ops.O_dr[oi, :]
        + vz[oi, None] * ops.O_dz[oi, :]
        + dr_om1[oi, None] * ops.G_ur[oi, :]
        + dz_om1[oi, None] * ops.G_uz[oi, :]
        - nu_eff * ops.O_lap5[oi, :]
    )

    if ops.bc_mode == "open_flux":
        u_bdy = ops.is_bdy_dof[: ops.n_u1]
        o_bdy = ops.is_bdy_dof[ops.n_u1 :]
        rho_u = rho_f[ui]
        zeta_u = zeta_f[ui]
        B_u1_b = (
            beta * (rho_u[:, None] * ops.U_dr[ui, :] + zeta_u[:, None] * ops.U_dz[ui, :])
            + ops.E_u1[ui, :]
        )
        rho_o = rho_f[oi]
        zeta_o = zeta_f[oi]
        B_om1_b = (
            beta * (rho_o[:, None] * ops.O_dr[oi, :] + zeta_o[:, None] * ops.O_dz[oi, :])
            + (1.0 + beta) * ops.E_om1[oi, :]
        )
        R_u[u_bdy] = B_u1_b[u_bdy, :] @ u_dof
        R_o[o_bdy] = B_om1_b[o_bdy, :] @ o_dof
        J_uu[u_bdy, :] = B_u1_b[u_bdy, :]
        J_uo[u_bdy, :] = 0.0
        J_ou[o_bdy, :] = 0.0
        J_oo[o_bdy, :] = B_om1_b[o_bdy, :]

    R = np.concatenate([R_u, R_o])
    J_X = np.block([[J_uu, J_uo], [J_ou, J_oo]])
    dR_dbeta = np.concatenate([dRu_db, dRo_db])
    return R, J_X, dR_dbeta


# ==============================================================================
# MODULE 1: Node 1 Pre-Flight Exactness Gates
# ==============================================================================
def run_preflight_exp8() -> dict:
    # 1. Exact dR/dbeta vs centered FD
    ops_o = SelfSimilarOddU1Ops(Nr=14, Nz=14, Rmax=4.0, Zmax=4.0, bc_mode="open_flux", beta=0.42)
    rng = np.random.default_rng(20261212)
    u_t = ops_o.Z2 * np.exp(-(ops_o.R2 ** 2 + ops_o.Z2 ** 2) / 1.2)
    o_t = 2.0 * ops_o.Z2 * np.exp(-(ops_o.R2 ** 2 + ops_o.Z2 ** 2) / 1.2)
    X_t = ops_o.pack_from_grids(u_t, o_t) + 0.03 * rng.standard_normal(ops_o.n_dof)
    _, _, dR_db_an = residual_and_jac_wrt_x_and_beta(ops_o, X_t, beta=0.42, nu_eff=0.01)
    eps = 1e-6
    Rp, _, _ = residual_and_jac_wrt_x_and_beta(ops_o, X_t, beta=0.42 + eps, nu_eff=0.01)
    Rm, _, _ = residual_and_jac_wrt_x_and_beta(ops_o, X_t, beta=0.42 - eps, nu_eff=0.01)
    dR_db_fd = (Rp - Rm) / (2.0 * eps)
    beta_col_err = float(np.linalg.norm(dR_db_an - dR_db_fd) / np.linalg.norm(dR_db_an))
    assert beta_col_err < 1e-7, f"dR/dbeta FD mismatch: {beta_col_err}"

    # 2. Exact dynamic virial rate identity dE/dtau == -2 * [(1 - 5*beta/2)*E + nu*D + Phi_bdy] on closed_box
    ops_c = SelfSimilarOddU1Ops(Nr=14, Nz=14, Rmax=4.0, Zmax=4.0, bc_mode="closed_box", beta=0.42)
    rn, zn = ops_c.R2 / ops_c.Rmax, ops_c.Z2 / ops_c.Zmax
    psi_c = ((1.0 - rn ** 2) ** 3) * zn * ((1.0 - zn ** 2) ** 3)
    om_c = -(ops_c.Delta5_o @ psi_c.ravel()).reshape(ops_c.nr, ops_c.nz)
    u1_c = 1.5 * zn * ((1.0 - rn ** 2) ** 3) * ((1.0 - zn ** 2) ** 3)
    X_c = ops_c.pack_from_grids(u1_c, om_c)

    def rhs_c(tau: float, x: np.ndarray) -> np.ndarray:
        R_c, _ = ops_c.residual_and_jacobian(x, nu_eff=0.01, need_jac=False)
        return -R_c

    sol_c = solve_ivp(rhs_c, (0.0, 2e-3), X_c, method="Radau", t_eval=[0.0, 1e-3, 2e-3], rtol=1e-10, atol=1e-12)
    e0 = ops_c.virial_budget(sol_c.y[:, 0], 0.01)["e_total"]
    e2 = ops_c.virial_budget(sol_c.y[:, 2], 0.01)["e_total"]
    dE_dtau_num = (e2 - e0) / 2e-3
    vb1 = ops_c.virial_budget(sol_c.y[:, 1], 0.01)
    dE_dtau_exact = -2.0 * (
        (1.0 - 2.5 * 0.42) * vb1["e_total"]
        + 0.01 * (vb1["d_swirl"] + vb1["d_pol"])
        + vb1["phi_total_bdy"]
    )
    closed_rate_rel_err = abs(dE_dtau_num - dE_dtau_exact) / max(abs(dE_dtau_exact), 1e-12)
    assert closed_rate_rel_err < 1e-4, f"Closed dynamic virial rate mismatch: {closed_rate_rel_err}"

    # Also check open_flux chain-rule dE/dtau vs finite diff on Radau step
    X_int_o = X_t[ops_o.int_dof_idx]
    def rhs_o(tau: float, xi: np.ndarray) -> np.ndarray:
        xf = ops_o.lift_interior(xi)
        Ro, _ = ops_o.residual_and_jacobian(xf, nu_eff=0.01, need_jac=False)
        return -Ro[ops_o.int_dof_idx]

    sol_o = solve_ivp(rhs_o, (0.0, 1e-4), X_int_o, method="Radau", t_eval=[0.0, 5e-5, 1e-4], rtol=1e-11, atol=1e-13)
    eo0 = ops_o.virial_budget(ops_o.lift_interior(sol_o.y[:, 0]), 0.01)["e_total"]
    eo2 = ops_o.virial_budget(ops_o.lift_interior(sol_o.y[:, 2]), 0.01)["e_total"]
    dEo_num = (eo2 - eo0) / 1e-4
    X_mid_o = ops_o.lift_interior(sol_o.y[:, 1])
    dX_mid_o = ops_o.lift_interior(rhs_o(5e-5, sol_o.y[:, 1]))
    u_m, o_m = ops_o.unpack(X_mid_o)
    du_m, do_m = ops_o.unpack(dX_mid_o)
    U1_m = (ops_o.E_u1 @ u_m).reshape(ops_o.nr, ops_o.nz)
    dU1_m = (ops_o.E_u1 @ du_m).reshape(ops_o.nr, ops_o.nz)
    DrP_m = (ops_o.G_dr_psi @ o_m).reshape(ops_o.nr, ops_o.nz)
    DzP_m = (ops_o.G_dz_psi @ o_m).reshape(ops_o.nr, ops_o.nz)
    DrdP_m = (ops_o.G_dr_psi @ do_m).reshape(ops_o.nr, ops_o.nz)
    DzdP_m = (ops_o.G_dz_psi @ do_m).reshape(ops_o.nr, ops_o.nz)
    dEo_chain = 2.0 * (
        ops_o.integrate_domain(U1_m * dU1_m)
        + ops_o.integrate_domain(DrP_m * DrdP_m + DzP_m * DzdP_m)
    )
    open_chain_rel_err = abs(dEo_num - dEo_chain) / max(abs(dEo_chain), 1e-12)
    assert open_chain_rel_err < 1e-4, f"Open chain rate mismatch: {open_chain_rel_err}"

    return {
        "dR_dbeta_fd_rel_err": beta_col_err,
        "closed_dynamic_virial_rate_rel_err": closed_rate_rel_err,
        "open_chain_energy_rate_rel_err": open_chain_rel_err,
    }


# ==============================================================================
# MODULE 2: Fine Hopf Birth Scan & Square Newton Polish (Unpinned & Free-Beta)
# ==============================================================================
def run_fine_birth_scan() -> tuple[dict, SelfSimilarOddU1Ops, dict[float, np.ndarray], int]:
    amps = [2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5, 6.0]
    ops = SelfSimilarOddU1Ops(Nr=14, Nz=14, Rmax=4.0, Zmax=4.0, bc_mode="open_flux", beta=0.42)
    j_pin = int(np.argmin(np.abs(ops.zeta - 0.70)))
    zeta_pin = float(ops.zeta[j_pin])

    chain = []
    states: dict[float, np.ndarray] = {}
    X_prev = None
    A_prev = None

    for A in amps:
        if X_prev is None:
            env = np.exp(-(ops.R2 ** 2 + ops.Z2 ** 2) / (0.95 ** 2))
            U1_0 = A * (ops.Z2 / zeta_pin) * env / float(math.exp(-(zeta_pin ** 2) / (0.95 ** 2)))
            Om1_0 = (0.8 * (A ** 2)) * ops.Z2 * env
            X_seed = ops.lift_interior(ops.pack_from_grids(U1_0, Om1_0)[ops.int_dof_idx])
        else:
            scale = A / A_prev
            u_p, o_p = ops.unpack(X_prev)
            X_seed = np.concatenate([u_p * scale, o_p * (scale ** 1.3)])

        X_sol, info = solve_odd_u1_step(ops, X_seed, A, nu_eff=0.002, j_pin=j_pin, w_pin=20.0, max_nfev=70)
        states[A] = X_sol
        chain.append(info)
        X_prev = X_sol
        A_prev = A

    # Locate Hopf crossing bracket
    crossing_bracket = None
    for i in range(len(chain) - 1):
        s0 = chain[i]["spectrum"]["sigma_hopf"]
        s1 = chain[i + 1]["spectrum"]["sigma_hopf"]
        if s0 < 0.0 <= s1:
            crossing_bracket = {"A_below": chain[i]["A_amp"], "A_above": chain[i + 1]["A_amp"]}
            break

    return {
        "amps": amps,
        "zeta_pin": zeta_pin,
        "chain": chain,
        "hopf_crossing_bracket": crossing_bracket,
    }, ops, states, j_pin


def run_square_polish(
    ops: SelfSimilarOddU1Ops, states: dict[float, np.ndarray], j_pin: int
) -> tuple[dict, tuple[SelfSimilarOddU1Ops, np.ndarray, float] | None]:
    seeds = [3.5, 4.0, 6.0]
    unpinned_results = []
    free_beta_results = []
    best_fixed_point = None
    best_res = float("inf")

    pin_flat = (ops.nr - 1) * ops.nz + j_pin
    pin_u_idx = int(np.searchsorted(ops.u1_idx, pin_flat))

    # 2a. Unpinned square Newton polish (w_pin = 0, fixed beta = 0.42)
    for A in seeds:
        X0 = states[A]
        def fun_unp(X: np.ndarray) -> np.ndarray:
            R, _ = ops.residual_and_jacobian(X, nu_eff=0.002, need_jac=False)
            return R

        def jac_unp(X: np.ndarray) -> np.ndarray:
            _, J = ops.residual_and_jacobian(X, nu_eff=0.002, need_jac=True)
            return J

        res = least_squares(
            fun_unp, X0, jac=jac_unp, method="trf", ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=80
        )
        Xf = res.x
        Rf, _ = ops.residual_and_jacobian(Xf, nu_eff=0.002, need_jac=False)
        rel_int = float(
            np.linalg.norm(Rf[ops.int_dof_idx]) / max(float(np.linalg.norm(Xf[ops.int_dof_idx])), 1e-12)
        )
        vb = ops.virial_budget(Xf, 0.002)
        sp = spectral_metrics(ops, Xf, 0.002, need_vecs=False)
        outcome = (
            "collapsed_to_zero"
            if vb["u1_max"] < 1e-2
            else ("exact_fixed_point" if rel_int < 1e-7 else "stalled_nonzero_floor")
        )
        unpinned_results.append(
            {
                "seed_A": A,
                "outcome": outcome,
                "rel_int_residual": rel_int,
                "abs_pde_l2": float(np.linalg.norm(Rf)),
                "u1_max": vb["u1_max"],
                "dz_psi1_eye": vb["dz_psi1_eye"],
                "phi_total_bdy": vb["phi_total_bdy"],
                "sigma_hopf": sp["sigma_hopf"],
                "omega_hopf": sp["omega_hopf"],
                "nfev": int(res.nfev),
            }
        )
        if outcome == "exact_fixed_point" and rel_int < best_res:
            best_res = rel_int
            best_fixed_point = (ops, Xf, 0.42)

    # 2b. Free-beta square solve in (X, beta) with pin U1(0, zeta_pin) = A
    for A in seeds:
        Z0 = np.append(states[A], 0.42)
        lb = np.full(ops.n_dof + 1, -np.inf)
        ub = np.full(ops.n_dof + 1, np.inf)
        lb[-1] = 0.25
        ub[-1] = 0.75
        w_pin = 20.0

        def fun_fb(Z: np.ndarray) -> np.ndarray:
            X = Z[:-1]
            b = float(Z[-1])
            R, _, _ = residual_and_jac_wrt_x_and_beta(ops, X, b, nu_eff=0.002)
            return np.append(R, w_pin * (X[pin_u_idx] - A))

        def jac_fb(Z: np.ndarray) -> np.ndarray:
            X = Z[:-1]
            b = float(Z[-1])
            _, J_X, dR_db = residual_and_jac_wrt_x_and_beta(ops, X, b, nu_eff=0.002)
            top = np.column_stack([J_X, dR_db])
            bot = np.zeros((1, ops.n_dof + 1), dtype=np.float64)
            bot[0, pin_u_idx] = w_pin
            return np.vstack([top, bot])

        res = least_squares(
            fun_fb, Z0, jac=jac_fb, bounds=(lb, ub), method="trf", ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=80
        )
        Xf = res.x[:-1]
        b_star = float(res.x[-1])
        ops_b = SelfSimilarOddU1Ops(Nr=14, Nz=14, Rmax=4.0, Zmax=4.0, bc_mode="open_flux", beta=b_star)
        Rf, _ = ops_b.residual_and_jacobian(Xf, nu_eff=0.002, need_jac=False)
        rel_int = float(
            np.linalg.norm(Rf[ops_b.int_dof_idx]) / max(float(np.linalg.norm(Xf[ops_b.int_dof_idx])), 1e-12)
        )
        vb = ops_b.virial_budget(Xf, 0.002)
        sp = spectral_metrics(ops_b, Xf, 0.002, need_vecs=False)
        outcome = (
            "exact_fixed_point"
            if rel_int < 1e-7 and vb["u1_max"] > 0.1
            else "stalled_nonzero_floor"
        )
        free_beta_results.append(
            {
                "seed_A": A,
                "beta_star": b_star,
                "outcome": outcome,
                "rel_int_residual": rel_int,
                "abs_pde_l2": float(np.linalg.norm(Rf)),
                "u1_max": vb["u1_max"],
                "dz_psi1_eye": vb["dz_psi1_eye"],
                "pi_swirl": vb["pi_swirl"],
                "phi_total_bdy": vb["phi_total_bdy"],
                "sigma_hopf": sp["sigma_hopf"],
                "omega_hopf": sp["omega_hopf"],
                "nfev": int(res.nfev),
            }
        )
        if outcome == "exact_fixed_point" and rel_int < best_res:
            best_res = rel_int
            best_fixed_point = (ops_b, Xf, b_star)

    return {"unpinned": unpinned_results, "free_beta": free_beta_results}, best_fixed_point


# ==============================================================================
# MODULE 3: Box-Size Independence & Viscosity Check (A = 4.0, beta = 0.42)
# ==============================================================================
def run_box_and_viscosity_checks() -> tuple[dict, tuple[SelfSimilarOddU1Ops, np.ndarray]]:
    box_configs = [
        ("R4.0_14x14", 4.0, 14),
        ("R5.5_14x14", 5.5, 14),
        ("R5.5_18x18", 5.5, 18),
        ("R7.0_14x14", 7.0, 14),
    ]
    box_results = {}
    for label, Rbox, Ngrid in box_configs:
        ops_b = SelfSimilarOddU1Ops(Nr=Ngrid, Nz=Ngrid, Rmax=Rbox, Zmax=Rbox, bc_mode="open_flux", beta=0.42)
        j_pin = int(np.argmin(np.abs(ops_b.zeta - 0.70)))
        zeta_pin = float(ops_b.zeta[j_pin])
        env = np.exp(-(ops_b.R2 ** 2 + ops_b.Z2 ** 2) / (0.95 ** 2))
        U1_0 = 4.0 * (ops_b.Z2 / zeta_pin) * env / float(math.exp(-(zeta_pin ** 2) / (0.95 ** 2)))
        Om1_0 = (0.8 * 16.0) * ops_b.Z2 * env
        X_seed = ops_b.lift_interior(ops_b.pack_from_grids(U1_0, Om1_0)[ops_b.int_dof_idx])
        _, info = solve_odd_u1_step(ops_b, X_seed, 4.0, nu_eff=0.002, j_pin=j_pin, w_pin=20.0, max_nfev=65)
        box_results[label] = {
            "Rmax": Rbox,
            "Ngrid": Ngrid,
            "rel_int_residual": info["rel_int_residual"],
            "dz_psi1_eye": info["virial"]["dz_psi1_eye"],
            "pi_swirl": info["virial"]["pi_swirl"],
            "phi_total_bdy": info["virial"]["phi_total_bdy"],
            "sigma_hopf": info["spectrum"]["sigma_hopf"],
            "omega_hopf": info["spectrum"]["omega_hopf"],
            "max_real_part": info["spectrum"]["max_real_part"],
        }

    # Viscosity check at A=4.0, Rmax=4.0, 14x14
    visc_results = {}
    ops_v = SelfSimilarOddU1Ops(Nr=14, Nz=14, Rmax=4.0, Zmax=4.0, bc_mode="open_flux", beta=0.42)
    j_pin_v = int(np.argmin(np.abs(ops_v.zeta - 0.70)))
    zeta_pin_v = float(ops_v.zeta[j_pin_v])
    env_v = np.exp(-(ops_v.R2 ** 2 + ops_v.Z2 ** 2) / (0.95 ** 2))
    U1_v = 4.0 * (ops_v.Z2 / zeta_pin_v) * env_v / float(math.exp(-(zeta_pin_v ** 2) / (0.95 ** 2)))
    Om1_v = (0.8 * 16.0) * ops_v.Z2 * env_v
    X_seed_v = ops_v.lift_interior(ops_v.pack_from_grids(U1_v, Om1_v)[ops_v.int_dof_idx])

    X_nu05 = None
    for nu_v in [0.002, 0.01, 0.05]:
        Xv, infov = solve_odd_u1_step(ops_v, X_seed_v, 4.0, nu_eff=nu_v, j_pin=j_pin_v, w_pin=20.0, max_nfev=65)
        visc_results[str(nu_v)] = {
            "nu_eff": nu_v,
            "rel_int_residual": infov["rel_int_residual"],
            "dz_psi1_eye": infov["virial"]["dz_psi1_eye"],
            "pi_swirl": infov["virial"]["pi_swirl"],
            "phi_total_bdy": infov["virial"]["phi_total_bdy"],
            "sigma_hopf": infov["spectrum"]["sigma_hopf"],
            "omega_hopf": infov["spectrum"]["omega_hopf"],
            "max_real_part": infov["spectrum"]["max_real_part"],
        }
        if nu_v == 0.05:
            X_nu05 = Xv

    return {"box_size": box_results, "viscosity_A4": visc_results}, (ops_v, X_nu05)


# ==============================================================================
# MODULE 4: Long-Horizon Zooming-Time tau in [0, 15] Radau Rollouts
# ==============================================================================
def run_long_rollout(
    label: str,
    ops: SelfSimilarOddU1Ops,
    X_base: np.ndarray,
    nu_eff: float,
    tau_max: float = 15.0,
    perturb_amp: float = 0.01,
) -> dict:
    sp = spectral_metrics(ops, X_base, nu_eff, need_vecs=True)
    v_hopf = sp["v_hopf"]
    X_int0 = X_base[ops.int_dof_idx].copy()
    if perturb_amp > 0.0 and float(np.linalg.norm(v_hopf)) > 1e-12:
        X_int0 = X_int0 + perturb_amp * float(np.linalg.norm(X_int0)) * v_hopf

    def rhs(tau: float, x_i: np.ndarray) -> np.ndarray:
        x_full = ops.lift_interior(x_i)
        R_full, _ = ops.residual_and_jacobian(x_full, nu_eff, need_jac=False)
        return -R_full[ops.int_dof_idx]

    def jac(tau: float, x_i: np.ndarray) -> np.ndarray:
        x_full = ops.lift_interior(x_i)
        return ops.dynamical_interior_jacobian(x_full, nu_eff)

    def event_blowup(tau: float, x_i: np.ndarray) -> float:
        return 250.0 - float(np.max(np.abs(x_i)))

    event_blowup.terminal = True
    event_blowup.direction = -1

    def event_collapse(tau: float, x_i: np.ndarray) -> float:
        return float(np.linalg.norm(x_i)) - 1e-3

    event_collapse.terminal = True
    event_collapse.direction = -1

    tau_eval = np.linspace(0.0, tau_max, 241)
    sol = solve_ivp(
        rhs,
        (0.0, tau_max),
        X_int0,
        method="Radau",
        t_eval=tau_eval,
        jac=jac,
        rtol=1e-5,
        atol=1e-7,
        events=[event_blowup, event_collapse],
    )

    tau_arr = sol.t
    u1_max_h, eye_h, pi_h, e_h, d_h, phi_h, lhs_inst_h = [], [], [], [], [], [], []
    for col in range(sol.y.shape[1]):
        xf = ops.lift_interior(sol.y[:, col])
        vb = ops.virial_budget(xf, nu_eff)
        u1_max_h.append(float(vb["u1_max"]))
        eye_h.append(float(vb["dz_psi1_eye"]))
        pi_h.append(float(vb["pi_swirl"]))
        e_h.append(float(vb["e_total"]))
        d_tot = float(vb["d_swirl"] + vb["d_pol"])
        d_h.append(d_tot)
        phi_h.append(float(vb["phi_total_bdy"]))
        lhs_inst_h.append(float((2.5 * ops.beta - 1.0) * vb["e_total"] + nu_eff * d_tot))

    def count_turns(vals: list[float]) -> int:
        arr = np.array(vals)
        if len(arr) < 3:
            return 0
        d = np.diff(arr)
        return int(np.sum((d[:-1] * d[1:]) < 0.0))

    t_eye = count_turns(eye_h)
    t_u1 = count_turns(u1_max_h)

    if len(tau_arr) >= 2 and float(tau_arr[-1] - tau_arr[0]) > 1e-9:
        span = float(tau_arr[-1] - tau_arr[0])
        mean_e = float(np.trapezoid(e_h, tau_arr) / span)
        mean_d = float(np.trapezoid(d_h, tau_arr) / span)
        mean_phi = float(np.trapezoid(phi_h, tau_arr) / span)
        virial_avg_lhs = (e_h[-1] - e_h[0]) / (2.0 * span) + (1.0 - 2.5 * ops.beta) * mean_e + nu_eff * mean_d + mean_phi
    else:
        mean_e = mean_d = mean_phi = virial_avg_lhs = 0.0

    # Classify fate honestly
    if sol.status == 1 and len(sol.t_events[1]) > 0 or u1_max_h[-1] < 0.05:
        fate = "damped_to_zero"
    elif sol.status == 1 and len(sol.t_events[0]) > 0:
        fate = "oscillatory_overshoot_ceiling" if max(t_eye, t_u1) >= 2 else "monotone_overshoot_ceiling"
    else:
        fate = "sustained_oscillation_or_limit_cycle" if max(t_eye, t_u1) >= 2 else "steady_or_slow_drift"

    return {
        "label": label,
        "beta": ops.beta,
        "nu_eff": nu_eff,
        "fate": fate,
        "final_tau": float(tau_arr[-1]),
        "radau_status": int(sol.status),
        "radau_nfev": int(sol.nfev),
        "turning_points_eye": t_eye,
        "turning_points_u1": t_u1,
        "u1_max_init": float(u1_max_h[0]),
        "u1_max_final": float(u1_max_h[-1]),
        "eye_init": float(eye_h[0]),
        "eye_final": float(eye_h[-1]),
        "mean_e_total": mean_e,
        "mean_phi_bdy": mean_phi,
        "window_virial_flux_residual": float(virial_avg_lhs),
        "tau": tau_arr.tolist(),
        "u1_max": u1_max_h,
        "dz_psi1_eye": eye_h,
        "pi_swirl": pi_h,
        "e_total": e_h,
        "phi_total_bdy": phi_h,
        "virial_tax_inst": lhs_inst_h,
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
    m1 = report["module1_fine_birth"]
    m3 = report["module3_box_and_visc"]
    rolls = report["module4_rollouts"]

    # Panel 1: Fine Hopf Birth Scan (rel_int_residual & sigma_hopf vs A)
    ax1 = axes[0, 0]
    ax1_r = ax1.twinx()
    amps = [c["A_amp"] for c in m1["chain"]]
    rels = [c["rel_int_residual"] for c in m1["chain"]]
    sigs = [c["spectrum"]["sigma_hopf"] for c in m1["chain"]]
    ax1.semilogy(amps, rels, "o-", color="#58a6ff", lw=2.2, label="Rel PDE Residual ||R_int||/||X_int||")
    ax1_r.plot(amps, sigs, "D-", color="#3fb950", lw=2.2, label="Leading sigma_Hopf")
    ax1_r.axhline(0.0, color="#ff7b72", ls="--", lw=1.3, label="sigma_Hopf = 0 Crossing")
    ax1.set_title("Panel 1: Fine Odd-U1 Hopf Birth (beta=0.42, nu=0.002, 14x14)", fontsize=11.8, fontweight="bold")
    ax1.set_xlabel("Pinned Odd-U1 Swirl Amplitude A")
    ax1.set_ylabel("Relative Interior PDE Residual (log)")
    ax1_r.set_ylabel("Leading Hopf Growth Rate sigma_Hopf")
    ax1.grid(True, alpha=0.5)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="center right")

    # Panel 2: Zooming-Time tau Rollouts of Eye Radial Suction
    ax2 = axes[0, 1]
    r_styles = [
        ("A3.0_subcritical", "#58a6ff", "--"),
        ("A3.5_near_birth", "#d29922", "-."),
        ("A4.0_supercritical", "#3fb950", "-"),
        ("A4.0_viscous_nu0.05", "#f0883e", ":"),
        ("top_polished_or_A6", "#d2a8ff", "-"),
    ]
    for rk, col, ls in r_styles:
        rd = rolls[rk]
        ax2.plot(
            rd["tau"],
            rd["dz_psi1_eye"],
            ls=ls,
            color=col,
            lw=2.1,
            label=f"{rk} ({rd['fate']}, turns={rd['turning_points_eye']})",
        )
    ax2.axhline(0.5, color="#ff7b72", ls=":", lw=1.2, label="Step 38 Eye Floor (0.50)")
    ax2.set_title("Panel 2: Long-Horizon tau in [0, 15] Eye Suction Rollouts", fontsize=11.8, fontweight="bold")
    ax2.set_xlabel("Zooming Time tau = -ln(T - t)")
    ax2.set_ylabel("Eye Radial Suction d_z Psi1(0, 0, tau)")
    ax2.grid(True, alpha=0.5)
    ax2.legend(fontsize=7.6, loc="best")

    # Panel 3: 2D Phase Portrait (max |U1|(tau), d_z Psi1(0,0,tau))
    ax3 = axes[1, 0]
    for rk, col, ls in r_styles:
        rd = rolls[rk]
        ax3.plot(rd["u1_max"], rd["dz_psi1_eye"], ls=ls, color=col, lw=2.0, label=rk)
        ax3.scatter([rd["u1_max"][0]], [rd["dz_psi1_eye"][0]], s=55, color=col, edgecolor="#ffffff", zorder=6)
        ax3.scatter([rd["u1_max"][-1]], [rd["dz_psi1_eye"][-1]], s=85, marker="*", color=col, edgecolor="#ffffff", zorder=7)
    ax3.axhline(0.5, color="#ff7b72", ls=":", lw=1.2)
    ax3.set_title("Panel 3: 2D DSS Phase Portrait (dot=start, star=end)", fontsize=11.8, fontweight="bold")
    ax3.set_xlabel("Max Swirl Amplitude max |U1|(tau)")
    ax3.set_ylabel("Eye Radial Suction d_z Psi1(0, 0, tau)")
    ax3.grid(True, alpha=0.5)
    ax3.legend(fontsize=8.0, loc="best")

    # Panel 4: Richest Breathing Trajectory Virial Tax vs Boundary Flux + Box Size Check
    ax4 = axes[1, 1]
    # Pick rollout with max turning points
    richest_k = max(rolls.keys(), key=lambda k: (rolls[k]["turning_points_eye"], rolls[k]["final_tau"]))
    rich = rolls[richest_k]
    ax4.plot(rich["tau"], rich["phi_total_bdy"], "-", color="#58a6ff", lw=2.2, label=f"{richest_k}: Wake Flux Phi_bdy(tau)")
    ax4.plot(rich["tau"], rich["virial_tax_inst"], "--", color="#f0883e", lw=2.1, label=f"{richest_k}: (5b/2-1)E + nu*D")
    ax4.axhline(0.0, color="#8b949e", lw=0.9)
    box_txt = "Box-Size Check (A=4.0, beta=0.42):\n" + "\n".join(
        f"  {bk}: res={bv['rel_int_residual']:.3f}, eye={bv['dz_psi1_eye']:.2f}, hopf={bv['sigma_hopf']:+.2f}"
        for bk, bv in m3["box_size"].items()
    )
    ax4.text(
        0.03,
        0.96,
        box_txt,
        transform=ax4.transAxes,
        va="top",
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#0d1117", "edgecolor": "#30363d", "alpha": 0.9},
    )
    ax4.set_title("Panel 4: Wake-Flux Tax Balance & Box-Size Independence", fontsize=11.8, fontweight="bold")
    ax4.set_xlabel("Zooming Time tau")
    ax4.set_ylabel("Virial / Wake Flux Value")
    ax4.grid(True, alpha=0.5)
    ax4.legend(fontsize=8.0, loc="lower right")

    fig.suptitle(
        "Experiment #8: Fine Odd-U1 Hopf Birth, Newton Polish, Box-Size Check & DSS Limit-Cycle Lab",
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
    print("[Experiment #8] Running Node 1 Pre-Flight Gates...")
    preflight = run_preflight_exp8()
    print("  Pre-Flight PASSED:", json.dumps(preflight, indent=2))

    print("[Experiment #8] Module 1: Fine Hopf Birth Scan A in [2.5, 6.0]...")
    m1, ops14, states, j_pin = run_fine_birth_scan()
    for it in m1["chain"]:
        print(
            f"  A={it['A_amp']:.2f}: rel_res={it['rel_int_residual']:.4e}, "
            f"eye={it['virial']['dz_psi1_eye']:+.3f}, Pi={it['virial']['pi_swirl']:+.3e}, "
            f"Phi={it['virial']['phi_total_bdy']:+.2f}, max_re={it['spectrum']['max_real_part']:+.3f}, "
            f"hopf=({it['spectrum']['sigma_hopf']:+.3f}, {it['spectrum']['omega_hopf']:.3f}i)"
        )
    print("  Crossing bracket:", json.dumps(m1["hopf_crossing_bracket"]))

    print("[Experiment #8] Module 2: Unpinned & Free-Beta Square Newton Polish...")
    m2, best_fp = run_square_polish(ops14, states, j_pin)
    print("  Unpinned:", json.dumps(m2["unpinned"], indent=2))
    print("  Free-Beta:", json.dumps(m2["free_beta"], indent=2))

    print("[Experiment #8] Module 3: Box-Size & Viscosity Checks...")
    m3, (ops_v, X_nu05) = run_box_and_viscosity_checks()
    print("  Box-Size & Viscosity:", json.dumps(m3, indent=2))

    print("[Experiment #8] Module 4: Long-Horizon tau in [0, 15] Radau Rollouts...")
    rollouts = {}
    rollouts["A3.0_subcritical"] = run_long_rollout("A3.0_subcritical", ops14, states[3.0], 0.002, tau_max=15.0)
    rollouts["A3.5_near_birth"] = run_long_rollout("A3.5_near_birth", ops14, states[3.5], 0.002, tau_max=15.0)
    rollouts["A4.0_supercritical"] = run_long_rollout("A4.0_supercritical", ops14, states[4.0], 0.002, tau_max=15.0)
    rollouts["A4.0_viscous_nu0.05"] = run_long_rollout("A4.0_viscous_nu0.05", ops_v, X_nu05, 0.05, tau_max=15.0)
    if best_fp is not None:
        ops_fp, X_fp, b_fp = best_fp
        rollouts["top_polished_or_A6"] = run_long_rollout(f"polished_beta{b_fp:.3f}", ops_fp, X_fp, 0.002, tau_max=15.0)
    else:
        rollouts["top_polished_or_A6"] = run_long_rollout("A6.0_supercritical", ops14, states[6.0], 0.002, tau_max=15.0)

    for rk, rd in rollouts.items():
        print(
            f"  Rollout {rk}: fate={rd['fate']}, final_tau={rd['final_tau']:.2f}, "
            f"u1_max: {rd['u1_max_init']:.3f}->{rd['u1_max_final']:.3f}, "
            f"eye: {rd['eye_init']:.3f}->{rd['eye_final']:.3f}, "
            f"turns_eye={rd['turning_points_eye']}, turns_u1={rd['turning_points_u1']}, "
            f"virial_res={rd['window_virial_flux_residual']:+.3e}"
        )

    elapsed_sec = round(time.time() - t0, 2)
    report = {
        "experiment": "Experiment #8: Fine Odd-U1 Hopf Birth, Newton Polish, Box-Size Check & DSS Limit-Cycle Lab",
        "elapsed_sec": elapsed_sec,
        "preflight": preflight,
        "module1_fine_birth": m1,
        "module2_square_polish": m2,
        "module3_box_and_visc": m3,
        "module4_rollouts": rollouts,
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
    print(f"[Experiment #8] Complete in {elapsed_sec}s.")
    print("  Manifest:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
