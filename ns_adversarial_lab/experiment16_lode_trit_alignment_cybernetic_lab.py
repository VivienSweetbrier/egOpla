"""
Experiment #16: Balanced-Ternary Lode Trits (+1 Pinch / 0 Wait / -1 Sheet),
Vorticity-Strain Alignment Cosines & Cybernetic Feedback Ratio on T^3.

Tests Step 44 (DeviatoricVonMisesTrescaLodeAndSaddleFeedbackObstruction.lean) in
live 3D Navier-Stokes (N = 48^3 sweep -> eval_grid = Grid3D(64), nu = 0.002, T = 0.18)
+ N = 64^3 verification on `k4_unbalanced_124`:
  1. k4_unbalanced_124   : (1, 2, 4) -> (-3, +1, +2, +1, -4, +2), sigma = 0.036
  2. k4_balanced_224     : (2, 2, 4) -> (-2,  0, +2, +2, -4, +2), sigma = 0.036
  3. trefoil_knot_bundle : (2, 3) knotted vortex bundle

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero modifications to
    solver_3d.py, bsar/hypercube.py, syllabus_of_errors.py, Lean modules, or Exps #1-#15.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

BSAR_ROOT = Path(r"C:\Users\Vivian\Desktop\DreamLLM\bsa-r")
LOCUS_DIR = Path(r"C:\Users\Vivian\Desktop\DreamLLM\locus_solum")
for p in (str(BSAR_ROOT), str(LOCUS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bsar.hypercube import BsaRHypercubeCompiler, LuaDynamicRecord  # noqa: E402
from experiment6_self_similar_hopf_lab import sha256_file  # noqa: E402
from experiment12_stretch_twist_fold_hydra_lab import build_hydra_ic  # noqa: E402
from experiment15_unbalanced_k4_tetrahedron_lab import (  # noqa: E402
    EDGE_DEFS,
    SCENARIO_FLUXES,
    TETRA_VERTS,
    build_k4_tetrahedron_ic,
)
from solver_3d import (  # noqa: E402
    TWO_PI,
    Grid3D,
    enforce_real_divfree,
    ifft_norm,
    pad_spectrum,
    rhs_real_ns,
    spectral_scalars,
)

LAB_DIR = BSAR_ROOT / "ns_adversarial_lab"
ARTIFACT_DIR = Path(
    r"C:\Users\Vivian\.gemini\antigravity\brain\e8ead93c-8128-4b1a-ae70-fa039e6dbda0"
)
SCRIPT_PATH = LAB_DIR / "experiment16_lode_trit_alignment_cybernetic_lab.py"
PNG_PATH = LAB_DIR / "experiment16_lode_trit_alignment_cybernetic.png"
ARTIFACT_PNG_PATH = ARTIFACT_DIR / "experiment16_lode_trit_alignment_cybernetic.png"
REPORT_PATH = LAB_DIR / "experiment16_report.json"
MANIFEST_PATH = LAB_DIR / "experiment16_manifest.json"

SQRT_2_3 = math.sqrt(2.0 / 3.0)
INV_SQRT_6 = 1.0 / math.sqrt(6.0)
TRIT_NEUTRAL_BAND = 0.20


# ==============================================================================
# MODULE 1: Exact Fourier Rate-of-Strain Tensor, Betchov & Eigen-Analysis
# ==============================================================================
def compute_strain_and_vorticity_fields(
    grid: Grid3D, u_hat: np.ndarray, eval_grid: Grid3D
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Pad u_hat to eval_grid and compute real-space vorticity & symmetric strain S_ij."""
    pu = pad_spectrum(grid, u_hat, eval_grid)
    omega_hat = np.cross(eval_grid.ik, pu, axis=0)
    om = ifft_norm(eval_grid, omega_hat)

    ik = eval_grid.ik
    s00 = ifft_norm(eval_grid, ik[0] * pu[0])
    s11 = ifft_norm(eval_grid, ik[1] * pu[1])
    s22 = ifft_norm(eval_grid, ik[2] * pu[2])
    s01 = ifft_norm(eval_grid, 0.5 * (ik[1] * pu[0] + ik[0] * pu[1]))
    s02 = ifft_norm(eval_grid, 0.5 * (ik[2] * pu[0] + ik[0] * pu[2]))
    s12 = ifft_norm(eval_grid, 0.5 * (ik[2] * pu[1] + ik[1] * pu[2]))
    S6 = {"00": s00, "11": s11, "22": s22, "01": s01, "02": s02, "12": s12}
    return om, S6


def _classify_trit(lode_val: float) -> str:
    if lode_val > TRIT_NEUTRAL_BAND:
        return "+1_PINCH"
    if lode_val < -TRIT_NEUTRAL_BAND:
        return "-1_SHEET"
    return "0_WAIT"


def analyze_deviatoric_core(
    om: np.ndarray,
    S6: dict[str, np.ndarray],
    nu: float,
    Omega: float,
    P: float,
    core_thresh: float = 0.25,
) -> dict[str, Any]:
    """Compute global Betchov balance, core eigh, balanced-ternary Lode trits & cyber ratios."""
    s00, s11, s22 = S6["00"], S6["11"], S6["22"]
    s01, s02, s12 = S6["01"], S6["02"], S6["12"]
    wx, wy, wz = om[0], om[1], om[2]

    om2 = wx * wx + wy * wy + wz * wz
    om_abs = np.sqrt(om2)
    om_inf = float(np.max(om_abs))
    peak_flat = int(np.argmax(om_abs))
    peak_idx = np.unravel_index(peak_flat, om_abs.shape)

    om_S_om = (
        s00 * wx * wx
        + s11 * wy * wy
        + s22 * wz * wz
        + 2.0 * (s01 * wx * wy + s02 * wx * wz + s12 * wy * wz)
    )
    det_S = (
        s00 * (s11 * s22 - s12 * s12)
        - s01 * (s01 * s22 - s12 * s02)
        + s02 * (s01 * s12 - s11 * s02)
    )
    I_stretch = float(np.mean(om_S_om))
    I_betchov_rhs = float(-4.0 * np.mean(det_S))
    betchov_rel_err = abs(I_stretch - I_betchov_rhs) / max(
        abs(I_stretch), abs(I_betchov_rhs), 1e-12
    )

    core_mask = om_abs >= core_thresh * max(om_inf, 1e-30)
    core_mask[peak_idx] = True

    c_idx = np.argwhere(core_mask)
    peak_pos_in_core = int(
        np.nonzero(
            (c_idx[:, 0] == peak_idx[0])
            & (c_idx[:, 1] == peak_idx[1])
            & (c_idx[:, 2] == peak_idx[2])
        )[0][0]
    )

    m00, m11, m22 = s00[core_mask], s11[core_mask], s22[core_mask]
    m01, m02, m12 = s01[core_mask], s02[core_mask], s12[core_mask]
    M = len(m00)
    S_mat = np.empty((M, 3, 3), dtype=np.float64)
    S_mat[:, 0, 0] = m00
    S_mat[:, 1, 1] = m11
    S_mat[:, 2, 2] = m22
    S_mat[:, 0, 1] = S_mat[:, 1, 0] = m01
    S_mat[:, 0, 2] = S_mat[:, 2, 0] = m02
    S_mat[:, 1, 2] = S_mat[:, 2, 1] = m12

    vals, vecs = np.linalg.eigh(S_mat)  # ascending
    vals = vals[:, ::-1]  # lam1 >= lam2 >= lam3
    vecs = vecs[:, :, ::-1]  # e1, e2, e3

    l1, l2, l3 = vals[:, 0], vals[:, 1], vals[:, 2]
    norm_sq = l1 * l1 + l2 * l2 + l3 * l3
    norm_S = np.sqrt(np.maximum(norm_sq, 1e-30))
    det_eig = l1 * l2 * l3

    # Step 44 exact algebraic checks across all M core voxels
    max_trace_rel = float(np.max(np.abs(l1 + l2 + l3) / np.maximum(norm_S, 1e-12)))
    assert max_trace_rel < 1e-10, f"Trace-free check failed: {max_trace_rel}"

    von_mises = math.sqrt(1.5) * norm_S
    tresca = 0.5 * (l1 - l3)
    vm_scale = max(float(np.max(von_mises)), 1e-12)
    hex_upper_min = float(np.min(2.0 * tresca - von_mises))
    hex_lower_min = float(np.min(von_mises - math.sqrt(3.0) * tresca))
    assert hex_upper_min >= -1e-9 * vm_scale, f"Hexagon upper failed: {hex_upper_min}"
    assert hex_lower_min >= -1e-9 * vm_scale, f"Hexagon lower failed: {hex_lower_min}"

    sos_lhs = norm_sq ** 3 - 54.0 * (det_eig ** 2)
    sos_rhs = 2.0 * ((l1 - l2) ** 2) * ((l2 - l3) ** 2) * ((l3 - l1) ** 2)
    max_sos_rel = float(np.max(np.abs(sos_lhs - sos_rhs) / np.maximum(norm_sq ** 3, 1e-12)))
    assert max_sos_rel < 1e-9, f"Step 44 SOS residual failed: {max_sos_rel}"

    # Balanced-ternary Lode trit field L in [-1, +1]
    lode = np.clip(3.0 * math.sqrt(6.0) * det_eig / np.maximum(norm_S ** 3, 1e-30), -1.0, 1.0)
    f_plus = float(np.mean(lode > TRIT_NEUTRAL_BAND))
    f_wait = float(np.mean(np.abs(lode) <= TRIT_NEUTRAL_BAND))
    f_minus = float(np.mean(lode < -TRIT_NEUTRAL_BAND))

    w_core = om2[core_mask]
    w_sum = max(float(np.sum(w_core)), 1e-30)
    w_f_plus = float(np.sum(w_core[lode > TRIT_NEUTRAL_BAND]) / w_sum)
    w_f_wait = float(np.sum(w_core[np.abs(lode) <= TRIT_NEUTRAL_BAND]) / w_sum)
    w_f_minus = float(np.sum(w_core[lode < -TRIT_NEUTRAL_BAND]) / w_sum)
    w_mean_L = float(np.sum(w_core * lode) / w_sum)

    # Vorticity unit direction & alignment cosines |w_hat . e_i|
    om_c = np.stack([wx[core_mask], wy[core_mask], wz[core_mask]], axis=1)
    om_c_norm = np.maximum(om_abs[core_mask][:, None], 1e-30)
    w_hat = om_c / om_c_norm
    c1 = np.abs(np.sum(w_hat * vecs[:, :, 0], axis=1))
    c2 = np.abs(np.sum(w_hat * vecs[:, :, 1], axis=1))
    c3 = np.abs(np.sum(w_hat * vecs[:, :, 2], axis=1))

    mean_c1 = float(np.sum(w_core * c1) / w_sum)
    mean_c2 = float(np.sum(w_core * c2) / w_sum)
    mean_c3 = float(np.sum(w_core * c3) / w_sum)
    dom_axis = max(("e1", mean_c1), ("e2", mean_c2), ("e3", mean_c3), key=lambda kv: kv[1])[0]

    # Normalized stretching efficiency alpha_eff = (w_hat^T S w_hat) / ||S||_F
    stretch_c = om_S_om[core_mask] / np.maximum(w_core, 1e-30)
    alpha_eff = stretch_c / norm_S
    mean_alpha_eff = float(np.sum(w_core * alpha_eff) / w_sum)

    # Peak voxel quantities (where "latent uniaxial pinch" would hide!)
    l_peak = float(lode[peak_pos_in_core])
    peak_trit = _classify_trit(l_peak)
    peak_c1 = float(c1[peak_pos_in_core])
    peak_c2 = float(c2[peak_pos_in_core])
    peak_c3 = float(c3[peak_pos_in_core])
    peak_alpha_eff = float(alpha_eff[peak_pos_in_core])
    peak_norm_S = float(norm_S[peak_pos_in_core])
    peak_vm = float(von_mises[peak_pos_in_core])
    peak_tresca = float(tresca[peak_pos_in_core])
    peak_stretch = float(stretch_c[peak_pos_in_core])

    # Cybernetic Feedback Ratio G_cyber (Step 44 Theorem 8)
    k_eff_sq = P / max(Omega, 1e-30)
    diss_rate = nu * k_eff_sq
    G_global = I_stretch / max(nu * P, 1e-30)
    G_peak = peak_stretch / max(diss_rate, 1e-30)
    G_peak_step44_upper = (SQRT_2_3 * peak_norm_S) / max(diss_rate, 1e-30)

    return {
        "n_core_voxels": M,
        "omega_inf": om_inf,
        "I_stretch": I_stretch,
        "I_betchov_rhs": I_betchov_rhs,
        "betchov_rel_err": betchov_rel_err,
        "step44_checks": {
            "max_trace_rel": max_trace_rel,
            "hex_upper_min": hex_upper_min,
            "hex_lower_min": hex_lower_min,
            "max_sos_rel": max_sos_rel,
        },
        "lode_trit": {
            "f_plus": f_plus,
            "f_wait": f_wait,
            "f_minus": f_minus,
            "w_f_plus": w_f_plus,
            "w_f_wait": w_f_wait,
            "w_f_minus": w_f_minus,
            "w_mean_L": w_mean_L,
            "peak_L": l_peak,
            "peak_trit": peak_trit,
        },
        "alignment": {
            "mean_c1": mean_c1,
            "mean_c2": mean_c2,
            "mean_c3": mean_c3,
            "dominant_axis": dom_axis,
            "peak_c1": peak_c1,
            "peak_c2": peak_c2,
            "peak_c3": peak_c3,
            "mean_alpha_eff": mean_alpha_eff,
            "peak_alpha_eff": peak_alpha_eff,
        },
        "cybernetic": {
            "k_eff_sq": k_eff_sq,
            "diss_rate": diss_rate,
            "peak_norm_S": peak_norm_S,
            "peak_von_mises": peak_vm,
            "peak_tresca": peak_tresca,
            "peak_stretch": peak_stretch,
            "G_global": G_global,
            "G_peak": G_peak,
            "G_peak_step44_upper": G_peak_step44_upper,
            "cyber_regime": "CONTRACT_LE1" if G_global <= 1.0 else "AMPLIFY_GT1",
        },
    }


def probe_k4_midpoint_lode(
    eval_grid: Grid3D, om: np.ndarray, S6: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    """Sample Lode trit, alignment cosines, and alpha_eff at the 6 K4 tetrahedral edge midpoints."""
    N = eval_grid.N
    mids = np.stack([0.5 * (TETRA_VERTS[u] + TETRA_VERTS[v]) for _, u, v in EDGE_DEFS], axis=0)
    coords = (mids * N).T  # shape (3, 6)

    wx = ndimage.map_coordinates(om[0], coords, order=1, mode="wrap")
    wy = ndimage.map_coordinates(om[1], coords, order=1, mode="wrap")
    wz = ndimage.map_coordinates(om[2], coords, order=1, mode="wrap")
    s00 = ndimage.map_coordinates(S6["00"], coords, order=1, mode="wrap")
    s11 = ndimage.map_coordinates(S6["11"], coords, order=1, mode="wrap")
    s22 = ndimage.map_coordinates(S6["22"], coords, order=1, mode="wrap")
    s01 = ndimage.map_coordinates(S6["01"], coords, order=1, mode="wrap")
    s02 = ndimage.map_coordinates(S6["02"], coords, order=1, mode="wrap")
    s12 = ndimage.map_coordinates(S6["12"], coords, order=1, mode="wrap")

    out: dict[str, dict[str, float]] = {}
    for idx, (ename, _, _) in enumerate(EDGE_DEFS):
        S_e = np.array(
            [
                [s00[idx], s01[idx], s02[idx]],
                [s01[idx], s11[idx], s12[idx]],
                [s02[idx], s12[idx], s22[idx]],
            ],
            dtype=np.float64,
        )
        vals, vecs = np.linalg.eigh(S_e)
        vals = vals[::-1]
        vecs = vecs[:, ::-1]
        norm_s = float(np.sqrt(max(float(np.sum(vals * vals)), 1e-30)))
        det_e = float(vals[0] * vals[1] * vals[2])
        lode_e = float(np.clip(3.0 * math.sqrt(6.0) * det_e / max(norm_s ** 3, 1e-30), -1.0, 1.0))

        w_vec = np.array([wx[idx], wy[idx], wz[idx]], dtype=np.float64)
        w_mag = float(np.linalg.norm(w_vec))
        w_hat = w_vec / max(w_mag, 1e-30)
        c1 = abs(float(np.dot(w_hat, vecs[:, 0])))
        c2 = abs(float(np.dot(w_hat, vecs[:, 1])))
        c3 = abs(float(np.dot(w_hat, vecs[:, 2])))
        alpha_e = float((w_hat @ S_e @ w_hat) / max(norm_s, 1e-30))
        out[ename] = {
            "L": lode_e,
            "c1": c1,
            "c2": c2,
            "c3": c3,
            "alpha_eff": alpha_e,
            "norm_S": norm_s,
            "om_mag": w_mag,
        }
    return out


# ==============================================================================
# MODULE 2: Node 1 Pre-Flight Gates
# ==============================================================================
def run_preflight_exp16(eval_grid: Grid3D) -> dict[str, Any]:
    g48 = Grid3D(48)
    g96 = Grid3D(96)
    u0 = build_k4_tetrahedron_ic(g48, *SCENARIO_FLUXES["k4_unbalanced_124"], sigma=0.036, target_omega=350.0)
    sc0 = spectral_scalars(g48, u0, nu=0.002)

    om96, S96 = compute_strain_and_vorticity_fields(g48, u0, g96)
    res96 = analyze_deviatoric_core(om96, S96, nu=0.002, Omega=sc0["Omega"], P=sc0["P"])
    assert res96["betchov_rel_err"] < 1e-6, (
        f"Betchov 96^3 check failed: {res96['betchov_rel_err']}"
    )

    om64, S64 = compute_strain_and_vorticity_fields(g48, u0, eval_grid)
    res64 = analyze_deviatoric_core(om64, S64, nu=0.002, Omega=sc0["Omega"], P=sc0["P"])

    comp = BsaRHypercubeCompiler(
        axes=("scenario", "peak_trit", "dominant_axis", "cyber_regime"), name="exp16_pre"
    )
    comp.register(
        LuaDynamicRecord(record_id="pre_0").add_cell(
            coords={
                "scenario": "k4_unbalanced_124",
                "peak_trit": res64["lode_trit"]["peak_trit"],
                "dominant_axis": res64["alignment"]["dominant_axis"],
                "cyber_regime": res64["cybernetic"]["cyber_regime"],
            },
            weight=float(res64["cybernetic"]["G_global"]),
            cluster_id="pre_0",
        )
    )
    pre_slab = comp.compile_three_pass()
    assert len(pre_slab["rats_sha256"]) == 64

    return {
        "betchov_96_rel_err": res96["betchov_rel_err"],
        "betchov_64_rel_err": res64["betchov_rel_err"],
        "step44_96_checks": res96["step44_checks"],
        "preflight_bsar_rats_sha256": pre_slab["rats_sha256"],
    }


# ==============================================================================
# MODULE 3: 3D Evolution Runner
# ==============================================================================
def run_scenario_exp16(
    grid: Grid3D,
    eval_grid: Grid3D,
    scenario: str,
    nu: float = 0.002,
    T: float = 0.18,
    n_samples: int = 8,
    cfl: float = 0.45,
    dt_max: float = 0.005,
) -> dict[str, Any]:
    t0_wall = time.perf_counter()
    if scenario in SCENARIO_FLUXES:
        u_hat = build_k4_tetrahedron_ic(grid, *SCENARIO_FLUXES[scenario], sigma=0.036, target_omega=350.0)
    else:
        u_hat = build_hydra_ic(grid, scenario, target_omega=350.0)

    k2_visc = (TWO_PI ** 2) * nu * grid.k2
    s0 = spectral_scalars(grid, u_hat, nu=nu)
    E0 = s0["E"]
    prev_om = s0["Omega"]
    int_om = 0.0
    max_tail = s0["tail_enstrophy_frac"]

    sample_times = np.linspace(0.0, T, n_samples + 1)
    checkpoints: list[dict[str, Any]] = []

    def record_checkpoint(t_val: float, sc_dict: dict[str, float]) -> None:
        om64, S64 = compute_strain_and_vorticity_fields(grid, u_hat, eval_grid)
        core = analyze_deviatoric_core(om64, S64, nu=nu, Omega=sc_dict["Omega"], P=sc_dict["P"])
        edge_lode = probe_k4_midpoint_lode(eval_grid, om64, S64) if scenario in SCENARIO_FLUXES else None
        checkpoints.append(
            {
                "step_idx": len(checkpoints),
                "t": t_val,
                "E": sc_dict["E"],
                "Omega": sc_dict["Omega"],
                "P": sc_dict["P"],
                "core": core,
                "edge_lode": edge_lode,
            }
        )

    record_checkpoint(0.0, s0)

    next_idx = 1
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
        int_om += 0.5 * (prev_om + sc["Omega"]) * dt
        prev_om = sc["Omega"]
        if sc["tail_enstrophy_frac"] > max_tail:
            max_tail = sc["tail_enstrophy_frac"]

        if next_idx < len(sample_times) and abs(t - sample_times[next_idx]) <= 1e-11:
            record_checkpoint(t, sc)
            next_idx += 1

    u_hat = enforce_real_divfree(grid, u_hat)
    s_fin = spectral_scalars(grid, u_hat, nu=nu)
    leray_err = abs(s_fin["E"] + nu * int_om - E0) / max(E0, 1e-30)

    return {
        "scenario": scenario,
        "N": grid.N,
        "nu": nu,
        "T": T,
        "steps": step,
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "leray_hopf_rel_err": leray_err,
        "max_tail_enstrophy_frac": max_tail,
        "max_betchov_rel_err": max(c["core"]["betchov_rel_err"] for c in checkpoints),
        "max_G_global": max(c["core"]["cybernetic"]["G_global"] for c in checkpoints),
        "min_G_global": min(c["core"]["cybernetic"]["G_global"] for c in checkpoints),
        "max_G_peak": max(c["core"]["cybernetic"]["G_peak"] for c in checkpoints),
        "final_dominant_axis": checkpoints[-1]["core"]["alignment"]["dominant_axis"],
        "e2_dom_count": sum(1 for c in checkpoints if c["core"]["alignment"]["dominant_axis"] == "e2"),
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

    fig, axes = plt.subplots(2, 2, figsize=(16.2, 11.6), dpi=160)
    sw = report["sweep_N48_nu002"]
    res64 = report["verify_N64_nu002"]

    sc_styles = [
        ("k4_unbalanced_124", "Unbalanced K4 (1,2,4)", "#f85149"),
        ("k4_balanced_224", "Wheatstone Balanced (2,2,4)", "#58a6ff"),
        ("trefoil_knot_bundle", "Trefoil (2,3) Knot", "#bc8cff"),
    ]

    # Panel 1: Balanced-Ternary Lode Trit Fractions (+1 Pinch / 0 Wait / -1 Sheet) on k4_unbalanced_124
    ax1 = axes[0, 0]
    ax1_r = ax1.twinx()
    cps_u = sw["k4_unbalanced_124"]["checkpoints"]
    ts_u = [c["t"] for c in cps_u]
    fp = [c["core"]["lode_trit"]["w_f_plus"] for c in cps_u]
    fw = [c["core"]["lode_trit"]["w_f_wait"] for c in cps_u]
    fm = [c["core"]["lode_trit"]["w_f_minus"] for c in cps_u]
    wL = [c["core"]["lode_trit"]["w_mean_L"] for c in cps_u]
    pL = [c["core"]["lode_trit"]["peak_L"] for c in cps_u]
    cps64 = res64["checkpoints"]
    wL64 = [c["core"]["lode_trit"]["w_mean_L"] for c in cps64]

    ax1.stackplot(
        ts_u, fm, fw, fp,
        labels=["-1 Sheet (L < -0.2)", "0 Wait (|L| <= 0.2)", "+1 Pinch (L > 0.2)"],
        colors=["#1f6feb", "#d29922", "#f85149"],
        alpha=0.35,
    )
    ax1_r.plot(ts_u, wL, "o-", color="#ffffff", lw=2.3, ms=5.2, label="Weighted mean L (48^3)")
    ax1_r.plot([c["t"] for c in cps64], wL64, "D:", color="#79c0ff", lw=1.7, ms=4.5, label="Weighted mean L (64^3)")
    ax1_r.plot(ts_u, pL, "^--", color="#ffa657", lw=1.8, ms=5.0, label="Peak-voxel L(x*) (48^3)")
    ax1_r.axhline(0.0, color="#8b949e", ls=":", lw=1.1)
    ax1.set_ylim(0.0, 1.0)
    ax1_r.set_ylim(-1.05, 1.05)
    ax1.set_title("Panel 1: Balanced-Ternary Lode Trits (+1 / 0 / -1) on Unbalanced K4 (1,2,4)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Physical Time t")
    ax1.set_ylabel("Enstrophy-Weighted Core Trit Fraction")
    ax1_r.set_ylabel("Lode Shape Parameter cos(3 theta_L)")
    ax1.grid(True, alpha=0.4)
    h1, l1 = ax1.get_legend_handles_labels()
    h1r, l1r = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h1r, l1 + l1r, fontsize=7.2, loc="lower left", ncol=2)

    # Panel 2: Enstrophy-Weighted Vorticity-Strain Alignment Cosines |w_hat . e_i|
    ax2 = axes[0, 1]
    for sk, lbl, col in sc_styles:
        cps = sw[sk]["checkpoints"]
        ts = [c["t"] for c in cps]
        c1v = [c["core"]["alignment"]["mean_c1"] for c in cps]
        c2v = [c["core"]["alignment"]["mean_c2"] for c in cps]
        c3v = [c["core"]["alignment"]["mean_c3"] for c in cps]
        ax2.plot(ts, c2v, "o-", color=col, lw=2.4, ms=5.2, label=f"{lbl}: <|w.e2|> (intermed)")
        ax2.plot(ts, c1v, "^--", color=col, lw=1.4, ms=4.2, alpha=0.75, label=f"{lbl}: <|w.e1|> (stretch)")
        ax2.plot(ts, c3v, "v:", color=col, lw=1.2, ms=3.8, alpha=0.55)
    ax2.axhline(0.5, color="#8b949e", ls=":", lw=1.1, label="Isotropic baseline 0.5")
    ax2.set_ylim(0.15, 0.92)
    ax2.set_title("Panel 2: Vorticity-Strain Alignment Cosines <|w_hat . e2|> (solid) vs e1 (dashed)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Physical Time t")
    ax2.set_ylabel("Enstrophy-Weighted Alignment Cosine")
    ax2.grid(True, alpha=0.5)
    ax2.legend(fontsize=7.2, loc="lower right", ncol=2)

    # Panel 3: Stretching Efficiency alpha_eff vs Step 44 Exact Caps
    ax3 = axes[1, 0]
    for sk, lbl, col in sc_styles:
        cps = sw[sk]["checkpoints"]
        ts = [c["t"] for c in cps]
        am = [c["core"]["alignment"]["mean_alpha_eff"] for c in cps]
        ap = [c["core"]["alignment"]["peak_alpha_eff"] for c in cps]
        ax3.plot(ts, am, "o-", color=col, lw=2.3, ms=5.0, label=f"{lbl}: core mean alpha_eff")
        ax3.plot(ts, ap, "x--", color=col, lw=1.5, ms=5.0, alpha=0.78, label=f"{lbl}: peak x* alpha_eff")
    ax3.axhline(SQRT_2_3, color="#f85149", ls="--", lw=1.6, label=f"Step 44 Thm 6 Pinch Max sqrt(2/3)={SQRT_2_3:.3f}")
    ax3.axhline(INV_SQRT_6, color="#3fb950", ls=":", lw=1.8, label=f"Step 44 Thm 7 e2/Sheet Cap 1/sqrt(6)={INV_SQRT_6:.3f}")
    ax3.axhline(0.0, color="#8b949e", ls="-", lw=0.8)
    ax3.set_title("Panel 3: Stretching Efficiency alpha_eff vs Step 44 Theoretical Ceilings", fontsize=10.6, fontweight="bold")
    ax3.set_xlabel("Physical Time t")
    ax3.set_ylabel("(w_hat^T S w_hat) / ||S||_F")
    ax3.grid(True, alpha=0.5)
    ax3.legend(fontsize=7.1, loc="upper right")

    # Panel 4: Cybernetic Feedback Ratio G_global & G_peak vs Step 44 Thm 8 Threshold 1.0
    ax4 = axes[1, 1]
    ax4_r = ax4.twinx()
    for sk, lbl, col in sc_styles:
        cps = sw[sk]["checkpoints"]
        ts = [c["t"] for c in cps]
        gg = [c["core"]["cybernetic"]["G_global"] for c in cps]
        gp = [c["core"]["cybernetic"]["G_peak"] for c in cps]
        ax4.plot(ts, gg, "o-", color=col, lw=2.3, ms=5.2, label=f"{lbl}: G_global = <w^T S w>/(nu P)")
        ax4_r.plot(ts, gp, "s--", color=col, lw=1.5, ms=4.2, alpha=0.75, label=f"{lbl}: G_peak(x*)")
    ax4.plot(
        [c["t"] for c in cps64],
        [c["core"]["cybernetic"]["G_global"] for c in cps64],
        "D:", color="#ffffff", lw=1.5, ms=4.8, mfc="none",
        label="Unbalanced (1,2,4) 64^3 G_global",
    )
    ax4.axhline(1.0, color="#ffa657", ls="--", lw=1.8, label="Step 44 Thm 8 Contraction Gate (G = 1.0)")
    ax4.set_title("Panel 4: Cybernetic Feedback Ratio G_global (solid) & G_peak(x*) (dashed)", fontsize=10.5, fontweight="bold")
    ax4.set_xlabel("Physical Time t")
    ax4.set_ylabel("Global Cybernetic Ratio <w^T S w> / (nu P)")
    ax4_r.set_ylabel("Peak-Point Cybernetic Ratio G_peak(x*)")
    ax4.grid(True, alpha=0.5)
    h4, l4 = ax4.get_legend_handles_labels()
    h4r, l4r = ax4_r.get_legend_handles_labels()
    ax4.legend(h4 + h4r, l4 + l4r, fontsize=7.0, loc="upper right")

    fig.suptitle(
        "Experiment #16: Balanced-Ternary Lode Trits (+1/0/-1), Alignment Cosines & Cybernetic Feedback Ratio",
        fontsize=13.0,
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
    t0 = time.perf_counter()
    print("=== Experiment #16: Lode Trits, Alignment Cosines & Cybernetic Feedback Ratio ===")
    eval_grid = Grid3D(64)

    print("[1/4] Running Node 1 Pre-Flight Gates (Step 44 Invariants & 96^3 Betchov Check)...")
    preflight = run_preflight_exp16(eval_grid)
    print(
        f"  PRE-FLIGHT PASS | betchov_96={preflight['betchov_96_rel_err']:.2e} "
        f"| betchov_64={preflight['betchov_64_rel_err']:.2e} "
        f"| trace_rel={preflight['step44_96_checks']['max_trace_rel']:.2e} "
        f"| sos_rel={preflight['step44_96_checks']['max_sos_rel']:.2e}"
    )

    g48 = Grid3D(48)
    scenarios = ["k4_unbalanced_124", "k4_balanced_224", "trefoil_knot_bundle"]
    sw_n48: dict[str, Any] = {}
    print("[2/4] Evolving 3 Flows at N = 48^3, nu = 0.002, T = 0.18...")
    for sc in scenarios:
        res = run_scenario_exp16(g48, eval_grid, sc, nu=0.002, T=0.18, n_samples=8)
        sw_n48[sc] = res
        c_end = res["checkpoints"][-1]["core"]
        print(
            f"  [48^3] {sc:20s} | betchov_max={res['max_betchov_rel_err']:.2e} "
            f"| dom={res['final_dominant_axis']} (e2:{res['e2_dom_count']}/9) "
            f"| L_mean={c_end['lode_trit']['w_mean_L']:+.3f} peak={c_end['lode_trit']['peak_trit']} "
            f"| alpha={c_end['alignment']['mean_alpha_eff']:.3f} "
            f"| G_glob=[{res['min_G_global']:.2f}..{res['max_G_global']:.2f}] ({res['wall_sec']}s)"
        )

    print("[3/4] Evolving 64^3 Verification on 'k4_unbalanced_124' (nu = 0.002)...")
    g64 = Grid3D(64)
    res_64 = run_scenario_exp16(g64, eval_grid, "k4_unbalanced_124", nu=0.002, T=0.18, n_samples=8)
    c_end64 = res_64["checkpoints"][-1]["core"]
    print(
        f"  [64^3] k4_unbalanced_124    | betchov_max={res_64['max_betchov_rel_err']:.2e} "
        f"| dom={res_64['final_dominant_axis']} (e2:{res_64['e2_dom_count']}/9) "
        f"| L_mean={c_end64['lode_trit']['w_mean_L']:+.3f} peak={c_end64['lode_trit']['peak_trit']} "
        f"| alpha={c_end64['alignment']['mean_alpha_eff']:.3f} "
        f"| G_glob=[{res_64['min_G_global']:.2f}..{res_64['max_G_global']:.2f}] ({res_64['wall_sec']}s)"
    )

    print("[4/4] Compiling BSA-R 3-Pass Hypercube & Running RPipe Audits...")
    compiler = BsaRHypercubeCompiler(
        axes=("scenario", "grid_n", "peak_trit", "dominant_axis", "cyber_regime"),
        name="exp16_lode_cyber_cube",
    )
    all_runs = list(sw_n48.values()) + [res_64]
    for res in all_runs:
        sc = res["scenario"]
        gn = res["N"]
        for cp in res["checkpoints"]:
            core = cp["core"]
            rid = f"{sc}_n{gn}_s{cp['step_idx']}"
            rec = LuaDynamicRecord(record_id=rid)
            rec.set_attr("t", cp["t"]).set_attr("alpha_eff", core["alignment"]["mean_alpha_eff"])
            rec.add_cell(
                coords={
                    "scenario": sc,
                    "grid_n": str(gn),
                    "peak_trit": core["lode_trit"]["peak_trit"],
                    "dominant_axis": core["alignment"]["dominant_axis"],
                    "cyber_regime": core["cybernetic"]["cyber_regime"],
                },
                weight=float(max(core["cybernetic"]["G_global"], 0.0)),
                cluster_id=rid,
                payload={"w_mean_L": core["lode_trit"]["w_mean_L"], "G_peak": core["cybernetic"]["G_peak"]},
            )
            compiler.register(rec)

    slab = compiler.compile_three_pass()
    pinch_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(peak_trit="+1_PINCH").rows
    e2_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(dominant_axis="e2").rows
    contract_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(cyber_regime="CONTRACT_LE1").rows

    expected_pinch = sum(1 for r in all_runs for c in r["checkpoints"] if c["core"]["lode_trit"]["peak_trit"] == "+1_PINCH")
    expected_e2 = sum(1 for r in all_runs for c in r["checkpoints"] if c["core"]["alignment"]["dominant_axis"] == "e2")
    expected_contract = sum(1 for r in all_runs for c in r["checkpoints"] if c["core"]["cybernetic"]["cyber_regime"] == "CONTRACT_LE1")
    assert len(pinch_rows) == expected_pinch
    assert len(e2_rows) == expected_e2
    assert len(contract_rows) == expected_contract

    max_leray_err = max(r["leray_hopf_rel_err"] for r in all_runs)
    assert max_leray_err < 1e-3, f"Leray error too high: {max_leray_err}"

    report = {
        "experiment": "Experiment #16: Lode Trits, Alignment Cosines & Cybernetic Feedback Ratio",
        "attestation": "probabilistic_structural",
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        "preflight": preflight,
        "max_leray_hopf_rel_err": max_leray_err,
        "bsar_rats_sha256": slab["rats_sha256"],
        "bsar_pinch_row_count": len(pinch_rows),
        "bsar_e2_dom_row_count": len(e2_rows),
        "bsar_contract_row_count": len(contract_rows),
        "sweep_N48_nu002": sw_n48,
        "verify_N64_nu002": res_64,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    render_figure(report)

    manifest = {
        "experiment": 16,
        "attestation": "probabilistic_structural",
        "all_ok": True,
        "max_leray_hopf_rel_err": max_leray_err,
        "bsar_rats_sha256": slab["rats_sha256"],
        "bsar_pinch_row_count": len(pinch_rows),
        "bsar_e2_dom_row_count": len(e2_rows),
        "bsar_contract_row_count": len(contract_rows),
        "files": {
            "script": {"path": str(SCRIPT_PATH), "sha256": sha256_file(SCRIPT_PATH)},
            "report": {"path": str(REPORT_PATH), "sha256": sha256_file(REPORT_PATH)},
            "png": {"path": str(PNG_PATH), "sha256": sha256_file(PNG_PATH)},
            "artifact_png": {"path": str(ARTIFACT_PNG_PATH), "sha256": sha256_file(ARTIFACT_PNG_PATH)},
        },
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"DONE in {report['total_wall_sec']}s | bsar_RATS={slab['rats_sha256'][:12]} "
        f"| pinch={len(pinch_rows)} e2_dom={len(e2_rows)} contract={len(contract_rows)} "
        f"| max_leray={max_leray_err:.2e}"
    )


if __name__ == "__main__":
    main()
