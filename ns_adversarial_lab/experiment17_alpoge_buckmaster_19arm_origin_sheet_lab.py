"""
Experiment #17: Alpoge-Buckmaster 19-Arm Origin Sheet (<+c, +c, -2c>) & R_* Symmetry Lab.

Tests Alpoge & Buckmaster (Nov 20, 2026, Section 7 / Appendix C p. 71) geometry inside
live 3D Navier-Stokes on T^3 (nu = 0.002, T = 0.18, 9 checkpoints):
  1. ab_m0_axisym_sheet   (N = 48^3): axisymmetric opposite-swirl stagnation sheet (m = 0)
  2. ab_m7_spiral_sheet   (N = 48^3): intermediate 7-arm azimuthal ring (m = 7)
  3. ab_m19_spiral_sheet  (N = 64^3): Page-71 19-arm spiral vortex sheet (m = 19)

Audits Step 45/46 invariants live:
  - Origin stagnation sheet lock (`origin_L = -1`, `squeezeK2Rate / s1 = 4.0`)
  - Exact R_* = diag(1, -1, -1) reflection equivariance preservation
  - Full-volume Step 45 two-region +1 pinch vs -1 sheet dissipation tax (`Ds / Dp`)
  - Cybernetic feedback ratio `G_global = <w^T S w> / (nu * P)` & `Omega(t) / Omega_0`
  - Plato's Key (D* = 109) SO(6) Procrustes consecutive PAS & triangle holonomy

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero modifications to
    solver_3d.py, bsar/hypercube.py, syllabus_of_errors.py, Lean modules, or Exps #1-#16.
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

BSAR_ROOT = Path(r"C:\Users\Vivian\Desktop\DreamLLM\bsa-r")
LOCUS_DIR = Path(r"C:\Users\Vivian\Desktop\DreamLLM\locus_solum")
for p in (str(BSAR_ROOT), str(LOCUS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bsar.hypercube import BsaRHypercubeCompiler, LuaDynamicRecord  # noqa: E402
from experiment6_self_similar_hopf_lab import sha256_file  # noqa: E402
from experiment9_3d_route2_reconnection_lab import _wrapped_delta  # noqa: E402
from experiment14_subcubic_minor_procrustes_holonomy_lab import (  # noqa: E402
    D_STAR_PLATONIC,
    compute_holonomy_series,
    extract_spectral_sphere_frames,
    select_top_dstar_modes,
)
from experiment16_lode_trit_alignment_cybernetic_lab import (  # noqa: E402
    analyze_deviatoric_core,
    compute_strain_and_vorticity_fields,
)
from solver_3d import (  # noqa: E402
    TWO_PI,
    Grid3D,
    enforce_real_divfree,
    fft_norm,
    ifft_norm,
    rhs_real_ns,
    scale_to_enstrophy,
    spectral_scalars,
)

LAB_DIR = BSAR_ROOT / "ns_adversarial_lab"
ARTIFACT_DIR = Path(
    r"C:\Users\Vivian\.gemini\antigravity\brain\e8ead93c-8128-4b1a-ae70-fa039e6dbda0"
)
SCRIPT_PATH = LAB_DIR / "experiment17_alpoge_buckmaster_19arm_origin_sheet_lab.py"
PNG_PATH = LAB_DIR / "experiment17_alpoge_buckmaster_19arm_origin_sheet.png"
ARTIFACT_PNG_PATH = ARTIFACT_DIR / "experiment17_alpoge_buckmaster_19arm_origin_sheet.png"
REPORT_PATH = LAB_DIR / "experiment17_report.json"
MANIFEST_PATH = LAB_DIR / "experiment17_manifest.json"


# ==============================================================================
# MODULE 1: R_*-Equivariant Opposite-Swirl m-Arm Sheet IC & Symmetry Probe
# ==============================================================================
def build_ab_swirl_sheet_ic(
    grid: Grid3D, m_arms: int, target_omega: float = 350.0
) -> np.ndarray:
    """Construct R_*-equivariant opposite-swirl m-arm stagnation sheet IC on T^3."""
    dx = _wrapped_delta(grid.x, 0.5)
    dy = _wrapped_delta(grid.y, 0.5)
    dz = _wrapped_delta(grid.z, 0.5)
    r2 = dx * dx + dy * dy
    r = np.sqrt(r2)
    phi = np.arctan2(dy, dx)

    g_pol = -1.0 * np.sin(TWO_PI * dz) * np.exp(-r2 / (0.24 ** 2) - (dz * dz) / (0.16 ** 2))
    sx = np.sin(TWO_PI * dx) / TWO_PI
    sy = np.sin(TWO_PI * dy) / TWO_PI
    Ax = -sy * g_pol
    Ay = sx * g_pol

    Az_0 = 0.14 * np.sin(TWO_PI * dz) * np.exp(-r2 / (0.22 ** 2) - (dz * dz) / (0.14 ** 2))
    if m_arms > 0:
        Az_m = (
            0.055
            * (r2 / (0.24 ** 2))
            * np.exp(-((r - 0.24) ** 2) / (0.065 ** 2) - (dz * dz) / (0.095 ** 2))
            * np.sin(TWO_PI * dz)
            * np.cos(float(m_arms) * phi)
        )
    else:
        Az_m = np.zeros_like(dz)

    A_phys = np.stack([Ax, Ay, Az_0 + Az_m], axis=0)
    u_hat = np.cross(grid.ik, fft_norm(grid, A_phys), axis=0)
    u_hat[:, ~grid.active] = 0.0 + 0.0j
    return scale_to_enstrophy(grid, u_hat, target_omega=target_omega)


def measure_rstar_symmetry_err(grid: Grid3D, u_hat: np.ndarray) -> float:
    """Exact relative L2 departure from R_* = diag(1, -1, -1) equivariance around (0.5, 0.5, 0.5)."""
    u = ifft_norm(grid, u_hat)
    idx_ref = (-np.arange(grid.N)) % grid.N
    u_ref = np.empty_like(u)
    u_ref[0] = u[0][:, idx_ref, :][:, :, idx_ref]
    u_ref[1] = -u[1][:, idx_ref, :][:, :, idx_ref]
    u_ref[2] = -u[2][:, idx_ref, :][:, :, idx_ref]
    num = float(np.linalg.norm(u - u_ref))
    den = max(float(np.linalg.norm(u)), 1e-30)
    return num / den


# ==============================================================================
# MODULE 2: Origin Sheet Probe & Full-Volume Step 45 Two-Region Tax Probe
# ==============================================================================
def probe_origin_sheet(eval_grid: Grid3D, S6: dict[str, np.ndarray]) -> dict[str, Any]:
    """Audit center voxel (N//2, N//2, N//2) for <-1_SHEET> <+c, +c, -2c> & 4:1 ratio."""
    c_idx = eval_grid.N // 2
    S_orig = np.array(
        [
            [S6["00"][c_idx, c_idx, c_idx], S6["01"][c_idx, c_idx, c_idx], S6["02"][c_idx, c_idx, c_idx]],
            [S6["01"][c_idx, c_idx, c_idx], S6["11"][c_idx, c_idx, c_idx], S6["12"][c_idx, c_idx, c_idx]],
            [S6["02"][c_idx, c_idx, c_idx], S6["12"][c_idx, c_idx, c_idx], S6["22"][c_idx, c_idx, c_idx]],
        ],
        dtype=np.float64,
    )
    vals = np.linalg.eigvalsh(S_orig)[::-1]
    l1, l2, l3 = float(vals[0]), float(vals[1]), float(vals[2])
    norm_sq = l1 * l1 + l2 * l2 + l3 * l3
    norm_S = math.sqrt(max(norm_sq, 1e-30))
    det_eig = l1 * l2 * l3
    orig_L = float(np.clip(3.0 * math.sqrt(6.0) * det_eig / max(norm_S ** 3, 1e-30), -1.0, 1.0))
    orig_sq_ratio = (-2.0 * l3) / max(l1, 1e-30)
    if orig_L > 0.20:
        trit = "+1_PINCH"
    elif orig_L < -0.20:
        trit = "-1_SHEET"
    else:
        trit = "0_WAIT"
    return {
        "l1": l1,
        "l2": l2,
        "l3": l3,
        "origin_norm_S": norm_S,
        "origin_L": orig_L,
        "origin_trit": trit,
        "origin_squeeze_ratio": orig_sq_ratio,
    }


def measure_two_region_sheet_tax(S6: dict[str, np.ndarray]) -> dict[str, float]:
    """Full-volume Step 45 +1 pinch (det S > 0) vs -1 sheet (det S < 0) dissipation tax."""
    s00, s11, s22 = S6["00"], S6["11"], S6["22"]
    s01, s02, s12 = S6["01"], S6["02"], S6["12"]
    norm_sq = (
        s00 * s00 + s11 * s11 + s22 * s22 + 2.0 * (s01 * s01 + s02 * s02 + s12 * s12)
    )
    det_S = (
        s00 * (s11 * s22 - s12 * s12)
        - s01 * (s01 * s22 - s12 * s02)
        + s02 * (s01 * s12 - s11 * s02)
    )

    pinch_mask = det_S > 0.0
    sheet_mask = det_S < 0.0
    Vp = float(np.mean(pinch_mask))
    Vs = float(np.mean(sheet_mask))
    Dp = float(np.mean(np.where(pinch_mask, norm_sq, 0.0)))
    Ds = float(np.mean(np.where(sheet_mask, norm_sq, 0.0)))

    I_pinch = float(np.mean(np.where(pinch_mask, 4.0 * det_S, 0.0)))
    I_sheet = float(np.mean(np.where(sheet_mask, -4.0 * det_S, 0.0)))

    c_betch = 4.0 / (3.0 * math.sqrt(6.0))
    Sp_rms = math.sqrt(max(Dp / max(Vp, 1e-30), 0.0))
    Ss_rms = math.sqrt(max(Ds / max(Vs, 1e-30), 0.0))
    Lp_eff = I_pinch / max(c_betch * Vp * (Sp_rms ** 3), 1e-30)
    Ls_eff = I_sheet / max(c_betch * Vs * (Ss_rms ** 3), 1e-30)

    return {
        "Vp": Vp,
        "Vs": Vs,
        "Dp": Dp,
        "Ds": Ds,
        "Ds_over_Dp": Ds / max(Dp, 1e-30),
        "I_pinch": I_pinch,
        "I_sheet": I_sheet,
        "sheet_minus_pinch_betchov": I_sheet - I_pinch,
        "Lp_eff": Lp_eff,
        "Ls_eff": Ls_eff,
    }


# ==============================================================================
# MODULE 3: Node 1 Pre-Flight Gates
# ==============================================================================
def run_preflight_exp17(eval_grid: Grid3D) -> dict[str, Any]:
    configs = [
        ("ab_m0_axisym_sheet", 48, 0),
        ("ab_m7_spiral_sheet", 48, 7),
        ("ab_m19_spiral_sheet", 64, 19),
    ]
    pre_stats: dict[str, Any] = {}
    for sc, n_grid, m_arms in configs:
        g = Grid3D(n_grid)
        u0 = build_ab_swirl_sheet_ic(g, m_arms=m_arms, target_omega=350.0)
        sc0 = spectral_scalars(g, u0, nu=0.002)
        sym0 = measure_rstar_symmetry_err(g, u0)
        om64, S64 = compute_strain_and_vorticity_fields(g, u0, eval_grid)
        orig0 = probe_origin_sheet(eval_grid, S64)
        core0 = analyze_deviatoric_core(om64, S64, nu=0.002, Omega=sc0["Omega"], P=sc0["P"])
        tax0 = measure_two_region_sheet_tax(S64)

        assert orig0["origin_L"] < -0.95, f"{sc} origin_L={orig0['origin_L']}"
        assert orig0["origin_squeeze_ratio"] > 3.8, f"{sc} squeeze_ratio={orig0['origin_squeeze_ratio']}"
        assert sym0 < 1e-12, f"{sc} R_* sym_err={sym0}"
        if sc == "ab_m0_axisym_sheet":
            assert core0["betchov_rel_err"] < 1e-12, f"{sc} betchov={core0['betchov_rel_err']}"

        pre_stats[sc] = {
            "grid_n": n_grid,
            "m_arms": m_arms,
            "rstar_sym_err": sym0,
            "betchov_rel_err": core0["betchov_rel_err"],
            "origin": orig0,
            "tax": tax0,
        }

    comp = BsaRHypercubeCompiler(
        axes=("scenario", "grid_n", "origin_trit", "cyber_regime"), name="exp17_pre"
    )
    comp.register(
        LuaDynamicRecord(record_id="pre_0").add_cell(
            coords={
                "scenario": "ab_m19_spiral_sheet",
                "grid_n": "64",
                "origin_trit": pre_stats["ab_m19_spiral_sheet"]["origin"]["origin_trit"],
                "cyber_regime": "CONTRACT_LE1",
            },
            weight=float(pre_stats["ab_m19_spiral_sheet"]["tax"]["Ds_over_Dp"]),
            cluster_id="pre_0",
        )
    )
    pre_slab = comp.compile_three_pass()
    assert len(pre_slab["rats_sha256"]) == 64

    return {"preflight_bsar_rats_sha256": pre_slab["rats_sha256"], "scenarios": pre_stats}


# ==============================================================================
# MODULE 4: 3D Evolution Runner
# ==============================================================================
def run_scenario_exp17(
    grid: Grid3D,
    eval_grid: Grid3D,
    scenario: str,
    m_arms: int,
    nu: float = 0.002,
    T: float = 0.18,
    n_samples: int = 8,
    cfl: float = 0.45,
    dt_max: float = 0.005,
) -> dict[str, Any]:
    t0_wall = time.perf_counter()
    u_hat = build_ab_swirl_sheet_ic(grid, m_arms=m_arms, target_omega=350.0)
    mode_coords = select_top_dstar_modes(grid, u_hat, d_star=D_STAR_PLATONIC)
    k2_visc = (TWO_PI ** 2) * nu * grid.k2

    s0 = spectral_scalars(grid, u_hat, nu=nu)
    E0 = s0["E"]
    Omega0 = s0["Omega"]
    prev_om = Omega0
    int_om = 0.0
    max_tail = s0["tail_enstrophy_frac"]

    sample_times = np.linspace(0.0, T, n_samples + 1)
    checkpoints: list[dict[str, Any]] = []
    frames: list[np.ndarray] = []

    def record_checkpoint(t_val: float, sc_dict: dict[str, float]) -> None:
        sym_err = measure_rstar_symmetry_err(grid, u_hat)
        om64, S64 = compute_strain_and_vorticity_fields(grid, u_hat, eval_grid)
        orig = probe_origin_sheet(eval_grid, S64)
        tax = measure_two_region_sheet_tax(S64)
        core = analyze_deviatoric_core(om64, S64, nu=nu, Omega=sc_dict["Omega"], P=sc_dict["P"])
        frames.append(extract_spectral_sphere_frames(grid, u_hat, mode_coords))

        checkpoints.append(
            {
                "step_idx": len(checkpoints),
                "t": t_val,
                "E": sc_dict["E"],
                "Omega": sc_dict["Omega"],
                "Omega_ratio": sc_dict["Omega"] / max(Omega0, 1e-30),
                "P": sc_dict["P"],
                "rstar_sym_err": sym_err,
                "origin": orig,
                "tax": tax,
                "core": core,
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
    holonomy = compute_holonomy_series(frames)

    return {
        "scenario": scenario,
        "m_arms": m_arms,
        "N": grid.N,
        "nu": nu,
        "T": T,
        "steps": step,
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "leray_hopf_rel_err": leray_err,
        "max_tail_enstrophy_frac": max_tail,
        "max_rstar_sym_err": max(c["rstar_sym_err"] for c in checkpoints),
        "max_betchov_rel_err": max(c["core"]["betchov_rel_err"] for c in checkpoints),
        "max_Omega_ratio": max(c["Omega_ratio"] for c in checkpoints),
        "max_G_global": max(c["core"]["cybernetic"]["G_global"] for c in checkpoints),
        "final_G_global": checkpoints[-1]["core"]["cybernetic"]["G_global"],
        "origin_L_range": [
            min(c["origin"]["origin_L"] for c in checkpoints),
            max(c["origin"]["origin_L"] for c in checkpoints),
        ],
        "origin_sheet_count": sum(1 for c in checkpoints if c["origin"]["origin_trit"] == "-1_SHEET"),
        "Ds_over_Dp_range": [
            min(c["tax"]["Ds_over_Dp"] for c in checkpoints),
            max(c["tax"]["Ds_over_Dp"] for c in checkpoints),
        ],
        "holonomy": holonomy,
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

    fig, axes = plt.subplots(2, 2, figsize=(16.2, 11.6), dpi=160)
    runs = report["runs"]
    styles = [
        ("ab_m0_axisym_sheet", "Axisymmetric Sheet m=0 (48^3)", "#58a6ff"),
        ("ab_m7_spiral_sheet", "7-Arm Spiral Sheet m=7 (48^3)", "#bc8cff"),
        ("ab_m19_spiral_sheet", "19-Arm Alpoge-Buckmaster m=19 (64^3)", "#f85149"),
    ]

    # Panel 1: Global Cybernetic Feedback Ratio G_global & Enstrophy Growth Om(t)/Om0
    ax1 = axes[0, 0]
    ax1_r = ax1.twinx()
    for sk, lbl, col in styles:
        cps = runs[sk]["checkpoints"]
        ts = [c["t"] for c in cps]
        gg = [c["core"]["cybernetic"]["G_global"] for c in cps]
        omr = [c["Omega_ratio"] for c in cps]
        ax1.plot(ts, gg, "o-", color=col, lw=2.3, ms=5.0, label=f"{lbl}: G_global (max={max(gg):.2f})")
        ax1_r.plot(ts, omr, "s--", color=col, lw=1.6, ms=4.2, alpha=0.80, label=f"{lbl}: Om/Om0 (max={max(omr):.2f})")
    ax1.axhline(1.0, color="#ffa657", ls=":", lw=1.8, label="Step 46 Supercritical Gate (G=1.0)")
    ax1.set_title("Panel 1: Global Cybernetic Ratio G_global (solid) & Enstrophy Om(t)/Om0 (dashed)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Physical Time t")
    ax1.set_ylabel("Cybernetic Ratio <w^T S w> / (nu P)")
    ax1_r.set_ylabel("Normalized Enstrophy Omega(t) / Omega_0")
    ax1.grid(True, alpha=0.5)
    h1, l1 = ax1.get_legend_handles_labels()
    h1r, l1r = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h1r, l1 + l1r, fontsize=6.9, loc="upper left")

    # Panel 2: Origin Stagnation Sheet Audit (origin_L and (-2 l3)/l1)
    ax2 = axes[0, 1]
    ax2_r = ax2.twinx()
    for sk, lbl, col in styles:
        cps = runs[sk]["checkpoints"]
        ts = [c["t"] for c in cps]
        oL = [c["origin"]["origin_L"] for c in cps]
        osq = [c["origin"]["origin_squeeze_ratio"] for c in cps]
        ax2.plot(ts, oL, "o-", color=col, lw=2.3, ms=5.0, label=f"{lbl}: origin Lode")
        ax2_r.plot(ts, osq, "^--", color=col, lw=1.6, ms=4.5, alpha=0.80, label=f"{lbl}: (-2 l3)/l1")
    ax2.axhline(-1.0, color="#3fb950", ls=":", lw=1.5, label="Exact -1_SHEET (L = -1)")
    ax2_r.axhline(4.0, color="#ffa657", ls=":", lw=1.5, label="Exact 4:1 Thinning Ratio")
    ax2.set_ylim(-1.08, 0.25)
    ax2.set_title("Panel 2: Origin Stagnation Sheet Audit L(0) (solid) & Squeezing Ratio (-2 l3)/l1 (dashed)", fontsize=10.2, fontweight="bold")
    ax2.set_xlabel("Physical Time t")
    ax2.set_ylabel("Origin Lode Shape cos(3 theta_L)")
    ax2_r.set_ylabel("Origin Squeezing-to-Stretch Ratio (-2 l3)/l1")
    ax2.grid(True, alpha=0.5)
    h2, l2 = ax2.get_legend_handles_labels()
    h2r, l2r = ax2_r.get_legend_handles_labels()
    ax2.legend(h2 + h2r, l2 + l2r, fontsize=6.9, loc="upper right")

    # Panel 3: Full-Volume Step 45 Two-Region Tax: Ds/Dp & I_sheet vs I_pinch
    ax3 = axes[1, 0]
    ax3_r = ax3.twinx()
    for sk, lbl, col in styles:
        cps = runs[sk]["checkpoints"]
        ts = [c["t"] for c in cps]
        dsdp = [c["tax"]["Ds_over_Dp"] for c in cps]
        ish = [c["tax"]["I_sheet"] for c in cps]
        ipn = [c["tax"]["I_pinch"] for c in cps]
        ax3.plot(ts, dsdp, "o-", color=col, lw=2.3, ms=5.0, label=f"{lbl}: Ds / Dp")
        ax3_r.plot(ts, ish, "^--", color=col, lw=1.5, ms=4.2, alpha=0.82, label=f"{lbl}: I_sheet")
        ax3_r.plot(ts, ipn, "v:", color=col, lw=1.3, ms=4.0, alpha=0.65)
    ax3.axhline(1.0, color="#ffa657", ls=":", lw=1.5, label="Step 45 Equal-Dissipation Line (Ds = Dp)")
    ax3.set_title("Panel 3: Full-Volume Step 45 Two-Region Tax Ds/Dp (solid) & I_sheet/I_pinch (dashed)", fontsize=10.2, fontweight="bold")
    ax3.set_xlabel("Physical Time t")
    ax3.set_ylabel("Sheet-to-Pinch Dissipation Ratio Ds / Dp")
    ax3_r.set_ylabel("Regional Betchov Budget I_sheet (dash) vs I_pinch (dot)")
    ax3.grid(True, alpha=0.5)
    h3, l3 = ax3.get_legend_handles_labels()
    h3r, l3r = ax3_r.get_legend_handles_labels()
    ax3.legend(h3 + h3r, l3 + l3r, fontsize=6.9, loc="upper right")

    # Panel 4: Plato's Key (D*=109) SO(6) Procrustes PAS & Triangle Holonomy Angle
    ax4 = axes[1, 1]
    ax4_r = ax4.twinx()
    for sk, lbl, col in styles:
        cps = runs[sk]["checkpoints"]
        hol = runs[sk]["holonomy"]
        t_mid = [0.5 * (cps[s["k0"]]["t"] + cps[s["k1"]]["t"]) for s in hol["consec_steps"]]
        pas_v = [s["pas"] for s in hol["consec_steps"]]
        t_tri = [cps[tr["triple"][1]]["t"] for tr in hol["consec_triples"]]
        ang_v = [tr["holonomy_deg"] for tr in hol["consec_triples"]]
        ax4.plot(t_mid, pas_v, "o-", color=col, lw=2.3, ms=5.0, label=f"{lbl}: PAS(k->k+1)")
        ax4_r.plot(t_tri, ang_v, "x--", color=col, lw=1.7, ms=5.5, alpha=0.85, label=f"{lbl}: Tri-Hol (mean={hol['mean_all_triples_deg']:.1f} deg)")
    ax4.set_title("Panel 4: Plato's Key (D*=109) SO(6) Procrustes PAS (solid) & Holonomy (dashed)", fontsize=10.4, fontweight="bold")
    ax4.set_xlabel("Physical Time t")
    ax4.set_ylabel("Consecutive Phase-Alignment Score (PAS)")
    ax4_r.set_ylabel("Triangle Closure Holonomy Angle (deg)")
    ax4.grid(True, alpha=0.5)
    h4, l4 = ax4.get_legend_handles_labels()
    h4r, l4r = ax4_r.get_legend_handles_labels()
    ax4.legend(h4 + h4r, l4 + l4r, fontsize=7.0, loc="lower left")

    fig.suptitle(
        "Experiment #17: Alpoge-Buckmaster 19-Arm Origin Sheet (<+c,+c,-2c>), R_* Equivariance & Step 45/46 Sheet Tax",
        fontsize=12.6,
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
    print("=== Experiment #17: Alpoge-Buckmaster 19-Arm Origin Sheet & R_* Symmetry Lab ===")
    eval_grid = Grid3D(64)

    print("[1/4] Running Node 1 Pre-Flight Gates...")
    preflight = run_preflight_exp17(eval_grid)
    for sc, st in preflight["scenarios"].items():
        print(
            f"  PRE {sc:21s} | origin_L={st['origin']['origin_L']:+.4f} "
            f"| squeeze={st['origin']['origin_squeeze_ratio']:.3f} "
            f"| sym_err={st['rstar_sym_err']:.2e} | betchov={st['betchov_rel_err']:.2e}"
        )

    runs: dict[str, Any] = {}
    run_specs = [
        ("ab_m0_axisym_sheet", 48, 0),
        ("ab_m7_spiral_sheet", 48, 7),
        ("ab_m19_spiral_sheet", 64, 19),
    ]
    print("[2/4] Evolving 3 R_*-Equivariant Sheet Flows (nu = 0.002, T = 0.18)...")
    for sc, n_grid, m_arms in run_specs:
        g = Grid3D(n_grid)
        res = run_scenario_exp17(g, eval_grid, sc, m_arms=m_arms, nu=0.002, T=0.18, n_samples=8)
        runs[sc] = res
        print(
            f"  [{n_grid}^3] {sc:20s} | sym_max={res['max_rstar_sym_err']:.2e} "
            f"| orig_sheet={res['origin_sheet_count']}/9 "
            f"| Om_max={res['max_Omega_ratio']:.3f} | G_glob_max={res['max_G_global']:.3f} "
            f"| Ds/Dp=[{res['Ds_over_Dp_range'][0]:.2f}..{res['Ds_over_Dp_range'][1]:.2f}] "
            f"| mean_hol={res['holonomy']['mean_all_triples_deg']:.1f}deg ({res['wall_sec']}s)"
        )

    print("[3/4] Checking Global Invariants & Compiling BSA-R 3-Pass Hypercube...")
    all_runs = list(runs.values())
    max_leray_err = max(r["leray_hopf_rel_err"] for r in all_runs)
    max_sym_err = max(r["max_rstar_sym_err"] for r in all_runs)
    assert max_leray_err < 1e-3, f"Leray error too high: {max_leray_err}"
    assert max_sym_err < 1e-10, f"R_* symmetry drifted too high: {max_sym_err}"

    compiler = BsaRHypercubeCompiler(
        axes=("scenario", "grid_n", "origin_trit", "cyber_regime"),
        name="exp17_ab_19arm_cube",
    )
    for res in all_runs:
        sc = res["scenario"]
        gn = res["N"]
        for cp in res["checkpoints"]:
            rid = f"{sc}_n{gn}_s{cp['step_idx']}"
            rec = LuaDynamicRecord(record_id=rid)
            rec.set_attr("t", cp["t"]).set_attr("Ds_over_Dp", cp["tax"]["Ds_over_Dp"])
            rec.add_cell(
                coords={
                    "scenario": sc,
                    "grid_n": str(gn),
                    "origin_trit": cp["origin"]["origin_trit"],
                    "cyber_regime": cp["core"]["cybernetic"]["cyber_regime"],
                },
                weight=float(max(cp["core"]["cybernetic"]["G_global"], 0.0)),
                cluster_id=rid,
                payload={"origin_L": cp["origin"]["origin_L"], "Omega_ratio": cp["Omega_ratio"]},
            )
            compiler.register(rec)

    slab = compiler.compile_three_pass()
    orig_sheet_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(origin_trit="-1_SHEET").rows
    amplify_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(cyber_regime="AMPLIFY_GT1").rows
    contract_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(cyber_regime="CONTRACT_LE1").rows

    expected_sheet = sum(r["origin_sheet_count"] for r in all_runs)
    assert len(orig_sheet_rows) == expected_sheet

    print("[4/4] Writing Report, Figure & Manifest...")
    report = {
        "experiment": "Experiment #17: Alpoge-Buckmaster 19-Arm Origin Sheet & R_* Symmetry Lab",
        "attestation": "probabilistic_structural",
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        "preflight": preflight,
        "max_leray_hopf_rel_err": max_leray_err,
        "max_rstar_sym_err": max_sym_err,
        "bsar_rats_sha256": slab["rats_sha256"],
        "bsar_orig_sheet_row_count": len(orig_sheet_rows),
        "bsar_amplify_row_count": len(amplify_rows),
        "bsar_contract_row_count": len(contract_rows),
        "runs": runs,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    render_figure(report)

    manifest = {
        "experiment": 17,
        "attestation": "probabilistic_structural",
        "all_ok": True,
        "max_leray_hopf_rel_err": max_leray_err,
        "max_rstar_sym_err": max_sym_err,
        "bsar_rats_sha256": slab["rats_sha256"],
        "bsar_orig_sheet_row_count": len(orig_sheet_rows),
        "bsar_amplify_row_count": len(amplify_rows),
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
        f"| orig_sheet={len(orig_sheet_rows)}/27 amp={len(amplify_rows)} con={len(contract_rows)} "
        f"| max_leray={max_leray_err:.2e} | max_sym={max_sym_err:.2e}"
    )


if __name__ == "__main__":
    main()
