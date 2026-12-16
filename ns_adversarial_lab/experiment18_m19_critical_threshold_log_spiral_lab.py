"""
Experiment #18: m = 19 Critical Threshold Map & Live Log-Spiral Crossing on T^3.

Quantifies the palinstrophy & critical-threshold wall across azimuthal harmonics
m in {0, 3, 5, 7, 11, 13, 19} (untwisted vs. Alpoge-Buckmaster Page-72 log-spiral
phase f_rad = alpha_sp * log(1 + r^2 / r_c^2)), then evolves 3 live 64^3 3D
Navier-Stokes trajectories bracketing nu_crit(m=19) to cross G_global > 1.0:
  - Phase A: 14-point m-harmonic threshold scan at 64^3 (nu_ref = 0.002, Omega_0 = 350)
  - Phase B: Live 64^3 evolutions of `m = 19` log-spiral sheet (T = 0.10, 9 checkpoints)
      1. m19_subcritical   : nu = 2.00 * nu_crit_19 (G_0 = 0.50)
      2. m19_threshold     : nu = 0.50 * nu_crit_19 (G_0 = 2.00)
      3. m19_supercritical : nu = 0.25 * nu_crit_19 (G_0 = 4.00)

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero modifications to
    solver_3d.py, bsar/hypercube.py, syllabus_of_errors.py, Lean modules, or Exps #1-#17.
"""

from __future__ import annotations

import json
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
from experiment16_lode_trit_alignment_cybernetic_lab import (  # noqa: E402
    analyze_deviatoric_core,
    compute_strain_and_vorticity_fields,
)
from experiment17_alpoge_buckmaster_19arm_origin_sheet_lab import (  # noqa: E402
    measure_rstar_symmetry_err,
    measure_two_region_sheet_tax,
    probe_origin_sheet,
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
SCRIPT_PATH = LAB_DIR / "experiment18_m19_critical_threshold_log_spiral_lab.py"
PNG_PATH = LAB_DIR / "experiment18_m19_critical_threshold_log_spiral.png"
ARTIFACT_PNG_PATH = ARTIFACT_DIR / "experiment18_m19_critical_threshold_log_spiral.png"
REPORT_PATH = LAB_DIR / "experiment18_report.json"
MANIFEST_PATH = LAB_DIR / "experiment18_manifest.json"

M_LIST = (0, 3, 5, 7, 11, 13, 19)
NU_REF = 0.002
OMEGA_REF = 350.0


# ==============================================================================
# MODULE 1: R_*-Equivariant Page-72 Logarithmic Spiral m-Arm IC
# ==============================================================================
def build_log_spiral_sheet_ic(
    grid: Grid3D,
    m_arms: int,
    spiral_strength: float = 1.5,
    arm_amp: float = 0.030,
    target_omega: float = OMEGA_REF,
) -> np.ndarray:
    """Build R_*-equivariant <+c, +c, -2c> origin sheet with m Page-72 log-spiral arms."""
    dx = _wrapped_delta(grid.x, 0.5)
    dy = _wrapped_delta(grid.y, 0.5)
    dz = _wrapped_delta(grid.z, 0.5)
    sx = np.sin(TWO_PI * dx) / TWO_PI
    sy = np.sin(TWO_PI * dy) / TWO_PI
    r2 = dx * dx + dy * dy
    r = np.sqrt(r2)
    phi = np.arctan2(sy, sx)

    g_pol = -1.0 * np.sin(TWO_PI * dz) * np.exp(-r2 / (0.24 ** 2) - (dz * dz) / (0.16 ** 2))
    Ax = -sy * g_pol
    Ay = sx * g_pol

    Az_0 = 0.14 * np.sin(TWO_PI * dz) * np.exp(-r2 / (0.22 ** 2) - (dz * dz) / (0.14 ** 2))
    if m_arms > 0:
        f_rad = spiral_strength * np.log(1.0 + r2 / (0.12 ** 2))
        env_m = arm_amp * (r2 / (0.24 ** 2)) * np.exp(
            -((r - 0.24) ** 2) / (0.065 ** 2) - (dz * dz) / (0.095 ** 2)
        )
        s_z = np.sin(TWO_PI * dz)
        Az_m = env_m * (
            s_z * np.cos(f_rad) * np.cos(float(m_arms) * phi)
            - (s_z * s_z) * np.sin(f_rad) * np.sin(float(m_arms) * phi)
        )
    else:
        Az_m = np.zeros_like(dz)

    A_phys = np.stack([Ax, Ay, Az_0 + Az_m], axis=0)
    idx_ref = (-np.arange(grid.N)) % grid.N
    A_ref = np.empty_like(A_phys)
    A_ref[0] = A_phys[0][:, idx_ref, :][:, :, idx_ref]
    A_ref[1] = -A_phys[1][:, idx_ref, :][:, :, idx_ref]
    A_ref[2] = -A_phys[2][:, idx_ref, :][:, :, idx_ref]
    A_phys = 0.5 * (A_phys + A_ref)
    u_hat = np.cross(grid.ik, fft_norm(grid, A_phys), axis=0)
    u_hat[:, ~grid.active] = 0.0 + 0.0j
    return scale_to_enstrophy(grid, u_hat, target_omega=target_omega)


# ==============================================================================
# MODULE 2: Phase A Scaling Map & Node 1 Pre-Flight Gates
# ==============================================================================
def run_phase_a_threshold_map(g64: Grid3D) -> dict[str, Any]:
    """Scan m in {0,3,5,7,11,13,19} x {untwisted, log_spiral} at 64^3."""
    results: dict[str, list[dict[str, Any]]] = {"untwisted": [], "log_spiral": []}
    for label, sp_str in (("untwisted", 0.0), ("log_spiral", 1.5)):
        for m in M_LIST:
            u0 = build_log_spiral_sheet_ic(
                g64, m_arms=m, spiral_strength=sp_str, arm_amp=0.030, target_omega=OMEGA_REF
            )
            sc0 = spectral_scalars(g64, u0, nu=NU_REF)
            sym0 = measure_rstar_symmetry_err(g64, u0)
            om64, S64 = compute_strain_and_vorticity_fields(g64, u0, g64)
            orig0 = probe_origin_sheet(g64, S64)
            core0 = analyze_deviatoric_core(om64, S64, nu=NU_REF, Omega=sc0["Omega"], P=sc0["P"])
            tax0 = measure_two_region_sheet_tax(S64)

            assert sym0 < 1e-12, f"Phase A sym failed ({label}, m={m}): {sym0}"
            assert orig0["origin_L"] < -0.95, f"Phase A origin_L failed ({label}, m={m}): {orig0['origin_L']}"
            assert orig0["origin_squeeze_ratio"] > 3.8, (
                f"Phase A squeeze failed ({label}, m={m}): {orig0['origin_squeeze_ratio']}"
            )
            assert core0["betchov_rel_err"] < 1e-12, (
                f"Phase A betchov failed ({label}, m={m}): {core0['betchov_rel_err']}"
            )

            I_st = core0["I_stretch"]
            P0 = sc0["P"]
            G0 = core0["cybernetic"]["G_global"]
            nu_crit = I_st / max(P0, 1e-30)
            om_crit = OMEGA_REF / (G0 * G0) if G0 > 0.0 else float("inf")
            results[label].append(
                {
                    "m": m,
                    "spiral_strength": sp_str,
                    "P0": P0,
                    "I_stretch0": I_st,
                    "G0_at_nu002": G0,
                    "nu_crit_at_350": nu_crit,
                    "Omega_crit_at_nu002": om_crit,
                    "tail_frac0": sc0["tail_enstrophy_frac"],
                    "origin_L0": orig0["origin_L"],
                    "Ds_over_Dp0": tax0["Ds_over_Dp"],
                    "rstar_sym_err0": sym0,
                    "betchov_rel_err0": core0["betchov_rel_err"],
                }
            )

    nu_crit_19 = next(row["nu_crit_at_350"] for row in results["log_spiral"] if row["m"] == 19)
    assert nu_crit_19 > 0.0, f"nu_crit_19 non-positive: {nu_crit_19}"
    return {"nu_crit_19": nu_crit_19, "curves": results}


# ==============================================================================
# MODULE 3: Phase B Live 64^3 m=19 Threshold-Crossing Evolution
# ==============================================================================
def run_phase_b_m19(
    g64: Grid3D,
    regime: str,
    nu: float,
    T: float = 0.10,
    n_samples: int = 8,
    cfl: float = 0.45,
    dt_max: float = 0.003,
    capture_eq_slice: bool = False,
) -> dict[str, Any]:
    t0_wall = time.perf_counter()
    u_hat = build_log_spiral_sheet_ic(
        g64, m_arms=19, spiral_strength=1.5, arm_amp=0.030, target_omega=OMEGA_REF
    )
    k2_visc = (TWO_PI ** 2) * nu * g64.k2

    s0 = spectral_scalars(g64, u_hat, nu=nu)
    E0 = s0["E"]
    Omega0 = s0["Omega"]
    prev_om = Omega0
    int_om = 0.0
    max_tail = s0["tail_enstrophy_frac"]

    sample_times = np.linspace(0.0, T, n_samples + 1)
    checkpoints: list[dict[str, Any]] = []
    best_om_slice: np.ndarray | None = None
    best_om_ratio = -1.0
    best_slice_t = 0.0
    iz_slice = int(round(0.625 * g64.N))  # dz = +0.125 cutting the 19 spiral arms

    def record_checkpoint(t_val: float, sc_dict: dict[str, float]) -> None:
        nonlocal best_om_slice, best_om_ratio, best_slice_t
        sym_err = measure_rstar_symmetry_err(g64, u_hat)
        om64, S64 = compute_strain_and_vorticity_fields(g64, u_hat, g64)
        orig = probe_origin_sheet(g64, S64)
        tax = measure_two_region_sheet_tax(S64)
        core = analyze_deviatoric_core(om64, S64, nu=nu, Omega=sc_dict["Omega"], P=sc_dict["P"])
        om_ratio = sc_dict["Omega"] / max(Omega0, 1e-30)

        if capture_eq_slice and om_ratio >= best_om_ratio:
            best_om_ratio = om_ratio
            best_slice_t = t_val
            best_om_slice = om64[2, :, :, iz_slice].copy()

        checkpoints.append(
            {
                "step_idx": len(checkpoints),
                "t": t_val,
                "E": sc_dict["E"],
                "Omega": sc_dict["Omega"],
                "Omega_ratio": om_ratio,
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
        u_phys = ifft_norm(g64, u_hat)
        u_inf = float(np.sqrt(np.max(np.sum(u_phys * u_phys, axis=0))))
        dt_cfl = cfl * (1.0 / g64.N) / max(u_inf, 1e-8)
        dt = min(dt_max, dt_cfl, T - t)
        if next_idx < len(sample_times) and t + dt > sample_times[next_idx]:
            dt = sample_times[next_idx] - t
        dt = max(dt, 1e-12)

        E_half = np.exp(-0.5 * k2_visc * dt)
        E_full = E_half * E_half
        k1 = rhs_real_ns(g64, u_hat)
        k2 = rhs_real_ns(g64, E_half * (u_hat + 0.5 * dt * k1))
        k3 = rhs_real_ns(g64, E_half * u_hat + 0.5 * dt * k2)
        k4 = rhs_real_ns(g64, E_full * u_hat + dt * E_half * k3)

        u_hat = E_full * (u_hat + (dt / 6.0) * k1) + (dt / 3.0) * E_half * (k2 + k3) + (dt / 6.0) * k4
        u_hat[:, ~g64.active] = 0.0 + 0.0j
        if step % 20 == 19:
            u_hat = enforce_real_divfree(g64, u_hat)

        t += dt
        step += 1

        sc = spectral_scalars(g64, u_hat, nu=nu)
        int_om += 0.5 * (prev_om + sc["Omega"]) * dt
        prev_om = sc["Omega"]
        if sc["tail_enstrophy_frac"] > max_tail:
            max_tail = sc["tail_enstrophy_frac"]

        if next_idx < len(sample_times) and abs(t - sample_times[next_idx]) <= 1e-11:
            record_checkpoint(t, sc)
            next_idx += 1

    u_hat = enforce_real_divfree(g64, u_hat)
    s_fin = spectral_scalars(g64, u_hat, nu=nu)
    leray_err = abs(s_fin["E"] + nu * int_om - E0) / max(E0, 1e-30)

    out: dict[str, Any] = {
        "regime": regime,
        "m_arms": 19,
        "N": g64.N,
        "nu": nu,
        "T": T,
        "steps": step,
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "leray_hopf_rel_err": leray_err,
        "max_tail_enstrophy_frac": max_tail,
        "max_rstar_sym_err": max(c["rstar_sym_err"] for c in checkpoints),
        "max_betchov_rel_err": max(c["core"]["betchov_rel_err"] for c in checkpoints),
        "max_Omega_ratio": max(c["Omega_ratio"] for c in checkpoints),
        "final_Omega_ratio": checkpoints[-1]["Omega_ratio"],
        "max_G_global": max(c["core"]["cybernetic"]["G_global"] for c in checkpoints),
        "final_G_global": checkpoints[-1]["core"]["cybernetic"]["G_global"],
        "amplify_count": sum(1 for c in checkpoints if c["core"]["cybernetic"]["cyber_regime"] == "AMPLIFY_GT1"),
        "origin_sheet_count": sum(1 for c in checkpoints if c["origin"]["origin_trit"] == "-1_SHEET"),
        "Ds_over_Dp_range": [
            min(c["tax"]["Ds_over_Dp"] for c in checkpoints),
            max(c["tax"]["Ds_over_Dp"] for c in checkpoints),
        ],
        "checkpoints": checkpoints,
    }
    if capture_eq_slice and best_om_slice is not None:
        out["eq_slice_t"] = best_slice_t
        out["eq_slice_iz"] = iz_slice
        out["eq_slice_wz"] = best_om_slice
    return out


# ==============================================================================
# MODULE 4: 4-Panel Dark Publication Figure
# ==============================================================================
def render_figure(report: dict[str, Any], eq_slice_wz: np.ndarray, eq_slice_t: float) -> None:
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
    curves = report["phase_a"]["curves"]
    pb = report["phase_b"]

    # Panel 1: Phase A Critical Threshold Omega_crit(m) & Palinstrophy P0(m)
    ax1 = axes[0, 0]
    ax1_r = ax1.twinx()
    ms_un = [r["m"] for r in curves["untwisted"]]
    om_un = [r["Omega_crit_at_nu002"] for r in curves["untwisted"]]
    p0_un = [r["P0"] for r in curves["untwisted"]]
    ms_sp = [r["m"] for r in curves["log_spiral"]]
    om_sp = [r["Omega_crit_at_nu002"] for r in curves["log_spiral"]]
    p0_sp = [r["P0"] for r in curves["log_spiral"]]

    ax1.semilogy(ms_un, om_un, "o-", color="#58a6ff", lw=2.3, ms=5.5, label="Untwisted: Omega_crit(m, nu=0.002)")
    ax1.semilogy(ms_sp, om_sp, "s-", color="#f85149", lw=2.3, ms=5.5, label="Page-72 Log-Spiral: Omega_crit(m, nu=0.002)")
    ax1_r.semilogy(ms_sp, p0_sp, "^--", color="#ffa657", lw=1.7, ms=4.8, alpha=0.85, label="Log-Spiral Palinstrophy P0(m)")
    ax1_r.semilogy(ms_un, p0_un, "v:", color="#79c0ff", lw=1.4, ms=4.4, alpha=0.75, label="Untwisted P0(m)")
    ax1.axvline(19, color="#3fb950", ls=":", lw=1.5, label="m = 19 Alpoge-Buckmaster Arms")
    ax1.set_xticks(list(M_LIST))
    ax1.set_title("Panel 1: m-Arm Palinstrophy Wall & Critical Enstrophy Threshold (nu=0.002)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Azimuthal Harmonic Mode m")
    ax1.set_ylabel("Critical Enstrophy Omega_crit(m) [log scale]")
    ax1_r.set_ylabel("Initial Palinstrophy P0(m) [log scale]")
    ax1.grid(True, alpha=0.5)
    h1, l1 = ax1.get_legend_handles_labels()
    h1r, l1r = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h1r, l1 + l1r, fontsize=7.0, loc="upper left")

    # Panel 2: Phase B Live 64^3 m=19 Crossing: G_global(t) & Om(t)/Om0
    ax2 = axes[0, 1]
    ax2_r = ax2.twinx()
    reg_styles = [
        ("m19_subcritical", "Subcritical (2.0 * nu_crit)", "#58a6ff"),
        ("m19_threshold", "Threshold (0.5 * nu_crit)", "#ffa657"),
        ("m19_supercritical", "Supercritical (0.25 * nu_crit)", "#f85149"),
    ]
    for rk, lbl, col in reg_styles:
        cps = pb[rk]["checkpoints"]
        ts = [c["t"] for c in cps]
        gg = [c["core"]["cybernetic"]["G_global"] for c in cps]
        omr = [c["Omega_ratio"] for c in cps]
        ax2.plot(ts, gg, "o-", color=col, lw=2.3, ms=5.0, label=f"{lbl}: G_global (max={max(gg):.2f})")
        ax2_r.plot(ts, omr, "s--", color=col, lw=1.6, ms=4.2, alpha=0.80, label=f"{lbl}: Om/Om0 (max={max(omr):.2f})")
    ax2.axhline(1.0, color="#3fb950", ls=":", lw=1.8, label="Supercritical Crossing Gate (G = 1.0)")
    ax2.set_title("Panel 2: Live 64^3 m=19 Log-Spiral Threshold Crossing G_global & Om/Om0", fontsize=10.3, fontweight="bold")
    ax2.set_xlabel("Physical Time t")
    ax2.set_ylabel("Global Cybernetic Ratio <w^T S w> / (nu P)")
    ax2_r.set_ylabel("Normalized Enstrophy Omega(t) / Omega_0")
    ax2.grid(True, alpha=0.5)
    h2, l2 = ax2.get_legend_handles_labels()
    h2r, l2r = ax2_r.get_legend_handles_labels()
    ax2.legend(h2 + h2r, l2 + l2r, fontsize=6.9, loc="upper right")

    # Panel 3: Phase B Origin -1_SHEET Lock & Step 45 Ds/Dp Sheet Tax
    ax3 = axes[1, 0]
    ax3_r = ax3.twinx()
    for rk, lbl, col in reg_styles:
        cps = pb[rk]["checkpoints"]
        ts = [c["t"] for c in cps]
        oL = [c["origin"]["origin_L"] for c in cps]
        dsdp = [c["tax"]["Ds_over_Dp"] for c in cps]
        ax3.plot(ts, oL, "o-", color=col, lw=2.2, ms=4.8, label=f"{lbl}: origin L")
        ax3_r.plot(ts, dsdp, "^--", color=col, lw=1.7, ms=4.6, alpha=0.82, label=f"{lbl}: Ds/Dp")
    ax3.axhline(-1.0, color="#3fb950", ls=":", lw=1.5, label="Exact -1_SHEET (L = -1)")
    ax3_r.axhline(1.0, color="#e6edf3", ls=":", lw=1.3, label="Equal Dissipation Ds = Dp")
    ax3.set_ylim(-1.06, -0.50)
    ax3.set_title("Panel 3: Live 64^3 m=19 Origin Lode L(0) (solid) & Step 45 Sheet Tax Ds/Dp (dashed)", fontsize=10.2, fontweight="bold")
    ax3.set_xlabel("Physical Time t")
    ax3.set_ylabel("Origin Lode Shape cos(3 theta_L)")
    ax3_r.set_ylabel("Sheet-to-Pinch Dissipation Ratio Ds / Dp")
    ax3.grid(True, alpha=0.5)
    h3, l3 = ax3.get_legend_handles_labels()
    h3r, l3r = ax3_r.get_legend_handles_labels()
    ax3.legend(h3 + h3r, l3 + l3r, fontsize=6.9, loc="upper left")

    # Panel 4: Live 64^3 Equatorial Slice (z = 0.625) of Vertical Vorticity omega_z
    ax4 = axes[1, 1]
    vmax = max(float(np.max(np.abs(eq_slice_wz))), 1e-6)
    im = ax4.imshow(
        eq_slice_wz.T,
        origin="lower",
        extent=[0.0, 1.0, 0.0, 1.0],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        aspect="equal",
    )
    cbar = fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
    cbar.set_label("omega_z(x, y, z=0.625)", color="#e6edf3")
    cbar.ax.yaxis.set_tick_params(color="#c9d1d9")
    ax4.set_title(
        f"Panel 4: Live 64^3 Supercritical m=19 Spiral Arms (omega_z at z=0.625, t={eq_slice_t:.4f})",
        fontsize=10.2,
        fontweight="bold",
    )
    ax4.set_xlabel("x on T^3")
    ax4.set_ylabel("y on T^3")

    fig.suptitle(
        "Experiment #18: Breaking the m=19 Log-Spiral Palinstrophy Wall & Live 64^3 Threshold Crossing",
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
    print("=== Experiment #18: m=19 Critical Threshold Map & Live Log-Spiral Crossing ===")
    g64 = Grid3D(64)

    print("[1/4] Phase A: Scanning m in {0,3,5,7,11,13,19} (Untwisted vs Page-72 Log-Spiral)...")
    phase_a = run_phase_a_threshold_map(g64)
    nu_crit_19 = phase_a["nu_crit_19"]
    for label in ("untwisted", "log_spiral"):
        print(f"  -- {label} --")
        for row in phase_a["curves"][label]:
            print(
                f"    m={row['m']:2d} | P0={row['P0']:9.1f} | I0={row['I_stretch0']:7.1f} "
                f"| nu_crit={row['nu_crit_at_350']:.5f} | Om_crit@0.002={row['Omega_crit_at_nu002']:9.1f} "
                f"| sym={row['rstar_sym_err0']:.2e}"
            )

    print(f"[2/4] Phase B: Evolving 3 Live 64^3 m=19 Log-Spiral Flows (nu_crit_19={nu_crit_19:.6f})...")
    pb_specs = [
        ("m19_subcritical", 2.0 * nu_crit_19, False),
        ("m19_threshold", 0.5 * nu_crit_19, False),
        ("m19_supercritical", 0.25 * nu_crit_19, True),
    ]
    phase_b: dict[str, Any] = {}
    eq_slice_wz: np.ndarray | None = None
    eq_slice_t = 0.0
    for rk, nu_val, cap in pb_specs:
        res = run_phase_b_m19(g64, rk, nu=nu_val, T=0.10, n_samples=8, capture_eq_slice=cap)
        if cap:
            eq_slice_wz = res.pop("eq_slice_wz")
            eq_slice_t = float(res["eq_slice_t"])
        phase_b[rk] = res
        print(
            f"  [64^3] {rk:18s} | nu={nu_val:.6f} | sym_max={res['max_rstar_sym_err']:.2e} "
            f"| G=[{res['checkpoints'][0]['core']['cybernetic']['G_global']:.2f}..{res['max_G_global']:.2f}] "
            f"| Om_max={res['max_Omega_ratio']:.3f} | Ds/Dp={res['Ds_over_Dp_range'][0]:.2f}..{res['Ds_over_Dp_range'][1]:.2f} "
            f"| amp={res['amplify_count']}/9 ({res['wall_sec']}s)"
        )

    assert eq_slice_wz is not None
    all_runs = list(phase_b.values())
    max_leray_err = max(r["leray_hopf_rel_err"] for r in all_runs)
    max_sym_err = max(r["max_rstar_sym_err"] for r in all_runs)
    max_betchov_err = max(r["max_betchov_rel_err"] for r in all_runs)
    assert max_leray_err < 1e-3, f"Leray error too high: {max_leray_err}"
    assert max_sym_err < 1e-10, f"R_* symmetry drifted too high: {max_sym_err}"
    assert max_betchov_err < 1e-12, f"Betchov error too high: {max_betchov_err}"
    assert phase_b["m19_threshold"]["max_G_global"] > 1.0
    assert phase_b["m19_supercritical"]["max_Omega_ratio"] > 1.0

    print("[3/4] Compiling BSA-R 3-Pass Hypercube & Running RPipe Audits...")
    compiler = BsaRHypercubeCompiler(
        axes=("regime", "m_arms", "origin_trit", "cyber_regime"),
        name="exp18_m19_threshold_cube",
    )
    for res in all_runs:
        rk = res["regime"]
        for cp in res["checkpoints"]:
            rid = f"{rk}_s{cp['step_idx']}"
            rec = LuaDynamicRecord(record_id=rid)
            rec.set_attr("t", cp["t"]).set_attr("Omega_ratio", cp["Omega_ratio"])
            rec.add_cell(
                coords={
                    "regime": rk,
                    "m_arms": "19",
                    "origin_trit": cp["origin"]["origin_trit"],
                    "cyber_regime": cp["core"]["cybernetic"]["cyber_regime"],
                },
                weight=float(max(cp["core"]["cybernetic"]["G_global"], 0.0)),
                cluster_id=rid,
                payload={"Ds_over_Dp": cp["tax"]["Ds_over_Dp"], "origin_L": cp["origin"]["origin_L"]},
            )
            compiler.register(rec)

    slab = compiler.compile_three_pass()
    amp_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(cyber_regime="AMPLIFY_GT1").rows
    con_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(cyber_regime="CONTRACT_LE1").rows
    expected_amp = sum(r["amplify_count"] for r in all_runs)
    assert len(amp_rows) == expected_amp, f"RPipe amplify mismatch: {len(amp_rows)} != {expected_amp}"

    print("[4/4] Writing Report, Figure & Manifest...")
    report = {
        "experiment": "Experiment #18: m=19 Critical Threshold Map & Live Log-Spiral Crossing",
        "attestation": "probabilistic_structural",
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        "max_leray_hopf_rel_err": max_leray_err,
        "max_rstar_sym_err": max_sym_err,
        "max_betchov_rel_err": max_betchov_err,
        "bsar_rats_sha256": slab["rats_sha256"],
        "bsar_amplify_row_count": len(amp_rows),
        "bsar_contract_row_count": len(con_rows),
        "phase_a": phase_a,
        "phase_b": phase_b,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    render_figure(report, eq_slice_wz=eq_slice_wz, eq_slice_t=eq_slice_t)

    manifest = {
        "experiment": 18,
        "attestation": "probabilistic_structural",
        "all_ok": True,
        "nu_crit_19": nu_crit_19,
        "max_leray_hopf_rel_err": max_leray_err,
        "max_rstar_sym_err": max_sym_err,
        "max_betchov_rel_err": max_betchov_err,
        "bsar_rats_sha256": slab["rats_sha256"],
        "bsar_amplify_row_count": len(amp_rows),
        "bsar_contract_row_count": len(con_rows),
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
        f"| amp={len(amp_rows)} con={len(con_rows)} | max_leray={max_leray_err:.2e} | max_sym={max_sym_err:.2e}"
    )


if __name__ == "__main__":
    main()
