"""
Experiment #13: 3D Trefoil Knot Cobordism Visualizer & Phase-Coherence
(Phi_coh vs. Active Hilbert Dimension D_Omega) Forensic Probe on T^3.

Visualizes a genuine 3D (2, 3) trefoil vortex-knot undergoing viscous pair-of-pants
cobordism into a fragmented multi-ring Kelvin Hydra (nu = 0.002, N = 48^3 ->
64^3 eval grid), while directly testing the Reverse-Math Phase-Dispersion
Splitting hypothesis:
    Phi_coh(t) = ||omega(.,t)||_inf / sum_k w_k |omega_hat(k,t)|  ~  D_Omega(t)^(-gamma)

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero modifications to
    bsar/hypercube.py, solver_3d.py, Lean modules, or Experiments #1-#12.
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
from matplotlib.gridspec import GridSpec
import numpy as np

BSAR_ROOT = Path(r"C:\Users\Vivian\Desktop\DreamLLM\bsa-r")
if str(BSAR_ROOT) not in sys.path:
    sys.path.insert(0, str(BSAR_ROOT))

from bsar.hypercube import hilbert_nd_to_d  # noqa: E402
from experiment6_self_similar_hopf_lab import sha256_file  # noqa: E402
from experiment12_stretch_twist_fold_hydra_lab import (  # noqa: E402
    build_hydra_ic,
    compute_hilbert_dimension,
    track_bsar_hilbert_branches,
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
SCRIPT_PATH = LAB_DIR / "experiment13_trefoil_cobordism_viz.py"
PNG_PATH = LAB_DIR / "experiment13_trefoil_cobordism_viz.png"
ARTIFACT_PNG_PATH = ARTIFACT_DIR / "experiment13_trefoil_cobordism_viz.png"
REPORT_PATH = LAB_DIR / "experiment13_report.json"
MANIFEST_PATH = LAB_DIR / "experiment13_manifest.json"


# ==============================================================================
# MODULE 1: Phase-Coherence, Helicity & Sparse BSA-R 3D Volumetric Cloud
# ==============================================================================
def extract_3d_core_cloud(
    eval_grid: Grid3D,
    om_abs: np.ndarray,
    u_phys: np.ndarray,
    om_phys: np.ndarray,
    thresh: float = 0.42,
    max_pts: int = 4200,
) -> dict[str, np.ndarray]:
    """Extract BSA-R Hilbert-sorted sparse 3D core cloud preserving uniform strand density."""
    N = eval_grid.N
    bits = (N - 1).bit_length()
    om_inf = float(np.max(om_abs))
    mask = om_abs >= thresh * max(om_inf, 1e-30)
    ix, iy, iz = np.nonzero(mask)
    n_tot = len(ix)

    d_keys = np.array(
        [hilbert_nd_to_d((int(ix[k]), int(iy[k]), int(iz[k])), bits=bits) for k in range(n_tot)],
        dtype=np.int64,
    )
    order = np.argsort(d_keys)
    ix, iy, iz = ix[order], iy[order], iz[order]

    if n_tot > max_pts:
        pick = np.linspace(0, n_tot - 1, max_pts, dtype=int)
        ix, iy, iz = ix[pick], iy[pick], iz[pick]

    x = eval_grid.x[ix, iy, iz]
    y = eval_grid.y[ix, iy, iz]
    z = eval_grid.z[ix, iy, iz]
    w_norm = om_abs[ix, iy, iz] / max(om_inf, 1e-30)
    hel_loc = (
        u_phys[0, ix, iy, iz] * om_phys[0, ix, iy, iz]
        + u_phys[1, ix, iy, iz] * om_phys[1, ix, iy, iz]
        + u_phys[2, ix, iy, iz] * om_phys[2, ix, iy, iz]
    )
    return {
        "x": x,
        "y": y,
        "z": z,
        "w_norm": w_norm,
        "hel_loc": hel_loc,
        "n_raw": n_tot,
        "n_plotted": len(x),
    }


def compute_phase_coherence_and_helicity(
    grid: Grid3D,
    u_hat: np.ndarray,
    eval_grid: Grid3D,
    capture_cloud: bool = False,
) -> dict[str, Any]:
    """Compute Phi_coh, spectral & physical Moffatt helicity, Hilbert dim, and BSA-R branches."""
    hilb = compute_hilbert_dimension(grid, u_hat)
    omega_hat = np.cross(grid.ik, u_hat, axis=0)
    om_mag_k = np.sqrt(np.sum(np.abs(omega_hat) ** 2, axis=0))
    l1_omega_hat = float(np.sum(grid.w_rfft * om_mag_k))
    helicity_spec = float(
        np.sum(grid.w_rfft * np.real(np.sum(np.conj(u_hat) * omega_hat, axis=0)))
    )

    pu_hat = pad_spectrum(grid, u_hat, eval_grid)
    u_phys = ifft_norm(eval_grid, pu_hat)
    om_phys = ifft_norm(eval_grid, np.cross(eval_grid.ik, pu_hat, axis=0))
    om_abs = np.sqrt(np.sum(om_phys * om_phys, axis=0))
    om_inf = float(np.max(om_abs))
    helicity_phys = float(np.mean(np.sum(u_phys * om_phys, axis=0)))

    phi_coh = om_inf / max(l1_omega_hat, 1e-30)
    branches = track_bsar_hilbert_branches(eval_grid, om_phys, om_abs, om_inf)

    res: dict[str, Any] = {
        "omega_inf": om_inf,
        "l1_omega_hat": l1_omega_hat,
        "phi_coh": phi_coh,
        "helicity_spec": helicity_spec,
        "helicity_phys": helicity_phys,
        "helicity_rel_diff": abs(helicity_phys - helicity_spec) / max(abs(helicity_spec), 1e-12),
        "hilbert_dim": hilb,
        "branches": branches,
    }
    if capture_cloud:
        res["cloud"] = extract_3d_core_cloud(eval_grid, om_abs, u_phys, om_phys)
    return res


# ==============================================================================
# MODULE 2: Node 1 Pre-Flight Gates
# ==============================================================================
def run_preflight_exp13(eval_grid: Grid3D) -> dict[str, Any]:
    g48 = Grid3D(48)

    # Gate 1: Exact single-mode phase coherence Phi_coh == 1.0000 & zero helicity
    u_single = np.zeros((3, g48.N, g48.N, g48.N // 2 + 1), dtype=np.complex128)
    u_single[1, 1, 0, 0] = -0.5j / TWO_PI
    u_single[1, -1, 0, 0] = +0.5j / TWO_PI
    m_single = compute_phase_coherence_and_helicity(g48, u_single, eval_grid, capture_cloud=False)
    phi_err = abs(m_single["phi_coh"] - 1.0)
    assert phi_err < 1e-12, f"Single-mode Phi_coh expected 1.0, got {m_single['phi_coh']}"
    assert abs(m_single["helicity_phys"]) < 1e-12, (
        f"2D shear helicity should vanish, got {m_single['helicity_phys']}"
    )

    # Gate 2: Trefoil knot nonzero helicity, Parseval exactness, and BSA-R Hilbert bijectivity
    u_tref = build_hydra_ic(g48, "trefoil_knot_bundle", target_omega=350.0)
    m_tref = compute_phase_coherence_and_helicity(g48, u_tref, eval_grid, capture_cloud=True)
    assert abs(m_tref["helicity_phys"]) > 0.05, f"Trefoil helicity too small: {m_tref['helicity_phys']}"
    assert m_tref["helicity_rel_diff"] < 1e-11, (
        f"Parseval vs physical helicity mismatch: {m_tref['helicity_rel_diff']}"
    )
    assert m_tref["branches"]["hilbert_bijective_ok"], "BSA-R Hilbert bijectivity failed"

    return {
        "single_mode_phi_coh": m_single["phi_coh"],
        "single_mode_phi_err": phi_err,
        "single_mode_helicity": m_single["helicity_phys"],
        "trefoil_t0_helicity_spec": m_tref["helicity_spec"],
        "trefoil_t0_helicity_phys": m_tref["helicity_phys"],
        "trefoil_t0_helicity_rel_diff": m_tref["helicity_rel_diff"],
        "trefoil_t0_phi_coh": m_tref["phi_coh"],
        "trefoil_t0_D_Omega": m_tref["hilbert_dim"]["D_Omega"],
        "trefoil_t0_n_branches": m_tref["branches"]["n_branches"],
    }


# ==============================================================================
# MODULE 3: Trefoil Cobordism Simulation & 6-Panel 3D+2D Figure
# ==============================================================================
def run_trefoil_cobordism(
    grid: Grid3D,
    eval_grid: Grid3D,
    nu: float = 0.002,
    T: float = 0.18,
    n_samples: int = 12,
    cfl: float = 0.45,
    dt_max: float = 0.005,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t0_wall = time.perf_counter()
    u_hat = build_hydra_ic(grid, "trefoil_knot_bundle", target_omega=350.0)
    k2_visc = (TWO_PI ** 2) * nu * grid.k2

    s0 = spectral_scalars(grid, u_hat, nu=nu)
    E0 = s0["E"]
    prev_om = s0["Omega"]
    int_om = 0.0
    max_tail = s0["tail_enstrophy_frac"]

    sample_times = np.linspace(0.0, T, n_samples + 1)
    cloud_indices = {0, 4, 8, 12}  # t = 0.00, 0.06, 0.12, 0.18

    m0 = compute_phase_coherence_and_helicity(grid, u_hat, eval_grid, capture_cloud=True)
    cloud0 = m0.pop("cloud")
    snapshots_3d = [{"t": 0.0, "meta": m0, "cloud": cloud0}]
    checkpoints = [
        {
            "t": 0.0,
            "E": s0["E"],
            "Omega": s0["Omega"],
            "P": s0["P"],
            "tail_enstrophy_frac": s0["tail_enstrophy_frac"],
            **m0,
        }
    ]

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
            want_cloud = next_idx in cloud_indices
            m_now = compute_phase_coherence_and_helicity(grid, u_hat, eval_grid, capture_cloud=want_cloud)
            if want_cloud:
                cloud_now = m_now.pop("cloud")
                snapshots_3d.append({"t": t, "meta": m_now, "cloud": cloud_now})
            checkpoints.append(
                {
                    "t": t,
                    "E": sc["E"],
                    "Omega": sc["Omega"],
                    "P": sc["P"],
                    "tail_enstrophy_frac": sc["tail_enstrophy_frac"],
                    **m_now,
                }
            )
            next_idx += 1

    u_hat = enforce_real_divfree(grid, u_hat)
    s_fin = spectral_scalars(grid, u_hat, nu=nu)
    leray_err = abs(s_fin["E"] + nu * int_om - E0) / max(E0, 1e-30)

    # Power-law fit Phi_coh ~ C * D_Omega^(-gamma)
    d_arr = np.array([c["hilbert_dim"]["D_Omega"] for c in checkpoints], dtype=np.float64)
    p_arr = np.array([c["phi_coh"] for c in checkpoints], dtype=np.float64)
    slope, intercept = np.polyfit(np.log(d_arr), np.log(p_arr), 1)
    gamma_fit = float(-slope)
    r2_fit = float(np.corrcoef(np.log(d_arr), np.log(p_arr))[0, 1] ** 2)

    h0 = checkpoints[0]["helicity_phys"]
    g0 = checkpoints[0]["branches"]["gamma_max"]
    summary = {
        "N": grid.N,
        "nu": nu,
        "T": T,
        "steps": step,
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "leray_hopf_rel_err": leray_err,
        "max_tail_enstrophy_frac": max_tail,
        "H0": h0,
        "H_final": checkpoints[-1]["helicity_phys"],
        "H_final_ratio": checkpoints[-1]["helicity_phys"] / h0,
        "gamma_max_0": g0,
        "gamma_max_final": checkpoints[-1]["branches"]["gamma_max"],
        "gamma_max_final_ratio": checkpoints[-1]["branches"]["gamma_max"] / max(g0, 1e-30),
        "branches_0": checkpoints[0]["branches"]["n_branches"],
        "branches_final": checkpoints[-1]["branches"]["n_branches"],
        "D_Omega_0": float(d_arr[0]),
        "D_Omega_max": float(np.max(d_arr)),
        "Phi_coh_0": float(p_arr[0]),
        "Phi_coh_min": float(np.min(p_arr)),
        "Phi_coh_final": float(p_arr[-1]),
        "pds_gamma_fit": gamma_fit,
        "pds_prefactor_fit": float(math.exp(intercept)),
        "pds_loglog_r2": r2_fit,
        "checkpoints": checkpoints,
    }
    return summary, snapshots_3d


def render_figure(summary: dict[str, Any], snapshots_3d: list[dict[str, Any]]) -> None:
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

    fig = plt.figure(figsize=(18.4, 10.8), dpi=160)
    gs_outer = GridSpec(2, 1, figure=fig, height_ratios=[1.18, 0.95], hspace=0.28)
    gs_top = gs_outer[0].subgridspec(1, 4, wspace=0.12)
    gs_bot = gs_outer[1].subgridspec(1, 2, wspace=0.34)

    stage_labels = [
        "t = 0.00: Trefoil (2,3) Knot",
        "t = 0.06: Pair-of-Pants Saddle",
        "t = 0.12: Ring Shedding",
        "t = 0.18: Shredded Kelvin Hydra",
    ]
    h0 = summary["H0"]
    g0 = summary["gamma_max_0"]

    for idx, (snap, st_lbl) in enumerate(zip(snapshots_3d, stage_labels)):
        ax = fig.add_subplot(gs_top[0, idx], projection="3d")
        ax.set_facecolor("#0d1117")
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor((0.08, 0.10, 0.14, 0.85))
            pane.set_edgecolor("#30363d")

        cl = snap["cloud"]
        mt = snap["meta"]
        sizes = 4.0 + 22.0 * (cl["w_norm"] ** 2)
        ax.scatter(
            cl["x"], cl["y"], cl["z"],
            c=cl["w_norm"], cmap="inferno", vmin=0.35, vmax=1.0,
            s=sizes, alpha=0.80, depthshade=True, edgecolors="none",
        )
        ax.set_xlim(0.16, 0.84)
        ax.set_ylim(0.16, 0.84)
        ax.set_zlim(0.16, 0.84)
        ax.view_init(elev=28, azim=38)
        ax.tick_params(colors="#8b949e", labelsize=7)
        ax.set_xlabel("x", fontsize=8, labelpad=1)
        ax.set_ylabel("y", fontsize=8, labelpad=1)
        ax.set_zlabel("z", fontsize=8, labelpad=1)

        subtitle = (
            f"{st_lbl}\n"
            f"Branches={mt['branches']['n_branches']} | G_max={mt['branches']['gamma_max']/g0:.2f}x\n"
            f"H/H0={mt['helicity_phys']/h0:.2f} | Phi_coh={mt['phi_coh']:.3f} | D_Om={mt['hilbert_dim']['D_Omega']:.0f}"
        )
        ax.set_title(subtitle, fontsize=9.2, fontweight="bold", pad=6)

    # Bottom-Left: Cobordism Topology (Helicity H/H0, Gamma_max/G0, Branches N_br)
    ax_bl = fig.add_subplot(gs_bot[0, 0])
    ax_bl_r = ax_bl.twinx()
    cps = summary["checkpoints"]
    ts = [c["t"] for c in cps]
    h_norm = [c["helicity_phys"] / h0 for c in cps]
    g_norm = [c["branches"]["gamma_max"] / g0 for c in cps]
    n_br = [c["branches"]["n_branches"] for c in cps]

    ax_bl.plot(ts, h_norm, "o-", color="#58a6ff", lw=2.3, ms=5.0, label="Topological Helicity H(t) / H(0)")
    ax_bl.plot(ts, g_norm, "s-", color="#f0883e", lw=2.3, ms=4.8, label="Max Branch Circulation Gamma_max(t) / G0")
    ax_bl_r.plot(ts, n_br, "^--", color="#bc8cff", lw=2.0, ms=5.0, label="BSA-R Sparse Branches N_branches(t)")

    ax_bl.set_ylim(0.0, 1.08)
    ax_bl.set_title("Cobordism Signature: Helicity & Pair-of-Pants Hydra (nu=.002)", fontsize=10.8, fontweight="bold")
    ax_bl.set_xlabel("Physical Time t")
    ax_bl.set_ylabel("Normalized Ratio (H / H0, Gamma_max / G0)")
    ax_bl_r.set_ylabel("Sparse Branches N_branches(t)")
    ax_bl.grid(True, alpha=0.5)
    hb1, lb1 = ax_bl.get_legend_handles_labels()
    hb2, lb2 = ax_bl_r.get_legend_handles_labels()
    ax_bl.legend(hb1 + hb2, lb1 + lb2, fontsize=8.2, loc="center left")

    # Bottom-Right: Reverse-Math PDS Log-Log Scaling (Phi_coh vs D_Omega)
    ax_br = fig.add_subplot(gs_bot[0, 1])
    d_arr = np.array([c["hilbert_dim"]["D_Omega"] for c in cps], dtype=np.float64)
    p_arr = np.array([c["phi_coh"] for c in cps], dtype=np.float64)
    t_arr = np.array(ts, dtype=np.float64)

    ax_br.plot(d_arr, p_arr, "-", color="#8b949e", lw=1.4, alpha=0.65)
    sc_plot = ax_br.scatter(
        d_arr, p_arr, c=t_arr, cmap="plasma", s=70, zorder=4, edgecolors="#e6edf3", linewidths=0.7
    )
    cbar = fig.colorbar(sc_plot, ax=ax_br, pad=0.02)
    cbar.set_label("Time t", fontsize=9)

    d_line = np.geomspace(d_arr.min() * 0.9, d_arr.max() * 1.1, 80)
    p_fit = summary["pds_prefactor_fit"] * (d_line ** (-summary["pds_gamma_fit"]))
    ax_br.plot(
        d_line, p_fit, "--", color="#3fb950", lw=2.2,
        label=f"Measured PDS Fit: Phi_coh ~ D_Om^(-{summary['pds_gamma_fit']:.3f}) (R^2={summary['pds_loglog_r2']:.3f})",
    )
    p_rand = p_arr[0] * ((d_line / d_arr[0]) ** (-0.5))
    ax_br.plot(
        d_line, p_rand, ":", color="#f85149", lw=1.8,
        label="Random-Phase Baseline Slope: D_Om^(-0.500)",
    )

    ax_br.set_xscale("log")
    ax_br.set_yscale("log")
    ax_br.set_title("Reverse-Math PDS Law: Phase Coherence Phi_coh vs. Hilbert Dimension D_Omega", fontsize=11.0, fontweight="bold")
    ax_br.set_xlabel("Active Enstrophy Hilbert Dimension D_Omega(t) [log scale]")
    ax_br.set_ylabel("Fourier Phase Coherence Phi_coh(t) [log scale]")
    ax_br.grid(True, which="both", alpha=0.4)
    ax_br.legend(fontsize=8.2, loc="lower left")

    fig.suptitle(
        "Experiment #13: 3D Trefoil Knot Cobordism (nu = 0.002) & Reverse-Math Phase-Dispersion Splitting",
        fontsize=14.2,
        fontweight="bold",
        y=0.982,
    )
    fig.savefig(PNG_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(PNG_PATH, ARTIFACT_PNG_PATH)


# ==============================================================================
# MAIN RUNNER
# ==============================================================================
def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment #13: 3D Trefoil Knot Cobordism Visualizer & Phase-Coherence Probe ===")
    eval_grid = Grid3D(64)

    print("[1/3] Running Node 1 Pre-Flight Gates...")
    preflight = run_preflight_exp13(eval_grid)
    print(
        f"  PRE-FLIGHT PASS | 1-mode Phi_coh={preflight['single_mode_phi_coh']:.6f} "
        f"| Trefoil H0={preflight['trefoil_t0_helicity_phys']:.4f} "
        f"(rel_diff={preflight['trefoil_t0_helicity_rel_diff']:.2e}) "
        f"| Phi_coh(0)={preflight['trefoil_t0_phi_coh']:.4f}"
    )

    print("[2/3] Evolving 3D Trefoil (2,3) Knot (N = 48^3, nu = 0.002, T = 0.18)...")
    g48 = Grid3D(48)
    summary, snapshots_3d = run_trefoil_cobordism(g48, eval_grid, nu=0.002, T=0.18, n_samples=12)
    assert summary["leray_hopf_rel_err"] < 1e-3, f"Leray error too high: {summary['leray_hopf_rel_err']}"

    print("[3/3] Rendering 6-Panel 3D+2D Cobordism Figure & Saving Manifest...")
    render_figure(summary, snapshots_3d)

    report = {
        "experiment": "Experiment #13: 3D Trefoil Knot Cobordism Visualizer & Phase-Coherence Probe",
        "attestation": "probabilistic_structural",
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        "preflight": preflight,
        "summary": summary,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    manifest = {
        "experiment": 13,
        "attestation": "probabilistic_structural",
        "all_ok": True,
        "leray_hopf_rel_err": summary["leray_hopf_rel_err"],
        "pds_gamma_fit": summary["pds_gamma_fit"],
        "pds_loglog_r2": summary["pds_loglog_r2"],
        "H_final_ratio": summary["H_final_ratio"],
        "branches_0": summary["branches_0"],
        "branches_final": summary["branches_final"],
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
        f"DONE in {report['total_wall_sec']}s | H/H0={summary['H_final_ratio']:.3f} "
        f"| Branches={summary['branches_0']}->{summary['branches_final']} "
        f"| Phi_coh={summary['Phi_coh_0']:.3f}->{summary['Phi_coh_final']:.3f} "
        f"| PDS gamma={summary['pds_gamma_fit']:.3f} (R^2={summary['pds_loglog_r2']:.3f})"
    )


if __name__ == "__main__":
    main()
