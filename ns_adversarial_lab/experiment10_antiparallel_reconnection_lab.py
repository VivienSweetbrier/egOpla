"""
Experiment #10: Full-3D Kerr / Moffatt-Kimura Head-On Antiparallel Vortex-Tube
Reconnection & Orthogonal-Collision Lab on T^3 = [0, 1)^3.

Corrects the Biot-Savart / LIA curvature arch orientation so antiparallel tubes
drive HEAD-ON into each other from t = 0, then tracks the full collision pinch,
Route-2 gap g_Route2, Step 25 axial pressure saddles (Pi_ww < 0), and
Step 36/37 directional-twist viscous brake (P_dir / P) across 48^3 and 64^3.

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero modifications to
    solver_3d.py, Lean modules, or Experiments #1-#9.
  - Node 1 Pre-Flight verifies:
      (1) Actual Biot-Savart head-on collision velocity at z = 0.5:
          u_x(left center) > +0.5 AND u_x(right center) < -0.5
      (2) Initial tail_enstrophy_frac < 1e-3 on all 3 ICs at N = 48^3
      (3) Exact div_free / betchov / poisson / orthog < 1e-12 &
          P_mag + P_dir == P_spectral < 1e-11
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
    _get_pgrid,
    _wrapped_delta,
    biot_savart_from_vorticity,
    compute_route2_and_twist,
)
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
SCRIPT_PATH = LAB_DIR / "experiment10_antiparallel_reconnection_lab.py"
PNG_PATH = LAB_DIR / "experiment10_antiparallel_reconnection.png"
ARTIFACT_PNG_PATH = ARTIFACT_DIR / "experiment10_antiparallel_reconnection.png"
REPORT_PATH = LAB_DIR / "experiment10_report.json"
MANIFEST_PATH = LAB_DIR / "experiment10_manifest.json"


# ==============================================================================
# MODULE 1: 3 Head-On Collision 3D Initial Conditions (exact Omega_0 = 350.0)
# ==============================================================================
def build_collision_ic(
    grid: Grid3D, scenario: str, target_omega: float = 350.0
) -> np.ndarray:
    dx = _wrapped_delta(grid.x, 0.5)
    dy = _wrapped_delta(grid.y, 0.5)
    dz = _wrapped_delta(grid.z, 0.5)
    phi_z = TWO_PI * dz
    phi_y = TWO_PI * dy

    if scenario == "kerr_headon_antiparallel":
        # +y-arched antiparallel pair: Biot-Savart drives ux_left > 0, ux_right < 0 (head-on!)
        x1 = -0.095 + 0.035 * np.cos(phi_z)
        x2 = +0.095 - 0.035 * np.cos(phi_z)
        y1 = +0.065 * np.cos(phi_z)
        y2 = +0.065 * np.cos(phi_z)
        dx1_dz = -0.035 * TWO_PI * np.sin(phi_z)
        dx2_dz = +0.035 * TWO_PI * np.sin(phi_z)
        dy1_dz = -0.065 * TWO_PI * np.sin(phi_z)
        dy2_dz = -0.065 * TWO_PI * np.sin(phi_z)

        sig2 = 0.060 ** 2
        g1 = np.exp(-(((dx - x1) ** 2) + ((dy - y1) ** 2)) / sig2)
        g2 = np.exp(-(((dx - x2) ** 2) + ((dy - y2) ** 2)) / sig2)

        om_x = g1 * dx1_dz - g2 * dx2_dz
        om_y = g1 * dy1_dz - g2 * dy2_dz
        om_z = g1 - g2
        omega_phys = np.stack([om_x, om_y, om_z], axis=0)
        return biot_savart_from_vorticity(grid, omega_phys, target_omega=target_omega)

    elif scenario == "moffatt_tilted_arches":
        # Moffatt-Kimura tilted X-collision with strong +y head-on self-induction arch
        x1 = -0.088 + 0.038 * np.cos(phi_z)
        x2 = +0.088 - 0.038 * np.cos(phi_z)
        y1 = +0.080 * np.cos(phi_z) + 0.025 * np.sin(phi_z)
        y2 = +0.080 * np.cos(phi_z) - 0.025 * np.sin(phi_z)
        dx1_dz = -0.038 * TWO_PI * np.sin(phi_z)
        dx2_dz = +0.038 * TWO_PI * np.sin(phi_z)
        dy1_dz = -0.080 * TWO_PI * np.sin(phi_z) + 0.025 * TWO_PI * np.cos(phi_z)
        dy2_dz = -0.080 * TWO_PI * np.sin(phi_z) - 0.025 * TWO_PI * np.cos(phi_z)

        sig2 = 0.060 ** 2
        g1 = np.exp(-(((dx - x1) ** 2) + ((dy - y1) ** 2)) / sig2)
        g2 = np.exp(-(((dx - x2) ** 2) + ((dy - y2) ** 2)) / sig2)

        om_x = g1 * dx1_dz - g2 * dx2_dz
        om_y = g1 * dy1_dz - g2 * dy2_dz
        om_z = g1 - g2
        omega_phys = np.stack([om_x, om_y, om_z], axis=0)
        return biot_savart_from_vorticity(grid, omega_phys, target_omega=target_omega)

    elif scenario == "orthogonal_cross_tubes":
        # Boratav-Pelz-Zabusky 90-degree crossing tubes bowed toward x=0
        x1 = -0.065 + 0.020 * np.cos(phi_z)
        dx1_dz = -0.020 * TWO_PI * np.sin(phi_z)
        x2 = +0.065 - 0.020 * np.cos(phi_y)
        dx2_dy = +0.020 * TWO_PI * np.sin(phi_y)

        sig2 = 0.062 ** 2
        g1 = np.exp(-(((dx - x1) ** 2) + (dy ** 2)) / sig2)
        g2 = np.exp(-(((dx - x2) ** 2) + (dz ** 2)) / sig2)

        om_x = g1 * dx1_dz + g2 * dx2_dy
        om_y = g2
        om_z = g1
        omega_phys = np.stack([om_x, om_y, om_z], axis=0)
        return biot_savart_from_vorticity(grid, omega_phys, target_omega=target_omega)

    else:
        raise ValueError(f"Unknown scenario: {scenario}")


# ==============================================================================
# MODULE 2: Node 1 Pre-Flight Gate (Head-On LIA Drive + Spectral Exactness)
# ==============================================================================
def run_preflight_exp10() -> dict:
    g48 = Grid3D(48)
    u0_kerr = build_collision_ic(g48, "kerr_headon_antiparallel", target_omega=350.0)
    u_phys = ifft_norm(g48, u0_kerr)  # (3, N, N, N)

    # Evaluate u_x at left and right tube centers on z = 0.5 (index k = 24)
    k_mid = g48.N // 2
    i_left = int(np.argmin(np.abs(g48.x[:, 0, 0] - (0.5 - 0.060))))
    i_right = int(np.argmin(np.abs(g48.x[:, 0, 0] - (0.5 + 0.060))))
    j_apex = int(np.argmin(np.abs(g48.y[0, :, 0] - (0.5 + 0.065))))

    ux_left = float(u_phys[0, i_left, j_apex, k_mid])
    ux_right = float(u_phys[0, i_right, j_apex, k_mid])
    uy_mid = float(0.5 * (u_phys[1, i_left, j_apex, k_mid] + u_phys[1, i_right, j_apex, k_mid]))
    assert ux_left > 0.5 and ux_right < -0.5, (
        f"Head-on collision velocity failed: ux_left={ux_left}, ux_right={ux_right}"
    )

    ic_tails = {}
    for sc in ["kerr_headon_antiparallel", "moffatt_tilted_arches", "orthogonal_cross_tubes"]:
        u_ic = build_collision_ic(g48, sc, target_omega=350.0)
        t_frac = spectral_scalars(g48, u_ic, nu=0.002)["tail_enstrophy_frac"]
        assert t_frac < 1e-3, f"IC {sc} tail too high: {t_frac}"
        ic_tails[sc] = t_frac

    g32 = Grid3D(32)
    u32 = build_collision_ic(g32, "kerr_headon_antiparallel", target_omega=350.0)
    au = compute_route2_and_twist(g32, u32, nu=0.002, compute_residuals=True)
    assert au["palinstrophy_split_rel_err"] < 1e-11
    for rk, rv in au["residuals"].items():
        assert rv < 1e-12, f"Residual {rk} failed: {rv}"

    return {
        "kerr_headon_ux_left": ux_left,
        "kerr_headon_ux_right": ux_right,
        "kerr_mutual_uy_apex": uy_mid,
        "ic_tail_enstrophy_frac_N48": ic_tails,
        "palinstrophy_split_rel_err_N32": au["palinstrophy_split_rel_err"],
        "residuals_N32_kerr": au["residuals"],
    }


# ==============================================================================
# MODULE 3: 3D IFRK4 Collision Runner + Midplane Extractor
# ==============================================================================
def extract_midplane_vorticity(grid: Grid3D, u_hat: np.ndarray) -> np.ndarray:
    """Return |omega|(x, y, z=0.5) on padded grid for crisp midplane pinch figure."""
    pgrid = _get_pgrid(grid)
    pu_hat = pad_spectrum(grid, u_hat, pgrid)
    omega_hat = np.cross(pgrid.ik, pu_hat, axis=0)
    omega = ifft_norm(pgrid, omega_hat)
    om_mag = np.sqrt(np.sum(omega ** 2, axis=0))
    return om_mag[:, :, pgrid.N // 2].copy()


def run_collision_3d(
    grid: Grid3D,
    scenario: str,
    nu: float,
    T: float = 0.22,
    n_samples: int = 7,
    cfl: float = 0.45,
    dt_max: float = 0.005,
    save_midplane: bool = False,
) -> tuple[dict[str, Any], np.ndarray | None]:
    t0_wall = time.perf_counter()
    u_hat = build_collision_ic(grid, scenario, target_omega=350.0)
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
    checkpoints = [{"t": 0.0, **compute_route2_and_twist(grid, u_hat, nu=nu)}]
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
    midplane_peak = extract_midplane_vorticity(grid, peak_u_hat) if save_midplane else None

    max_w_inf = max(c["omega_inf"] for c in checkpoints + [peak_autopsy])
    res = {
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
        "peak_omega_inf": max_w_inf,
        "omega_inf_amp_ratio": max_w_inf / max(checkpoints[0]["omega_inf"], 1e-30),
        "max_tail_enstrophy_frac": max(h["tail_enstrophy_frac"] for h in history),
        "leray_hopf_rel_err": leray_err,
        "peak_autopsy": peak_autopsy,
        "checkpoints": checkpoints,
    }
    return res, midplane_peak


# ==============================================================================
# MODULE 4: 4-Panel Dark Publication Figure
# ==============================================================================
def render_figure(report: dict, midplane_64: np.ndarray) -> None:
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
    sw1 = report["sweep1_N48_nu002"]
    sw2 = report["sweep2_N48_nu001"]
    sw3 = report["sweep3_N64_nu002"]
    winner = report["winner_scenario"]

    sc_styles = [
        ("kerr_headon_antiparallel", "Kerr Head-On Antiparallel", "#58a6ff"),
        ("moffatt_tilted_arches", "Moffatt Tilted X-Arches", "#3fb950"),
        ("orthogonal_cross_tubes", "Orthogonal 90-deg Cross", "#f0883e"),
    ]

    # Panel 1: Omega(t)/Omega0 (solid) & |omega|_inf/|omega_0|_inf (dashed) + nu=0.001 (dotted)
    ax1 = axes[0, 0]
    for sk, lbl, col in sc_styles:
        c2 = sw1[sk]["checkpoints"]
        t2 = [c["t"] for c in c2]
        om2 = [c["Omega"] / 350.0 for c in c2]
        wi2 = [c["omega_inf"] / c2[0]["omega_inf"] for c in c2]
        ax1.plot(t2, om2, "o-", color=col, lw=2.2, ms=4.2, label=f"{lbl}: Om (nu=.002)")
        ax1.plot(t2, wi2, "--", color=col, lw=1.7, alpha=0.85, label=f"{lbl}: |w|_inf")
        if sk in sw2:
            c1 = sw2[sk]["checkpoints"]
            t1 = [c["t"] for c in c1]
            om1 = [c["Omega"] / 350.0 for c in c1]
            ax1.plot(t1, om1, ":", color=col, lw=2.1, label=f"{lbl}: Om (nu=.001)")
    ax1.axhline(1.0, color="#8b949e", ls=":", lw=0.9)
    ax1.set_title("Panel 1: Head-On Collision Enstrophy & Peak Vorticity Growth", fontsize=11.8, fontweight="bold")
    ax1.set_xlabel("Physical Time t")
    ax1.set_ylabel("Amplification Ratio")
    ax1.grid(True, alpha=0.5)
    ax1.legend(fontsize=7.2, loc="best", ncol=2)

    # Panel 2: Step 25 Axial Saddle (solid) & Route-2 Gap g_Route2 (dashed) at nu=0.002
    ax2 = axes[0, 1]
    ax2_r = ax2.twinx()
    for sk, lbl, col in sc_styles:
        c2 = sw1[sk]["checkpoints"]
        t2 = [c["t"] for c in c2]
        sad = [c["axial_saddle_core_frac"] for c in c2]
        gr2 = [c["g_route2_core"] for c in c2]
        ax2.plot(t2, sad, "s-", color=col, lw=2.1, ms=4.2, label=f"{lbl}: Saddle (Pi_ww<0)")
        ax2_r.plot(t2, gr2, "^--", color=col, lw=1.7, ms=3.8, alpha=0.85, label=f"{lbl}: g_Route2")
    ax2.set_title("Panel 2: Step 25 Axial Saddle (solid) & Route-2 Gap (dashed)", fontsize=11.8, fontweight="bold")
    ax2.set_xlabel("Physical Time t")
    ax2.set_ylabel("Core Axial Saddle Fraction (Pi_ww < 0)")
    ax2_r.set_ylabel("Core Route-2 Gap Index g_Route2")
    ax2.grid(True, alpha=0.5)
    h2, l2 = ax2.get_legend_handles_labels()
    h2r, l2r = ax2_r.get_legend_handles_labels()
    ax2.legend(h2 + h2r, l2 + l2r, fontsize=7.0, loc="best", ncol=2)

    # Panel 3: Step 36/37 Directional Twist P_dir/P (solid) & nu*P_dir / Stretching (dashed)
    ax3 = axes[1, 0]
    ax3_r = ax3.twinx()
    for sk, lbl, col in sc_styles:
        c2 = sw1[sk]["checkpoints"]
        t2 = [c["t"] for c in c2]
        fd = [c["f_dir"] for c in c2]
        # Skip t=0 if initial stretching ~0
        tb = [c["t"] for c in c2[1:]]
        db = [c["dir_brake_over_stretch"] for c in c2[1:]]
        ax3.plot(t2, fd, "o-", color=col, lw=2.1, ms=4.2, label=f"{lbl}: P_dir/P")
        ax3_r.plot(tb, db, "x--", color=col, lw=1.7, alpha=0.85, label=f"{lbl}: nu*P_dir/Stretch")
    ax3.set_title("Panel 3: Directional Twist Fraction & Viscous Brake Ratio (nu=0.002)", fontsize=11.5, fontweight="bold")
    ax3.set_xlabel("Physical Time t")
    ax3.set_ylabel("Directional Palinstrophy Fraction P_dir / P")
    ax3_r.set_ylabel("nu * P_dir / |Stretching| (t > 0)")
    ax3.grid(True, alpha=0.5)
    h3, l3 = ax3.get_legend_handles_labels()
    h3r, l3r = ax3_r.get_legend_handles_labels()
    ax3.legend(h3 + h3r, l3 + l3r, fontsize=7.0, loc="best", ncol=2)

    # Panel 4: 64^3 Winner Midplane |omega|(x, y, z=0.5) at Peak Pinch
    ax4 = axes[1, 1]
    im = ax4.imshow(
        midplane_64.T,
        origin="lower",
        extent=[0.0, 1.0, 0.0, 1.0],
        cmap="inferno",
        aspect="equal",
    )
    cbar = fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
    cbar.set_label("|omega|(x, y, z=0.5)")
    d48 = sw1[winner]
    d64 = sw3[winner]
    conv_txt = (
        f"Winner: {winner}\n"
        f"48^3 -> 64^3 (nu=0.002):\n"
        f"  amp_Om: {d48['amp_ratio']:.3f} -> {d64['amp_ratio']:.3f}\n"
        f"  w_inf:  {d48['omega_inf_amp_ratio']:.3f} -> {d64['omega_inf_amp_ratio']:.3f}\n"
        f"  f_dir:  {d48['peak_autopsy']['f_dir']:.3f} -> {d64['peak_autopsy']['f_dir']:.3f}\n"
        f"  tail64: {d64['max_tail_enstrophy_frac']:.2e}\n"
        f"  lh64:   {d64['leray_hopf_rel_err']:.2e}"
    )
    ax4.text(
        0.03,
        0.97,
        conv_txt,
        transform=ax4.transAxes,
        va="top",
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#0d1117", "edgecolor": "#30363d", "alpha": 0.88},
    )
    ax4.set_title(f"Panel 4: 64^3 Midplane Pinch |omega| at t={d64['peak_Omega_t']:.3f}", fontsize=11.8, fontweight="bold")
    ax4.set_xlabel("x")
    ax4.set_ylabel("y")

    fig.suptitle(
        "Experiment #10: Kerr & Moffatt-Kimura Head-On Antiparallel Vortex-Tube Reconnection",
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
    print("[Experiment #10] Running Node 1 Pre-Flight Gates...", flush=True)
    preflight = run_preflight_exp10()
    print("  Pre-Flight PASSED:", json.dumps(preflight, indent=2), flush=True)

    scenarios = [
        "kerr_headon_antiparallel",
        "moffatt_tilted_arches",
        "orthogonal_cross_tubes",
    ]
    g48 = Grid3D(48)

    print("[Experiment #10] Sweep 1: N=48^3, nu=0.002, T=0.22...", flush=True)
    sweep1 = {}
    for sc in scenarios:
        res, _ = run_collision_3d(g48, sc, nu=0.002, T=0.22, n_samples=7, cfl=0.45, save_midplane=False)
        sweep1[sc] = res
        pk = res["peak_autopsy"]
        print(
            f"  {sc}: amp_Om={res['amp_ratio']:.3f} (t={res['peak_Omega_t']:.3f}), "
            f"w_inf_amp={res['omega_inf_amp_ratio']:.3f}, g_R2={pk['g_route2_core']:.3f}, "
            f"saddle={pk['axial_saddle_core_frac']:.3f}, f_dir={pk['f_dir']:.3f}, "
            f"dir_brake/stretch={pk['dir_brake_over_stretch']:.3f}, tail={res['max_tail_enstrophy_frac']:.2e}, "
            f"lh_err={res['leray_hopf_rel_err']:.2e} ({res['wall_sec']}s)",
            flush=True,
        )

    # Top 2 scenarios for Sweep 2 (always include kerr_headon_antiparallel)
    others = [s for s in scenarios if s != "kerr_headon_antiparallel"]
    second_best = max(others, key=lambda s: (sweep1[s]["omega_inf_amp_ratio"], sweep1[s]["amp_ratio"]))
    top2 = ["kerr_headon_antiparallel", second_best]

    print(f"[Experiment #10] Sweep 2: N=48^3, nu=0.001, T=0.22 ({top2})...", flush=True)
    sweep2 = {}
    for sc in top2:
        res, _ = run_collision_3d(g48, sc, nu=0.001, T=0.22, n_samples=7, cfl=0.45, save_midplane=False)
        sweep2[sc] = res
        pk = res["peak_autopsy"]
        print(
            f"  {sc}: amp_Om={res['amp_ratio']:.3f} (t={res['peak_Omega_t']:.3f}), "
            f"w_inf_amp={res['omega_inf_amp_ratio']:.3f}, g_R2={pk['g_route2_core']:.3f}, "
            f"saddle={pk['axial_saddle_core_frac']:.3f}, f_dir={pk['f_dir']:.3f}, "
            f"dir_brake/stretch={pk['dir_brake_over_stretch']:.3f}, tail={res['max_tail_enstrophy_frac']:.2e}, "
            f"lh_err={res['leray_hopf_rel_err']:.2e} ({res['wall_sec']}s)",
            flush=True,
        )

    winner = max(scenarios, key=lambda s: (sweep1[s]["omega_inf_amp_ratio"], sweep1[s]["amp_ratio"]))
    print(f"[Experiment #10] Sweep 3: N=64^3 Convergence Check ({winner}, nu=0.002, T=0.22)...", flush=True)
    g64 = Grid3D(64)
    res64, midplane_64 = run_collision_3d(
        g64, winner, nu=0.002, T=0.22, n_samples=3, cfl=0.45, save_midplane=True
    )
    sweep3 = {winner: res64}
    pk64 = res64["peak_autopsy"]
    print(
        f"  64^3 {winner}: amp_Om={res64['amp_ratio']:.3f} (t={res64['peak_Omega_t']:.3f}), "
        f"w_inf_amp={res64['omega_inf_amp_ratio']:.3f}, g_R2={pk64['g_route2_core']:.3f}, "
        f"saddle={pk64['axial_saddle_core_frac']:.3f}, f_dir={pk64['f_dir']:.3f}, "
        f"tail={res64['max_tail_enstrophy_frac']:.2e}, lh_err={res64['leray_hopf_rel_err']:.2e} ({res64['wall_sec']}s)",
        flush=True,
    )

    elapsed_sec = round(time.time() - t0, 2)
    report = {
        "experiment": "Experiment #10: Kerr & Moffatt-Kimura Head-On Antiparallel Vortex-Tube Reconnection",
        "elapsed_sec": elapsed_sec,
        "preflight": preflight,
        "winner_scenario": winner,
        "sweep1_N48_nu002": sweep1,
        "sweep2_N48_nu001": sweep2,
        "sweep3_N64_nu002": sweep3,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    render_figure(report, midplane_64)

    manifest = {
        "script": {"path": str(SCRIPT_PATH), "sha256": sha256_file(SCRIPT_PATH)},
        "report_json": {"path": str(REPORT_PATH), "sha256": sha256_file(REPORT_PATH)},
        "png_lab": {"path": str(PNG_PATH), "sha256": sha256_file(PNG_PATH)},
        "png_artifact": {"path": str(ARTIFACT_PNG_PATH), "sha256": sha256_file(ARTIFACT_PNG_PATH)},
        "elapsed_sec": elapsed_sec,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Experiment #10] Complete in {elapsed_sec}s.", flush=True)
    print("  Manifest:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
