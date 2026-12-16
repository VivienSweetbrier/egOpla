"""
Experiment #5: Unforced (f == 0) Boundary-Free Axis-Focusing Tornado at r = 0
& Step 37 Exact Axis Directional-Twist Hammer Lab.

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero modifications to Lean or Experiment #4.
  - Imports AxisymSpectralOps cleanly from experiment4_axisym_3d_euler_ns_lab.
  - Node 1 pre-flight verifies exact Step 37 axis directional-twist identity
    |grad xi(0, z)|^2 == ((d_z u1)^2 + omega1^2) / (2 * u1^2) to < 1e-12
    plus outer-wall isolation < 1e-8.
  - Emits experiment5_axis_tornado_hammer.png, experiment5_report.json, experiment5_manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment4_axisym_3d_euler_ns_lab import AxisymSpectralOps, run_preflight


LAB_DIR = Path(r"C:\Users\Vivian\Desktop\DreamLLM\bsa-r\ns_adversarial_lab")
ARTIFACT_DIR = Path(
    r"C:\Users\Vivian\.gemini\antigravity\brain\e8ead93c-8128-4b1a-ae70-fa039e6dbda0"
)
SCRIPT_PATH = LAB_DIR / "experiment5_axis_tornado_hammer_lab.py"
PNG_PATH = LAB_DIR / "experiment5_axis_tornado_hammer.png"
ARTIFACT_PNG_PATH = ARTIFACT_DIR / "experiment5_axis_tornado_hammer.png"
REPORT_PATH = LAB_DIR / "experiment5_report.json"
MANIFEST_PATH = LAB_DIR / "experiment5_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# MODULE 1: Exact Step 37 Axis Directional-Twist & Tornado Core Diagnostics
# ==============================================================================
def compute_axis_diagnostics(
    ops: AxisymSpectralOps, u1h: np.ndarray, om1h: np.ndarray
) -> dict:
    """
    Evaluate tornado-eye spin-up, suction rate sigma_eye = 2 * d_z psi1(0, 0),
    exact Step 37 axis directional twist |grad xi(0, z)|^2, radial/axial core scales,
    and outer-wall isolation max_z |u1(1, z)|.
    """
    u1h_d = u1h * ops.dealias_z[None, :]
    om1h_d = om1h * ops.dealias_z[None, :]
    psi1h = ops.solve_psi1(om1h_d)

    u1 = np.fft.irfft(u1h_d, n=ops.Nz, axis=1)
    om1 = np.fft.irfft(om1h_d, n=ops.Nz, axis=1)
    dz_psi1 = np.fft.irfft(ops.ikz[None, :] * psi1h, n=ops.Nz, axis=1)
    dz_u1 = np.fft.irfft(ops.ikz[None, :] * u1h_d, n=ops.Nz, axis=1)

    j_z0 = int(np.argmin(np.abs(ops.z)))
    u1_eye = float(u1[-1, j_z0])  # row -1 is r = 0
    w_eye_z = abs(2.0 * u1_eye)
    sigma_eye = float(2.0 * dz_psi1[-1, j_z0])

    # Axis profile along r = 0 (row -1)
    u1_ax = u1[-1, :]
    om1_ax = om1[-1, :]
    dz_u1_ax = dz_u1[-1, :]
    u1_ax_max = float(np.max(np.abs(u1_ax)))
    active = np.abs(u1_ax) > max(1e-8, 0.20 * u1_ax_max)
    if np.any(active):
        axis_twist_sq = (
            (dz_u1_ax[active] ** 2 + om1_ax[active] ** 2)
            / (2.0 * (u1_ax[active] ** 2))
        )
        axis_twist_max = float(np.max(axis_twist_sq))
    else:
        axis_twist_max = 0.0

    # RMS radial core width L_r(t) weighted by u1(r, z_eye)^2 r dr, vs axial scale L_z(t)
    # Pick axial slice with peak |u1(0, z)| so even Hou-odd case measures swirl core cleanly
    j_max_u1 = int(np.argmax(np.max(np.abs(u1), axis=0)))
    u1_slice = u1[:, j_max_u1] ** 2
    denom_r = float(np.dot(ops.wr_cyl, u1_slice)) + 1e-30
    l_r = math.sqrt(float(np.dot(ops.wr_cyl, (ops.r ** 2) * u1_slice)) / denom_r)

    u1_ax_sq = u1[-1, :] ** 2
    dz_ax_sq = dz_u1[-1, :] ** 2
    if float(np.sum(dz_ax_sq)) > 1e-24 and float(np.sum(u1_ax_sq)) > 1e-24:
        l_z = math.sqrt(float(np.sum(u1_ax_sq)) / float(np.sum(dz_ax_sq)))
    else:
        l_z = ops.Lz

    wall_u1_max = float(np.max(np.abs(u1[0, :])))
    wall_om1_max = float(np.max(np.abs(om1[0, :])))
    return {
        "u1_eye": u1_eye,
        "w_eye_z": w_eye_z,
        "sigma_eye": sigma_eye,
        "axis_twist_max": axis_twist_max,
        "l_r": l_r,
        "l_z": l_z,
        "anisotropy_lz_over_lr": l_z / max(l_r, 1e-12),
        "wall_u1_max": wall_u1_max,
        "wall_om1_max": wall_om1_max,
    }


def verify_axis_twist_identity(ops: AxisymSpectralOps) -> dict:
    """
    Node 1 Pre-Flight: verify exact 3D identity at r = 0:
      (|grad omega|^2 - |grad |omega||^2) / |omega|^2 == ((d_z u1)^2 + omega1^2) / (2 * u1^2)
    on an analytical axisymmetric swirl field to < 1e-12.
    """
    R2, Z2 = np.meshgrid(ops.r, ops.z, indexing="ij")
    u1_ex = np.exp(-18.0 * (R2 ** 2)) * (1.2 + 0.5 * np.cos(2.0 * Z2))
    om1_ex = 4.0 * np.exp(-22.0 * (R2 ** 2)) * np.sin(4.0 * Z2)

    u1h = np.fft.rfft(u1_ex, axis=1) * ops.dealias_z[None, :]
    om1h = np.fft.rfft(om1_ex, axis=1) * ops.dealias_z[None, :]

    dz_u1 = np.fft.irfft(ops.ikz[None, :] * u1h, n=ops.Nz, axis=1)
    dr_u1 = ops.Dr @ u1_ex

    wr = -R2 * dz_u1
    wt = R2 * om1_ex
    wz = 2.0 * u1_ex + R2 * dr_u1
    w_sq = wr * wr + wt * wt + wz * wz

    dr_wr = ops.Dr_odd @ wr
    dr_wt = ops.Dr_odd @ wt
    dr_wz = ops.Dr @ wz
    dz_wr = np.fft.irfft(ops.ikz[None, :] * np.fft.rfft(wr, axis=1) * ops.dealias_z[None, :], n=ops.Nz, axis=1)
    dz_wt = np.fft.irfft(ops.ikz[None, :] * np.fft.rfft(wt, axis=1) * ops.dealias_z[None, :], n=ops.Nz, axis=1)
    dz_wz = np.fft.irfft(ops.ikz[None, :] * np.fft.rfft(wz, axis=1) * ops.dealias_z[None, :], n=ops.Nz, axis=1)

    grad_w_sq = (
        dr_wr ** 2 + dr_wt ** 2 + dr_wz ** 2
        + dz_wr ** 2 + dz_wt ** 2 + dz_wz ** 2
        + om1_ex ** 2 + dz_u1 ** 2
    )
    w_dot_dr = wr * dr_wr + wt * dr_wt + wz * dr_wz
    w_dot_dz = wr * dz_wr + wt * dz_wt + wz * dz_wz
    grad_mag_sq = (w_dot_dr ** 2 + w_dot_dz ** 2) / w_sq

    # Full 3D directional twist |grad xi|^2 at axis row -1 (r = 0)
    full_axis_twist = (grad_w_sq[-1, :] - grad_mag_sq[-1, :]) / w_sq[-1, :]
    closed_form = (dz_u1[-1, :] ** 2 + om1_ex[-1, :] ** 2) / (2.0 * (u1_ex[-1, :] ** 2))
    err = float(np.max(np.abs(full_axis_twist - closed_form)))
    assert err < 1e-12, f"Axis directional-twist identity failed: {err}"
    return {
        "axis_twist_identity_err": err,
        "axis_twist_max_test": float(np.max(closed_form)),
    }


# ==============================================================================
# MODULE 2: Unforced Boundary-Free Axis-Tornado Time Stepper
# ==============================================================================
def build_initial_tornado(ops: AxisymSpectralOps, scenario: str) -> tuple[np.ndarray, np.ndarray]:
    R2, Z2 = np.meshgrid(ops.r, ops.z, indexing="ij")
    if scenario == "twoscale":
        # Concentrated spinning core at r = 0 + wider compressing vortex collar at r = 0.28
        u1_0 = 6.0 * np.exp(-(R2 ** 2) / (0.16 ** 2)) * (0.6 + 0.4 * np.cos(2.0 * Z2))
        # Smooth in Chebyshev: sigma_r2 = 0.045, initial collar amplitude 110
        om1_0 = 110.0 * np.exp(-(((R2 ** 2) - (0.28 ** 2)) ** 2) / (0.045 ** 2)) * np.sin(2.0 * Z2)
    elif scenario == "hou_odd":
        u1_0 = 12.0 * np.exp(-(R2 ** 2) / (0.19 ** 2)) * np.sin(2.0 * Z2)
        om1_0 = np.zeros_like(u1_0)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    wall_u1 = float(np.max(np.abs(u1_0[0, :])))
    wall_om1 = float(np.max(np.abs(om1_0[0, :])))
    assert wall_u1 < 1e-8 and wall_om1 < 1e-8, (
        f"Boundary-free isolation failed at t=0: wall_u1={wall_u1}, wall_om1={wall_om1}"
    )
    return u1_0, om1_0


def run_tornado_regime(
    ops: AxisymSpectralOps,
    name: str,
    scenario: str,
    nu: float,
    t_max: float = 0.28,
    dt: float = 2.0e-4,
    amp_ceiling: float = 600.0,
) -> dict:
    u1_0, om1_0 = build_initial_tornado(ops, scenario)
    u1h = np.fft.rfft(u1_0, axis=1) * ops.dealias_z[None, :]
    om1h = np.fft.rfft(om1_0, axis=1) * ops.dealias_z[None, :]

    if nu > 0.0:
        inv_om, inv_u1 = ops.build_viscous_step_inv(nu, dt)

    def viscous_op_apply(field_hat: np.ndarray) -> np.ndarray:
        out = ops.Lr @ field_hat - (ops.kz[None, :] ** 2) * field_hat
        return nu * out

    d0 = ops.diagnostics(u1h, om1h, nu)
    a0 = compute_axis_diagnostics(ops, u1h, om1h)
    e0 = d0["energy"]

    hist = {
        "t": [0.0],
        "w_linf": [d0["w_linf"]],
        "w_eye_z": [a0["w_eye_z"]],
        "sigma_eye": [a0["sigma_eye"]],
        "axis_twist_max": [a0["axis_twist_max"]],
        "p_dir_frac": [d0["p_dir_frac"]],
        "l_r": [a0["l_r"]],
        "l_core": [d0["l_core"]],
        "energy": [d0["energy"]],
    }

    t_cur = 0.0
    n_steps = int(round(t_max / dt))
    sample_every = max(1, n_steps // 140)
    stop_reason = "completed_t_max"
    last_d = d0
    last_a = a0
    peak_w_grid = d0["w_mag_grid"]
    peak_psi_grid = d0["psi1_grid"]
    peak_w_val = d0["w_linf"]
    peak_t_val = 0.0
    peak_eye_val = a0["w_eye_z"]
    max_wall_u1 = a0["wall_u1_max"]

    for step_idx in range(1, n_steps + 1):
        rhs_u1_1, rhs_om1_1, _ = ops.rhs_hat(u1h, om1h)

        if nu == 0.0:
            u1_pred = u1h + dt * rhs_u1_1
            om1_pred = om1h + dt * rhs_om1_1
            rhs_u1_2, rhs_om1_2, _ = ops.rhs_hat(u1_pred, om1_pred)
            u1h = (u1h + 0.5 * dt * (rhs_u1_1 + rhs_u1_2)) * ops.dealias_z[None, :]
            om1h = (om1h + 0.5 * dt * (rhs_om1_1 + rhs_om1_2)) * ops.dealias_z[None, :]
        else:
            diff_u1_1 = viscous_op_apply(u1h)
            diff_om1_1 = viscous_op_apply(om1h)
            u1_pred = u1h + dt * (rhs_u1_1 + diff_u1_1)
            om1_pred = om1h + dt * (rhs_om1_1 + diff_om1_1)
            u1_pred[0, :] = u1_pred[1, :]
            om1_pred[0, :] = 0.0

            rhs_u1_2, rhs_om1_2, _ = ops.rhs_hat(u1_pred, om1_pred)
            b_u1 = u1h + 0.5 * dt * diff_u1_1 + 0.5 * dt * (rhs_u1_1 + rhs_u1_2)
            b_u1[0, :] = 0.0
            b_om = om1h + 0.5 * dt * diff_om1_1 + 0.5 * dt * (rhs_om1_1 + rhs_om1_2)
            b_om[0, :] = 0.0

            u1_new = np.zeros_like(u1h)
            om1_new = np.zeros_like(om1h)
            am = ops.active_mask
            u1_new[:, am] = np.einsum("mij,jm->im", inv_u1, b_u1[:, am])
            om1_new[:, am] = np.einsum("mij,jm->im", inv_om, b_om[:, am])
            u1h = u1_new * ops.dealias_z[None, :]
            om1h = om1_new * ops.dealias_z[None, :]

        t_cur += dt
        if not (np.all(np.isfinite(u1h)) and np.all(np.isfinite(om1h))):
            stop_reason = "non_finite_stop"
            break

        if step_idx % sample_every == 0 or step_idx % 8 == 0:
            dg = ops.diagnostics(u1h, om1h, nu)
            ag = compute_axis_diagnostics(ops, u1h, om1h)
            last_d = dg
            last_a = ag
            max_wall_u1 = max(max_wall_u1, ag["wall_u1_max"])
            peak_eye_val = max(peak_eye_val, ag["w_eye_z"])
            if dg["w_linf"] > peak_w_val:
                peak_w_val = dg["w_linf"]
                peak_w_grid = dg["w_mag_grid"]
                peak_psi_grid = dg["psi1_grid"]
                peak_t_val = t_cur

            over_amp = dg["w_linf"] >= amp_ceiling
            over_res = max(dg["ax_tail"], dg["rad_tail"]) >= 1.5e-2 and step_idx > 12

            if step_idx % sample_every == 0 or over_amp or over_res:
                hist["t"].append(t_cur)
                hist["w_linf"].append(dg["w_linf"])
                hist["w_eye_z"].append(ag["w_eye_z"])
                hist["sigma_eye"].append(ag["sigma_eye"])
                hist["axis_twist_max"].append(ag["axis_twist_max"])
                hist["p_dir_frac"].append(dg["p_dir_frac"])
                hist["l_r"].append(ag["l_r"])
                hist["l_core"].append(dg["l_core"])
                hist["energy"].append(dg["energy"])

            if over_amp:
                stop_reason = f"amplitude_ceiling_{int(amp_ceiling)}_surged"
                break
            if over_res:
                stop_reason = "spectral_resolution_limit_surged"
                break

    e_rel_drift = abs(last_d["energy"] - e0) / (e0 + 1e-30)
    return {
        "name": name,
        "scenario": scenario,
        "nu": nu,
        "t_end": t_cur,
        "peak_t": peak_t_val,
        "stop_reason": stop_reason,
        "w_linf_init": d0["w_linf"],
        "w_linf_peak": peak_w_val,
        "w_linf_final": last_d["w_linf"],
        "w_eye_init": a0["w_eye_z"],
        "w_eye_peak": peak_eye_val,
        "w_eye_final": last_a["w_eye_z"],
        "eye_amplification": peak_eye_val / (a0["w_eye_z"] + 1e-30),
        "global_amplification": peak_w_val / (d0["w_linf"] + 1e-30),
        "sigma_eye_init": a0["sigma_eye"],
        "sigma_eye_final": last_a["sigma_eye"],
        "l_r_init": a0["l_r"],
        "l_r_min": float(min(hist["l_r"])),
        "l_r_final": last_a["l_r"],
        "p_dir_frac_init": d0["p_dir_frac"],
        "p_dir_frac_final": last_d["p_dir_frac"],
        "axis_twist_init": a0["axis_twist_max"],
        "axis_twist_max_peak": float(max(hist["axis_twist_max"])),
        "wall_u1_max_ever": max_wall_u1,
        "energy_init": e0,
        "energy_final": last_d["energy"],
        "energy_rel_change": e_rel_drift,
        "r_peak_final": last_d["r_peak"],
        "z_peak_final": last_d["z_peak"],
        "history": hist,
        "peak_w_mag_grid": peak_w_grid,
        "peak_psi1_grid": peak_psi_grid,
    }


# ==============================================================================
# MODULE 3: 4-Panel Publication Figure
# ==============================================================================
def make_figure(ops: AxisymSpectralOps, results: list[dict]) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0b0f17",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "text.color": "#e2e8f0",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "grid.color": "#1e293b",
            "font.size": 9.5,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0), dpi=180)
    fig.suptitle(
        "Unforced (f = 0) Boundary-Free Axis Tornado at r = 0 & Step 37 Axis Directional-Twist Lab",
        fontsize=14,
        fontweight="bold",
        color="#f8fafc",
        y=0.975,
    )

    # ------------------------------------------------------------------
    # Panel 1: 2D (r, z) Heatmap zoomed onto Symmetry Axis r in [0, 0.45]
    # ------------------------------------------------------------------
    ax1 = axes[0, 0]
    euler_tw = results[0]
    w_grid = euler_tw["peak_w_mag_grid"]
    psi_grid = euler_tw["peak_psi1_grid"]
    Z_plot, R_plot = np.meshgrid(ops.z, ops.r)

    pcm = ax1.pcolormesh(R_plot, Z_plot, w_grid, shading="gouraud", cmap="inferno")
    cbar = fig.colorbar(pcm, ax=ax1, fraction=0.046, pad=0.03)
    cbar.set_label(r"3D Vorticity Magnitude $|\omega(r, z)|$", color="#e2e8f0", fontsize=8.5)
    cbar.ax.yaxis.set_tick_params(color="#94a3b8", labelcolor="#94a3b8")

    psi_max = float(np.max(np.abs(psi_grid)))
    if psi_max > 1e-12:
        levels = np.linspace(-0.8 * psi_max, 0.8 * psi_max, 11)
        ax1.contour(R_plot, Z_plot, psi_grid, levels=levels, colors="#38bdf8", linewidths=0.85, alpha=0.85)

    ax1.axvline(0.0, color="#34d399", ls="--", lw=1.2, alpha=0.8)
    ax1.set_title(
        f"1. Boundary-Free Axis Tornado (nu=0, peak={euler_tw['w_linf_peak']:.1f} at t={euler_tw['peak_t']:.3f})",
        fontweight="bold",
    )
    ax1.set_xlabel("Radial coordinate r  (0 = Tornado Axis, outer wall r=1 unseen)")
    ax1.set_ylabel("Axial coordinate z")
    ax1.set_xlim(0.0, 0.45)
    ax1.set_ylim(-0.85, 0.85)

    # ------------------------------------------------------------------
    # Panel 2: Peak 3D Vorticity ||omega(t)||_inf & Eye Vorticity
    # ------------------------------------------------------------------
    ax2 = axes[0, 1]
    styles = {
        "tornado_twoscale_euler_nu0": ("#f43f5e", "-", "Two-Scale Tornado Euler (nu = 0)"),
        "tornado_twoscale_ns_nu5e4": ("#f59e0b", "--", "Two-Scale Tornado NS (nu = 5e-4)"),
        "tornado_twoscale_ns_nu5e3": ("#10b981", "-.", "Two-Scale Tornado NS (nu = 5e-3)"),
        "tornado_hou_odd_euler_nu0": ("#38bdf8", ":", "Self-Pumped Hou Odd Euler (nu = 0)"),
    }
    for res in results:
        col, ls, lbl = styles[res["name"]]
        h = res["history"]
        ax2.plot(
            h["t"],
            h["w_linf"],
            color=col,
            ls=ls,
            lw=2.3,
            label=f"{lbl} [x{res['global_amplification']:.1f}]",
        )
    ax2.set_yscale("log")
    ax2.set_title(r"2. Global 3D Peak $\|\omega(t)\|_\infty$ Across Boundary-Free Regimes", fontweight="bold")
    ax2.set_xlabel("Physical time t")
    ax2.set_ylabel(r"Peak 3D vorticity $\|\omega(t)\|_\infty$ (log scale)")
    ax2.grid(True, which="both", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.8, framealpha=0.90, facecolor="#0f172a")

    # ------------------------------------------------------------------
    # Panel 3: Eye Suction sigma_eye(t) vs Centrifugal Reversal
    # ------------------------------------------------------------------
    ax3 = axes[1, 0]
    for res in results[:3]:
        col, ls, lbl = styles[res["name"]]
        h = res["history"]
        ax3.plot(h["t"], h["sigma_eye"], color=col, ls=ls, lw=2.3, label=lbl)
    ax3.axhline(0.0, color="#ef4444", ls="--", lw=1.4, label="Suction/Reversal Wall (sigma_eye = 0)")
    ax3.set_title(r"3. Eye Suction $\sigma_{\mathrm{eye}}(t) = 2\,\partial_z\psi_1(0,0,t)$ vs. Centrifugal Back-Reaction", fontweight="bold")
    ax3.set_xlabel("Physical time t")
    ax3.set_ylabel(r"Axis stretching rate $\sigma_{\mathrm{eye}}(t)$  (>0 inward spin-up)")
    ax3.grid(True, alpha=0.45)
    ax3.legend(loc="upper right", fontsize=7.8, framealpha=0.90, facecolor="#0f172a")

    # ------------------------------------------------------------------
    # Panel 4: Radial Core Thinning L_r(t) & Step 37 Directional-Twist Share
    # ------------------------------------------------------------------
    ax4 = axes[1, 1]
    for res in results:
        col, ls, lbl = styles[res["name"]]
        h = res["history"]
        if res["nu"] == 0.0:
            tag = f" (|dE/E0|={res['energy_rel_change']:.1e})"
        else:
            tag = f" (E_fin/E0={res['energy_final']/res['energy_init']:.3f})"
        ax4.plot(h["t"], [100.0 * v for v in h["p_dir_frac"]], color=col, ls=ls, lw=2.2, label=lbl + tag)

    ax4.set_title(r"4. Step 36/37 Directional-Twist Share $P_{\mathrm{dir}}/P$ (%) & Energy Check", fontweight="bold")
    ax4.set_xlabel("Physical time t")
    ax4.set_ylabel(r"Directional twist share $P_{\mathrm{dir}}(t) / P(t)$ (%)")
    ax4.set_ylim(0.0, 100.0)
    ax4.grid(True, alpha=0.45)
    ax4.legend(loc="upper right", fontsize=7.5, framealpha=0.90, facecolor="#0f172a")

    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.95])
    fig.savefig(PNG_PATH, dpi=180)
    shutil.copy2(PNG_PATH, ARTIFACT_PNG_PATH)
    plt.close(fig)


def main() -> None:
    print("[Exp5] Initializing Even-Chebyshev (M=64) x Periodic-Fourier (Nz=256) Operators...")
    ops = AxisymSpectralOps(M_rad=64, N_z=256)

    print("[Exp5] Running Node 1 Pre-Flight Exactness & Axis Directional-Twist Identity Gate...")
    preflight_geom = run_preflight(ops)
    preflight_axis = verify_axis_twist_identity(ops)
    print(
        f"  PREFLIGHT Delta5_err={preflight_geom['biot_savart_delta5_err']:.2e}, "
        f"axis_twist_id_err={preflight_axis['axis_twist_identity_err']:.2e}"
    )

    configs = [
        ("tornado_twoscale_euler_nu0", "twoscale", 0.0),
        ("tornado_twoscale_ns_nu5e4", "twoscale", 5e-4),
        ("tornado_twoscale_ns_nu5e3", "twoscale", 5e-3),
        ("tornado_hou_odd_euler_nu0", "hou_odd", 0.0),
    ]
    results = []
    for name, scen, nu_val in configs:
        print(f"[Exp5] Running boundary-free regime: {name} (scenario={scen}, nu={nu_val})...")
        res = run_tornado_regime(
            ops,
            name=name,
            scenario=scen,
            nu=nu_val,
            t_max=0.44,
            dt=2.5e-4,
            amp_ceiling=600.0,
        )
        results.append(res)
        print(
            f"  {name}: t={res['t_end']:.4f}, w_peak={res['w_linf_peak']:.2f} (x{res['global_amplification']:.2f}), "
            f"w_eye={res['w_eye_init']:.1f}->{res['w_eye_peak']:.1f} (x{res['eye_amplification']:.2f}), "
            f"sigma_eye={res['sigma_eye_init']:.2f}->{res['sigma_eye_final']:.2f}, "
            f"Lr={res['l_r_init']:.3f}->{res['l_r_min']:.3f}, wall={res['wall_u1_max_ever']:.2e}, "
            f"|dE/E0|={res['energy_rel_change']:.2e}, reason={res['stop_reason']}"
        )

    print("[Exp5] Generating 4-panel visualization...")
    make_figure(ops, results)

    report = {
        "attestation": "probabilistic_structural",
        "grid": {"M_rad": ops.M, "n_r": ops.n_r, "Nz": ops.Nz},
        "preflight_geom": preflight_geom,
        "preflight_axis": preflight_axis,
        "regimes": [
            {
                k: v
                for k, v in r.items()
                if k not in ("history", "peak_w_mag_grid", "peak_psi1_grid")
            }
            for r in results
        ],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    manifest = {
        "experiment": 5,
        "attestation": "probabilistic_structural",
        "sha256": {
            "experiment5_axis_tornado_hammer_lab.py": sha256_file(SCRIPT_PATH),
            "experiment5_axis_tornado_hammer.png": sha256_file(PNG_PATH),
            "experiment5_report.json": sha256_file(REPORT_PATH),
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[Exp5] SHA256:", {k: v[:12] for k, v in manifest["sha256"].items()})
    print("[Exp5] DONE cleanly.")


if __name__ == "__main__":
    main()
