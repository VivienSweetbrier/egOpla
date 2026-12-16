"""
Experiment #1: Unforced OpenAI Stress Test (f == 0) & #2 <-> #1 Coherence-Pressure Coupling Lab.

Tests:
  1. Unforced (f == 0) collapsing swirling "spaghetti" vortex core vs. the same core augmented
     with localized multi-scale high-frequency oscillatory 3D pulses (5 <= |k| <= 9).
  2. Two differentiable PyTorch #2 <-> #1 adversaries (N_opt=16, K_opt=4):
       - adv_joint_saddle_and_stretch: jointly maximizes C_dep and core axial saddle (-Pi_ww/|iso_p|).
       - adv_break_coherence_and_saddle: jointly maximizes C_dep, axial saddle, and P_dir/P_total.
  3. Measures the exact Pythagorean Palinstrophy Split P = P_mag + P_dir, Constantin-Fefferman ratio
     R_CF = <w, Sw> / (sqrt(Omega) sqrt(P_dir)), directional dissipation gamma_dir = <w, Sw> / (nu P_dir),
     and the exact HF viscous burn rate 2*nu*P_hf across early checkpoints t = 0, 0.02, 0.05, 0.10, peak, 0.25.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from solver_3d import (
    Grid3D,
    TWO_PI,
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
from initial_conditions import biot_savart_from_vorticity
from adversarial_optimizer import TorchNS3D, _vector_potential_to_velocity


LAB_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_pythagorean_and_hf_metrics(
    grid: Grid3D,
    u_hat: np.ndarray,
    nu: float,
    k_hf: float = 5.0,
) -> dict[str, Any]:
    """
    Exact Pythagorean Palinstrophy Split P = P_mag + P_dir + HF viscous burn rate 2*nu*P_hf
    combined with Step 16-35 autopsy diagnostics.
    """
    aut = compute_autopsy(grid, u_hat, nu=nu, phase=None)
    pgrid = Grid3D(_smooth_pad_size(4 * grid.M))
    pu_hat = pad_spectrum(grid, u_hat, pgrid)

    # Spectral velocity gradient & strain / vorticity
    G = np.zeros((3, 3, pgrid.N, pgrid.N, pgrid.N), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            G[i, j] = ifft_norm(pgrid, pgrid.ik[j] * pu_hat[i])
    S = 0.5 * (G + np.swapaxes(G, 0, 1))
    S_fro2 = np.sum(S ** 2, axis=(0, 1))

    omega_hat = np.cross(pgrid.ik, pu_hat, axis=0)
    omega = ifft_norm(pgrid, omega_hat)
    omega_sq = np.sum(omega ** 2, axis=0)
    omega_inf = float(np.sqrt(np.max(omega_sq)))

    # Spectral gradient of vorticity: grad_om[i, j] = ∂_j omega_i
    grad_om = np.zeros((3, 3, pgrid.N, pgrid.N, pgrid.N), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            grad_om[i, j] = ifft_norm(pgrid, pgrid.ik[j] * omega_hat[i])

    P_total_phys = float(np.mean(np.sum(grad_om ** 2, axis=(0, 1))))

    # Chain-rule regularized unit vorticity: P_total = P_mag + P_dir (to ~1e-12)
    delta = max(1e-6 * omega_inf, 1e-30)
    om_reg = np.sqrt(omega_sq + delta ** 2)
    om_hat = omega / om_reg[None, ...]

    # d_j |omega|_delta = sum_i om_hat_i * grad_om[i, j]
    grad_mag = np.einsum("ixyz,ijxyz->jxyz", om_hat, grad_om)
    P_mag = float(np.mean(np.sum(grad_mag ** 2, axis=0)))

    # |omega| * grad(omega / om_reg) = (|omega| / om_reg) * (grad_om - om_hat outer grad_mag)
    d_om_hat = (grad_om - om_hat[:, None, ...] * grad_mag[None, ...]) / om_reg[None, None, ...]
    dir_dens = omega_sq * np.sum(d_om_hat ** 2, axis=(0, 1))
    P_dir = float(np.mean(dir_dens))

    pyth_rel = abs((P_mag + P_dir) - P_total_phys) / max(P_total_phys, 1e-30)

    # Core-weighted directional share
    core_mask = np.sqrt(omega_sq) >= 0.5 * omega_inf
    mag_dens = np.sum(grad_mag ** 2, axis=0)
    tot_dens = np.sum(grad_om ** 2, axis=(0, 1))
    core_P_tot = max(float(np.mean(np.where(core_mask, tot_dens, 0.0))), 1e-30)
    core_P_dir = float(np.mean(np.where(core_mask, dir_dens, 0.0)))
    P_dir_core_frac = core_P_dir / core_P_tot

    # Constantin-Fefferman & directional dissipation ratios
    R_CF = aut["stretching"] / max(math.sqrt(aut["Omega"]) * math.sqrt(max(P_dir, 1e-30)), 1e-30)
    gamma_dir = aut["stretching"] / max(nu * max(P_dir, 1e-30), 1e-30)

    # High-frequency spectral budget (|k| >= k_hf)
    u2_mode = np.sum(np.abs(u_hat) ** 2, axis=0)
    w = grid.w_rfft
    k2_phys = (TWO_PI ** 2) * grid.k2
    hf_mask = grid.active & (grid.k_abs >= k_hf - 1e-12)
    E_hf = 0.5 * float(np.sum(w[hf_mask] * u2_mode[hf_mask]))
    Omega_hf = float(np.sum(w[hf_mask] * k2_phys[hf_mask] * u2_mode[hf_mask]))
    P_hf = float(np.sum(w[hf_mask] * (k2_phys[hf_mask] ** 2) * u2_mode[hf_mask]))

    # Strain halo ratio (Step 26): excess strain-dominated regions (|S|^2 - 0.5|omega|^2)_+
    halo_excess = np.maximum(0.0, S_fro2 - 0.5 * omega_sq)
    strain_halo_ratio = float(np.mean(halo_excess)) / max(0.5 * aut["Omega"], 1e-30)

    return {
        "E": aut["E"],
        "Omega": aut["Omega"],
        "P": aut["P"],
        "P_total_phys": P_total_phys,
        "P_mag": P_mag,
        "P_dir": P_dir,
        "pyth_rel": pyth_rel,
        "P_dir_frac": P_dir / max(P_total_phys, 1e-30),
        "P_dir_core_frac": P_dir_core_frac,
        "R_CF": R_CF,
        "gamma_dir": gamma_dir,
        "gamma_Omega": aut["gamma_Omega"],
        "C_dep": aut["C_dep"],
        "alpha_eff": aut["alpha_eff"],
        "stretching": aut["stretching"],
        "hf_energy_frac": E_hf / max(aut["E"], 1e-30),
        "hf_enstrophy_frac": Omega_hf / max(aut["Omega"], 1e-30),
        "P_hf": P_hf,
        "hf_visc_burn_rate": 2.0 * nu * P_hf,
        "total_visc_burn_rate": 2.0 * nu * aut["P"],
        "strain_halo_ratio": strain_halo_ratio,
        "align_e1_core": aut["align_e1_core"],
        "align_e2_core": aut["align_e2_core"],
        "align_e3_core": aut["align_e3_core"],
        "s_star_core": aut["s_star_core"],
        "axial_saddle_core_frac": aut["axial_saddle_core_frac"],
        "Pi_ww_core": aut["Pi_ww_core"],
        "iso_p_core": aut["iso_p_core"],
        "riesz_asymmetry_core": aut["riesz_asymmetry_core"],
        "dir_curvature_core": aut["dir_curvature_core"],
        "tail_enstrophy_frac": aut["tail_enstrophy_frac"],
        "residuals": aut["residuals"],
    }


def spaghetti_core_only(grid: Grid3D, Omega0: float = 150.0) -> np.ndarray:
    """
    Localized collapsing swirling vortex filament ("spaghetti" core) along z,
    pinching at z = 0.5 with strong swirl and weak m=3 non-axisymmetric asymmetry.
    """
    x, y, z = grid.x, grid.y, grid.z
    dx = np.sin(math.pi * (x - 0.5)) / math.pi
    dy = np.sin(math.pi * (y - 0.5)) / math.pi
    dz = np.sin(math.pi * (z - 0.5)) / math.pi

    rho = np.sqrt(dx ** 2 + dy ** 2 + 1e-12)
    theta = np.arctan2(dy, dx)
    er_x, er_y = dx / rho, dy / rho
    et_x, et_y = -dy / rho, dx / rho

    # Pinch core radius near z = 0.5 to induce convergent axial pressure/stretching
    pinch = 1.0 - 0.35 * np.cos(TWO_PI * (z - 0.5))
    sigma_r = 0.085 * pinch
    env = np.exp(-(rho ** 2) / (sigma_r ** 2)) * np.exp(-(dz ** 2) / (0.20 ** 2))
    azim = 1.0 + 0.18 * np.cos(3.0 * theta) + 0.10 * np.sin(2.0 * theta)

    # Strong axial vorticity + antisymmetric radial/azimuthal pinching across z=0.5
    axial_twist = np.sin(TWO_PI * (z - 0.5))
    ox = env * azim * (0.55 * axial_twist * et_x - 0.30 * axial_twist * er_x)
    oy = env * azim * (0.55 * axial_twist * et_y - 0.30 * axial_twist * er_y)
    oz = env * azim * (1.25 - 0.35 * np.cos(TWO_PI * (z - 0.5)))

    u_hat = biot_savart_from_vorticity(grid, np.stack([ox, oy, oz], axis=0))
    return scale_to_enstrophy(grid, u_hat, Omega0)


def spaghetti_plus_hf_pulses(
    grid: Grid3D, Omega0: float = 150.0, hf_fraction: float = 0.35, seed: int = 77
) -> np.ndarray:
    """
    Exact same collapsing swirling core + localized multi-scale high-frequency oscillatory 3D pulses
    concentrated in 5 <= |k| <= 9 around the core (no external force f == 0).
    """
    u_core = spaghetti_core_only(grid, Omega0=1.0)
    rng = np.random.default_rng(seed)

    # Random oscillatory modes concentrated in 6 <= |k| <= 8 so localized envelope spreads cleanly to 5 <= |k| <= 9
    raw_phys = rng.standard_normal((3, grid.N, grid.N, grid.N))
    raw_hat = fft_norm(grid, raw_phys)
    band = grid.active & (grid.k_abs >= 6.0) & (grid.k_abs <= 8.5)
    raw_hat[:, ~band] = 0.0 + 0.0j
    osc_phys = ifft_norm(grid, leray_project(grid, raw_hat))

    # Localize around the core (0.5, 0.5, 0.5)
    dx = np.sin(math.pi * (grid.x - 0.5)) / math.pi
    dy = np.sin(math.pi * (grid.y - 0.5)) / math.pi
    dz = np.sin(math.pi * (grid.z - 0.5)) / math.pi
    env = np.exp(-(dx ** 2 + dy ** 2 + 0.6 * dz ** 2) / (0.16 ** 2))
    hf_hat = leray_project(grid, fft_norm(grid, osc_phys * env[None, ...]))
    # Strictly restrict high-frequency band to |k| >= 5.0 so core & HF scale separation is sharp
    hf_hat[:, grid.k_abs < 5.0] = 0.0 + 0.0j
    hf_hat = scale_to_enstrophy(grid, hf_hat, 1.0)

    # Mix so HF accounts for ~hf_fraction of enstrophy (adjusted for small cross-overlap)
    u_mix = math.sqrt(1.0 - hf_fraction) * u_core + math.sqrt(hf_fraction) * hf_hat
    return scale_to_enstrophy(grid, u_mix, Omega0)


def torch_coupling_metrics(sim: TorchNS3D, u_hat: torch.Tensor) -> dict[str, torch.Tensor]:
    """Differentiable PyTorch computation of stretching, Pressure-Hessian axial saddle, and P_dir."""
    G = torch.zeros((3, 3, sim.N, sim.N, sim.N), dtype=torch.float64)
    for i in range(3):
        for j in range(3):
            G[i, j] = sim.ifft_norm(sim.ik[j] * u_hat[i])
    S = 0.5 * (G + G.transpose(0, 1))
    S_fro2 = torch.sum(S ** 2, dim=(0, 1))

    omega_hat = torch.cross(sim.ik, u_hat, dim=0)
    omega = sim.ifft_norm(omega_hat)
    omega_sq = torch.sum(omega ** 2, dim=0)
    Omega = torch.mean(omega_sq)

    stretching = torch.mean(torch.einsum("ixyz,ijxyz,jxyz->xyz", omega, S, omega))
    C_dep = stretching / torch.clamp(Omega ** 1.5, min=1e-24)

    # Pressure Hessian Pi_ij = ∂_i ∂_j p from Delta p = 0.5|omega|^2 - |S|^2
    Q_hat = sim.fft_norm(S_fro2 - 0.5 * omega_sq)
    p_hat = torch.where(sim.k2 > 0.0, Q_hat / ((TWO_PI ** 2) * sim.k2_safe), torch.zeros_like(Q_hat))
    Pi = torch.zeros((3, 3, sim.N, sim.N, sim.N), dtype=torch.float64)
    for i in range(3):
        for j in range(i, 3):
            Pi_ij = sim.ifft_norm(-(TWO_PI ** 2) * sim.k_vec[i] * sim.k_vec[j] * p_hat)
            Pi[i, j] = Pi_ij
            if i != j:
                Pi[j, i] = Pi_ij

    omega_inf = torch.sqrt(torch.max(omega_sq))
    delta = torch.clamp(1e-5 * omega_inf, min=1e-12)
    om_reg = torch.sqrt(omega_sq + delta ** 2)
    om_hat = omega / om_reg.unsqueeze(0)

    # Smooth core weighting (~ |omega|^4) focusing on hot vortex core
    w_core = (omega_sq ** 2) / torch.clamp(torch.sum(omega_sq ** 2), min=1e-24)
    Pi_ww = torch.einsum("ixyz,ijxyz,jxyz->xyz", om_hat, Pi, om_hat)
    iso_p = (1.0 / 3.0) * (0.5 * omega_sq - S_fro2)
    Pi_ww_core = torch.sum(w_core * Pi_ww)
    iso_p_core = torch.sum(w_core * iso_p)
    saddle_ratio = -Pi_ww_core / (torch.abs(iso_p_core) + 1e-6)

    # Pythagorean palinstrophy split
    grad_om = torch.zeros((3, 3, sim.N, sim.N, sim.N), dtype=torch.float64)
    for i in range(3):
        for j in range(3):
            grad_om[i, j] = sim.ifft_norm(sim.ik[j] * omega_hat[i])
    P_total = torch.mean(torch.sum(grad_om ** 2, dim=(0, 1)))
    grad_mag = torch.einsum("ixyz,ijxyz->jxyz", om_hat, grad_om)
    d_om_hat = (grad_om - om_hat.unsqueeze(1) * grad_mag.unsqueeze(0)) / om_reg.unsqueeze(0).unsqueeze(0)
    P_dir = torch.mean(omega_sq * torch.sum(d_om_hat ** 2, dim=(0, 1)))
    P_dir_frac = P_dir / torch.clamp(P_total, min=1e-24)

    return {
        "C_dep": C_dep,
        "saddle_ratio": saddle_ratio,
        "P_dir_frac": P_dir_frac,
        "Pi_ww_core": Pi_ww_core,
        "iso_p_core": iso_p_core,
    }


def optimize_coupling_adversary(
    target_grid: Grid3D,
    Omega0: float,
    nu: float,
    break_coherence: bool,
    N_opt: int = 16,
    K_opt: int = 4,
    steps: int = 35,
    seed: int = 1337,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Optimize low-mode vector potential (|k| <= K_opt) against #2 <-> #1 coupling."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + (100 if break_coherence else 0))
    opt_grid = Grid3D(N_opt)
    sim = TorchNS3D(N=N_opt, nu=nu)

    A_param = torch.tensor(rng.standard_normal((3, N_opt, N_opt, N_opt)), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([A_param], lr=0.08)

    trace_start: dict[str, float] = {}
    trace_end: dict[str, float] = {}
    for it in range(steps):
        opt.zero_grad()
        u_hat = _vector_potential_to_velocity(sim, A_param, k_max=K_opt, target_omega=Omega0)
        m = torch_coupling_metrics(sim, u_hat)
        # Soft-bounded saddle incentive + stretching (+ optional coherence-shattering term)
        score = m["C_dep"] + 0.35 * torch.tanh(m["saddle_ratio"])
        if break_coherence:
            score = score + 0.25 * m["P_dir_frac"]
        loss = -score
        loss.backward()
        opt.step()

        snap = {
            "C_dep": float(m["C_dep"].detach().item()),
            "saddle_ratio": float(m["saddle_ratio"].detach().item()),
            "P_dir_frac": float(m["P_dir_frac"].detach().item()),
        }
        if it == 0:
            trace_start = snap
        if it == steps - 1:
            trace_end = snap

    with torch.no_grad():
        u_small = _vector_potential_to_velocity(sim, A_param, k_max=K_opt, target_omega=Omega0).numpy()
    u_clean = enforce_real_divfree(opt_grid, u_small)
    u_target = scale_to_enstrophy(target_grid, pad_spectrum(opt_grid, u_clean, target_grid), Omega0)
    return u_target, {"start": trace_start, "end": trace_end}


def run_tracked_ns(
    grid: Grid3D,
    u0_hat: np.ndarray,
    nu: float,
    T: float,
    checkpoints: list[float],
    cfl: float = 0.25,
    dt_max: float = 0.004,
) -> dict[str, Any]:
    """IFRK4 integration recording Pythagorean + HF + pressure-saddle autopsies at exact checkpoints and peak."""
    t_wall0 = time.perf_counter()
    u_hat = enforce_real_divfree(grid, u0_hat)
    k2_visc = (TWO_PI ** 2) * nu * grid.k2

    t = 0.0
    step = 0
    int_omega = 0.0
    s0 = spectral_scalars(grid, u_hat, nu=nu)
    E0 = s0["E"]
    Omega0 = s0["Omega"]
    prev_omega = Omega0
    peak_omega = Omega0
    peak_t = 0.0
    peak_u_hat = u_hat.copy()

    cp_sorted = sorted(checkpoints)
    next_idx = 0
    cp_records: list[dict[str, Any]] = []

    if abs(cp_sorted[0]) < 1e-12:
        m0 = compute_pythagorean_and_hf_metrics(grid, u_hat, nu=nu)
        m0["t"] = 0.0
        cp_records.append(m0)
        next_idx = 1

    while t < T - 1e-13:
        u_phys = ifft_norm(grid, u_hat)
        u_inf = float(np.sqrt(np.max(np.sum(u_phys ** 2, axis=0))))
        dt_cfl = cfl * (1.0 / grid.N) / max(u_inf, 1e-8)
        dt = min(dt_max, dt_cfl, T - t)
        if next_idx < len(cp_sorted) and t + dt > cp_sorted[next_idx]:
            dt = cp_sorted[next_idx] - t
        dt = max(dt, 1e-12)

        E_half = np.exp(-0.5 * k2_visc * dt)
        E_full = E_half * E_half

        k1 = rhs_real_ns(grid, u_hat)
        u2 = E_half * (u_hat + 0.5 * dt * k1)
        k2 = rhs_real_ns(grid, u2)
        u3 = E_half * u_hat + 0.5 * dt * k2
        k3 = rhs_real_ns(grid, u3)
        u4 = E_full * u_hat + dt * E_half * k3
        k4 = rhs_real_ns(grid, u4)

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
            peak_t = t
            peak_u_hat = u_hat.copy()

        if next_idx < len(cp_sorted) and abs(t - cp_sorted[next_idx]) <= 1e-11:
            mc = compute_pythagorean_and_hf_metrics(grid, u_hat, nu=nu)
            mc["t"] = t
            cp_records.append(mc)
            next_idx += 1

    u_hat = enforce_real_divfree(grid, u_hat)
    s_final = spectral_scalars(grid, u_hat, nu=nu)
    leray_err = abs(s_final["E"] + nu * int_omega - E0) / max(E0, 1e-30)

    peak_metrics = compute_pythagorean_and_hf_metrics(grid, peak_u_hat, nu=nu)
    peak_metrics["t"] = peak_t

    return {
        "N": grid.N,
        "nu": nu,
        "T": T,
        "steps": step,
        "wall_sec": time.perf_counter() - t_wall0,
        "Omega0": Omega0,
        "peak_Omega": peak_omega,
        "peak_Omega_t": peak_t,
        "amp_ratio": peak_omega / max(Omega0, 1e-30),
        "leray_hopf_rel_err": leray_err,
        "checkpoints": cp_records,
        "peak_metrics": peak_metrics,
    }


def main() -> None:
    Omega0 = 150.0
    T = 0.25
    N = 32
    nu_base = 0.005
    checkpoints = [0.0, 0.02, 0.05, 0.10, 0.25]

    grid32 = Grid3D(N)
    print("=== Step 1: Synthesizing Unforced OpenAI-Style Flows & #2<->#1 Coupling Adversaries ===", flush=True)
    u_core = spaghetti_core_only(grid32, Omega0)
    u_hf = spaghetti_plus_hf_pulses(grid32, Omega0, hf_fraction=0.35, seed=77)
    u_adv1, adv1_hist = optimize_coupling_adversary(grid32, Omega0, nu_base, break_coherence=False, seed=1337)
    u_adv2, adv2_hist = optimize_coupling_adversary(grid32, Omega0, nu_base, break_coherence=True, seed=1337)

    print(
        f"  adv_joint_saddle_and_stretch   | C_dep {adv1_hist['start']['C_dep']:.3f}->{adv1_hist['end']['C_dep']:.3f} "
        f"| -Pi_ww/|iso| {adv1_hist['start']['saddle_ratio']:.3f}->{adv1_hist['end']['saddle_ratio']:.3f} "
        f"| P_dir/P {adv1_hist['end']['P_dir_frac']:.3f}",
        flush=True,
    )
    print(
        f"  adv_break_coherence_and_saddle | C_dep {adv2_hist['start']['C_dep']:.3f}->{adv2_hist['end']['C_dep']:.3f} "
        f"| -Pi_ww/|iso| {adv2_hist['start']['saddle_ratio']:.3f}->{adv2_hist['end']['saddle_ratio']:.3f} "
        f"| P_dir/P {adv2_hist['start']['P_dir_frac']:.3f}->{adv2_hist['end']['P_dir_frac']:.3f}",
        flush=True,
    )

    candidates = {
        "spaghetti_core_only": u_core,
        "spaghetti_plus_hf_pulses": u_hf,
        "adv_joint_saddle_and_stretch": u_adv1,
        "adv_break_coherence_and_saddle": u_adv2,
    }

    print(f"\n=== Step 2: Unforced Real 3D NS Stress Test (N={N}, nu={nu_base}, T={T}) ===", flush=True)
    header = (
        f"{'Candidate':<30} | {'Amp':>6} | {'P_dir/P(0->pk)':>14} | {'R_CF(pk)':>8} | "
        f"{'gam_dir(0->pk)':>14} | {'HF%(0->.02->.10)':>16} | {'Sad(0->pk)':>12} | {'pyth_rel':>9}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    runs_nu005: dict[str, Any] = {}
    for name, u0 in candidates.items():
        res = run_tracked_ns(grid32, u0, nu=nu_base, T=T, checkpoints=checkpoints)
        runs_nu005[name] = res
        c0 = res["checkpoints"][0]
        c02 = res["checkpoints"][1]
        c10 = res["checkpoints"][3]
        pk = res["peak_metrics"]
        max_pyth = max(c["pyth_rel"] for c in res["checkpoints"] + [pk])
        assert max_pyth < 1e-3, f"Pythagorean residual too large: {max_pyth}"
        print(
            f"{name:<30} | {res['amp_ratio']:6.3f} | "
            f"{c0['P_dir_frac']:5.3f} -> {pk['P_dir_frac']:5.3f} | {pk['R_CF']:8.4f} | "
            f"{c0['gamma_dir']:5.2f} -> {pk['gamma_dir']:5.2f} | "
            f"{100*c0['hf_enstrophy_frac']:4.1f}->{100*c02['hf_enstrophy_frac']:4.1f}->{100*c10['hf_enstrophy_frac']:4.1f}% | "
            f"{c0['axial_saddle_core_frac']:5.3f}->{pk['axial_saddle_core_frac']:5.3f} | "
            f"{max_pyth:9.2e}",
            flush=True,
        )

    # Low-viscosity nu=0.0025 comparison on spaghetti_plus_hf_pulses & top coupling adversary
    top_adv = max(
        ("adv_joint_saddle_and_stretch", "adv_break_coherence_and_saddle"),
        key=lambda k: runs_nu005[k]["amp_ratio"],
    )
    print(f"\n=== Step 3: Half-Viscosity Stress Test (N={N}, nu=0.0025, T={T}) on HF & {top_adv} ===", flush=True)
    runs_nu0025: dict[str, Any] = {}
    for name in ("spaghetti_plus_hf_pulses", top_adv):
        res = run_tracked_ns(grid32, candidates[name], nu=0.0025, T=T, checkpoints=checkpoints)
        runs_nu0025[name] = res
        c0, c02, pk = res["checkpoints"][0], res["checkpoints"][1], res["peak_metrics"]
        print(
            f"  {name:<30} | amp={res['amp_ratio']:.3f} (peak t={res['peak_Omega_t']:.3f}) "
            f"| P_dir/P={pk['P_dir_frac']:.3f} | R_CF={pk['R_CF']:.4f} | gam_dir={pk['gamma_dir']:.2f} "
            f"| HF%={100*c0['hf_enstrophy_frac']:.1f}->{100*c02['hf_enstrophy_frac']:.1f}->{100*pk['hf_enstrophy_frac']:.1f}% "
            f"| Sad={c0['axial_saddle_core_frac']:.3f}->{pk['axial_saddle_core_frac']:.3f} (Pi_ww={pk['Pi_ww_core']:.1f})",
            flush=True,
        )

    # High-res N=48 check on spaghetti_plus_hf_pulses
    print("\n=== Step 4: N=48 Resolution Check on spaghetti_plus_hf_pulses (nu=0.005, T=0.20) ===", flush=True)
    grid48 = Grid3D(48)
    u_hf48 = scale_to_enstrophy(grid48, pad_spectrum(grid32, u_hf, grid48), Omega0)
    res48 = run_tracked_ns(grid48, u_hf48, nu=nu_base, T=0.20, checkpoints=[0.0, 0.02, 0.05, 0.10, 0.20])
    c48_0, c48_02, c48_10 = res48["checkpoints"][0], res48["checkpoints"][1], res48["checkpoints"][3]
    print(
        f"  N=48 amp={res48['amp_ratio']:.4f} (N=32 was {runs_nu005['spaghetti_plus_hf_pulses']['amp_ratio']:.4f}) "
        f"| HF%={100*c48_0['hf_enstrophy_frac']:.1f}->{100*c48_02['hf_enstrophy_frac']:.1f}->{100*c48_10['hf_enstrophy_frac']:.1f}% "
        f"| tail_peak={res48['peak_metrics']['tail_enstrophy_frac']:.4f} | leray_err={res48['leray_hopf_rel_err']:.2e}",
        flush=True,
    )

    report = {
        "config": {"Omega0": Omega0, "T": T, "N": N, "nu_base": nu_base, "checkpoints": checkpoints},
        "optimizer_histories": {"adv_joint_saddle_and_stretch": adv1_hist, "adv_break_coherence_and_saddle": adv2_hist},
        "runs_n32_nu005": runs_nu005,
        "runs_n32_nu0025": runs_nu0025,
        "run_n48_hf_validation": res48,
    }
    report_path = LAB_DIR / "openai_coupling_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    manifest_files = [
        "solver_3d.py",
        "adversarial_optimizer.py",
        "stress_test_openai_and_coupling.py",
        "openai_coupling_report.json",
    ]
    manifest = {
        "experiment": "Experiment 1: Unforced OpenAI Stress Test & #2 <-> #1 Coupling",
        "sha256": {fn: sha256_file(LAB_DIR / fn) for fn in manifest_files},
    }
    manifest_path = LAB_DIR / "stress_test_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved {report_path} and {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
