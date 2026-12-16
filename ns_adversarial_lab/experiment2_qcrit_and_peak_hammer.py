"""
Experiment #2: Kinematic Lie-Detector (Q_crit, I_dir, I_mix) & Unforced 3D NS
Peak-Vorticity Directional-Hammer Lab.

Part 0 (Node 1 Self-Test):
  Verifies exact continuum 3D Navier-Stokes vorticity magnitude & unit-direction PDEs:
    dt(|w|) + (u.grad)|w| = (w_hat . S w_hat)|w| + nu*Lap(|w|) - nu*|grad w_hat|^2 |w|
    dt(w_hat) + (u.grad)w_hat = (S w_hat - sigma w_hat)
                                + nu*(Lap(w_hat) + |grad w_hat|^2 w_hat + 2*(grad ln|w| . grad)w_hat)
  plus exact Pythagorean Palinstrophy Split P = P_mag + P_dir to machine precision (< 1e-11).

Part 1 (Kinematic Lie-Detector across N = 16, 24, 32, 48):
  PyTorch float64 Adam adversary directly maximizes:
    - Q_crit(u) = |<w, Sw>| / (Omega * sqrt(P_dir))          (Step 36 Thm 7 target)
    - I_dir(u)  = |<w, Sw>| / (Omega^(3/4) * P_dir^(3/4))    (Step 36 Thm 8 target)
    - I_mix(u)  = |<w, Sw>| / (Omega^(3/4) * P_mag^(1/4) * P_dir^(1/2))
  Re-evaluates every winner alias-free on a 4M-padded grid and fits log-log scaling vs k_max.

Part 2 (Dynamic Unforced f == 0 Rollout & Peak-Vorticity Hammer):
  Evolves the kinematic winners and high-Re colliding rings under exact 2/3-dealiased IFRK4
  and decomposes the peak vorticity budget at argmax |omega(x)|:
    sigma_peak = w_hat . S w_hat,  D_mag = nu*Lap(|w|)/|w|,  D_dir = -nu*|grad w_hat|^2.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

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
    pad_spectrum,
    rhs_real_ns,
    scale_to_enstrophy,
    spectral_scalars,
)
from initial_conditions import colliding_swirling_rings
from adversarial_optimizer import TorchNS3D, _vector_potential_to_velocity


LAB_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_peak_hammer_diagnostics(
    grid: Grid3D,
    u_hat: np.ndarray,
    nu: float,
) -> dict[str, Any]:
    """
    Alias-free (4M-padded) computation of Pythagorean Palinstrophy Split (P = P_mag + P_dir),
    all Step 36 dimensionless ratios (Q_crit, R_CF, I_dir, I_mix, I_iso), and the exact
    pointwise peak-vorticity viscous-hammer decomposition at x_* = argmax_x |omega(x)|.
    """
    aut = compute_autopsy(grid, u_hat, nu=nu, phase=None)
    pgrid = Grid3D(_smooth_pad_size(4 * grid.M))
    pu_hat = pad_spectrum(grid, u_hat, pgrid)

    k2_phys = (TWO_PI ** 2) * pgrid.k2

    G = np.zeros((3, 3, pgrid.N, pgrid.N, pgrid.N), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            G[i, j] = ifft_norm(pgrid, pgrid.ik[j] * pu_hat[i])
    S = 0.5 * (G + np.swapaxes(G, 0, 1))

    omega_hat = np.cross(pgrid.ik, pu_hat, axis=0)
    omega = ifft_norm(pgrid, omega_hat)
    omega_sq = np.sum(omega ** 2, axis=0)
    omega_norm = np.sqrt(omega_sq)
    omega_inf = float(np.max(omega_norm))

    grad_om = np.zeros((3, 3, pgrid.N, pgrid.N, pgrid.N), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            grad_om[i, j] = ifft_norm(pgrid, pgrid.ik[j] * omega_hat[i])

    lap_om = np.zeros((3, pgrid.N, pgrid.N, pgrid.N), dtype=np.float64)
    for i in range(3):
        lap_om[i] = ifft_norm(pgrid, -k2_phys * omega_hat[i])

    # Everywhere-exact singularity-free Pythagorean split matching Step 36 definitions
    # On |omega|^2 <= tiny_floor, put grad_om^2 into mag_dens and 0 into dir_dens
    tiny_floor = max(1e-24 * (omega_inf ** 2), 1e-30)
    nz_mask = omega_sq > tiny_floor
    om_sq_safe = np.where(nz_mask, omega_sq, 1.0)
    om_norm_safe = np.sqrt(om_sq_safe)
    om_hat = np.where(nz_mask[None, ...], omega / om_norm_safe[None, ...], 0.0)

    tot_dens = np.sum(grad_om ** 2, axis=(0, 1))
    w_dot_gom = np.einsum("ixyz,ijxyz->jxyz", omega, grad_om)  # sum_i omega_i d_j omega_i
    mag_dens = np.where(nz_mask, np.sum(w_dot_gom ** 2, axis=0) / om_sq_safe, tot_dens)
    # Lagrange cross product omega x d_j omega for j = 0,1,2
    cross_gom = np.cross(omega[:, None, ...], grad_om, axisa=0, axisb=0)  # (3, N,N,N, 3) -> moveaxis
    cross_sq = np.sum(cross_gom ** 2, axis=(0, 1)) if cross_gom.shape[1] == 3 else (
        (omega[1][None, ...] * grad_om[2] - omega[2][None, ...] * grad_om[1]) ** 2
        + (omega[2][None, ...] * grad_om[0] - omega[0][None, ...] * grad_om[2]) ** 2
        + (omega[0][None, ...] * grad_om[1] - omega[1][None, ...] * grad_om[0]) ** 2
    )
    if cross_sq.ndim == 4:
        cross_sq = np.sum(cross_sq, axis=0)
    dir_dens = np.where(nz_mask, cross_sq / om_sq_safe, 0.0)

    P_total = float(np.mean(tot_dens))
    P_mag = float(np.mean(mag_dens))
    P_dir = float(np.mean(dir_dens))
    pyth_rel = abs((P_mag + P_dir) - P_total) / max(P_total, 1e-30)

    # Exact spectral |grad w_hat|^2 and Lap(|omega|) = w_hat . Lap(omega) + |omega| |grad w_hat|^2
    grad_dir_sq = np.where(nz_mask, dir_dens / om_sq_safe, 0.0)
    lap_mag = np.where(nz_mask, np.einsum("ixyz,ixyz->xyz", om_hat, lap_om) + omega_norm * grad_dir_sq, 0.0)

    # Dimensionless stretching ratios
    Omega = aut["Omega"]
    stretching = aut["stretching"]
    abs_stretch = abs(stretching)
    R_CF = abs_stretch / max(math.sqrt(Omega) * math.sqrt(max(P_dir, 1e-30)), 1e-30)
    Q_crit = abs_stretch / max(Omega * math.sqrt(max(P_dir, 1e-30)), 1e-30)
    I_dir = abs_stretch / max((Omega ** 0.75) * (max(P_dir, 1e-30) ** 0.75), 1e-30)
    I_mix = abs_stretch / max((Omega ** 0.75) * (max(P_mag, 1e-30) ** 0.25) * (max(P_dir, 1e-30) ** 0.5), 1e-30)
    I_iso = abs_stretch / max((Omega ** 0.75) * (max(P_total, 1e-30) ** 0.75), 1e-30)
    ell_eff = math.sqrt(Omega / max(P_total, 1e-30))

    # Pointwise peak vorticity budget at x_* = argmax |omega(x)|
    flat_idx = int(np.argmax(omega_norm))
    idx = np.unravel_index(flat_idx, omega_norm.shape)
    w_hat_pk = om_hat[(slice(None),) + idx]
    S_pk = S[(slice(None), slice(None)) + idx]
    sigma_field = np.einsum("ixyz,ijxyz,jxyz->xyz", om_hat, S, om_hat)
    sigma_peak = float(w_hat_pk @ S_pk @ w_hat_pk)
    D_mag_peak = float(nu * lap_mag[idx] / max(omega_inf, 1e-30))
    D_dir_peak = float(-nu * grad_dir_sq[idx])
    net_peak_rate = sigma_peak + D_mag_peak + D_dir_peak
    dir_hammer_share_peak = abs(D_dir_peak) / max(abs(D_mag_peak) + abs(D_dir_peak), 1e-30)

    # Core-averaged rates (|omega| >= 0.7 * omega_inf) weighted by |omega|^2
    hot_mask = omega_norm >= 0.7 * omega_inf
    w_hot = np.where(hot_mask, omega_sq, 0.0)
    w_hot_sum = max(float(np.sum(w_hot)), 1e-30)
    sigma_hot = float(np.sum(w_hot * sigma_field) / w_hot_sum)
    D_mag_hot = float(np.sum(w_hot * (nu * lap_mag / om_norm_safe)) / w_hot_sum)
    D_dir_hot = float(np.sum(w_hot * (-nu * grad_dir_sq)) / w_hot_sum)
    net_hot_rate = sigma_hot + D_mag_hot + D_dir_hot

    core_mask = omega_norm >= 0.5 * omega_inf
    core_P_tot = max(float(np.mean(np.where(core_mask, tot_dens, 0.0))), 1e-30)
    core_P_dir = float(np.mean(np.where(core_mask, dir_dens, 0.0)))

    return {
        "E": aut["E"],
        "Omega": Omega,
        "P": aut["P"],
        "P_total": P_total,
        "P_mag": P_mag,
        "P_dir": P_dir,
        "pyth_rel": pyth_rel,
        "P_dir_frac": P_dir / max(P_total, 1e-30),
        "P_dir_core_frac": core_P_dir / core_P_tot,
        "stretching": stretching,
        "C_dep": aut["C_dep"],
        "R_CF": R_CF,
        "Q_crit": Q_crit,
        "I_dir": I_dir,
        "I_mix": I_mix,
        "I_iso": I_iso,
        "ell_eff": ell_eff,
        "gamma_Omega": aut["gamma_Omega"],
        "omega_inf": omega_inf,
        "sigma_peak": sigma_peak,
        "sigma_peak_norm": sigma_peak / max(omega_inf, 1e-30),
        "D_mag_peak": D_mag_peak,
        "D_dir_peak": D_dir_peak,
        "net_peak_rate": net_peak_rate,
        "dir_hammer_share_peak": dir_hammer_share_peak,
        "hammer_over_stretch_peak": (-D_dir_peak) / max(abs(sigma_peak), 1e-30),
        "sigma_hot": sigma_hot,
        "D_mag_hot": D_mag_hot,
        "D_dir_hot": D_dir_hot,
        "net_hot_rate": net_hot_rate,
        "align_e1_core": aut["align_e1_core"],
        "align_e2_core": aut["align_e2_core"],
        "align_e3_core": aut["align_e3_core"],
        "axial_saddle_core_frac": aut["axial_saddle_core_frac"],
        "Pi_ww_core": aut["Pi_ww_core"],
        "iso_p_core": aut["iso_p_core"],
        "tail_enstrophy_frac": aut["tail_enstrophy_frac"],
    }


def verify_peak_hammer_pde_identities() -> dict[str, Any]:
    """
    Node 1 Pre-Flight Gate: verify exact continuum 3D NS magnitude & direction PDEs
    on a genuinely 3D multi-mode field (N=24 -> 4M-padded grid) to < 1e-11.
    """
    grid = Grid3D(24)
    nu = 0.005
    u0_hat = colliding_swirling_rings(grid, Omega0=150.0)
    # Add asymmetric random low-mode 3D perturbation so every symmetry is broken
    rng = np.random.default_rng(9001)
    pert = enforce_real_divfree(grid, fft_norm(grid, rng.standard_normal((3, grid.N, grid.N, grid.N))))
    pert[:, grid.k_abs > 5.0] = 0.0 + 0.0j
    u_hat = scale_to_enstrophy(grid, u0_hat + 0.3 * scale_to_enstrophy(grid, pert, 50.0), 150.0)

    pgrid = Grid3D(_smooth_pad_size(4 * grid.M))
    pu_hat = pad_spectrum(grid, u_hat, pgrid)
    k2_phys = (TWO_PI ** 2) * pgrid.k2

    u_phys = ifft_norm(pgrid, pu_hat)
    G = np.zeros((3, 3, pgrid.N, pgrid.N, pgrid.N), dtype=np.float64)
    adv_u = np.zeros_like(u_phys)
    lap_u = np.zeros_like(u_phys)
    for i in range(3):
        lap_u[i] = ifft_norm(pgrid, -k2_phys * pu_hat[i])
        for j in range(3):
            G[i, j] = ifft_norm(pgrid, pgrid.ik[j] * pu_hat[i])
            adv_u[i] += u_phys[j] * G[i, j]
    S = 0.5 * (G + np.swapaxes(G, 0, 1))

    omega_hat = np.cross(pgrid.ik, pu_hat, axis=0)
    omega = ifft_norm(pgrid, omega_hat)
    om_sq = np.sum(omega ** 2, axis=0)
    om_norm = np.sqrt(om_sq)
    omega_inf = float(np.max(om_norm))

    grad_om = np.zeros((3, 3, pgrid.N, pgrid.N, pgrid.N), dtype=np.float64)
    adv_om = np.zeros_like(omega)
    stretch_om = np.zeros_like(omega)
    lap_om = np.zeros_like(omega)
    for i in range(3):
        lap_om[i] = ifft_norm(pgrid, -k2_phys * omega_hat[i])
        for j in range(3):
            grad_om[i, j] = ifft_norm(pgrid, pgrid.ik[j] * omega_hat[i])
            adv_om[i] += u_phys[j] * grad_om[i, j]
            stretch_om[i] += omega[j] * G[i, j]

    # Unprojected NS curl: curl(-(u.grad)u + nu*Lap(u)) = -(u.grad)omega + (omega.grad)u + nu*Lap(omega)
    dt_u_unproj_hat = fft_norm(pgrid, -adv_u + nu * lap_u)
    dt_om_from_curl = ifft_norm(pgrid, np.cross(pgrid.ik, dt_u_unproj_hat, axis=0))
    dt_om_helmholtz = -adv_om + stretch_om + nu * lap_om

    core = om_norm >= 0.1 * omega_inf
    om_hat = np.where(core[None, ...], omega / np.where(core, om_norm, 1.0)[None, ...], 0.0)
    om_norm_c = np.where(core, om_norm, 1.0)

    # Spatial derivatives of |omega| and w_hat from grad_om and lap_om
    grad_mag = np.einsum("ixyz,ijxyz->jxyz", om_hat, grad_om)  # d_j |omega|
    u_dot_grad_mag = np.sum(u_phys * grad_mag, axis=0)
    grad_omhat = (grad_om - om_hat[:, None, ...] * grad_mag[None, ...]) / om_norm_c[None, None, ...]
    grad_dir_sq = np.sum(grad_omhat ** 2, axis=(0, 1))
    u_dot_grad_omhat = np.einsum("jxyz,ijxyz->ixyz", u_phys, grad_omhat)

    # Exact Lap(|omega|) = w_hat . Lap(omega) + |omega| |grad w_hat|^2
    lap_mag = np.einsum("ixyz,ixyz->xyz", om_hat, lap_om) + om_norm * grad_dir_sq
    # Exact Lap(w_hat) = (Lap(omega) - Lap(|omega|) w_hat - 2 sum_j (d_j |omega|) (d_j w_hat)) / |omega|
    two_gradmag_gradw = 2.0 * np.einsum("jxyz,ijxyz->ixyz", grad_mag, grad_omhat)
    lap_omhat = (lap_om - lap_mag[None, ...] * om_hat - two_gradmag_gradw) / om_norm_c[None, ...]
    # 2 (grad ln|omega| . grad) w_hat = (2 / |omega|) sum_j (d_j |omega|) (d_j w_hat)
    gradln_term = two_gradmag_gradw / om_norm_c[None, ...]

    # Identity 1: Helmholtz curl == vorticity transport equation
    res_curl = float(
        np.max(np.abs(dt_om_from_curl - dt_om_helmholtz)[:, core])
        / max(float(np.max(np.abs(dt_om_helmholtz)[:, core])), 1e-30)
    )

    # Identity 2: Magnitude PDE: w_hat . dt_om + (u.grad)|w| == (w_hat.S.w_hat)|w| + nu*Lap(|w|) - nu*|grad w_hat|^2*|w|
    sigma = np.einsum("ixyz,ijxyz,jxyz->xyz", om_hat, S, om_hat)
    lhs_mag = np.einsum("ixyz,ixyz->xyz", om_hat, dt_om_from_curl) + u_dot_grad_mag
    rhs_mag = sigma * om_norm + nu * lap_mag - nu * grad_dir_sq * om_norm
    res_mag_pde = float(np.max(np.abs((lhs_mag - rhs_mag)[core])) / max(float(np.max(np.abs(rhs_mag[core]))), 1e-30))

    # Identity 3: Direction orthogonality & Direction PDE
    dt_mag = np.einsum("ixyz,ixyz->xyz", om_hat, dt_om_from_curl)
    dt_omhat = (dt_om_from_curl - om_hat * dt_mag[None, ...]) / om_norm_c[None, ...]
    res_ortho = float(np.max(np.abs(np.einsum("ixyz,ixyz->xyz", om_hat, dt_omhat)[core])))

    S_omhat = np.einsum("ijxyz,jxyz->ixyz", S, om_hat)
    lhs_dir = dt_omhat + u_dot_grad_omhat
    rhs_dir = (S_omhat - sigma[None, ...] * om_hat) + nu * (
        lap_omhat + grad_dir_sq[None, ...] * om_hat + gradln_term
    )
    res_dir_pde = float(
        np.max(np.abs((lhs_dir - rhs_dir)[:, core]))
        / max(float(np.max(np.abs(rhs_dir[:, core]))), 1e-30)
    )

    # Identity 4: Pythagorean split & integration by parts sum(grad_om^2) vs -omega . Lap(omega)
    diag = compute_peak_hammer_diagnostics(grid, u_hat, nu=nu)
    ibp_rel = abs(float(np.mean(np.sum(grad_om ** 2, axis=(0, 1)))) + float(np.mean(np.einsum("ixyz,ixyz->xyz", omega, lap_om)))) / max(diag["P_total"], 1e-30)

    all_ok = (
        res_curl < 1e-11
        and res_mag_pde < 1e-11
        and res_ortho < 1e-11
        and res_dir_pde < 1e-11
        and diag["pyth_rel"] < 1e-11
        and ibp_rel < 1e-11
    )
    return {
        "res_curl": res_curl,
        "res_mag_pde": res_mag_pde,
        "res_ortho": res_ortho,
        "res_dir_pde": res_dir_pde,
        "pyth_rel": diag["pyth_rel"],
        "ibp_rel": ibp_rel,
        "all_identities_ok": all_ok,
    }


def torch_pythagorean_ratios(sim: TorchNS3D, u_hat: torch.Tensor) -> dict[str, torch.Tensor]:
    """Differentiable float64 computation of stretching, P_mag, P_dir, Q_crit, I_dir, I_mix, I_iso."""
    G = torch.zeros((3, 3, sim.N, sim.N, sim.N), dtype=torch.float64)
    for i in range(3):
        for j in range(3):
            G[i, j] = sim.ifft_norm(sim.ik[j] * u_hat[i])
    S = 0.5 * (G + G.transpose(0, 1))

    omega_hat = torch.cross(sim.ik, u_hat, dim=0)
    omega = sim.ifft_norm(omega_hat)
    omega_sq = torch.sum(omega ** 2, dim=0)
    Omega = torch.mean(omega_sq)

    grad_om = torch.zeros((3, 3, sim.N, sim.N, sim.N), dtype=torch.float64)
    for i in range(3):
        for j in range(3):
            grad_om[i, j] = sim.ifft_norm(sim.ik[j] * omega_hat[i])

    # Exact smooth Lagrange decomposition with tiny floor for autograd safety
    eps = 1e-16 * torch.clamp(Omega, min=1e-24)
    om_sq_reg = omega_sq + eps

    w_dot_gom = torch.einsum("ixyz,ijxyz->jxyz", omega, grad_om)
    mag_dens = torch.sum(w_dot_gom ** 2, dim=0) / om_sq_reg

    c0 = omega[1].unsqueeze(0) * grad_om[2] - omega[2].unsqueeze(0) * grad_om[1]
    c1 = omega[2].unsqueeze(0) * grad_om[0] - omega[0].unsqueeze(0) * grad_om[2]
    c2 = omega[0].unsqueeze(0) * grad_om[1] - omega[1].unsqueeze(0) * grad_om[0]
    dir_dens = torch.sum(c0 ** 2 + c1 ** 2 + c2 ** 2, dim=0) / om_sq_reg

    P_total = torch.mean(torch.sum(grad_om ** 2, dim=(0, 1)))
    P_mag = torch.mean(mag_dens)
    P_dir = torch.mean(dir_dens)

    stretching = torch.mean(torch.einsum("ixyz,ijxyz,jxyz->xyz", omega, S, omega))
    abs_st = torch.sqrt(stretching ** 2 + 1e-24)

    Q_crit = abs_st / (torch.clamp(Omega, min=1e-24) * torch.sqrt(torch.clamp(P_dir, min=1e-24)))
    I_dir = abs_st / ((torch.clamp(Omega, min=1e-24) ** 0.75) * (torch.clamp(P_dir, min=1e-24) ** 0.75))
    I_mix = abs_st / (
        (torch.clamp(Omega, min=1e-24) ** 0.75)
        * (torch.clamp(P_mag, min=1e-24) ** 0.25)
        * (torch.clamp(P_dir, min=1e-24) ** 0.50)
    )
    I_iso = abs_st / ((torch.clamp(Omega, min=1e-24) ** 0.75) * (torch.clamp(P_total, min=1e-24) ** 0.75))
    return {
        "stretching": stretching,
        "Omega": Omega,
        "P_total": P_total,
        "P_mag": P_mag,
        "P_dir": P_dir,
        "Q_crit": Q_crit,
        "I_dir": I_dir,
        "I_mix": I_mix,
        "I_iso": I_iso,
    }


def optimize_kinematic_ratio(
    N: int,
    objective_key: str,
    Omega0: float = 150.0,
    nu: float = 0.005,
    steps: int = 35,
    lr: float = 0.07,
    seed: int = 2026,
    warm_u_hat: tuple[Grid3D, np.ndarray] | None = None,
) -> tuple[Grid3D, np.ndarray, dict[str, Any]]:
    """
    Search over ALL divergence-free fields on N^3 (full active 2/3 band |k|_inf <= M)
    to maximize Q_crit, I_dir, or I_mix, then evaluate alias-free on a 4M-padded grid.
    """
    grid = Grid3D(N)
    sim = TorchNS3D(N=N, nu=nu)
    k_max_band = int(math.ceil(math.sqrt(3.0) * grid.M)) + 1

    starts: list[tuple[str, np.ndarray]] = []
    rng = np.random.default_rng(seed + N)

    # Start 1: random multi-scale potential covering full 2/3 band
    starts.append((f"rand_N{N}", rng.standard_normal((3, N, N, N))))

    # Start 2: perturbed colliding swirling rings (or warm-started spectrum from previous N)
    if warm_u_hat is not None:
        wgrid, wu_hat = warm_u_hat
        wpadded = pad_spectrum(wgrid, wu_hat, grid)
        A_warm = (1j / (TWO_PI * grid.k2_safe))[None, ...] * np.cross(grid.k_vec, wpadded, axis=0)
        A_warm[:, ~grid.active] = 0.0 + 0.0j
        A_warm_phys = np.fft.irfftn(A_warm * (grid.N ** 3), s=(N, N, N), axes=(-3, -2, -1))
        starts.append((f"warm_N{N}", A_warm_phys + 0.08 * rng.standard_normal((3, N, N, N))))
    else:
        cr = colliding_swirling_rings(grid, Omega0=Omega0)
        A_cr = (1j / (TWO_PI * grid.k2_safe))[None, ...] * np.cross(grid.k_vec, cr, axis=0)
        A_cr[:, ~grid.active] = 0.0 + 0.0j
        A_cr_phys = np.fft.irfftn(A_cr * (grid.N ** 3), s=(N, N, N), axes=(-3, -2, -1))
        starts.append((f"rings_N{N}", A_cr_phys + 0.15 * rng.standard_normal((3, N, N, N))))

    best_score = -1e9
    best_u: np.ndarray | None = None
    best_diag: dict[str, Any] = {}
    best_start = ""

    for sname, A_init in starts:
        A_param = torch.tensor(A_init, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([A_param], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            u_hat = _vector_potential_to_velocity(sim, A_param, k_max=k_max_band, target_omega=Omega0)
            m = torch_pythagorean_ratios(sim, u_hat)
            # Encourage genuine positive stretching (+ tiny penalty if nearly zero)
            loss = -(m[objective_key] + 0.05 * torch.tanh(m["stretching"] / (Omega0 ** 1.5)))
            loss.backward()
            opt.step()

        with torch.no_grad():
            u_small = _vector_potential_to_velocity(sim, A_param, k_max=k_max_band, target_omega=Omega0).numpy()
        u_clean = scale_to_enstrophy(grid, enforce_real_divfree(grid, u_small), Omega0)
        diag = compute_peak_hammer_diagnostics(grid, u_clean, nu=nu)
        val = float(diag[objective_key])
        if val > best_score:
            best_score = val
            best_u = u_clean
            best_diag = diag
            best_start = sname

    assert best_u is not None
    return grid, best_u, {"start": best_start, "M": grid.M, "N": N, "diagnostics": best_diag}


def run_peak_hammer_rollout(
    grid: Grid3D,
    u0_hat: np.ndarray,
    nu: float,
    T: float,
    checkpoints: list[float],
    cfl: float = 0.22,
    dt_max: float = 0.0025,
) -> dict[str, Any]:
    """Exact 2/3-dealiased IFRK4 rollout recording peak-hammer diagnostics at checkpoints, peak Omega, and peak |omega|_inf."""
    t_wall0 = time.perf_counter()
    u_hat = enforce_real_divfree(grid, u0_hat)
    k2_visc = (TWO_PI ** 2) * nu * grid.k2

    t = 0.0
    step = 0
    int_omega = 0.0
    s0 = spectral_scalars(grid, u_hat, nu=nu)
    prev_omega = s0["Omega"]
    peak_omega = s0["Omega"]
    peak_omega_t = 0.0
    peak_omega_u = u_hat.copy()

    om0_phys = ifft_norm(grid, np.cross(grid.ik, u_hat, axis=0))
    peak_winf = float(np.sqrt(np.max(np.sum(om0_phys ** 2, axis=0))))
    peak_winf_t = 0.0
    peak_winf_u = u_hat.copy()

    cp_sorted = sorted(checkpoints)
    next_idx = 0
    cp_records: list[dict[str, Any]] = []
    if abs(cp_sorted[0]) < 1e-12:
        d0 = compute_peak_hammer_diagnostics(grid, u_hat, nu=nu)
        d0["t"] = 0.0
        cp_records.append(d0)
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
            peak_omega_t = t
            peak_omega_u = u_hat.copy()

        om_phys = ifft_norm(grid, np.cross(grid.ik, u_hat, axis=0))
        cur_winf = float(np.sqrt(np.max(np.sum(om_phys ** 2, axis=0))))
        if cur_winf > peak_winf:
            peak_winf = cur_winf
            peak_winf_t = t
            peak_winf_u = u_hat.copy()

        if next_idx < len(cp_sorted) and abs(t - cp_sorted[next_idx]) <= 1e-11:
            dc = compute_peak_hammer_diagnostics(grid, u_hat, nu=nu)
            dc["t"] = float(t)
            cp_records.append(dc)
            next_idx += 1

    d_peak_om = compute_peak_hammer_diagnostics(grid, peak_omega_u, nu=nu)
    d_peak_om["t"] = float(peak_omega_t)
    d_peak_winf = compute_peak_hammer_diagnostics(grid, peak_winf_u, nu=nu)
    d_peak_winf["t"] = float(peak_winf_t)
    d_final = cp_records[-1]

    return {
        "N": grid.N,
        "nu": nu,
        "T": T,
        "steps": step,
        "wall_sec": time.perf_counter() - t_wall0,
        "E0": s0["E"],
        "Omega0": s0["Omega"],
        "peak_Omega": float(peak_omega),
        "peak_Omega_amp": float(peak_omega / max(s0["Omega"], 1e-30)),
        "peak_Omega_t": float(peak_omega_t),
        "peak_winf": float(peak_winf),
        "peak_winf_amp": float(peak_winf / max(cp_records[0]["omega_inf"], 1e-30)),
        "peak_winf_t": float(peak_winf_t),
        "final_Omega": d_final["Omega"],
        "int_Omega": float(int_omega),
        "max_tail_frac": float(max(max(c["tail_enstrophy_frac"] for c in cp_records), d_peak_om["tail_enstrophy_frac"])),
        "max_Q_crit": float(max(c["Q_crit"] for c in cp_records)),
        "max_I_mix": float(max(c["I_mix"] for c in cp_records)),
        "max_R_CF": float(max(c["R_CF"] for c in cp_records)),
        "t0": cp_records[0],
        "at_peak_Omega": d_peak_om,
        "at_peak_winf": d_peak_winf,
        "at_final": d_final,
        "checkpoints": cp_records,
    }


def fit_log_slope(xs: list[float], ys: list[float]) -> float:
    lx = np.log(np.array(xs, dtype=np.float64))
    ly = np.log(np.maximum(np.array(ys, dtype=np.float64), 1e-30))
    slope, _ = np.polyfit(lx, ly, 1)
    return float(slope)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment #2: Pre-Flight Exact Continuum PDE Self-Test ===")
    identities = verify_peak_hammer_pde_identities()
    print(json.dumps(identities, indent=2))
    assert identities["all_identities_ok"], "Pre-flight PDE identity self-test failed!"
    print("ALL_PDE_IDENTITIES_PASSED=True")

    # Part 1: Kinematic Lie-Detector Sweep across N = 16, 24, 32, 48
    res_configs = [
        (16, 40),
        (24, 35),
        (32, 28),
        (48, 18),
    ]
    objectives = ["Q_crit", "I_dir", "I_mix"]
    kinematic_results: dict[str, list[dict[str, Any]]] = {obj: [] for obj in objectives}
    winners: dict[tuple[str, int], tuple[Grid3D, np.ndarray]] = {}

    print("\n=== Part 1: PyTorch Kinematic Lie-Detector Sweep (N = 16, 24, 32, 48) ===")
    for obj in objectives:
        warm: tuple[Grid3D, np.ndarray] | None = None
        for N, n_steps in res_configs:
            t_start = time.perf_counter()
            grid_k, u_k, info = optimize_kinematic_ratio(
                N=N,
                objective_key=obj,
                Omega0=150.0,
                nu=0.005,
                steps=n_steps,
                lr=0.07,
                seed=2026 + (0 if obj == "Q_crit" else 100 if obj == "I_dir" else 200),
                warm_u_hat=warm,
            )
            warm = (grid_k, u_k)
            winners[(obj, N)] = (grid_k, u_k)
            d = info["diagnostics"]
            entry = {
                "N": N,
                "M": info["M"],
                "start": info["start"],
                "wall_sec": round(time.perf_counter() - t_start, 2),
                "Q_crit": d["Q_crit"],
                "I_dir": d["I_dir"],
                "I_mix": d["I_mix"],
                "I_iso": d["I_iso"],
                "R_CF": d["R_CF"],
                "C_dep": d["C_dep"],
                "ell_eff": d["ell_eff"],
                "P_dir_frac": d["P_dir_frac"],
                "P_total": d["P_total"],
                "P_mag": d["P_mag"],
                "P_dir": d["P_dir"],
                "omega_inf": d["omega_inf"],
                "sigma_peak": d["sigma_peak"],
                "D_mag_peak": d["D_mag_peak"],
                "D_dir_peak": d["D_dir_peak"],
                "net_peak_rate": d["net_peak_rate"],
                "dir_hammer_share_peak": d["dir_hammer_share_peak"],
                "pyth_rel": d["pyth_rel"],
            }
            kinematic_results[obj].append(entry)
            print(
                f"  [{obj:6s} N={N:2d} M={info['M']:2d}] "
                f"Q_crit={d['Q_crit']:.4f}  I_dir={d['I_dir']:.4f}  I_mix={d['I_mix']:.4f}  "
                f"I_iso={d['I_iso']:.4f}  P_dir/P={d['P_dir_frac']:.3f}  "
                f"ell={d['ell_eff']:.4f}  net_pk={d['net_peak_rate']:+.2f} "
                f"(sig={d['sigma_peak']:+.2f}, Dmag={d['D_mag_peak']:+.2f}, Ddir={d['D_dir_peak']:+.2f})"
            )

    scaling_slopes = {}
    Ms = [float(e["M"]) for e in kinematic_results["Q_crit"]]
    for obj in objectives:
        vals = [float(e[obj]) for e in kinematic_results[obj]]
        scaling_slopes[obj] = fit_log_slope(Ms, vals)
    print(f"\n  Empirical log-log scaling slopes vs M (5 -> 15): {json.dumps(scaling_slopes)}")

    # Part 2: Dynamic Unforced f == 0 Rollouts & Peak-Vorticity Hammer
    print("\n=== Part 2: Dynamic Unforced (f == 0) 3D NS Rollouts & Peak Hammer ===")
    dynamic_results: dict[str, Any] = {}

    # 1. N=32 max Q_crit adversary
    g32, u32_q = winners[("Q_crit", 32)]
    dynamic_results["kinematic_max_Q_crit_N32"] = run_peak_hammer_rollout(
        g32, u32_q, nu=0.005, T=0.20, checkpoints=[0.0, 0.02, 0.05, 0.10, 0.15, 0.20]
    )

    # 2. N=32 max I_mix adversary
    _, u32_m = winners[("I_mix", 32)]
    dynamic_results["kinematic_max_I_mix_N32"] = run_peak_hammer_rollout(
        g32, u32_m, nu=0.005, T=0.20, checkpoints=[0.0, 0.02, 0.05, 0.10, 0.15, 0.20]
    )

    # 3. N=48 High-Re max Q_crit adversary (Omega0=600, nu=0.0025)
    g48, u48_q = winners[("Q_crit", 48)]
    u48_q_hi = scale_to_enstrophy(g48, u48_q, 600.0)
    dynamic_results["kinematic_max_Q_crit_N48_highRe"] = run_peak_hammer_rollout(
        g48, u48_q_hi, nu=0.0025, T=0.10, checkpoints=[0.0, 0.01, 0.025, 0.05, 0.075, 0.10], dt_max=0.002
    )

    # 4. N=48 High-Re colliding swirling rings (Omega0=600, nu=0.0025)
    u48_rings = colliding_swirling_rings(g48, Omega0=600.0)
    dynamic_results["colliding_rings_N48_highRe"] = run_peak_hammer_rollout(
        g48, u48_rings, nu=0.0025, T=0.10, checkpoints=[0.0, 0.01, 0.025, 0.05, 0.075, 0.10], dt_max=0.002
    )

    for name, res in dynamic_results.items():
        d0 = res["t0"]
        dp = res["at_peak_winf"]
        df = res["at_final"]
        print(
            f"  [{name:32s}] Omega: {res['Omega0']:.1f} -> pk {res['peak_Omega']:.1f} ({res['peak_Omega_amp']:.2f}x) -> {res['final_Omega']:.1f} | "
            f"|w|_inf: {d0['omega_inf']:.1f} -> pk {res['peak_winf']:.1f} ({res['peak_winf_amp']:.2f}x) | "
            f"max Q_crit={res['max_Q_crit']:.4f} max I_mix={res['max_I_mix']:.4f} max R_CF={res['max_R_CF']:.4f} | "
            f"at pk |w|_inf: sig={dp['sigma_peak']:+.2f}, Dmag={dp['D_mag_peak']:+.2f}, Ddir={dp['D_dir_peak']:+.2f} "
            f"(net={dp['net_peak_rate']:+.2f}, dir_share={dp['dir_hammer_share_peak']:.1%}) | "
            f"tail={res['max_tail_frac']:.5f} ({res['wall_sec']:.1f}s)"
        )

    report = {
        "experiment": "experiment2_qcrit_and_peak_hammer",
        "external_forcing_f_identically_zero": True,
        "wall_sec_total": round(time.perf_counter() - t0, 2),
        "pde_identities": identities,
        "kinematic_lie_detector": kinematic_results,
        "scaling_slopes_vs_M": scaling_slopes,
        "dynamic_rollouts": dynamic_results,
    }

    report_path = LAB_DIR / "experiment2_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    script_path = LAB_DIR / "experiment2_qcrit_and_peak_hammer.py"
    manifest = {
        "experiment": "experiment2_qcrit_and_peak_hammer",
        "all_identities_ok": identities["all_identities_ok"],
        "sha256": {
            "experiment2_qcrit_and_peak_hammer.py": sha256_file(script_path),
            "experiment2_report.json": sha256_file(report_path),
        },
        "scaling_slopes_vs_M": scaling_slopes,
    }
    manifest_path = LAB_DIR / "experiment2_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nEXPERIMENT2_COMPLETE wall={report['wall_sec_total']}s report={report_path}")


if __name__ == "__main__":
    main()
