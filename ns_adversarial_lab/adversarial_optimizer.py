"""
Differentiable PyTorch 3D Navier-Stokes Rollout Adversary:
Searches over divergence-free, zero-mean, real low-mode Fourier spectra (|k| <= K_opt)
with fixed initial enstrophy Omega0 to maximize:
  Stage 1: Instantaneous dimensionless vortex stretching <omega^T S omega> / Omega0^(3/2),
  Stage 2: Finite-horizon peak enstrophy amplification through exact 2/3-dealiased IFRK4.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch

from solver_3d import Grid3D, TWO_PI, enforce_real_divfree, pad_spectrum, scale_to_enstrophy
from initial_conditions import colliding_swirling_rings, taylor_green_3d


class TorchNS3D:
    """Exact float64 PyTorch mirror of solver_3d's 2/3-dealiased IFRK4 Navier-Stokes."""

    def __init__(self, N: int, nu: float) -> None:
        self.N = N
        self.nu = nu
        grid = Grid3D(N)
        self.grid = grid

        self.k_vec = torch.tensor(grid.k_vec, dtype=torch.float64)
        self.k2 = torch.tensor(grid.k2, dtype=torch.float64)
        self.k2_safe = torch.tensor(grid.k2_safe, dtype=torch.float64)
        self.active = torch.tensor(grid.active, dtype=torch.bool)
        self.w_rfft = torch.tensor(grid.w_rfft, dtype=torch.float64)
        self.ik = 1j * TWO_PI * self.k_vec.to(torch.complex128)
        self.k2_visc = (TWO_PI ** 2) * nu * self.k2

    def fft_norm(self, f_phys: torch.Tensor) -> torch.Tensor:
        return torch.fft.rfftn(f_phys, dim=(-3, -2, -1)) / (self.N ** 3)

    def ifft_norm(self, f_hat: torch.Tensor) -> torch.Tensor:
        return torch.fft.irfftn(f_hat * (self.N ** 3), s=(self.N, self.N, self.N), dim=(-3, -2, -1))

    def leray_project(self, f_hat: torch.Tensor) -> torch.Tensor:
        k_dot_f = torch.sum(self.k_vec.to(torch.complex128) * f_hat, dim=0)
        proj = f_hat - self.k_vec.to(torch.complex128) * (k_dot_f / self.k2_safe.to(torch.complex128)).unsqueeze(0)
        mask = self.active.unsqueeze(0).expand_as(proj)
        return torch.where(mask, proj, torch.zeros_like(proj))

    def rhs(self, u_hat: torch.Tensor) -> torch.Tensor:
        u_phys = self.ifft_norm(u_hat)
        adv = torch.zeros_like(u_phys)
        for j in range(3):
            du_dj = self.ifft_norm(self.ik[j].unsqueeze(0) * u_hat)
            adv = adv + u_phys[j].unsqueeze(0) * du_dj
        return -self.leray_project(self.fft_norm(adv))

    def enstrophy(self, u_hat: torch.Tensor) -> torch.Tensor:
        u2 = torch.sum(u_hat.real ** 2 + u_hat.imag ** 2, dim=0)
        return torch.sum(self.w_rfft * (TWO_PI ** 2) * self.k2 * u2)

    def stretching(self, u_hat: torch.Tensor) -> torch.Tensor:
        """Exact spectral-physical stretching <omega^T S omega>."""
        u_phys_grad = torch.zeros((3, 3, self.N, self.N, self.N), dtype=torch.float64)
        for i in range(3):
            for j in range(3):
                u_phys_grad[i, j] = self.ifft_norm(self.ik[j] * u_hat[i])
        S = 0.5 * (u_phys_grad + u_phys_grad.transpose(0, 1))
        omega_hat = torch.cross(self.ik, u_hat, dim=0)
        omega = self.ifft_norm(omega_hat)
        return torch.mean(torch.einsum("ixyz,ijxyz,jxyz->xyz", omega, S, omega))

    def rollout_ifrk4(self, u0_hat: torch.Tensor, T: float, n_steps: int) -> list[torch.Tensor]:
        dt = T / n_steps
        E_half = torch.exp(-0.5 * self.k2_visc * dt).to(torch.complex128)
        E_full = E_half * E_half
        mask = self.active.unsqueeze(0).expand_as(u0_hat)

        u = u0_hat
        omegas = [self.enstrophy(u)]
        for _ in range(n_steps):
            k1 = self.rhs(u)
            u2 = E_half * (u + 0.5 * dt * k1)
            k2 = self.rhs(u2)
            u3 = E_half * u + 0.5 * dt * k2
            k3 = self.rhs(u3)
            u4 = E_full * u + dt * E_half * k3
            k4 = self.rhs(u4)
            u = E_full * (u + (dt / 6.0) * k1) + (dt / 3.0) * E_half * (k2 + k3) + (dt / 6.0) * k4
            u = torch.where(mask, u, torch.zeros_like(u))
            omegas.append(self.enstrophy(u))
        return omegas


def _vector_potential_to_velocity(
    sim: TorchNS3D, A_phys: torch.Tensor, k_max: int, target_omega: float
) -> torch.Tensor:
    A_hat = sim.fft_norm(A_phys)
    low_mask = sim.active & (sim.k2 <= float(k_max ** 2) + 1e-9)
    A_hat_low = torch.where(low_mask.unsqueeze(0).expand_as(A_hat), A_hat, torch.zeros_like(A_hat))
    u_hat = torch.cross(sim.ik, A_hat_low, dim=0)
    # Round-trip real enforcement & zeroing outside active low mask
    u_phys = sim.ifft_norm(u_hat)
    u_hat = sim.leray_project(sim.fft_norm(u_phys))
    omega = sim.enstrophy(u_hat)
    scale = torch.sqrt(target_omega / torch.clamp(omega, min=1e-24))
    return u_hat * scale


def _initial_vector_potential_from_u_hat(grid: Grid3D, u_hat_np: np.ndarray) -> np.ndarray:
    """Invert u_hat = 2*pi*i k x A_hat via A_hat = i (k x u_hat) / (2*pi*|k|^2)."""
    A_hat = (1j / (TWO_PI * grid.k2_safe))[None, ...] * np.cross(grid.k_vec, u_hat_np, axis=0)
    A_hat[:, ~grid.active] = 0.0 + 0.0j
    return np.fft.irfftn(A_hat * (grid.N ** 3), s=(grid.N, grid.N, grid.N), axes=(-3, -2, -1))


def discover_adversarial_initial_condition(
    target_grid: Grid3D,
    Omega0: float = 150.0,
    nu: float = 0.005,
    N_opt: int = 16,
    K_opt: int = 3,
    stage1_steps: int = 45,
    stage2_steps: int = 30,
    T_opt: float = 0.12,
    n_rollout_steps: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Two-stage PyTorch differentiable adversary on N_opt=16:
      Stage 1: Multi-start optimization of instantaneous stretching C_dep.
      Stage 2: Direct unrolled IFRK4 trajectory optimization of peak & final Omega(t).
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    opt_grid = Grid3D(N_opt)
    sim = TorchNS3D(N=N_opt, nu=nu)

    # 3 deterministic starts: random low-mode, perturbed Taylor-Green, perturbed colliding rings
    tg_np = taylor_green_3d(opt_grid, Omega0)
    cr_np = colliding_swirling_rings(opt_grid, Omega0)
    starts = {
        "random_low_mode": rng.standard_normal((3, N_opt, N_opt, N_opt)),
        "perturbed_taylor_green": _initial_vector_potential_from_u_hat(opt_grid, tg_np)
        + 0.25 * rng.standard_normal((3, N_opt, N_opt, N_opt)),
        "perturbed_colliding_rings": _initial_vector_potential_from_u_hat(opt_grid, cr_np)
        + 0.25 * rng.standard_normal((3, N_opt, N_opt, N_opt)),
    }

    best_A = None
    best_cdep = -1e9
    best_start_name = ""
    stage1_history: list[dict[str, Any]] = []

    for name, A_init_np in starts.items():
        A_param = torch.tensor(A_init_np, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([A_param], lr=0.08)
        cdep_trace: list[float] = []
        for _ in range(stage1_steps):
            opt.zero_grad()
            u_hat = _vector_potential_to_velocity(sim, A_param, k_max=K_opt, target_omega=Omega0)
            st = sim.stretching(u_hat)
            cdep = st / (Omega0 ** 1.5)
            loss = -cdep
            loss.backward()
            opt.step()
            cdep_trace.append(float(cdep.detach().item()))
        final_cdep = cdep_trace[-1]
        stage1_history.append({"start": name, "initial_C_dep": cdep_trace[0], "final_C_dep": final_cdep})
        if final_cdep > best_cdep:
            best_cdep = final_cdep
            best_A = A_param.detach().clone()
            best_start_name = name

    assert best_A is not None
    # Stage 2: Unrolled differentiable IFRK4 trajectory maximization
    A_roll = best_A.clone().requires_grad_(True)
    opt2 = torch.optim.Adam([A_roll], lr=0.04)
    stage2_trace: list[dict[str, float]] = []

    for it in range(stage2_steps):
        opt2.zero_grad()
        u_hat = _vector_potential_to_velocity(sim, A_roll, k_max=K_opt, target_omega=Omega0)
        omegas = torch.stack(sim.rollout_ifrk4(u_hat, T=T_opt, n_steps=n_rollout_steps))
        # Smooth peak via LogSumExp over log(Omega / Omega0)
        log_ratios = torch.log(torch.clamp(omegas, min=1e-12) / Omega0)
        tau = 0.05
        smooth_peak_log = tau * torch.logsumexp(log_ratios / tau, dim=0)
        obj = 0.75 * smooth_peak_log + 0.25 * log_ratios[-1]
        loss = -obj
        loss.backward()
        opt2.step()
        stage2_trace.append(
            {
                "iter": float(it),
                "max_Omega_ratio": float(torch.max(omegas).detach().item() / Omega0),
                "final_Omega_ratio": float(omegas[-1].detach().item() / Omega0),
                "initial_C_dep": float((sim.stretching(u_hat) / (Omega0 ** 1.5)).detach().item()),
            }
        )

    with torch.no_grad():
        u_opt_small = _vector_potential_to_velocity(sim, A_roll, k_max=K_opt, target_omega=Omega0).numpy()

    u_opt_clean = enforce_real_divfree(opt_grid, u_opt_small)
    u_opt_target = pad_spectrum(opt_grid, u_opt_clean, target_grid)
    u_opt_target = scale_to_enstrophy(target_grid, u_opt_target, Omega0)

    return {
        "u0_hat": u_opt_target,
        "N_opt": N_opt,
        "K_opt": K_opt,
        "T_opt": T_opt,
        "n_rollout_steps": n_rollout_steps,
        "best_stage1_start": best_start_name,
        "best_stage1_C_dep": best_cdep,
        "stage1_summary": stage1_history,
        "stage2_start_ratio": stage2_trace[0]["max_Omega_ratio"],
        "stage2_end_ratio": stage2_trace[-1]["max_Omega_ratio"],
        "stage2_end_C_dep": stage2_trace[-1]["initial_C_dep"],
        "wall_sec": time.perf_counter() - t0,
    }
