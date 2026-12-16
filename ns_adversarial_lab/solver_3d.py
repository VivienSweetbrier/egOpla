"""
3D Incompressible Navier-Stokes Adversarial Blow-Up & Tao-Barrier Lab:
Core 2/3-dealiased pseudospectral solver on T^3 = [0, 1)^3 (f == 0),
two energy-conserving Tao-barrier twins (PhaseDecoupled3D & TaoDyadicCascade),
and exact Step 16-35 Pressure-Hessian / Eigenframe / Coherence autopsy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable

import numpy as np
from scipy.integrate import solve_ivp


TWO_PI = 2.0 * math.pi


@dataclass
class Grid3D:
    """3D periodic Fourier grid on T^3 = [0, 1)^3 matching NavierStokesContinuum conventions."""

    N: int

    def __post_init__(self) -> None:
        N = self.N
        assert N >= 8, "Grid size N must be at least 8."
        kx_1d = np.fft.fftfreq(N, d=1.0 / N)
        ky_1d = np.fft.fftfreq(N, d=1.0 / N)
        kz_1d = np.fft.rfftfreq(N, d=1.0 / N)

        self.kx, self.ky, self.kz = np.meshgrid(kx_1d, ky_1d, kz_1d, indexing="ij")
        self.k_vec = np.stack([self.kx, self.ky, self.kz], axis=0)  # (3, N, N, N//2+1)
        self.k2 = self.kx ** 2 + self.ky ** 2 + self.kz ** 2
        self.k_abs = np.sqrt(self.k2)
        self.nonzero = self.k2 > 0.0
        self.k2_safe = np.where(self.nonzero, self.k2, 1.0)

        # Exact zero-aliasing 2/3 cutoff: 3 * M <= N - 1
        self.M = (N - 1) // 3
        self.dealias = (
            (np.abs(self.kx) <= self.M + 1e-12)
            & (np.abs(self.ky) <= self.M + 1e-12)
            & (np.abs(self.kz) <= self.M + 1e-12)
        )
        # Zero-mean velocity convention (k = 0 excluded)
        self.active = self.dealias & self.nonzero

        # Parseval weights for rfftn on axis 3
        w_z = np.full_like(kz_1d, 2.0)
        w_z[0] = 1.0
        if N % 2 == 0:
            w_z[-1] = 1.0
        self.w_rfft = np.broadcast_to(w_z[None, None, :], self.k2.shape).copy()

        # Physical coordinate grid x in [0, 1)^3
        x_1d = np.arange(N, dtype=np.float64) / N
        self.x, self.y, self.z = np.meshgrid(x_1d, x_1d, x_1d, indexing="ij")

        # Spectral gradient multiplier 2*pi*i*k
        self.ik = 1j * TWO_PI * self.k_vec


def fft_norm(grid: Grid3D, f_phys: np.ndarray) -> np.ndarray:
    """Normalized rfftn: u_hat(k) such that Parseval uses sum(w_rfft * |u_hat|^2)."""
    return np.fft.rfftn(f_phys, axes=(-3, -2, -1)) / (grid.N ** 3)


def ifft_norm(grid: Grid3D, f_hat: np.ndarray) -> np.ndarray:
    """Inverse of fft_norm returning real physical-space values."""
    return np.fft.irfftn(f_hat * (grid.N ** 3), s=(grid.N, grid.N, grid.N), axes=(-3, -2, -1))


def leray_project(grid: Grid3D, f_hat: np.ndarray) -> np.ndarray:
    """Exact Fourier Leray-Helmholtz projection onto active divergence-free 2/3-dealiased modes."""
    k_dot_f = np.sum(grid.k_vec * f_hat, axis=0)
    proj = f_hat - grid.k_vec * (k_dot_f / grid.k2_safe)[None, ...]
    proj[:, ~grid.active] = 0.0 + 0.0j
    return proj


def enforce_real_divfree(grid: Grid3D, u_hat: np.ndarray) -> np.ndarray:
    """Enforce exact real-field Hermitian symmetry on kz=0 and exact divergence-free cutoff."""
    u_phys = ifft_norm(grid, u_hat)
    u_clean = fft_norm(grid, u_phys)
    return leray_project(grid, u_clean)


def pad_spectrum(src_grid: Grid3D, u_hat: np.ndarray, dst_grid: Grid3D) -> np.ndarray:
    """Zero-pad (or restrict active modes) of u_hat from src_grid to dst_grid cleanly."""
    dst = np.zeros((3, dst_grid.N, dst_grid.N, dst_grid.N // 2 + 1), dtype=np.complex128)
    Nx_m = min(src_grid.M, dst_grid.N // 2 - 1)
    # Build index map along kx, ky (-Nx_m .. Nx_m) and kz (0 .. Nx_m)
    src_ix = np.concatenate([np.arange(0, Nx_m + 1), np.arange(src_grid.N - Nx_m, src_grid.N)])
    dst_ix = np.concatenate([np.arange(0, Nx_m + 1), np.arange(dst_grid.N - Nx_m, dst_grid.N)])
    src_iz = np.arange(0, Nx_m + 1)
    dst_iz = np.arange(0, Nx_m + 1)
    dst[:, np.ix_(dst_ix, dst_ix, dst_iz)[0], np.ix_(dst_ix, dst_ix, dst_iz)[1], np.ix_(dst_ix, dst_ix, dst_iz)[2]] = (
        u_hat[:, np.ix_(src_ix, src_ix, src_iz)[0], np.ix_(src_ix, src_ix, src_iz)[1], np.ix_(src_ix, src_ix, src_iz)[2]]
    )
    return enforce_real_divfree(dst_grid, dst)


def make_phase_twist(grid: Grid3D, seed: int = 2026) -> np.ndarray:
    """
    Deterministic unit-modulus Fourier phase multiplier for Twin A (PhaseDecoupled3D).
    Generated from rfftn of real Gaussian noise so kz=0 Hermitian symmetry is exact.
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((grid.N, grid.N, grid.N))
    R_hat = np.fft.rfftn(noise)
    mag = np.abs(R_hat)
    phase = np.where(mag > 1e-14, R_hat / np.where(mag > 1e-14, mag, 1.0), 1.0 + 0.0j)
    phase[0, 0, 0] = 1.0 + 0.0j
    if grid.N % 2 == 0:
        # Ensure Nyquist plane stays real unit-modulus if ever touched
        phase[:, :, -1] = np.where(np.real(phase[:, :, -1]) >= 0.0, 1.0 + 0.0j, -1.0 + 0.0j)
    return phase


def rhs_real_ns(grid: Grid3D, u_hat: np.ndarray) -> np.ndarray:
    """Nonlinear RHS -P(u . grad u) for real 3D Navier-Stokes."""
    u_phys = ifft_norm(grid, u_hat)  # (3, N, N, N)
    adv = np.zeros_like(u_phys)
    for j in range(3):
        du_dj = ifft_norm(grid, grid.ik[j][None, ...] * u_hat)
        adv += u_phys[j][None, ...] * du_dj
    return -leray_project(grid, fft_norm(grid, adv))


def rhs_phase_decoupled(grid: Grid3D, u_hat: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """
    Tao-barrier Twin A RHS: -P(v . grad u) where v_hat = phase * u_hat (|phase|=1).
    Preserves div-free, reality, E, Omega, P, chi^{-1}, and exact Re<B_A(u,u), u> = 0,
    while scrambling nonlocal Biot-Savart / pressure-Hessian phase alignment.
    """
    v_hat = phase[None, ...] * u_hat
    v_phys = ifft_norm(grid, v_hat)
    adv = np.zeros_like(v_phys)
    for j in range(3):
        du_dj = ifft_norm(grid, grid.ik[j][None, ...] * u_hat)
        adv += v_phys[j][None, ...] * du_dj
    return -leray_project(grid, fft_norm(grid, adv))


def spectral_scalars(grid: Grid3D, u_hat: np.ndarray, nu: float) -> dict[str, float]:
    """Fast spectral norms matching Lean NavierStokesContinuum definitions."""
    u2_mode = np.sum(np.abs(u_hat) ** 2, axis=0)
    u_mag_mode = np.sqrt(u2_mode)
    w = grid.w_rfft
    k2_phys = (TWO_PI ** 2) * grid.k2
    k_phys = TWO_PI * grid.k_abs

    energy = 0.5 * float(np.sum(w * u2_mode))
    enstrophy = float(np.sum(w * k2_phys * u2_mode))
    palinstrophy = float(np.sum(w * (k2_phys ** 2) * u2_mode))
    chi_minus_one = float(np.sum(w[grid.active] * u_mag_mode[grid.active] / k_phys[grid.active]))
    wiener = float(np.sum(w[grid.active] * u_mag_mode[grid.active]))

    # Cross product 2*pi*i * (k x u_hat) = omega_hat
    omega_hat = np.cross(grid.ik, u_hat, axis=0)
    helicity = float(np.sum(w * np.real(np.sum(np.conj(u_hat) * omega_hat, axis=0))))

    mask_3d = grid.active & (np.abs(grid.kz) > 0.5)
    e_3d = 0.5 * float(np.sum(w[mask_3d] * u2_mode[mask_3d]))
    frac_3d = e_3d / max(energy, 1e-30)

    tail_mask = grid.active & (grid.k_abs >= 0.85 * grid.M)
    tail_omega = float(np.sum(w[tail_mask] * k2_phys[tail_mask] * u2_mode[tail_mask]))
    tail_frac = tail_omega / max(enstrophy, 1e-30)

    return {
        "E": energy,
        "Omega": enstrophy,
        "P": palinstrophy,
        "chi_minus_one": chi_minus_one,
        "chi_over_nu": chi_minus_one / nu if nu > 0.0 else float("inf"),
        "wiener": wiener,
        "helicity": helicity,
        "frac_3d": frac_3d,
        "tail_enstrophy_frac": tail_frac,
    }


def scale_to_enstrophy(grid: Grid3D, u_hat: np.ndarray, target_omega: float) -> np.ndarray:
    """Rescale divergence-free field to hit target_omega exactly."""
    u_clean = enforce_real_divfree(grid, u_hat)
    s = spectral_scalars(grid, u_clean, nu=1.0)
    assert s["Omega"] > 0.0, "Cannot scale zero-enstrophy field."
    factor = math.sqrt(target_omega / s["Omega"])
    return factor * u_clean


def _smooth_pad_size(min_strict: int) -> int:
    """Smallest 2^a * 3^b integer strictly greater than min_strict for fast exact padding."""
    best = 1
    while best <= min_strict:
        best *= 2
    a = 1
    while a <= best:
        val = a
        while val <= min_strict:
            val *= 3
        if val < best:
            best = val
        a *= 2
    return best


def compute_autopsy(
    grid: Grid3D,
    u_hat: np.ndarray,
    nu: float,
    phase: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Full Step 16-35 physical-space & spectral autopsy.
    Uses a smooth zero-padded grid strictly > 4*M for quadratic products (S^2, omega^2, p, Pi_ij, omega^T S omega)
    so Betchov and Pressure-Poisson hold to machine precision (~1e-13) with zero wrap-around.
    """
    scalars = spectral_scalars(grid, u_hat, nu=nu)

    # Smooth padded grid strictly > 4*M so [-2M, 2M]^3 fits strictly inside [-P/2, P/2)^3
    pgrid = Grid3D(_smooth_pad_size(4 * grid.M))
    pu_hat = pad_spectrum(grid, u_hat, pgrid)

    u_phys = ifft_norm(pgrid, pu_hat)  # (3, P, P, P)
    u_mag2 = np.sum(u_phys ** 2, axis=0)
    u_inf = float(np.sqrt(np.max(u_mag2)))
    u_L3 = float(np.mean(u_mag2 ** 1.5) ** (1.0 / 3.0))

    # Velocity gradient G[i, j] = ∂_j u_i
    G = np.zeros((3, 3, pgrid.N, pgrid.N, pgrid.N), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            G[i, j] = ifft_norm(pgrid, pgrid.ik[j] * pu_hat[i])

    # Symmetric strain S = (G + G^T)/2 and vorticity omega = curl u
    S = 0.5 * (G + np.swapaxes(G, 0, 1))
    omega_hat = np.cross(pgrid.ik, pu_hat, axis=0)
    omega = ifft_norm(pgrid, omega_hat)
    omega_sq = np.sum(omega ** 2, axis=0)
    omega_abs = np.sqrt(omega_sq)
    omega_inf = float(np.max(omega_abs))

    S_fro2 = np.sum(S ** 2, axis=(0, 1))

    # Check exact Node-1 residuals: div-free, reality, Betchov, energy orthogonality
    div_hat = np.sum(pgrid.ik * pu_hat, axis=0)
    div_rel = math.sqrt(float(np.sum(pgrid.w_rfft * np.abs(div_hat) ** 2))) / math.sqrt(max(scalars["Omega"], 1e-30))

    mean_S2 = float(np.mean(S_fro2))
    mean_half_om2 = 0.5 * float(np.mean(omega_sq))
    betchov_rel = abs(mean_S2 - mean_half_om2) / max(mean_half_om2, 1e-30)

    rhs_ns = rhs_real_ns(grid, u_hat)
    orthog_ns = abs(float(np.sum(grid.w_rfft * np.real(np.sum(np.conj(u_hat) * rhs_ns, axis=0)))))
    rhs_norm = math.sqrt(float(np.sum(grid.w_rfft * np.sum(np.abs(rhs_ns) ** 2, axis=0))))
    orthog_ns_rel = orthog_ns / max(math.sqrt(2.0 * scalars["E"]) * rhs_norm, 1e-30)

    if phase is not None:
        rhs_tw = rhs_phase_decoupled(grid, u_hat, phase)
        orthog_tw = abs(float(np.sum(grid.w_rfft * np.real(np.sum(np.conj(u_hat) * rhs_tw, axis=0)))))
        rhs_tw_norm = math.sqrt(float(np.sum(grid.w_rfft * np.sum(np.abs(rhs_tw) ** 2, axis=0))))
        orthog_tw_rel = orthog_tw / max(math.sqrt(2.0 * scalars["E"]) * rhs_tw_norm, 1e-30)
    else:
        orthog_tw_rel = None

    # Exact Pressure-Poisson: Delta p = (1/2)|omega|^2 - |S|_F^2
    # => p_hat(k) = fft(|S|^2 - 0.5|omega|^2) / (4*pi^2 * |k|^2)
    Q_source = S_fro2 - 0.5 * omega_sq
    Q_hat = fft_norm(pgrid, Q_source)
    p_hat = np.where(pgrid.nonzero, Q_hat / ((TWO_PI ** 2) * pgrid.k2_safe), 0.0 + 0.0j)
    p_hat[0, 0, 0] = 0.0 + 0.0j

    # Pressure Hessian Pi_ij = ∂_i ∂_j p -> -4*pi^2 k_i k_j p_hat
    Pi = np.zeros((3, 3, pgrid.N, pgrid.N, pgrid.N), dtype=np.float64)
    for i in range(3):
        for j in range(i, 3):
            Pi_ij = ifft_norm(pgrid, -(TWO_PI ** 2) * pgrid.k_vec[i] * pgrid.k_vec[j] * p_hat)
            Pi[i, j] = Pi_ij
            if i != j:
                Pi[j, i] = Pi_ij

    lap_p = Pi[0, 0] + Pi[1, 1] + Pi[2, 2]
    lap_rhs = 0.5 * omega_sq - S_fro2
    lap_rhs_zm = lap_rhs - float(np.mean(lap_rhs))
    poisson_rel = float(np.sqrt(np.mean((lap_p - lap_rhs_zm) ** 2))) / max(float(np.sqrt(np.mean(lap_rhs_zm ** 2))), 1e-30)

    # Eigenvalues and eigenframe of S: shape (P, P, P, 3, 3) -> eigh returns ascending [lam3, lam2, lam1]
    S_mat = np.moveaxis(S, (0, 1), (-2, -1))
    evals, evecs = np.linalg.eigh(S_mat)
    lam1 = evals[..., 2]
    lam2 = evals[..., 1]
    lam3 = evals[..., 0]
    e1 = evecs[..., :, 2]
    e2 = evecs[..., :, 1]
    e3 = evecs[..., :, 0]

    # Pointwise enstrophy stretching omega^T S omega
    om_vec = np.moveaxis(omega, 0, -1)  # (P, P, P, 3)
    om_S_om = np.einsum("...i,...ij,...j->...", om_vec, S_mat, om_vec)
    stretching = float(np.mean(om_S_om))

    # Normalized vorticity direction
    eps_om = max(1e-12 * omega_inf, 1e-30)
    om_hat = om_vec / np.sqrt(omega_sq[..., None] + eps_om ** 2)

    # Alignment cosines squared in S-eigenframe
    c1_sq = np.sum(om_hat * e1, axis=-1) ** 2
    c2_sq = np.sum(om_hat * e2, axis=-1) ** 2
    c3_sq = np.sum(om_hat * e3, axis=-1) ** 2

    # Eigenframe components of omega and Pi
    om_e1 = np.sum(om_vec * e1, axis=-1)
    om_e2 = np.sum(om_vec * e2, axis=-1)
    Pi_mat = np.moveaxis(Pi, (0, 1), (-2, -1))
    Pi_22 = np.einsum("...i,...ij,...j->...", e2, Pi_mat, e2)
    Pi_12 = np.einsum("...i,...ij,...j->...", e1, Pi_mat, e2)
    Pi_ww = np.einsum("...i,...ij,...j->...", om_hat, Pi_mat, om_hat)
    iso_p = (1.0 / 3.0) * lap_p

    # Step 22 Lund-Rogers sheetness s* = -3*sqrt(6) * lam1*lam2*lam3 / |S|^3
    S_fro3 = np.maximum(S_fro2, 1e-30) ** 1.5
    s_star = (-3.0 * math.sqrt(6.0) * lam1 * lam2 * lam3) / S_fro3
    lam2_over_lam1 = lam2 / np.maximum(np.abs(lam1), 1e-30)

    # Vorticity direction spatial gradient |grad omega_hat|^2 (Constantin-Fefferman / DHY)
    om_hat_eps = om_vec / np.sqrt(omega_sq[..., None] + (max(1e-5 * omega_inf, 1e-30)) ** 2)
    om_hat_C = np.moveaxis(om_hat_eps, -1, 0)  # (3, P, P, P)
    om_hat_hat = fft_norm(pgrid, om_hat_C)
    grad_om_hat_sq = np.zeros_like(omega_sq)
    for i in range(3):
        for j in range(3):
            d_ij = ifft_norm(pgrid, pgrid.ik[j] * om_hat_hat[i])
            grad_om_hat_sq += d_ij ** 2

    # Weights: global (|omega|^2) and hot core (|omega| >= 0.5 * omega_inf)
    core_mask = omega_abs >= 0.5 * omega_inf
    w_glob = omega_sq
    w_core = np.where(core_mask, omega_sq, 0.0)
    sum_glob = max(float(np.sum(w_glob)), 1e-30)
    sum_core = max(float(np.sum(w_core)), 1e-30)

    def wmean_core(arr: np.ndarray) -> float:
        return float(np.sum(w_core * arr) / sum_core)

    def wmean_glob(arr: np.ndarray) -> float:
        return float(np.sum(w_glob * arr) / sum_glob)

    # Step 25 Riesz Sign-Asymmetry & Axial Pressure-Saddle
    axial_saddle_core_frac = wmean_core((Pi_ww < 0.0).astype(np.float64))
    axial_saddle_glob_frac = wmean_glob((Pi_ww < 0.0).astype(np.float64))
    pi_ww_core = wmean_core(Pi_ww)
    iso_p_core = wmean_core(iso_p)
    riesz_asym_core = pi_ww_core / iso_p_core if abs(iso_p_core) > 1e-30 else float("nan")
    pi_ww_glob = wmean_glob(Pi_ww)
    iso_p_glob = wmean_glob(iso_p)
    riesz_asym_glob = pi_ww_glob / iso_p_glob if abs(iso_p_glob) > 1e-30 else float("nan")

    # Step 23-24 lock-breaker sign term 4 * w1 * w2 * (w1^2 + w2^2) * Pi_12
    pi12_lock_core = wmean_core(4.0 * om_e1 * om_e2 * (om_e1 ** 2 + om_e2 ** 2) * Pi_12)

    # Dimensionless vorticity-direction curvature ratio against mean wavenumber-sq P / Omega
    k_eff2 = max(scalars["P"] / max(scalars["Omega"], 1e-30), 1e-30)
    dir_curv_core = wmean_core(grad_om_hat_sq) / k_eff2
    dir_curv_glob = wmean_glob(grad_om_hat_sq) / k_eff2

    # Dimensionless stretching diagnostics
    gamma_omega = stretching / max(nu * scalars["P"], 1e-30)
    c_dep = stretching / max(scalars["Omega"] ** 1.5, 1e-30)
    alpha_eff = stretching / max(omega_inf * scalars["Omega"], 1e-30)

    return {
        **scalars,
        "u_inf": u_inf,
        "u_L3": u_L3,
        "omega_inf": omega_inf,
        "stretching": stretching,
        "gamma_Omega": gamma_omega,
        "C_dep": c_dep,
        "alpha_eff": alpha_eff,
        "align_e1_core": wmean_core(c1_sq),
        "align_e2_core": wmean_core(c2_sq),
        "align_e3_core": wmean_core(c3_sq),
        "align_e2_glob": wmean_glob(c2_sq),
        "lam2_over_lam1_core": wmean_core(lam2_over_lam1),
        "s_star_core": wmean_core(s_star),
        "s_star_glob": wmean_glob(s_star),
        "axial_saddle_core_frac": axial_saddle_core_frac,
        "axial_saddle_glob_frac": axial_saddle_glob_frac,
        "Pi_ww_core": pi_ww_core,
        "iso_p_core": iso_p_core,
        "riesz_asymmetry_core": riesz_asym_core,
        "riesz_asymmetry_glob": riesz_asym_glob,
        "Pi_22_core": wmean_core(Pi_22),
        "Pi_12_lock_breaker_core": pi12_lock_core,
        "dir_curvature_core": dir_curv_core,
        "dir_curvature_glob": dir_curv_glob,
        "core_vol_frac": float(np.mean(core_mask)),
        "core_enstrophy_frac": float(sum_core / sum_glob),
        "residuals": {
            "div_free_rel": div_rel,
            "betchov_rel": betchov_rel,
            "poisson_rel": poisson_rel,
            "orthog_ns_rel": orthog_ns_rel,
            "orthog_twinA_rel": orthog_tw_rel,
        },
    }


def integrate_3d(
    grid: Grid3D,
    u0_hat: np.ndarray,
    nu: float,
    T: float,
    mode: str = "real_ns",
    phase: np.ndarray | None = None,
    cfl: float = 0.25,
    dt_max: float = 0.005,
    n_autopsy: int = 8,
) -> dict[str, Any]:
    """
    Exact 2/3-dealiased Integrating-Factor RK4 (IFRK4) integration on T^3.
    mode in {'real_ns', 'phase_decoupled'}.
    """
    assert mode in ("real_ns", "phase_decoupled")
    if mode == "phase_decoupled":
        assert phase is not None, "phase array required for phase_decoupled mode."
        rhs_fn: Callable[[np.ndarray], np.ndarray] = lambda y: rhs_phase_decoupled(grid, y, phase)
    else:
        rhs_fn = lambda y: rhs_real_ns(grid, y)

    t0_wall = time.perf_counter()
    u_hat = enforce_real_divfree(grid, u0_hat)
    k2_visc = (TWO_PI ** 2) * nu * grid.k2

    t = 0.0
    step = 0
    int_omega = 0.0
    s_init = spectral_scalars(grid, u_hat, nu=nu)
    prev_omega = s_init["Omega"]
    E0 = s_init["E"]

    peak_omega = s_init["Omega"]
    peak_omega_t = 0.0
    peak_u_hat = u_hat.copy()

    # Sample evenly in time for autopsy checkpoints
    sample_times = np.linspace(0.0, T, n_autopsy + 1)
    next_sample_idx = 0
    history: list[dict[str, float]] = []
    autopsies: list[dict[str, Any]] = []

    def record_history(t_curr: float, sc: dict[str, float]) -> None:
        history.append({"t": t_curr, "E": sc["E"], "Omega": sc["Omega"], "P": sc["P"], "chi_over_nu": sc["chi_over_nu"]})

    record_history(0.0, s_init)
    autopsies.append({"t": 0.0, **compute_autopsy(grid, u_hat, nu=nu, phase=phase)})
    next_sample_idx = 1

    while t < T - 1e-13:
        u_phys = ifft_norm(grid, u_hat)
        u_inf = float(np.sqrt(np.max(np.sum(u_phys ** 2, axis=0))))
        dt_cfl = cfl * (1.0 / grid.N) / max(u_inf, 1e-8)
        dt = min(dt_max, dt_cfl, T - t)
        if next_sample_idx < len(sample_times) and t + dt > sample_times[next_sample_idx]:
            dt = sample_times[next_sample_idx] - t
        dt = max(dt, 1e-12)

        E_half = np.exp(-0.5 * k2_visc * dt)
        E_full = E_half * E_half

        # Standard IFRK4
        k1 = rhs_fn(u_hat)
        u2 = E_half * (u_hat + 0.5 * dt * k1)
        k2 = rhs_fn(u2)
        u3 = E_half * u_hat + 0.5 * dt * k2
        k3 = rhs_fn(u3)
        u4 = E_full * u_hat + dt * E_half * k3
        k4 = rhs_fn(u4)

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

        if step % 5 == 0 or abs(t - T) < 1e-12:
            record_history(t, sc)

        if next_sample_idx < len(sample_times) and abs(t - sample_times[next_sample_idx]) <= 1e-11:
            autopsies.append({"t": t, **compute_autopsy(grid, u_hat, nu=nu, phase=phase)})
            next_sample_idx += 1

    u_hat = enforce_real_divfree(grid, u_hat)
    s_final = spectral_scalars(grid, u_hat, nu=nu)
    leray_err_rel = abs(s_final["E"] + nu * int_omega - E0) / max(E0, 1e-30)

    peak_autopsy = {"t": peak_omega_t, **compute_autopsy(grid, peak_u_hat, nu=nu, phase=phase)}

    return {
        "mode": mode,
        "N": grid.N,
        "M_cutoff": grid.M,
        "nu": nu,
        "T": T,
        "steps": step,
        "wall_sec": time.perf_counter() - t0_wall,
        "E0": E0,
        "Omega0": s_init["Omega"],
        "E_final": s_final["E"],
        "Omega_final": s_final["Omega"],
        "peak_Omega": peak_omega,
        "peak_Omega_t": peak_omega_t,
        "amp_ratio": peak_omega / max(s_init["Omega"], 1e-30),
        "leray_hopf_rel_err": leray_err_rel,
        "initial_autopsy": autopsies[0],
        "peak_autopsy": peak_autopsy,
        "final_autopsy": autopsies[-1],
        "autopsies": autopsies,
        "history": history,
    }


def extract_dyadic_shell_amplitudes(grid: Grid3D, u_hat: np.ndarray, n_shells: int) -> np.ndarray:
    """Partition 3D Fourier mode energies into dyadic shells kappa_n = 2*pi * 2^n."""
    X0 = np.zeros(n_shells, dtype=np.float64)
    u2_mode = np.sum(np.abs(u_hat) ** 2, axis=0)
    w = grid.w_rfft
    k_abs = grid.k_abs
    for n in range(n_shells):
        if n == 0:
            mask = grid.active & (k_abs < 1.5)
        elif n == n_shells - 1:
            mask = grid.active & (k_abs >= 1.5 * (2.0 ** (n - 1)))
        else:
            mask = grid.active & (k_abs >= 1.5 * (2.0 ** (n - 1))) & (k_abs < 1.5 * (2.0 ** n))
        E_n = 0.5 * float(np.sum(w[mask] * u2_mode[mask]))
        X0[n] = math.sqrt(max(2.0 * E_n, 0.0))
    return X0


def tao_rhs_norms(grid: Grid3D, u_hat: np.ndarray, n_shells: int) -> tuple[float, float, np.ndarray]:
    """Compute matched nonlinear coefficient c_matched so Twin B has identical t=0 ||RHS||_{L2}."""
    X0 = extract_dyadic_shell_amplitudes(grid, u_hat, n_shells)
    kappa = TWO_PI * (2.0 ** np.arange(n_shells, dtype=np.float64))
    nl = np.zeros_like(X0)
    nl[:-1] -= (kappa[:-1] ** 2.5) * X0[:-1] * X0[1:]
    nl[1:] += (kappa[:-1] ** 2.5) * (X0[:-1] ** 2)
    tao_unit_norm = float(np.linalg.norm(nl))

    rhs_ns = rhs_real_ns(grid, u_hat)
    ns_rhs_norm = math.sqrt(float(np.sum(grid.w_rfft * np.sum(np.abs(rhs_ns) ** 2, axis=0))))
    c_matched = ns_rhs_norm / max(tao_unit_norm, 1e-12)
    return c_matched, ns_rhs_norm, X0


def run_tao_dyadic_cascade(
    X0: np.ndarray,
    nu: float,
    T: float,
    c_tao: float = 0.25,
    blowup_cap: float = 1e6,
) -> dict[str, Any]:
    """
    Twin B: Exact energy-conserving 3D-scaled Katz-Pavlovic / Tao dyadic shell ODE:
      dX_n/dt = -nu * kappa_n^2 * X_n + c_tao * (kappa_{n-1}^{5/2} X_{n-1}^2 - kappa_n^{5/2} X_n X_{n+1})
    with kappa_n = 2*pi * 2^n.
    """
    n_shells = len(X0)
    kappa = TWO_PI * (2.0 ** np.arange(n_shells, dtype=np.float64))
    kappa2 = kappa ** 2
    kappa25 = kappa[:-1] ** 2.5

    def ode(_t: float, X: np.ndarray) -> np.ndarray:
        dX = -nu * kappa2 * X
        flux = c_tao * kappa25 * X[:-1]
        dX[1:] += flux * X[:-1]
        dX[:-1] -= flux * X[1:]
        return dX

    def blowup_event(_t: float, X: np.ndarray) -> float:
        return blowup_cap - float(np.max(np.abs(X)))

    blowup_event.terminal = True  # type: ignore[attr-defined]
    blowup_event.direction = -1  # type: ignore[attr-defined]

    sol = solve_ivp(
        ode,
        (0.0, T),
        X0.copy(),
        method="Radau",
        rtol=1e-9,
        atol=1e-11,
        max_step=min(0.01, T / 20.0),
        events=blowup_event,
    )

    E_series = 0.5 * np.sum(sol.y ** 2, axis=0)
    Omega_series = np.sum(kappa2[:, None] * (sol.y ** 2), axis=0)
    Omega0 = float(Omega_series[0])
    peak_idx = int(np.argmax(Omega_series))
    peak_Omega = float(Omega_series[peak_idx])
    peak_t = float(sol.t[peak_idx])

    return {
        "n_shells": n_shells,
        "c_tao": c_tao,
        "nu": nu,
        "T_requested": T,
        "T_reached": float(sol.t[-1]),
        "blew_up_to_cap": len(sol.t_events[0]) > 0,
        "E0": float(E_series[0]),
        "E_final": float(E_series[-1]),
        "Omega0": Omega0,
        "Omega_final": float(Omega_series[-1]),
        "peak_Omega": peak_Omega,
        "peak_Omega_t": peak_t,
        "amp_ratio": peak_Omega / max(Omega0, 1e-30),
        "inviscid_E_drift_rel": abs(float(E_series[-1] - E_series[0])) / max(float(E_series[0]), 1e-30),
    }
