"""
Nasty 3D divergence-free initial conditions on T^3 = [0, 1)^3,
all normalized to a common target enstrophy Omega0 so comparisons are apples-to-apples,
plus a 2.5D test field for cross-checking Lean Step 35 Theorem 4.
"""

from __future__ import annotations

import math
import numpy as np

from solver_3d import (
    Grid3D,
    TWO_PI,
    enforce_real_divfree,
    fft_norm,
    scale_to_enstrophy,
)


def biot_savart_from_vorticity(grid: Grid3D, omega_phys: np.ndarray) -> np.ndarray:
    """Invert curl(u) = P(omega) in Fourier space: u_hat = i (k x omega_hat) / (2*pi*|k|^2)."""
    omega_hat = fft_norm(grid, omega_phys)
    u_hat = (1j / (TWO_PI * grid.k2_safe))[None, ...] * np.cross(grid.k_vec, omega_hat, axis=0)
    u_hat[:, ~grid.active] = 0.0 + 0.0j
    return enforce_real_divfree(grid, u_hat)


def taylor_green_3d(grid: Grid3D, Omega0: float = 150.0) -> np.ndarray:
    """Classic 3D Taylor-Green vortex normalized to Omega0."""
    x, y, z = grid.x, grid.y, grid.z
    ux = np.sin(TWO_PI * x) * np.cos(TWO_PI * y) * np.cos(TWO_PI * z)
    uy = -np.cos(TWO_PI * x) * np.sin(TWO_PI * y) * np.cos(TWO_PI * z)
    uz = np.zeros_like(ux)
    u_hat = fft_norm(grid, np.stack([ux, uy, uz], axis=0))
    return scale_to_enstrophy(grid, u_hat, Omega0)


def kida_pelz_high_sym(grid: Grid3D, Omega0: float = 150.0) -> np.ndarray:
    """Classic Kida-Pelz high-symmetry 3D vortex (strong early vortex stretching)."""
    x, y, z = grid.x, grid.y, grid.z
    ux = np.sin(TWO_PI * x) * (
        np.cos(3.0 * TWO_PI * y) * np.cos(TWO_PI * z) - np.cos(TWO_PI * y) * np.cos(3.0 * TWO_PI * z)
    )
    uy = np.sin(TWO_PI * y) * (
        np.cos(3.0 * TWO_PI * z) * np.cos(TWO_PI * x) - np.cos(TWO_PI * z) * np.cos(3.0 * TWO_PI * x)
    )
    uz = np.sin(TWO_PI * z) * (
        np.cos(3.0 * TWO_PI * x) * np.cos(TWO_PI * y) - np.cos(TWO_PI * x) * np.cos(3.0 * TWO_PI * y)
    )
    u_hat = fft_norm(grid, np.stack([ux, uy, uz], axis=0))
    return scale_to_enstrophy(grid, u_hat, Omega0)


def antiparallel_vortex_tubes(grid: Grid3D, Omega0: float = 150.0) -> np.ndarray:
    """
    Kerr-style perturbed antiparallel vortex tubes along x colliding near x = 0,
    engineered to drive Step 25 reconnection / axial pressure-saddle dynamics.
    """
    x, y, z = grid.x, grid.y, grid.z
    d = 0.18
    delta_y = 0.055
    delta_z = 0.035
    sigma = 0.075

    yc_1 = 0.5 + 0.5 * d - delta_y * np.cos(TWO_PI * x)
    yc_2 = 0.5 - 0.5 * d + delta_y * np.cos(TWO_PI * x)
    zc_both = 0.5 - delta_z * np.cos(TWO_PI * x)

    dy1 = np.sin(math.pi * (y - yc_1)) / math.pi
    dy2 = np.sin(math.pi * (y - yc_2)) / math.pi
    dz = np.sin(math.pi * (z - zc_both)) / math.pi

    r1_sq = dy1 ** 2 + dz ** 2
    r2_sq = dy2 ** 2 + dz ** 2

    dy1_dx = TWO_PI * delta_y * np.sin(TWO_PI * x)
    dy2_dx = -TWO_PI * delta_y * np.sin(TWO_PI * x)
    dz_dx = TWO_PI * delta_z * np.sin(TWO_PI * x)

    g1 = np.exp(-r1_sq / (sigma ** 2))
    g2 = np.exp(-r2_sq / (sigma ** 2))

    # Break exact parity slightly with weak third-harmonic twist so helicity != 0
    twist = 0.15 * np.sin(TWO_PI * x) * np.cos(TWO_PI * y)
    ox = g1 - g2
    oy = dy1_dx * g1 - dy2_dx * g2 + twist * (g1 + g2)
    oz = dz_dx * (g1 - g2)

    u_hat = biot_savart_from_vorticity(grid, np.stack([ox, oy, oz], axis=0))
    return scale_to_enstrophy(grid, u_hat, Omega0)


def colliding_swirling_rings(grid: Grid3D, Omega0: float = 150.0) -> np.ndarray:
    """
    Two counter-rotating, swirling, azimuthally modulated vortex rings at z = 0.36 & z = 0.64
    slamming head-on toward z = 0.5 (Hou-Luo / colliding-ring axial-saddle geometry).
    """
    x, y, z = grid.x, grid.y, grid.z
    dx = np.sin(math.pi * (x - 0.5)) / math.pi
    dy = np.sin(math.pi * (y - 0.5)) / math.pi
    rho = np.sqrt(dx ** 2 + dy ** 2 + 1e-12)
    theta = np.arctan2(dy, dx)

    # Azimuthal tangent e_theta and radial unit vector e_rho
    er_x, er_y = dx / rho, dy / rho
    et_x, et_y = -dy / rho, dx / rho

    R0 = 0.18
    sigma = 0.075
    azim = 1.0 + 0.30 * np.cos(3.0 * theta) + 0.15 * np.sin(4.0 * theta)

    dz1 = np.sin(math.pi * (z - 0.37)) / math.pi
    dz2 = np.sin(math.pi * (z - 0.63)) / math.pi

    g1 = np.exp(-((rho - R0) ** 2 + dz1 ** 2) / (sigma ** 2)) * azim
    g2 = np.exp(-((rho - R0) ** 2 + dz2 ** 2) / (sigma ** 2)) * azim

    # Ring 1 (+theta circulation -> moves +z) collides head-on with Ring 2 (-theta -> moves -z)
    # Plus axial swirl omega_z to make helicity strictly nonzero (3D swirling rings)
    swirl = 0.45
    ox = g1 * et_x - g2 * et_x + swirl * (g1 * er_x + g2 * er_x)
    oy = g1 * et_y - g2 * et_y + swirl * (g1 * er_y + g2 * er_y)
    oz = swirl * (g1 - 0.8 * g2)

    u_hat = biot_savart_from_vorticity(grid, np.stack([ox, oy, oz], axis=0))
    return scale_to_enstrophy(grid, u_hat, Omega0)


def build_25d_test_field(grid: Grid3D, Omega0: float = 150.0) -> np.ndarray:
    """Pure 2.5D flow (kz = 0 only, nonzero u_z) for Lean Step 35 cross-checking."""
    x, y = grid.x, grid.y
    ux = np.sin(TWO_PI * x) * np.cos(TWO_PI * y) + 0.5 * np.sin(2.0 * TWO_PI * x) * np.cos(TWO_PI * y)
    uy = -np.cos(TWO_PI * x) * np.sin(TWO_PI * y) - np.cos(2.0 * TWO_PI * x) * np.sin(TWO_PI * y)
    uz = 0.8 * np.cos(TWO_PI * x) + 0.6 * np.sin(TWO_PI * y) + 0.4 * np.cos(TWO_PI * (x + y))
    u_hat = fft_norm(grid, np.stack([ux, uy, uz], axis=0))
    return scale_to_enstrophy(grid, u_hat, Omega0)
