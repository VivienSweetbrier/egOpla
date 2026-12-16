"""
Experiment #4: 3D Axisymmetric Euler & Navier-Stokes with Swirl
(Hou-Luo Wall Pinch vs. Boundary-Free Interior Vortex Rings & Step 36/37 3D Directional-Twist Lab)

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero modifications to Lean or prior lab files.
  - Node 1 pre-flight exactness gate checks 5D Laplacian -Delta_5 Biot-Savart inversion,
    exact 3D incompressibility div(u) = 0, div(omega) = 0, and cylindrical energy quadrature (< 1e-11).
  - Emits experiment4_axisym_3d_euler_ns.png, experiment4_report.json, and experiment4_manifest.json.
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


LAB_DIR = Path(r"C:\Users\Vivian\Desktop\DreamLLM\bsa-r\ns_adversarial_lab")
ARTIFACT_DIR = Path(
    r"C:\Users\Vivian\.gemini\antigravity\brain\e8ead93c-8128-4b1a-ae70-fa039e6dbda0"
)
SCRIPT_PATH = LAB_DIR / "experiment4_axisym_3d_euler_ns_lab.py"
PNG_PATH = LAB_DIR / "experiment4_axisym_3d_euler_ns.png"
ARTIFACT_PNG_PATH = ARTIFACT_DIR / "experiment4_axisym_3d_euler_ns.png"
REPORT_PATH = LAB_DIR / "experiment4_report.json"
MANIFEST_PATH = LAB_DIR / "experiment4_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# MODULE 1: Exact Even-Chebyshev (r in [0,1]) x Periodic-Fourier (z in [-pi/2,pi/2))
# ==============================================================================
def cheb_full_matrix(n_cheb: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standard Trefethen Chebyshev-Gauss-Lobatto D1, D2, and Clenshaw-Curtis weights on [-1, 1]."""
    j = np.arange(n_cheb + 1, dtype=np.float64)
    x = np.cos(math.pi * j / n_cheb)
    c = np.ones(n_cheb + 1, dtype=np.float64)
    c[0] = 2.0
    c[-1] = 2.0
    c = c * ((-1.0) ** j)

    X = np.tile(x[:, None], (1, n_cheb + 1))
    dX = X - X.T
    D1 = (c[:, None] / c[None, :]) / (dX + np.eye(n_cheb + 1))
    D1 = D1 - np.diag(np.sum(D1, axis=1))
    D2 = D1 @ D1

    # Clenshaw-Curtis quadrature weights on [-1, 1] for n_cheb even
    theta = math.pi * j / n_cheb
    w = np.zeros(n_cheb + 1, dtype=np.float64)
    v = np.ones(n_cheb - 1, dtype=np.float64)
    ii = slice(1, n_cheb)
    for k in range(1, n_cheb // 2):
        v = v - 2.0 * np.cos(2.0 * k * theta[ii]) / (4.0 * k * k - 1.0)
    v = v - np.cos(n_cheb * theta[ii]) / (n_cheb * n_cheb - 1.0)
    w[0] = 1.0 / (n_cheb * n_cheb - 1.0)
    w[-1] = w[0]
    w[ii] = 2.0 * v / n_cheb
    return x, D1, D2, w


class AxisymSpectralOps:
    """
    Exact cylindrical operators for axisymmetric 3D Euler & Navier-Stokes on
    (r, z) in [0, 1] x [-pi/2, pi/2), periodic with period pi in z.
    Radial grid uses M+1 even-Chebyshev nodes (r_0 = 1 down to r_M = 0) so points
    cluster strongly near the boundary wall r = 1.
    """

    def __init__(self, M_rad: int = 48, N_z: int = 256) -> None:
        self.M = M_rad
        self.Nz = N_z
        self.n_r = M_rad + 1
        N_full = 2 * M_rad

        x_full, D1_full, D2_full, w_full = cheb_full_matrix(N_full)
        self.r = x_full[: M_rad + 1].copy()  # r[0] = 1.0, r[M] = 0.0
        self.r[0] = 1.0
        self.r[-1] = 0.0

        # Fold even symmetry f(-r) = f(r): column j < M combines with +D1[:, 2M - j]
        # Fold odd symmetry g(-r) = -g(r): column j < M combines with -D1[:, 2M - j]
        self.Dr = D1_full[: M_rad + 1, : M_rad + 1].copy()
        self.Dr[:, :M_rad] += D1_full[: M_rad + 1, N_full:M_rad:-1]
        self.Dr_odd = D1_full[: M_rad + 1, : M_rad + 1].copy()
        self.Dr_odd[:, :M_rad] -= D1_full[: M_rad + 1, N_full:M_rad:-1]
        self.Drr = D2_full[: M_rad + 1, : M_rad + 1].copy()
        self.Drr[:, :M_rad] += D2_full[: M_rad + 1, N_full:M_rad:-1]

        # Enforce exact zero derivative at r = 0 for even functions (Dr_odd[M, :] stays nonzero!)
        self.Dr[-1, :] = 0.0

        # Exact spectral quadrature weights wr_cyl for cylindrical integrals int_0^1 r * g(r) dr on even g(r)
        # Expand even g(r_j) = sum_{k=0}^M c_k T_{2k}(r_j) via Type-I DCT matrix on theta_j = j*pi/(2M),
        # and integrate int_0^1 r * T_{2k}(r) dr analytically: 1/2 (k=0), 0 (k odd), -1/(2*(k^2 - 1)) (k>=2 even).
        j_idx = np.arange(M_rad + 1, dtype=np.float64)
        k_idx = np.arange(M_rad + 1, dtype=np.float64)
        T_even = np.cos(math.pi * np.outer(j_idx, k_idx) / M_rad)  # (M+1, M+1): T_{2k}(r_j)
        mom_r = np.zeros(M_rad + 1, dtype=np.float64)
        mom_r[0] = 0.5
        for kv in range(2, M_rad + 1, 2):
            mom_r[kv] = -0.5 / (kv * kv - 1.0)
        self.wr_cyl = np.linalg.solve(T_even.T, mom_r)

        # Exact 5D radial Laplacian L_r = d_rr + (3/r) d_r, with L'Hopital 4*d_rr at r=0
        self.Lr = self.Drr.copy()
        self.Lr[:-1, :] += (3.0 / self.r[:-1])[:, None] * self.Dr[:-1, :]
        self.Lr[-1, :] = 4.0 * self.Drr[-1, :]

        # Axial periodic Fourier grid on z in [-pi/2, pi/2), period Lz = pi
        self.Lz = math.pi
        self.dz = self.Lz / N_z
        self.z = -0.5 * self.Lz + self.dz * np.arange(N_z, dtype=np.float64)
        self.kz = 2.0 * math.pi * np.fft.rfftfreq(N_z, d=self.dz)  # 0, 2, 4, ..., Nz
        self.kz_max = float(np.max(self.kz))
        self.dealias_z = self.kz <= (2.0 / 3.0) * self.kz_max
        self.ikz = 1j * self.kz
        self.n_kz = len(self.kz)

        # Precompute batched inverse matrices for Biot-Savart -(L_r - kz^2 I) psi1_hat = omega1_hat, psi1(1,z)=0
        self.active_mask = self.dealias_z.copy()
        self.active_mask[0] = True
        active_kz = self.kz[self.active_mask]
        I_int = np.eye(M_rad, dtype=np.float64)
        Lr_int = self.Lr[1:, 1:]
        self.bs_inv = np.stack(
            [np.linalg.inv(-(Lr_int - (kz_v ** 2) * I_int)) for kz_v in active_kz], axis=0
        )

    def solve_psi1(self, omega1_hat: np.ndarray) -> np.ndarray:
        """Given omega1_hat shape (M+1, n_kz), solve -Delta_5 psi1 = omega1 with psi1(1, z) = 0."""
        psi1_hat = np.zeros_like(omega1_hat, dtype=np.complex128)
        m = self.active_mask
        psi1_hat[1:, m] = np.einsum("mij,jm->im", self.bs_inv, omega1_hat[1:, m])
        return psi1_hat

    def build_viscous_step_inv(self, nu: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Precompute batched Crank-Nicolson inverse matrices (I - 0.5*dt*nu*(L_r - kz^2 I))^-1 for:
          - omega1: Dirichlet wall condition omega1(1, z) = 0
          - u1: free-slip Neumann wall condition d_r u1(1, z) = 0
        """
        I_full = np.eye(self.n_r, dtype=np.float64)
        inv_om = []
        inv_u1 = []
        for kz_v in self.kz[self.active_mask]:
            op = self.Lr - (kz_v ** 2) * I_full
            mat_om = I_full - 0.5 * dt * nu * op
            mat_om[0, :] = 0.0
            mat_om[0, 0] = 1.0

            mat_u1 = I_full - 0.5 * dt * nu * op
            mat_u1[0, :] = self.Dr[0, :]  # d_r u1(1, z) = 0

            inv_om.append(np.linalg.inv(mat_om))
            inv_u1.append(np.linalg.inv(mat_u1))
        return np.stack(inv_om, axis=0), np.stack(inv_u1, axis=0)

    def rhs_hat(
        self, u1_hat: np.ndarray, omega1_hat: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute inviscid Euler RHS in Fourier-z x physical-r space, plus psi1_hat."""
        u1h = u1_hat * self.dealias_z[None, :]
        om1h = omega1_hat * self.dealias_z[None, :]
        psi1h = self.solve_psi1(om1h)

        # Physical fields (shape (n_r, Nz))
        u1 = np.fft.irfft(u1h, n=self.Nz, axis=1)
        om1 = np.fft.irfft(om1h, n=self.Nz, axis=1)
        psi1 = np.fft.irfft(psi1h, n=self.Nz, axis=1)

        d_z_psi1 = np.fft.irfft(self.ikz[None, :] * psi1h, n=self.Nz, axis=1)
        d_z_u1 = np.fft.irfft(self.ikz[None, :] * u1h, n=self.Nz, axis=1)
        d_z_om1 = np.fft.irfft(self.ikz[None, :] * om1h, n=self.Nz, axis=1)

        d_r_psi1 = self.Dr @ psi1
        d_r_u1 = self.Dr @ u1
        d_r_om1 = self.Dr @ om1

        r2d = self.r[:, None]
        ur = -r2d * d_z_psi1
        uz = 2.0 * psi1 + r2d * d_r_psi1

        rhs_u1 = -(ur * d_r_u1 + uz * d_z_u1) + 2.0 * d_z_psi1 * u1
        # d_z(u1^2) dealiased cleanly in Fourier z
        u1_sq_hat = np.fft.rfft(u1 * u1, axis=1) * self.dealias_z[None, :]
        dz_u1_sq = np.fft.irfft(self.ikz[None, :] * u1_sq_hat, n=self.Nz, axis=1)
        rhs_om1 = -(ur * d_r_om1 + uz * d_z_om1) + dz_u1_sq

        rhs_u1_hat = np.fft.rfft(rhs_u1, axis=1) * self.dealias_z[None, :]
        rhs_om1_hat = np.fft.rfft(rhs_om1, axis=1) * self.dealias_z[None, :]
        return rhs_u1_hat, rhs_om1_hat, psi1h

    def diagnostics(self, u1_hat: np.ndarray, omega1_hat: np.ndarray, nu: float) -> dict:
        """Compute full 3D velocity, vorticity, Energy, Enstrophy, Step 36/37 P_dir/P, and core scale."""
        u1h = u1_hat * self.dealias_z[None, :]
        om1h = omega1_hat * self.dealias_z[None, :]
        psi1h = self.solve_psi1(om1h)

        u1 = np.fft.irfft(u1h, n=self.Nz, axis=1)
        om1 = np.fft.irfft(om1h, n=self.Nz, axis=1)
        psi1 = np.fft.irfft(psi1h, n=self.Nz, axis=1)

        dz_psi1 = np.fft.irfft(self.ikz[None, :] * psi1h, n=self.Nz, axis=1)
        dr_psi1 = self.Dr @ psi1
        dr_u1 = self.Dr @ u1
        dz_u1 = np.fft.irfft(self.ikz[None, :] * u1h, n=self.Nz, axis=1)

        r2d = self.r[:, None]
        ur = -r2d * dz_psi1
        ut = r2d * u1
        uz = 2.0 * psi1 + r2d * dr_psi1

        u_mag = np.sqrt(ur * ur + ut * ut + uz * uz)
        u_linf = float(np.max(u_mag))

        # Full 3D vorticity components: (-r*dz u1, r*omega1, 2*u1 + r*dr u1)
        wr = -r2d * dz_u1
        wt = r2d * om1
        wz = 2.0 * u1 + r2d * dr_u1
        w_sq = wr * wr + wt * wt + wz * wz
        w_mag = np.sqrt(w_sq)
        w_linf = float(np.max(w_mag))
        idx_peak = np.unravel_index(int(np.argmax(w_mag)), w_mag.shape)
        r_peak = float(self.r[idx_peak[0]])
        z_peak = float(self.z[idx_peak[1]])

        # Cylindrical volume integral helper: 2*pi * int_{-Lz/2}^{Lz/2} int_0^1 f(r,z) r dr dz
        def cyl_int(field: np.ndarray) -> float:
            axial_sum = np.sum(field, axis=1) * self.dz
            return float(2.0 * math.pi * np.dot(self.wr_cyl, axial_sum))

        energy = 0.5 * cyl_int(ur * ur + ut * ut + uz * uz)
        enstrophy = 0.5 * cyl_int(w_sq)

        # Step 36/37 Exact 3D Cylindrical Palinstrophy Split (wr, wt are ODD in r; wz is EVEN in r)
        dr_wr = self.Dr_odd @ wr
        dr_wt = self.Dr_odd @ wt
        dr_wz = self.Dr @ wz
        dz_wr = np.fft.irfft(self.ikz[None, :] * np.fft.rfft(wr, axis=1) * self.dealias_z[None, :], n=self.Nz, axis=1)
        dz_wt = np.fft.irfft(self.ikz[None, :] * np.fft.rfft(wt, axis=1) * self.dealias_z[None, :], n=self.Nz, axis=1)
        dz_wz = np.fft.irfft(self.ikz[None, :] * np.fft.rfft(wz, axis=1) * self.dealias_z[None, :], n=self.Nz, axis=1)

        # Full |nabla omega|^2 including exact cylindrical theta-connection terms (om1^2 + (dz u1)^2)
        grad_w_sq = (
            dr_wr ** 2 + dr_wt ** 2 + dr_wz ** 2
            + dz_wr ** 2 + dz_wt ** 2 + dz_wz ** 2
            + om1 ** 2 + dz_u1 ** 2
        )
        # Smooth exact |nabla |omega||^2 = ((w . dr w)^2 + (w . dz w)^2) / |w|^2
        w_dot_dr = wr * dr_wr + wt * dr_wt + wz * dr_wz
        w_dot_dz = wr * dz_wr + wt * dz_wt + wz * dz_wz
        grad_mag_sq = np.where(w_sq > 1e-24, (w_dot_dr ** 2 + w_dot_dz ** 2) / (w_sq + 1e-30), 0.0)

        palinstrophy = 0.5 * cyl_int(grad_w_sq)
        p_mag = 0.5 * cyl_int(grad_mag_sq)
        p_dir = max(0.0, palinstrophy - p_mag)
        p_dir_frac = p_dir / palinstrophy if palinstrophy > 1e-18 else 0.0

        l_core = math.sqrt(enstrophy / palinstrophy) if palinstrophy > 1e-18 else 1.0
        re_loc = (u_linf * l_core / nu) if nu > 0.0 else float("inf")

        # Resolution diagnostics: top Chebyshev mode energy & high axial Fourier band
        # Exact Chebyshev transform via symmetric cosine extension
        u1_phys_abs = np.abs(u1h[:, : self.Nz // 3])
        # Simple axial spectral tail ratio
        ax_spec = np.sqrt(np.mean(np.abs(u1h) ** 2 + np.abs(om1h) ** 2, axis=0))
        active_ax = ax_spec[self.dealias_z]
        ax_tail = float(np.max(active_ax[-max(6, len(active_ax) // 10) :])) / (float(np.max(active_ax)) + 1e-30)

        # Radial Chebyshev cosine-mode tail check across ALL z columns (RMS over z for u1 & om1)
        # Avoids 0/0 noise when a symmetry slice z = z_peak has u1 == 0!
        u1_even = np.concatenate([u1, u1[-2:0:-1, :]], axis=0)
        om1_even = np.concatenate([om1, om1[-2:0:-1, :]], axis=0)
        cu = np.abs(np.fft.rfft(u1_even, axis=0)) / u1_even.shape[0]
        co = np.abs(np.fft.rfft(om1_even, axis=0)) / om1_even.shape[0]
        rad_spec = np.sqrt(np.mean(cu ** 2 + co ** 2, axis=1))
        rad_tail = float(np.max(rad_spec[-6:])) / (float(np.max(rad_spec)) + 1e-30)

        return {
            "w_linf": w_linf,
            "u_linf": u_linf,
            "r_peak": r_peak,
            "z_peak": z_peak,
            "energy": energy,
            "enstrophy": enstrophy,
            "palinstrophy": palinstrophy,
            "p_mag": p_mag,
            "p_dir": p_dir,
            "p_dir_frac": p_dir_frac,
            "l_core": l_core,
            "re_loc": re_loc,
            "ax_tail": ax_tail,
            "rad_tail": rad_tail,
            "w_mag_grid": w_mag,
            "psi1_grid": psi1,
        }


# ==============================================================================
# MODULE 2: Node 1 Pre-Flight Exactness Gate
# ==============================================================================
def run_preflight(ops: AxisymSpectralOps) -> dict:
    R2, Z2 = np.meshgrid(ops.r, ops.z, indexing="ij")

    # 1. Quadrature check: 2*pi * int_{-pi/2}^{pi/2} int_0^1 r^3 dr dz = 2*pi * pi * (1/4) = pi^2 / 2
    f_quad = R2 ** 2  # integrand g(r) = r^2 -> int r * r^2 dr = 1/4
    q_num = float(2.0 * math.pi * np.dot(ops.wr_cyl, np.sum(f_quad, axis=1) * ops.dz))
    q_err = abs(q_num - 0.5 * (math.pi ** 2))

    # 2. Biot-Savart -Delta_5 inversion on psi1_ex = (1 - r^2)^2 * sin(2z)
    # Wait: compute -Delta_5[(1-r^2)^2 sin(2z)] analytically:
    # Let g(r) = 1 - 2r^2 + r^4. g'(r) = -4r + 4r^3, g''(r) = -4 + 12r^2.
    # (d_rr + 3/r d_r)g = (-4 + 12r^2) + 3(-4 + 4r^2) = -16 + 24r^2.
    # -Delta_5 psi1 = -( (-16 + 24r^2) - 4*(1 - r^2)^2 ) * sin(2z).
    psi1_ex = ((1.0 - R2 ** 2) ** 2) * np.sin(2.0 * Z2)
    om1_ex = -((-16.0 + 24.0 * (R2 ** 2)) - 4.0 * ((1.0 - R2 ** 2) ** 2)) * np.sin(2.0 * Z2)
    om1_ex_hat = np.fft.rfft(om1_ex, axis=1)
    psi1_rec = np.fft.irfft(ops.solve_psi1(om1_ex_hat), n=ops.Nz, axis=1)
    bs_err = float(np.max(np.abs(psi1_rec - psi1_ex)))

    # 3. Incompressibility div(u) = 0 and div(omega) = 0 for u1 = (1-r^2)*sin(2z), psi1 = psi1_ex
    u1_ex = (1.0 - R2 ** 2) * np.sin(2.0 * Z2)
    u1h = np.fft.rfft(u1_ex, axis=1)
    psih = np.fft.rfft(psi1_ex, axis=1)
    dz_psi = np.fft.irfft(ops.ikz[None, :] * psih, n=ops.Nz, axis=1)
    dr_psi = ops.Dr @ psi1_ex
    ur = -R2 * dz_psi
    uz = 2.0 * psi1_ex + R2 * dr_psi

    # Cylindrical div(u) = (1/r) d_r(r*ur) + d_z(uz); at r=0: 2*d_r(ur) + d_z(uz)
    # Note: r*ur is EVEN in r -> use ops.Dr; ur itself is ODD in r -> use ops.Dr_odd!
    dr_rur = ops.Dr @ (R2 * ur)
    dz_uz = np.fft.irfft(ops.ikz[None, :] * np.fft.rfft(uz, axis=1), n=ops.Nz, axis=1)
    div_u = np.zeros_like(ur)
    div_u[:-1, :] = dr_rur[:-1, :] / R2[:-1, :] + dz_uz[:-1, :]
    div_u[-1, :] = 2.0 * (ops.Dr_odd @ ur)[-1, :] + dz_uz[-1, :]
    div_u_err = float(np.max(np.abs(div_u)))

    # Exact div(omega) = 0 (wr is ODD in r, r*wr is EVEN in r)
    dz_u1 = np.fft.irfft(ops.ikz[None, :] * u1h, n=ops.Nz, axis=1)
    dr_u1 = ops.Dr @ u1_ex
    wr = -R2 * dz_u1
    wz = 2.0 * u1_ex + R2 * dr_u1
    dr_rwr = ops.Dr @ (R2 * wr)
    dz_wz = np.fft.irfft(ops.ikz[None, :] * np.fft.rfft(wz, axis=1), n=ops.Nz, axis=1)
    div_w = np.zeros_like(wr)
    div_w[:-1, :] = dr_rwr[:-1, :] / R2[:-1, :] + dz_wz[:-1, :]
    div_w[-1, :] = 2.0 * (ops.Dr_odd @ wr)[-1, :] + dz_wz[-1, :]
    div_w_err = float(np.max(np.abs(div_w)))

    assert q_err < 1e-12, f"Quadrature check failed: {q_err}"
    assert bs_err < 1e-11, f"Biot-Savart -Delta_5 check failed: {bs_err}"
    assert div_u_err < 1e-11, f"Incompressibility check failed: {div_u_err}"
    assert div_w_err < 1e-11, f"Vorticity div check failed: {div_w_err}"

    return {
        "quadrature_err": q_err,
        "biot_savart_delta5_err": bs_err,
        "div_u_err": div_u_err,
        "div_omega_err": div_w_err,
    }


# ==============================================================================
# MODULE 3: IMEX Heun + Crank-Nicolson Time Stepper
# ==============================================================================
def run_3d_regime(
    ops: AxisymSpectralOps,
    name: str,
    init_type: str,
    nu: float,
    amp: float = 5.5,
    t_max: float = 0.28,
    dt: float = 2.5e-4,
    amp_ceiling: float = 400.0,
) -> dict:
    R2, Z2 = np.meshgrid(ops.r, ops.z, indexing="ij")
    if init_type == "wall":
        u1_0 = amp * np.exp(-3.5 * ((1.0 - R2 ** 2) ** 2)) * np.sin(2.0 * Z2)
    elif init_type == "interior":
        u1_0 = amp * np.exp(-14.0 * ((R2 ** 2 - 0.25) ** 2)) * np.sin(2.0 * Z2)
    else:
        raise ValueError(f"Unknown init_type: {init_type}")

    u1h = np.fft.rfft(u1_0, axis=1) * ops.dealias_z[None, :]
    om1h = np.zeros_like(u1h, dtype=np.complex128)

    if nu > 0.0:
        inv_om, inv_u1 = ops.build_viscous_step_inv(nu, dt)

    def viscous_op_apply(field_hat: np.ndarray) -> np.ndarray:
        """Apply nu * Delta_5 to modal columns."""
        out = ops.Lr @ field_hat - (ops.kz[None, :] ** 2) * field_hat
        return nu * out

    d0 = ops.diagnostics(u1h, om1h, nu)
    e0 = d0["energy"]
    t_cur = 0.0
    n_steps = int(round(t_max / dt))
    sample_every = max(1, n_steps // 120)

    hist = {
        "t": [0.0],
        "w_linf": [d0["w_linf"]],
        "energy": [d0["energy"]],
        "enstrophy": [d0["enstrophy"]],
        "p_dir_frac": [d0["p_dir_frac"]],
        "l_core": [d0["l_core"]],
        "re_loc": [d0["re_loc"] if math.isfinite(d0["re_loc"]) else None],
    }

    stop_reason = "completed_t_max"
    last_diag = d0

    for step_idx in range(1, n_steps + 1):
        rhs_u1_1, rhs_om1_1, _ = ops.rhs_hat(u1h, om1h)

        if nu == 0.0:
            # Explicit Heun (RK2) for pure inviscid Euler (no spurious boundary dissipation)
            u1_pred = u1h + dt * rhs_u1_1
            om1_pred = om1h + dt * rhs_om1_1
            rhs_u1_2, rhs_om1_2, _ = ops.rhs_hat(u1_pred, om1_pred)
            u1h = (u1h + 0.5 * dt * (rhs_u1_1 + rhs_u1_2)) * ops.dealias_z[None, :]
            om1h = (om1h + 0.5 * dt * (rhs_om1_1 + rhs_om1_2)) * ops.dealias_z[None, :]
        else:
            # IMEX: Explicit Heun advection/stretching + Crank-Nicolson exact viscous implicit solve
            # Predictor with half-step viscous guess -> full-step CN midpoint
            diff_u1_1 = viscous_op_apply(u1h)
            diff_om1_1 = viscous_op_apply(om1h)
            u1_pred = u1h + dt * (rhs_u1_1 + diff_u1_1)
            om1_pred = om1h + dt * (rhs_om1_1 + diff_om1_1)
            u1_pred[0, :] = u1_pred[1, :]  # gentle Neumann pred hint
            om1_pred[0, :] = 0.0

            rhs_u1_2, rhs_om1_2, _ = ops.rhs_hat(u1_pred, om1_pred)
            rhs_u1_mid = 0.5 * (rhs_u1_1 + rhs_u1_2)
            rhs_om1_mid = 0.5 * (rhs_om1_1 + rhs_om1_2)

            b_u1 = u1h + 0.5 * dt * diff_u1_1 + dt * rhs_u1_mid
            b_u1[0, :] = 0.0  # Neumann d_r u1(1, z) = 0
            b_om = om1h + 0.5 * dt * diff_om1_1 + dt * rhs_om1_mid
            b_om[0, :] = 0.0  # Dirichlet omega1(1, z) = 0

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

        # Fast CFL/amplitude monitor every step, full diagnostics every sample_every or trigger
        if step_idx % sample_every == 0 or step_idx % 8 == 0:
            dg = ops.diagnostics(u1h, om1h, nu)
            last_diag = dg
            over_amp = dg["w_linf"] >= amp_ceiling
            over_res = max(dg["ax_tail"], dg["rad_tail"]) >= 8e-3 and step_idx > 12

            if step_idx % sample_every == 0 or over_amp or over_res:
                hist["t"].append(t_cur)
                hist["w_linf"].append(dg["w_linf"])
                hist["energy"].append(dg["energy"])
                hist["enstrophy"].append(dg["enstrophy"])
                hist["p_dir_frac"].append(dg["p_dir_frac"])
                hist["l_core"].append(dg["l_core"])
                hist["re_loc"].append(dg["re_loc"] if math.isfinite(dg["re_loc"]) else None)

            if over_amp:
                stop_reason = f"amplitude_ceiling_{int(amp_ceiling)}_surged"
                break
            if over_res:
                stop_reason = "spectral_resolution_limit_surged"
                break

    e_rel_drift = abs(last_diag["energy"] - e0) / (e0 + 1e-30)
    return {
        "name": name,
        "init_type": init_type,
        "nu": nu,
        "t_end": t_cur,
        "stop_reason": stop_reason,
        "w_linf_init": d0["w_linf"],
        "w_linf_peak": float(max(hist["w_linf"])),
        "w_linf_final": last_diag["w_linf"],
        "amplification_factor": float(max(hist["w_linf"])) / (d0["w_linf"] + 1e-30),
        "r_peak_final": last_diag["r_peak"],
        "z_peak_final": last_diag["z_peak"],
        "energy_init": e0,
        "energy_final": last_diag["energy"],
        "energy_rel_change": e_rel_drift,
        "enstrophy_init": d0["enstrophy"],
        "enstrophy_final": last_diag["enstrophy"],
        "p_dir_frac_init": d0["p_dir_frac"],
        "p_dir_frac_final": last_diag["p_dir_frac"],
        "l_core_init": d0["l_core"],
        "l_core_final": last_diag["l_core"],
        "re_loc_final": last_diag["re_loc"] if math.isfinite(last_diag["re_loc"]) else None,
        "ax_tail_final": last_diag["ax_tail"],
        "rad_tail_final": last_diag["rad_tail"],
        "history": hist,
        "final_w_mag_grid": last_diag["w_mag_grid"],
        "final_psi1_grid": last_diag["psi1_grid"],
    }


# ==============================================================================
# MODULE 4: 4-Panel Publication Figure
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
        "3D Axisymmetric Euler & Navier-Stokes with Swirl: Hou-Luo Wall Pinch vs. Interior Rings",
        fontsize=14,
        fontweight="bold",
        color="#f8fafc",
        y=0.975,
    )

    # ------------------------------------------------------------------
    # Panel 1: 2D (r, z) Heatmap of 3D |omega(r,z)| + Streamlines for Wall Euler
    # ------------------------------------------------------------------
    ax1 = axes[0, 0]
    euler_wall = results[0]
    w_grid = euler_wall["final_w_mag_grid"]
    psi_grid = euler_wall["final_psi1_grid"]
    # Center axially around the pinch stagnation plane z_peak (periodic shift)
    j_peak_z = int(np.argmin(np.abs(ops.z - euler_wall["z_peak_final"])))
    shift_z = (ops.Nz // 2) - j_peak_z
    w_grid = np.roll(w_grid, shift_z, axis=1)
    psi_grid = np.roll(psi_grid, shift_z, axis=1)
    z_rel = ops.z - ops.z[ops.Nz // 2]
    Z_plot, R_plot = np.meshgrid(z_rel, ops.r)

    pcm = ax1.pcolormesh(R_plot, Z_plot, w_grid, shading="gouraud", cmap="inferno")
    cbar = fig.colorbar(pcm, ax=ax1, fraction=0.046, pad=0.03)
    cbar.set_label(r"3D Vorticity Magnitude $|\omega(r, z)|$", color="#e2e8f0", fontsize=8.5)
    cbar.ax.yaxis.set_tick_params(color="#94a3b8", labelcolor="#94a3b8")

    # Overlay streamfunction contours (psi1)
    psi_max = float(np.max(np.abs(psi_grid)))
    if psi_max > 1e-12:
        levels = np.linspace(-0.8 * psi_max, 0.8 * psi_max, 9)
        ax1.contour(R_plot, Z_plot, psi_grid, levels=levels, colors="#38bdf8", linewidths=0.9, alpha=0.85)

    ax1.scatter(
        [euler_wall["r_peak_final"]],
        [0.0],
        marker="*",
        s=150,
        color="#34d399",
        edgecolors="#0b0f17",
        zorder=8,
        label=f"Peak ({euler_wall['w_linf_final']:.1f} at r={euler_wall['r_peak_final']:.3f})",
    )
    ax1.set_title(f"1. Hou-Luo 3D Euler Wall Pinch (nu=0, t={euler_wall['t_end']:.3f})", fontweight="bold")
    ax1.set_xlabel("Radial coordinate r  (0 = Symmetry Axis, 1 = Cylinder Wall)")
    ax1.set_ylabel(r"Axial offset $z - z_{\mathrm{pinch}}$  (Hyperbolic stagnation)")
    ax1.set_xlim(0.55, 1.00)
    ax1.set_ylim(-0.65, 0.65)
    ax1.legend(loc="upper left", fontsize=8.0, framealpha=0.90, facecolor="#0f172a")

    # ------------------------------------------------------------------
    # Panel 2: Peak 3D Vorticity ||omega(t)||_inf across all 4 Regimes
    # ------------------------------------------------------------------
    ax2 = axes[0, 1]
    styles = {
        "wall_euler_nu0": ("#f43f5e", "-", "Wall Euler (nu = 0)"),
        "wall_ns_nu2e3": ("#f59e0b", "--", "Wall NS High-Re (nu = 2e-3)"),
        "wall_ns_nu6e2": ("#10b981", "-.", "Wall NS Viscous arrest (nu = 6e-2)"),
        "interior_euler_nu0": ("#38bdf8", ":", "Interior Euler Rings (r0 = 0.50, nu = 0)"),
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
            label=f"{lbl}  [x{res['amplification_factor']:.1f}]",
        )
    ax2.set_yscale("log")
    ax2.set_title(r"2. 3D Peak Vorticity $\|\omega(t)\|_\infty$: Wall vs. Interior & Viscosity", fontweight="bold")
    ax2.set_xlabel("Physical time t")
    ax2.set_ylabel(r"Peak 3D vorticity $\|\omega(t)\|_\infty$ (log scale)")
    ax2.grid(True, which="both", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.8, framealpha=0.90, facecolor="#0f172a")

    # ------------------------------------------------------------------
    # Panel 3: Extra 2 Dimensions — Pythagorean Twist P_dir/P & 1/||omega||_inf
    # ------------------------------------------------------------------
    ax3 = axes[1, 0]
    for res in results:
        col, ls, lbl = styles[res["name"]]
        h = res["history"]
        ax3.plot(h["t"], [100.0 * v for v in h["p_dir_frac"]], color=col, ls=ls, lw=2.2, label=lbl)

    ax3.set_title(r"3. Extra 2 Dimensions: Directional-Twist Fraction $P_{\mathrm{dir}} / P$ (%)", fontweight="bold")
    ax3.set_xlabel("Physical time t")
    ax3.set_ylabel(r"Directional twist share $P_{\mathrm{dir}}(t) / P(t)$ (%)")
    ax3.set_ylim(0.0, 102.0)
    ax3.grid(True, alpha=0.45)
    ax3.legend(loc="lower left", fontsize=7.8, framealpha=0.90, facecolor="#0f172a")

    # ------------------------------------------------------------------
    # Panel 4: Shrinking Core Length L_core(t) = sqrt(Omega / P) & Energy Check
    # ------------------------------------------------------------------
    ax4 = axes[1, 1]
    for res in results:
        col, ls, lbl = styles[res["name"]]
        h = res["history"]
        if res["nu"] == 0.0:
            tag = f" (|dE/E0|={res['energy_rel_change']:.1e})"
        else:
            tag = f" (E_fin/E0={res['energy_final']/res['energy_init']:.3f})"
        ax4.plot(h["t"], h["l_core"], color=col, ls=ls, lw=2.2, label=lbl + tag)

    ax4.set_title(r"4. Shrinking Vortex Core Scale $L_{\mathrm{core}}(t) = \sqrt{\Omega / P}$ & Energy Check", fontweight="bold")
    ax4.set_xlabel("Physical time t")
    ax4.set_ylabel(r"Characteristic core scale $L_{\mathrm{core}}(t)$")
    ax4.grid(True, alpha=0.45)
    ax4.legend(loc="lower left", fontsize=7.6, framealpha=0.90, facecolor="#0f172a")

    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.95])
    fig.savefig(PNG_PATH, dpi=180)
    shutil.copy2(PNG_PATH, ARTIFACT_PNG_PATH)
    plt.close(fig)


def main() -> None:
    print("[Exp4] Initializing Even-Chebyshev (M=64) x Periodic-Fourier (Nz=256) Cylindrical Operators...")
    ops = AxisymSpectralOps(M_rad=64, N_z=256)

    print("[Exp4] Running Node 1 Pre-Flight Exactness Gate...")
    preflight = run_preflight(ops)
    print(
        f"  PREFLIGHT quad_err={preflight['quadrature_err']:.2e}, "
        f"Delta5_BS_err={preflight['biot_savart_delta5_err']:.2e}, "
        f"div_u_err={preflight['div_u_err']:.2e}, div_w_err={preflight['div_omega_err']:.2e}"
    )

    configs = [
        ("wall_euler_nu0", "wall", 0.0),
        ("wall_ns_nu2e3", "wall", 2e-3),
        ("wall_ns_nu6e2", "wall", 6e-2),
        ("interior_euler_nu0", "interior", 0.0),
    ]
    results = []
    for name, init_type, nu_val in configs:
        print(f"[Exp4] Running 3D regime: {name} (init={init_type}, nu={nu_val})...")
        res = run_3d_regime(
            ops,
            name=name,
            init_type=init_type,
            nu=nu_val,
            amp=10.0,
            t_max=0.25,
            dt=2.0e-4,
            amp_ceiling=350.0,
        )
        results.append(res)
        print(
            f"  {name}: t={res['t_end']:.4f}, w_peak={res['w_linf_peak']:.2f} (x{res['amplification_factor']:.2f}), "
            f"Pdir/P={100*res['p_dir_frac_final']:.1f}%, Lcore={res['l_core_final']:.4f}, "
            f"|dE/E0|={res['energy_rel_change']:.2e}, reason={res['stop_reason']}"
        )

    print("[Exp4] Generating 4-panel visualization...")
    make_figure(ops, results)

    report = {
        "attestation": "probabilistic_structural",
        "grid": {"M_rad": ops.M, "n_r": ops.n_r, "Nz": ops.Nz},
        "preflight": preflight,
        "regimes": [
            {
                k: v
                for k, v in r.items()
                if k not in ("history", "final_w_mag_grid", "final_psi1_grid")
            }
            for r in results
        ],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    manifest = {
        "experiment": 4,
        "attestation": "probabilistic_structural",
        "sha256": {
            "experiment4_axisym_3d_euler_ns_lab.py": sha256_file(SCRIPT_PATH),
            "experiment4_axisym_3d_euler_ns.png": sha256_file(PNG_PATH),
            "experiment4_report.json": sha256_file(REPORT_PATH),
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[Exp4] SHA256:", {k: v[:12] for k, v in manifest["sha256"].items()})
    print("[Exp4] DONE cleanly.")


if __name__ == "__main__":
    main()
