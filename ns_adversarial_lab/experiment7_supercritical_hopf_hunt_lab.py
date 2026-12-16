"""
Experiment #7: Supercritical Collar Amplitude & nu_eff -> 0 Homotopy
Hopf-Crossing Hunt Lab.

Hunts for the exact threshold where Re(lambda_Hopf) (and max Re(lambda)) crosses 0
in 3D axisymmetric self-similar coordinates, separating:
  - Part A: Parameterized supercritical collar + squeezing swirl (even-U1)
    across C_col in [0, 40] and nu_eff in {0.05, 0.01, 0.002, 0.0005}, with
    exact 14-step bisection of C_hopf_crit and C_instab_crit + 18x18 refinement.
  - Part B: Self-consistent warm-started static-solver homotopy (odd-U1 Hou-Luo
    symmetry U1(rho, 0) = 0, where d_z(U1^2) > 0 near zeta = 0+ sustains inward
    suction d_z Psi1(0, 0) > 0), sweeping amplitude A in [1..12] and
    nu_eff in {0.05, 0.01, 0.002}.
  - Part C: Direct zooming-time tau Radau rollouts right below vs. right above
    the sigma_Hopf = 0 crossing at beta = 0.42, nu_eff = 0.002.

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero modifications to Lean
    or Experiments #1-#6.
  - Node 1 Pre-Flight verifies SelfSimilarOddU1Ops (-Delta_5, exact virial+flux
    identity on 20x20 < 1e-10, analytical Jacobian vs centered FD < 1e-7).
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from experiment6_self_similar_hopf_lab import (
    SelfSimilarAxisymOps,
    folded_cheb_ops,
    sha256_file,
)


LAB_DIR = Path(r"C:\Users\Vivian\Desktop\DreamLLM\bsa-r\ns_adversarial_lab")
ARTIFACT_DIR = Path(
    r"C:\Users\Vivian\.gemini\antigravity\brain\e8ead93c-8128-4b1a-ae70-fa039e6dbda0"
)
SCRIPT_PATH = LAB_DIR / "experiment7_supercritical_hopf_hunt_lab.py"
PNG_PATH = LAB_DIR / "experiment7_supercritical_hopf_hunt.png"
ARTIFACT_PNG_PATH = ARTIFACT_DIR / "experiment7_supercritical_hopf_hunt.png"
REPORT_PATH = LAB_DIR / "experiment7_report.json"
MANIFEST_PATH = LAB_DIR / "experiment7_manifest.json"


# ==============================================================================
# MODULE 1: Odd-U1 (Hou-Luo Parity) Self-Similar Axisymmetric Operators
# ==============================================================================
class SelfSimilarOddU1Ops:
    """
    2D Chebyshev discretization for Hou-Luo parity self-similar axisymmetric
    Euler/NS where BOTH U1(rho, zeta) and (Omega1, Psi1)(rho, zeta) are even in
    rho and ODD in zeta (vanishing identically at the symmetry plane zeta = 0).

    Because U1 ~ c * zeta near zeta = 0+, d_z(U1^2) > 0 generates positive Omega1
    and inward radial suction d_z Psi1(0, 0) > 0 self-consistently.
    """

    def __init__(
        self,
        Nr: int = 14,
        Nz: int = 14,
        Rmax: float = 4.0,
        Zmax: float = 4.0,
        bc_mode: str = "open_flux",
        beta: float = 0.42,
    ) -> None:
        assert bc_mode in ("closed_box", "open_flux")
        self.Nr = Nr
        self.Nz = Nz
        self.Rmax = float(Rmax)
        self.Zmax = float(Zmax)
        self.bc_mode = bc_mode
        self.beta = float(beta)

        r_ops = folded_cheb_ops(Nr, self.Rmax)
        z_ops = folded_cheb_ops(Nz, self.Zmax)

        self.rho = r_ops["coords"]
        self.zeta = z_ops["coords"]
        self.Dr = r_ops["D1_e"]
        self.Drr = r_ops["D2_e"]
        self.w_rho3 = r_ops["w_3"]

        self.Dz_o = z_ops["D1_o"]
        self.Dzz_o = z_ops["D2_o"]
        self.w_zeta = z_ops["w_1"]

        self.Lr = self.Drr.copy()
        self.Lr[:-1, :] += (3.0 / self.rho[:-1])[:, None] * self.Dr[:-1, :]
        self.Lr[-1, :] = 4.0 * self.Drr[-1, :]

        self.nr = Nr + 1
        self.nz = Nz + 1
        self.n_grid = self.nr * self.nz
        R2, Z2 = np.meshgrid(self.rho, self.zeta, indexing="ij")
        self.R2 = R2
        self.Z2 = Z2

        self.is_outer = np.zeros((self.nr, self.nz), dtype=bool)
        self.is_outer[0, :] = True
        self.is_outer[:, 0] = True
        self.is_z0 = np.zeros((self.nr, self.nz), dtype=bool)
        self.is_z0[:, -1] = True

        if bc_mode == "closed_box":
            self.u1_mask = (~self.is_outer) & (~self.is_z0)
            self.om1_mask = (~self.is_outer) & (~self.is_z0)
        else:
            self.u1_mask = ~self.is_z0
            self.om1_mask = ~self.is_z0

        self.u1_idx = np.flatnonzero(self.u1_mask.ravel())
        self.om1_idx = np.flatnonzero(self.om1_mask.ravel())
        self.n_u1 = len(self.u1_idx)
        self.n_om1 = len(self.om1_idx)
        self.n_dof = self.n_u1 + self.n_om1

        u1_is_bdy = self.is_outer.ravel()[self.u1_idx]
        om1_is_bdy = self.is_outer.ravel()[self.om1_idx]
        self.is_bdy_dof = np.concatenate([u1_is_bdy, om1_is_bdy])
        self.int_dof_idx = np.flatnonzero(~self.is_bdy_dof)
        self.bdy_dof_idx = np.flatnonzero(self.is_bdy_dof)

        self._build_linear_operators()

    def _build_linear_operators(self) -> None:
        nr, nz, ng = self.nr, self.nz, self.n_grid
        I_r = np.eye(nr, dtype=np.float64)
        I_z = np.eye(nz, dtype=np.float64)

        self.Op_Dr = np.kron(self.Dr, I_z)
        self.Op_Lr = np.kron(self.Lr, I_z)
        self.Op_Dz_o = np.kron(I_r, self.Dz_o)
        self.Op_Dzz_o = np.kron(I_r, self.Dzz_o)
        self.Delta5_o = self.Op_Lr + self.Op_Dzz_o

        odd_mask = (~self.is_z0).ravel()
        odd_idx = np.flatnonzero(odd_mask)
        n_odd = len(odd_idx)
        A_bs = -self.Delta5_o[np.ix_(odd_idx, odd_idx)].copy()

        odd_is_outer = self.is_outer.ravel()[odd_idx]
        rho_odd = self.R2.ravel()[odd_idx]
        zeta_odd = self.Z2.ravel()[odd_idx]

        Dr_odd_sub = self.Op_Dr[np.ix_(odd_idx, odd_idx)]
        Dz_odd_sub = self.Op_Dz_o[np.ix_(odd_idx, odd_idx)]
        for k in np.flatnonzero(odd_is_outer):
            if self.bc_mode == "closed_box":
                A_bs[k, :] = 0.0
                A_bs[k, k] = 1.0
            else:
                A_bs[k, :] = (
                    rho_odd[k] * Dr_odd_sub[k, :]
                    + zeta_odd[k] * Dz_odd_sub[k, :]
                )
                A_bs[k, k] += 4.0

        A_bs_inv = np.linalg.inv(A_bs)
        odd_map_from_om1 = np.zeros((n_odd, self.n_om1), dtype=np.float64)
        om1_pos_in_odd = np.searchsorted(odd_idx, self.om1_idx)
        for col, row_odd in enumerate(om1_pos_in_odd):
            if not odd_is_outer[row_odd]:
                odd_map_from_om1[row_odd, col] = 1.0

        self.G_psi = np.zeros((ng, self.n_om1), dtype=np.float64)
        self.G_psi[odd_idx, :] = A_bs_inv @ odd_map_from_om1

        self.E_u1 = np.zeros((ng, self.n_u1), dtype=np.float64)
        self.E_u1[self.u1_idx, np.arange(self.n_u1)] = 1.0
        self.E_om1 = np.zeros((ng, self.n_om1), dtype=np.float64)
        self.E_om1[self.om1_idx, np.arange(self.n_om1)] = 1.0

        self.G_dz_psi = self.Op_Dz_o @ self.G_psi
        self.G_dr_psi = self.Op_Dr @ self.G_psi
        rho_flat = self.R2.ravel()[:, None]
        self.G_ur = -rho_flat * self.G_dz_psi
        self.G_uz = 2.0 * self.G_psi + rho_flat * self.G_dr_psi

        # Both U1 and Omega1 use odd-zeta operators
        self.U_dr = self.Op_Dr @ self.E_u1
        self.U_dz = self.Op_Dz_o @ self.E_u1
        self.U_lap5 = self.Delta5_o @ self.E_u1

        self.O_dr = self.Op_Dr @ self.E_om1
        self.O_dz = self.Op_Dz_o @ self.E_om1
        self.O_lap5 = self.Delta5_o @ self.E_om1

        if self.bc_mode == "open_flux":
            rho_u = self.R2.ravel()[self.u1_idx]
            zeta_u = self.Z2.ravel()[self.u1_idx]
            self.B_u1_rows = (
                self.beta * (rho_u[:, None] * self.U_dr[self.u1_idx, :]
                             + zeta_u[:, None] * self.U_dz[self.u1_idx, :])
                + self.E_u1[self.u1_idx, :]
            )
            rho_o = self.R2.ravel()[self.om1_idx]
            zeta_o = self.Z2.ravel()[self.om1_idx]
            self.B_om1_rows = (
                self.beta * (rho_o[:, None] * self.O_dr[self.om1_idx, :]
                             + zeta_o[:, None] * self.O_dz[self.om1_idx, :])
                + (1.0 + self.beta) * self.E_om1[self.om1_idx, :]
            )
            J_B_full = np.zeros((len(self.bdy_dof_idx), self.n_dof), dtype=np.float64)
            u_bdy_local = np.flatnonzero(self.is_bdy_dof[: self.n_u1])
            o_bdy_local = np.flatnonzero(self.is_bdy_dof[self.n_u1 :])
            n_ub = len(u_bdy_local)
            J_B_full[:n_ub, : self.n_u1] = self.B_u1_rows[u_bdy_local, :]
            J_B_full[n_ub:, self.n_u1 :] = self.B_om1_rows[o_bdy_local, :]
            J_BB = J_B_full[:, self.bdy_dof_idx]
            J_BI = J_B_full[:, self.int_dof_idx]
            self.cond_J_BB = float(np.linalg.cond(J_BB))
            self.B_lift = -np.linalg.solve(J_BB, J_BI)
        else:
            self.cond_J_BB = 1.0
            self.B_lift = None

    def unpack(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return X[: self.n_u1], X[self.n_u1 :]

    def pack_from_grids(self, U1: np.ndarray, Om1: np.ndarray) -> np.ndarray:
        return np.concatenate([U1.ravel()[self.u1_idx], Om1.ravel()[self.om1_idx]])

    def lift_interior(self, X_int: np.ndarray) -> np.ndarray:
        if self.bc_mode == "closed_box":
            return X_int.copy()
        X_full = np.empty(self.n_dof, dtype=np.float64)
        X_full[self.int_dof_idx] = X_int
        X_full[self.bdy_dof_idx] = self.B_lift @ X_int
        return X_full

    def residual_and_jacobian(
        self, X: np.ndarray, nu_eff: float, need_jac: bool = True
    ) -> tuple[np.ndarray, np.ndarray | None]:
        u_dof, o_dof = self.unpack(X)
        u1 = self.E_u1 @ u_dof
        dr_u1 = self.U_dr @ u_dof
        dz_u1 = self.U_dz @ u_dof
        lap5_u1 = self.U_lap5 @ u_dof

        om1 = self.E_om1 @ o_dof
        dr_om1 = self.O_dr @ o_dof
        dz_om1 = self.O_dz @ o_dof
        lap5_om1 = self.O_lap5 @ o_dof

        dz_psi = self.G_dz_psi @ o_dof
        ur = self.G_ur @ o_dof
        uz = self.G_uz @ o_dof

        vr = self.beta * self.R2.ravel() + ur
        vz = self.beta * self.Z2.ravel() + uz

        R_u_full = (
            (1.0 - 2.0 * dz_psi) * u1
            + vr * dr_u1
            + vz * dz_u1
            - nu_eff * lap5_u1
        )
        R_o_full = (
            (1.0 + self.beta) * om1
            + vr * dr_om1
            + vz * dz_om1
            - 2.0 * u1 * dz_u1
            - nu_eff * lap5_om1
        )

        R_u = R_u_full[self.u1_idx].copy()
        R_o = R_o_full[self.om1_idx].copy()

        if self.bc_mode == "open_flux":
            u_bdy = self.is_bdy_dof[: self.n_u1]
            o_bdy = self.is_bdy_dof[self.n_u1 :]
            R_u[u_bdy] = self.B_u1_rows[u_bdy, :] @ u_dof
            R_o[o_bdy] = self.B_om1_rows[o_bdy, :] @ o_dof

        R = np.concatenate([R_u, R_o])
        if not need_jac:
            return R, None

        ui = self.u1_idx
        oi = self.om1_idx

        J_uu = (
            (1.0 - 2.0 * dz_psi[ui])[:, None] * self.E_u1[ui, :]
            + vr[ui, None] * self.U_dr[ui, :]
            + vz[ui, None] * self.U_dz[ui, :]
            - nu_eff * self.U_lap5[ui, :]
        )
        J_uo = (
            (-2.0 * u1[ui])[:, None] * self.G_dz_psi[ui, :]
            + dr_u1[ui, None] * self.G_ur[ui, :]
            + dz_u1[ui, None] * self.G_uz[ui, :]
        )
        J_ou = (
            (-2.0 * dz_u1[oi])[:, None] * self.E_u1[oi, :]
            + (-2.0 * u1[oi])[:, None] * self.U_dz[oi, :]
        )
        J_oo = (
            (1.0 + self.beta) * self.E_om1[oi, :]
            + vr[oi, None] * self.O_dr[oi, :]
            + vz[oi, None] * self.O_dz[oi, :]
            + dr_om1[oi, None] * self.G_ur[oi, :]
            + dz_om1[oi, None] * self.G_uz[oi, :]
            - nu_eff * self.O_lap5[oi, :]
        )

        if self.bc_mode == "open_flux":
            u_bdy = self.is_bdy_dof[: self.n_u1]
            o_bdy = self.is_bdy_dof[self.n_u1 :]
            J_uu[u_bdy, :] = self.B_u1_rows[u_bdy, :]
            J_uo[u_bdy, :] = 0.0
            J_ou[o_bdy, :] = 0.0
            J_oo[o_bdy, :] = self.B_om1_rows[o_bdy, :]

        J = np.block([[J_uu, J_uo], [J_ou, J_oo]])
        return R, J

    def dynamical_interior_jacobian(self, X: np.ndarray, nu_eff: float) -> np.ndarray:
        _, J = self.residual_and_jacobian(X, nu_eff, need_jac=True)
        if self.bc_mode == "closed_box":
            return -J
        ii = self.int_dof_idx
        bb = self.bdy_dof_idx
        return -(J[np.ix_(ii, ii)] + J[np.ix_(ii, bb)] @ self.B_lift)

    def integrate_domain(self, field: np.ndarray) -> float:
        return float(2.0 * np.einsum("i,j,ij->", self.w_rho3, self.w_zeta, field))

    def integrate_bdy_r(self, line_z: np.ndarray) -> float:
        return float(2.0 * np.dot(self.w_zeta, line_z))

    def integrate_bdy_z(self, line_r: np.ndarray) -> float:
        return float(2.0 * np.dot(self.w_rho3, line_r))

    def virial_budget(self, X: np.ndarray, nu_eff: float) -> dict:
        u_dof, o_dof = self.unpack(X)
        U1 = (self.E_u1 @ u_dof).reshape(self.nr, self.nz)
        Om1 = (self.E_om1 @ o_dof).reshape(self.nr, self.nz)
        Psi1 = (self.G_psi @ o_dof).reshape(self.nr, self.nz)

        Dr_U1 = (self.U_dr @ u_dof).reshape(self.nr, self.nz)
        Dz_U1 = (self.U_dz @ u_dof).reshape(self.nr, self.nz)
        Dr_Om1 = (self.O_dr @ o_dof).reshape(self.nr, self.nz)
        Dz_Om1 = (self.O_dz @ o_dof).reshape(self.nr, self.nz)
        Dr_Psi = (self.G_dr_psi @ o_dof).reshape(self.nr, self.nz)
        Dz_Psi = (self.G_dz_psi @ o_dof).reshape(self.nr, self.nz)
        Ur = (self.G_ur @ o_dof).reshape(self.nr, self.nz)
        Uz = (self.G_uz @ o_dof).reshape(self.nr, self.nz)

        e_swirl = self.integrate_domain(U1 ** 2)
        e_pol = self.integrate_domain(Dr_Psi ** 2 + Dz_Psi ** 2)
        d_swirl = self.integrate_domain(Dr_U1 ** 2 + Dz_U1 ** 2)
        d_pol = self.integrate_domain(Om1 ** 2)
        pi_swirl = self.integrate_domain(Dz_Psi * (U1 ** 2))

        R, Z = self.Rmax, self.Zmax
        phi_swirl_bdy = (
            self.integrate_bdy_r(0.5 * self.beta * (R ** 4) * (U1[0, :] ** 2))
            + self.integrate_bdy_z(0.5 * self.beta * Z * (U1[:, 0] ** 2))
            + self.integrate_bdy_r(0.5 * (R ** 3) * Ur[0, :] * (U1[0, :] ** 2))
            + self.integrate_bdy_z(0.5 * Uz[:, 0] * (U1[:, 0] ** 2))
            - nu_eff * self.integrate_bdy_r((R ** 3) * U1[0, :] * Dr_U1[0, :])
            - nu_eff * self.integrate_bdy_z(U1[:, 0] * Dz_U1[:, 0])
        )

        grad_psi_sq = Dr_Psi ** 2 + Dz_Psi ** 2
        bdy_psi_dn = (
            self.integrate_bdy_r((R ** 3) * Psi1[0, :] * Dr_Psi[0, :])
            + self.integrate_bdy_z(Psi1[:, 0] * Dz_Psi[:, 0])
        )
        phi_pol_bdy = (
            self.beta * (
                self.integrate_bdy_r((R ** 4) * Psi1[0, :] * Om1[0, :])
                + self.integrate_bdy_z(Z * Psi1[:, 0] * Om1[:, 0])
                + self.integrate_bdy_r(
                    (R ** 3) * (R * Dr_Psi[0, :] + self.zeta * Dz_Psi[0, :]) * Dr_Psi[0, :]
                    - 0.5 * (R ** 4) * grad_psi_sq[0, :]
                )
                + self.integrate_bdy_z(
                    (self.rho * Dr_Psi[:, 0] + Z * Dz_Psi[:, 0]) * Dz_Psi[:, 0]
                    - 0.5 * Z * grad_psi_sq[:, 0]
                )
            )
            - (1.0 - 4.0 * self.beta) * bdy_psi_dn
            + self.integrate_bdy_r((R ** 3) * Ur[0, :] * Psi1[0, :] * Om1[0, :])
            + self.integrate_bdy_z(Uz[:, 0] * Psi1[:, 0] * Om1[:, 0])
            - self.integrate_bdy_z(Psi1[:, 0] * (U1[:, 0] ** 2))
            - nu_eff * self.integrate_bdy_r((R ** 3) * (Psi1[0, :] * Dr_Om1[0, :] - Om1[0, :] * Dr_Psi[0, :]))
            - nu_eff * self.integrate_bdy_z(Psi1[:, 0] * Dz_Om1[:, 0] - Om1[:, 0] * Dz_Psi[:, 0])
        )

        R_full_u = (
            (1.0 - 2.0 * Dz_Psi) * U1
            + (self.beta * self.R2 + Ur) * Dr_U1
            + (self.beta * self.Z2 + Uz) * Dz_U1
            - nu_eff * (self.U_lap5 @ u_dof).reshape(self.nr, self.nz)
        )
        R_full_o = (
            (1.0 + self.beta) * Om1
            + (self.beta * self.R2 + Ur) * Dr_Om1
            + (self.beta * self.Z2 + Uz) * Dz_Om1
            - 2.0 * U1 * Dz_U1
            - nu_eff * (self.O_lap5 @ o_dof).reshape(self.nr, self.nz)
        )
        ip_u = self.integrate_domain(U1 * R_full_u)
        ip_o = self.integrate_domain(Psi1 * R_full_o)

        coeff = 1.0 - 2.5 * self.beta
        lhs_swirl = coeff * e_swirl + nu_eff * d_swirl - pi_swirl + phi_swirl_bdy
        lhs_pol = coeff * e_pol + nu_eff * d_pol + pi_swirl + phi_pol_bdy

        return {
            "e_swirl": e_swirl,
            "e_pol": e_pol,
            "e_total": e_swirl + e_pol,
            "d_swirl": d_swirl,
            "d_pol": d_pol,
            "pi_swirl": pi_swirl,
            "phi_total_bdy": phi_swirl_bdy + phi_pol_bdy,
            "virial_swirl_identity_err": abs(ip_u - lhs_swirl),
            "virial_pol_identity_err": abs(ip_o - lhs_pol),
            "u1_max": float(np.max(np.abs(U1))),
            "dz_u1_eye": float(Dz_U1[-1, -1]),
            "dz_psi1_eye": float(Dz_Psi[-1, -1]),
            "u1_wall_max": float(np.max(np.abs(U1[self.is_outer]))),
        }


# ==============================================================================
# MODULE 2: Node 1 Pre-Flight Gate for SelfSimilarOddU1Ops
# ==============================================================================
def run_preflight_odd() -> dict:
    ops_c = SelfSimilarOddU1Ops(Nr=14, Nz=14, Rmax=4.0, Zmax=4.0, bc_mode="closed_box", beta=0.42)
    ops_o = SelfSimilarOddU1Ops(Nr=14, Nz=14, Rmax=4.0, Zmax=4.0, bc_mode="open_flux", beta=0.42)
    R, Z = ops_c.Rmax, ops_c.Zmax
    rn, zn = ops_c.R2 / R, ops_c.Z2 / Z

    # 1. Biot-Savart closed & open
    psi_poly = ((1.0 - rn ** 2) ** 3) * zn * ((1.0 - zn ** 2) ** 3)
    om_poly = -(ops_c.Delta5_o @ psi_poly.ravel()).reshape(ops_c.nr, ops_c.nz)
    psi_rec = (ops_c.G_psi @ om_poly.ravel()[ops_c.om1_idx]).reshape(ops_c.nr, ops_c.nz)
    bs_closed_err = float(np.max(np.abs(psi_rec - psi_poly)))
    assert bs_closed_err < 1e-11, f"Odd closed BS failed: {bs_closed_err}"

    om_o = ops_o.Z2 * np.exp(-(ops_o.R2 ** 2 + ops_o.Z2 ** 2) / 1.5)
    psi_o = (ops_o.G_psi @ om_o.ravel()[ops_o.om1_idx]).reshape(ops_o.nr, ops_o.nz)
    lap_o = -(ops_o.Delta5_o @ psi_o.ravel()).reshape(ops_o.nr, ops_o.nz)
    int_2d = (~ops_o.is_outer) & (~ops_o.is_z0)
    bs_open_int_err = float(np.max(np.abs(lap_o[int_2d] - om_o[int_2d])))
    assert bs_open_int_err < 1e-11, f"Odd open BS failed: {bs_open_int_err}"

    # 2. Virial + boundary flux identity on 20x20 open_flux
    ops_o20 = SelfSimilarOddU1Ops(Nr=20, Nz=20, Rmax=4.0, Zmax=4.0, bc_mode="open_flux", beta=0.42)
    rn20, zn20 = ops_o20.R2 / R, ops_o20.Z2 / Z
    u1_o20 = zn20 * (1.2 + 0.3 * rn20 ** 2 - 0.1 * zn20 ** 2)
    om_o20 = zn20 * np.exp(-(ops_o20.R2 ** 2 + ops_o20.Z2 ** 2) / 1.5)
    X_o20 = ops_o20.pack_from_grids(u1_o20, om_o20)
    vb_o20 = ops_o20.virial_budget(X_o20, nu_eff=0.05)
    assert vb_o20["virial_swirl_identity_err"] < 1e-10, f"Odd open swirl virial err: {vb_o20['virial_swirl_identity_err']}"
    assert vb_o20["virial_pol_identity_err"] < 1e-10, f"Odd open pol virial err: {vb_o20['virial_pol_identity_err']}"

    # 3. Analytical Jacobian vs centered FD
    rng = np.random.default_rng(20261212)
    u_t = ops_o.Z2 * np.exp(-(ops_o.R2 ** 2 + ops_o.Z2 ** 2) / 1.2)
    o_t = 1.5 * ops_o.Z2 * np.exp(-(ops_o.R2 ** 2 + ops_o.Z2 ** 2) / 1.2)
    X_t = ops_o.pack_from_grids(u_t, o_t) + 0.02 * rng.standard_normal(ops_o.n_dof)
    _, J_an = ops_o.residual_and_jacobian(X_t, nu_eff=0.01, need_jac=True)
    eps = 1e-6
    J_fd = np.zeros_like(J_an)
    for k in range(ops_o.n_dof):
        dX = np.zeros(ops_o.n_dof, dtype=np.float64)
        dX[k] = eps
        Rp, _ = ops_o.residual_and_jacobian(X_t + dX, nu_eff=0.01, need_jac=False)
        Rm, _ = ops_o.residual_and_jacobian(X_t - dX, nu_eff=0.01, need_jac=False)
        J_fd[:, k] = (Rp - Rm) / (2.0 * eps)
    jac_rel_err = float(np.linalg.norm(J_an - J_fd) / np.linalg.norm(J_an))
    assert jac_rel_err < 1e-7, f"Odd Jacobian FD err: {jac_rel_err}"
    assert ops_o.cond_J_BB < 1e4, f"Odd cond_J_BB too high: {ops_o.cond_J_BB}"

    return {
        "bs_closed_err": bs_closed_err,
        "bs_open_int_err": bs_open_int_err,
        "virial_open20_swirl_err": vb_o20["virial_swirl_identity_err"],
        "virial_open20_pol_err": vb_o20["virial_pol_identity_err"],
        "jac_rel_err_open": jac_rel_err,
        "cond_J_BB_open": ops_o.cond_J_BB,
    }


# ==============================================================================
# MODULE 3: Fast Spectral Analyzer & Part A Collar Crossing Hunt
# ==============================================================================
def spectral_metrics(
    ops, X: np.ndarray, nu_eff: float, need_vecs: bool = False
) -> dict:
    """Compute spectrum of J_eff with oscillating Hopf threshold |Im| >= 0.02."""
    J_eff = ops.dynamical_interior_jacobian(X, nu_eff)
    if need_vecs:
        eigvals, eigvecs = np.linalg.eig(J_eff)
    else:
        eigvals = np.linalg.eigvals(J_eff)
        eigvecs = None

    re = eigvals.real
    im = eigvals.imag
    max_re = float(np.max(re))
    n_unstable = int(np.sum(re > 1e-4))

    real_mask = np.abs(im) < 1e-3
    max_pure_real = float(np.max(re[real_mask])) if np.any(real_mask) else float("-inf")

    hopf_mask = np.abs(im) >= 0.02
    if np.any(hopf_mask):
        idx = np.flatnonzero(hopf_mask)
        best = idx[int(np.argmax(re[idx]))]
        sigma_hopf = float(re[best])
        omega_hopf = float(abs(im[best]))
        n_unst_hopf = int(np.sum((re > 1e-4) & (im >= 0.02)))
        lambda_dss = float(math.exp(ops.beta * 2.0 * math.pi / omega_hopf))
        v_hopf = None
        if eigvecs is not None:
            vh = eigvecs[:, best].real
            nrm = float(np.linalg.norm(vh))
            v_hopf = vh / nrm if nrm > 1e-12 else vh
    else:
        sigma_hopf = float("-inf")
        omega_hopf = 0.0
        n_unst_hopf = 0
        lambda_dss = None
        v_hopf = np.zeros(J_eff.shape[0]) if need_vecs else None

    out = {
        "max_real_part": max_re,
        "max_pure_real_eig": max_pure_real,
        "n_unstable": n_unstable,
        "n_unstable_hopf_pairs": n_unst_hopf,
        "sigma_hopf": sigma_hopf,
        "omega_hopf": omega_hopf,
        "lambda_dss": lambda_dss,
    }
    if need_vecs:
        out["eigvals_re"] = re.tolist()
        out["eigvals_im"] = im.tolist()
        out["v_hopf"] = v_hopf
    return out


def build_bimodal_collar_state(
    ops: SelfSimilarAxisymOps, a_swirl: float, c_col: float
) -> np.ndarray:
    """Parameterized bimodal squeezing swirl + supercritical poloidal collar."""
    env = np.exp(-(ops.R2 ** 2 + ops.Z2 ** 2) / (0.95 ** 2))
    U1 = a_swirl * (0.4 + 1.8 * (ops.Z2 ** 2)) * env
    Om1 = c_col * ops.Z2 * env
    X_raw = ops.pack_from_grids(U1, Om1)
    return ops.lift_interior(X_raw[ops.int_dof_idx])


def bisect_crossing(
    eval_fn, c_lo: float, c_hi: float, n_iter: int = 14
) -> tuple[float, dict]:
    """Bisect a sign change f(c_lo) < 0 <= f(c_hi) to ~1e-3 collar accuracy."""
    for _ in range(n_iter):
        c_mid = 0.5 * (c_lo + c_hi)
        val, info = eval_fn(c_mid)
        if val >= 0.0:
            c_hi = c_mid
            best_info = info
        else:
            c_lo = c_mid
    _, best_info = eval_fn(c_hi)
    return float(c_hi), best_info


def run_part_a(
    a_swirl: float = 2.0, Nr: int = 14, Nz: int = 14
) -> dict:
    nu_list = [0.05, 0.01, 0.002, 0.0005]
    c_grid = np.linspace(0.0, 40.0, 21)
    betas = [0.42, 0.50]
    curves: dict[str, dict[str, list]] = {}
    crossings: dict[str, dict[str, dict]] = {}

    for beta in betas:
        b_key = str(beta)
        curves[b_key] = {}
        crossings[b_key] = {}
        ops = SelfSimilarAxisymOps(Nr=Nr, Nz=Nz, Rmax=4.0, Zmax=4.0, bc_mode="open_flux", beta=beta)

        for nu in nu_list:
            nu_key = str(nu)
            sig_list, om_list, max_re_list, eye_list, rel_res_list, n_hopf_list = [], [], [], [], [], []
            for c_val in c_grid:
                X = build_bimodal_collar_state(ops, a_swirl, float(c_val))
                sp = spectral_metrics(ops, X, nu, need_vecs=False)
                vb = ops.virial_budget(X, nu)
                R_pde, _ = ops.residual_and_jacobian(X, nu, need_jac=False)
                rel_res = float(np.linalg.norm(R_pde[ops.int_dof_idx]) / max(float(np.linalg.norm(X[ops.int_dof_idx])), 1e-12))

                sig_list.append(sp["sigma_hopf"])
                om_list.append(sp["omega_hopf"])
                max_re_list.append(sp["max_real_part"])
                eye_list.append(vb["dz_psi1_eye"])
                rel_res_list.append(rel_res)
                n_hopf_list.append(sp["n_unstable_hopf_pairs"])

            curves[b_key][nu_key] = {
                "c_grid": c_grid.tolist(),
                "sigma_hopf": sig_list,
                "omega_hopf": om_list,
                "max_real_part": max_re_list,
                "dz_psi1_eye": eye_list,
                "rel_int_residual": rel_res_list,
                "n_unstable_hopf": n_hopf_list,
            }

            # Locate exact Hopf (sigma_hopf = 0) and first instability (max_real_part = 0) crossings
            def eval_hopf(cv: float):
                Xc = build_bimodal_collar_state(ops, a_swirl, cv)
                spc = spectral_metrics(ops, Xc, nu, need_vecs=False)
                vbc = ops.virial_budget(Xc, nu)
                return spc["sigma_hopf"], {**spc, "dz_psi1_eye": vbc["dz_psi1_eye"]}

            def eval_instab(cv: float):
                Xc = build_bimodal_collar_state(ops, a_swirl, cv)
                spc = spectral_metrics(ops, Xc, nu, need_vecs=False)
                vbc = ops.virial_budget(Xc, nu)
                return spc["max_real_part"], {**spc, "dz_psi1_eye": vbc["dz_psi1_eye"]}

            hopf_cross = None
            for i in range(len(c_grid) - 1):
                if sig_list[i] < 0.0 <= sig_list[i + 1]:
                    c_star, info = bisect_crossing(eval_hopf, float(c_grid[i]), float(c_grid[i + 1]))
                    hopf_cross = {
                        "c_hopf_crit": c_star,
                        "dz_psi1_eye_crit": info["dz_psi1_eye"],
                        "omega_hopf_crit": info["omega_hopf"],
                        "lambda_dss_crit": info["lambda_dss"],
                        "sigma_at_crit": info["sigma_hopf"],
                    }
                    break

            instab_cross = None
            for i in range(len(c_grid) - 1):
                if max_re_list[i] < 0.0 <= max_re_list[i + 1]:
                    c_star, info = bisect_crossing(eval_instab, float(c_grid[i]), float(c_grid[i + 1]))
                    instab_cross = {
                        "c_instab_crit": c_star,
                        "dz_psi1_eye_crit": info["dz_psi1_eye"],
                        "max_re_at_crit": info["max_real_part"],
                        "sigma_hopf_at_crit": info["sigma_hopf"],
                        "omega_hopf_at_crit": info["omega_hopf"],
                    }
                    break

            crossings[b_key][nu_key] = {
                "hopf_crossing": hopf_cross,
                "first_instability_crossing": instab_cross,
            }

    # Also evaluate high-swirl check (a_swirl = 6.0) at beta = 0.42, nu = 0.002
    ops42 = SelfSimilarAxisymOps(Nr=Nr, Nz=Nz, Rmax=4.0, Zmax=4.0, bc_mode="open_flux", beta=0.42)
    high_swirl_scan = []
    for cv in [0.0, 10.0, 20.0, 30.0, 40.0]:
        X6 = build_bimodal_collar_state(ops42, 6.0, float(cv))
        sp6 = spectral_metrics(ops42, X6, 0.002, need_vecs=False)
        vb6 = ops42.virial_budget(X6, 0.002)
        high_swirl_scan.append(
            {
                "c_col": float(cv),
                "dz_psi1_eye": vb6["dz_psi1_eye"],
                "sigma_hopf": sp6["sigma_hopf"],
                "omega_hopf": sp6["omega_hopf"],
                "max_real_part": sp6["max_real_part"],
            }
        )

    # Grid-refinement check at beta=0.42, nu=0.002 (18x18 vs 14x14)
    ops18 = SelfSimilarAxisymOps(Nr=18, Nz=18, Rmax=4.0, Zmax=4.0, bc_mode="open_flux", beta=0.42)
    hopf_c14 = crossings["0.42"]["0.002"]["hopf_crossing"]
    refinement_a = None
    if hopf_c14 is not None:
        c14 = hopf_c14["c_hopf_crit"]

        def eval_hopf18(cv: float):
            X18 = build_bimodal_collar_state(ops18, a_swirl, cv)
            sp18 = spectral_metrics(ops18, X18, 0.002, need_vecs=False)
            vb18 = ops18.virial_budget(X18, 0.002)
            return sp18["sigma_hopf"], {**sp18, "dz_psi1_eye": vb18["dz_psi1_eye"]}

        c_lo18 = max(0.0, c14 - 4.0)
        c_hi18 = c14 + 4.0
        v_lo, _ = eval_hopf18(c_lo18)
        v_hi, info_hi = eval_hopf18(c_hi18)
        if v_lo < 0.0 <= v_hi:
            c18, info18 = bisect_crossing(eval_hopf18, c_lo18, c_hi18, n_iter=12)
        else:
            c18, info18 = None, info_hi

        # Also evaluate exact spectrum on 18x18 at c14
        _, info18_at_c14 = eval_hopf18(c14)
        refinement_a = {
            "c_hopf_crit_14x14": c14,
            "c_hopf_crit_18x18": c18,
            "omega_14x14": hopf_c14["omega_hopf_crit"],
            "omega_18x18": info18["omega_hopf"] if c18 is not None else info18_at_c14["omega_hopf"],
            "sigma_18x18_at_c14": info18_at_c14["sigma_hopf"],
            "dz_psi1_eye_14x14": hopf_c14["dz_psi1_eye_crit"],
            "dz_psi1_eye_18x18": info18["dz_psi1_eye"] if c18 is not None else info18_at_c14["dz_psi1_eye"],
        }

    return {
        "a_swirl": a_swirl,
        "nu_list": nu_list,
        "curves": curves,
        "crossings": crossings,
        "high_swirl_a6": high_swirl_scan,
        "grid_refinement_beta042_nu0002": refinement_a,
    }


# ==============================================================================
# MODULE 4: Part B Warm-Started Self-Consistent Odd-U1 Hou-Luo Homotopy
# ==============================================================================
def solve_odd_u1_step(
    ops: SelfSimilarOddU1Ops,
    X_init: np.ndarray,
    A_amp: float,
    nu_eff: float,
    j_pin: int,
    w_pin: float = 20.0,
    max_nfev: int = 60,
) -> tuple[np.ndarray, dict]:
    """Solve self-similar static residual in odd-U1 parity pinned at U1(0, zeta_pin) = A_amp."""
    pin_flat = (ops.nr - 1) * ops.nz + j_pin
    pin_u_idx = int(np.searchsorted(ops.u1_idx, pin_flat))
    assert ops.u1_idx[pin_u_idx] == pin_flat

    def fun(X: np.ndarray) -> np.ndarray:
        R, _ = ops.residual_and_jacobian(X, nu_eff, need_jac=False)
        return np.append(R, w_pin * (X[pin_u_idx] - A_amp))

    def jac(X: np.ndarray) -> np.ndarray:
        _, J = ops.residual_and_jacobian(X, nu_eff, need_jac=True)
        pin_row = np.zeros((1, ops.n_dof), dtype=np.float64)
        pin_row[0, pin_u_idx] = w_pin
        return np.vstack([J, pin_row])

    res = least_squares(
        fun, X_init, jac=jac, method="trf", ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=max_nfev
    )
    X_sol = res.x
    R_pde, _ = ops.residual_and_jacobian(X_sol, nu_eff, need_jac=False)
    rel_int = float(
        np.linalg.norm(R_pde[ops.int_dof_idx]) / max(float(np.linalg.norm(X_sol[ops.int_dof_idx])), 1e-12)
    )
    vb = ops.virial_budget(X_sol, nu_eff)
    sp = spectral_metrics(ops, X_sol, nu_eff, need_vecs=False)
    info = {
        "A_amp": float(A_amp),
        "nu_eff": float(nu_eff),
        "beta": ops.beta,
        "Nr": ops.Nr,
        "Nz": ops.Nz,
        "rel_int_residual": rel_int,
        "u1_pin_val": float(X_sol[pin_u_idx]),
        "nfev": int(res.nfev),
        "status": int(res.status),
        "virial": {k: float(v) for k, v in vb.items()},
        "spectrum": sp,
    }
    return X_sol, info


def run_part_b() -> tuple[dict, tuple[SelfSimilarOddU1Ops, np.ndarray, float] | None]:
    amps = [1.0, 2.5, 4.0, 6.0, 9.0, 12.0]
    nu_list = [0.05, 0.01, 0.002]
    betas = [0.42, 0.50]

    homotopy_results: dict[str, dict[str, list[dict]]] = {}
    best_super_state = None
    best_super_score = float("-inf")

    for beta in betas:
        b_key = str(beta)
        homotopy_results[b_key] = {}
        ops = SelfSimilarOddU1Ops(Nr=12, Nz=12, Rmax=4.0, Zmax=4.0, bc_mode="open_flux", beta=beta)
        j_pin = int(np.argmin(np.abs(ops.zeta - 0.70)))
        zeta_pin = float(ops.zeta[j_pin])

        for nu in nu_list:
            nu_key = str(nu)
            chain = []
            X_prev = None
            A_prev = None

            for A in amps:
                if X_prev is None:
                    env = np.exp(-(ops.R2 ** 2 + ops.Z2 ** 2) / (0.95 ** 2))
                    U1_0 = A * (ops.Z2 / zeta_pin) * env / float(math.exp(-(zeta_pin ** 2) / (0.95 ** 2)))
                    Om1_0 = (0.8 * (A ** 2)) * ops.Z2 * env
                    X_seed = ops.lift_interior(ops.pack_from_grids(U1_0, Om1_0)[ops.int_dof_idx])
                else:
                    scale = A / A_prev
                    u_prev, o_prev = ops.unpack(X_prev)
                    X_seed = np.concatenate([u_prev * scale, o_prev * (scale ** 1.3)])

                X_sol, info = solve_odd_u1_step(ops, X_seed, A, nu, j_pin, w_pin=20.0, max_nfev=60)
                X_prev = X_sol
                A_prev = A
                chain.append(info)

                if beta == 0.42 and nu == 0.002:
                    score = info["spectrum"]["sigma_hopf"]
                    if score > best_super_score:
                        best_super_score = score
                        best_super_state = (ops, X_sol, A)

            homotopy_results[b_key][nu_key] = chain

    # Refinement cross-check at beta=0.42, nu=0.002 on 14x14 and 18x18 for peak amplitude A=12.0
    refinement_b = {}
    for N_ref in [14, 18]:
        ops_r = SelfSimilarOddU1Ops(Nr=N_ref, Nz=N_ref, Rmax=4.0, Zmax=4.0, bc_mode="open_flux", beta=0.42)
        j_pin_r = int(np.argmin(np.abs(ops_r.zeta - 0.70)))
        zeta_pin_r = float(ops_r.zeta[j_pin_r])
        env_r = np.exp(-(ops_r.R2 ** 2 + ops_r.Z2 ** 2) / (0.95 ** 2))
        U1_r = 12.0 * (ops_r.Z2 / zeta_pin_r) * env_r / float(math.exp(-(zeta_pin_r ** 2) / (0.95 ** 2)))
        Om1_r = (0.8 * (12.0 ** 2)) * ops_r.Z2 * env_r
        X_seed_r = ops_r.lift_interior(ops_r.pack_from_grids(U1_r, Om1_r)[ops_r.int_dof_idx])
        X_sol_r, info_r = solve_odd_u1_step(ops_r, X_seed_r, 12.0, 0.002, j_pin_r, w_pin=20.0, max_nfev=50)
        refinement_b[f"{N_ref}x{N_ref}"] = info_r
        if N_ref == 14:
            best_14_state = (ops_r, X_sol_r, 12.0)

    return {
        "amps": amps,
        "nu_list": nu_list,
        "homotopy_chains": homotopy_results,
        "refinement_beta042_nu0002_A12": refinement_b,
    }, best_14_state


# ==============================================================================
# MODULE 5: Part C Zooming-Time (tau) Radau Rollouts Across the Crossing
# ==============================================================================
def run_radau_rollout(
    ops,
    X_base: np.ndarray,
    v_pert: np.ndarray,
    nu_eff: float,
    tau_max: float = 6.0,
    perturb_amp: float = 0.02,
    amp_metric: str = "u1_eye",
) -> dict:
    X_int0 = X_base[ops.int_dof_idx].copy()
    if float(np.linalg.norm(v_pert)) > 1e-12:
        X_int0 = X_int0 + perturb_amp * float(np.linalg.norm(X_int0)) * v_pert

    def rhs(tau: float, x_i: np.ndarray) -> np.ndarray:
        x_full = ops.lift_interior(x_i)
        R_full, _ = ops.residual_and_jacobian(x_full, nu_eff, need_jac=False)
        return -R_full[ops.int_dof_idx]

    def jac(tau: float, x_i: np.ndarray) -> np.ndarray:
        x_full = ops.lift_interior(x_i)
        return ops.dynamical_interior_jacobian(x_full, nu_eff)

    def event_blowup(tau: float, x_i: np.ndarray) -> float:
        return 80.0 - float(np.max(np.abs(x_i)))

    event_blowup.terminal = True
    event_blowup.direction = -1

    def event_collapse(tau: float, x_i: np.ndarray) -> float:
        return float(np.linalg.norm(x_i)) - 1e-3

    event_collapse.terminal = True
    event_collapse.direction = -1

    tau_eval = np.linspace(0.0, tau_max, 97)
    sol = solve_ivp(
        rhs,
        (0.0, tau_max),
        X_int0,
        method="Radau",
        t_eval=tau_eval,
        jac=jac,
        rtol=1e-5,
        atol=1e-7,
        events=[event_blowup, event_collapse],
    )

    tau_list = sol.t.tolist()
    amp_hist, dz_psi_hist, pi_hist, e_hist = [], [], [], []
    for col in range(sol.y.shape[1]):
        x_full = ops.lift_interior(sol.y[:, col])
        vb = ops.virial_budget(x_full, nu_eff)
        amp_val = vb["u1_eye"] if amp_metric == "u1_eye" else vb["u1_max"]
        amp_hist.append(float(amp_val))
        dz_psi_hist.append(float(vb["dz_psi1_eye"]))
        pi_hist.append(float(vb["pi_swirl"]))
        e_hist.append(float(vb["e_total"]))

    def count_turns(arr_list: list[float]) -> int:
        arr = np.array(arr_list)
        if len(arr) < 3:
            return 0
        da = np.diff(arr)
        return int(np.sum((da[:-1] * da[1:]) < 0.0))

    return {
        "tau": tau_list,
        "u1_amp": amp_hist,
        "dz_psi1_eye": dz_psi_hist,
        "pi_swirl": pi_hist,
        "e_total": e_hist,
        "turning_points_u1": count_turns(amp_hist),
        "turning_points_eye": count_turns(dz_psi_hist),
        "final_tau": float(tau_list[-1]),
        "radau_nfev": int(sol.nfev),
        "radau_status": int(sol.status),
    }


# ==============================================================================
# MODULE 6: 4-Panel Dark Publication Figure
# ==============================================================================
def render_figure(report: dict) -> None:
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
    part_a = report["part_a"]
    part_b = report["part_b"]
    part_c = report["part_c"]

    # Panel 1: Part A Hopf Crossing sigma_Hopf vs C_col across nu_eff at beta = 0.42
    ax1 = axes[0, 0]
    nu_styles = [
        ("0.05", "nu_eff = 0.05", "#f0883e", "o--"),
        ("0.01", "nu_eff = 0.01", "#58a6ff", "s-."),
        ("0.002", "nu_eff = 0.002", "#3fb950", "^-"),
        ("0.0005", "nu_eff = 0.0005", "#d2a8ff", "D-"),
    ]
    for nu_k, lbl, col, fmt in nu_styles:
        cur = part_a["curves"]["0.42"][nu_k]
        ax1.plot(cur["c_grid"], cur["sigma_hopf"], fmt, color=col, lw=2.1, ms=5.0, label=f"{lbl}: sigma_Hopf")
        hc = part_a["crossings"]["0.42"][nu_k]["hopf_crossing"]
        if hc is not None:
            ax1.scatter([hc["c_hopf_crit"]], [0.0], s=85, color=col, edgecolor="#ffffff", zorder=6)
    ax1.axhline(0.0, color="#ff7b72", ls="--", lw=1.5, label="Hopf Crossing Threshold sigma_Hopf = 0")
    ax1.set_title("Panel 1: Part A Collar Hopf Crossing sigma_Hopf vs C_col (beta=0.42)", fontsize=11.8, fontweight="bold")
    ax1.set_xlabel("Poloidal Collar Amplitude C_col")
    ax1.set_ylabel("Leading Complex Eigenvalue Growth Rate sigma_Hopf")
    ax1.grid(True, alpha=0.5)
    ax1.legend(fontsize=8.2, loc="best")

    # Panel 2: Part B Odd-U1 Homotopy sigma_Hopf & d_z Psi1(0,0) vs Amplitude A (beta=0.42)
    ax2 = axes[0, 1]
    ax2_r = ax2.twinx()
    b_styles = [
        ("0.05", "nu=0.05", "#f0883e", "--"),
        ("0.01", "nu=0.01", "#58a6ff", "-."),
        ("0.002", "nu=0.002", "#3fb950", "-"),
    ]
    for nu_k, lbl, col, ls in b_styles:
        ch = part_b["homotopy_chains"]["0.42"][nu_k]
        xs = [it["A_amp"] for it in ch]
        sigs = [it["spectrum"]["sigma_hopf"] for it in ch]
        eyes = [it["virial"]["dz_psi1_eye"] for it in ch]
        ax2.plot(xs, sigs, marker="o", ls=ls, color=col, lw=2.1, label=f"{lbl}: sigma_Hopf")
        ax2_r.plot(xs, eyes, marker="^", ls=":", color=col, alpha=0.75, lw=1.7, label=f"{lbl}: d_z Psi1(0,0)")
    ax2.axhline(0.0, color="#ff7b72", ls="--", lw=1.3)
    ax2_r.axhline(0.5, color="#d29922", ls=":", lw=1.3, label="Step 38 Eye Floor (0.50)")
    ax2.set_title("Panel 2: Part B Self-Consistent Odd-U1 Homotopy (beta=0.42)", fontsize=11.8, fontweight="bold")
    ax2.set_xlabel("Pinned Odd-U1 Swirl Amplitude A")
    ax2.set_ylabel("Leading Hopf Growth Rate sigma_Hopf")
    ax2_r.set_ylabel("Eye Radial Suction d_z Psi1(0, 0)")
    ax2.grid(True, alpha=0.5)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper left")

    # Panel 3: Spectrum Crossing in Complex Plane (beta=0.42, nu=0.002)
    ax3 = axes[1, 0]
    sp_sub = part_c["subcritical"]["spectrum"]
    sp_sup = part_c["supercritical"]["spectrum"]
    sp_odd = part_c["odd_u1_homotopy"]["spectrum"]
    ax3.scatter(sp_sub["eigvals_re"], sp_sub["eigvals_im"], s=20, color="#58a6ff", alpha=0.75, label="Subcritical (0.75 C*)")
    ax3.scatter(sp_sup["eigvals_re"], sp_sup["eigvals_im"], s=26, marker="^", color="#3fb950", alpha=0.85, label="Supercritical (1.25 C*)")
    ax3.scatter(sp_odd["eigvals_re"], sp_odd["eigvals_im"], s=22, marker="D", color="#d2a8ff", alpha=0.75, label="Odd-U1 Hou-Luo (A=12)")
    ax3.axvline(0.0, color="#ff7b72", ls="--", lw=1.5, label="Instability Crossing Re(lambda)=0")
    ax3.set_xlim(-5.5, max(2.0, sp_sup["max_real_part"] + 0.6, sp_odd["max_real_part"] + 0.6))
    ax3.set_title("Panel 3: Complex Eigenvalue Spectrum Crossing Re(lambda) > 0 (beta=0.42, nu=0.002)", fontsize=11.3, fontweight="bold")
    ax3.set_xlabel("Growth Rate Re(lambda)")
    ax3.set_ylabel("Frequency Im(lambda)")
    ax3.grid(True, alpha=0.5)
    ax3.legend(fontsize=8.0, loc="upper left")

    # Panel 4: Supercritical Zooming-Time tau Rollout (d_z Psi1(0,0,tau) & U1 amp)
    ax4 = axes[1, 1]
    r_sub = part_c["subcritical"]["rollout"]
    r_sup = part_c["supercritical"]["rollout"]
    r_odd = part_c["odd_u1_homotopy"]["rollout"]
    ax4.plot(r_sub["tau"], r_sub["dz_psi1_eye"], "--", color="#58a6ff", lw=2.1, label=f"Subcritical (0.75 C*): turns={r_sub['turning_points_eye']}")
    ax4.plot(r_sup["tau"], r_sup["dz_psi1_eye"], "-", color="#3fb950", lw=2.3, label=f"Supercritical (1.25 C*): turns={r_sup['turning_points_eye']}")
    ax4.plot(r_odd["tau"], r_odd["dz_psi1_eye"], "-.", color="#d2a8ff", lw=2.2, label=f"Odd-U1 Hou-Luo (A=12): turns={r_odd['turning_points_eye']}")
    ax4.axhline(0.5, color="#ff7b72", ls=":", lw=1.3, label="Step 38 Eye Suction Floor (0.50)")
    ax4.set_title("Panel 4: Zooming-Time tau Rollout Across Hopf Crossing (beta=0.42, nu=0.002)", fontsize=11.5, fontweight="bold")
    ax4.set_xlabel("Zooming Time tau = -ln(T - t)")
    ax4.set_ylabel("Eye Radial Suction d_z Psi1(0, 0, tau)")
    ax4.grid(True, alpha=0.5)
    ax4.legend(fontsize=8.1, loc="best")

    fig.suptitle(
        "Experiment #7: Supercritical Collar Amplitude & nu_eff -> 0 Homotopy Hopf-Crossing Hunt",
        fontsize=14.5,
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
    print("[Experiment #7] Running Node 1 Pre-Flight Exactness Gates (Odd-U1 Ops)...")
    preflight_odd = run_preflight_odd()
    print("  Odd-U1 Pre-Flight PASSED:", json.dumps(preflight_odd, indent=2))

    print("[Experiment #7] Running Part A: Collar Amplitude x nu_eff -> 0 Phase Map & Bisections...")
    part_a = run_part_a(a_swirl=2.0, Nr=14, Nz=14)
    for b_k in ["0.42", "0.5"]:
        print(f"  Part A Crossings beta={b_k}:", json.dumps(part_a["crossings"][b_k]))
    print("  Part A 18x18 Refinement:", json.dumps(part_a["grid_refinement_beta042_nu0002"]))

    print("[Experiment #7] Running Part B: Warm-Started Odd-U1 Hou-Luo Homotopy...")
    part_b, best_14_state = run_part_b()
    for it in part_b["homotopy_chains"]["0.42"]["0.002"]:
        print(
            f"  Odd-U1 (beta=0.42, nu=0.002, A={it['A_amp']:.1f}): "
            f"rel_res={it['rel_int_residual']:.3e}, eye_dzPsi={it['virial']['dz_psi1_eye']:+.3f}, "
            f"Pi={it['virial']['pi_swirl']:+.3e}, max_re={it['spectrum']['max_real_part']:+.3f}, "
            f"hopf=({it['spectrum']['sigma_hopf']:+.3f}, {it['spectrum']['omega_hopf']:.3f}i)"
        )

    print("[Experiment #7] Running Part C: Zooming-Time tau Radau Rollouts Across Crossing...")
    ops_a = SelfSimilarAxisymOps(Nr=14, Nz=14, Rmax=4.0, Zmax=4.0, bc_mode="open_flux", beta=0.42)
    hc42 = part_a["crossings"]["0.42"]["0.002"]["hopf_crossing"]
    c_star = hc42["c_hopf_crit"] if hc42 is not None else 20.0

    X_sub = build_bimodal_collar_state(ops_a, 2.0, 0.75 * c_star)
    sp_sub = spectral_metrics(ops_a, X_sub, 0.002, need_vecs=True)
    roll_sub = run_radau_rollout(ops_a, X_sub, sp_sub["v_hopf"], 0.002, tau_max=6.0, amp_metric="u1_eye")

    X_sup = build_bimodal_collar_state(ops_a, 2.0, 1.25 * c_star)
    sp_sup = spectral_metrics(ops_a, X_sup, 0.002, need_vecs=True)
    roll_sup = run_radau_rollout(ops_a, X_sup, sp_sup["v_hopf"], 0.002, tau_max=6.0, amp_metric="u1_eye")

    ops_odd, X_odd, A_odd = best_14_state
    sp_odd = spectral_metrics(ops_odd, X_odd, 0.002, need_vecs=True)
    roll_odd = run_radau_rollout(ops_odd, X_odd, sp_odd["v_hopf"], 0.002, tau_max=6.0, amp_metric="u1_max")

    part_c = {
        "c_hopf_crit_used": c_star,
        "subcritical": {
            "c_col": 0.75 * c_star,
            "spectrum": {k: v for k, v in sp_sub.items() if k != "v_hopf"},
            "rollout": roll_sub,
        },
        "supercritical": {
            "c_col": 1.25 * c_star,
            "spectrum": {k: v for k, v in sp_sup.items() if k != "v_hopf"},
            "rollout": roll_sup,
        },
        "odd_u1_homotopy": {
            "A_amp": A_odd,
            "spectrum": {k: v for k, v in sp_odd.items() if k != "v_hopf"},
            "rollout": roll_odd,
        },
    }
    print(
        f"  Part C Rollouts: sub final_tau={roll_sub['final_tau']:.2f} turns_eye={roll_sub['turning_points_eye']} | "
        f"sup final_tau={roll_sup['final_tau']:.2f} turns_eye={roll_sup['turning_points_eye']} | "
        f"odd final_tau={roll_odd['final_tau']:.2f} turns_eye={roll_odd['turning_points_eye']}"
    )

    elapsed_sec = round(time.time() - t0, 2)
    report = {
        "experiment": "Experiment #7: Supercritical Collar Amplitude & nu_eff -> 0 Homotopy Hopf-Crossing Hunt",
        "elapsed_sec": elapsed_sec,
        "preflight_odd_u1": preflight_odd,
        "part_a": part_a,
        "part_b": part_b,
        "part_c": part_c,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    render_figure(report)

    manifest = {
        "script": {"path": str(SCRIPT_PATH), "sha256": sha256_file(SCRIPT_PATH)},
        "report_json": {"path": str(REPORT_PATH), "sha256": sha256_file(REPORT_PATH)},
        "png_lab": {"path": str(PNG_PATH), "sha256": sha256_file(PNG_PATH)},
        "png_artifact": {"path": str(ARTIFACT_PNG_PATH), "sha256": sha256_file(ARTIFACT_PNG_PATH)},
        "elapsed_sec": elapsed_sec,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Experiment #7] Complete in {elapsed_sec}s.")
    print("  Manifest:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
