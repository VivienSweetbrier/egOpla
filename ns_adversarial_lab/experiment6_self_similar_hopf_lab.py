"""
Experiment #6: 3D Axisymmetric Self-Similar Tornado Static Residual,
Far-Field Flux & Hopf Oscillating-Hole Lab.

Tests Step 38's exact Liouville obstructions numerically and probes whether
static self-similar solvers hit Step 38's finite-energy wall or punch an
oscillating Hopf (discretely self-similar, DSS) hole at beta = 0.42.

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero modifications to Lean
    or Experiments #1-#5.
  - Node 1 Pre-Flight verifies:
      (1) Spectral quadrature moments (rho^3 and zeta) < 1e-12
      (2) -Delta_5 Psi_1 = Omega_1 in both closed_box & open_flux < 1e-11
      (3) Exact Step 38 swirl + poloidal virial + boundary-flux identity < 1e-10
      (4) Analytical Jacobian vs centered finite differences < 1e-7
      (5) Step 37/38 axis directional-twist identity at rho = 0 < 1e-12
  - Emits experiment6_self_similar_hopf.png (copied to artifact dir),
    experiment6_report.json, and experiment6_manifest.json.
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


LAB_DIR = Path(r"C:\Users\Vivian\Desktop\DreamLLM\bsa-r\ns_adversarial_lab")
ARTIFACT_DIR = Path(
    r"C:\Users\Vivian\.gemini\antigravity\brain\e8ead93c-8128-4b1a-ae70-fa039e6dbda0"
)
SCRIPT_PATH = LAB_DIR / "experiment6_self_similar_hopf_lab.py"
PNG_PATH = LAB_DIR / "experiment6_self_similar_hopf.png"
ARTIFACT_PNG_PATH = ARTIFACT_DIR / "experiment6_self_similar_hopf.png"
REPORT_PATH = LAB_DIR / "experiment6_report.json"
MANIFEST_PATH = LAB_DIR / "experiment6_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# MODULE 1: 2D Chebyshev Axisymmetric Self-Similar Operators & Analytical Jac
# ==============================================================================
def cheb_full_matrix(n_cheb: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standard Chebyshev-Gauss-Lobatto nodes x, D1, and D2 on [-1, 1]."""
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
    return x, D1, D2


def folded_cheb_ops(n_half: int, scale: float) -> dict[str, np.ndarray]:
    """
    Fold [-1, 1] Chebyshev operators of size 2*n_half onto [0, scale]
    for both even and odd parity around the origin (index -1).
    Node 0 is outer wall (`scale`); node n_half is origin (`0.0`).
    """
    n_full = 2 * n_half
    x_full, D1, D2 = cheb_full_matrix(n_full)
    coords = scale * x_full[: n_half + 1].copy()
    coords[0] = scale
    coords[-1] = 0.0

    D1_e = D1[: n_half + 1, : n_half + 1].copy()
    D1_e[:, :n_half] += D1[: n_half + 1, n_full:n_half:-1]
    D1_e[-1, :] = 0.0

    D1_o = D1[: n_half + 1, : n_half + 1].copy()
    D1_o[:, :n_half] -= D1[: n_half + 1, n_full:n_half:-1]

    D2_e = D2[: n_half + 1, : n_half + 1].copy()
    D2_e[:, :n_half] += D2[: n_half + 1, n_full:n_half:-1]

    D2_o = D2[: n_half + 1, : n_half + 1].copy()
    D2_o[:, :n_half] -= D2[: n_half + 1, n_full:n_half:-1]
    D2_o[-1, :] = 0.0

    # Exact even-DCT quadrature weights for int_0^scale f(x) dx and int_0^scale x^3 f(x) dx
    j_idx = np.arange(n_half + 1, dtype=np.float64)
    k_idx = np.arange(n_half + 1, dtype=np.float64)
    T_even = np.cos(math.pi * np.outer(j_idx, k_idx) / n_half)  # T_{2k}(x_j / scale)

    mom_1 = np.zeros(n_half + 1, dtype=np.float64)
    mom_3 = np.zeros(n_half + 1, dtype=np.float64)
    for kv in range(n_half + 1):
        m = 2 * kv
        mom_1[kv] = 1.0 if m == 0 else -1.0 / (m * m - 1.0)
        # int_0^1 x^3 cos(m arccos x) dx via exact half-domain moments:
        # int_0^1 x^3 T_m(x) dx (m even) = 1/4 for m=0, 1/8 for m=2, and
        # in general 0.5 * int_{-1}^1 x^3 T_m(x) dx? Wait: x^3 is ODD, so int_{-1}^1 x^3 T_{2k} = 0!
        # Instead evaluate int_0^1 x^3 T_{2k}(x) dx = 0.5 * sum exact polynomial integration:
        # Express T_m(x) = cos(m theta), x = cos(theta), dx = -sin(theta) dtheta ->
        # int_0^{pi/2} cos^3(t) sin(t) cos(m t) dt = 1/8 * int_0^{pi/2} (sin(2t) + 0.5 sin(4t)) cos(m t) dt
        # Wait: cos^3(t) sin(t) = (3 cos t + cos 3t)/4 * sin t = (3 sin 2t + (sin 4t - sin 2t))/8 = (2 sin 2t + sin 4t)/8.
        # On [0, pi/2], for even m = 2k:
        # int_0^{pi/2} sin(2t) cos(2kt) dt = 0.5 * [ -cos((2+2k)t)/(2+2k) - cos((2-2k)t)/(2-2k) ]_0^{pi/2}
        if m == 0:
            mom_3[kv] = 0.25
        elif m == 2:
            # int_0^{pi/2} (2 sin 2t + sin 4t)/8 * cos(2t) dt
            # sin(2t)cos(2t) = 0.5 sin(4t) -> int 0; sin(4t)cos(2t) = 0.5(sin 6t + sin 2t) -> 0.5*(2/6 + 2/2) = 2/3
            # So (2*0 + 2/3)/8? Wait: int_0^{pi/2} sin(2t)cos(2t) dt = [ -cos(4t)/8 ]_0^{pi/2} = 0!
            # int_0^{pi/2} sin(4t)cos(2t) dt = 0.5 * int (sin 6t + sin 2t) = 0.5 * (1/3 + 1) = 2/3 -> /8 = 1/12.
            # Check directly: int_0^1 x^3 (2x^2 - 1) dx = 2/6 - 1/4 = 1/12! Exact!
            mom_3[kv] = 1.0 / 12.0
        elif m == 4:
            # int_0^1 x^3 (8x^4 - 8x^2 + 1) dx = 8/8 - 8/6 + 1/4 = 1 - 4/3 + 1/4 = -1/12.
            # Verify formula: int_0^{pi/2} 2 sin(2t)cos(4t) dt = int (sin 6t - sin 2t) = 1/3 - 1 = -2/3 -> -2/3 / 8 = -1/12!
            mom_3[kv] = -1.0 / 12.0
        else:
            # m >= 6 even: (1/16) * [ int_0^{pi/2} 2*(sin((2+m)t) + sin((2-m)t)) + (sin((4+m)t) + sin((4-m)t)) ]
            # int_0^{pi/2} sin(p t) dt = (1 - (-1)^{p/2}) / p for even p
            term2 = (1.0 - ((-1.0) ** ((2 + m) // 2))) / (2 + m) + (
                1.0 - ((-1.0) ** ((2 - m) // 2))
            ) / (2 - m)
            term4 = (1.0 - ((-1.0) ** ((4 + m) // 2))) / (4 + m) + (
                1.0 - ((-1.0) ** ((4 - m) // 2))
            ) / (4 - m)
            mom_3[kv] = (2.0 * term2 + term4) / 16.0

    w_1 = scale * np.linalg.solve(T_even.T, mom_1)
    w_3 = (scale ** 4) * np.linalg.solve(T_even.T, mom_3)

    return {
        "coords": coords,
        "D1_e": D1_e / scale,
        "D1_o": D1_o / scale,
        "D2_e": D2_e / (scale ** 2),
        "D2_o": D2_o / (scale ** 2),
        "w_1": w_1,
        "w_3": w_3,
    }


class SelfSimilarAxisymOps:
    """
    2D Chebyshev discretization for static & dynamic self-similar 3D axisymmetric
    Euler/Navier-Stokes on (rho, zeta) in [0, Rmax] x [0, Zmax].

    Symmetries:
      - U1(rho, zeta): even in rho (Dr[-1,:]=0), even in zeta (Dz_e[-1,:]=0).
      - Omega1(rho, zeta), Psi1(rho, zeta): even in rho, odd in zeta (vanishes at zeta=0).

    State index layouts:
      - Full grid size: N_grid = (Nr + 1) * (Nz + 1).
      - U1 active DOFs:
          * closed_box: i in 1..Nr, j in 1..Nz (outer wall i=0 or j=0 is 0)
          * open_flux:  i in 0..Nr, j in 0..Nz (all nodes; boundary nodes satisfy Robin eq)
      - Omega1 active DOFs (note j = Nz is zeta = 0 where odd Omega1 == 0 always):
          * closed_box: i in 1..Nr, j in 1..Nz-1
          * open_flux:  i in 0..Nr, j in 0..Nz-1
    """

    def __init__(
        self,
        Nr: int = 14,
        Nz: int = 14,
        Rmax: float = 4.0,
        Zmax: float = 4.0,
        bc_mode: str = "closed_box",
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

        self.rho = r_ops["coords"]          # shape (Nr+1,), rho[0]=Rmax, rho[-1]=0
        self.zeta = z_ops["coords"]         # shape (Nz+1,), zeta[0]=Zmax, zeta[-1]=0
        self.Dr = r_ops["D1_e"]
        self.Dr_odd = r_ops["D1_o"]
        self.Drr = r_ops["D2_e"]
        self.w_rho3 = r_ops["w_3"]
        self.w_rho1 = r_ops["w_1"]

        self.Dz_e = z_ops["D1_e"]
        self.Dz_o = z_ops["D1_o"]
        self.Dzz_e = z_ops["D2_e"]
        self.Dzz_o = z_ops["D2_o"]
        self.w_zeta = z_ops["w_1"]

        # Exact 5D radial Laplacian Lr = d_rr + (3/rho) d_r, with L'Hopital 4*d_rr at rho=0
        self.Lr = self.Drr.copy()
        self.Lr[:-1, :] += (3.0 / self.rho[:-1])[:, None] * self.Dr[:-1, :]
        self.Lr[-1, :] = 4.0 * self.Drr[-1, :]

        # 2D grid helpers
        self.nr = Nr + 1
        self.nz = Nz + 1
        self.n_grid = self.nr * self.nz
        R2, Z2 = np.meshgrid(self.rho, self.zeta, indexing="ij")
        self.R2 = R2
        self.Z2 = Z2

        # Masks on the (nr, nz) grid
        self.is_outer = np.zeros((self.nr, self.nz), dtype=bool)
        self.is_outer[0, :] = True
        self.is_outer[:, 0] = True
        self.is_z0 = np.zeros((self.nr, self.nz), dtype=bool)
        self.is_z0[:, -1] = True

        if bc_mode == "closed_box":
            self.u1_mask = ~self.is_outer
            self.om1_mask = (~self.is_outer) & (~self.is_z0)
        else:
            self.u1_mask = np.ones((self.nr, self.nz), dtype=bool)
            self.om1_mask = ~self.is_z0

        self.u1_idx = np.flatnonzero(self.u1_mask.ravel())
        self.om1_idx = np.flatnonzero(self.om1_mask.ravel())
        self.n_u1 = len(self.u1_idx)
        self.n_om1 = len(self.om1_idx)
        self.n_dof = self.n_u1 + self.n_om1

        # In open_flux, distinguish interior vs outer boundary DOFs within active state
        u1_is_bdy = self.is_outer.ravel()[self.u1_idx]
        om1_is_bdy = self.is_outer.ravel()[self.om1_idx]
        self.is_bdy_dof = np.concatenate([u1_is_bdy, om1_is_bdy])
        self.int_dof_idx = np.flatnonzero(~self.is_bdy_dof)
        self.bdy_dof_idx = np.flatnonzero(self.is_bdy_dof)

        # Build dense 2D matrix representations for linear operators on active spaces
        self._build_linear_operators()

    def _build_linear_operators(self) -> None:
        nr, nz, ng = self.nr, self.nz, self.n_grid
        I_r = np.eye(nr, dtype=np.float64)
        I_z = np.eye(nz, dtype=np.float64)

        # Full-grid operators (ng x ng)
        self.Op_Dr = np.kron(self.Dr, I_z)
        self.Op_Lr = np.kron(self.Lr, I_z)
        self.Op_Dz_e = np.kron(I_r, self.Dz_e)
        self.Op_Dzz_e = np.kron(I_r, self.Dzz_e)
        self.Op_Dz_o = np.kron(I_r, self.Dz_o)
        self.Op_Dzz_o = np.kron(I_r, self.Dzz_o)

        self.Delta5_e = self.Op_Lr + self.Op_Dzz_e
        self.Delta5_o = self.Op_Lr + self.Op_Dzz_o

        # Biot-Savart matrix on odd-in-zeta space (j in 0..Nz-1, i in 0..Nr)
        odd_mask = (~self.is_z0).ravel()
        odd_idx = np.flatnonzero(odd_mask)
        n_odd = len(odd_idx)
        A_bs = -self.Delta5_o[np.ix_(odd_idx, odd_idx)].copy()

        odd_is_outer = self.is_outer.ravel()[odd_idx]
        rho_odd = self.R2.ravel()[odd_idx]
        zeta_odd = self.Z2.ravel()[odd_idx]

        # On outer boundary of odd space:
        # closed_box -> Psi_1 = 0
        # open_flux  -> rho d_rho Psi_1 + zeta d_zeta Psi_1 + 4 Psi_1 = 0 (5D odd dipole)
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

        # Map active Omega1 DOF vector -> full-grid Psi1 vector (G_psi)
        # Note: boundary rows of A_bs have RHS 0; interior rows have RHS = Omega1
        odd_map_from_om1 = np.zeros((n_odd, self.n_om1), dtype=np.float64)
        om1_pos_in_odd = np.searchsorted(odd_idx, self.om1_idx)
        for col, row_odd in enumerate(om1_pos_in_odd):
            if not odd_is_outer[row_odd]:
                odd_map_from_om1[row_odd, col] = 1.0

        Psi_odd_from_om1 = A_bs_inv @ odd_map_from_om1  # (n_odd, n_om1)
        self.G_psi = np.zeros((ng, self.n_om1), dtype=np.float64)
        self.G_psi[odd_idx, :] = Psi_odd_from_om1

        # Also keep embedders from active DOFs to full grid
        self.E_u1 = np.zeros((ng, self.n_u1), dtype=np.float64)
        self.E_u1[self.u1_idx, np.arange(self.n_u1)] = 1.0
        self.E_om1 = np.zeros((ng, self.n_om1), dtype=np.float64)
        self.E_om1[self.om1_idx, np.arange(self.n_om1)] = 1.0

        # Precompute linear maps from active Omega1 -> full-grid velocity & gradients
        self.G_dz_psi = self.Op_Dz_o @ self.G_psi
        self.G_dr_psi = self.Op_Dr @ self.G_psi
        rho_flat = self.R2.ravel()[:, None]
        self.G_ur = -rho_flat * self.G_dz_psi
        self.G_uz = 2.0 * self.G_psi + rho_flat * self.G_dr_psi

        # Linear maps for U1 and Omega1 derivatives & 5D Laplacians
        self.U_dr = self.Op_Dr @ self.E_u1
        self.U_dz = self.Op_Dz_e @ self.E_u1
        self.U_lap5 = self.Delta5_e @ self.E_u1

        self.O_dr = self.Op_Dr @ self.E_om1
        self.O_dz = self.Op_Dz_o @ self.E_om1
        self.O_lap5 = self.Delta5_o @ self.E_om1

        # Precompute open_flux boundary-row operators (linear in X!)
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
            # Build exact linear map X_bdy = B_lift @ X_int so R_bdy == 0 identically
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

    def fields_from_state(self, X: np.ndarray) -> dict[str, np.ndarray]:
        u_dof, o_dof = self.unpack(X)
        U1 = (self.E_u1 @ u_dof).reshape(self.nr, self.nz)
        Om1 = (self.E_om1 @ o_dof).reshape(self.nr, self.nz)
        Psi1 = (self.G_psi @ o_dof).reshape(self.nr, self.nz)
        return {"U1": U1, "Om1": Om1, "Psi1": Psi1}

    def residual_and_jacobian(
        self, X: np.ndarray, nu_eff: float, need_jac: bool = True
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """
        Compute exact static self-similar residual R(X) = [R_U, R_Om] matching Step 38 Lean,
        and optionally exact dense Jacobian dR/dX.
        """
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

        rho_f = self.R2.ravel()
        zeta_f = self.Z2.ravel()
        vr = self.beta * rho_f + ur
        vz = self.beta * zeta_f + uz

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

        # Exact analytical Jacobian rows on active indices
        ui = self.u1_idx
        oi = self.om1_idx

        # d(R_u)/d(u_dof)
        J_uu = (
            (1.0 - 2.0 * dz_psi[ui])[:, None] * self.E_u1[ui, :]
            + vr[ui, None] * self.U_dr[ui, :]
            + vz[ui, None] * self.U_dz[ui, :]
            - nu_eff * self.U_lap5[ui, :]
        )
        # d(R_u)/d(o_dof) via Psi1 dependence
        J_uo = (
            (-2.0 * u1[ui])[:, None] * self.G_dz_psi[ui, :]
            + dr_u1[ui, None] * self.G_ur[ui, :]
            + dz_u1[ui, None] * self.G_uz[ui, :]
        )

        # d(R_o)/d(u_dof) via -2 u1 d_z u1
        J_ou = (
            (-2.0 * dz_u1[oi])[:, None] * self.E_u1[oi, :]
            + (-2.0 * u1[oi])[:, None] * self.U_dz[oi, :]
        )
        # d(R_o)/d(o_dof)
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

    def lift_interior(self, X_int: np.ndarray) -> np.ndarray:
        """For open_flux, lift interior DOFs to full state satisfying exact linear BCs."""
        if self.bc_mode == "closed_box":
            return X_int.copy()
        X_full = np.empty(self.n_dof, dtype=np.float64)
        X_full[self.int_dof_idx] = X_int
        X_full[self.bdy_dof_idx] = self.B_lift @ X_int
        return X_full

    def dynamical_interior_jacobian(self, X: np.ndarray, nu_eff: float) -> np.ndarray:
        """
        Return effective dynamical Jacobian J_eff of dX_I/dtau = -R_I(X_I, X_B(X_I)).
        For closed_box, this is simply -J. For open_flux, it is exact Schur reduction
        J_eff = -(J_II + J_IB * B_lift) eliminating algebraic boundary constraints.
        """
        _, J = self.residual_and_jacobian(X, nu_eff, need_jac=True)
        if self.bc_mode == "closed_box":
            return -J
        ii = self.int_dof_idx
        bb = self.bdy_dof_idx
        J_II = J[np.ix_(ii, ii)]
        J_IB = J[np.ix_(ii, bb)]
        return -(J_II + J_IB @ self.B_lift)

    def integrate_domain(self, field: np.ndarray) -> float:
        """Full symmetric integral 2 * int_0^Rmax int_0^Zmax field(rho, zeta) rho^3 d_rho d_zeta."""
        return float(2.0 * np.einsum("i,j,ij->", self.w_rho3, self.w_zeta, field))

    def integrate_bdy_r(self, line_z: np.ndarray) -> float:
        """Outer radial wall integral 2 * int_0^Zmax line_z(zeta) d_zeta."""
        return float(2.0 * np.dot(self.w_zeta, line_z))

    def integrate_bdy_z(self, line_r: np.ndarray) -> float:
        """Top+bottom axial cap integral 2 * int_0^Rmax rho^3 line_r(rho) d_rho."""
        return float(2.0 * np.dot(self.w_rho3, line_r))

    def virial_budget(self, X: np.ndarray, nu_eff: float) -> dict:
        """
        Compute exact Step 38 swirl & poloidal virial + boundary-flux balance,
        eye diagnostics, and Step 37/38 axis directional twist on X.
        """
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

        # Swirl & Poloidal integrals
        e_swirl = self.integrate_domain(U1 ** 2)
        e_pol = self.integrate_domain(Dr_Psi ** 2 + Dz_Psi ** 2)
        d_swirl = self.integrate_domain(Dr_U1 ** 2 + Dz_U1 ** 2)
        d_pol = self.integrate_domain(Om1 ** 2)
        pi_swirl = self.integrate_domain(Dz_Psi * (U1 ** 2))

        # Swirl boundary fluxes on outer boundary rho=Rmax (row 0) & zeta=Zmax (col 0)
        R = self.Rmax
        Z = self.Zmax
        phi_dil_swirl = (
            self.integrate_bdy_r(0.5 * self.beta * (R ** 4) * (U1[0, :] ** 2))
            + self.integrate_bdy_z(0.5 * self.beta * Z * (U1[:, 0] ** 2))
        )
        phi_adv_swirl = (
            self.integrate_bdy_r(0.5 * (R ** 3) * Ur[0, :] * (U1[0, :] ** 2))
            + self.integrate_bdy_z(0.5 * Uz[:, 0] * (U1[:, 0] ** 2))
        )
        phi_visc_swirl = (
            -nu_eff * self.integrate_bdy_r((R ** 3) * U1[0, :] * Dr_U1[0, :])
            - nu_eff * self.integrate_bdy_z(U1[:, 0] * Dz_U1[:, 0])
        )
        phi_swirl_bdy = phi_dil_swirl + phi_adv_swirl + phi_visc_swirl

        # Poloidal boundary fluxes (exact Pohozaev + Green + advection + couple)
        grad_psi_sq = Dr_Psi ** 2 + Dz_Psi ** 2
        bdy_psi_dn = (
            self.integrate_bdy_r((R ** 3) * Psi1[0, :] * Dr_Psi[0, :])
            + self.integrate_bdy_z(Psi1[:, 0] * Dz_Psi[:, 0])
        )
        phi_dil_pol = (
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
        )
        phi_adv_pol = (
            self.integrate_bdy_r((R ** 3) * Ur[0, :] * Psi1[0, :] * Om1[0, :])
            + self.integrate_bdy_z(Uz[:, 0] * Psi1[:, 0] * Om1[:, 0])
        )
        # - int rho^3 Psi1 d_z(U1^2) = +Pi_swirl - int_bdy_z Psi1 * U1^2
        phi_couple_pol = -self.integrate_bdy_z(Psi1[:, 0] * (U1[:, 0] ** 2))
        phi_visc_pol = (
            -nu_eff * self.integrate_bdy_r((R ** 3) * (Psi1[0, :] * Dr_Om1[0, :] - Om1[0, :] * Dr_Psi[0, :]))
            - nu_eff * self.integrate_bdy_z(Psi1[:, 0] * Dz_Om1[:, 0] - Om1[:, 0] * Dz_Psi[:, 0])
        )
        phi_pol_bdy = phi_dil_pol + phi_adv_pol + phi_couple_pol + phi_visc_pol

        # Direct weighted residuals <U1, R_U> and <Psi1, R_Om> on interior
        # Wait: R_U on outer boundary in open_flux holds Robin equation, not PDE!
        # For exact virial integration-by-parts check, integrate the FULL PDE residual R_full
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
        total_lhs = coeff * (e_swirl + e_pol) + nu_eff * (d_swirl + d_pol) + (phi_swirl_bdy + phi_pol_bdy)

        # Eye and axis diagnostics (rho = 0 is row -1; zeta = 0 is col -1)
        u1_eye = float(U1[-1, -1])
        dz_psi1_eye = float(Dz_Psi[-1, -1])
        u1_ax = U1[-1, :]
        dz_u1_ax = Dz_U1[-1, :]
        om1_ax = Om1[-1, :]
        u1_ax_max = float(np.max(np.abs(u1_ax)))
        active_ax = np.abs(u1_ax) > max(1e-8, 0.20 * u1_ax_max)
        if np.any(active_ax):
            ax_twist = float(
                np.max((dz_u1_ax[active_ax] ** 2 + om1_ax[active_ax] ** 2) / (2.0 * (u1_ax[active_ax] ** 2)))
            )
        else:
            ax_twist = 0.0

        return {
            "e_swirl": e_swirl,
            "e_pol": e_pol,
            "e_total": e_swirl + e_pol,
            "d_swirl": d_swirl,
            "d_pol": d_pol,
            "pi_swirl": pi_swirl,
            "phi_dil_swirl": phi_dil_swirl,
            "phi_adv_swirl": phi_adv_swirl,
            "phi_visc_swirl": phi_visc_swirl,
            "phi_swirl_bdy": phi_swirl_bdy,
            "phi_dil_pol": phi_dil_pol,
            "phi_pol_bdy": phi_pol_bdy,
            "phi_total_bdy": phi_swirl_bdy + phi_pol_bdy,
            "virial_swirl_identity_err": abs(ip_u - lhs_swirl),
            "virial_pol_identity_err": abs(ip_o - lhs_pol),
            "total_virial_lhs": total_lhs,
            "u1_eye": u1_eye,
            "dz_psi1_eye": dz_psi1_eye,
            "axis_twist_max": ax_twist,
            "u1_wall_max": float(np.max(np.abs(U1[self.is_outer]))),
        }


# ==============================================================================
# MODULE 2: Node 1 Pre-Flight Exactness Gate
# ==============================================================================
def run_preflight() -> dict:
    """Verify quadrature, -Delta_5, virial+flux identity, Jacobian, and Step 37/38 axis twist."""
    # 1. Polynomial quadrature exactness
    ops_c = SelfSimilarAxisymOps(Nr=14, Nz=14, Rmax=4.0, Zmax=4.0, bc_mode="closed_box", beta=0.42)
    ops_o = SelfSimilarAxisymOps(Nr=14, Nz=14, Rmax=4.0, Zmax=4.0, bc_mode="open_flux", beta=0.42)

    R, Z = ops_c.Rmax, ops_c.Zmax
    # Test int_{-Z}^Z int_0^R (rho^6 + 2 rho^4 zeta^4 + 3 zeta^8) rho^3 d_rho d_zeta
    poly_field = (ops_c.R2 ** 6) + 2.0 * (ops_c.R2 ** 4) * (ops_c.Z2 ** 4) + 3.0 * (ops_c.Z2 ** 8)
    quad_num = ops_c.integrate_domain(poly_field)
    quad_exact = 2.0 * (
        ((R ** 10) / 10.0) * Z
        + 2.0 * ((R ** 8) / 8.0) * ((Z ** 5) / 5.0)
        + 3.0 * ((R ** 4) / 4.0) * ((Z ** 9) / 9.0)
    )
    quad_rel_err = abs(quad_num - quad_exact) / abs(quad_exact)
    assert quad_rel_err < 1e-12, f"Quadrature exactness failed: {quad_rel_err}"

    # 2. Exact -Delta_5 Psi_1 = Omega_1 for closed_box (smooth cubic polynomial vanishing on outer bdy)
    r_n = ops_c.R2 / R
    z_n = ops_c.Z2 / Z
    psi_poly = ((1.0 - r_n ** 2) ** 3) * z_n * ((1.0 - z_n ** 2) ** 3)
    om_from_lap = -(ops_c.Delta5_o @ psi_poly.ravel()).reshape(ops_c.nr, ops_c.nz)
    om_dof_c = om_from_lap.ravel()[ops_c.om1_idx]
    psi_rec_c = (ops_c.G_psi @ om_dof_c).reshape(ops_c.nr, ops_c.nz)
    bs_closed_err = float(np.max(np.abs(psi_rec_c - psi_poly)))
    assert bs_closed_err < 1e-11, f"Closed Biot-Savart failed: {bs_closed_err}"

    # 3. Exact -Delta_5 Psi_1 = Omega_1 for open_flux (smooth dipole on Robin far-field boundary)
    om_test_o = ops_o.Z2 * np.exp(-(ops_o.R2 ** 2 + ops_o.Z2 ** 2) / 1.5)
    om_dof_o = om_test_o.ravel()[ops_o.om1_idx]
    psi_rec_o = (ops_o.G_psi @ om_dof_o).reshape(ops_o.nr, ops_o.nz)
    lap_rec_o = -(ops_o.Delta5_o @ psi_rec_o.ravel()).reshape(ops_o.nr, ops_o.nz)
    int_2d = (~ops_o.is_outer) & (~ops_o.is_z0)
    bs_open_int_err = float(np.max(np.abs(lap_rec_o[int_2d] - om_test_o[int_2d])))
    robin_o = (
        ops_o.R2.ravel() * (ops_o.Op_Dr @ psi_rec_o.ravel())
        + ops_o.Z2.ravel() * (ops_o.Op_Dz_o @ psi_rec_o.ravel())
        + 4.0 * psi_rec_o.ravel()
    ).reshape(ops_o.nr, ops_o.nz)
    bs_open_bdy_err = float(np.max(np.abs(robin_o[ops_o.is_outer])))
    assert bs_open_int_err < 1e-11 and bs_open_bdy_err < 1e-11, (
        f"Open Biot-Savart failed: int={bs_open_int_err}, bdy={bs_open_bdy_err}"
    )

    # 4. Exact Step 38 swirl + poloidal virial + boundary-flux identity
    u1_poly_c = ((1.0 - r_n ** 2) ** 2) * ((1.0 - z_n ** 2) ** 2) * (1.2 + 0.3 * (r_n ** 2))
    X_poly_c = ops_c.pack_from_grids(u1_poly_c, om_from_lap)
    vb_c = ops_c.virial_budget(X_poly_c, nu_eff=0.05)
    assert vb_c["virial_swirl_identity_err"] < 1e-10, f"Closed swirl virial err: {vb_c['virial_swirl_identity_err']}"
    assert vb_c["virial_pol_identity_err"] < 1e-10, f"Closed pol virial err: {vb_c['virial_pol_identity_err']}"

    ops_o20 = SelfSimilarAxisymOps(Nr=20, Nz=20, Rmax=4.0, Zmax=4.0, bc_mode="open_flux", beta=0.42)
    rn20, zn20 = ops_o20.R2 / R, ops_o20.Z2 / Z
    u1_poly_o = (1.0 + 0.4 * rn20 ** 2 - 0.1 * rn20 ** 4) * (1.0 + 0.2 * zn20 ** 2 - 0.05 * zn20 ** 4)
    om_loc_o = zn20 * np.exp(-(ops_o20.R2 ** 2 + ops_o20.Z2 ** 2) / 1.5)
    X_poly_o = ops_o20.pack_from_grids(u1_poly_o, om_loc_o)
    vb_o = ops_o20.virial_budget(X_poly_o, nu_eff=0.05)
    assert vb_o["virial_swirl_identity_err"] < 1e-10, f"Open swirl virial err: {vb_o['virial_swirl_identity_err']}"
    assert vb_o["virial_pol_identity_err"] < 1e-10, f"Open pol virial err: {vb_o['virial_pol_identity_err']}"

    # 5. Analytical Jacobian vs centered finite differences (both closed_box & open_flux)
    rng = np.random.default_rng(20261212)
    jac_errs = {}
    for label, ops_t in [("closed_box", ops_c), ("open_flux", ops_o)]:
        u_t = np.exp(-(ops_t.R2 ** 2 + ops_t.Z2 ** 2) / 1.2)
        if label == "closed_box":
            u_t *= (1.0 - (ops_t.R2 / R) ** 2) * (1.0 - (ops_t.Z2 / Z) ** 2)
        o_t = 1.5 * ops_t.Z2 * np.exp(-(ops_t.R2 ** 2 + ops_t.Z2 ** 2) / 1.2)
        if label == "closed_box":
            o_t *= (1.0 - (ops_t.R2 / R) ** 2) * (1.0 - (ops_t.Z2 / Z) ** 2)
        X_t = ops_t.pack_from_grids(u_t, o_t) + 0.02 * rng.standard_normal(ops_t.n_dof)
        _, J_an = ops_t.residual_and_jacobian(X_t, nu_eff=0.05, need_jac=True)
        eps = 1e-6
        J_fd = np.zeros_like(J_an)
        for k in range(ops_t.n_dof):
            dX = np.zeros(ops_t.n_dof, dtype=np.float64)
            dX[k] = eps
            Rp, _ = ops_t.residual_and_jacobian(X_t + dX, nu_eff=0.05, need_jac=False)
            Rm, _ = ops_t.residual_and_jacobian(X_t - dX, nu_eff=0.05, need_jac=False)
            J_fd[:, k] = (Rp - Rm) / (2.0 * eps)
        rel_err = float(np.linalg.norm(J_an - J_fd) / np.linalg.norm(J_an))
        assert rel_err < 1e-7, f"Jacobian FD check failed for {label}: {rel_err}"
        jac_errs[label] = rel_err

    # 6. Step 37/38 exact axis directional-twist identity at rho = 0
    u1_ax_test = ((1.0 - r_n ** 2) ** 2) * (1.3 + 0.4 * ((1.0 - z_n ** 2) ** 2))
    om1_ax_test = 3.0 * z_n * ((1.0 - r_n ** 2) ** 2) * ((1.0 - z_n ** 2) ** 2)
    dr_u1 = (ops_c.Op_Dr @ u1_ax_test.ravel()).reshape(ops_c.nr, ops_c.nz)
    dz_u1 = (ops_c.Op_Dz_e @ u1_ax_test.ravel()).reshape(ops_c.nr, ops_c.nz)
    wr = -ops_c.R2 * dz_u1
    wt = ops_c.R2 * om1_ax_test
    wz = 2.0 * u1_ax_test + ops_c.R2 * dr_u1
    w_sq = wr ** 2 + wt ** 2 + wz ** 2
    dr_wr = (ops_c.Dr_odd @ wr)
    dr_wt = (ops_c.Dr_odd @ wt)
    dr_wz = (ops_c.Dr @ wz)
    dz_wr = wr @ ops_c.Dz_o.T
    dz_wt = wt @ ops_c.Dz_o.T
    dz_wz = wz @ ops_c.Dz_e.T
    grad_w_sq = (
        dr_wr ** 2 + dr_wt ** 2 + dr_wz ** 2
        + dz_wr ** 2 + dz_wt ** 2 + dz_wz ** 2
        + om1_ax_test ** 2 + dz_u1 ** 2
    )
    w_dr = wr * dr_wr + wt * dr_wt + wz * dr_wz
    w_dz = wr * dz_wr + wt * dz_wt + wz * dz_wz
    grad_mag_sq = (w_dr ** 2 + w_dz ** 2) / w_sq
    twist_full = (grad_w_sq[-1, :] - grad_mag_sq[-1, :]) / w_sq[-1, :]
    twist_closed = (dz_u1[-1, :] ** 2 + om1_ax_test[-1, :] ** 2) / (2.0 * (u1_ax_test[-1, :] ** 2))
    twist_err = float(np.max(np.abs(twist_full - twist_closed)))
    assert twist_err < 1e-12, f"Axis twist identity err: {twist_err}"

    return {
        "quadrature_rel_err": quad_rel_err,
        "bs_closed_err": bs_closed_err,
        "bs_open_int_err": bs_open_int_err,
        "bs_open_bdy_err": bs_open_bdy_err,
        "virial_closed_swirl_err": vb_c["virial_swirl_identity_err"],
        "virial_closed_pol_err": vb_c["virial_pol_identity_err"],
        "virial_open_swirl_err": vb_o["virial_swirl_identity_err"],
        "virial_open_pol_err": vb_o["virial_pol_identity_err"],
        "jac_rel_err_closed": jac_errs["closed_box"],
        "jac_rel_err_open": jac_errs["open_flux"],
        "axis_twist_identity_err": twist_err,
        "cond_J_BB_open": ops_o.cond_J_BB,
    }


# ==============================================================================
# MODULE 3: Static Residual Solver + Hopf Eigenvalue Spectrum
# ==============================================================================
def initial_tornado_seed(ops: SelfSimilarAxisymOps) -> np.ndarray:
    """Clean boundary-free tornado swirl core + inward-suction poloidal collar."""
    r2 = ops.R2
    z2 = ops.Z2
    env = np.exp(-(r2 ** 2 + z2 ** 2) / (0.90 ** 2))
    if ops.bc_mode == "closed_box":
        taper = (1.0 - (r2 / ops.Rmax) ** 2) * (1.0 - (z2 / ops.Zmax) ** 2)
        env = env * taper
    U1_0 = env.copy()
    U1_0 = U1_0 / float(U1_0[-1, -1])  # pin exact U1(0,0) = 1.0
    Om1_0 = 2.0 * z2 * env
    X0 = ops.pack_from_grids(U1_0, Om1_0)
    if ops.bc_mode == "open_flux":
        # Project initial seed onto exact boundary-satisfying subspace
        X0 = ops.lift_interior(X0[ops.int_dof_idx])
    return X0


def analyze_spectrum(ops: SelfSimilarAxisymOps, X: np.ndarray, nu_eff: float) -> dict:
    """Compute interior dynamical Jacobian spectrum J_eff and extract Hopf oscillating pairs."""
    J_eff = ops.dynamical_interior_jacobian(X, nu_eff)
    eigvals, eigvecs = np.linalg.eig(J_eff)

    re = eigvals.real
    im = eigvals.imag
    n_unstable = int(np.sum(re > 1e-4))
    max_re = float(np.max(re))

    real_mask = np.abs(im) < 1e-3
    max_real_eig = float(np.max(re[real_mask])) if np.any(real_mask) else float("-inf")

    # Complex conjugate Hopf modes (|Im| >= 0.05)
    hopf_mask = np.abs(im) >= 0.05
    if np.any(hopf_mask):
        hopf_idx = np.flatnonzero(hopf_mask)
        best_pos = hopf_idx[int(np.argmax(re[hopf_idx]))]
        sigma_hopf = float(re[best_pos])
        omega_hopf = float(abs(im[best_pos]))
        v_hopf = eigvecs[:, best_pos].real
        v_hopf_norm = float(np.linalg.norm(v_hopf))
        if v_hopf_norm > 1e-12:
            v_hopf = v_hopf / v_hopf_norm
        n_unstable_hopf = int(np.sum((re > 1e-4) & (im >= 0.05)))
        lambda_dss = (
            float(math.exp(ops.beta * 2.0 * math.pi / omega_hopf))
            if omega_hopf > 1e-6
            else None
        )
    else:
        sigma_hopf = float("-inf")
        omega_hopf = 0.0
        v_hopf = np.zeros(J_eff.shape[0], dtype=np.float64)
        n_unstable_hopf = 0
        lambda_dss = None

    return {
        "n_unstable": n_unstable,
        "n_unstable_hopf_pairs": n_unstable_hopf,
        "max_real_part": max_re,
        "max_pure_real_eig": max_real_eig,
        "sigma_hopf": sigma_hopf,
        "omega_hopf": omega_hopf,
        "lambda_dss": lambda_dss,
        "eigvals_re": re.tolist(),
        "eigvals_im": im.tolist(),
        "v_hopf": v_hopf,
    }


def solve_static_case(
    bc_mode: str,
    nu_eff: float,
    beta: float,
    Nr: int = 14,
    Nz: int = 14,
    Rmax: float = 4.0,
    Zmax: float = 4.0,
    w_pin: float = 20.0,
    max_nfev: int = 120,
) -> tuple[SelfSimilarAxisymOps, np.ndarray, dict, np.ndarray]:
    ops = SelfSimilarAxisymOps(Nr=Nr, Nz=Nz, Rmax=Rmax, Zmax=Zmax, bc_mode=bc_mode, beta=beta)
    X0 = initial_tornado_seed(ops)

    # Index of (rho=0, zeta=0) inside u_dof
    eye_grid_flat = ops.nr * ops.nz - 1  # row -1, col -1
    eye_u_idx = int(np.searchsorted(ops.u1_idx, eye_grid_flat))
    assert ops.u1_idx[eye_u_idx] == eye_grid_flat

    def fun(X: np.ndarray) -> np.ndarray:
        R, _ = ops.residual_and_jacobian(X, nu_eff, need_jac=False)
        return np.append(R, w_pin * (X[eye_u_idx] - 1.0))

    def jac(X: np.ndarray) -> np.ndarray:
        _, J = ops.residual_and_jacobian(X, nu_eff, need_jac=True)
        pin_row = np.zeros((1, ops.n_dof), dtype=np.float64)
        pin_row[0, eye_u_idx] = w_pin
        return np.vstack([J, pin_row])

    res = least_squares(
        fun,
        X0,
        jac=jac,
        method="trf",
        ftol=1e-11,
        xtol=1e-11,
        gtol=1e-11,
        max_nfev=max_nfev,
    )
    X_sol = res.x
    R_pde, _ = ops.residual_and_jacobian(X_sol, nu_eff, need_jac=False)
    R_int = R_pde[ops.int_dof_idx] if bc_mode == "open_flux" else R_pde
    R_bdy_norm = float(np.linalg.norm(R_pde[ops.bdy_dof_idx])) if bc_mode == "open_flux" else 0.0
    x_norm = max(float(np.linalg.norm(X_sol)), 1e-12)
    rel_res = float(np.linalg.norm(R_pde) / x_norm)
    rel_int_res = float(np.linalg.norm(R_int) / max(float(np.linalg.norm(X_sol[ops.int_dof_idx])), 1e-12))

    vb = ops.virial_budget(X_sol, nu_eff)
    spec = analyze_spectrum(ops, X_sol, nu_eff) if nu_eff > 0.0 else None

    summary = {
        "bc_mode": bc_mode,
        "nu_eff": nu_eff,
        "beta": beta,
        "Nr": Nr,
        "Nz": Nz,
        "rel_pde_residual": rel_res,
        "rel_int_residual": rel_int_res,
        "abs_pde_l2": float(np.linalg.norm(R_pde)),
        "abs_pde_linf": float(np.max(np.abs(R_pde))),
        "bdy_residual_l2": R_bdy_norm,
        "pin_deviation": float(abs(X_sol[eye_u_idx] - 1.0)),
        "nfev": int(res.nfev),
        "status": int(res.status),
        "virial": {k: float(v) for k, v in vb.items()},
        "spectrum": (
            {k: v for k, v in spec.items() if k != "v_hopf"}
            if spec is not None
            else None
        ),
    }
    v_hopf = spec["v_hopf"] if spec is not None else np.zeros(len(ops.int_dof_idx))
    return ops, X_sol, summary, v_hopf


# ==============================================================================
# MODULE 4: Zooming-Time (tau) Implicit Radau Rollout
# ==============================================================================
def run_tau_rollout(
    ops: SelfSimilarAxisymOps,
    X_base: np.ndarray,
    v_hopf: np.ndarray,
    nu_eff: float,
    tau_max: float = 8.0,
    perturb_amp: float = 0.02,
) -> dict:
    """
    Integrate dX_I/dtau = -R_I(X_I, X_B(X_I)) in zooming time tau using A-stable
    Radau with exact analytical Schur Jacobian.
    """
    X_int0 = X_base[ops.int_dof_idx].copy()
    if float(np.linalg.norm(v_hopf)) > 1e-12:
        X_int0 = X_int0 + perturb_amp * float(np.linalg.norm(X_int0)) * v_hopf

    eye_grid_flat = ops.nr * ops.nz - 1
    eye_int_pos = int(np.searchsorted(ops.int_dof_idx, np.searchsorted(ops.u1_idx, eye_grid_flat)))
    # Safer lookup of eye u1 inside X_full -> X_int:
    eye_u_in_full = int(np.searchsorted(ops.u1_idx, eye_grid_flat))
    eye_int_pos = int(np.searchsorted(ops.int_dof_idx, eye_u_in_full))

    def rhs(tau: float, x_i: np.ndarray) -> np.ndarray:
        x_full = ops.lift_interior(x_i)
        R_full, _ = ops.residual_and_jacobian(x_full, nu_eff, need_jac=False)
        return -R_full[ops.int_dof_idx]

    def jac(tau: float, x_i: np.ndarray) -> np.ndarray:
        x_full = ops.lift_interior(x_i)
        return ops.dynamical_interior_jacobian(x_full, nu_eff)

    def event_blowup(tau: float, x_i: np.ndarray) -> float:
        return 25.0 - float(np.max(np.abs(x_i)))

    event_blowup.terminal = True
    event_blowup.direction = -1

    def event_collapse(tau: float, x_i: np.ndarray) -> float:
        return float(np.linalg.norm(x_i)) - 1e-3

    event_collapse.terminal = True
    event_collapse.direction = -1

    tau_eval = np.linspace(0.0, tau_max, 81)
    sol = solve_ivp(
        rhs,
        (0.0, tau_max),
        X_int0,
        method="Radau",
        t_eval=tau_eval,
        jac=jac,
        rtol=1e-6,
        atol=1e-8,
        events=[event_blowup, event_collapse],
    )

    tau_list = sol.t.tolist()
    u1_eye_hist = []
    dz_psi_eye_hist = []
    pi_swirl_hist = []
    e_total_hist = []
    phi_bdy_hist = []

    for col in range(sol.y.shape[1]):
        x_full = ops.lift_interior(sol.y[:, col])
        vb = ops.virial_budget(x_full, nu_eff)
        u1_eye_hist.append(float(vb["u1_eye"]))
        dz_psi_eye_hist.append(float(vb["dz_psi1_eye"]))
        pi_swirl_hist.append(float(vb["pi_swirl"]))
        e_total_hist.append(float(vb["e_total"]))
        phi_bdy_hist.append(float(vb["phi_total_bdy"]))

    # Measure oscillation sign-flips or turning points in U1_eye
    u_arr = np.array(u1_eye_hist)
    du = np.diff(u_arr)
    turning_points = int(np.sum((du[:-1] * du[1:]) < 0.0)) if len(du) >= 2 else 0

    return {
        "beta": ops.beta,
        "nu_eff": nu_eff,
        "tau": tau_list,
        "u1_eye": u1_eye_hist,
        "dz_psi1_eye": dz_psi_eye_hist,
        "pi_swirl": pi_swirl_hist,
        "e_total": e_total_hist,
        "phi_total_bdy": phi_bdy_hist,
        "turning_points": turning_points,
        "final_tau": float(tau_list[-1]),
        "final_u1_eye": float(u1_eye_hist[-1]),
        "radau_nfev": int(sol.nfev),
        "radau_status": int(sol.status),
    }


# ==============================================================================
# MODULE 5: 4-Panel Dark Publication Figure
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
    betas = report["betas"]

    # Panel 1: Relative static self-similar PDE residual vs beta
    ax1 = axes[0, 0]
    styles = [
        ("closed_inviscid", "closed_box, nu=0 (Step 38 Kills All)", "#f85149", "o-"),
        ("closed_viscous", "closed_box, nu=0.05 (Step 38 Sub-0.40 Kill)", "#f0883e", "s--"),
        ("open_viscous", "open_flux, nu=0.05 (Flux Escapes)", "#58a6ff", "^-"),
        ("open_lowvisc", "open_flux, nu=0.005 (Room 1 Near-Inviscid)", "#3fb950", "D-"),
    ]
    for key, label, color, fmt in styles:
        vals = [report["sweeps"][key][str(b)]["rel_int_residual"] for b in betas]
        ax1.semilogy(betas, np.maximum(vals, 1e-14), fmt, color=color, lw=2.2, ms=6.5, label=label)
    ax1.axvline(0.40, color="#ff7b72", ls=":", lw=1.6, label="Step 38 Critical beta = 2/5 (0.40)")
    ax1.axvline(0.42, color="#d29922", ls="--", lw=1.4, label="Vivian Intuition beta = 0.42")
    ax1.axvline(0.50, color="#a371f7", ls=":", lw=1.4, label="Viscous NS beta = 1/2 (0.50)")
    ax1.set_title("Panel 1: Static Self-Similar PDE Residual vs. Scaling beta", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Self-Similar Scaling Exponent beta")
    ax1.set_ylabel("Relative Interior PDE Residual ||R_int|| / ||X_int||")
    ax1.grid(True, alpha=0.5)
    ax1.legend(fontsize=8.2, loc="best")

    # Panel 2: Step 38 Virial Balance Components (open_lowvisc vs closed_viscous)
    ax2 = axes[0, 1]
    for key, label, color, ls in [
        ("open_lowvisc", "open_lowvisc: Pi_swirl", "#3fb950", "-"),
        ("closed_viscous", "closed_viscous: Pi_swirl", "#f0883e", "--"),
    ]:
        pi_vals = [report["sweeps"][key][str(b)]["virial"]["pi_swirl"] for b in betas]
        ax2.plot(betas, pi_vals, marker="o", color=color, ls=ls, lw=2.1, label=label)
    phi_open = [report["sweeps"]["open_lowvisc"][str(b)]["virial"]["phi_total_bdy"] for b in betas]
    eye_open = [report["sweeps"]["open_lowvisc"][str(b)]["virial"]["dz_psi1_eye"] for b in betas]
    ax2.plot(betas, phi_open, "s-", color="#58a6ff", lw=2.0, label="open_lowvisc: Boundary Flux Phi_bdy")
    ax2.plot(betas, eye_open, "^-", color="#d2a8ff", lw=2.0, label="open_lowvisc: Eye Suction d_z Psi1(0,0)")
    ax2.axhline(0.5, color="#ff7b72", ls=":", lw=1.3, label="Step 38 Eye Suction Floor (1/2)")
    ax2.axhline(0.0, color="#8b949e", ls="-", lw=0.9)
    ax2.axvline(0.40, color="#ff7b72", ls=":", lw=1.2)
    ax2.set_title("Panel 2: Step 38 Sign Reversal (Eye Suction >= 1/2 vs Global Pi & Flux)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Scaling Exponent beta")
    ax2.set_ylabel("Virial / Flux / Eye-Suction Value")
    ax2.grid(True, alpha=0.5)
    ax2.legend(fontsize=8.1, loc="best")

    # Panel 3: Linearized Dynamical Spectrum J_eff at beta = 0.42 vs 0.50 (open_lowvisc)
    ax3 = axes[1, 0]
    spec42 = report["sweeps"]["open_lowvisc"]["0.42"]["spectrum"]
    spec50 = report["sweeps"]["open_lowvisc"]["0.5"]["spectrum"]
    spec42_c = report["sweeps"]["closed_viscous"]["0.42"]["spectrum"]
    ax3.scatter(spec42["eigvals_re"], spec42["eigvals_im"], s=24, color="#3fb950", alpha=0.85, label="open_lowvisc beta=0.42")
    ax3.scatter(spec50["eigvals_re"], spec50["eigvals_im"], s=22, marker="^", color="#58a6ff", alpha=0.75, label="open_lowvisc beta=0.50")
    ax3.scatter(spec42_c["eigvals_re"], spec42_c["eigvals_im"], s=18, marker="x", color="#f0883e", alpha=0.70, label="closed_viscous beta=0.42")
    ax3.axvline(0.0, color="#ff7b72", ls="--", lw=1.4, label="Stability Boundary Re(lambda)=0")
    ax3.set_xlim(-6.0, max(2.5, max(spec42["max_real_part"], spec50["max_real_part"]) + 0.8))
    ax3.set_title(
        f"Panel 3: Dynamical Jacobian J_eff Spectrum (Hopf Pair at beta=0.42: {spec42['sigma_hopf']:+.3f} +/- {spec42['omega_hopf']:.3f}i)",
        fontsize=11.3,
        fontweight="bold",
    )
    ax3.set_xlabel("Growth Rate Re(lambda)")
    ax3.set_ylabel("Oscillation Frequency Im(lambda)")
    ax3.grid(True, alpha=0.5)
    ax3.legend(fontsize=8.2, loc="upper left")

    # Panel 4: Zooming-Time tau Rollout (Radau) from near-static profile + 2% Hopf nudge
    ax4 = axes[1, 1]
    roll_styles = [
        ("0.36", "beta=0.36 (Sub-2/5 Decay)", "#f85149", "--"),
        ("0.42", "beta=0.42 (Room 1 Golden Window)", "#3fb950", "-"),
        ("0.5", "beta=0.50 (Viscous NS)", "#a371f7", "-."),
    ]
    for b_key, lbl, col, ls in roll_styles:
        r_data = report["rollouts"][b_key]
        ax4.plot(r_data["tau"], r_data["u1_eye"], ls=ls, color=col, lw=2.3, label=f"{lbl}: U1(0,0)")
    ax4.axhline(1.0, color="#8b949e", ls=":", lw=1.0)
    ax4.set_title("Panel 4: Zooming-Time tau Rollout (open_lowvisc, nu_eff=0.005)", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Zooming Time tau = -ln(T - t)")
    ax4.set_ylabel("Tornado Eye Swirl U1(0, 0, tau)")
    ax4.grid(True, alpha=0.5)
    ax4.legend(fontsize=8.5, loc="best")

    fig.suptitle(
        "Experiment #6: 3D Axisymmetric Self-Similar Residual, Far-Field Flux & Hopf Oscillating-Hole Lab",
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
    print("[Experiment #6] Running Node 1 Pre-Flight Exactness Gates...")
    preflight = run_preflight()
    print("  Pre-Flight PASSED:", json.dumps(preflight, indent=2))

    betas = [0.32, 0.36, 0.40, 0.42, 0.45, 0.50]
    regimes = [
        ("closed_inviscid", "closed_box", 0.0),
        ("closed_viscous", "closed_box", 0.05),
        ("open_viscous", "open_flux", 0.05),
        ("open_lowvisc", "open_flux", 0.005),
    ]

    sweeps: dict[str, dict[str, dict]] = {}
    cached_sols: dict[tuple[str, float], tuple[SelfSimilarAxisymOps, np.ndarray, np.ndarray]] = {}

    for r_name, bc_mode, nu_eff in regimes:
        print(f"[Experiment #6] Sweeping regime={r_name} (bc={bc_mode}, nu={nu_eff})...")
        sweeps[r_name] = {}
        for b in betas:
            ops, X_sol, summary, v_hopf = solve_static_case(
                bc_mode=bc_mode, nu_eff=nu_eff, beta=b, Nr=14, Nz=14, Rmax=4.0, Zmax=4.0
            )
            sweeps[r_name][str(b)] = summary
            cached_sols[(r_name, b)] = (ops, X_sol, v_hopf)
            spec_str = ""
            if summary["spectrum"] is not None:
                sp = summary["spectrum"]
                spec_str = f" | n_unst={sp['n_unstable']} hopf=({sp['sigma_hopf']:+.3f}, {sp['omega_hopf']:.3f}i)"
            print(
                f"  beta={b:.2f}: rel_int_res={summary['rel_int_residual']:.4e}, "
                f"eye_dzPsi={summary['virial']['dz_psi1_eye']:+.3f}, "
                f"Pi={summary['virial']['pi_swirl']:+.3e}, "
                f"Phi_bdy={summary['virial']['phi_total_bdy']:+.3e}{spec_str}"
            )

    # Grid-refinement cross-check at beta = 0.42 (Nr=18, Nz=18 vs Nr=14, Nz=14)
    print("[Experiment #6] Grid-refinement check at beta=0.42 (18x18 vs 14x14)...")
    refinement = {}
    for r_name, bc_mode, nu_eff in [
        ("closed_viscous", "closed_box", 0.05),
        ("open_lowvisc", "open_flux", 0.005),
    ]:
        _, _, sum18, _ = solve_static_case(
            bc_mode=bc_mode, nu_eff=nu_eff, beta=0.42, Nr=18, Nz=18, Rmax=4.0, Zmax=4.0, max_nfev=100
        )
        sum14 = sweeps[r_name]["0.42"]
        refinement[r_name] = {
            "rel_int_res_14x14": sum14["rel_int_residual"],
            "rel_int_res_18x18": sum18["rel_int_residual"],
            "sigma_hopf_14x14": sum14["spectrum"]["sigma_hopf"],
            "sigma_hopf_18x18": sum18["spectrum"]["sigma_hopf"],
            "omega_hopf_14x14": sum14["spectrum"]["omega_hopf"],
            "omega_hopf_18x18": sum18["spectrum"]["omega_hopf"],
        }
        print(f"  {r_name} 18x18:", json.dumps(refinement[r_name]))

    # Zooming-time tau dynamic rollouts on open_lowvisc for beta in {0.36, 0.42, 0.50}
    print("[Experiment #6] Running zooming-time tau Radau rollouts (open_lowvisc)...")
    rollouts = {}
    for b in [0.36, 0.42, 0.50]:
        ops_b, X_b, v_hopf_b = cached_sols[("open_lowvisc", b)]
        r_res = run_tau_rollout(ops_b, X_b, v_hopf_b, nu_eff=0.005, tau_max=8.0, perturb_amp=0.02)
        rollouts[str(b)] = r_res
        print(
            f"  tau rollout beta={b:.2f}: final_tau={r_res['final_tau']:.2f}, "
            f"U1_eye: {r_res['u1_eye'][0]:.3f} -> {r_res['final_u1_eye']:.3f}, "
            f"turns={r_res['turning_points']}, status={r_res['radau_status']}"
        )

    elapsed_sec = round(time.time() - t0, 2)
    report = {
        "experiment": "Experiment #6: 3D Axisymmetric Self-Similar Residual, Far-Field Flux & Hopf Lab",
        "elapsed_sec": elapsed_sec,
        "betas": betas,
        "preflight": preflight,
        "sweeps": sweeps,
        "grid_refinement_beta042": refinement,
        "rollouts": rollouts,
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
    print(f"[Experiment #6] Complete in {elapsed_sec}s.")
    print("  Manifest:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
