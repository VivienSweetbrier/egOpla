"""
Node 1 Mathematical Invariant Test Suite for 3D Navier-Stokes Adversarial Lab:
Verifies div-free, reality, Betchov, Pressure-Poisson, energy orthogonality,
Twin A exact spectral isometry, Twin B inviscid conservation,
Lean Step 35 2.5D horizontal-enstrophy conservation cross-check, and Torch/NumPy parity.
"""

from __future__ import annotations

import math
import numpy as np
import torch

from solver_3d import (
    Grid3D,
    TWO_PI,
    compute_autopsy,
    enforce_real_divfree,
    fft_norm,
    ifft_norm,
    make_phase_twist,
    rhs_phase_decoupled,
    rhs_real_ns,
    run_tao_dyadic_cascade,
    spectral_scalars,
)
from initial_conditions import (
    antiparallel_vortex_tubes,
    build_25d_test_field,
    colliding_swirling_rings,
    kida_pelz_high_sym,
    taylor_green_3d,
)
from adversarial_optimizer import TorchNS3D


def test_field_identities_and_twinA_isometry() -> None:
    grid = Grid3D(24)
    phase = make_phase_twist(grid, seed=2026)
    nu = 0.005
    Omega0 = 150.0

    builders = [
        ("taylor_green_3d", taylor_green_3d),
        ("antiparallel_vortex_tubes", antiparallel_vortex_tubes),
        ("colliding_swirling_rings", colliding_swirling_rings),
        ("kida_pelz_high_sym", kida_pelz_high_sym),
    ]

    for name, fn in builders:
        u_hat = fn(grid, Omega0)
        # Reality round-trip check
        u_phys = ifft_norm(grid, u_hat)
        u_re = fft_norm(grid, u_phys)
        real_err = float(np.max(np.abs(u_hat - u_re))) / max(float(np.max(np.abs(u_hat))), 1e-30)
        assert real_err < 1e-13, f"{name}: reality err {real_err}"

        aut = compute_autopsy(grid, u_hat, nu=nu, phase=phase)
        res = aut["residuals"]
        assert abs(aut["Omega"] - Omega0) / Omega0 < 1e-12, f"{name}: Omega mismatch {aut['Omega']}"
        assert res["div_free_rel"] < 1e-13, f"{name}: div_free_rel {res['div_free_rel']}"
        assert res["betchov_rel"] < 1e-12, f"{name}: betchov_rel {res['betchov_rel']}"
        assert res["poisson_rel"] < 1e-12, f"{name}: poisson_rel {res['poisson_rel']}"
        assert res["orthog_ns_rel"] < 1e-13, f"{name}: orthog_ns_rel {res['orthog_ns_rel']}"
        assert res["orthog_twinA_rel"] < 1e-13, f"{name}: orthog_twinA_rel {res['orthog_twinA_rel']}"

        # Twin A exact spectral isometry
        v_hat = enforce_real_divfree(grid, phase[None, ...] * u_hat)
        s_u = spectral_scalars(grid, u_hat, nu=nu)
        s_v = spectral_scalars(grid, v_hat, nu=nu)
        for key in ("E", "Omega", "P", "chi_minus_one"):
            rel = abs(s_u[key] - s_v[key]) / max(abs(s_u[key]), 1e-30)
            assert rel < 1e-12, f"{name}: Twin A isometry {key} drift {rel}"

        # Stretching = -bilinearEnstrophyPairing(u, u, u) cross-check
        rhs_u = rhs_real_ns(grid, u_hat)
        w_k2 = (TWO_PI ** 2) * grid.k2
        rhs_stretch = float(np.sum(grid.w_rfft * w_k2 * np.real(np.sum(np.conj(u_hat) * rhs_u, axis=0))))
        st_rel = abs(rhs_stretch - aut["stretching"]) / max(abs(aut["stretching"]), aut["Omega"] ** 1.5, 1e-30)
        assert st_rel < 1e-12, f"{name}: spectral vs physical stretching mismatch {st_rel}"

    print("[PASS] Field identities, Betchov, Poisson, orthogonality, & Twin A isometry")


def test_twinB_inviscid_energy_conservation() -> None:
    X0 = np.array([1.2, 0.4, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    res = run_tao_dyadic_cascade(X0, nu=0.0, T=0.05, c_tao=0.25)
    assert res["inviscid_E_drift_rel"] < 1e-9, f"Twin B inviscid E drift {res['inviscid_E_drift_rel']}"
    print(f"[PASS] Twin B inviscid energy conservation (rel drift = {res['inviscid_E_drift_rel']:.3e})")


def test_lean_step35_25d_conservation_crosscheck() -> None:
    """Cross-check Lean Step 35 Theorem 4: 2.5D flow invariance & Omega_h(T) + 2*nu*int P_h = Omega_h(0)."""
    grid = Grid3D(16)
    nu = 0.02
    T = 0.15
    u0_hat = build_25d_test_field(grid, Omega0=80.0)

    k2_phys = (TWO_PI ** 2) * grid.k2
    mask_2d = np.abs(grid.kz) < 0.5

    def horiz_enstrophy_palinstrophy(u_h: np.ndarray) -> tuple[float, float]:
        uh2 = np.sum(np.abs(u_h[:2]) ** 2, axis=0)
        om_h = float(np.sum(grid.w_rfft * k2_phys * uh2))
        ph_h = float(np.sum(grid.w_rfft * (k2_phys ** 2) * uh2))
        return om_h, ph_h

    u_hat = enforce_real_divfree(grid, u0_hat)
    om_h0, ph_h0 = horiz_enstrophy_palinstrophy(u_hat)
    dt = 0.001
    n_steps = int(round(T / dt))
    k2_visc = k2_phys * nu
    E_half = np.exp(-0.5 * k2_visc * dt)
    E_full = E_half * E_half

    int_ph = 0.0
    prev_ph = ph_h0
    for _ in range(n_steps):
        k1 = rhs_real_ns(grid, u_hat)
        u2 = E_half * (u_hat + 0.5 * dt * k1)
        k2 = rhs_real_ns(grid, u2)
        u3 = E_half * u_hat + 0.5 * dt * k2
        k3 = rhs_real_ns(grid, u3)
        u4 = E_full * u_hat + dt * E_half * k3
        k4 = rhs_real_ns(grid, u4)
        u_hat = E_full * (u_hat + (dt / 6.0) * k1) + (dt / 3.0) * E_half * (k2 + k3) + (dt / 6.0) * k4
        u_hat[:, ~grid.active] = 0.0 + 0.0j
        _, ph_curr = horiz_enstrophy_palinstrophy(u_hat)
        int_ph += 0.5 * (prev_ph + ph_curr) * dt
        prev_ph = ph_curr

    om_hT, _ = horiz_enstrophy_palinstrophy(u_hat)
    sc = spectral_scalars(grid, u_hat, nu=nu)
    cons_rel = abs(om_hT + 2.0 * nu * int_ph - om_h0) / om_h0
    assert sc["frac_3d"] < 1e-24, f"2.5D leaked into 3D modes: frac_3d={sc['frac_3d']}"
    assert cons_rel < 1e-5, f"2.5D horizontal enstrophy conservation failed: {cons_rel}"
    print(f"[PASS] Lean Step 35 2.5D cross-check (cons_rel={cons_rel:.3e}, frac_3d={sc['frac_3d']:.3e})")


def test_torch_numpy_equivalence() -> None:
    N = 16
    nu = 0.005
    grid = Grid3D(N)
    sim = TorchNS3D(N=N, nu=nu)
    u0_np = colliding_swirling_rings(grid, Omega0=150.0)
    u0_th = torch.tensor(u0_np, dtype=torch.complex128)

    rhs_np = rhs_real_ns(grid, u0_np)
    rhs_th = sim.rhs(u0_th).detach().numpy()
    rel = float(np.max(np.abs(rhs_np - rhs_th))) / max(float(np.max(np.abs(rhs_np))), 1e-30)
    assert rel < 1e-13, f"Torch/NumPy RHS mismatch {rel}"

    st_np = compute_autopsy(grid, u0_np, nu=nu)["stretching"]
    st_th = float(sim.stretching(u0_th).detach().item())
    st_rel = abs(st_np - st_th) / max(abs(st_np), 1e-30)
    assert st_rel < 1e-12, f"Torch/NumPy stretching mismatch {st_rel}"
    print(f"[PASS] Torch/NumPy exact equivalence (rhs_rel={rel:.3e}, stretch_rel={st_rel:.3e})")


if __name__ == "__main__":
    test_field_identities_and_twinA_isometry()
    test_twinB_inviscid_energy_conservation()
    test_lean_step35_25d_conservation_crosscheck()
    test_torch_numpy_equivalence()
    print("ALL_INVARIANTS_PASSED=True")
