"""
Full 3D Navier-Stokes Adversarial Blow-Up & Tao-Barrier Autopsy Runner.
Compares 5 adversarial 3D initial conditions at fixed Omega0 = 150.0 across:
  - Real 3D NS (N=32 & Top-2 at N=48 + nu=0.0025 stress test),
  - Twin A: PhaseDecoupled3D (same norms & energy orthogonality, broken pressure-Hessian phases),
  - Twin B: TaoDyadicCascade (same initial shell energies, exact 3D scaling),
and records full Step 16-35 Pressure-Hessian, Eigenframe, Sheetness, and Coherence autopsies.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from solver_3d import (
    Grid3D,
    integrate_3d,
    make_phase_twist,
    run_tao_dyadic_cascade,
    tao_rhs_norms,
)
from initial_conditions import (
    antiparallel_vortex_tubes,
    colliding_swirling_rings,
    kida_pelz_high_sym,
    taylor_green_3d,
)
from adversarial_optimizer import discover_adversarial_initial_condition


LAB_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize_autopsy(a: dict[str, Any]) -> dict[str, Any]:
    """Keep full numeric autopsy snapshot cleanly serializable."""
    return {
        "t": a["t"],
        "E": a["E"],
        "Omega": a["Omega"],
        "P": a["P"],
        "chi_over_nu": a["chi_over_nu"],
        "frac_3d": a["frac_3d"],
        "helicity": a["helicity"],
        "tail_enstrophy_frac": a["tail_enstrophy_frac"],
        "u_inf": a["u_inf"],
        "u_L3": a["u_L3"],
        "omega_inf": a["omega_inf"],
        "stretching": a["stretching"],
        "gamma_Omega": a["gamma_Omega"],
        "C_dep": a["C_dep"],
        "alpha_eff": a["alpha_eff"],
        "align_e1_core": a["align_e1_core"],
        "align_e2_core": a["align_e2_core"],
        "align_e3_core": a["align_e3_core"],
        "align_e2_glob": a["align_e2_glob"],
        "lam2_over_lam1_core": a["lam2_over_lam1_core"],
        "s_star_core": a["s_star_core"],
        "s_star_glob": a["s_star_glob"],
        "axial_saddle_core_frac": a["axial_saddle_core_frac"],
        "axial_saddle_glob_frac": a["axial_saddle_glob_frac"],
        "Pi_ww_core": a["Pi_ww_core"],
        "iso_p_core": a["iso_p_core"],
        "riesz_asymmetry_core": a["riesz_asymmetry_core"],
        "riesz_asymmetry_glob": a["riesz_asymmetry_glob"],
        "Pi_22_core": a["Pi_22_core"],
        "Pi_12_lock_breaker_core": a["Pi_12_lock_breaker_core"],
        "dir_curvature_core": a["dir_curvature_core"],
        "dir_curvature_glob": a["dir_curvature_glob"],
        "core_vol_frac": a["core_vol_frac"],
        "core_enstrophy_frac": a["core_enstrophy_frac"],
        "residuals": a["residuals"],
    }


def compact_run_record(res: dict[str, Any]) -> dict[str, Any]:
    return {
        "mode": res["mode"],
        "N": res["N"],
        "M_cutoff": res["M_cutoff"],
        "nu": res["nu"],
        "T": res["T"],
        "steps": res["steps"],
        "wall_sec": res["wall_sec"],
        "E0": res["E0"],
        "Omega0": res["Omega0"],
        "E_final": res["E_final"],
        "Omega_final": res["Omega_final"],
        "peak_Omega": res["peak_Omega"],
        "peak_Omega_t": res["peak_Omega_t"],
        "amp_ratio": res["amp_ratio"],
        "leray_hopf_rel_err": res["leray_hopf_rel_err"],
        "initial_autopsy": summarize_autopsy(res["initial_autopsy"]),
        "peak_autopsy": summarize_autopsy(res["peak_autopsy"]),
        "final_autopsy": summarize_autopsy(res["final_autopsy"]),
    }


def main() -> None:
    Omega0 = 150.0
    nu_base = 0.005
    T_base = 0.35
    N_base = 32

    print(
        f"=== Step 1: Running PyTorch Rollout Adversary (N_opt=16, K_opt=3, Omega0={Omega0}, nu={nu_base}) ===",
        flush=True,
    )
    grid32 = Grid3D(N_base)
    phase32 = make_phase_twist(grid32, seed=2026)

    adv_info = discover_adversarial_initial_condition(
        grid32,
        Omega0=Omega0,
        nu=nu_base,
        N_opt=16,
        K_opt=3,
        stage1_steps=30,
        stage2_steps=15,
        T_opt=0.12,
        n_rollout_steps=14,
        seed=42,
    )
    print(
        f"  Adversary done in {adv_info['wall_sec']:.2f}s | best_start={adv_info['best_stage1_start']} "
        f"| Stage1 C_dep={adv_info['best_stage1_C_dep']:.5f} "
        f"| Stage2 N16 ratio {adv_info['stage2_start_ratio']:.3f} -> {adv_info['stage2_end_ratio']:.3f}",
        flush=True,
    )

    candidates: dict[str, np.ndarray] = {
        "taylor_green_3d": taylor_green_3d(grid32, Omega0),
        "antiparallel_vortex_tubes": antiparallel_vortex_tubes(grid32, Omega0),
        "colliding_swirling_rings": colliding_swirling_rings(grid32, Omega0),
        "kida_pelz_high_sym": kida_pelz_high_sym(grid32, Omega0),
        "adversarial_rollout_opt": adv_info["u0_hat"],
    }

    n_shells_matched = math.ceil(math.log2(grid32.M)) + 1  # M=10 -> 5 shells
    results_n32: dict[str, Any] = {}

    print(f"\n=== Step 2: Parallel 3-Way Comparison at N={N_base}, nu={nu_base}, T={T_base} ===")
    header = (
        f"{'Candidate':<26} | {'chi/nu':>6} | {'Real Amp':>8} | {'TwinA Amp':>9} | "
        f"{'Tao(m) Amp':>10} | {'Tao(12,0.25)':>12} | {'Core Sad(0->pk)':>15} | {'s*(0->pk)':>13}"
    )
    print(header)
    print("-" * len(header))

    for name, u0_hat in candidates.items():
        real_res = integrate_3d(grid32, u0_hat, nu=nu_base, T=T_base, mode="real_ns", phase=phase32, n_autopsy=4)
        twinA_res = integrate_3d(grid32, u0_hat, nu=nu_base, T=T_base, mode="phase_decoupled", phase=phase32, n_autopsy=4)

        c_matched, ns_rhs0_norm, X0_matched = tao_rhs_norms(grid32, u0_hat, n_shells_matched)
        _, _, X0_ext = tao_rhs_norms(grid32, u0_hat, 12)

        twinB_matched = run_tao_dyadic_cascade(X0_matched, nu=nu_base, T=T_base, c_tao=c_matched)
        twinB_c025 = run_tao_dyadic_cascade(X0_matched, nu=nu_base, T=T_base, c_tao=0.25)
        twinB_ext = run_tao_dyadic_cascade(X0_ext, nu=nu_base, T=T_base, c_tao=0.25)

        results_n32[name] = {
            "real_ns": compact_run_record(real_res),
            "twinA_phase_decoupled": compact_run_record(twinA_res),
            "twinB_meta": {"c_matched": c_matched, "ns_rhs0_norm": ns_rhs0_norm, "n_shells_matched": n_shells_matched},
            "twinB_matched": twinB_matched,
            "twinB_cutoff_c025": twinB_c025,
            "twinB_ext12_c025": twinB_ext,
        }

        ia = real_res["initial_autopsy"]
        pa = real_res["peak_autopsy"]
        tao_str = f"{twinB_ext['amp_ratio']:.2f}{'*' if twinB_ext['blew_up_to_cap'] else ''}"
        print(
            f"{name:<26} | {ia['chi_over_nu']:6.2f} | {real_res['amp_ratio']:8.3f} | "
            f"{twinA_res['amp_ratio']:9.3f} | {twinB_matched['amp_ratio']:10.2f} | "
            f"{tao_str:>12} | {ia['axial_saddle_core_frac']:6.3f}->{pa['axial_saddle_core_frac']:6.3f} | "
            f"{ia['s_star_core']:5.2f}->{pa['s_star_core']:5.2f}"
        )

    # Identify top-2 Real 3D NS amplifiers for N=48 convergence & nu=0.0025 stress test
    ranked = sorted(candidates.keys(), key=lambda k: results_n32[k]["real_ns"]["amp_ratio"], reverse=True)
    top2 = ranked[:2]
    print(f"\n=== Step 3: High-Resolution N=48 Validation & Low-Viscosity (nu=0.0025) Stress Test on Top-2: {top2} ===")

    grid48 = Grid3D(48)
    phase48 = make_phase_twist(grid48, seed=2026)

    def build_on_48(cname: str) -> np.ndarray:
        if cname == "taylor_green_3d":
            return taylor_green_3d(grid48, Omega0)
        if cname == "antiparallel_vortex_tubes":
            return antiparallel_vortex_tubes(grid48, Omega0)
        if cname == "colliding_swirling_rings":
            return colliding_swirling_rings(grid48, Omega0)
        if cname == "kida_pelz_high_sym":
            return kida_pelz_high_sym(grid48, Omega0)
        # adversarial_rollout_opt: recompute from solver pad
        from solver_3d import pad_spectrum, scale_to_enstrophy
        return scale_to_enstrophy(grid48, pad_spectrum(grid32, candidates[cname], grid48), Omega0)

    results_n48: dict[str, Any] = {}
    for cname in top2:
        u48 = build_on_48(cname)
        res_005 = integrate_3d(grid48, u48, nu=0.005, T=T_base, mode="real_ns", phase=phase48, n_autopsy=3)
        res_0025 = integrate_3d(grid48, u48, nu=0.0025, T=T_base, mode="real_ns", phase=phase48, n_autopsy=3)
        twinA_48 = integrate_3d(grid48, u48, nu=0.0025, T=T_base, mode="phase_decoupled", phase=phase48, n_autopsy=3)

        amp32 = results_n32[cname]["real_ns"]["amp_ratio"]
        amp48 = res_005["amp_ratio"]
        conv_diff = abs(amp48 - amp32) / max(amp48, 1e-30)

        results_n48[cname] = {
            "nu_005": compact_run_record(res_005),
            "nu_0025": compact_run_record(res_0025),
            "twinA_nu_0025": compact_run_record(twinA_48),
            "n32_vs_n48_peak_Omega_rel_diff": conv_diff,
        }
        p48 = res_0025["peak_autopsy"]
        print(
            f"  {cname:<25} | N48(nu=.005) amp={amp48:.3f} (vs N32 diff={conv_diff:.2%}, tail={res_005['peak_autopsy']['tail_enstrophy_frac']:.3f}) "
            f"| N48(nu=.0025) Real amp={res_0025['amp_ratio']:.3f} vs TwinA={twinA_48['amp_ratio']:.3f} "
            f"| peak gamma_Om={p48['gamma_Omega']:.2f}, C_dep={p48['C_dep']:.3f}, e2={p48['align_e2_core']:.3f}, "
            f"sad={p48['axial_saddle_core_frac']:.3f}, tail={p48['tail_enstrophy_frac']:.3f}"
        )

    report = {
        "config": {"Omega0": Omega0, "nu_base": nu_base, "T_base": T_base, "N_base": N_base, "N_high": 48},
        "optimizer_summary": {k: v for k, v in adv_info.items() if k != "u0_hat"},
        "top2_candidates": top2,
        "n32_comparison": results_n32,
        "n48_validation": results_n48,
    }

    report_path = LAB_DIR / "autopsy_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    tracked_files = [
        "solver_3d.py",
        "initial_conditions.py",
        "adversarial_optimizer.py",
        "test_invariants.py",
        "run_autopsy.py",
        "autopsy_report.json",
    ]
    manifest = {
        "lab": "3D Navier-Stokes Adversarial Blow-Up & Tao-Barrier Lab",
        "sha256": {fn: sha256_file(LAB_DIR / fn) for fn in tracked_files},
    }
    manifest_path = LAB_DIR / "lab_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved {report_path} and {manifest_path}")


if __name__ == "__main__":
    main()
