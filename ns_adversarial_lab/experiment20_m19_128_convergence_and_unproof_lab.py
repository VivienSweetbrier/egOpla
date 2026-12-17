"""
Experiment #20: 64^3 / 96^3 / 128^3 m=19 Continuum Convergence & 7-Gate Taproot/Unproofs Audit.

Directly addresses two goals of "the full proof, from the other way around":
  - Part A: Evolves Experiment #18's supercritical Page-72 m=19 logarithmic-spiral sheet
    (nu = 0.25 * nu_crit_19) across three grids N in {64, 96, 128} over T = 0.05 to measure
    continuum convergence of G_global(t), Omega(t)/Omega(0), origin -1_SHEET lock, D_s/D_p,
    and spectral tail_enstrophy_frac(t).
  - Part B: Runs the 7-Gate Exact-Rational Certificate Verifier (`audit_external_certificate.py`)
    across the Deleuzian Taproot passing bundle and all 6 single-gate Minimal Unproof branches,
    linking each failure directly to its Step 45-49 impossibility theorem.

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero edits to Lean files,
    prior Experiments #1-#19, solver_3d.py, bsar/hypercube.py, or egoepla/.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

THIS_FILE = Path(__file__).resolve()
LAB_DIR = THIS_FILE.parent
BSAR_ROOT = LAB_DIR.parent
ARTIFACT_DIR = Path(
    r"C:\Users\Vivian\.gemini\antigravity\brain\e8ead93c-8128-4b1a-ae70-fa039e6dbda0"
)

for p in (str(BSAR_ROOT), str(LAB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from audit_external_certificate import (  # noqa: E402
    GATE_ORDER,
    run_taproot_and_unproofs_battery,
)
from bsar.hypercube import BsaRHypercubeCompiler, LuaDynamicRecord  # noqa: E402
from experiment6_self_similar_hopf_lab import sha256_file  # noqa: E402
from experiment16_lode_trit_alignment_cybernetic_lab import (  # noqa: E402
    analyze_deviatoric_core,
    compute_strain_and_vorticity_fields,
)
from experiment17_alpoge_buckmaster_19arm_origin_sheet_lab import (  # noqa: E402
    TWO_PI,
    enforce_real_divfree,
    ifft_norm,
    measure_rstar_symmetry_err,
    measure_two_region_sheet_tax,
    probe_origin_sheet,
    rhs_real_ns,
    spectral_scalars,
)
from experiment18_m19_critical_threshold_log_spiral_lab import (  # noqa: E402
    NU_REF,
    OMEGA_REF,
    build_log_spiral_sheet_ic,
)
from solver_3d import Grid3D  # noqa: E402

REPORT_PATH = LAB_DIR / "experiment20_report.json"
MANIFEST_PATH = LAB_DIR / "experiment20_manifest.json"
FIG_LAB_PATH = LAB_DIR / "experiment20_m19_128_convergence_and_unproofs.png"
FIG_ART_PATH = ARTIFACT_DIR / "experiment20_m19_128_convergence_and_unproofs.png"


def measure_nu_crit_19_on_64() -> float:
    """Measure initial critical viscosity nu_crit(m=19) on Grid3D(64) matching Exp #18."""
    g64 = Grid3D(64)
    u0 = build_log_spiral_sheet_ic(
        g64, m_arms=19, spiral_strength=1.5, arm_amp=0.030, target_omega=OMEGA_REF
    )
    sc0 = spectral_scalars(g64, u0, nu=NU_REF)
    om64, s64 = compute_strain_and_vorticity_fields(g64, u0, g64)
    core0 = analyze_deviatoric_core(om64, s64, nu=NU_REF, Omega=sc0["Omega"], P=sc0["P"])
    return float(core0["I_stretch"] / max(sc0["P"], 1e-30))


def run_m19_convergence_grid(
    N: int,
    nu: float,
    T: float = 0.05,
    n_samples: int = 5,
    cfl: float = 0.45,
    dt_max: float = 0.0025,
    capture_eq_slice: bool = False,
) -> dict[str, Any]:
    """Evolve the m=19 log-spiral sheet on Grid3D(N) recording full tail & cybernetic traces."""
    t0_wall = time.perf_counter()
    grid = Grid3D(N)
    u_hat = build_log_spiral_sheet_ic(
        grid, m_arms=19, spiral_strength=1.5, arm_amp=0.030, target_omega=OMEGA_REF
    )
    k2_visc = (TWO_PI ** 2) * nu * grid.k2

    s0 = spectral_scalars(grid, u_hat, nu=nu)
    E0 = float(s0["E"])
    Omega0 = float(s0["Omega"])
    prev_om = Omega0
    int_om = 0.0
    max_tail = float(s0["tail_enstrophy_frac"])

    sample_times = np.linspace(0.0, T, n_samples + 1)
    checkpoints: list[dict[str, Any]] = []
    best_om_slice: np.ndarray | None = None
    best_om_ratio = -1.0
    best_slice_t = 0.0
    iz_slice = int(round(0.625 * N))

    def record_cp(t_val: float, sc_dict: dict[str, float]) -> None:
        nonlocal best_om_slice, best_om_ratio, best_slice_t
        sym_err = measure_rstar_symmetry_err(grid, u_hat)
        om_f, s_f = compute_strain_and_vorticity_fields(grid, u_hat, grid)
        orig = probe_origin_sheet(grid, s_f)
        tax = measure_two_region_sheet_tax(s_f)
        core = analyze_deviatoric_core(
            om_f, s_f, nu=nu, Omega=sc_dict["Omega"], P=sc_dict["P"]
        )
        om_ratio = float(sc_dict["Omega"] / max(Omega0, 1e-30))
        if capture_eq_slice and om_ratio >= best_om_ratio:
            best_om_ratio = om_ratio
            best_slice_t = float(t_val)
            best_om_slice = om_f[2, :, :, iz_slice].copy()

        checkpoints.append({
            "step_idx": len(checkpoints),
            "t": float(t_val),
            "E": float(sc_dict["E"]),
            "Omega": float(sc_dict["Omega"]),
            "Omega_ratio": om_ratio,
            "P": float(sc_dict["P"]),
            "tail_enstrophy_frac": float(sc_dict["tail_enstrophy_frac"]),
            "rstar_sym_err": float(sym_err),
            "origin_L": float(orig["origin_L"]),
            "origin_trit": str(orig["origin_trit"]),
            "origin_squeeze_ratio": float(orig["origin_squeeze_ratio"]),
            "Ds_over_Dp": float(tax["Ds_over_Dp"]),
            "I_stretch": float(core["I_stretch"]),
            "G_global": float(core["cybernetic"]["G_global"]),
            "cyber_regime": str(core["cybernetic"]["cyber_regime"]),
            "betchov_rel_err": float(core["betchov_rel_err"]),
        })

    record_cp(0.0, s0)
    next_idx = 1
    t = 0.0
    step = 0
    while t < T - 1e-13:
        u_phys = ifft_norm(grid, u_hat)
        u_inf = float(np.sqrt(np.max(np.sum(u_phys * u_phys, axis=0))))
        dt_cfl = cfl * (1.0 / grid.N) / max(u_inf, 1e-8)
        dt = min(dt_max, dt_cfl, T - t)
        if next_idx < len(sample_times) and t + dt > sample_times[next_idx]:
            dt = float(sample_times[next_idx] - t)
        dt = max(dt, 1e-12)

        e_half = np.exp(-0.5 * k2_visc * dt)
        e_full = e_half * e_half
        k1 = rhs_real_ns(grid, u_hat)
        k2 = rhs_real_ns(grid, e_half * (u_hat + 0.5 * dt * k1))
        k3 = rhs_real_ns(grid, e_half * u_hat + 0.5 * dt * k2)
        k4 = rhs_real_ns(grid, e_full * u_hat + dt * e_half * k3)

        u_hat = (
            e_full * (u_hat + (dt / 6.0) * k1)
            + (dt / 3.0) * e_half * (k2 + k3)
            + (dt / 6.0) * k4
        )
        u_hat[:, ~grid.active] = 0.0 + 0.0j
        if step % 20 == 19:
            u_hat = enforce_real_divfree(grid, u_hat)

        t += dt
        step += 1

        sc = spectral_scalars(grid, u_hat, nu=nu)
        int_om += 0.5 * (prev_om + float(sc["Omega"])) * dt
        prev_om = float(sc["Omega"])
        max_tail = max(max_tail, float(sc["tail_enstrophy_frac"]))

        if next_idx < len(sample_times) and abs(t - float(sample_times[next_idx])) <= 1e-11:
            record_cp(t, sc)
            next_idx += 1

    u_hat = enforce_real_divfree(grid, u_hat)
    s_fin = spectral_scalars(grid, u_hat, nu=nu)
    leray_err = abs(float(s_fin["E"]) + nu * int_om - E0) / max(E0, 1e-30)

    out: dict[str, Any] = {
        "N": N,
        "nyquist_dealiased": N // 3,
        "nu": nu,
        "T": T,
        "steps": step,
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "leray_hopf_rel_err": float(leray_err),
        "tail_frac0": float(checkpoints[0]["tail_enstrophy_frac"]),
        "max_tail_enstrophy_frac": float(max_tail),
        "final_tail_enstrophy_frac": float(checkpoints[-1]["tail_enstrophy_frac"]),
        "max_rstar_sym_err": max(c["rstar_sym_err"] for c in checkpoints),
        "max_betchov_rel_err": max(c["betchov_rel_err"] for c in checkpoints),
        "G0": float(checkpoints[0]["G_global"]),
        "max_G_global": max(c["G_global"] for c in checkpoints),
        "final_G_global": float(checkpoints[-1]["G_global"]),
        "max_Omega_ratio": max(c["Omega_ratio"] for c in checkpoints),
        "final_Omega_ratio": float(checkpoints[-1]["Omega_ratio"]),
        "origin_sheet_count": sum(1 for c in checkpoints if c["origin_trit"] == "-1_SHEET"),
        "Ds_over_Dp_range": [
            min(c["Ds_over_Dp"] for c in checkpoints),
            max(c["Ds_over_Dp"] for c in checkpoints),
        ],
        "checkpoints": checkpoints,
    }
    if capture_eq_slice and best_om_slice is not None:
        out["eq_slice_t"] = best_slice_t
        out["eq_slice_iz"] = iz_slice
        out["eq_slice_wz"] = best_om_slice
    return out


def compile_bsar_cube(
    runs: dict[str, dict[str, Any]], taproot_results: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compile 128^3/96^3/64^3 checkpoints + Taproot/Unproof audit rows into BSA-R RATS."""
    compiler = BsaRHypercubeCompiler(
        axes=("kind", "grid_or_case", "status", "origin_or_gate"),
        name="exp20_m19_convergence_and_unproofs_cube",
    )
    fluid_amp_count = 0
    for rkey, run in runs.items():
        for cp in run["checkpoints"]:
            rid = f"{rkey}_s{cp['step_idx']}"
            if cp["cyber_regime"] == "AMPLIFY_GT1":
                fluid_amp_count += 1
            rec = LuaDynamicRecord(record_id=rid)
            rec.set_attr("t", cp["t"]).set_attr("tail_frac", cp["tail_enstrophy_frac"])
            rec.add_cell(
                coords={
                    "kind": "fluid_conv",
                    "grid_or_case": rkey,
                    "status": cp["cyber_regime"],
                    "origin_or_gate": cp["origin_trit"],
                },
                weight=float(max(cp["G_global"], 0.0)),
                cluster_id=rid,
                payload={"Omega_ratio": cp["Omega_ratio"], "Ds_over_Dp": cp["Ds_over_Dp"]},
            )
            compiler.register(rec)

    for idx, tr in enumerate(taproot_results):
        rid = f"audit_{idx}"
        status = "TAPROOT_PASS" if tr["all_passed"] else "UNPROOF_KILLED"
        killed_by = tr["failed_gates"][0] if tr["failed_gates"] else "ALL_7_PASS"
        rec = LuaDynamicRecord(record_id=rid)
        rec.set_attr("passed_count", float(tr["passed_count"]))
        rec.add_cell(
            coords={
                "kind": "unproof_audit",
                "grid_or_case": tr["bundle_id"],
                "status": status,
                "origin_or_gate": killed_by,
            },
            weight=float(tr["passed_count"]),
            cluster_id=rid,
            payload={"failed_gates": tr["failed_gates"]},
        )
        compiler.register(rec)

    slab = compiler.compile_three_pass()
    amp_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(
        kind="fluid_conv", status="AMPLIFY_GT1"
    ).rows
    killed_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(
        kind="unproof_audit", status="UNPROOF_KILLED"
    ).rows
    taproot_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(
        kind="unproof_audit", status="TAPROOT_PASS"
    ).rows

    assert len(amp_rows) == fluid_amp_count
    assert len(killed_rows) == 6
    assert len(taproot_rows) == 1

    return {
        "rats_sha256": slab["rats_sha256"],
        "fluid_amplify_rows": len(amp_rows),
        "taproot_pass_rows": len(taproot_rows),
        "unproof_killed_rows": len(killed_rows),
    }


def render_figure(
    runs: dict[str, dict[str, Any]],
    taproot_results: list[dict[str, Any]],
    eq_slice_wz: np.ndarray,
    eq_slice_t: float,
) -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#e6edf3",
        "text.color": "#e6edf3",
        "xtick.color": "#c9d1d9",
        "ytick.color": "#c9d1d9",
        "grid.color": "#21262d",
        "legend.facecolor": "#0d1726",
        "legend.edgecolor": "#30363d",
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.8), dpi=160)
    styles = {
        "N64": ("#58a6ff", "o--", "64^3 (M_cut=21)"),
        "N96": ("#ffa657", "s-.", "96^3 (M_cut=32)"),
        "N128": ("#3fb950", "^-", "128^3 (M_cut=42)"),
    }

    # Panel 1: G_global(t) and Omega(t)/Omega(0) convergence across 64^3, 96^3, 128^3
    ax1 = axes[0, 0]
    ax1_r = ax1.twinx()
    for rkey, (col, ls, lbl) in styles.items():
        cps = runs[rkey]["checkpoints"]
        ts = [c["t"] for c in cps]
        gs = [c["G_global"] for c in cps]
        oms = [c["Omega_ratio"] for c in cps]
        ax1.plot(ts, gs, ls, color=col, lw=2.2, ms=5.5, label=f"G_global: {lbl}")
        ax1_r.plot(ts, oms, ":", color=col, lw=1.7, alpha=0.85, label=f"Om/Om0: {lbl}")
    ax1.axhline(1.0, color="#f85149", ls="--", lw=1.2, label="Supercritical threshold G=1")
    ax1.set_title("Panel 1: m=19 Log-Spiral Continuum Convergence (nu = 0.25 nu_crit)", fontweight="bold")
    ax1.set_xlabel("Physical Time t")
    ax1.set_ylabel("Cybernetic Feedback Ratio G_global(t)")
    ax1_r.set_ylabel("Normalized Enstrophy Omega(t) / Omega(0)")
    ax1.grid(True, alpha=0.45)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, framealpha=0.9)

    # Panel 2: tail_enstrophy_frac(t) resolution drop across 64^3 -> 96^3 -> 128^3
    ax2 = axes[0, 1]
    for rkey, (col, ls, lbl) in styles.items():
        cps = runs[rkey]["checkpoints"]
        ts = [c["t"] for c in cps]
        tails = [c["tail_enstrophy_frac"] for c in cps]
        ax2.plot(ts, tails, ls, color=col, lw=2.3, ms=5.5, label=f"{lbl} (max={runs[rkey]['max_tail_enstrophy_frac']:.3f})")
    ax2.axhline(0.15, color="#f85149", ls="--", lw=1.3, label="Gate 6 Tail Floor (0.15)")
    ax2.set_title("Panel 2: High-k Spectral Tail Enstrophy Fraction (k >= 0.75 k_cut)", fontweight="bold")
    ax2.set_xlabel("Physical Time t")
    ax2.set_ylabel("Tail Enstrophy Fraction")
    ax2.set_ylim(0.0, max(0.60, max(r["max_tail_enstrophy_frac"] for r in runs.values()) * 1.15))
    ax2.grid(True, alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

    # Panel 3: 128^3 Equatorial Slice omega_z showing live 19 spiral arms
    ax3 = axes[1, 0]
    vmax = float(np.max(np.abs(eq_slice_wz)))
    im = ax3.imshow(
        eq_slice_wz.T,
        origin="lower",
        extent=[0.0, 1.0, 0.0, 1.0],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\omega_z(x, y, z=0.625)$", color="#e6edf3")
    ax3.set_title(
        f"Panel 3: 128^3 Live 19-Arm Log-Spiral Vorticity Slice (t={eq_slice_t:.3f})",
        fontweight="bold",
    )
    ax3.set_xlabel("x")
    ax3.set_ylabel("y")

    # Panel 4: Deleuzian Taproot & 6 Minimal Unproofs 7-Gate Audit Matrix
    ax4 = axes[1, 1]
    mat = np.zeros((len(taproot_results), len(GATE_ORDER)), dtype=float)
    cell_labels = [
        ["PASS" for _ in GATE_ORDER] for _ in taproot_results
    ]
    row_labels = [
        "0. Taproot (7/7)",
        "1. Bal Deficit",
        "2. Sheet Tax",
        "3. Sub-m4",
        "4. Goomba Leak",
        "5. 64^3 Alias",
        "6. Arb Refuted",
    ]
    kill_tags = {
        1: "FAIL\n(Thm 5)",
        2: "FAIL\n(Thm 7)",
        3: "FAIL\n(Thm 6)",
        4: "FAIL\n(Thm 8)",
        5: "FAIL\n(Exp 20)",
        6: "FAIL\n(Thm 3)",
    }
    col_labels = ["G1\nSHA", "G2\nArb", "G3\nHolon", "G4\n-1 Sh", "G5\nBal/Tax", "G6\nm4/Tail", "G7\nLean49"]
    for ri, tr in enumerate(taproot_results):
        for ci, gname in enumerate(GATE_ORDER):
            ok = bool(tr["gates"][gname]["passed"])
            mat[ri, ci] = 1.0 if ok else 0.0
            if not ok:
                cell_labels[ri][ci] = kill_tags.get(ri, "FAIL")

    cmap = ListedColormap(["#da3633", "#238636"])
    ax4.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    for ri in range(len(taproot_results)):
        for ci in range(len(GATE_ORDER)):
            ax4.text(
                ci,
                ri,
                cell_labels[ri][ci],
                ha="center",
                va="center",
                color="#ffffff",
                fontsize=7.8,
                fontweight="bold",
            )
    ax4.set_xticks(range(len(col_labels)))
    ax4.set_xticklabels(col_labels, fontsize=8.5)
    ax4.set_yticks(range(len(row_labels)))
    ax4.set_yticklabels(row_labels, fontsize=8.5)
    ax4.set_xticks(np.arange(-0.5, len(col_labels), 1.0), minor=True)
    ax4.set_yticks(np.arange(-0.5, len(row_labels), 1.0), minor=True)
    ax4.grid(which="minor", color="#0d1117", linestyle="-", linewidth=1.8)
    ax4.tick_params(which="minor", bottom=False, left=False)
    ax4.set_title("Panel 4: Deleuzian Taproot & 6 Minimal Unproofs (7-Gate Kill Matrix)", fontweight="bold")

    fig.suptitle(
        "Experiment #20: m=19 64^3/96^3/128^3 Convergence & 7-Gate Inverse Certificate Audit",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(FIG_LAB_PATH, dpi=160)
    plt.close(fig)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FIG_LAB_PATH, FIG_ART_PATH)


def main() -> None:
    t0 = time.perf_counter()
    print("[1/4] Calibrating m=19 nu_crit_19 on 64^3 and Running 64^3 / 96^3 / 128^3 Convergence...")
    nu_crit_19 = measure_nu_crit_19_on_64()
    nu_test = 0.25 * nu_crit_19
    print(f"  nu_crit_19={nu_crit_19:.8f} -> fixed physical nu_test={nu_test:.8f}")

    runs: dict[str, dict[str, Any]] = {}
    eq_slice_wz: np.ndarray | None = None
    eq_slice_t = 0.0
    for N in (64, 96, 128):
        cap = N == 128
        res = run_m19_convergence_grid(
            N=N,
            nu=nu_test,
            T=0.05,
            n_samples=5,
            cfl=0.45,
            dt_max=0.0025,
            capture_eq_slice=cap,
        )
        if cap:
            eq_slice_wz = res.pop("eq_slice_wz")
            eq_slice_t = float(res["eq_slice_t"])
        assert res["leray_hopf_rel_err"] < 1e-3
        assert res["max_rstar_sym_err"] < 1e-10
        assert res["max_betchov_rel_err"] < 1e-12
        assert res["origin_sheet_count"] == 6
        runs[f"N{N}"] = res
        print(
            f"  [N={N:3d}^3] steps={res['steps']:3d} wall={res['wall_sec']:6.2f}s "
            f"| leray={res['leray_hopf_rel_err']:.2e} | sym={res['max_rstar_sym_err']:.2e} "
            f"| tail=[{res['tail_frac0']:.3f}..{res['max_tail_enstrophy_frac']:.3f}] "
            f"| G=[{res['G0']:.2f}..{res['max_G_global']:.2f}] | Om_max={res['max_Omega_ratio']:.3f}"
        )

    assert eq_slice_wz is not None
    tail_drop_64_to_128 = runs["N64"]["max_tail_enstrophy_frac"] - runs["N128"]["max_tail_enstrophy_frac"]
    rel_diff_G_96_128 = abs(runs["N128"]["final_G_global"] - runs["N96"]["final_G_global"]) / max(
        runs["N128"]["final_G_global"], 1e-12
    )
    rel_diff_Om_96_128 = abs(runs["N128"]["final_Omega_ratio"] - runs["N96"]["final_Omega_ratio"]) / max(
        runs["N128"]["final_Omega_ratio"], 1e-12
    )
    print(
        f"  [CONVERGENCE] tail_drop(64->128)={tail_drop_64_to_128:.4f} | "
        f"rel_diff_G(96->128)={rel_diff_G_96_128:.4f} | rel_diff_Om(96->128)={rel_diff_Om_96_128:.4f}"
    )

    print("[2/4] Running 7-Gate Exact-Rational Taproot & 6 Minimal Unproofs Battery...")
    lean_manifest_path = BSAR_ROOT / "lean_continuum" / "step49_manifest.json"
    taproot_results = run_taproot_and_unproofs_battery(
        lean_manifest_path=lean_manifest_path,
        live_tail_128=runs["N128"]["max_tail_enstrophy_frac"],
        live_tail_64=runs["N64"]["max_tail_enstrophy_frac"],
    )
    for tr in taproot_results:
        print(f"  [{tr['bundle_id']:36s}] {tr['passed_count']}/7 | failed={tr['failed_gates']}")

    print("[3/4] Compiling BSA-R 3-Pass Hypercube & Rendering Figure...")
    bsar_summary = compile_bsar_cube(runs, taproot_results)
    print(f"  [BSA-R] {bsar_summary}")
    render_figure(runs, taproot_results, eq_slice_wz, eq_slice_t)

    print("[4/4] Writing Report & Manifest...")
    wall_sec = round(time.perf_counter() - t0, 2)
    max_leray = max(r["leray_hopf_rel_err"] for r in runs.values())
    max_sym = max(r["max_rstar_sym_err"] for r in runs.values())
    max_betchov = max(r["max_betchov_rel_err"] for r in runs.values())

    report = {
        "experiment": "Experiment #20: m=19 64^3/96^3/128^3 Convergence & Taproot/Unproofs 7-Gate Audit",
        "attestation": "probabilistic_structural",
        "wall_sec": wall_sec,
        "nu_crit_19_64": nu_crit_19,
        "nu_test": nu_test,
        "convergence_metrics": {
            "tail_drop_64_to_128": tail_drop_64_to_128,
            "rel_diff_G_96_to_128": rel_diff_G_96_128,
            "rel_diff_Om_96_to_128": rel_diff_Om_96_128,
        },
        "max_leray_hopf_rel_err": max_leray,
        "max_rstar_sym_err": max_sym,
        "max_betchov_rel_err": max_betchov,
        "bsar_summary": bsar_summary,
        "runs": runs,
        "taproot_and_unproofs": taproot_results,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    manifest = {
        "experiment": 20,
        "attestation": "probabilistic_structural",
        "all_ok": True,
        "wall_sec": wall_sec,
        "nu_crit_19_64": nu_crit_19,
        "nu_test": nu_test,
        "max_leray_hopf_rel_err": max_leray,
        "max_rstar_sym_err": max_sym,
        "max_betchov_rel_err": max_betchov,
        "tail_128_max": runs["N128"]["max_tail_enstrophy_frac"],
        "tail_96_max": runs["N96"]["max_tail_enstrophy_frac"],
        "tail_64_max": runs["N64"]["max_tail_enstrophy_frac"],
        "bsar_rats_sha256": bsar_summary["rats_sha256"],
        "files": {
            THIS_FILE.name: sha256_file(THIS_FILE),
            "audit_external_certificate.py": sha256_file(LAB_DIR / "audit_external_certificate.py"),
            REPORT_PATH.name: sha256_file(REPORT_PATH),
            FIG_LAB_PATH.name: sha256_file(FIG_LAB_PATH),
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"EXP20_VERDICT: all_ok=True wall={wall_sec}s rats={bsar_summary['rats_sha256'][:16]}...")


if __name__ == "__main__":
    main()
