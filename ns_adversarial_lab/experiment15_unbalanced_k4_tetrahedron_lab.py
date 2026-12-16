"""
Experiment #15: Live 3D Kirchhoff K4 Unbalanced Tetrahedral Cage vs. Wheatstone Control
(Subcubic Minor Recurrence, Direct 6-Edge Fluxes, Core-Halo Concentration & Plato's Key Holonomy).

Tests Step 43 (KirchhoffK4WheatstoneBridgeAndProcrustesHolonomyObstruction.lean) +
Step 42 (WellQuasiOrderMinorRecurrenceAndAntiMutationObstruction.lean) in live 3D
Navier-Stokes on T^3 (N = 48^3 -> eval_grid = Grid3D(64), nu = 0.002, T = 0.18) +
N = 64^3 verification on `k4_unbalanced_124`:
  1. k4_unbalanced_124 : (c1, c2, c3) = (1, 2, 4)  -> (-3, +1, +2, +1, -4, +2), sumSq = 35
  2. k4_balanced_224   : (c1, c2, c3) = (2, 2, 4)  -> (-2,  0, +2, +2, -4, +2), Wheatstone g02 = 0
  3. k4_compact_2m11   : (c1, c2, c3) = (2, -1, 1) -> (+1, -3, +2, +2, -1, -1), sumSq = 20

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero modifications to
    solver_3d.py, bsar/hypercube.py, syllabus_of_errors.py, Lean modules, or Exps #1-#14.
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
from scipy import ndimage

BSAR_ROOT = Path(r"C:\Users\Vivian\Desktop\DreamLLM\bsa-r")
LOCUS_DIR = Path(r"C:\Users\Vivian\Desktop\DreamLLM\locus_solum")
for p in (str(BSAR_ROOT), str(LOCUS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bsar.hypercube import BsaRHypercubeCompiler, LuaDynamicRecord  # noqa: E402
from experiment6_self_similar_hopf_lab import sha256_file  # noqa: E402
from experiment9_3d_route2_reconnection_lab import (  # noqa: E402
    _wrapped_delta,
    biot_savart_from_vorticity,
)
from experiment12_stretch_twist_fold_hydra_lab import (  # noqa: E402
    compute_hilbert_dimension,
    track_bsar_hilbert_branches,
)
from experiment14_subcubic_minor_procrustes_holonomy_lab import (  # noqa: E402
    D_STAR_PLATONIC,
    compute_holonomy_series,
    extract_spectral_sphere_frames,
    extract_subcubic_reeb_graph,
    select_top_dstar_modes,
)
from solver_3d import (  # noqa: E402
    TWO_PI,
    Grid3D,
    enforce_real_divfree,
    ifft_norm,
    pad_spectrum,
    rhs_real_ns,
    spectral_scalars,
)

LAB_DIR = BSAR_ROOT / "ns_adversarial_lab"
ARTIFACT_DIR = Path(
    r"C:\Users\Vivian\.gemini\antigravity\brain\e8ead93c-8128-4b1a-ae70-fa039e6dbda0"
)
SCRIPT_PATH = LAB_DIR / "experiment15_unbalanced_k4_tetrahedron_lab.py"
PNG_PATH = LAB_DIR / "experiment15_unbalanced_k4_tetrahedron.png"
ARTIFACT_PNG_PATH = ARTIFACT_DIR / "experiment15_unbalanced_k4_tetrahedron.png"
REPORT_PATH = LAB_DIR / "experiment15_report.json"
MANIFEST_PATH = LAB_DIR / "experiment15_manifest.json"

REEB_THRESHOLDS = (0.15, 0.25, 0.40)

TETRA_VERTS = {
    0: np.array([0.25, 0.25, 0.22], dtype=np.float64),
    1: np.array([0.75, 0.28, 0.41], dtype=np.float64),
    2: np.array([0.52, 0.76, 0.60], dtype=np.float64),
    3: np.array([0.26, 0.62, 0.78], dtype=np.float64),
}

EDGE_DEFS = (
    ("g01", 0, 1),
    ("g02", 0, 2),
    ("g03", 0, 3),
    ("g12", 1, 2),
    ("g13", 1, 3),
    ("g23", 2, 3),
)

SCENARIO_FLUXES: dict[str, tuple[float, float, float]] = {
    "k4_unbalanced_124": (1.0, 2.0, 4.0),
    "k4_balanced_224": (2.0, 2.0, 4.0),
    "k4_compact_2m11": (2.0, -1.0, 1.0),
}


def from_loop_fluxes(c1: float, c2: float, c3: float) -> dict[str, float]:
    """Exact Step 43 `fromLoopFluxes` cycle basis mapping `(c1, c2, c3)` to 6 edge weights."""
    return {
        "g01": c1 - c3,
        "g02": c2 - c1,
        "g03": c3 - c2,
        "g12": c1,
        "g13": -c3,
        "g23": c2,
    }


# ==============================================================================
# MODULE 1: Tetrahedral K4 Initial Condition Builder & 6-Edge Flux Probe
# ==============================================================================
def build_k4_tetrahedron_ic(
    grid: Grid3D,
    c1: float,
    c2: float,
    c3: float,
    sigma: float = 0.036,
    target_omega: float = 350.0,
) -> np.ndarray:
    """Build divergence-free 3D K4 tetrahedral vorticity cage from Step 43 loop fluxes."""
    fluxes = from_loop_fluxes(c1, c2, c3)
    om_x = np.zeros_like(grid.x)
    om_y = np.zeros_like(grid.x)
    om_z = np.zeros_like(grid.x)
    inv_sig2 = 1.0 / (sigma * sigma)
    n_seg = 48

    for ename, u_idx, v_idx in EDGE_DEFS:
        w_e = fluxes[ename]
        if abs(w_e) < 1e-14:
            continue
        va = TETRA_VERTS[u_idx]
        vb = TETRA_VERTS[v_idx]
        seg_vec = (vb - va) / n_seg
        t_step = w_e * seg_vec
        for k in range(n_seg):
            s = (k + 0.5) / n_seg
            p = va + s * (vb - va)
            dx = _wrapped_delta(grid.x, float(p[0]))
            dy = _wrapped_delta(grid.y, float(p[1]))
            dz = _wrapped_delta(grid.z, float(p[2]))
            gauss = np.exp(-(dx * dx + dy * dy + dz * dz) * inv_sig2)
            om_x += float(t_step[0]) * gauss
            om_y += float(t_step[1]) * gauss
            om_z += float(t_step[2]) * gauss

    omega_phys = np.stack([om_x, om_y, om_z], axis=0)
    return biot_savart_from_vorticity(grid, omega_phys, target_omega=target_omega)


def _orthonormal_perp_basis(t_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(t_hat, ref))) > 0.85:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = np.cross(t_hat, ref)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(t_hat, e1)
    e2 /= float(np.linalg.norm(e2))
    return e1, e2


def measure_k4_edge_fluxes(
    eval_grid: Grid3D,
    om64: np.ndarray,
    r_disk: float = 0.085,
    n_grid: int = 21,
) -> dict[str, Any]:
    """Sample signed vorticity flux integral_D (omega . t_hat) dA across each K4 edge midpoint."""
    N = eval_grid.N
    coords_1d = np.linspace(-r_disk, r_disk, n_grid)
    u_g, v_g = np.meshgrid(coords_1d, coords_1d, indexing="ij")
    disk_mask = (u_g * u_g + v_g * v_g) <= (r_disk * r_disk + 1e-15)
    du = (2.0 * r_disk) / (n_grid - 1)
    dA = du * du
    u_pts = u_g[disk_mask]
    v_pts = v_g[disk_mask]

    fluxes: dict[str, float] = {}
    for ename, u_idx, v_idx in EDGE_DEFS:
        va = TETRA_VERTS[u_idx]
        vb = TETRA_VERTS[v_idx]
        diff = vb - va
        t_hat = diff / float(np.linalg.norm(diff))
        e1, e2 = _orthonormal_perp_basis(t_hat)
        mid = 0.5 * (va + vb)
        pts = mid[None, :] + u_pts[:, None] * e1[None, :] + v_pts[:, None] * e2[None, :]
        idx_coords = (pts * N).T  # shape (3, n_disk_pts)
        wx = ndimage.map_coordinates(om64[0], idx_coords, order=1, mode="wrap")
        wy = ndimage.map_coordinates(om64[1], idx_coords, order=1, mode="wrap")
        wz = ndimage.map_coordinates(om64[2], idx_coords, order=1, mode="wrap")
        w_dot_t = wx * t_hat[0] + wy * t_hat[1] + wz * t_hat[2]
        fluxes[ename] = float(np.sum(w_dot_t) * dA)

    g01, g02, g03 = fluxes["g01"], fluxes["g02"], fluxes["g03"]
    g12, g13, g23 = fluxes["g12"], fluxes["g13"], fluxes["g23"]
    div0 = g01 + g02 + g03
    div1 = -g01 + g12 + g13
    div2 = -g02 - g12 + g23
    div3 = -g03 - g13 - g23
    abs_vals = [abs(v) for v in fluxes.values()]
    max_abs = max(abs_vals)
    min_abs = min(abs_vals)
    max_div = max(abs(div0), abs(div1), abs(div2), abs(div3))
    return {
        "fluxes": fluxes,
        "divs": {"div0": div0, "div1": div1, "div2": div2, "div3": div3},
        "sum_sq": float(sum(v * v for v in fluxes.values())),
        "max_abs": max_abs,
        "min_abs": min_abs,
        "min_over_max": min_abs / max(max_abs, 1e-30),
        "kirchhoff_rel_div": max_div / max(max_abs, 1e-30),
    }


# ==============================================================================
# MODULE 2: Node 1 Pre-Flight Gates
# ==============================================================================
def run_preflight_exp15(eval_grid: Grid3D, sigma: float = 0.036) -> dict[str, Any]:
    g48 = Grid3D(48)
    t0_data: dict[str, Any] = {}
    for sc, (c1, c2, c3) in SCENARIO_FLUXES.items():
        u0 = build_k4_tetrahedron_ic(g48, c1, c2, c3, sigma=sigma, target_omega=350.0)
        pu64 = pad_spectrum(g48, u0, eval_grid)
        om64 = ifft_norm(eval_grid, np.cross(eval_grid.ik, pu64, axis=0))
        om_abs = np.sqrt(np.sum(om64 * om64, axis=0))
        reeb_by_th = {
            f"{th:.2f}": extract_subcubic_reeb_graph(eval_grid, om_abs, thresh=th)
            for th in REEB_THRESHOLDS
        }
        ep = measure_k4_edge_fluxes(eval_grid, om64)
        t0_data[sc] = {"reeb_by_thresh": reeb_by_th, "edge_fluxes": ep}

    u124_r15 = t0_data["k4_unbalanced_124"]["reeb_by_thresh"]["0.15"]
    c211_r15 = t0_data["k4_compact_2m11"]["reeb_by_thresh"]["0.15"]
    b224_r15 = t0_data["k4_balanced_224"]["reeb_by_thresh"]["0.15"]

    assert u124_r15["k4_info"]["has_k4_minor"] and u124_r15["whittling_rung"] == 2, (
        f"Gate 1 failed: k4_unbalanced_124 at t=0 gave {u124_r15['whittling_label']}"
    )
    assert c211_r15["k4_info"]["has_k4_minor"] and c211_r15["whittling_rung"] == 2, (
        f"Gate 2 failed: k4_compact_2m11 at t=0 gave {c211_r15['whittling_label']}"
    )
    assert (not b224_r15["k4_info"]["has_k4_minor"]) and b224_r15["whittling_rung"] == 1, (
        f"Gate 3a failed: k4_balanced_224 at t=0 gave {b224_r15['whittling_label']}"
    )
    bal_flux = t0_data["k4_balanced_224"]["edge_fluxes"]
    g02_ratio = abs(bal_flux["fluxes"]["g02"]) / max(bal_flux["max_abs"], 1e-30)
    assert g02_ratio < 0.08, f"Gate 3b failed: balanced |g02|/max|g| = {g02_ratio:.4f}"

    u124_fl = t0_data["k4_unbalanced_124"]["edge_fluxes"]["fluxes"]
    expected_signs = {"g01": -1, "g02": 1, "g03": 1, "g12": 1, "g13": -1, "g23": 1}
    for ename, sgn in expected_signs.items():
        assert u124_fl[ename] * sgn > 0.0, (
            f"Gate 4 failed: k4_unbalanced_124 {ename}={u124_fl[ename]:.4f} expected sign {sgn}"
        )

    # Verify BSA-R compiler roundtrip on preflight record
    comp = BsaRHypercubeCompiler(
        axes=("scenario", "thresh", "has_k4", "rung"), name="exp15_preflight"
    )
    comp.register(
        LuaDynamicRecord(record_id="pre_0").add_cell(
            coords={
                "scenario": "k4_unbalanced_124",
                "thresh": "0.15",
                "has_k4": str(u124_r15["k4_info"]["has_k4_minor"]),
                "rung": str(u124_r15["whittling_rung"]),
            },
            weight=float(t0_data["k4_unbalanced_124"]["edge_fluxes"]["max_abs"]),
            cluster_id="pre_0",
        )
    )
    pre_slab = comp.compile_three_pass()
    pre_rows = BsaRHypercubeCompiler.pipe(pre_slab).filter_eq(has_k4="True").rows
    assert len(pre_rows) == 1 and len(pre_slab["rats_sha256"]) == 64

    return {
        "sigma": sigma,
        "balanced_g02_rel": g02_ratio,
        "preflight_bsar_rats_sha256": pre_slab["rats_sha256"],
        "t0_summaries": {
            sc: {
                "rung_by_thresh": {th: d["reeb_by_thresh"][th]["whittling_rung"] for th in ("0.15", "0.25", "0.40")},
                "has_k4_by_thresh": {th: d["reeb_by_thresh"][th]["k4_info"]["has_k4_minor"] for th in ("0.15", "0.25", "0.40")},
                "fluxes": d["edge_fluxes"]["fluxes"],
                "min_over_max": d["edge_fluxes"]["min_over_max"],
                "kirchhoff_rel_div": d["edge_fluxes"]["kirchhoff_rel_div"],
            }
            for sc, d in t0_data.items()
        },
    }


# ==============================================================================
# MODULE 3: 3D Evolution Runner + Multi-Threshold Reeb & K4/WQO Scanner
# ==============================================================================
def _scan_wqo_for_thresh(checkpoints: list[dict[str, Any]], th_key: str) -> dict[str, Any]:
    pairs = []
    drops = 0
    for i in range(len(checkpoints)):
        pi = checkpoints[i]["reeb"][th_key]["profile"]
        gi = checkpoints[i]["branches"]["gamma_max"]
        for j in range(i + 1, len(checkpoints)):
            pj = checkpoints[j]["reeb"][th_key]["profile"]
            gj = checkpoints[j]["branches"]["gamma_max"]
            if pi["v0"] <= pj["v0"] and pi["v1"] <= pj["v1"] and pi["v2"] <= pj["v2"] and pi["v3"] <= pj["v3"]:
                dropped = gj < gi
                if dropped:
                    drops += 1
                pairs.append({"i": i, "j": j, "gamma_i": gi, "gamma_j": gj, "gamma_dropped": dropped})
    return {"pair_count": len(pairs), "gamma_drop_count": drops, "pairs": pairs}


def run_scenario_exp15(
    grid: Grid3D,
    eval_grid: Grid3D,
    scenario: str,
    nu: float = 0.002,
    T: float = 0.18,
    n_samples: int = 8,
    cfl: float = 0.45,
    dt_max: float = 0.005,
    sigma: float = 0.036,
) -> dict[str, Any]:
    t0_wall = time.perf_counter()
    c1, c2, c3 = SCENARIO_FLUXES[scenario]
    u_hat = build_k4_tetrahedron_ic(grid, c1, c2, c3, sigma=sigma, target_omega=350.0)
    mode_coords = select_top_dstar_modes(grid, u_hat, d_star=D_STAR_PLATONIC)
    k2_visc = (TWO_PI ** 2) * nu * grid.k2

    s0 = spectral_scalars(grid, u_hat, nu=nu)
    E0 = s0["E"]
    prev_om = s0["Omega"]
    int_om = 0.0
    max_tail = s0["tail_enstrophy_frac"]

    sample_times = np.linspace(0.0, T, n_samples + 1)
    checkpoints: list[dict[str, Any]] = []
    frames: list[np.ndarray] = []

    def record_checkpoint(t_val: float, sc_dict: dict[str, float]) -> None:
        hilb = compute_hilbert_dimension(grid, u_hat)
        omega_hat = np.cross(grid.ik, u_hat, axis=0)
        l1_om = float(np.sum(grid.w_rfft * np.sqrt(np.sum(np.abs(omega_hat) ** 2, axis=0))))

        pu64 = pad_spectrum(grid, u_hat, eval_grid)
        om64 = ifft_norm(eval_grid, np.cross(eval_grid.ik, pu64, axis=0))
        om_abs = np.sqrt(np.sum(om64 * om64, axis=0))
        om_inf = float(np.max(om_abs))
        phi_coh = om_inf / max(l1_om, 1e-30)
        core_halo_ratio = om_inf / max(math.sqrt(max(sc_dict["Omega"], 1e-30)), 1e-30)

        branches = track_bsar_hilbert_branches(eval_grid, om64, om_abs, om_inf)
        edge_fl = measure_k4_edge_fluxes(eval_grid, om64)
        reeb_multi = {
            f"{th:.2f}": extract_subcubic_reeb_graph(eval_grid, om_abs, thresh=th)
            for th in REEB_THRESHOLDS
        }
        frames.append(extract_spectral_sphere_frames(grid, u_hat, mode_coords))

        checkpoints.append(
            {
                "step_idx": len(checkpoints),
                "t": t_val,
                "E": sc_dict["E"],
                "Omega": sc_dict["Omega"],
                "omega_inf": om_inf,
                "core_halo_ratio": core_halo_ratio,
                "phi_coh": phi_coh,
                "hilbert_dim": hilb,
                "branches": branches,
                "edge_fluxes": edge_fl,
                "reeb": reeb_multi,
            }
        )

    record_checkpoint(0.0, s0)

    next_idx = 1
    t = 0.0
    step = 0
    while t < T - 1e-13:
        u_phys = ifft_norm(grid, u_hat)
        u_inf = float(np.sqrt(np.max(np.sum(u_phys * u_phys, axis=0))))
        dt_cfl = cfl * (1.0 / grid.N) / max(u_inf, 1e-8)
        dt = min(dt_max, dt_cfl, T - t)
        if next_idx < len(sample_times) and t + dt > sample_times[next_idx]:
            dt = sample_times[next_idx] - t
        dt = max(dt, 1e-12)

        E_half = np.exp(-0.5 * k2_visc * dt)
        E_full = E_half * E_half
        k1 = rhs_real_ns(grid, u_hat)
        k2 = rhs_real_ns(grid, E_half * (u_hat + 0.5 * dt * k1))
        k3 = rhs_real_ns(grid, E_half * u_hat + 0.5 * dt * k2)
        k4 = rhs_real_ns(grid, E_full * u_hat + dt * E_half * k3)

        u_hat = E_full * (u_hat + (dt / 6.0) * k1) + (dt / 3.0) * E_half * (k2 + k3) + (dt / 6.0) * k4
        u_hat[:, ~grid.active] = 0.0 + 0.0j
        if step % 20 == 19:
            u_hat = enforce_real_divfree(grid, u_hat)

        t += dt
        step += 1

        sc = spectral_scalars(grid, u_hat, nu=nu)
        int_om += 0.5 * (prev_om + sc["Omega"]) * dt
        prev_om = sc["Omega"]
        if sc["tail_enstrophy_frac"] > max_tail:
            max_tail = sc["tail_enstrophy_frac"]

        if next_idx < len(sample_times) and abs(t - sample_times[next_idx]) <= 1e-11:
            record_checkpoint(t, sc)
            next_idx += 1

    u_hat = enforce_real_divfree(grid, u_hat)
    s_fin = spectral_scalars(grid, u_hat, nu=nu)
    leray_err = abs(s_fin["E"] + nu * int_om - E0) / max(E0, 1e-30)

    holonomy = compute_holonomy_series(frames)

    k4_step_counts = {
        f"{th:.2f}": sum(1 for c in checkpoints if c["reeb"][f"{th:.2f}"]["k4_info"]["has_k4_minor"])
        for th in REEB_THRESHOLDS
    }
    first_collapse_t = None
    for c in checkpoints[1:]:
        if not c["reeb"]["0.15"]["k4_info"]["has_k4_minor"]:
            first_collapse_t = c["t"]
            break

    k4_rec_pairs = []
    k4_rec_drops = 0
    for i in range(len(checkpoints)):
        if not checkpoints[i]["reeb"]["0.15"]["k4_info"]["has_k4_minor"]:
            continue
        gi = checkpoints[i]["branches"]["gamma_max"]
        for j in range(i + 1, len(checkpoints)):
            if not checkpoints[j]["reeb"]["0.15"]["k4_info"]["has_k4_minor"]:
                continue
            gj = checkpoints[j]["branches"]["gamma_max"]
            dropped = gj < gi
            if dropped:
                k4_rec_drops += 1
            k4_rec_pairs.append({"i": i, "j": j, "gamma_i": gi, "gamma_j": gj, "gamma_dropped": dropped})

    wqo_015 = _scan_wqo_for_thresh(checkpoints, "0.15")
    wqo_040 = _scan_wqo_for_thresh(checkpoints, "0.40")

    return {
        "scenario": scenario,
        "loop_fluxes": [c1, c2, c3],
        "N": grid.N,
        "nu": nu,
        "T": T,
        "steps": step,
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "leray_hopf_rel_err": leray_err,
        "max_tail_enstrophy_frac": max_tail,
        "k4_step_counts": k4_step_counts,
        "k4_first_collapse_t": first_collapse_t,
        "k4_recurring_pair_count": len(k4_rec_pairs),
        "k4_recurring_gamma_drop_count": k4_rec_drops,
        "wqo_015": {"pair_count": wqo_015["pair_count"], "gamma_drop_count": wqo_015["gamma_drop_count"]},
        "wqo_040": {"pair_count": wqo_040["pair_count"], "gamma_drop_count": wqo_040["gamma_drop_count"]},
        "max_core_halo_ratio": max(c["core_halo_ratio"] for c in checkpoints),
        "holonomy": holonomy,
        "checkpoints": checkpoints,
    }


# ==============================================================================
# MODULE 4: 4-Panel Dark Publication Figure
# ==============================================================================
def render_figure(report: dict[str, Any]) -> None:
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

    fig, axes = plt.subplots(2, 2, figsize=(16.2, 11.6), dpi=160)
    sw = report["sweep_N48_nu002"]
    res64 = report["verify_N64_nu002"]

    sc_styles = [
        ("k4_unbalanced_124", "Unbalanced (1,2,4) 48^3", "#f85149"),
        ("k4_balanced_224", "Wheatstone Balanced (2,2,4)", "#58a6ff"),
        ("k4_compact_2m11", "Compact Unbalanced (2,-1,1)", "#bc8cff"),
    ]

    # Panel 1: Multi-Threshold K4 Whittling Rung vs Time
    ax1 = axes[0, 0]
    for sk, lbl, col in sc_styles:
        cps = sw[sk]["checkpoints"]
        ts = [c["t"] for c in cps]
        rg15 = [c["reeb"]["0.15"]["whittling_rung"] for c in cps]
        rg25 = [c["reeb"]["0.25"]["whittling_rung"] for c in cps]
        ax1.plot(
            ts, rg15, "o-", color=col, lw=2.3, ms=5.5,
            label=f"{lbl} @0.15 (K4={sw[sk]['k4_step_counts']['0.15']}/9)",
        )
        ax1.plot(ts, rg25, "s--", color=col, lw=1.3, ms=4.0, alpha=0.65, label=f"{lbl} @0.25")

    cps64 = res64["checkpoints"]
    ax1.plot(
        [c["t"] for c in cps64],
        [c["reeb"]["0.15"]["whittling_rung"] for c in cps64],
        "D:", color="#ffffff", lw=1.6, ms=5.0, mfc="none",
        label=f"Unbalanced (1,2,4) 64^3 @0.15 (K4={res64['k4_step_counts']['0.15']}/9)",
    )
    ax1.set_yticks([0, 1, 2, 3])
    ax1.set_yticklabels(["0:Tree", "1:K4-free", "2:K4", "3:Nonplanar"], fontsize=8.5)
    ax1.set_ylim(-0.25, 3.35)
    ax1.set_title("Panel 1: Multi-Threshold Duffin K4 Whittling Rung vs Time", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("Physical Time t")
    ax1.set_ylabel("Whittling Rung")
    ax1.grid(True, alpha=0.5)
    ax1.legend(fontsize=7.3, loc="upper right", ncol=2)

    # Panel 2: Direct 6-Edge Kirchhoff Fluxes on k4_unbalanced_124 & Bridge Ratio
    ax2 = axes[0, 1]
    ax2_r = ax2.twinx()
    cps_u = sw["k4_unbalanced_124"]["checkpoints"]
    cps_b = sw["k4_balanced_224"]["checkpoints"]
    ts_u = [c["t"] for c in cps_u]
    edge_cols = {
        "g01": "#f85149",
        "g02": "#f0883e",
        "g03": "#d29922",
        "g12": "#3fb950",
        "g13": "#bc8cff",
        "g23": "#58a6ff",
    }
    for ename, _, _ in EDGE_DEFS:
        vals = [abs(c["edge_fluxes"]["fluxes"][ename]) for c in cps_u]
        ax2.plot(ts_u, vals, "o-", color=edge_cols[ename], lw=1.8, ms=4.2, label=f"|{ename}| (1,2,4)")
    ax2.plot(
        ts_u, [abs(c["edge_fluxes"]["fluxes"]["g02"]) for c in cps_b],
        "x--", color="#79c0ff", lw=1.8, ms=5.0, label="|g02| Balanced (2,2,4)",
    )
    ax2_r.plot(
        ts_u, [c["edge_fluxes"]["min_over_max"] for c in cps_u],
        "^:", color="#e6edf3", lw=1.7, ms=4.5, label="min|g|/max|g| (1,2,4)",
    )
    ax2.set_title("Panel 2: Direct 6-Edge Kirchhoff Bridge Fluxes |g_e(t)| & Bridge Ratio", fontsize=10.8, fontweight="bold")
    ax2.set_xlabel("Physical Time t")
    ax2.set_ylabel("Measured Midpoint Flux |Gamma_e(t)|")
    ax2_r.set_ylabel("Bridge Survival Ratio min|g| / max|g|")
    ax2.grid(True, alpha=0.5)
    h2, l2 = ax2.get_legend_handles_labels()
    h2r, l2r = ax2_r.get_legend_handles_labels()
    ax2.legend(h2 + h2r, l2 + l2r, fontsize=7.2, loc="upper right", ncol=2)

    # Panel 3: Max Branch Circulation Gamma_max/G0 & Core-Halo Concentration vs sqrt(109)
    ax3 = axes[1, 0]
    ax3_r = ax3.twinx()
    for sk, lbl, col in sc_styles:
        cps = sw[sk]["checkpoints"]
        ts = [c["t"] for c in cps]
        g0 = max(cps[0]["branches"]["gamma_max"], 1e-30)
        gn = [c["branches"]["gamma_max"] / g0 for c in cps]
        ch = [c["core_halo_ratio"] for c in cps]
        ax3.plot(
            ts, gn, "o-", color=col, lw=2.2, ms=4.8,
            label=f"{lbl}: Gamma/G0 (WQO drop={sw[sk]['wqo_015']['gamma_drop_count']}/{sw[sk]['wqo_015']['pair_count']})",
        )
        ax3_r.plot(ts, ch, "^--", color=col, lw=1.5, ms=4.5, alpha=0.80, label=f"{lbl}: Core-Halo")
    ax3_r.axhline(math.sqrt(D_STAR_PLATONIC), color="#ffa657", ls=":", lw=1.6, label=f"sqrt(D*)={math.sqrt(D_STAR_PLATONIC):.2f}")
    ax3.set_title("Panel 3: Circulation Gamma_max(t)/G0 (solid) & Core-Halo omega_inf/sqrt(Omega) (dashed)", fontsize=10.3, fontweight="bold")
    ax3.set_xlabel("Physical Time t")
    ax3.set_ylabel("Normalized Max Branch Circulation Gamma_max(t) / G0")
    ax3_r.set_ylabel("Core-Halo Concentration omega_inf / sqrt(Omega)")
    ax3.grid(True, alpha=0.5)
    h3, l3 = ax3.get_legend_handles_labels()
    h3r, l3r = ax3_r.get_legend_handles_labels()
    ax3.legend(h3 + h3r, l3 + l3r, fontsize=7.0, loc="lower left")

    # Panel 4: Plato's Key (D*=109) SO(6) Procrustes Triangle Holonomy & Hilbert Dimension D_Omega
    ax4 = axes[1, 1]
    ax4_r = ax4.twinx()
    for sk, lbl, col in sc_styles:
        cps = sw[sk]["checkpoints"]
        hol = sw[sk]["holonomy"]
        ts = [c["t"] for c in cps]
        d_om = [c["hilbert_dim"]["D_Omega"] for c in cps]
        t_tri = [cps[tr["triple"][1]]["t"] for tr in hol["consec_triples"]]
        ang_v = [tr["holonomy_deg"] for tr in hol["consec_triples"]]
        ax4.plot(
            t_tri, ang_v, "o-", color=col, lw=2.2, ms=4.8,
            label=f"{lbl}: Tri-Hol (mean={hol['mean_all_triples_deg']:.1f} deg)",
        )
        ax4_r.plot(
            ts, d_om, "s--", color=col, lw=1.5, ms=4.2, alpha=0.78,
            label=f"{lbl}: D_Omega (Phi_min={min(c['phi_coh'] for c in cps):.3f})",
        )
    ax4.set_title("Panel 4: Plato's Key (D*=109) SO(6) Tri-Holonomy (solid) & Active D_Omega (dashed)", fontsize=10.3, fontweight="bold")
    ax4.set_xlabel("Physical Time t")
    ax4.set_ylabel("SO(6) Triangle Closure Holonomy Angle (deg)")
    ax4_r.set_ylabel("Active Enstrophy Hilbert Dimension D_Omega(t)")
    ax4.grid(True, alpha=0.5)
    h4, l4 = ax4.get_legend_handles_labels()
    h4r, l4r = ax4_r.get_legend_handles_labels()
    ax4.legend(h4 + h4r, l4 + l4r, fontsize=7.0, loc="upper left")

    fig.suptitle(
        "Experiment #15: Kirchhoff K4 Unbalanced Tetrahedron (1,2,4) vs Wheatstone Control (2,2,4) & Procrustes Holonomy",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    fig.savefig(PNG_PATH, dpi=160)
    plt.close(fig)
    shutil.copy2(PNG_PATH, ARTIFACT_PNG_PATH)


# ==============================================================================
# MAIN RUNNER
# ==============================================================================
def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment #15: Kirchhoff K4 Unbalanced Tetrahedron vs Wheatstone Control ===")
    eval_grid = Grid3D(64)

    print("[1/4] Running Node 1 Pre-Flight Gates...")
    preflight = run_preflight_exp15(eval_grid, sigma=0.036)
    print(
        f"  PRE-FLIGHT PASS | bal_g02_rel={preflight['balanced_g02_rel']:.4f} "
        f"| RATS={preflight['preflight_bsar_rats_sha256'][:12]}"
    )

    g48 = Grid3D(48)
    scenarios = ["k4_unbalanced_124", "k4_balanced_224", "k4_compact_2m11"]
    sw_n48: dict[str, Any] = {}
    print("[2/4] Evolving 3 Tetrahedral Flows at N = 48^3, nu = 0.002, T = 0.18...")
    for sc in scenarios:
        res = run_scenario_exp15(g48, eval_grid, sc, nu=0.002, T=0.18, n_samples=8)
        sw_n48[sc] = res
        print(
            f"  [48^3] {sc:19s} | K4@0.15={res['k4_step_counts']['0.15']}/9 "
            f"| collapse_t={res['k4_first_collapse_t']} "
            f"| K4_rec_drop={res['k4_recurring_gamma_drop_count']}/{res['k4_recurring_pair_count']} "
            f"| WQO_drop@0.15={res['wqo_015']['gamma_drop_count']}/{res['wqo_015']['pair_count']} "
            f"| mean_hol={res['holonomy']['mean_all_triples_deg']:.1f}deg ({res['wall_sec']}s)"
        )

    print("[3/4] Evolving 64^3 Verification on 'k4_unbalanced_124' (nu = 0.002)...")
    g64 = Grid3D(64)
    res_64 = run_scenario_exp15(g64, eval_grid, "k4_unbalanced_124", nu=0.002, T=0.18, n_samples=8)
    print(
        f"  [64^3] k4_unbalanced_124   | K4@0.15={res_64['k4_step_counts']['0.15']}/9 "
        f"| collapse_t={res_64['k4_first_collapse_t']} "
        f"| K4_rec_drop={res_64['k4_recurring_gamma_drop_count']}/{res_64['k4_recurring_pair_count']} "
        f"| WQO_drop@0.15={res_64['wqo_015']['gamma_drop_count']}/{res_64['wqo_015']['pair_count']} "
        f"| mean_hol={res_64['holonomy']['mean_all_triples_deg']:.1f}deg ({res_64['wall_sec']}s)"
    )

    print("[4/4] Compiling BSA-R 3-Pass Hypercube & Running RPipe Audits...")
    compiler = BsaRHypercubeCompiler(
        axes=("scenario", "grid_n", "thresh", "has_k4", "rung"),
        name="exp15_k4_tetrahedron_cube",
    )
    all_runs = list(sw_n48.values()) + [res_64]
    for res in all_runs:
        sc = res["scenario"]
        gn = res["N"]
        for cp in res["checkpoints"]:
            for th_str in ("0.15", "0.25", "0.40"):
                rb = cp["reeb"][th_str]
                rid = f"{sc}_n{gn}_s{cp['step_idx']}_t{th_str}"
                rec = LuaDynamicRecord(record_id=rid)
                rec.set_attr("t", cp["t"]).set_attr("core_halo", cp["core_halo_ratio"])
                rec.add_cell(
                    coords={
                        "scenario": sc,
                        "grid_n": str(gn),
                        "thresh": th_str,
                        "has_k4": str(rb["k4_info"]["has_k4_minor"]),
                        "rung": str(rb["whittling_rung"]),
                    },
                    weight=float(max(cp["branches"]["gamma_max"], 0.0)),
                    cluster_id=rid,
                    payload={"betti_1": rb["betti_1"], "min_over_max": cp["edge_fluxes"]["min_over_max"]},
                )
                compiler.register(rec)

    slab = compiler.compile_three_pass()
    k4_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(has_k4="True").rows
    k4_rows_015 = BsaRHypercubeCompiler.pipe(slab).filter_eq(has_k4="True", thresh="0.15").rows
    expected_k4_total = sum(sum(r["k4_step_counts"].values()) for r in all_runs)
    expected_k4_015 = sum(r["k4_step_counts"]["0.15"] for r in all_runs)
    assert len(k4_rows) == expected_k4_total, f"RPipe K4 total mismatch: {len(k4_rows)} != {expected_k4_total}"
    assert len(k4_rows_015) == expected_k4_015, f"RPipe K4@0.15 mismatch: {len(k4_rows_015)} != {expected_k4_015}"

    max_leray_err = max(r["leray_hopf_rel_err"] for r in all_runs)
    assert max_leray_err < 1e-3, f"Leray error too high: {max_leray_err}"

    report = {
        "experiment": "Experiment #15: Kirchhoff K4 Unbalanced Tetrahedron vs Wheatstone Control",
        "attestation": "probabilistic_structural",
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        "preflight": preflight,
        "max_leray_hopf_rel_err": max_leray_err,
        "bsar_rats_sha256": slab["rats_sha256"],
        "bsar_k4_row_count": len(k4_rows),
        "bsar_k4_row_count_015": len(k4_rows_015),
        "sweep_N48_nu002": sw_n48,
        "verify_N64_nu002": res_64,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    render_figure(report)

    manifest = {
        "experiment": 15,
        "attestation": "probabilistic_structural",
        "all_ok": True,
        "max_leray_hopf_rel_err": max_leray_err,
        "bsar_rats_sha256": slab["rats_sha256"],
        "bsar_k4_row_count": len(k4_rows),
        "bsar_k4_row_count_015": len(k4_rows_015),
        "files": {
            "script": {"path": str(SCRIPT_PATH), "sha256": sha256_file(SCRIPT_PATH)},
            "report": {"path": str(REPORT_PATH), "sha256": sha256_file(REPORT_PATH)},
            "png": {"path": str(PNG_PATH), "sha256": sha256_file(PNG_PATH)},
            "artifact_png": {"path": str(ARTIFACT_PNG_PATH), "sha256": sha256_file(ARTIFACT_PNG_PATH)},
        },
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"DONE in {report['total_wall_sec']}s | bsar_RATS={slab['rats_sha256'][:12]} "
        f"| K4_rows={len(k4_rows)} (0.15:{len(k4_rows_015)}) | max_leray={max_leray_err:.2e}"
    )


if __name__ == "__main__":
    main()
