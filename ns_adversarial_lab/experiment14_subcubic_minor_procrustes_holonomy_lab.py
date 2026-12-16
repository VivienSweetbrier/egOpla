"""
Experiment #14: Live 3D Subcubic Vortex Reeb Graph (BSA-R RPipe), Duffin K4 /
Hadwiger Minor Whittling Ladder & Plato's Key Orthogonal Procrustes Holonomy.

Unifies:
  1. `bsar.hypercube` (BsaRHypercubeCompiler 3-pass + RPipe + hilbert_nd_to_d)
  2. `locus_solum.syllabus_of_errors` (betti_1_cyclomatic + Duffin K4 minor)
  3. Step 42 WQO SubcubicProfile (v0, v1, v2, v3) & Petersen / Hadwiger ladder
  4. `project-89/platonic_rotation` (D* = 109 shared spectral subspace, SO(6)
     Orthogonal Procrustes alignment det=+1, PAS, and triangle closure holonomy)

Runs 3 controlled 3D flows on T^3 (N = 48^3 -> Grid3D(64) eval, nu = 0.002, T = 0.18)
+ N = 64^3 verification on `trefoil_knot_bundle`:
  1. trefoil_knot_bundle    (knotted pair-of-pants cobordism)
  2. stf_figure8_fold       (2*Gamma folded hairpin adversary)
  3. corotating_twin_merger (untwisted co-rotating merger control)

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero modifications to
    bsar/hypercube.py, syllabus_of_errors.py, solver_3d.py, Lean modules, or Exps #1-#13.
"""

from __future__ import annotations

import itertools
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
from syllabus_of_errors import betti_1_cyclomatic  # noqa: E402

from experiment6_self_similar_hopf_lab import sha256_file  # noqa: E402
from experiment12_stretch_twist_fold_hydra_lab import (  # noqa: E402
    build_hydra_ic,
    compute_hilbert_dimension,
    track_bsar_hilbert_branches,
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

try:
    import networkx as nx  # type: ignore
    HAS_NX = hasattr(nx, "check_planarity")
except Exception:
    nx = None
    HAS_NX = False


LAB_DIR = BSAR_ROOT / "ns_adversarial_lab"
ARTIFACT_DIR = Path(
    r"C:\Users\Vivian\.gemini\antigravity\brain\e8ead93c-8128-4b1a-ae70-fa039e6dbda0"
)
SCRIPT_PATH = LAB_DIR / "experiment14_subcubic_minor_procrustes_holonomy_lab.py"
PNG_PATH = LAB_DIR / "experiment14_subcubic_minor_procrustes_holonomy.png"
ARTIFACT_PNG_PATH = ARTIFACT_DIR / "experiment14_subcubic_minor_procrustes_holonomy.png"
REPORT_PATH = LAB_DIR / "experiment14_report.json"
MANIFEST_PATH = LAB_DIR / "experiment14_manifest.json"

D_STAR_PLATONIC = 109  # From project-89/platonic_rotation (108 DoF on S^108)


# ==============================================================================
# MODULE 1: Duffin K4 / Hadwiger Whittling Ladder & Step 42 Subcubic Reeb Graph
# ==============================================================================
def has_duffin_k4_minor(nodes: set[int], edges: set[tuple[int, int]]) -> dict[str, Any]:
    """Exact Duffin (1965) K4-minor detector via iterative series-parallel reduction."""
    adj: dict[int, set[int]] = {u: set() for u in nodes}
    for u, v in edges:
        if u != v and u in adj and v in adj:
            adj[u].add(v)
            adj[v].add(u)

    changed = True
    while changed:
        changed = False
        for u in list(adj.keys()):
            if u not in adj:
                continue
            deg = len(adj[u])
            if deg <= 1:
                for w in list(adj[u]):
                    adj[w].discard(u)
                del adj[u]
                changed = True
            elif deg == 2:
                u1, u2 = tuple(adj[u])
                adj[u1].discard(u)
                adj[u2].discard(u)
                if u1 != u2:
                    adj[u1].add(u2)
                    adj[u2].add(u1)
                del adj[u]
                changed = True

    v_core = len(adj)
    e_core = sum(len(nbrs) for nbrs in adj.values()) // 2
    has_k4 = v_core >= 4

    nonplanar = False
    planarity_method = "euler_vcore"
    if has_k4 and v_core >= 5:
        if HAS_NX:
            G_nx = nx.Graph()
            G_nx.add_nodes_from(adj.keys())
            for u, nbrs in adj.items():
                for w in nbrs:
                    if u < w:
                        G_nx.add_edge(u, w)
            is_pl, _ = nx.check_planarity(G_nx)
            nonplanar = not bool(is_pl)
            planarity_method = "networkx_boyer_myrvold"
        else:
            nonplanar = e_core > 3 * v_core - 6

    return {
        "has_k4_minor": has_k4,
        "v_core": v_core,
        "e_core": e_core,
        "nonplanar": nonplanar,
        "planarity_method": planarity_method,
    }


def _periodic_2d_xy_label(slab_mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 3D slab (N x N x thickness) with 6-connectivity and periodic x,y stitching."""
    labels, n_raw = ndimage.label(slab_mask)
    if n_raw <= 1:
        return labels, n_raw

    parent = np.arange(n_raw + 1, dtype=np.int32)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for axis in (0, 1):  # periodic in x and y, NOT z across slab cuts
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = 0
        sl1[axis] = -1
        a0 = labels[tuple(sl0)]
        a1 = labels[tuple(sl1)]
        both = (a0 > 0) & (a1 > 0) & (a0 != a1)
        if np.any(both):
            for p0, p1 in np.unique(np.stack([a0[both], a1[both]], axis=1), axis=0):
                union(int(p0), int(p1))

    roots = np.array([0] + [find(i) for i in range(1, n_raw + 1)], dtype=np.int32)
    uniq = np.unique(roots[1:])
    remap = np.zeros(n_raw + 1, dtype=np.int32)
    for idx_new, r_old in enumerate(uniq, start=1):
        remap[roots == r_old] = idx_new
    return remap[labels], len(uniq)


def _raw_degrees_to_subcubic_profile(degrees: list[int]) -> dict[str, int]:
    """Resolve degree d >= 4 multi-junctions into (d - 2) trivalent pair-of-pants nodes."""
    v0 = v1 = v2 = v3 = 0
    for d in degrees:
        if d == 0:
            v0 += 1
        elif d == 1:
            v1 += 1
        elif d == 2:
            v2 += 1
        elif d == 3:
            v3 += 1
        else:
            v3 += d - 2
    return {
        "v0": v0,
        "v1": v1,
        "v2": v2,
        "v3": v3,
        "total_vertices": v0 + v1 + v2 + v3,
        "twice_edges": v1 + 2 * v2 + 3 * v3,
    }


def extract_subcubic_reeb_graph(
    eval_grid: Grid3D,
    om_abs: np.ndarray,
    thresh: float = 0.40,
    n_slabs: int = 16,
    min_slab_voxels: int = 6,
) -> dict[str, Any]:
    """Extract live periodic 16-slab Reeb skeleton, SubcubicProfile, Betti-1, and Duffin K4 ladder."""
    N = eval_grid.N
    assert N % n_slabs == 0
    slab_h = N // n_slabs
    om_inf = float(np.max(om_abs))
    core = om_abs >= thresh * max(om_inf, 1e-30)

    slab_labels: list[np.ndarray] = []
    slab_node_ids: list[dict[int, int]] = []
    nodes: set[int] = set()
    next_gid = 0

    for s in range(n_slabs):
        sub = core[:, :, s * slab_h : (s + 1) * slab_h]
        lbl, n_c = _periodic_2d_xy_label(sub)
        local_to_global: dict[int, int] = {}
        clean_lbl = np.zeros_like(lbl)
        for cid in range(1, n_c + 1):
            m = lbl == cid
            if int(np.count_nonzero(m)) < min_slab_voxels:
                continue
            gid = next_gid
            next_gid += 1
            nodes.add(gid)
            local_to_global[cid] = gid
            clean_lbl[m] = gid
        slab_labels.append(clean_lbl)
        slab_node_ids.append(local_to_global)

    edges: set[tuple[int, int]] = set()
    for s in range(n_slabs):
        s_next = (s + 1) % n_slabs
        top_slice = slab_labels[s][:, :, -1]
        bot_slice = slab_labels[s_next][:, :, 0]
        both = (top_slice > 0) & (bot_slice > 0)
        if np.any(both):
            pairs = np.unique(np.stack([top_slice[both], bot_slice[both]], axis=1), axis=0)
            for u_raw, v_raw in pairs:
                u, v = int(u_raw), int(v_raw)
                if u != v:
                    edges.add((min(u, v), max(u, v)))

    # Betti-1 via locus_solum.syllabus_of_errors.betti_1_cyclomatic
    str_nodes = {str(u) for u in nodes}
    str_adj: dict[str, list[str]] = {str(u): [] for u in nodes}
    deg_map: dict[int, int] = {u: 0 for u in nodes}
    for u, v in sorted(edges):
        str_adj[str(u)].append(str(v))
        deg_map[u] += 1
        deg_map[v] += 1

    betti_1 = int(betti_1_cyclomatic(str_nodes, str_adj))
    raw_degs = list(deg_map.values())
    assert sum(raw_degs) == 2 * len(edges), (
        f"Raw handshaking mismatch: {sum(raw_degs)} != {2 * len(edges)}"
    )
    n_internal_edges = sum(max(d - 3, 0) for d in raw_degs)
    profile = _raw_degrees_to_subcubic_profile(raw_degs)
    assert profile["twice_edges"] == 2 * (len(edges) + n_internal_edges), (
        f"Resolved handshaking mismatch: {profile['twice_edges']} != {2 * (len(edges) + n_internal_edges)}"
    )

    k4_info = has_duffin_k4_minor(nodes, edges)
    if k4_info["nonplanar"]:
        rung = 3
        rung_label = "NONPLANAR_K5_K33"
    elif k4_info["has_k4_minor"]:
        rung = 2
        rung_label = "PLANAR_WITH_K4"
    elif betti_1 > 0:
        rung = 1
        rung_label = "SERIES_PARALLEL_K4_FREE"
    else:
        rung = 0
        rung_label = "TREE_FOREST"

    return {
        "n_raw_nodes": len(nodes),
        "n_edges": len(edges),
        "betti_1": betti_1,
        "profile": profile,
        "k4_info": k4_info,
        "whittling_rung": rung,
        "whittling_label": rung_label,
    }


# ==============================================================================
# MODULE 2: Plato's Key (D* = 109) SO(6) Procrustes & Triangle-Closure Holonomy
# ==============================================================================
def select_top_dstar_modes(grid: Grid3D, u_hat: np.ndarray, d_star: int = D_STAR_PLATONIC) -> np.ndarray:
    """Select fixed top-D* active wavevectors ranked by spectral enstrophy k^2 |u_hat|^2."""
    omega_hat = np.cross(grid.ik, u_hat, axis=0)
    om2_mode = grid.w_rfft * np.sum(np.abs(omega_hat) ** 2, axis=0)
    mask = grid.active
    coords = np.argwhere(mask)
    weights = om2_mode[mask]
    top_idx = np.argsort(weights)[::-1][:d_star]
    return coords[top_idx]  # shape (d_star, 3)


def extract_spectral_sphere_frames(
    grid: Grid3D, u_hat: np.ndarray, mode_coords: np.ndarray
) -> np.ndarray:
    """Extract (D*, 6) matrix of unit-norm 6D vorticity vectors in S^5."""
    omega_hat = np.cross(grid.ik, u_hat, axis=0)
    ix, iy, iz = mode_coords[:, 0], mode_coords[:, 1], mode_coords[:, 2]
    vals = omega_hat[:, ix, iy, iz].T  # (D*, 3) complex
    mat = np.concatenate([np.real(vals), np.imag(vals)], axis=1)  # (D*, 6)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-30)


def fit_procrustes_so(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, float]:
    """Closed-form SO(6) Orthogonal Procrustes (A @ R ~ B, det(R) = +1) & PAS score."""
    M = A.T @ B
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U_fix = U.copy()
        U_fix[:, -1] *= -1.0
        R = U_fix @ Vt
    aligned = A @ R
    pas = float(np.mean(np.sum(aligned * B, axis=1)))
    return R, pas


def so_geodesic_angle_deg(Q: np.ndarray) -> float:
    """Riemannian geodesic angle sqrt(0.5 * sum(theta_j^2)) in degrees for Q in SO(d)."""
    eigs = np.linalg.eigvals(Q)
    angs = np.angle(eigs)
    return float(math.degrees(math.sqrt(0.5 * float(np.sum(angs * angs)))))


def compute_holonomy_series(frames: list[np.ndarray]) -> dict[str, Any]:
    """Compute pairwise SO(6) Procrustes PAS and triangle-closure holonomy across checkpoints."""
    K = len(frames)
    R_map: dict[tuple[int, int], np.ndarray] = {}
    pas_map: dict[tuple[int, int], float] = {}
    for i in range(K):
        for j in range(i + 1, K):
            R_ij, pas_ij = fit_procrustes_so(frames[i], frames[j])
            R_map[(i, j)] = R_ij
            pas_map[(i, j)] = pas_ij

    consec_steps = []
    for k in range(K - 1):
        consec_steps.append(
            {
                "k0": k,
                "k1": k + 1,
                "pas": pas_map[(k, k + 1)],
            }
        )

    consec_triples = []
    for k in range(K - 2):
        Rab = R_map[(k, k + 1)]
        Rbc = R_map[(k + 1, k + 2)]
        Rac = R_map[(k, k + 2)]
        Q = Rab @ Rbc @ Rac.T
        res = float(np.linalg.norm(Rab @ Rbc - Rac, ord="fro") / math.sqrt(6.0))
        deg = so_geodesic_angle_deg(Q)
        consec_triples.append(
            {
                "triple": [k, k + 1, k + 2],
                "holonomy_res": res,
                "holonomy_deg": deg,
                "pas_ac": pas_map[(k, k + 2)],
            }
        )

    all_triples_res = []
    all_triples_deg = []
    for a, b, c in itertools.combinations(range(K), 3):
        Rab = R_map[(a, b)]
        Rbc = R_map[(b, c)]
        Rac = R_map[(a, c)]
        all_triples_res.append(float(np.linalg.norm(Rab @ Rbc - Rac, ord="fro") / math.sqrt(6.0)))
        all_triples_deg.append(so_geodesic_angle_deg(Rab @ Rbc @ Rac.T))

    return {
        "consec_steps": consec_steps,
        "consec_triples": consec_triples,
        "mean_all_triples_res": float(np.mean(all_triples_res)) if all_triples_res else 0.0,
        "mean_all_triples_deg": float(np.mean(all_triples_deg)) if all_triples_deg else 0.0,
        "max_all_triples_res": float(np.max(all_triples_res)) if all_triples_res else 0.0,
        "max_all_triples_deg": float(np.max(all_triples_deg)) if all_triples_deg else 0.0,
    }


# ==============================================================================
# MODULE 3: Node 1 Pre-Flight Gates
# ==============================================================================
def run_preflight_exp14(eval_grid: Grid3D) -> dict[str, Any]:
    # Gate 1: Exact Duffin K4 minor detector calibration
    tree_res = has_duffin_k4_minor({0, 1, 2, 3, 4}, {(0, 1), (1, 2), (2, 3), (3, 4)})
    c5_res = has_duffin_k4_minor({0, 1, 2, 3, 4}, {(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)})
    k4me_res = has_duffin_k4_minor({0, 1, 2, 3}, {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)})
    k4_res = has_duffin_k4_minor({0, 1, 2, 3}, set(itertools.combinations(range(4), 2)))
    k5_res = has_duffin_k4_minor(set(range(5)), set(itertools.combinations(range(5), 2)))
    k33_edges = {(u, v) for u in (0, 1, 2) for v in (3, 4, 5)}
    k33_res = has_duffin_k4_minor(set(range(6)), k33_edges)
    pet_edges = (
        {(i, (i + 1) % 5) for i in range(5)}
        | {(i + 5, ((i + 2) % 5) + 5) for i in range(5)}
        | {(i, i + 5) for i in range(5)}
    )
    pet_res = has_duffin_k4_minor(set(range(10)), pet_edges)

    assert not tree_res["has_k4_minor"]
    assert not c5_res["has_k4_minor"]
    assert not k4me_res["has_k4_minor"]
    assert k4_res["has_k4_minor"] and not k4_res["nonplanar"]
    assert k5_res["has_k4_minor"] and k5_res["nonplanar"]
    assert k33_res["has_k4_minor"] and k33_res["nonplanar"]
    assert pet_res["has_k4_minor"] and pet_res["nonplanar"] and pet_res["v_core"] == 10 and pet_res["e_core"] == 15

    # Gate 2: Exact SO(6) Procrustes & triangle closure holonomy calibration
    rng = np.random.default_rng(109)
    X0 = rng.standard_normal((D_STAR_PLATONIC, 6))
    X0 /= np.linalg.norm(X0, axis=1, keepdims=True)
    Q1, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    if np.linalg.det(Q1) < 0:
        Q1[:, -1] *= -1
    Q2, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    if np.linalg.det(Q2) < 0:
        Q2[:, -1] *= -1
    X1 = X0 @ Q1
    X2 = X1 @ Q2
    hol_rigid = compute_holonomy_series([X0, X1, X2])
    rigid_res = hol_rigid["consec_triples"][0]["holonomy_res"]
    rigid_pas = hol_rigid["consec_steps"][0]["pas"]
    assert abs(rigid_pas - 1.0) < 1e-12, f"Rigid PAS failed: {rigid_pas}"
    assert rigid_res < 1e-12, f"Rigid holonomy failed: {rigid_res}"

    X_rand1 = rng.standard_normal((D_STAR_PLATONIC, 6))
    X_rand1 /= np.linalg.norm(X_rand1, axis=1, keepdims=True)
    X_rand2 = rng.standard_normal((D_STAR_PLATONIC, 6))
    X_rand2 /= np.linalg.norm(X_rand2, axis=1, keepdims=True)
    hol_rand = compute_holonomy_series([X0, X_rand1, X_rand2])
    rand_res = hol_rand["consec_triples"][0]["holonomy_res"]
    assert rand_res > 0.25, f"Random holonomy unexpectedly tiny: {rand_res}"

    # Gate 3: BsaRHypercubeCompiler + RPipe + Live Reeb handshaking check
    g48 = Grid3D(48)
    u0 = build_hydra_ic(g48, "trefoil_knot_bundle", target_omega=350.0)
    pu64 = pad_spectrum(g48, u0, eval_grid)
    om64 = ifft_norm(eval_grid, np.cross(eval_grid.ik, pu64, axis=0))
    om_abs = np.sqrt(np.sum(om64 * om64, axis=0))
    reeb0 = extract_subcubic_reeb_graph(eval_grid, om_abs)
    assert reeb0["profile"]["twice_edges"] % 2 == 0

    comp = BsaRHypercubeCompiler(axes=("scenario", "has_k4"), name="preflight_cube")
    rec = LuaDynamicRecord(record_id="test_0").add_cell(
        coords={"scenario": "trefoil", "has_k4": str(reeb0["k4_info"]["has_k4_minor"])},
        weight=1.0,
        cluster_id="test_0",
    )
    comp.register(rec)
    slab = comp.compile_three_pass()
    rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(scenario="trefoil").rows
    assert len(rows) == 1 and len(slab["rats_sha256"]) == 64

    return {
        "duffin_tree_k4": tree_res["has_k4_minor"],
        "duffin_k4me_k4": k4me_res["has_k4_minor"],
        "duffin_k4_k4": k4_res["has_k4_minor"],
        "duffin_k5_nonplanar": k5_res["nonplanar"],
        "duffin_petersen": pet_res,
        "procrustes_rigid_pas": rigid_pas,
        "procrustes_rigid_holonomy_res": rigid_res,
        "procrustes_random_holonomy_res": rand_res,
        "preflight_bsar_rats_sha256": slab["rats_sha256"],
        "trefoil_t0_reeb": reeb0,
    }


# ==============================================================================
# MODULE 4: 3D Evolution Runner + Step 42 WQO Pair Scanner
# ==============================================================================
def run_scenario_exp14(
    grid: Grid3D,
    eval_grid: Grid3D,
    scenario: str,
    nu: float = 0.002,
    T: float = 0.18,
    n_samples: int = 8,
    cfl: float = 0.45,
    dt_max: float = 0.005,
) -> dict[str, Any]:
    t0_wall = time.perf_counter()
    u_hat = build_hydra_ic(grid, scenario, target_omega=350.0)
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

        branches = track_bsar_hilbert_branches(eval_grid, om64, om_abs, om_inf)
        reeb = extract_subcubic_reeb_graph(eval_grid, om_abs)
        frames.append(extract_spectral_sphere_frames(grid, u_hat, mode_coords))

        checkpoints.append(
            {
                "step_idx": len(checkpoints),
                "t": t_val,
                "E": sc_dict["E"],
                "Omega": sc_dict["Omega"],
                "omega_inf": om_inf,
                "phi_coh": phi_coh,
                "hilbert_dim": hilb,
                "branches": branches,
                "reeb": reeb,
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

    # Scan Step 42 Dickson WQO SubcubicProfile recurrence pairs: p(t_i) <= p(t_j)
    wqo_pairs = []
    wqo_with_gamma_drop = 0
    for i in range(len(checkpoints)):
        pi = checkpoints[i]["reeb"]["profile"]
        gi = checkpoints[i]["branches"]["gamma_max"]
        for j in range(i + 1, len(checkpoints)):
            pj = checkpoints[j]["reeb"]["profile"]
            gj = checkpoints[j]["branches"]["gamma_max"]
            if pi["v0"] <= pj["v0"] and pi["v1"] <= pj["v1"] and pi["v2"] <= pj["v2"] and pi["v3"] <= pj["v3"]:
                dropped = gj < gi
                if dropped:
                    wqo_with_gamma_drop += 1
                wqo_pairs.append({"i": i, "j": j, "gamma_i": gi, "gamma_j": gj, "gamma_dropped": dropped})

    return {
        "scenario": scenario,
        "N": grid.N,
        "nu": nu,
        "T": T,
        "steps": step,
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "leray_hopf_rel_err": leray_err,
        "max_tail_enstrophy_frac": max_tail,
        "max_betti_1": max(c["reeb"]["betti_1"] for c in checkpoints),
        "max_rung": max(c["reeb"]["whittling_rung"] for c in checkpoints),
        "k4_step_count": sum(1 for c in checkpoints if c["reeb"]["k4_info"]["has_k4_minor"]),
        "max_v3_saddles": max(c["reeb"]["profile"]["v3"] for c in checkpoints),
        "wqo_profile_pair_count": len(wqo_pairs),
        "wqo_with_gamma_drop_count": wqo_with_gamma_drop,
        "wqo_pairs": wqo_pairs,
        "holonomy": holonomy,
        "checkpoints": checkpoints,
    }


# ==============================================================================
# MODULE 5: 4-Panel Dark Publication Figure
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

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.4), dpi=160)
    sw = report["sweep_N48_nu002"]
    res64 = report["verify_N64_nu002"]

    sc_styles = [
        ("trefoil_knot_bundle", "Trefoil (2,3) Knot", "#bc8cff"),
        ("stf_figure8_fold", "STF Figure-8 Fold (2*Gamma)", "#f0883e"),
        ("corotating_twin_merger", "Co-Rotating Twin Merger", "#58a6ff"),
    ]

    # Panel 1: Reeb Betti-1 (solid) & Forbidden-Minor Whittling Rung (markers/dashed)
    ax1 = axes[0, 0]
    ax1_r = ax1.twinx()
    for sk, lbl, col in sc_styles:
        cps = sw[sk]["checkpoints"]
        ts = [c["t"] for c in cps]
        b1 = [c["reeb"]["betti_1"] for c in cps]
        rg = [c["reeb"]["whittling_rung"] for c in cps]
        ax1.plot(ts, b1, "o-", color=col, lw=2.3, ms=5.0, label=f"{lbl}: Betti-1 (max={max(b1)})")
        ax1_r.plot(ts, rg, "s--", color=col, lw=1.5, ms=4.5, alpha=0.80, label=f"{lbl}: Rung")
    cps64 = res64["checkpoints"]
    ax1.plot(
        [c["t"] for c in cps64],
        [c["reeb"]["betti_1"] for c in cps64],
        "D", color="#ffffff", ms=5.0, mfc="none", lw=1.3,
        label="Trefoil 64^3 Betti-1",
    )
    ax1_r.set_yticks([0, 1, 2, 3])
    ax1_r.set_yticklabels(["0:Tree", "1:K4-free", "2:K4", "3:Nonplanar"], fontsize=8.0)
    ax1_r.set_ylim(-0.3, 3.4)
    ax1.set_title("Panel 1: Live Reeb Betti-1 (solid) & Duffin/Hadwiger Whittling Rung (dashed)", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("Physical Time t")
    ax1.set_ylabel("Reeb Loop Complexity Betti-1")
    ax1.grid(True, alpha=0.5)
    h1, l1 = ax1.get_legend_handles_labels()
    ax1.legend(h1, l1, fontsize=7.6, loc="upper left")

    # Panel 2: Step 42 Subcubic Saddle Count v3(t) & Circulation Drop Gamma_max/G0
    ax2 = axes[0, 1]
    ax2_r = ax2.twinx()
    for sk, lbl, col in sc_styles:
        cps = sw[sk]["checkpoints"]
        ts = [c["t"] for c in cps]
        v3 = [c["reeb"]["profile"]["v3"] for c in cps]
        g0 = max(cps[0]["branches"]["gamma_max"], 1e-30)
        gn = [c["branches"]["gamma_max"] / g0 for c in cps]
        ax2.plot(
            ts, v3, "o-", color=col, lw=2.3, ms=5.0,
            label=f"{lbl}: v3 saddles (WQO drop={sw[sk]['wqo_with_gamma_drop_count']}/{sw[sk]['wqo_profile_pair_count']})",
        )
        ax2_r.plot(ts, gn, "^--", color=col, lw=1.6, ms=4.5, alpha=0.82)
    ax2.set_title("Panel 2: Step 42 Trivalent Saddles v3(t) (solid) vs Gamma_max(t)/G0 (dashed)", fontsize=10.8, fontweight="bold")
    ax2.set_xlabel("Physical Time t")
    ax2.set_ylabel("Pair-of-Pants Trivalent Vertices v3")
    ax2_r.set_ylabel("Max Branch Circulation Gamma_max(t) / G0")
    ax2.grid(True, alpha=0.5)
    ax2.legend(fontsize=7.6, loc="upper left")

    # Panel 3: Plato's Key (D*=109) Procrustes Consecutive PAS & Triangle Holonomy Angle
    ax3 = axes[1, 0]
    ax3_r = ax3.twinx()
    for sk, lbl, col in sc_styles:
        cps = sw[sk]["checkpoints"]
        hol = sw[sk]["holonomy"]
        t_mid = [0.5 * (cps[s["k0"]]["t"] + cps[s["k1"]]["t"]) for s in hol["consec_steps"]]
        pas_v = [s["pas"] for s in hol["consec_steps"]]
        t_tri = [cps[tr["triple"][1]]["t"] for tr in hol["consec_triples"]]
        ang_v = [tr["holonomy_deg"] for tr in hol["consec_triples"]]
        ax3.plot(t_mid, pas_v, "o-", color=col, lw=2.2, ms=4.8, label=f"{lbl}: PAS(k->k+1)")
        ax3_r.plot(
            t_tri, ang_v, "x--", color=col, lw=1.7, ms=5.5, alpha=0.88,
            label=f"{lbl}: Tri-Holonomy (mean={hol['mean_all_triples_deg']:.1f} deg)",
        )
    ax3.set_title("Panel 3: Plato's Key (D*=109) SO(6) Procrustes PAS (solid) & Holonomy (dashed)", fontsize=10.5, fontweight="bold")
    ax3.set_xlabel("Physical Time t")
    ax3.set_ylabel("Consecutive Phase-Alignment Score (PAS)")
    ax3_r.set_ylabel("Triangle Closure Holonomy Angle (deg)")
    ax3.grid(True, alpha=0.5)
    h3, l3 = ax3.get_legend_handles_labels()
    h3r, l3r = ax3_r.get_legend_handles_labels()
    ax3.legend(h3 + h3r, l3 + l3r, fontsize=7.1, loc="lower left")

    # Panel 4: Consecutive Triple Holonomy Residual vs Step 41 Phi_coh & K4 Rung
    ax4 = axes[1, 1]
    for sk, lbl, col in sc_styles:
        cps = sw[sk]["checkpoints"]
        hol = sw[sk]["holonomy"]
        x_hol = [tr["holonomy_res"] for tr in hol["consec_triples"]]
        y_phi = [cps[tr["triple"][1]]["phi_coh"] for tr in hol["consec_triples"]]
        rungs = [cps[tr["triple"][1]]["reeb"]["whittling_rung"] for tr in hol["consec_triples"]]
        ax4.plot(x_hol, y_phi, "-", color=col, lw=1.4, alpha=0.6)
        for xh, yp, rg in zip(x_hol, y_phi, rungs):
            mk = "*" if rg >= 2 else "o"
            sz = 135 if rg >= 2 else 65
            ax4.scatter([xh], [yp], color=col, marker=mk, s=sz, edgecolors="#e6edf3", linewidths=0.7, zorder=4)
        ax4.scatter([], [], color=col, marker="o", s=65, label=f"{lbl} (K4-free: o, K4/NP: *)")
    ax4.set_title("Panel 4: Step 41 PDS Coherence Phi_coh vs Triangle Holonomy Residual", fontsize=10.8, fontweight="bold")
    ax4.set_xlabel("SO(6) Procrustes Triangle Closure Residual ||R_ab R_bc - R_ac||_F / sqrt(6)")
    ax4.set_ylabel("Fourier Phase Coherence Phi_coh")
    ax4.grid(True, alpha=0.5)
    ax4.legend(fontsize=7.8, loc="upper right")

    fig.suptitle(
        "Experiment #14: Live Subcubic Reeb Minor Whittling (BSA-R RPipe + Duffin K4) & Plato's Key Holonomy",
        fontsize=13.4,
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
    print("=== Experiment #14: Subcubic Reeb Graph, Duffin K4 Whittling & Plato's Key Holonomy ===")
    eval_grid = Grid3D(64)

    print("[1/4] Running Node 1 Pre-Flight Gates...")
    preflight = run_preflight_exp14(eval_grid)
    print(
        f"  PRE-FLIGHT PASS | Duffin Petersen V={preflight['duffin_petersen']['v_core']},E={preflight['duffin_petersen']['e_core']} "
        f"| Rigid PAS={preflight['procrustes_rigid_pas']:.6f}, hol={preflight['procrustes_rigid_holonomy_res']:.2e} "
        f"| Rand hol={preflight['procrustes_random_holonomy_res']:.3f} "
        f"| BSA-R RATS={preflight['preflight_bsar_rats_sha256'][:12]}"
    )

    g48 = Grid3D(48)
    scenarios = ["trefoil_knot_bundle", "stf_figure8_fold", "corotating_twin_merger"]
    sw_n48: dict[str, Any] = {}
    print("[2/4] Evolving 3 Flows at N = 48^3, nu = 0.002, T = 0.18...")
    for sc in scenarios:
        res = run_scenario_exp14(g48, eval_grid, sc, nu=0.002, T=0.18, n_samples=8)
        sw_n48[sc] = res
        print(
            f"  [48^3] {sc:24s} | max_b1={res['max_betti_1']:2d} | max_rung={res['max_rung']} "
            f"| k4_steps={res['k4_step_count']}/9 | v3_max={res['max_v3_saddles']:2d} "
            f"| WQO_drop={res['wqo_with_gamma_drop_count']}/{res['wqo_profile_pair_count']} "
            f"| mean_hol={res['holonomy']['mean_all_triples_deg']:.1f}deg ({res['wall_sec']}s)"
        )

    print("[3/4] Evolving 64^3 Verification on 'trefoil_knot_bundle' (nu = 0.002)...")
    g64 = Grid3D(64)
    res_64 = run_scenario_exp14(g64, eval_grid, "trefoil_knot_bundle", nu=0.002, T=0.18, n_samples=8)
    print(
        f"  [64^3] trefoil_knot_bundle      | max_b1={res_64['max_betti_1']:2d} | max_rung={res_64['max_rung']} "
        f"| k4_steps={res_64['k4_step_count']}/9 | WQO_drop={res_64['wqo_with_gamma_drop_count']}/{res_64['wqo_profile_pair_count']} "
        f"| mean_hol={res_64['holonomy']['mean_all_triples_deg']:.1f}deg ({res_64['wall_sec']}s)"
    )

    # Compile full BSA-R 3-Pass Hypercube across all 48^3 checkpoints and query via RPipe
    print("[4/4] Compiling BSA-R 3-Pass Hypercube & Running RPipe Audits...")
    compiler = BsaRHypercubeCompiler(
        axes=("scenario", "rung_label", "has_k4"), name="exp14_vortex_cobordism_cube"
    )
    for sc, res in sw_n48.items():
        for cp in res["checkpoints"]:
            rid = f"{sc}_s{cp['step_idx']}"
            rec = LuaDynamicRecord(record_id=rid)
            rec.set_attr("t", cp["t"]).set_attr("betti_1", cp["reeb"]["betti_1"])
            rec.add_cell(
                coords={
                    "scenario": sc,
                    "rung_label": cp["reeb"]["whittling_label"],
                    "has_k4": str(cp["reeb"]["k4_info"]["has_k4_minor"]),
                },
                weight=float(max(cp["branches"]["gamma_max"], 0.0)),
                cluster_id=rid,
                payload={"v3": cp["reeb"]["profile"]["v3"], "phi_coh": cp["phi_coh"]},
            )
            compiler.register(rec)

    slab = compiler.compile_three_pass()
    k4_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(has_k4="True").rows
    rollup_sc = BsaRHypercubeCompiler.pipe(slab).rollup_slice(["scenario"]).rows

    all_runs = list(sw_n48.values()) + [res_64]
    max_leray_err = max(r["leray_hopf_rel_err"] for r in all_runs)
    assert max_leray_err < 1e-3, f"Leray error too high: {max_leray_err}"

    report = {
        "experiment": "Experiment #14: Subcubic Reeb Graph, Duffin K4 Whittling & Plato's Key Holonomy",
        "attestation": "probabilistic_structural",
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        "has_networkx": HAS_NX,
        "preflight": preflight,
        "max_leray_hopf_rel_err": max_leray_err,
        "bsar_rats_sha256": slab["rats_sha256"],
        "bsar_k4_row_count": len(k4_rows),
        "bsar_rollup_by_scenario": rollup_sc,
        "sweep_N48_nu002": sw_n48,
        "verify_N64_nu002": res_64,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    render_figure(report)

    manifest = {
        "experiment": 14,
        "attestation": "probabilistic_structural",
        "all_ok": True,
        "max_leray_hopf_rel_err": max_leray_err,
        "bsar_rats_sha256": slab["rats_sha256"],
        "bsar_k4_row_count": len(k4_rows),
        "files": {
            "script": {"path": str(SCRIPT_PATH), "sha256": sha256_file(SCRIPT_PATH)},
            "report": {"path": str(REPORT_PATH), "sha256": sha256_file(REPORT_PATH)},
            "png": {"path": str(PNG_PATH), "sha256": sha256_file(PNG_PATH)},
            "artifact_png": {
                "path": str(ARTIFACT_PNG_PATH),
                "sha256": sha256_file(ARTIFACT_PNG_PATH),
            },
        },
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"DONE in {report['total_wall_sec']}s | bsar_RATS={slab['rats_sha256'][:12]} "
        f"| K4_rows={len(k4_rows)} | max_leray={max_leray_err:.2e}"
    )


if __name__ == "__main__":
    main()
