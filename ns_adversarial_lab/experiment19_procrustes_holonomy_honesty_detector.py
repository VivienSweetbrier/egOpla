"""
Experiment #19: Live SO(d) / O(d) Procrustes Triangle-Closure Holonomy Honesty Detector.

Applies Step 48 (`HonestyAsRelationCechCocycleAndGoombaObstruction.lean`) and Step 43
(`KirchhoffK4WheatstoneBridgeAndProcrustesHolonomyObstruction.lean`) directly to
multi-context representations, reasoning graphs, Project Egöpla O(3)/SO(6) fluid
transitions, and real workspace Lean docstring embeddings:
  1. honest_plato109_multimodel        : d=109, 4 aligned contexts -> zero holonomy
  2. goomba_reflectZ_hidden_axis       : d=3, Step 48 goombaTriangle (D_F=4, det=-1, delta=2)
  3. reasoning_graph_equivocation_plato109 : d=109, 5 contexts, PR isolated #1 / 10 triangles
  4. fluid_to_reasoning_bridge_egoepla : d=6, Step 46 O(3)/SO(6) periodic vs. broken cascade
  5. workspace_corpus_semantic_graph   : d=32 deterministic TF-IDF+SVD on real Lean corpus
  + Plato's Key d=109 Noise vs. Hidden-Axis Equivocation Separation Sweep

Strict Node 0 / Node 1 / Node 2 Compliance:
  - Additive only inside bsa-r/ns_adversarial_lab/. Zero edits to Lean files,
    prior Experiments #1-#18, solver_3d.py, bsar/hypercube.py, or egoepla/.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_FILE = Path(__file__).resolve()
LAB_DIR = THIS_FILE.parent
BSAR_ROOT = LAB_DIR.parent
LEAN_MOD_DIR = BSAR_ROOT / "lean_continuum" / "NavierStokesContinuum"
ARTIFACT_DIR = Path(
    r"C:\Users\Vivian\.gemini\antigravity\brain\e8ead93c-8128-4b1a-ae70-fa039e6dbda0"
)

if str(BSAR_ROOT) not in sys.path:
    sys.path.insert(0, str(BSAR_ROOT))

from bsar.hypercube import BsaRHypercubeCompiler, LuaDynamicRecord  # noqa: E402
from experiment6_self_similar_hopf_lab import sha256_file  # noqa: E402

REPORT_PATH = LAB_DIR / "experiment19_report.json"
MANIFEST_PATH = LAB_DIR / "experiment19_manifest.json"
FIG_LAB_PATH = LAB_DIR / "experiment19_procrustes_holonomy_honesty_detector.png"
FIG_ART_PATH = ARTIFACT_DIR / "experiment19_procrustes_holonomy_honesty_detector.png"


def random_orthogonal(d: int, rng: np.random.Generator, proper_so: bool = True) -> np.ndarray:
    """Sample a random orthogonal matrix Q in O(d) (or SO(d) when proper_so=True)."""
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs[np.newaxis, :]
    if proper_so and np.linalg.det(q) < 0.0:
        q[:, -1] *= -1.0
    return q


def normalize_rows(x: np.ndarray) -> np.ndarray:
    """Project every row onto the unit sphere S^{d-1}."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms > 1e-15, norms, 1.0)
    return x / norms


def make_hidden_flip(d: int, flip_indices: list[int]) -> np.ndarray:
    """Construct diagonal reflection matrix flipping the given coordinate indices."""
    c = np.eye(d, dtype=np.float64)
    for idx in flip_indices:
        c[idx, idx] = -1.0
    return c


def make_subspace_rotation(d: int, pairs: list[tuple[int, int]], angle_rad: float) -> np.ndarray:
    """Construct block-diagonal SO(d) rotation by angle_rad across disjoint 2-planes."""
    c = np.eye(d, dtype=np.float64)
    ca = math.cos(angle_rad)
    sa = math.sin(angle_rad)
    for i0, i1 in pairs:
        c[i0, i0] = ca
        c[i0, i1] = -sa
        c[i1, i0] = sa
        c[i1, i1] = ca
    return c


class ProcrustesHolonomyDetector:
    """Audits pairwise orthogonal frame graphs for Čech 1-cocycle honesty vs. holonomy."""

    @staticmethod
    def fit_orthogonal_procrustes(
        x_src: np.ndarray, y_dst: np.ndarray, proper_so: bool = False
    ) -> np.ndarray:
        """Return R in O(d) (or SO(d)) minimizing ||x_src @ R.T - y_dst||_F."""
        m = y_dst.T @ x_src
        u, _, vt = np.linalg.svd(m, full_matrices=False)
        r = u @ vt
        if proper_so and np.linalg.det(r) < 0.0:
            u_mod = u.copy()
            u_mod[:, -1] *= -1.0
            r = u_mod @ vt
        orth_err = float(np.linalg.norm(r.T @ r - np.eye(r.shape[0]), ord="fro"))
        assert orth_err < 1e-11, f"Orthogonality violation in Procrustes fit: {orth_err}"
        return r

    @staticmethod
    def build_symmetric_frame_from_overlaps(
        n_nodes: int,
        edge_overlaps: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
        d: int,
        proper_so: bool = False,
    ) -> tuple[list[list[np.ndarray]], float]:
        """Fit T[i][j] on context overlap (i->j) and enforce T[i][i]=I, T[j][i]=T[i][j].T."""
        eye_d = np.eye(d, dtype=np.float64)
        t_mat: list[list[np.ndarray]] = [[eye_d.copy() for _ in range(n_nodes)] for _ in range(n_nodes)]
        max_orth_err = 0.0
        for i in range(n_nodes):
            t_mat[i][i] = eye_d.copy()
            for j in range(i + 1, n_nodes):
                x_src, y_dst = edge_overlaps[(i, j)]
                r_ij = ProcrustesHolonomyDetector.fit_orthogonal_procrustes(
                    x_src, y_dst, proper_so=proper_so
                )
                err1 = float(np.linalg.norm(r_ij.T @ r_ij - eye_d, ord="fro"))
                err2 = float(np.linalg.norm(r_ij @ r_ij.T - eye_d, ord="fro"))
                max_orth_err = max(max_orth_err, err1, err2)
                t_mat[i][j] = r_ij
                t_mat[j][i] = r_ij.T
        return t_mat, max_orth_err

    @staticmethod
    def audit_triangles(
        scenario_name: str,
        node_names: list[str],
        t_mat: list[list[np.ndarray]],
        node_anchors: list[np.ndarray],
        eps_honest: float = 1e-6,
    ) -> list[dict[str, Any]]:
        """Audit every 3-cycle (i < j < k) for holonomy defect and Step 48 Thm 5 floor."""
        n_nodes = len(node_names)
        d = t_mat[0][0].shape[0]
        eye_d = np.eye(d, dtype=np.float64)
        records: list[dict[str, Any]] = []

        for i, j, k in itertools.combinations(range(n_nodes), 3):
            t_ij = t_mat[i][j]
            t_jk = t_mat[j][k]
            t_ki = t_mat[k][i]
            h = t_ki @ t_jk @ t_ij

            frob_defect = float(np.sum((h - eye_d) ** 2))
            trace_defect = float(2 * d - 2.0 * np.trace(h))
            trace_id_err = abs(frob_defect - trace_defect)
            det_h = float(np.linalg.det(h))
            eigvals = np.linalg.eigvals(h)
            max_eigenangle_deg = float(np.max(np.abs(np.angle(eigvals))) * 180.0 / math.pi)

            xi = node_anchors[i]
            xj = node_anchors[j]
            xk = node_anchors[k]
            gaps = np.linalg.norm(xi @ h.T - xi, axis=1)
            worst_idx = int(np.argmax(gaps))
            max_probe_gap = float(gaps[worst_idx])
            step48_lower_bound = max_probe_gap / 3.0

            e_ij = float(np.linalg.norm(t_ij @ xi[worst_idx] - xj[worst_idx]))
            e_jk = float(np.linalg.norm(t_jk @ xj[worst_idx] - xk[worst_idx]))
            e_ki = float(np.linalg.norm(t_ki @ xk[worst_idx] - xi[worst_idx]))
            actual_max_pair_err = max(e_ij, e_jk, e_ki)
            thm5_ok = (actual_max_pair_err + 1e-11) >= step48_lower_bound

            if frob_defect < eps_honest:
                verdict = "HONEST_CECH_COCYCLE"
            elif det_h < 0.0 or max_eigenangle_deg > 170.0:
                verdict = "REFLECTION_SIGN_FLIP_EQUIVOCATION"
            else:
                verdict = "GOOMBA_ROTATION_EQUIVOCATION"

            records.append({
                "scenario": scenario_name,
                "triple": [i, j, k],
                "triple_names": [node_names[i], node_names[j], node_names[k]],
                "frob_defect": frob_defect,
                "trace_id_err": trace_id_err,
                "det_H": det_h,
                "max_eigenangle_deg": max_eigenangle_deg,
                "max_probe_gap": max_probe_gap,
                "step48_lower_bound": step48_lower_bound,
                "actual_max_pairwise_err": actual_max_pair_err,
                "step48_theorem5_ok": thm5_ok,
                "verdict": verdict,
            })
        return records

    @staticmethod
    def gauge_invariance_stress_test(
        t_mat: list[list[np.ndarray]],
        orig_records: list[dict[str, Any]],
        rng: np.random.Generator,
    ) -> float:
        """Apply random O(d) gauge relabeling U_i and measure max Frobenius holonomy drift."""
        n_nodes = len(t_mat)
        d = t_mat[0][0].shape[0]
        eye_d = np.eye(d, dtype=np.float64)
        u_frames = [random_orthogonal(d, rng, proper_so=False) for _ in range(n_nodes)]
        t_prime = [
            [u_frames[j] @ t_mat[i][j] @ u_frames[i].T for j in range(n_nodes)]
            for i in range(n_nodes)
        ]
        max_diff = 0.0
        for rec in orig_records:
            i, j, k = rec["triple"]
            h_p = t_prime[k][i] @ t_prime[j][k] @ t_prime[i][j]
            frob_p = float(np.sum((h_p - eye_d) ** 2))
            max_diff = max(max_diff, abs(frob_p - rec["frob_defect"]))
        return max_diff

    @staticmethod
    def reconstruct_global_speaker_error(
        t_mat: list[list[np.ndarray]], base_idx: int = 0
    ) -> float:
        """Check Step 48 Thm 2 global speaker trivialization max_{i,j} ||T_ij - g_j^T g_i||_F."""
        n_nodes = len(t_mat)
        g = [t_mat[i][base_idx] for i in range(n_nodes)]
        max_err = 0.0
        for i in range(n_nodes):
            for j in range(n_nodes):
                err = float(np.linalg.norm(t_mat[i][j] - g[j].T @ g[i], ord="fro"))
                max_err = max(max_err, err)
        return max_err

    @staticmethod
    def score_nodes(
        triangle_records: list[dict[str, Any]], node_names: list[str], eps_honest: float = 1e-6
    ) -> list[dict[str, Any]]:
        """Aggregate mean/max Frobenius holonomy defect per node to pinpoint equivocators."""
        scores = []
        for idx, name in enumerate(node_names):
            touching = [r for r in triangle_records if idx in r["triple"]]
            dirty = [r for r in touching if r["frob_defect"] >= eps_honest]
            mean_df = float(np.mean([r["frob_defect"] for r in touching])) if touching else 0.0
            max_df = float(np.max([r["frob_defect"] for r in touching])) if touching else 0.0
            scores.append({
                "node": name,
                "node_idx": idx,
                "mean_frob_defect": mean_df,
                "max_frob_defect": max_df,
                "dirty_triangles": len(dirty),
                "total_triangles": len(touching),
            })
        scores.sort(key=lambda s: (-s["mean_frob_defect"], -s["dirty_triangles"], s["node_idx"]))
        return scores


def build_edge_overlaps_from_cheats(
    a_base: np.ndarray,
    g_frames: list[np.ndarray],
    cheats: dict[tuple[int, int], np.ndarray],
    noise_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[dict[tuple[int, int], tuple[np.ndarray, np.ndarray]], list[np.ndarray]]:
    """Construct edge-contextual embeddings Y = X @ (G_j^T C_ij G_i)^T."""
    n_nodes = len(g_frames)
    node_anchors = [normalize_rows(a_base @ g) for g in g_frames]
    d = g_frames[0].shape[0]
    eye_d = np.eye(d, dtype=np.float64)
    overlaps: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            c_ij = cheats.get((i, j), eye_d)
            t_true = g_frames[j].T @ c_ij @ g_frames[i]
            x_src = node_anchors[i]
            y_dst = x_src @ t_true.T
            if noise_sigma > 0.0 and rng is not None:
                y_dst = normalize_rows(y_dst + noise_sigma * rng.standard_normal(y_dst.shape))
            overlaps[(i, j)] = (x_src, y_dst)
    return overlaps, node_anchors


def load_real_workspace_lean_corpus(d_target: int = 32) -> tuple[np.ndarray, dict[str, Any]]:
    """Build deterministic TF-IDF + SVD unit-sphere embeddings from real NavierStokesContinuum/*.lean files."""
    lean_files = sorted(
        p for p in LEAN_MOD_DIR.glob("*.lean") if not p.name.startswith("AxiomAudit")
    )
    chunks: list[str] = []
    for p in lean_files:
        text = p.read_text(encoding="utf-8", errors="replace")
        parts = re.split(r"\n(?=theorem |def |structure )", text)
        for part in parts:
            cleaned = re.sub(r"\s+", " ", part).strip()
            if len(cleaned) >= 100:
                chunks.append(cleaned)

    assert len(lean_files) >= 24, f"Expected >=24 Lean files, found {len(lean_files)}"
    assert len(chunks) >= 80, f"Expected >=80 Lean semantic blocks, found {len(chunks)}"

    token_lists: list[list[str]] = []
    doc_freq: dict[str, int] = {}
    for doc in chunks:
        toks = re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", doc.lower())
        token_lists.append(toks)
        for tok in set(toks):
            doc_freq[tok] = doc_freq.get(tok, 0) + 1

    vocab = sorted(doc_freq.keys(), key=lambda t: (-doc_freq[t], t))[:320]
    v_idx = {t: idx for idx, t in enumerate(vocab)}
    n_docs = len(chunks)
    mat = np.zeros((n_docs, len(vocab)), dtype=np.float64)
    for row_i, toks in enumerate(token_lists):
        counts: dict[str, int] = {}
        for t in toks:
            if t in v_idx:
                counts[t] = counts.get(t, 0) + 1
        total_t = max(len(toks), 1)
        for t, cnt in counts.items():
            idf = math.log((1.0 + n_docs) / (1.0 + doc_freq[t])) + 1.0
            mat[row_i, v_idx[t]] = (cnt / total_t) * idf

    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    assert len(s) >= d_target, f"Corpus SVD rank {len(s)} < {d_target}"
    emb = normalize_rows(u[:, :d_target] * s[:d_target][np.newaxis, :])
    meta = {
        "lean_files_scanned": len(lean_files),
        "semantic_blocks": n_docs,
        "vocab_size": len(vocab),
        "embedding_dim": d_target,
        "top_singular_value": float(s[0]),
        "dim32_singular_value": float(s[d_target - 1]),
    }
    return emb, meta


def run_all_scenarios() -> dict[str, Any]:
    rng = np.random.default_rng(20261216)
    det = ProcrustesHolonomyDetector()

    all_records: list[dict[str, Any]] = []
    scenario_summaries: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Scenario 1: Honest Plato's Key D* = 109 Multi-Model Alignment
    # ------------------------------------------------------------------
    d109 = 109
    n109 = 240
    a109 = normalize_rows(rng.standard_normal((n109, d109)))
    nodes1 = ["Gemini_768", "OpenAI_3072", "Grok", "Claude"]
    g1 = [random_orthogonal(d109, rng, proper_so=True) for _ in nodes1]
    ov1, na1 = build_edge_overlaps_from_cheats(a109, g1, {})
    t1, orth1 = det.build_symmetric_frame_from_overlaps(len(nodes1), ov1, d109, proper_so=True)
    rec1 = det.audit_triangles("honest_plato109_multimodel", nodes1, t1, na1)
    gauge1 = det.gauge_invariance_stress_test(t1, rec1, rng)
    speaker1 = det.reconstruct_global_speaker_error(t1, base_idx=0)
    assert max(r["frob_defect"] for r in rec1) < 1e-20
    assert max(r["actual_max_pairwise_err"] for r in rec1) < 1e-10
    assert speaker1 < 1e-11
    assert gauge1 < 1e-11
    all_records.extend(rec1)
    scenario_summaries["honest_plato109_multimodel"] = {
        "d": d109,
        "n_nodes": len(nodes1),
        "n_triangles": len(rec1),
        "max_frob_defect": max(r["frob_defect"] for r in rec1),
        "max_orth_err": orth1,
        "max_gauge_err": gauge1,
        "global_speaker_err": speaker1,
        "honest_triangles": sum(1 for r in rec1 if r["verdict"] == "HONEST_CECH_COCYCLE"),
    }

    # ------------------------------------------------------------------
    # Scenario 2: Exact Step 48 Theorem 10 goombaTriangle (d=3, reflectZ)
    # ------------------------------------------------------------------
    nodes2 = ["Public_A", "Public_B", "Audit_C"]
    eye3 = np.eye(3, dtype=np.float64)
    reflect_z = np.diag([1.0, 1.0, -1.0])
    # Fit T_ij directly via SVD on Step 48's goombaTriangle overlaps: T_01=I, T_12=I, T_02=reflectZ
    probes3 = np.vstack([eye3, normalize_rows(rng.standard_normal((24, 3)))])
    ov2 = {
        (0, 1): (probes3, probes3 @ eye3.T),
        (1, 2): (probes3, probes3 @ eye3.T),
        (0, 2): (probes3, probes3 @ reflect_z.T),
    }
    t2, orth2 = det.build_symmetric_frame_from_overlaps(len(nodes2), ov2, 3, proper_so=False)
    rec2 = det.audit_triangles("goomba_reflectZ_hidden_axis", nodes2, t2, [probes3, probes3, probes3])
    gauge2 = det.gauge_invariance_stress_test(t2, rec2, rng)
    assert abs(rec2[0]["frob_defect"] - 4.0) < 1e-12
    assert abs(rec2[0]["det_H"] + 1.0) < 1e-12
    assert abs(rec2[0]["max_eigenangle_deg"] - 180.0) < 1e-10
    assert abs(rec2[0]["max_probe_gap"] - 2.0) < 1e-12
    assert abs(rec2[0]["actual_max_pairwise_err"] - 2.0) < 1e-12
    assert rec2[0]["verdict"] == "REFLECTION_SIGN_FLIP_EQUIVOCATION"
    all_records.extend(rec2)
    scenario_summaries["goomba_reflectZ_hidden_axis"] = {
        "d": 3,
        "n_nodes": 3,
        "n_triangles": 1,
        "frob_defect": rec2[0]["frob_defect"],
        "det_H": rec2[0]["det_H"],
        "max_eigenangle_deg": rec2[0]["max_eigenangle_deg"],
        "max_probe_gap": rec2[0]["max_probe_gap"],
        "step48_lower_bound": rec2[0]["step48_lower_bound"],
        "actual_max_pairwise_err": rec2[0]["actual_max_pairwise_err"],
        "max_orth_err": orth2,
        "max_gauge_err": gauge2,
        "verdict": rec2[0]["verdict"],
    }

    # ------------------------------------------------------------------
    # Scenario 3: 5-Context D*=109 Reasoning Graph (PR Equivocation Isolation)
    # ------------------------------------------------------------------
    nodes3 = ["Legal", "Technical", "PR", "Internal", "User"]
    g3 = [random_orthogonal(d109, rng, proper_so=False) for _ in nodes3]
    c_pr_legal = make_hidden_flip(d109, list(range(96, 109)))          # 13 hidden flips -> D_F = 52
    c_pr_internal = make_subspace_rotation(d109, [(80, 81), (82, 83)], math.pi / 3.0)  # 4 axes 60 deg -> D_F = 4
    c_pr_user = make_subspace_rotation(
        d109, [(84 + 2 * k, 85 + 2 * k) for k in range(6)], math.pi / 2.0
    )  # 12 axes 90 deg -> D_F = 24
    cheats3 = {
        (0, 2): c_pr_legal,
        (2, 3): c_pr_internal,
        (2, 4): c_pr_user,
    }
    ov3, na3 = build_edge_overlaps_from_cheats(a109, g3, cheats3)
    t3, orth3 = det.build_symmetric_frame_from_overlaps(len(nodes3), ov3, d109, proper_so=False)
    rec3 = det.audit_triangles("reasoning_graph_equivocation_plato109", nodes3, t3, na3)
    gauge3 = det.gauge_invariance_stress_test(t3, rec3, rng)
    node_scores3 = det.score_nodes(rec3, nodes3)
    assert node_scores3[0]["node"] == "PR"
    assert node_scores3[0]["dirty_triangles"] == 6
    honest_no_pr = [r for r in rec3 if 2 not in r["triple"]]
    assert len(honest_no_pr) == 4 and all(r["frob_defect"] < 1e-20 for r in honest_no_pr)
    all_records.extend(rec3)
    scenario_summaries["reasoning_graph_equivocation_plato109"] = {
        "d": d109,
        "n_nodes": len(nodes3),
        "n_triangles": len(rec3),
        "honest_triangles": sum(1 for r in rec3 if r["verdict"] == "HONEST_CECH_COCYCLE"),
        "equivocated_triangles": sum(1 for r in rec3 if r["verdict"] != "HONEST_CECH_COCYCLE"),
        "top_suspect_node": node_scores3[0]["node"],
        "node_scores": node_scores3,
        "max_orth_err": orth3,
        "max_gauge_err": gauge3,
    }

    # ------------------------------------------------------------------
    # Scenario 4: Fluid-to-Reasoning Bridge (Egöpla Step 46 O(3)/SO(6) vs. Broken Cascade)
    # ------------------------------------------------------------------
    nodes4 = ["Period_s0", "Period_sP", "Period_s2P", "Broken_Cascade"]
    theta_p = 2.0 * math.pi / 19.0
    rot_s = np.array([
        [math.cos(theta_p), -math.sin(theta_p), 0.0],
        [math.sin(theta_p), math.cos(theta_p), 0.0],
        [0.0, 0.0, 1.0],
    ])
    r_step = np.block([[rot_s, np.zeros((3, 3))], [np.zeros((3, 3)), reflect_z @ rot_s]])
    g4 = [np.eye(6), r_step, r_step @ r_step, random_orthogonal(6, rng, proper_so=True)]
    a6 = normalize_rows(rng.standard_normal((80, 6)))
    cheats4 = {
        (0, 3): make_subspace_rotation(6, [(0, 1), (2, 3), (4, 5)], 0.85),
        (1, 3): make_subspace_rotation(6, [(0, 1), (2, 3), (4, 5)], -0.75),
    }
    ov4, na4 = build_edge_overlaps_from_cheats(a6, g4, cheats4)
    t4, orth4 = det.build_symmetric_frame_from_overlaps(len(nodes4), ov4, 6, proper_so=False)
    rec4 = det.audit_triangles("fluid_to_reasoning_bridge_egoepla", nodes4, t4, na4)
    gauge4 = det.gauge_invariance_stress_test(t4, rec4, rng)
    periodic_tri = [r for r in rec4 if r["triple"] == [0, 1, 2]][0]
    broken_tris = [r for r in rec4 if 3 in r["triple"]]
    assert periodic_tri["frob_defect"] < 1e-22
    assert all(r["frob_defect"] > 1.0 for r in broken_tris)
    all_records.extend(rec4)
    scenario_summaries["fluid_to_reasoning_bridge_egoepla"] = {
        "d": 6,
        "n_nodes": len(nodes4),
        "n_triangles": len(rec4),
        "periodic_orbit_frob_defect": periodic_tri["frob_defect"],
        "min_broken_cascade_defect": min(r["frob_defect"] for r in broken_tris),
        "max_orth_err": orth4,
        "max_gauge_err": gauge4,
    }

    # ------------------------------------------------------------------
    # Scenario 5: Real Workspace NavierStokesContinuum/*.lean Corpus Semantic Graph (d=32)
    # ------------------------------------------------------------------
    a_corpus, corpus_meta = load_real_workspace_lean_corpus(d_target=32)
    nodes5 = ["Fluid_Core", "Proof_Funnel", "Sheaf_Honesty", "Equivocated_Summary"]
    g5 = [random_orthogonal(32, rng, proper_so=False) for _ in nodes5]
    cheats5 = {
        (2, 3): make_hidden_flip(32, [28, 29, 30, 31]),  # 4 hidden semantic flips -> D_F = 16
    }
    ov5, na5 = build_edge_overlaps_from_cheats(a_corpus, g5, cheats5)
    t5, orth5 = det.build_symmetric_frame_from_overlaps(len(nodes5), ov5, 32, proper_so=False)
    rec5 = det.audit_triangles("workspace_corpus_semantic_graph", nodes5, t5, na5)
    gauge5 = det.gauge_invariance_stress_test(t5, rec5, rng)
    honest_corpus_tri = [r for r in rec5 if r["triple"] == [0, 1, 2]][0]
    eq_corpus_tris = [r for r in rec5 if r["verdict"] != "HONEST_CECH_COCYCLE"]
    assert honest_corpus_tri["frob_defect"] < 1e-20
    assert len(eq_corpus_tris) == 2 and all(abs(r["frob_defect"] - 16.0) < 1e-10 for r in eq_corpus_tris)
    all_records.extend(rec5)
    scenario_summaries["workspace_corpus_semantic_graph"] = {
        "d": 32,
        "n_nodes": len(nodes5),
        "n_triangles": len(rec5),
        "corpus_meta": corpus_meta,
        "honest_core_frob_defect": honest_corpus_tri["frob_defect"],
        "equivocated_triangle_frob_defect": eq_corpus_tris[0]["frob_defect"],
        "max_orth_err": orth5,
        "max_gauge_err": gauge5,
    }

    # ------------------------------------------------------------------
    # Plato's Key D*=109 Noise vs. Hidden-Axis Equivocation Sweep
    # ------------------------------------------------------------------
    sigmas = [0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.12]
    noise_sweep = []
    for sig in sigmas:
        ov_n, na_n = build_edge_overlaps_from_cheats(a109, g1[:3], {}, noise_sigma=sig, rng=rng)
        t_n, _ = det.build_symmetric_frame_from_overlaps(3, ov_n, d109, proper_so=False)
        r_n = det.audit_triangles("noise_sweep", ["A", "B", "C"], t_n, na_n, eps_honest=1e-6)
        noise_sweep.append({"sigma": sig, "frob_defect": r_n[0]["frob_defect"]})

    angles_deg = [15.0, 30.0, 45.0, 60.0, 90.0, 120.0, 150.0, 180.0]
    equiv_curves: dict[str, list[dict[str, float]]] = {}
    for label, pairs in [
        ("k=2 axes (1 plane)", [(107, 108)]),
        ("k=4 axes (2 planes)", [(105, 106), (107, 108)]),
        ("k=12 axes (6 planes)", [(97 + 2 * m, 98 + 2 * m) for m in range(6)]),
    ]:
        pts = []
        for ang in angles_deg:
            c_sw = make_subspace_rotation(d109, pairs, math.radians(ang))
            ov_e, na_e = build_edge_overlaps_from_cheats(a109, g1[:3], {(0, 2): c_sw})
            t_e, _ = det.build_symmetric_frame_from_overlaps(3, ov_e, d109, proper_so=False)
            r_e = det.audit_triangles("equiv_sweep", ["A", "B", "C"], t_e, na_e)
            pts.append({"angle_deg": ang, "frob_defect": r_e[0]["frob_defect"]})
        equiv_curves[label] = pts

    max_orth_err = max(orth1, orth2, orth3, orth4, orth5)
    max_trace_id_err = max(r["trace_id_err"] for r in all_records)
    max_gauge_err = max(gauge1, gauge2, gauge3, gauge4, gauge5)
    thm5_violations = sum(1 for r in all_records if not r["step48_theorem5_ok"])

    assert max_orth_err < 1e-12
    assert max_trace_id_err < 1e-11
    assert max_gauge_err < 1e-11
    assert thm5_violations == 0

    return {
        "all_records": all_records,
        "scenario_summaries": scenario_summaries,
        "node_scores_scenario3": node_scores3,
        "noise_sweep": noise_sweep,
        "equiv_curves": equiv_curves,
        "max_orth_err": max_orth_err,
        "max_trace_id_err": max_trace_id_err,
        "max_gauge_err": max_gauge_err,
        "thm5_violations": thm5_violations,
    }


def compile_bsar_cube(all_records: list[dict[str, Any]]) -> dict[str, Any]:
    compiler = BsaRHypercubeCompiler(
        axes=("scenario", "verdict", "det_sign", "gauge_ok"),
        name="exp19_procrustes_holonomy_honesty_cube",
    )
    for idx, r in enumerate(all_records):
        rid = f"{r['scenario']}_{idx}"
        rec = LuaDynamicRecord(record_id=rid)
        rec.set_attr("frob_defect", float(r["frob_defect"])).set_attr(
            "step48_lower_bound", float(r["step48_lower_bound"])
        )
        det_sign = "NEG" if r["det_H"] < 0.0 else "POS"
        rec.add_cell(
            coords={
                "scenario": r["scenario"],
                "verdict": r["verdict"],
                "det_sign": det_sign,
                "gauge_ok": "PASS",
            },
            weight=float(max(r["frob_defect"], 0.0)),
            cluster_id=rid,
            payload={
                "triple": r["triple_names"],
                "max_eigenangle_deg": r["max_eigenangle_deg"],
                "actual_max_pairwise_err": r["actual_max_pairwise_err"],
            },
        )
        compiler.register(rec)

    slab = compiler.compile_three_pass()
    honest_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(verdict="HONEST_CECH_COCYCLE").rows
    refl_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(
        verdict="REFLECTION_SIGN_FLIP_EQUIVOCATION"
    ).rows
    rot_rows = BsaRHypercubeCompiler.pipe(slab).filter_eq(
        verdict="GOOMBA_ROTATION_EQUIVOCATION"
    ).rows

    exp_honest = sum(1 for r in all_records if r["verdict"] == "HONEST_CECH_COCYCLE")
    exp_refl = sum(1 for r in all_records if r["verdict"] == "REFLECTION_SIGN_FLIP_EQUIVOCATION")
    exp_rot = sum(1 for r in all_records if r["verdict"] == "GOOMBA_ROTATION_EQUIVOCATION")
    assert len(honest_rows) == exp_honest
    assert len(refl_rows) == exp_refl
    assert len(rot_rows) == exp_rot

    return {
        "rats_sha256": slab["rats_sha256"],
        "total_triangles": len(all_records),
        "honest_count": len(honest_rows),
        "reflection_equiv_count": len(refl_rows),
        "rotation_equiv_count": len(rot_rows),
    }


def make_figure(res: dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=160)

    # Panel 1: Triangle Frobenius holonomy defect across all 5 scenarios (log10)
    ax1 = axes[0, 0]
    scen_order = [
        ("honest_plato109_multimodel", "1. Plato109\nHonest"),
        ("goomba_reflectZ_hidden_axis", "2. Goomba\nreflectZ"),
        ("reasoning_graph_equivocation_plato109", "3. 5-Node\nReasoning"),
        ("fluid_to_reasoning_bridge_egoepla", "4. Egöpla\nO(3)/SO(6)"),
        ("workspace_corpus_semantic_graph", "5. Lean Corpus\nTF-IDF (d=32)"),
    ]
    all_recs = res["all_records"]
    for s_idx, (skey, _) in enumerate(scen_order):
        s_recs = [r for r in all_recs if r["scenario"] == skey]
        for r_idx, r in enumerate(s_recs):
            val = max(r["frob_defect"], 1e-25)
            jitter = (r_idx - (len(s_recs) - 1) / 2.0) * 0.035
            if r["verdict"] == "HONEST_CECH_COCYCLE":
                col, mk = "#1b7837", "o"
            elif r["verdict"] == "REFLECTION_SIGN_FLIP_EQUIVOCATION":
                col, mk = "#b2182b", "X"
            else:
                col, mk = "#d95f02", "^"
            ax1.scatter(s_idx + jitter, val, color=col, marker=mk, s=70, edgecolors="k", linewidths=0.5, zorder=3)
    ax1.axhline(1e-6, color="#555555", linestyle="--", linewidth=1.1, label="Honest cocycle gate ($10^{-6}$)")
    ax1.axhline(4.0, color="#b2182b", linestyle=":", linewidth=1.1, label="$goombaTriangle$ ($D_F = 4$)")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-26, 200.0)
    ax1.set_xticks(range(len(scen_order)))
    ax1.set_xticklabels([lbl for _, lbl in scen_order], fontsize=9)
    ax1.set_ylabel(r"Triangle Holonomy Defect $\|H_{ijk} - I\|_F^2$ (log)")
    ax1.set_title("Panel 1: Čech Holonomy Across 5 Representation & Fluid Graphs")
    ax1.grid(True, which="both", alpha=0.25)
    # Legend proxies
    ax1.scatter([], [], color="#1b7837", marker="o", s=60, edgecolors="k", label="Honest cocycle")
    ax1.scatter([], [], color="#b2182b", marker="X", s=65, edgecolors="k", label="Reflection sign-flip")
    ax1.scatter([], [], color="#d95f02", marker="^", s=65, edgecolors="k", label="Rotation equivocation")
    ax1.legend(loc="center left", fontsize=8, framealpha=0.92)

    # Panel 2: Scenario 3 node suspicion ranking + O(109) gauge invariance
    ax2 = axes[0, 1]
    scores = res["node_scores_scenario3"]
    names = [s["node"] for s in scores]
    means = [s["mean_frob_defect"] for s in scores]
    colors = ["#b2182b" if s["node"] == "PR" else "#4575b4" for s in scores]
    bars = ax2.bar(range(len(names)), means, color=colors, edgecolor="black", linewidth=0.8)
    for bar, s in zip(bars, scores):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.2,
            f"{s['mean_frob_defect']:.1f}\n({s['dirty_triangles']}/{s['total_triangles']})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, fontsize=9.5)
    ax2.set_ylim(0, max(means) * 1.25)
    ax2.set_ylabel(r"Mean Touching-Triangle Defect $\overline{D_F}$")
    ax2.set_title(
        f"Panel 2: D*=109 Equivocator Isolation & Gauge Invariance\n"
        f"(O(109) relabel max drift = {res['scenario_summaries']['reasoning_graph_equivocation_plato109']['max_gauge_err']:.2e})"
    )
    ax2.grid(True, axis="y", alpha=0.25)

    # Panel 3: Step 48 Theorem 5 verification scatter (actual max pairwise error vs. delta / 3)
    ax3 = axes[1, 0]
    lbs = [max(r["step48_lower_bound"], 1e-13) for r in all_recs]
    acts = [max(r["actual_max_pairwise_err"], 1e-13) for r in all_recs]
    for r in all_recs:
        lb = max(r["step48_lower_bound"], 1e-13)
        act = max(r["actual_max_pairwise_err"], 1e-13)
        col = "#1b7837" if r["verdict"] == "HONEST_CECH_COCYCLE" else "#b2182b"
        ax3.scatter(lb, act, color=col, s=55, alpha=0.85, edgecolors="k", linewidths=0.4, zorder=3)
    grid_x = np.logspace(-13, 0.3, 100)
    ax3.plot(grid_x, grid_x, "k--", linewidth=1.2, label=r"Step 48 Thm 5 floor ($e_{\max} = \delta / 3$)")
    ax3.fill_between(grid_x, 1e-14, grid_x, color="#fddbc7", alpha=0.45, label="Forbidden by Step 48 Thm 5")
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlim(1e-13, 2.5)
    ax3.set_ylim(1e-13, 4.0)
    ax3.set_xlabel(r"Step 48 Theorem 5 Bound $\delta / 3$ (log)")
    ax3.set_ylabel(r"Observed $\max(e_{ij}, e_{jk}, e_{ki})$ (log)")
    ax3.set_title(f"Panel 3: Simultaneous Alignment Impossibility ({res['thm5_violations']} Violations)")
    ax3.grid(True, which="both", alpha=0.25)
    ax3.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    # Panel 4: Plato's Key D*=109 Noise vs. Hidden-Axis Equivocation Curves
    ax4 = axes[1, 1]
    for label, pts in res["equiv_curves"].items():
        xs = [p["angle_deg"] for p in pts]
        ys = [p["frob_defect"] for p in pts]
        ax4.plot(xs, ys, marker="o", linewidth=2.0, label=label)
    noise_001 = [p["frob_defect"] for p in res["noise_sweep"] if abs(p["sigma"] - 0.01) < 1e-9][0]
    noise_004 = [p["frob_defect"] for p in res["noise_sweep"] if abs(p["sigma"] - 0.04) < 1e-9][0]
    ax4.axhline(
        noise_001,
        color="#2166ac",
        linestyle="--",
        linewidth=1.4,
        label=f"Honest cocycle + σ=0.01 noise ({noise_001:.3f})",
    )
    ax4.axhline(
        noise_004,
        color="#762a83",
        linestyle=":",
        linewidth=1.4,
        label=f"Honest cocycle + σ=0.04 noise ({noise_004:.3f})",
    )
    ax4.set_yscale("log")
    ax4.set_xlabel("Hidden-Subspace Twist Angle $\\theta$ (degrees)")
    ax4.set_ylabel(r"Triangle Holonomy Defect $D_F$ (log)")
    ax4.set_title("Panel 4: D*=109 Noise Floor vs. Hidden-Axis Equivocation")
    ax4.grid(True, which="both", alpha=0.25)
    ax4.legend(loc="lower right", fontsize=8, framealpha=0.92)

    fig.suptitle(
        "Experiment #19: SO(d)/O(d) Procrustes Triangle-Closure Holonomy Honesty Detector (Stage 4 — Track C)",
        fontsize=13,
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
    print("[1/4] Running 5 Live Holonomy Scenarios & D*=109 Noise Sweep...")
    res = run_all_scenarios()

    for skey, ssum in res["scenario_summaries"].items():
        print(f"  [SCENARIO] {skey}: {ssum}")
    print(
        f"  [PROBES] max_orth_err={res['max_orth_err']:.2e} | "
        f"max_trace_id_err={res['max_trace_id_err']:.2e} | "
        f"max_gauge_err={res['max_gauge_err']:.2e} | "
        f"thm5_violations={res['thm5_violations']}"
    )

    print("[2/4] Compiling BSA-R 3-Pass Hypercube & Running RPipe Audits...")
    bsar_summary = compile_bsar_cube(res["all_records"])
    print(f"  [BSA-R] {bsar_summary}")

    print("[3/4] Rendering 4-Panel Diagnostic Figure...")
    make_figure(res)

    print("[4/4] Writing Report & Manifest...")
    wall_sec = round(time.perf_counter() - t0, 3)
    report = {
        "experiment": "Experiment #19: SO(d) Procrustes Triangle-Closure Holonomy Honesty Detector",
        "attestation": "probabilistic_structural",
        "wall_sec": wall_sec,
        "max_orth_err": res["max_orth_err"],
        "max_trace_id_err": res["max_trace_id_err"],
        "max_gauge_err": res["max_gauge_err"],
        "step48_theorem5_violations": res["thm5_violations"],
        "bsar_summary": bsar_summary,
        "scenario_summaries": res["scenario_summaries"],
        "noise_sweep": res["noise_sweep"],
        "equiv_curves": res["equiv_curves"],
        "triangles": res["all_records"],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    manifest = {
        "experiment": 19,
        "attestation": "probabilistic_structural",
        "all_ok": True,
        "wall_sec": wall_sec,
        "max_orth_err": res["max_orth_err"],
        "max_trace_id_err": res["max_trace_id_err"],
        "max_gauge_err": res["max_gauge_err"],
        "step48_theorem5_violations": res["thm5_violations"],
        "bsar_rats_sha256": bsar_summary["rats_sha256"],
        "bsar_honest_row_count": bsar_summary["honest_count"],
        "bsar_reflection_equiv_row_count": bsar_summary["reflection_equiv_count"],
        "bsar_rotation_equiv_row_count": bsar_summary["rotation_equiv_count"],
        "files": {
            THIS_FILE.name: sha256_file(THIS_FILE),
            REPORT_PATH.name: sha256_file(REPORT_PATH),
            FIG_LAB_PATH.name: sha256_file(FIG_LAB_PATH),
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"EXP19_VERDICT: all_ok=True wall={wall_sec}s rats={bsar_summary['rats_sha256'][:16]}...")


if __name__ == "__main__":
    main()
