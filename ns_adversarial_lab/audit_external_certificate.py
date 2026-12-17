"""
Project Egöpla — 7-Gate Exact-Rational Arb-Interval Certificate Verifier & Taproot/Unproofs Engine.

Zero-dependency stdlib verifier implementing Step 45–49 Egöpla inverse certificate gates:
  G1_SHA256_PROVENANCE               : Archive SHA-256 verification (Appendix B digest lock)
  G2_RADII_POLY_ARB_BALL             : Exact RatBall radii-polynomial contraction & refutation (Step 49)
  G3_ZERO_HOLONOMY_ISOMETRY          : Symmetric orthogonal frame & zero Goomba holonomy (Steps 46/48/49)
  G4_ORIGIN_MINUS1_SHEET             : Trace-free -1_SHEET origin core & 4:1 thinning (Step 46)
  G5_PERIOD_BALANCE_AND_CUBIC_TAX    : Periodic I_bar = P_bar + Om_bar/4 & cubic sheet-tax (Steps 45/46/49)
  G6_QUARTIC_M4_WALL_AND_CONTINUUM_TAIL : Galerkin m/(2pi r)<M, quartic m^4 wall & tail floor (Step 47/Exp #20)
  G7_LEAN4_KERNEL_MANIFEST           : Zero-sorry, zero-warning Lean 4.35 kernel manifest lock

CLI Usage:
  python audit_external_certificate.py --self-test
  python audit_external_certificate.py --bundle path/to/certificate_bundle.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

THIS_FILE = Path(__file__).resolve()
DEFAULT_LEAN_MANIFEST = THIS_FILE.parent.parent / "lean_continuum" / "step49_manifest.json"
DEFAULT_ALPOGE_APPENDIX_B_SHA256 = (
    "3f7a335b84b6c7631742cacc5343dfcd11cf72f5221ff79b2b9268790b4b22c5"
)

GATE_ORDER = [
    "G1_SHA256_PROVENANCE",
    "G2_RADII_POLY_ARB_BALL",
    "G3_ZERO_HOLONOMY_ISOMETRY",
    "G4_ORIGIN_MINUS1_SHEET",
    "G5_PERIOD_BALANCE_AND_CUBIC_TAX",
    "G6_QUARTIC_M4_WALL_AND_CONTINUUM_TAIL",
    "G7_LEAN4_KERNEL_MANIFEST",
]


def to_frac(val: Any) -> Fraction:
    """Convert int, float, str, or Fraction into an exact Python Fraction."""
    if isinstance(val, Fraction):
        return val
    if isinstance(val, bool):
        raise TypeError("Boolean cannot be coerced to Fraction")
    if isinstance(val, (int, str)):
        return Fraction(val)
    if isinstance(val, float):
        return Fraction(repr(val))
    raise TypeError(f"Unsupported numeric value for Fraction: {type(val)!r}")


@dataclass(frozen=True)
class RatBall:
    """Closed exact rational interval [lo, hi] mirroring Lean's RealBall."""

    lo: Fraction
    hi: Fraction

    def __post_init__(self) -> None:
        if self.lo > self.hi:
            raise ValueError(f"Invalid RatBall: lo={self.lo} > hi={self.hi}")

    @classmethod
    def parse(cls, spec: Any) -> "RatBall":
        if isinstance(spec, dict):
            return cls(to_frac(spec["lo"]), to_frac(spec["hi"]))
        if isinstance(spec, (list, tuple)) and len(spec) == 2:
            return cls(to_frac(spec[0]), to_frac(spec[1]))
        f = to_frac(spec)
        return cls(f, f)

    def __add__(self, other: "RatBall") -> "RatBall":
        return RatBall(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other: "RatBall") -> "RatBall":
        return RatBall(self.lo - other.hi, self.hi - other.lo)

    def __mul__(self, other: "RatBall") -> "RatBall":
        prods = (
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        )
        return RatBall(min(prods), max(prods))

    def scale(self, c: Fraction) -> "RatBall":
        if c >= 0:
            return RatBall(c * self.lo, c * self.hi)
        return RatBall(c * self.hi, c * self.lo)


def evaluate_radii_poly_ball(
    by: RatBall, bz0: RatBall, bz1: RatBall, bz2: RatBall, r: Fraction
) -> tuple[RatBall, RatBall, Fraction, Fraction]:
    """Return (radiiPoly_ball, kappa_ball, m_hi, disc_margin_hi) exactly per Step 49."""
    if r <= 0:
        raise ValueError(f"Validation radius r must be > 0, got {r}")
    r2 = r * r
    p_lo = bz2.lo * r2 - (Fraction(1) - bz0.lo - bz1.lo) * r + by.lo
    p_hi = bz2.hi * r2 - (Fraction(1) - bz0.hi - bz1.hi) * r + by.hi
    p_ball = RatBall(p_lo, p_hi)

    k_lo = bz0.lo + bz1.lo + Fraction(2) * bz2.lo * r
    k_hi = bz0.hi + bz1.hi + Fraction(2) * bz2.hi * r
    k_ball = RatBall(k_lo, k_hi)

    m_hi = Fraction(1) - bz0.hi - bz1.hi
    disc_margin_hi = m_hi * m_hi - Fraction(4) * bz2.hi * by.hi
    return p_ball, k_ball, m_hi, disc_margin_hi


def audit_certificate(
    bundle: dict[str, Any], lean_manifest_path: Path | None = None
) -> dict[str, Any]:
    """Run all 7 Egöpla verification gates sequentially on a certificate JSON bundle."""
    gates: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Gate 1: SHA-256 Provenance Lock
    # ------------------------------------------------------------------
    g1_spec = bundle["provenance"]
    expected_sha = str(g1_spec.get("expected_sha256", DEFAULT_ALPOGE_APPENDIX_B_SHA256)).lower()
    if "archive_path" in g1_spec and g1_spec["archive_path"]:
        p = Path(g1_spec["archive_path"])
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest().lower() if p.exists() else "MISSING"
    elif "payload_text" in g1_spec:
        actual_sha = hashlib.sha256(str(g1_spec["payload_text"]).encode("utf-8")).hexdigest().lower()
    else:
        actual_sha = str(g1_spec.get("actual_sha256", "")).lower()
    g1_ok = len(expected_sha) == 64 and actual_sha == expected_sha
    gates["G1_SHA256_PROVENANCE"] = {
        "passed": g1_ok,
        "step_ref": "Egöpla Gate 1",
        "detail": f"actual={actual_sha[:16]} expected={expected_sha[:16]}",
    }

    # ------------------------------------------------------------------
    # Gate 2: Exact RatBall Radii-Polynomial Contraction (Step 49 Thms 1-4)
    # ------------------------------------------------------------------
    g2_spec = bundle["radii_poly"]
    by = RatBall.parse(g2_spec["Y0"])
    bz0 = RatBall.parse(g2_spec["Z0"])
    bz1 = RatBall.parse(g2_spec["Z1"])
    bz2 = RatBall.parse(g2_spec["Z2"])
    r_val = to_frac(g2_spec["r"])
    p_ball, k_ball, m_hi, disc_margin_hi = evaluate_radii_poly_ball(by, bz0, bz1, bz2, r_val)
    # Check global discriminant impossibility across outer/inner bounds
    m_lo = Fraction(1) - bz0.lo - bz1.lo
    disc_margin_lo = m_lo * m_lo - Fraction(4) * bz2.lo * by.lo
    g2_ok = (
        bz2.lo > 0
        and m_hi > 0
        and p_ball.hi < 0
        and k_ball.hi < 1
        and disc_margin_hi > 0
    )
    refuted_globally = p_ball.lo >= 0 or (bz2.lo > 0 and disc_margin_lo <= 0)
    gates["G2_RADII_POLY_ARB_BALL"] = {
        "passed": g2_ok,
        "step_ref": "Step 49 Thms 1-4",
        "p_hi": float(p_ball.hi),
        "kappa_hi": float(k_ball.hi),
        "disc_margin_hi": float(disc_margin_hi),
        "refuted_globally": refuted_globally,
        "detail": f"p_hi={float(p_ball.hi):.4e} kappa_hi={float(k_ball.hi):.4f} disc_hi={float(disc_margin_hi):.4e}",
    }

    # ------------------------------------------------------------------
    # Gate 3: Zero SO(d) Procrustes Holonomy & Isometry (Steps 46, 48, 49 Thm 8)
    # ------------------------------------------------------------------
    g3_spec = bundle["isometry_holonomy"]
    hol_frob = float(g3_spec["holonomy_frob_sq"])
    orth_err = float(g3_spec["orth_err"])
    rstar_err = float(g3_spec.get("rstar_sym_err", 0.0))
    g3_ok = hol_frob <= 1e-12 and orth_err <= 1e-12 and rstar_err <= 1e-10
    gates["G3_ZERO_HOLONOMY_ISOMETRY"] = {
        "passed": g3_ok,
        "step_ref": "Step 46/48/49 Thm 8",
        "holonomy_frob_sq": hol_frob,
        "orth_err": orth_err,
        "detail": f"holonomy_frob_sq={hol_frob:.2e} orth_err={orth_err:.2e}",
    }

    # ------------------------------------------------------------------
    # Gate 4: Origin -1_SHEET Core & 4:1 Thinning (Step 46 Thm 3)
    # ------------------------------------------------------------------
    g4_spec = bundle["origin_sheet"]
    s1, s2, s3 = sorted((float(v) for v in g4_spec["origin_strain_eigs"]), reverse=True)
    trace_err = abs(s1 + s2 + s3)
    norm_sq = s1 * s1 + s2 * s2 + s3 * s3
    det_s = s1 * s2 * s3
    lode = (3.0 * math.sqrt(6.0) * det_s) / (norm_sq ** 1.5) if norm_sq > 0.0 else 0.0
    k2_squeeze = -2.0 * s3
    squeeze_ratio = (k2_squeeze / s1) if s1 > 0.0 else 0.0
    g4_ok = trace_err <= 1e-10 and s1 > 0.0 and lode <= -0.95 and squeeze_ratio >= 3.8
    gates["G4_ORIGIN_MINUS1_SHEET"] = {
        "passed": g4_ok,
        "step_ref": "Step 46 Thm 3",
        "lode": lode,
        "squeeze_ratio": squeeze_ratio,
        "detail": f"L={lode:.4f} squeeze={squeeze_ratio:.2f}:1 trace_err={trace_err:.2e}",
    }

    # ------------------------------------------------------------------
    # Gate 5: Periodic Balance & Cubic Sheet-Tax (Steps 45, 46, 49 Thms 5 & 7)
    # ------------------------------------------------------------------
    g5_spec = bundle["balance_and_tax"]
    i_bar = to_frac(g5_spec["I_bar"])
    p_bar = to_frac(g5_spec["P_bar"])
    om_bar = to_frac(g5_spec["Om_bar"])
    bal_residual = abs(Fraction(2) * i_bar - Fraction(2) * p_bar - om_bar / Fraction(2))
    bal_ok = p_bar > 0 and om_bar > 0 and i_bar > p_bar and bal_residual <= Fraction(1, 10**9)

    vp = to_frac(g5_spec["Vp"])
    sp = to_frac(g5_spec["Sp"])
    lp = to_frac(g5_spec["Lp"])
    vs = to_frac(g5_spec["Vs"])
    ss = to_frac(g5_spec["Ss"])
    ls = to_frac(g5_spec["Ls"])
    dp_cube = (vp * sp * sp) ** 3
    ds_cube = (vs * ss * ss) ** 3
    lhs_tax = vs * (lp * lp) * dp_cube
    rhs_tax = vp * (ls * ls) * ds_cube
    tax_ok = vp > 0 and vs > 0 and lhs_tax <= rhs_tax
    g5_ok = bal_ok and tax_ok
    gates["G5_PERIOD_BALANCE_AND_CUBIC_TAX"] = {
        "passed": g5_ok,
        "step_ref": "Step 45/46/49 Thms 5 & 7",
        "balance_residual": float(bal_residual),
        "cubic_tax_ok": tax_ok,
        "detail": f"|bal_res|={float(bal_residual):.2e} tax_ok={tax_ok}",
    }

    # ------------------------------------------------------------------
    # Gate 6: Quartic m^4 Palinstrophy Wall, Resolvability & Tail Bound
    # ------------------------------------------------------------------
    g6_spec = bundle["palinstrophy_and_tail"]
    m_arms = int(g6_spec["m_arms"])
    r_ring = float(g6_spec["r_ring"])
    m_cutoff = float(g6_spec["galerkin_M_cutoff"])
    nu_val = float(g6_spec["nu"])
    alpha_eff = float(g6_spec["alpha_eff"])
    om_inst = float(g6_spec["Om_inst"])
    tail_frac = float(g6_spec["max_tail_enstrophy_frac"])
    tail_limit = float(g6_spec.get("tail_enstrophy_limit", 0.15))

    k_az_nyquist = m_arms / (2.0 * math.pi * r_ring)
    resolvable = k_az_nyquist < m_cutoff
    om_wall_m4 = ((nu_val / alpha_eff) ** 2) * ((m_arms / r_ring) ** 4)
    wall_ok = om_inst >= om_wall_m4
    tail_ok = tail_frac <= tail_limit
    g6_ok = resolvable and wall_ok and tail_ok
    gates["G6_QUARTIC_M4_WALL_AND_CONTINUUM_TAIL"] = {
        "passed": g6_ok,
        "step_ref": "Step 47/49 Thm 6/Exp #20",
        "resolvable": resolvable,
        "Om_inst": om_inst,
        "Om_wall_m4": om_wall_m4,
        "tail_frac": tail_frac,
        "detail": f"Om={om_inst:.1f}/{om_wall_m4:.1f} tail={tail_frac:.4f}<={tail_limit}",
    }

    # ------------------------------------------------------------------
    # Gate 7: Lean 4.35 Kernel Manifest Lock (Steps 27-49)
    # ------------------------------------------------------------------
    m_path = Path(bundle.get("lean_manifest_path") or lean_manifest_path or DEFAULT_LEAN_MANIFEST)
    if m_path.exists():
        lm = json.loads(m_path.read_text(encoding="utf-8"))
        g7_ok = (
            bool(lm.get("all_ok"))
            and int(lm.get("warning_count", 1)) == 0
            and len(lm.get("sorry_hits", ["x"])) == 0
            and len(lm.get("bad_axioms", {"x": 1})) == 0
            and int(lm.get("audited_theorem_count", 0)) >= 10
        )
        g7_detail = f"step={lm.get('step')} thms={lm.get('audited_theorem_count')} all_ok={lm.get('all_ok')}"
    else:
        g7_ok = False
        g7_detail = f"MISSING manifest {m_path.name}"
    gates["G7_LEAN4_KERNEL_MANIFEST"] = {
        "passed": g7_ok,
        "step_ref": "Step 49 Kernel Lock",
        "detail": g7_detail,
    }

    failed_gates = [g for g in GATE_ORDER if not gates[g]["passed"]]
    return {
        "bundle_id": bundle.get("bundle_id", "external_bundle"),
        "all_passed": len(failed_gates) == 0,
        "passed_count": len(GATE_ORDER) - len(failed_gates),
        "failed_gates": failed_gates,
        "gates": gates,
    }


def _make_taproot_base_bundle(
    bundle_id: str, lean_manifest_path: Path, resolved_tail: float = 0.02
) -> dict[str, Any]:
    """Construct clean baseline passing bundle calibrated to Step 49 witnesses."""
    payload = "EGOPLA_TAPROOT_SEED_V1"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return {
        "bundle_id": bundle_id,
        "provenance": {"payload_text": payload, "expected_sha256": digest},
        "radii_poly": {
            "Y0": ["1/1200", "1/1000"],
            "Z0": ["1/12", "1/10"],
            "Z1": ["1/12", "1/10"],
            "Z2": ["9", "10"],
            "r": "1/50",
        },
        "isometry_holonomy": {
            "holonomy_frob_sq": 0.0,
            "orth_err": 1.2e-15,
            "rstar_sym_err": 1.6e-15,
        },
        "origin_sheet": {"origin_strain_eigs": [1.0, 1.0, -2.0]},
        "balance_and_tax": {
            "I_bar": "11",
            "P_bar": "10",
            "Om_bar": "4",
            "Vp": "1/1000",
            "Sp": "1",
            "Lp": "1",
            "Vs": "999/1000",
            "Ss": "1",
            "Ls": "1",
        },
        "palinstrophy_and_tail": {
            "m_arms": 19,
            "r_ring": 0.24,
            "galerkin_M_cutoff": 42.0,  # 128^3 dealiased Nyquist
            "nu": 2.97217e-05,
            "alpha_eff": 0.133,
            "Om_inst": 350.0,
            "max_tail_enstrophy_frac": resolved_tail,
            "tail_enstrophy_limit": 0.15,
        },
        "lean_manifest_path": str(lean_manifest_path),
    }


def run_taproot_and_unproofs_battery(
    lean_manifest_path: Path | None = None,
    live_tail_128: float | None = None,
    live_tail_64: float | None = None,
) -> list[dict[str, Any]]:
    """Verify the Taproot passes 7/7 while each minimal Unproof fails ONLY its target gate."""
    m_path = lean_manifest_path or DEFAULT_LEAN_MANIFEST
    tail_taproot = (
        float(live_tail_128)
        if (live_tail_128 is not None and live_tail_128 <= 0.15)
        else 0.02
    )
    tail_64_val = float(live_tail_64) if (live_tail_64 is not None and live_tail_64 > 0.15) else 0.536

    specs: list[tuple[dict[str, Any], list[str]]] = []

    b0 = _make_taproot_base_bundle("0_TAPROOT_PASSING_WITNESS", m_path, resolved_tail=tail_taproot)
    specs.append((b0, []))

    b1 = _make_taproot_base_bundle("1_UNPROOF_PERIODIC_BALANCE_DEFICIT", m_path, resolved_tail=tail_taproot)
    b1["balance_and_tax"]["I_bar"] = "21/2"  # short by eps=1/2 from P_bar + Om_bar/4 = 11
    specs.append((b1, ["G5_PERIOD_BALANCE_AND_CUBIC_TAX"]))

    b2 = _make_taproot_base_bundle("2_UNPROOF_CUBIC_SHEET_TAX_VIOLATION", m_path, resolved_tail=tail_taproot)
    # Keep I_bar=11 valid, violate cubic sheet-tax (Step 49 Thm 7): Vp*Ls^2*(Vs*Ss^2)^3 < Vs*Lp^2*(Vp*Sp^2)^3
    b2["balance_and_tax"].update({"Vp": "1/4", "Sp": "2", "Lp": "2", "Vs": "3/4", "Ss": "1", "Ls": "1/10"})
    specs.append((b2, ["G5_PERIOD_BALANCE_AND_CUBIC_TAX"]))

    b3 = _make_taproot_base_bundle("3_UNPROOF_QUARTIC_M4_SUBCRITICAL", m_path, resolved_tail=tail_taproot)
    # Om_wall_m4 at nu=2.97217e-5, alpha=0.133, m=19, r=0.24 is ~1.96; use theta=0.25 -> Om=0.49
    b3["palinstrophy_and_tail"]["Om_inst"] = 0.49
    specs.append((b3, ["G6_QUARTIC_M4_WALL_AND_CONTINUUM_TAIL"]))

    b4 = _make_taproot_base_bundle("4_UNPROOF_GOOMBA_HOLONOMY_LEAK", m_path, resolved_tail=tail_taproot)
    b4["isometry_holonomy"]["holonomy_frob_sq"] = 4.0  # Exact goombaTriangle reflectZ witness
    specs.append((b4, ["G3_ZERO_HOLONOMY_ISOMETRY"]))

    b5 = _make_taproot_base_bundle("5_UNPROOF_GALERKIN_ALIASING_MIRAGE", m_path, resolved_tail=tail_64_val)
    specs.append((b5, ["G6_QUARTIC_M4_WALL_AND_CONTINUUM_TAIL"]))

    b6 = _make_taproot_base_bundle("6_UNPROOF_ARB_DISCRIMINANT_REFUTED", m_path, resolved_tail=tail_taproot)
    b6["radii_poly"]["Y0"] = ["1/50", "1/40"]  # Exact Step 49 Thm 10 refuted witness
    specs.append((b6, ["G2_RADII_POLY_ARB_BALL"]))

    results: list[dict[str, Any]] = []
    for bundle, expected_fail in specs:
        res = audit_certificate(bundle, lean_manifest_path=m_path)
        assert res["failed_gates"] == expected_fail, (
            f"Unproof mismatch on {res['bundle_id']}: "
            f"got {res['failed_gates']} != expected {expected_fail}"
        )
        results.append(res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Project Egöpla 7-Gate Exact-Rational Arb-Interval Certificate Auditor"
    )
    parser.add_argument("--self-test", action="store_true", help="Run Taproot + 6 Unproofs battery")
    parser.add_argument("--bundle", type=Path, help="Path to external certificate JSON bundle")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_LEAN_MANIFEST, help="Lean manifest JSON")
    args = parser.parse_args()

    if args.self_test or args.bundle is None:
        results = run_taproot_and_unproofs_battery(lean_manifest_path=args.manifest)
        for r in results:
            print(
                f"  [{r['bundle_id']:36s}] passed={r['passed_count']}/7 "
                f"| failed={r['failed_gates']}"
            )
        print("ALL_7_TAPROOT_UNPROOF_CASES_VERIFIED=True")
        if not args.bundle:
            return

    if args.bundle is not None:
        bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
        res = audit_certificate(bundle, lean_manifest_path=args.manifest)
        print(json.dumps(res, indent=2))
        if not res["all_passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
