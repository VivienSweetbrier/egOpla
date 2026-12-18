import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(r"C:\Users\Vivian\Desktop\DreamLLM\bsa-r\lean_continuum")
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

TRACKED_FILES = [
    "lean-toolchain",
    "lakefile.toml",
    "lake-manifest.json",
    "NavierStokesContinuum.lean",
    "NavierStokesContinuum/Torus3D.lean",
    "NavierStokesContinuum/RealTensorIdentities.lean",
    "NavierStokesContinuum/FourierTorusL2.lean",
    "NavierStokesContinuum/FourierBasisTorus3.lean",
    "NavierStokesContinuum/InfiniteRieszSobolevBiotSavart.lean",
    "NavierStokesContinuum/TimeDependentNavierStokesAndEnergy.lean",
    "NavierStokesContinuum/GalerkinEnstrophyAndSobolevEmbedding.lean",
    "NavierStokesContinuum/PhysicalSpaceTorus3AndBetchovIntegral.lean",
    "NavierStokesContinuum/LargeDataLocalRegularityAndBlowupCriteria.lean",
    "NavierStokesContinuum/ScaleInvariantCriticalRegularityAndMiddleWindow.lean",
    "NavierStokesContinuum/LeiLinCriticalSpaceAndContinuumPressurePoisson.lean",
    "NavierStokesContinuum/LargeCriticalDataAnd3DStabilityAround25D.lean",
    "NavierStokesContinuum/PythagoreanPalinstrophyAndDirectionalCoherence.lean",
    "NavierStokesContinuum/VorticityMagnitudeDirectionAndPeakHammer.lean",
    "NavierStokesContinuum/AxisymmetricSwirlTornadoAndLiouvilleObstruction.lean",
    "NavierStokesContinuum/ReconnectionTwistBrakeAndIterativeCascadeObstruction.lean",
    "NavierStokesContinuum/KelvinCirculationHydraAndMultisetOrdinalObstruction.lean",
    "NavierStokesContinuum/PhaseDispersionSplittingAndHilbertCoherenceObstruction.lean",
    "NavierStokesContinuum/WellQuasiOrderMinorRecurrenceAndAntiMutationObstruction.lean",
    "NavierStokesContinuum/KirchhoffK4WheatstoneBridgeAndProcrustesHolonomyObstruction.lean",
    "NavierStokesContinuum/DeviatoricVonMisesTrescaLodeAndSaddleFeedbackObstruction.lean",
    "NavierStokesContinuum/TernaryLodeSheetTaxAndTwoRegionBetchovObstruction.lean",
    "NavierStokesContinuum/DiscretelySelfSimilarPeriodicIsometryAndOriginSheetAudit.lean",
    "NavierStokesContinuum/AzimuthalPalinstrophyWallAndCriticalThresholdScaling.lean",
    "NavierStokesContinuum/HonestyAsRelationCechCocycleAndGoombaObstruction.lean",
    "NavierStokesContinuum/NewtonKantorovichInverseCertificateAndRadiiPolynomialAudit.lean",
    "NavierStokesContinuum/InfrabayesianLudicsAndFairSkepticCasuistry.lean",
    "NavierStokesContinuum/DiscretelySelfSimilarCascadeAndDissipationValveObstruction.lean",
    "NavierStokesContinuum/AxiomAudit.lean",
    "NavierStokesContinuum/AxiomAudit28.lean",
    "NavierStokesContinuum/AxiomAudit29.lean",
    "NavierStokesContinuum/AxiomAudit30.lean",
    "NavierStokesContinuum/AxiomAudit31.lean",
    "NavierStokesContinuum/AxiomAudit32.lean",
    "NavierStokesContinuum/AxiomAudit33.lean",
    "NavierStokesContinuum/AxiomAudit34.lean",
    "NavierStokesContinuum/AxiomAudit35.lean",
    "NavierStokesContinuum/AxiomAudit36.lean",
    "NavierStokesContinuum/AxiomAudit37.lean",
    "NavierStokesContinuum/AxiomAudit38.lean",
    "NavierStokesContinuum/AxiomAudit39.lean",
    "NavierStokesContinuum/AxiomAudit40.lean",
    "NavierStokesContinuum/AxiomAudit41.lean",
    "NavierStokesContinuum/AxiomAudit42.lean",
    "NavierStokesContinuum/AxiomAudit43.lean",
    "NavierStokesContinuum/AxiomAudit44.lean",
    "NavierStokesContinuum/AxiomAudit45.lean",
    "NavierStokesContinuum/AxiomAudit46.lean",
    "NavierStokesContinuum/AxiomAudit47.lean",
    "NavierStokesContinuum/AxiomAudit48.lean",
    "NavierStokesContinuum/AxiomAudit49.lean",
    "NavierStokesContinuum/AxiomAudit50.lean",
    "NavierStokesContinuum/AxiomAudit51.lean",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode, proc.stdout


def main() -> None:
    build_rc, build_out = run_cmd(["lake", "build"])
    audit_rc, audit_out = run_cmd(
        ["lake", "env", "lean", "NavierStokesContinuum/AxiomAudit51.lean"]
    )

    warnings = [
        line for line in (build_out + "\n" + audit_out).splitlines()
        if "warning:" in line.lower()
    ]
    sorry_hits = [
        line for line in audit_out.splitlines()
        if "sorryax" in line.lower() or "sorry" in line.lower()
    ]

    thm_axioms: dict[str, list[str]] = {}
    bad_axioms: dict[str, list[str]] = {}
    for m in re.finditer(
        r"^'([^']+)'\s+depends on axioms:\s+\[([^\]]*)\]",
        audit_out,
        flags=re.MULTILINE | re.DOTALL,
    ):
        name = m.group(1)
        axs = [a.strip() for a in m.group(2).split(",") if a.strip()]
        thm_axioms[name] = axs
        disallowed = [a for a in axs if a not in ALLOWED_AXIOMS]
        if disallowed:
            bad_axioms[name] = disallowed
    for m2 in re.finditer(
        r"^'([^']+)'\s+does not depend on any axioms",
        audit_out,
        flags=re.MULTILINE,
    ):
        thm_axioms[m2.group(1)] = []

    hashes = {rel: sha256_file(ROOT / rel) for rel in TRACKED_FILES}

    all_ok = (
        build_rc == 0
        and audit_rc == 0
        and len(warnings) == 0
        and len(sorry_hits) == 0
        and len(bad_axioms) == 0
        and len(thm_axioms) == 10
    )

    manifest = {
        "step": 51,
        "package": "NavierStokesContinuum",
        "toolchain": "leanprover/lean4:v4.35.0",
        "mathlib_rev": "v4.35.0",
        "external_forcing_f_identically_zero": True,
        "build_rc": build_rc,
        "audit_rc": audit_rc,
        "warning_count": len(warnings),
        "warnings": warnings,
        "sorry_hits": sorry_hits,
        "audited_theorem_count": len(thm_axioms),
        "audited_theorems": thm_axioms,
        "bad_axioms": bad_axioms,
        "file_sha256": hashes,
        "all_ok": all_ok,
    }
    (ROOT / "step51_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"BUILD_RC={build_rc} AUDIT_RC={audit_rc} WARNINGS={len(warnings)} SORRY={len(sorry_hits)}")
    print(f"AUDITED_THEOREMS={len(thm_axioms)} BAD_AXIOMS={bad_axioms}")
    print(f"STEP51_VERDICT: all_ok={all_ok} theorems={len(thm_axioms)} sorry={len(sorry_hits)} warnings={len(warnings)}")
    if not all_ok:
        print("=== BUILD_OUT ===")
        print(build_out[-3000:])
        print("=== AUDIT_OUT ===")
        print(audit_out)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
