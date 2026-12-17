"""Portable Project Egöpla v1.2 Integrity & Lean 4 Verifier (K4-free)."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
LEAN_ROOT = ROOT / "lean_continuum"
LAB_ROOT = ROOT / "ns_adversarial_lab"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

EXPECTED_STEPS = 24
EXPECTED_THEOREMS = 274
EXPECTED_EXPS = 20
EXPECTED_AUDIT_FILES = 24


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _check_single_hash(base_dir: Path, rel: str, expected: str) -> dict[str, str] | None:
    target = base_dir / rel
    if not target.exists():
        return {"file": rel, "expected": expected, "actual": "MISSING"}
    actual = sha256_file(target)
    if actual != expected:
        return {"file": rel, "expected": expected, "actual": actual}
    return None


def _check_lean_manifest_drift() -> list[dict[str, str]]:
    step50 = json.loads((LEAN_ROOT / "step50_manifest.json").read_text(encoding="utf-8"))
    drift: list[dict[str, str]] = []
    for rel, expected in step50["file_sha256"].items():
        hit = _check_single_hash(LEAN_ROOT, rel, str(expected))
        if hit is not None:
            drift.append(hit)
    return drift


def _check_lab_script_drift(ledger: dict[str, Any]) -> list[dict[str, str]]:
    drift: list[dict[str, str]] = []
    for exp in ledger["experiments"]:
        rel = "solver_3d.py" if exp["experiment"] == 1 else str(exp["script"])
        hit = _check_single_hash(LAB_ROOT, rel, str(exp.get("script_sha256", "")))
        if hit is not None:
            drift.append(hit)
    return drift


def verify_sha256_integrity() -> tuple[dict[str, Any], list[dict[str, str]], list[dict[str, str]]]:
    ledger = json.loads((ROOT / "egoepla_capstone_ledger.json").read_text(encoding="utf-8"))
    return ledger, _check_lean_manifest_drift(), _check_lab_script_drift(ledger)


def _run_single_axiom_audit(f: Path) -> tuple[str, subprocess.CompletedProcess[str]]:
    proc = subprocess.run(
        ["lake", "env", "lean", str(f)],
        cwd=str(LEAN_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return f.name, proc


def _has_disallowed_axioms(stdout: str) -> bool:
    for m in re.finditer(r"depends on axioms:\s+\[([^\]]*)\]", stdout):
        axs = {a.strip() for a in m.group(1).split(",") if a.strip()}
        if axs - ALLOWED_AXIOMS:
            return True
    return False


def _evaluate_audit_output(
    name: str, proc: subprocess.CompletedProcess[str]
) -> tuple[int, tuple[str, int, bool, bool] | None]:
    has_sorry = "sorry" in proc.stdout.lower()
    disallowed = _has_disallowed_axioms(proc.stdout)
    thm_count = len(
        re.findall(r"^[^ \n].*(?:depends on axioms|does not depend on any axioms)", proc.stdout, re.M)
    )
    bad = (name, proc.returncode, has_sorry, disallowed) if (proc.returncode != 0 or has_sorry or disallowed) else None
    return thm_count, bad


def verify_lean_build_and_axioms() -> tuple[int, int, list[tuple[str, int, bool, bool]]]:
    proc = subprocess.run(
        ["lake", "build"],
        cwd=str(LEAN_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        raise SystemExit(1)

    audit_files = sorted((LEAN_ROOT / "NavierStokesContinuum").glob("AxiomAudit*.lean"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_run_single_axiom_audit, audit_files))

    bad_files: list[tuple[str, int, bool, bool]] = []
    total_theorems = 0
    for name, p in results:
        thms, bad = _evaluate_audit_output(name, p)
        total_theorems += thms
        if bad is not None:
            bad_files.append(bad)
    return len(audit_files), total_theorems, bad_files


def _check_integrity_ok(
    ledger: dict[str, Any], lean_drift: list[dict[str, str]], lab_drift: list[dict[str, str]]
) -> bool:
    return (
        int(ledger["total_steps"]) == EXPECTED_STEPS
        and int(ledger["total_audited_theorems"]) == EXPECTED_THEOREMS
        and int(ledger["total_experiments"]) == EXPECTED_EXPS
        and bool(ledger["all_steps_ok"])
        and len(lean_drift) == 0
        and len(lab_drift) == 0
    )


def _print_drift(lean_drift: list[dict[str, str]], lab_drift: list[dict[str, str]]) -> None:
    if lean_drift:
        print("LEAN_DRIFT_DETAIL:", lean_drift)
    if lab_drift:
        print("LAB_DRIFT_DETAIL:", lab_drift)


def _report_and_abort(
    ledger: dict[str, Any], lean_drift: list[dict[str, str]], lab_drift: list[dict[str, str]], ok: bool
) -> None:
    print(
        f"LEAN_DRIFT={len(lean_drift)} LAB_DRIFT={len(lab_drift)} "
        f"STEPS={int(ledger['total_steps'])} THEOREMS={int(ledger['total_audited_theorems'])} "
        f"EXPS={int(ledger['total_experiments'])} ALL_STEPS_OK={bool(ledger['all_steps_ok'])}"
    )
    if not ok:
        _print_drift(lean_drift, lab_drift)
        raise SystemExit(1)


def _run_build_check() -> None:
    files_n, audited_n, bad_files = verify_lean_build_and_axioms()
    print(f"BUILD_AUDIT_FILES={files_n} AUDITED_THEOREMS={audited_n} BAD_FILES={bad_files}")
    if files_n != EXPECTED_AUDIT_FILES or audited_n != EXPECTED_THEOREMS or bad_files:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Portable Project Egöpla v1.2 Integrity & Lean 4 Verifier")
    parser.add_argument("--build", action="store_true", help="Run lake build and sweep all 24 AxiomAudit*.lean files")
    args = parser.parse_args()

    ledger, lean_drift, lab_drift = verify_sha256_integrity()
    ok = _check_integrity_ok(ledger, lean_drift, lab_drift)
    _report_and_abort(ledger, lean_drift, lab_drift, ok)
    if args.build:
        _run_build_check()
    print("EGOPLA_VERDICT=OK")


if __name__ == "__main__":
    main()
