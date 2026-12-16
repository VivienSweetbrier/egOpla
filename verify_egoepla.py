import argparse
import concurrent.futures
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LEAN_ROOT = ROOT / "lean_continuum"
LAB_ROOT = ROOT / "ns_adversarial_lab"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256_integrity() -> tuple[dict, list[dict], list[dict]]:
    ledger = json.loads((ROOT / "egoepla_capstone_ledger.json").read_text(encoding="utf-8"))
    step47 = json.loads((LEAN_ROOT / "step47_manifest.json").read_text(encoding="utf-8"))

    lean_drift: list[dict] = []
    for rel, expected in step47["file_sha256"].items():
        target = LEAN_ROOT / rel
        if not target.exists():
            lean_drift.append({"file": rel, "expected": expected, "actual": "MISSING"})
            continue
        actual = sha256_file(target)
        if actual != expected:
            lean_drift.append({"file": rel, "expected": expected, "actual": actual})

    lab_drift: list[dict] = []
    for exp in ledger["experiments"]:
        exp_num = exp["experiment"]
        expected = exp.get("script_sha256", "")
        if exp_num == 1:
            target = LAB_ROOT / "solver_3d.py"
        else:
            target = LAB_ROOT / exp["script"]
        if not target.exists():
            lab_drift.append({"file": target.name, "expected": expected, "actual": "MISSING"})
            continue
        actual = sha256_file(target)
        if actual != expected:
            lab_drift.append({"file": target.name, "expected": expected, "actual": actual})

    return ledger, lean_drift, lab_drift


def verify_lean_build_and_axioms() -> tuple[int, int, list]:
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

    def run_audit(f: Path):
        p = subprocess.run(
            ["lake", "env", "lean", str(f)],
            cwd=str(LEAN_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return f.name, p

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(run_audit, audit_files))

    bad_files = []
    total_theorems = 0
    for name, p in results:
        has_sorry = "sorry" in p.stdout.lower()
        disallowed = False
        for m in re.finditer(r"depends on axioms:\s+\[([^\]]*)\]", p.stdout):
            axs = {a.strip() for a in m.group(1).split(",") if a.strip()}
            if axs - ALLOWED_AXIOMS:
                disallowed = True
        if p.returncode != 0 or has_sorry or disallowed:
            bad_files.append((name, p.returncode, has_sorry, disallowed))
        total_theorems += len(
            re.findall(r"^[^ \n].*(?:depends on axioms|does not depend on any axioms)", p.stdout, re.M)
        )

    return len(audit_files), total_theorems, bad_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Portable Project Egöpla Integrity & Lean 4 Verifier")
    parser.add_argument("--build", action="store_true", help="Also run lake build and sweep all 21 AxiomAudit*.lean files")
    args = parser.parse_args()

    ledger, lean_drift, lab_drift = verify_sha256_integrity()
    steps = int(ledger["total_steps"])
    theorems = int(ledger["total_audited_theorems"])
    exps = int(ledger["total_experiments"])
    all_steps_ok = bool(ledger["all_steps_ok"])

    ok = (
        steps == 21
        and theorems == 244
        and exps == 18
        and all_steps_ok
        and len(lean_drift) == 0
        and len(lab_drift) == 0
    )

    print(
        f"LEAN_DRIFT={len(lean_drift)} LAB_DRIFT={len(lab_drift)} "
        f"STEPS={steps} THEOREMS={theorems} EXPS={exps} "
        f"ALL_STEPS_OK={all_steps_ok}"
    )

    if not ok:
        if lean_drift:
            print("LEAN_DRIFT_DETAIL:", lean_drift)
        if lab_drift:
            print("LAB_DRIFT_DETAIL:", lab_drift)
        raise SystemExit(1)

    if args.build:
        files_n, audited_n, bad_files = verify_lean_build_and_axioms()
        print(f"BUILD_AUDIT_FILES={files_n} AUDITED_THEOREMS={audited_n} BAD_FILES={bad_files}")
        if files_n != 21 or audited_n != 244 or bad_files:
            raise SystemExit(1)

    print("EGOPLA_VERDICT=OK")


if __name__ == "__main__":
    main()
