# SOFIA Repository Audit: egoepla

- **Attestation:** `probabilistic_structural`
- **Overall Belnap-Carroll Standing:** **CONFLICT**
- **Seal SHA-256:** `12f42241df760486f0a2373e94aa49308df0b66cf719a3ed3b9760c5991735f5`

- **Target Root:** `C:\Users\Vivian\Desktop\DreamLLM\egoepla`
- **Total Audited Files:** `107` (truncated=`False`)
- **Counts:** RED=`91` | EMPTY=`3` | GREY=`0` | CONFLICT=`13`

### Non-RED Findings (Offending or Unmanifested Files)

| File | Kind | Standing | Detail |
|---|---|---|---|
| `lean_continuum/NavierStokesContinuum.lean` | lean | **EMPTY** | Tier=TIER_0_WINNING (ONE) | kernel=static_lint_only_no_kernel_manifest | decls=0 | sorry=0 | classical=0 | SCCs=0 |
| `lean_continuum/NavierStokesContinuum/AxiomAudit51.lean` | lean | **EMPTY** | Tier=TIER_0_WINNING (ONE) | kernel=static_lint_only_no_kernel_manifest | decls=0 | sorry=0 | classical=0 | SCCs=0 |
| `lean_continuum/NavierStokesContinuum/DiscretelySelfSimilarCascadeAndDissipationValveObstruction.lean` | lean | **EMPTY** | Tier=TIER_0_WINNING (FAX_EXACT) | kernel=static_lint_only_no_kernel_manifest | decls=20 | sorry=0 | classical=0 | SCCs=0 |
| `lean_continuum/NavierStokesContinuum/FourierBasisTorus3.lean` | lean | **CONFLICT** | Tier=TIER_1_PARSIMONY_AFFINE (AFFINE_RESIDUAL) | kernel=kernel_manifest_locked:step50_manifest.json | decls=18 | sorry=0 | classical=0 | SCCs=0 |
| `lean_continuum/NavierStokesContinuum/InfiniteRieszSobolevBiotSavart.lean` | lean | **CONFLICT** | Tier=TIER_1_PARSIMONY_AFFINE (AFFINE_RESIDUAL) | kernel=kernel_manifest_locked:step50_manifest.json | decls=30 | sorry=0 | classical=0 | SCCs=0 |
| `lean_continuum/NavierStokesContinuum/LargeDataLocalRegularityAndBlowupCriteria.lean` | lean | **CONFLICT** | Tier=TIER_1_PARSIMONY_AFFINE (AFFINE_RESIDUAL) | kernel=kernel_manifest_locked:step50_manifest.json | decls=49 | sorry=0 | classical=0 | SCCs=0 |
| `lean_continuum/NavierStokesContinuum/PhaseDispersionSplittingAndHilbertCoherenceObstruction.lean` | lean | **CONFLICT** | Tier=TIER_1_PARSIMONY_AFFINE (AFFINE_RESIDUAL) | kernel=kernel_manifest_locked:step50_manifest.json | decls=15 | sorry=0 | classical=0 | SCCs=0 |
| `lean_continuum/NavierStokesContinuum/PhysicalSpaceTorus3AndBetchovIntegral.lean` | lean | **CONFLICT** | Tier=TIER_1_PARSIMONY_AFFINE (AFFINE_RESIDUAL) | kernel=kernel_manifest_locked:step50_manifest.json | decls=33 | sorry=0 | classical=0 | SCCs=0 |
| `lean_continuum/NavierStokesContinuum/PythagoreanPalinstrophyAndDirectionalCoherence.lean` | lean | **CONFLICT** | Tier=TIER_1_PARSIMONY_AFFINE (AFFINE_RESIDUAL) | kernel=kernel_manifest_locked:step50_manifest.json | decls=41 | sorry=0 | classical=0 | SCCs=0 |
| `lean_continuum/NavierStokesContinuum/TimeDependentNavierStokesAndEnergy.lean` | lean | **CONFLICT** | Tier=TIER_1_PARSIMONY_AFFINE (AFFINE_RESIDUAL) | kernel=kernel_manifest_locked:step50_manifest.json | decls=23 | sorry=0 | classical=0 | SCCs=0 |
| `lean_continuum/NavierStokesContinuum/Torus3D.lean` | lean | **CONFLICT** | Tier=TIER_2_UNIFORMITY (NON_UNIFORM) | kernel=kernel_manifest_locked:step50_manifest.json | decls=24 | sorry=0 | classical=3 | SCCs=0 |
| `lean_continuum/NavierStokesContinuum/VorticityMagnitudeDirectionAndPeakHammer.lean` | lean | **CONFLICT** | Tier=TIER_1_PARSIMONY_AFFINE (AFFINE_RESIDUAL) | kernel=kernel_manifest_locked:step50_manifest.json | decls=40 | sorry=0 | classical=0 | SCCs=0 |
| `ns_adversarial_lab/audit_external_certificate.py` | py | **CONFLICT** | CONFLICT: k4=['main'], omega=[] |
| `ns_adversarial_lab/experiment3_gclm_bifurcation_lab.py` | py | **CONFLICT** | CONFLICT: k4=['newton_solve', 'run_dynamic_gclm_rollout'], omega=[] |
| `ns_adversarial_lab/experiment4_axisym_3d_euler_ns_lab.py` | py | **CONFLICT** | CONFLICT: k4=['run_3d_regime'], omega=[] |
| `ns_adversarial_lab/experiment5_axis_tornado_hammer_lab.py` | py | **CONFLICT** | CONFLICT: k4=['run_tornado_regime'], omega=[] |

---
### Governance & Scope Boundaries
- **Node 0 / Node 1 / Node 2:** Deterministic audit receipt; bounded Z3 `unsat` applies strictly within its stated `bounded_scope`.
- **Lean 4 / Isabelle:** Unmanifested Lean files remain capped at `EMPTY` (`static_lint_only_no_kernel_manifest`); any Isabelle `.thy` exports remain `isabelle_locally_verified=False` unless verified by local Isabelle CLI.
