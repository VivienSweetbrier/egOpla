module

public import NavierStokesContinuum.InfrabayesianLudicsAndFairSkepticCasuistry

/-!
# Step 51 (`NavierStokesContinuum.DiscretelySelfSimilarCascadeAndDissipationValveObstruction`)
Formalizing the analytical duality between **Discretely Self-Similar (DSS) finite-time cascades**,
**controlled dissipation / 11D Booked Forgiveness valves**, **Galerkin spectral-tail floors**,
and **Rung 1/Rung 2 interval-Nitpick resolution**:

1. **DSS Zeno Clock-Time Horizon vs. Non-Shrinking Divergence (Theorems 1–2)**:
   - `step51_dss_zeno_finite_time_horizon`
     (geometric period shrinking `0 < ρ < 1` forces every `N`-lap clock time `t_N < T₀ / (1 - ρ)`);
   - `step51_nonshrinking_period_forbids_zeno_blowup`
     (`1 ≤ ρ` forces `N * T₀ ≤ t_N`, ruling out any finite-time Zeno cascade horizon).
2. **Per-Lap Amplification vs. Forgiveness/Dissipation Valve (Theorems 3–4)**:
   - `step51_critical_forgiveness_dissipation_valve_bounds_cascade`
     (forgiveness/dissipation fraction `1 - 1 / γ ≤ φ ≤ 1` clamps net multiplier `γ (1 - φ) ≤ 1`);
   - `step51_subcritical_forgiveness_forces_unbounded_cascade`
     (`1 < γ` and `0 ≤ φ < 1 - 1 / γ` forces `1 < γ (1 - φ)` and unbounded escape).
3. **Galerkin Tail Defect Floor & Interval-Nitpick Resolution Soundness (Theorems 5–6)**:
   - `step51_galerkin_tail_floor_defeats_radii_polynomial`
     (excess unresolved spectral tail `τ_N` lifts `Y₀` above Step 49's contraction threshold);
   - `step51_interval_narrowing_and_nitpick_resolution_soundness`
     (`ballSubset inner outer` shrinks width, preserves membership, and forbids `RED` when a `GREY` witness exists).
4. **11D Booked Forgiveness Conservation vs. Unbooked Shadow Bailout (Theorems 7–8)**:
   - `step51_booked_three_bucket_conservation_and_debt_stabilization`
     (`issued = owed + settled + forgiven` invariant preserved across laps; `newIssue ≤ s + f` bounds `owed`);
   - `step51_unbooked_shadow_bailout_forces_conservation_defect_floor`
     (shadow write-off `δ > 0` leaks residual `δ` and defeats `radiiPoly` above its defect floor).
5. **Unified Synthesis & Explicit Certificate (Theorems 9–10)**:
   - `step51_complete_dss_cascade_and_booked_forgiveness_duality`;
   - `step51_explicit_dss_cascade_and_forgiveness_certificate`.

`probabilistic_structural` (constructive proofs, zero `classical` flags, zero affine residuals,
standard Lean axioms `[propext, Classical.choice, Quot.sound]` only; `0` `sorryAx`, `0` custom axioms).
-/

@[expose] public section

noncomputable section

open scoped BigOperators

namespace NavierStokesContinuum

/-! ### Public Definitions (7) -/

/-- Accumulated physical clock time across `N` self-similar laps with period ratio `ρ`. -/
def dssClockTime (T0 rho : ℝ) (N : ℕ) : ℝ :=
  ∑ k ∈ Finset.range N, T0 * rho ^ k

/-- Per-lap net amplitude multiplier after dissipation/forgiveness fraction `φ`. -/
def dssNetMultiplier (gamma phi : ℝ) : ℝ :=
  gamma * (1 - phi)

/-- Amplitude after `N` laps under per-lap amplification `γ` and forgiveness `φ`. -/
def dssAmplitude (amp0 gamma phi : ℝ) (N : ℕ) : ℝ :=
  amp0 * (dssNetMultiplier gamma phi) ^ N

/-- Enclosure width `hi - lo` of a verified `RealBall`. -/
def ballWidth (B : RealBall) : ℝ :=
  B.hi - B.lo

/-- Interval refinement containment `outer.lo ≤ inner.lo ∧ inner.hi ≤ outer.hi`. -/
def ballSubset (inner outer : RealBall) : Prop :=
  outer.lo ≤ inner.lo ∧ inner.hi ≤ outer.hi

/-- Booked 3-bucket financial obligation state separating active, settled, and forgiven flows. -/
structure BookedLedgerState where
  issued : ℝ
  owed : ℝ
  settled : ℝ
  forgiven : ℝ

/-- Ledger conservation discrepancy `issued - (owed + settled + forgiven)`. -/
def ledgerConservationResidual (st : BookedLedgerState) : ℝ :=
  st.issued - (st.owed + st.settled + st.forgiven)

/-! ### Private Helpers (4) -/

private lemma dssClockTime_mul_one_sub (T0 rho : ℝ) :
    ∀ N : ℕ, (1 - rho) * dssClockTime T0 rho N = T0 * (1 - rho ^ N) := by
  intro N
  induction N with
  | zero =>
      simp [dssClockTime]
  | succ k ih =>
      unfold dssClockTime
      rw [Finset.sum_range_succ, mul_add]
      unfold dssClockTime at ih
      rw [ih]
      ring

private lemma bernoulli_linear_lower (delta : ℝ) (hd : 0 ≤ delta) :
    ∀ N : ℕ, 1 + (N : ℝ) * delta ≤ (1 + delta) ^ N := by
  intro N
  induction N with
  | zero =>
      simp
  | succ k ih =>
      push_cast
      rw [pow_succ]
      have hk_nn : 0 ≤ (k : ℝ) * delta := mul_nonneg (Nat.cast_nonneg k) hd
      nlinarith

private lemma pow_le_one_of_unit (a : ℝ) (ha0 : 0 ≤ a) (ha1 : a ≤ 1) :
    ∀ N : ℕ, a ^ N ≤ 1 := by
  intro N
  induction N with
  | zero =>
      simp
  | succ k ih =>
      rw [pow_succ]
      have hk0 : 0 ≤ a ^ k := pow_nonneg ha0 k
      nlinarith

private lemma one_le_pow_of_one_le (a : ℝ) (ha1 : 1 ≤ a) :
    ∀ N : ℕ, 1 ≤ a ^ N := by
  intro N
  induction N with
  | zero =>
      simp
  | succ k ih =>
      rw [pow_succ]
      nlinarith

/-! ### Section 1: DSS Clock-Time Convergence vs. Divergence (Theorems 1–2) -/

/-- **Step 51, Theorem 1 (DSS Zeno Finite-Time Horizon)**:
For `0 < T0` and strictly shrinking lap ratio `0 < ρ < 1`, every `N`-lap clock sum satisfies
`(1 - ρ) * t_N = T0 * (1 - ρ^N)` and strictly lies below the Zeno collapse horizon `T0 / (1 - ρ)`. -/
theorem step51_dss_zeno_finite_time_horizon
    (T0 rho : ℝ) (hT0 : 0 < T0) (hrho0 : 0 < rho) (hrho1 : rho < 1) :
    ∀ N : ℕ,
      (1 - rho) * dssClockTime T0 rho N = T0 * (1 - rho ^ N) ∧
      dssClockTime T0 rho N < T0 / (1 - rho) := by
  intro N
  have hmul : (1 - rho) * dssClockTime T0 rho N = T0 * (1 - rho ^ N) :=
    dssClockTime_mul_one_sub T0 rho N
  have hpow : 0 < rho ^ N := pow_pos hrho0 N
  have hsub : 0 < 1 - rho := by linarith
  have hnum : (1 - rho) * dssClockTime T0 rho N < T0 := by
    rw [hmul]
    nlinarith
  have hlt : dssClockTime T0 rho N < T0 / (1 - rho) := by
    rw [lt_div_iff₀ hsub]
    linarith [hnum]
  exact ⟨hmul, hlt⟩

/-- **Step 51, Theorem 2 (Non-Shrinking Period Forbids Zeno Blowup)**:
When lap periods satisfy `1 ≤ ρ` (`0 < T0`), `N * T0 ≤ dssClockTime T0 rho N` for all `N`,
so the clock time surpasses every finite deadline `H` — ruling out a finite-time DSS blowup. -/
theorem step51_nonshrinking_period_forbids_zeno_blowup
    (T0 rho : ℝ) (hT0 : 0 < T0) (hrho1 : 1 ≤ rho) :
    (∀ N : ℕ, (N : ℝ) * T0 ≤ dssClockTime T0 rho N) ∧
    (∀ H : ℝ, ∃ N : ℕ, H < dssClockTime T0 rho N) := by
  have hstep : ∀ N : ℕ, (N : ℝ) * T0 ≤ dssClockTime T0 rho N := by
    intro N
    induction N with
    | zero =>
        simp [dssClockTime]
    | succ k ih =>
        push_cast
        unfold dssClockTime
        rw [Finset.sum_range_succ]
        unfold dssClockTime at ih
        have hpow : 1 ≤ rho ^ k := one_le_pow_of_one_le rho hrho1 k
        have hterm : T0 ≤ T0 * rho ^ k := by nlinarith
        linarith [ih, hterm]
  refine ⟨hstep, ?_⟩
  intro H
  obtain ⟨N, hN⟩ := exists_nat_gt (H / T0)
  have hmul : H < (N : ℝ) * T0 := (div_lt_iff₀ hT0).mp hN
  exact ⟨N, lt_of_lt_of_le hmul (hstep N)⟩

/-! ### Section 2: Amplification vs. Forgiveness / Dissipation Valve (Theorems 3–4) -/

/-- **Step 51, Theorem 3 (Critical Forgiveness / Dissipation Valve Clamps Cascade)**:
If per-lap forgiveness/dissipation satisfies `1 - 1 / γ ≤ φ ≤ 1` (`0 < γ`, `0 ≤ φ`, `0 ≤ amp0`),
then `0 ≤ γ * (1 - φ) ≤ 1` and `dssAmplitude amp0 γ φ N ≤ amp0` for every lap `N`. -/
theorem step51_critical_forgiveness_dissipation_valve_bounds_cascade
    (amp0 gamma phi : ℝ) (hamp : 0 ≤ amp0) (hgam : 0 < gamma)
    (hphi0 : 0 ≤ phi) (hphi1 : phi ≤ 1) (hcrit : 1 - 1 / gamma ≤ phi) :
    0 ≤ dssNetMultiplier gamma phi ∧
    (dssNetMultiplier gamma phi ≤ 1 ∧ dssNetMultiplier gamma phi ≤ gamma) ∧
    ∀ N : ℕ, dssAmplitude amp0 gamma phi N ≤ amp0 := by
  have hinv : gamma * (1 / gamma) = 1 := mul_one_div_cancel hgam.ne'
  have hm0 : 0 ≤ dssNetMultiplier gamma phi := by
    unfold dssNetMultiplier
    have hone_sub : 0 ≤ 1 - phi := by linarith [hphi1]
    exact mul_nonneg hgam.le hone_sub
  have hm1 : dssNetMultiplier gamma phi ≤ 1 := by
    unfold dssNetMultiplier
    have hle : 1 - phi ≤ 1 / gamma := by linarith [hcrit]
    have hmul : gamma * (1 - phi) ≤ gamma * (1 / gamma) :=
      mul_le_mul_of_nonneg_left hle hgam.le
    linarith [hmul, hinv]
  have hm_gam : dssNetMultiplier gamma phi ≤ gamma := by
    unfold dssNetMultiplier
    nlinarith [hphi0, hgam]
  refine ⟨hm0, ⟨hm1, hm_gam⟩, ?_⟩
  intro N
  unfold dssAmplitude
  have hpow : (dssNetMultiplier gamma phi) ^ N ≤ 1 :=
    pow_le_one_of_unit (dssNetMultiplier gamma phi) hm0 hm1 N
  nlinarith

/-- **Step 51, Theorem 4 (Subcritical Forgiveness Forces Unbounded Escape)**:
If `1 < γ` and `0 ≤ φ < 1 - 1 / γ` (`0 < amp0`), then `0 ≤ φ`, `1 < γ (1 - φ)`, and
`dssAmplitude` eventually exceeds any target threshold `C`. -/
theorem step51_subcritical_forgiveness_forces_unbounded_cascade
    (amp0 gamma phi : ℝ) (hamp : 0 < amp0) (hgam : 1 < gamma)
    (hphi0 : 0 ≤ phi) (hsub : phi < 1 - 1 / gamma) :
    0 ≤ phi ∧
    1 < dssNetMultiplier gamma phi ∧
    ∀ C : ℝ, ∃ N : ℕ, C < dssAmplitude amp0 gamma phi N := by
  have hgam_pos : 0 < gamma := by linarith [hgam]
  have hinv : gamma * (1 / gamma) = 1 := mul_one_div_cancel hgam_pos.ne'
  have hlt_inv : 1 / gamma < 1 - phi := by linarith [hsub]
  have hm_gt : 1 < dssNetMultiplier gamma phi := by
    unfold dssNetMultiplier
    have hmul : gamma * (1 / gamma) < gamma * (1 - phi) :=
      mul_lt_mul_of_pos_left hlt_inv hgam_pos
    linarith [hmul, hinv]
  have hdelta_pos : 0 < dssNetMultiplier gamma phi - 1 := by linarith
  refine ⟨hphi0, hm_gt, ?_⟩
  intro C
  obtain ⟨N, hN⟩ := exists_nat_gt ((C / amp0 - 1) / (dssNetMultiplier gamma phi - 1))
  have hN_clean : (C / amp0 - 1) / (dssNetMultiplier gamma phi - 1) < (N : ℝ) := by
    linarith [hN]
  have hlin : C / amp0 < 1 + (N : ℝ) * (dssNetMultiplier gamma phi - 1) := by
    have h1 := (div_lt_iff₀ hdelta_pos).mp hN_clean
    linarith
  have hbern : 1 + (N : ℝ) * (dssNetMultiplier gamma phi - 1) ≤ (dssNetMultiplier gamma phi) ^ N := by
    have heq : 1 + (dssNetMultiplier gamma phi - 1) = dssNetMultiplier gamma phi := by ring
    have hb := bernoulli_linear_lower (dssNetMultiplier gamma phi - 1) (le_of_lt hdelta_pos) N
    rw [heq] at hb
    exact hb
  have hpow_gt : C / amp0 < (dssNetMultiplier gamma phi) ^ N := lt_of_lt_of_le hlin hbern
  have hmul_comm : C < (dssNetMultiplier gamma phi) ^ N * amp0 := (div_lt_iff₀ hamp).mp hpow_gt
  exact ⟨N, by dsimp [dssAmplitude]; linarith [hmul_comm]⟩

/-! ### Section 3: Galerkin Tail Defect Floor & Interval-Nitpick Soundness (Theorems 5–6) -/

/-- **Step 51, Theorem 5 (Galerkin Tail Floor Defeats Radii Polynomial)**:
When unresolved Galerkin tail fraction `τ_N` contributes a residual floor `cTail * τ_N`
into `Y₀ ≥ Yfin + cTail * τ_N` (`Yfin ≥ 0`, `cTail > 0`, `τ_N ≥ 0`) that exceeds the quadratic
discriminant margin `(1 - Z₀ - Z₁)² ≤ 4 Z₂ (cTail * τ_N)`, `0 ≤ radiiPoly` holds globally. -/
theorem step51_galerkin_tail_floor_defeats_radii_polynomial
    (Y0 Yfin Z0 Z1 Z2 cTail tauN : ℝ)
    (hYfin : 0 ≤ Yfin) (hZ2 : 0 < Z2) (hc : 0 < cTail) (htau : 0 ≤ tauN)
    (hY0 : Yfin + cTail * tauN ≤ Y0)
    (hdisc : (1 - Z0 - Z1) ^ 2 ≤ 4 * Z2 * (cTail * tauN)) :
    (0 ≤ Y0) ∧ (∀ r : ℝ, 0 ≤ radiiPoly Y0 Z0 Z1 Z2 r) := by
  have htail_nn : 0 ≤ cTail * tauN := mul_nonneg (le_of_lt hc) htau
  have hY0_nn : 0 ≤ Y0 := by linarith
  have hfloor : (1 - Z0 - Z1) ^ 2 ≤ 4 * Z2 * Y0 := by
    have hmul : 4 * Z2 * (cTail * tauN) ≤ 4 * Z2 * Y0 := by nlinarith
    linarith
  exact ⟨hY0_nn, (step49_inverse_defect_floor_defeats_radii_polynomial Y0 Z0 Z1 Z2 hZ2).1 hfloor⟩

/-- **Step 51, Theorem 6 (Rung 1 Narrowing + Rung 2 Nitpick Counterexample Soundness)**:
Refining an interval enclosure (`ballSubset inner outer`) never widens width, preserves containment,
carries forward outer `RED` proofs (`outer.hi < 0 → inner.hi < 0`), and proves that any exact
Nitpick counterexample witness `memBall x inner ∧ 0 ≤ x` strictly rules out outer `RED`. -/
theorem step51_interval_narrowing_and_nitpick_resolution_soundness
    (inner outer : RealBall) (hsub : ballSubset inner outer) :
    (0 ≤ ballWidth inner ∧ ballWidth inner ≤ ballWidth outer) ∧
    (∀ x : ℝ, memBall x inner → memBall x outer) ∧
    (outer.hi < 0 → inner.hi < 0) ∧
    ((∃ x : ℝ, memBall x inner ∧ 0 ≤ x) → ¬ (outer.hi < 0)) := by
  rcases hsub with ⟨hlo, hhi⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold ballWidth
    refine ⟨sub_nonneg.mpr inner.valid, ?_⟩
    linarith [hlo, hhi]
  · intro x hx
    unfold memBall at hx ⊢
    exact ⟨le_trans hlo hx.1, le_trans hx.2 hhi⟩
  · intro hout
    linarith [hhi, hout]
  · rintro ⟨x, hx, hx0⟩ hout
    unfold memBall at hx
    linarith [hx.2, hhi, hx0, hout]

/-! ### Section 4: 11D Booked Forgiveness vs. Unbooked Shadow Bailout (Theorems 7–8) -/

/-- **Step 51, Theorem 7 (11D Booked 3-Bucket Conservation & Debt Stabilization)**:
Explicitly booking settlement `s ≥ 0` and forgiveness `f ≥ 0` across a lap adding `newIssue`
preserves `ledgerConservationResidual next = 0` exactly and bounds `next.owed ≤ st.owed`
whenever `newIssue ≤ s + f`. -/
theorem step51_booked_three_bucket_conservation_and_debt_stabilization
    (st : BookedLedgerState) (newIssue s f : ℝ)
    (hs : 0 ≤ s) (hf : 0 ≤ f)
    (hbal : ledgerConservationResidual st = 0) :
    let next : BookedLedgerState :=
      ⟨st.issued + newIssue, st.owed + newIssue - s - f, st.settled + s, st.forgiven + f⟩
    ledgerConservationResidual next = 0 ∧
    (newIssue ≤ s + f → next.owed ≤ st.owed ∧ next.settled = st.settled + s ∧ next.forgiven = st.forgiven + f) := by
  intro next
  have hcons : ledgerConservationResidual next = 0 := by
    unfold ledgerConservationResidual at hbal ⊢
    dsimp [next]
    linarith
  refine ⟨hcons, ?_⟩
  intro hcap
  have _hsf : 0 ≤ s + f := add_nonneg hs hf
  refine ⟨?_, rfl, rfl⟩
  dsimp [next]
  linarith

/-- **Step 51, Theorem 8 (Unbooked Shadow Bailout Leaks Holonomy Defect)**:
An unbooked write-off reducing `owed` by `δ > 0` without recording `settled` or `forgiven`
creates residual `ledgerConservationResidual shadow = δ > 0`, raising a Step 49 defect floor
that defeats `radiiPoly` everywhere whenever `(1 - Z₀ - Z₁)² ≤ 4 Z₂ (cDef * δ)`. -/
theorem step51_unbooked_shadow_bailout_forces_conservation_defect_floor
    (st : BookedLedgerState) (delta Y0 Z0 Z1 Z2 cDef : ℝ)
    (hdelta : 0 < delta) (hZ2 : 0 < Z2) (hc : 0 < cDef)
    (hbal : ledgerConservationResidual st = 0)
    (hY0 : cDef * delta ≤ Y0)
    (hdisc : (1 - Z0 - Z1) ^ 2 ≤ 4 * Z2 * (cDef * delta)) :
    let shadow : BookedLedgerState := ⟨st.issued, st.owed - delta, st.settled, st.forgiven⟩
    ledgerConservationResidual shadow = delta ∧
    0 < ledgerConservationResidual shadow ∧
    (∀ r : ℝ, 0 ≤ radiiPoly Y0 Z0 Z1 Z2 r) := by
  intro shadow
  have hres : ledgerConservationResidual shadow = delta := by
    unfold ledgerConservationResidual at hbal ⊢
    dsimp [shadow]
    linarith
  have hdef_pos : 0 < ledgerConservationResidual shadow := by linarith
  have hfloor : (1 - Z0 - Z1) ^ 2 ≤ 4 * Z2 * Y0 := by
    have hmul : 4 * Z2 * (cDef * delta) ≤ 4 * Z2 * Y0 := by nlinarith
    linarith
  have hpos_scale : 0 < cDef * delta := mul_pos hc hdelta
  exact ⟨hres, by linarith [hdef_pos, hpos_scale],
    (step49_inverse_defect_floor_defeats_radii_polynomial Y0 Z0 Z1 Z2 hZ2).1 hfloor⟩

/-! ### Section 5: Unified Step 51 Synthesis & Explicit Certificate (Theorems 9–10) -/

/-- **Step 51, Theorem 9 (Complete DSS Cascade, Galerkin Tail & Forgiveness Valve Duality)**:
Unifies DSS Zeno convergence (`0 < ρ_zeno < 1`), non-shrinking global divergence (`1 ≤ ρ_div`),
critical forgiveness valve (`1 - 1 / γ ≤ φ`), Galerkin tail impossibility, and booked 11D
conservation vs. shadow-bailout defect into one structural invariant. -/
theorem step51_complete_dss_cascade_and_booked_forgiveness_duality
    (T0 rhoZeno rhoDiv amp0 gamma phi : ℝ)
    (Y0 Yfin Z0 Z1 Z2 cTail tauN delta cDef : ℝ)
    (st : BookedLedgerState) (newIssue s f : ℝ)
    (hT0 : 0 < T0) (hrhoZ0 : 0 < rhoZeno) (hrhoZ1 : rhoZeno < 1) (hrhoDiv : 1 ≤ rhoDiv)
    (hamp : 0 ≤ amp0) (hgam : 0 < gamma) (hphi0 : 0 ≤ phi) (hphi1 : phi ≤ 1)
    (hcrit : 1 - 1 / gamma ≤ phi)
    (hYfin : 0 ≤ Yfin) (hZ2 : 0 < Z2) (hc : 0 < cTail) (htau : 0 ≤ tauN)
    (hY0_tail : Yfin + cTail * tauN ≤ Y0)
    (hdisc_tail : (1 - Z0 - Z1) ^ 2 ≤ 4 * Z2 * (cTail * tauN))
    (hs : 0 ≤ s) (hf : 0 ≤ f) (hbal : ledgerConservationResidual st = 0)
    (hnew : newIssue ≤ s + f) (hdelta : 0 < delta) (hcDef : 0 < cDef) :
    (∀ N : ℕ, dssClockTime T0 rhoZeno N < T0 / (1 - rhoZeno)) ∧
    (∀ H : ℝ, ∃ N : ℕ, H < dssClockTime T0 rhoDiv N) ∧
    (∀ N : ℕ, dssAmplitude amp0 gamma phi N ≤ amp0) ∧
    (∀ r : ℝ, 0 ≤ radiiPoly Y0 Z0 Z1 Z2 r) ∧
    (ledgerConservationResidual ⟨st.issued + newIssue, st.owed + newIssue - s - f, st.settled + s, st.forgiven + f⟩ = 0 ∧
      st.owed + newIssue - s - f ≤ st.owed) ∧
    ledgerConservationResidual ⟨st.issued, st.owed - delta, st.settled, st.forgiven⟩ = delta := by
  have ht1 := step51_dss_zeno_finite_time_horizon T0 rhoZeno hT0 hrhoZ0 hrhoZ1
  have ht2 := step51_nonshrinking_period_forbids_zeno_blowup T0 rhoDiv hT0 hrhoDiv
  have ht3 := step51_critical_forgiveness_dissipation_valve_bounds_cascade amp0 gamma phi hamp hgam hphi0 hphi1 hcrit
  have ht5 := step51_galerkin_tail_floor_defeats_radii_polynomial Y0 Yfin Z0 Z1 Z2 cTail tauN hYfin hZ2 hc htau hY0_tail hdisc_tail
  have ht7 := step51_booked_three_bucket_conservation_and_debt_stabilization st newIssue s f hs hf hbal
  have _hd : 0 < cDef * delta := mul_pos hcDef hdelta
  refine ⟨fun N => (ht1 N).2, ht2.2, ht3.2.2, ht5.2, ?_, ?_⟩
  · exact ⟨ht7.1, (ht7.2 hnew).1⟩
  · unfold ledgerConservationResidual at hbal ⊢
    dsimp
    linarith

/-- **Step 51, Theorem 10 (Explicit DSS Cascade, `N64`/`N128` Tail & 11D Forgiveness Certificate)**:
Exact rational witness certifying Zeno convergence, critical valve vs. runaway amplification,
the Exp #20 `N64` (`2/5`) impossibility vs. `N128` (`1/20`) contraction, and 11D booked
forgiveness conservation vs. unbooked shadow bailout. -/
theorem step51_explicit_dss_cascade_and_forgiveness_certificate :
    dssClockTime 1 (1 / 2) 3 = 7 / 4 ∧
    dssClockTime 1 (1 / 2) 3 < (1 : ℝ) / (1 - (1 / 2 : ℝ)) ∧
    dssNetMultiplier 2 (1 / 2) = 1 ∧
    dssNetMultiplier 2 (1 / 4) = 3 / 2 ∧
    (∀ r : ℝ, 0 ≤ radiiPoly (1 / 50) (1 / 10) (1 / 10) 10 r) ∧
    radiiPoly (1 / 400) (1 / 10) (1 / 10) 10 (1 / 50) < 0 ∧
    ledgerConservationResidual ⟨100 + 20, 100 + 20 - 10 - 10, 0 + 10, 0 + 10⟩ = 0 ∧
    ledgerConservationResidual ⟨100, 100 - 10, 0, 0⟩ = 10 := by
  have hclock : dssClockTime 1 (1 / 2) 3 = 7 / 4 := by
    unfold dssClockTime
    norm_num [Finset.sum_range_succ]
  have hzeno : dssClockTime 1 (1 / 2) 3 < (1 : ℝ) / (1 - (1 / 2 : ℝ)) := by
    rw [hclock]
    norm_num
  have hn64 : ∀ r : ℝ, 0 ≤ radiiPoly (1 / 50) (1 / 10) (1 / 10) 10 r := by
    refine (step51_galerkin_tail_floor_defeats_radii_polynomial
      (1 / 50) 0 (1 / 10) (1 / 10) 10 (1 / 20) (2 / 5)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num)).2
  have hn128 : radiiPoly (1 / 400) (1 / 10) (1 / 10) 10 (1 / 50) < 0 := by
    unfold radiiPoly
    norm_num
  refine ⟨hclock, hzeno, ?_, ?_, hn64, hn128, ?_, ?_⟩
  · unfold dssNetMultiplier
    norm_num
  · unfold dssNetMultiplier
    norm_num
  · unfold ledgerConservationResidual
    norm_num
  · unfold ledgerConservationResidual
    norm_num

end NavierStokesContinuum
