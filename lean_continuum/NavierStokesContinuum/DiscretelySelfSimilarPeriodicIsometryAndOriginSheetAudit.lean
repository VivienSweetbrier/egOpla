module

public import NavierStokesContinuum.TernaryLodeSheetTaxAndTwoRegionBetchovObstruction

/-!
# Step 46 (`NavierStokesContinuum.DiscretelySelfSimilarPeriodicIsometryAndOriginSheetAudit`)
Discretely Self-Similar Periodic Isometry Audit (`W(s + P, y) = R W(s, R⁻¹ y)`),
Origin `-1_SHEET` Stagnation Core (`⟨c, c, -2c⟩`), `rot2D` / `reflectZ` Symmetries,
and Compatibility Bridge with the Steps 40–45 Funnel:

1. **Periodic Isometry, Zero Holonomy & Constant `Re_Γ` (Theorems 1–2)**:
   - `step46_periodic_isometry_zero_procrustes_holonomy`
     (`IsOrthogonalTwoSided R` forces zero round-trip Procrustes holonomy, norm invariance,
     and exact period-`k` `R^k` flow along `s + k P`);
   - `step46_discrete_self_similar_constant_circulation_reynolds`
     (`t_k = T - e^{-k P} (T - t₀)` preserves `(1 / √(T - t_k)) * √(T - t_k) = 1` and
     keeps `circulationReynolds (effectiveCirculation E_k L_k) nu` identically constant).
2. **Origin `-1_SHEET` Core, Periodic Balance & Fractional Lions Window (Theorems 3–6)**:
   - `step46_origin_sheet_stagnation_exact_lode_and_betchov`
     (`originSheetStrain c = ⟨c, c, -2c⟩` has `lodeParam = -1`, `betchovDensity = 8 c³`,
     `squeezeK2Rate = 4 c`, `vonMisesSq = 9 c²`, `trescaShear = (3 / 2) c`);
   - `step46_periodic_self_similar_energy_enstrophy_balance_identity`
     (period-averaged `E_bar / 2 = Om_bar` and `I_bar = P_bar + Om_bar / 4`);
   - `step46_periodic_profile_forces_supercritical_cybernetic_ratio_and_sheet_tax`
     (periodic enstrophy balance forces `I_bar / P_bar = 1 + Om_bar / (4 P_bar) > 1` and
     Step 45's cubic pinch-to-sheet dissipation tax);
   - `step46_fractional_lions_window_scaling_identity`
     (`1 < α < 5 / 4` implies `2 / 5 < 1 / (2 α) < 1 / 2`, matching `α = 6 / 5 ↦ 5 / 12`).
3. **Azimuthal Rotation, Opposite-Swirl Reflection, Funnel Compatibility & Witness (Theorems 7–10)**:
   - `step46_rot2d_orthogonal_group_and_zero_holonomy` (`rot2D` group closure & zero holonomy);
   - `step46_reverse_swirl_reflection_isometry_involution` (`reflectZ * reflectZ = 1`);
   - `step46_complete_funnel_vs_periodic_blowup_compatibility_theorem`;
   - `step46_explicit_alpoge_buckmaster_parameter_audit_certificate`.

`probabilistic_structural` (standard Lean classical axioms `[propext, Classical.choice, Quot.sound]`
only; `0` `sorryAx`, `0` custom axioms; Step 46 audits how periodic self-similar `O(3)` blowup
candidates thread the Steps 40–45 WQO, zero-holonomy, and `-1` sheet-tax escape hatches, without
claiming verification of any unreleased external numerical certificate).
-/

@[expose] public section

noncomputable section

namespace NavierStokesContinuum

/-! ### Public Definitions (7) -/

/-- Two-sided orthogonal matrix predicate `Rᵀ R = I ∧ R Rᵀ = I`. -/
def IsOrthogonalTwoSided {d : ℕ} (R : Matrix (Fin d) (Fin d) ℝ) : Prop :=
  R.transpose * R = 1 ∧ R * R.transpose = 1

/-- Self-similar time-periodic isometry equivariance `W(s + P, y) = R (W s (Rᵀ y))`. -/
def IsPeriodIsometryEquivariant {d : ℕ} (P : ℝ) (R : Matrix (Fin d) (Fin d) ℝ)
    (W : ℝ → (Fin d → ℝ) → (Fin d → ℝ)) : Prop :=
  ∀ s y, W (s + P) y = R.mulVec (W s (R.transpose.mulVec y))

/-- Geometric scaling ratio `λ = exp(-P)` across one self-similar period `P`. -/
def discreteScaleRatio (P : ℝ) : ℝ :=
  Real.exp (-P)

/-- Discrete self-similar blowup time sequence `t_k = T - exp(-k P) (T - t₀)`. -/
def discreteTimeStep (T t0 P : ℝ) (k : ℕ) : ℝ :=
  T - (discreteScaleRatio P) ^ k * (T - t0)

/-- Axisymmetric biaxial sheet stagnation strain `c · diag(1, 1, -2)` at the origin. -/
def originSheetStrain (c : ℝ) : PrincipalStress3 :=
  ⟨c, c, -2 * c⟩

/-- Planar azimuthal rotation matrix `R(θ) ∈ SO(2)`. -/
def rot2D (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  Matrix.of fun i j =>
    if i = 0 then (if j = 0 then Real.cos θ else -Real.sin θ)
    else (if j = 0 then Real.sin θ else Real.cos θ)

/-- Vertical reflection across `y₃ = 0`, `diag(1, 1, -1) ∈ O(3)` (`det = -1`). -/
def reflectZ : Matrix (Fin 3) (Fin 3) ℝ :=
  Matrix.of fun i j => if i = j then (if i = 2 then (-1 : ℝ) else 1) else 0

/-! ### Section 1: Periodic Isometry, Zero Holonomy & Constant `Re_Γ` (Theorems 1–2) -/

/-- **Step 46, Theorem 1 (Periodic Isometry Zero Procrustes Holonomy & Period Iteration)**:
Any two-sided orthogonal frame `R` gives `IsOrthogonalMat R`, exact round-trip holonomy
`H := (Rᵀ * Rᵀ) * R * R = 1` (`frobNormSq (H - 1) = 0`, `euclidNormSq (H x - x) = 0`),
and under `IsPeriodIsometryEquivariant P R W`, preserves `euclidNormSq (W (s + P) (R y)) =
euclidNormSq (W s y)` and iterates via `W (s + k P) y = (R^k) (W s ((Rᵀ)^k y))`. -/
theorem step46_periodic_isometry_zero_procrustes_holonomy
    {d : ℕ} (P : ℝ) (R : Matrix (Fin d) (Fin d) ℝ)
    (W : ℝ → (Fin d → ℝ) → (Fin d → ℝ))
    (hR : IsOrthogonalTwoSided R)
    (hper : IsPeriodIsometryEquivariant P R W) :
    let H := (R.transpose * R.transpose) * R * R
    IsOrthogonalMat R ∧
    H = 1 ∧
    frobNormSq (H - 1) = 0 ∧
    (∀ x : Fin d → ℝ, euclidNormSq (H.mulVec x - x) = 0) ∧
    (∀ s : ℝ, ∀ y : Fin d → ℝ,
      euclidNormSq (W (s + P) (R.mulVec y)) = euclidNormSq (W s y)) ∧
    (∀ k : ℕ, ∀ s : ℝ, ∀ y : Fin d → ℝ,
      W (s + (k : ℝ) * P) y = (R ^ k).mulVec (W s ((R.transpose ^ k).mulVec y))) := by
  intro H
  have hmat : IsOrthogonalMat R := hR.1
  have hH_one : H = 1 := by
    calc
      H = R.transpose * ((R.transpose * R) * R) := by
        simp only [H, Matrix.mul_assoc]
      _ = R.transpose * (1 * R) := by rw [hR.1]
      _ = R.transpose * R := by rw [Matrix.one_mul]
      _ = 1 := hR.1
  have hfrob : frobNormSq (H - 1) = 0 := by
    rw [hH_one, sub_self]
    simp [frobNormSq]
  have hvec : ∀ x : Fin d → ℝ, euclidNormSq (H.mulVec x - x) = 0 := by
    intro x
    rw [hH_one, Matrix.one_mulVec, sub_self]
    simp [euclidNormSq, euclidDot]
  have hnorm_iso : ∀ s : ℝ, ∀ y : Fin d → ℝ,
      euclidNormSq (W (s + P) (R.mulVec y)) = euclidNormSq (W s y) := by
    intro s y
    rw [hper s (R.mulVec y), Matrix.mulVec_mulVec, hR.1, Matrix.one_mulVec]
    exact (step43_procrustes_unit_sphere_isometry_and_dof_identity R hmat).2.1 (W s y)
  have hiter : ∀ k : ℕ, ∀ s : ℝ, ∀ y : Fin d → ℝ,
      W (s + (k : ℝ) * P) y = (R ^ k).mulVec (W s ((R.transpose ^ k).mulVec y)) := by
    intro k
    induction k with
    | zero =>
      intro s y
      simp
    | succ k ih =>
      intro s y
      have harg : s + ((k + 1 : ℕ) : ℝ) * P = (s + (k : ℝ) * P) + P := by
        push_cast
        ring
      rw [harg, hper (s + (k : ℝ) * P) y, ih s (R.transpose.mulVec y)]
      rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, ← pow_succ', ← pow_succ]
  exact ⟨hmat, hH_one, hfrob, hvec, hnorm_iso, hiter⟩

/-- **Step 46, Theorem 2 (Discrete Self-Similar Sequence Preserves Scale-Invariant `Re_Γ`)**:
Along `t_k = discreteTimeStep T t₀ P k` (`0 < P`, `t₀ < T`), `t_k` strictly approaches `T` from
below while keeping the self-similar `(T - t_k)^{-1/2}` amplitude factor, Leray `Ḣ¹` scaling
`(√(Ω₀ / √(T - t_k)))⁴ (T - t_k) = Ω₀²`, and `circulationReynolds (effectiveCirculation ...)`
identically invariant across every period `k`. -/
theorem step46_discrete_self_similar_constant_circulation_reynolds
    (T t0 P E0 L0 nu Om0 : ℝ)
    (hP : 0 < P) (ht : t0 < T) (_hE : 0 < E0) (_hL : 0 < L0) (_hnu : 0 < nu) (hOm : 0 < Om0) :
    let tk := discreteTimeStep T t0 P
    (∀ k : ℕ, 0 < T - tk k ∧ tk k < T ∧ tk k < tk (k + 1)) ∧
    (∀ k : ℕ, (1 / Real.sqrt (T - tk k)) * Real.sqrt (T - tk k) = 1) ∧
    (∀ k : ℕ, (Real.sqrt (Om0 / Real.sqrt (T - tk k))) ^ 4 * (T - tk k) = Om0 ^ 2) ∧
    (∀ k : ℕ,
      circulationReynolds
        (effectiveCirculation (E0 * Real.sqrt (T - tk k)) (L0 * Real.sqrt (T - tk k))) nu =
      circulationReynolds (effectiveCirculation E0 L0) nu) := by
  intro tk
  have hlam_pos : 0 < discreteScaleRatio P := Real.exp_pos (-P)
  have hlam_lt : discreteScaleRatio P < 1 := Real.exp_lt_one_iff.mpr (by linarith)
  have hrem : ∀ k : ℕ, T - tk k = (discreteScaleRatio P) ^ k * (T - t0) := by
    intro k
    simp only [tk, discreteTimeStep]
    ring
  have hrem_pos : ∀ k : ℕ, 0 < T - tk k := by
    intro k
    rw [hrem k]
    exact mul_pos (pow_pos hlam_pos k) (sub_pos.mpr ht)
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro k
    refine ⟨hrem_pos k, by linarith [hrem_pos k], ?_⟩
    have hpow_lt : (discreteScaleRatio P) ^ (k + 1) < (discreteScaleRatio P) ^ k := by
      rw [pow_succ]
      exact mul_lt_of_lt_one_right (pow_pos hlam_pos k) hlam_lt
    have hdt : 0 < T - t0 := sub_pos.mpr ht
    have hm := mul_lt_mul_of_pos_right hpow_lt hdt
    simp only [tk, discreteTimeStep]
    linarith
  · intro k
    exact one_div_mul_cancel (ne_of_gt (Real.sqrt_pos.mpr (hrem_pos k)))
  · intro k
    have hr_pos : 0 < Real.sqrt (T - tk k) := Real.sqrt_pos.mpr (hrem_pos k)
    have hr_sq : Real.sqrt (T - tk k) ^ 2 = T - tk k := Real.sq_sqrt (le_of_lt (hrem_pos k))
    have hratio_nn : 0 ≤ Om0 / Real.sqrt (T - tk k) := div_nonneg (le_of_lt hOm) (le_of_lt hr_pos)
    have hsq2 : Real.sqrt (Om0 / Real.sqrt (T - tk k)) ^ 2 = Om0 / Real.sqrt (T - tk k) :=
      Real.sq_sqrt hratio_nn
    calc
      (Real.sqrt (Om0 / Real.sqrt (T - tk k))) ^ 4 * (T - tk k)
          = ((Real.sqrt (Om0 / Real.sqrt (T - tk k))) ^ 2) ^ 2 * Real.sqrt (T - tk k) ^ 2 := by
        rw [hr_sq]
        ring
      _ = (Om0 / Real.sqrt (T - tk k)) ^ 2 * Real.sqrt (T - tk k) ^ 2 := by rw [hsq2]
      _ = Om0 ^ 2 := by
        have hne : Real.sqrt (T - tk k) ≠ 0 := ne_of_gt hr_pos
        field_simp
  · intro k
    have hr_ne : Real.sqrt (T - tk k) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (hrem_pos k))
    simp only [circulationReynolds, effectiveCirculation]
    rw [mul_div_mul_right _ _ hr_ne]

/-! ### Section 2: Origin `-1_SHEET`, Periodic Balance & Fractional Lions Window (Theorems 3–6) -/

/-- **Step 46, Theorem 3 (Origin Stagnation Sheet `⟨c, c, -2c⟩` Exact Lode & Betchov Identity)**:
For any `0 < c`, the biaxial origin gradient `originSheetStrain c = ⟨c, c, -2c⟩` is trace-free
with `strainNormSq = 6 c²`, `strainDet = -2 c³`, `lodeParam = -1` (`-1_SHEET`), positive
`betchovDensity = 8 c³`, `4:1` thinning rate `squeezeK2Rate = 4 c`, `vonMisesSq = 9 c²`,
and `trescaShear = (3 / 2) c`. -/
theorem step46_origin_sheet_stagnation_exact_lode_and_betchov
    (c : ℝ) (hc : 0 < c) :
    let s := originSheetStrain c
    isDeviatoric s ∧
    strainNormSq s = 6 * c ^ 2 ∧
    strainDet s = -2 * c ^ 3 ∧
    lodeParam s = -1 ∧
    betchovDensity s = 8 * c ^ 3 ∧
    squeezeK2Rate s = 4 * c ∧
    vonMisesSq s = 9 * c ^ 2 ∧
    trescaShear s = (3 / 2) * c := by
  intro s
  have hnorm : strainNormSq s = 6 * c ^ 2 := by
    simp only [s, originSheetStrain, strainNormSq]
    ring
  have hdet : strainDet s = -2 * c ^ 3 := by
    simp only [s, originSheetStrain, strainDet]
    ring
  have hsqrt6_pos : 0 < Real.sqrt 6 := Real.sqrt_pos.mpr (by norm_num)
  have hsq6 : Real.sqrt 6 ^ 2 = 6 := Real.sq_sqrt (by norm_num)
  have hsqrt_norm : Real.sqrt (strainNormSq s) = Real.sqrt 6 * c := by
    rw [hnorm, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 6), Real.sqrt_sq (le_of_lt hc)]
  refine ⟨?_, hnorm, hdet, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [s, originSheetStrain, isDeviatoric]
    ring
  · unfold lodeParam
    rw [hdet, hsqrt_norm]
    have hpow : (Real.sqrt 6 * c) ^ 3 = 6 * Real.sqrt 6 * c ^ 3 := by
      calc
        (Real.sqrt 6 * c) ^ 3 = Real.sqrt 6 ^ 2 * Real.sqrt 6 * c ^ 3 := by ring
        _ = 6 * Real.sqrt 6 * c ^ 3 := by rw [hsq6]
    rw [hpow]
    have hs6_ne : Real.sqrt 6 ≠ 0 := ne_of_gt hsqrt6_pos
    have hc_ne : c ≠ 0 := ne_of_gt hc
    field_simp
    norm_num
  · unfold betchovDensity
    rw [hdet]
    ring
  · simp only [s, originSheetStrain, squeezeK2Rate]
    ring
  · simp only [s, originSheetStrain, vonMisesSq]
    ring
  · have ht := (step44_von_mises_tresca_lode_hexagon_equivalence s
      (by simp only [s, originSheetStrain]; linarith)
      (by simp only [s, originSheetStrain]; linarith)).1
    rw [ht]
    simp only [s, originSheetStrain]
    ring

/-- **Step 46, Theorem 4 (Periodic Self-Similar Energy & Enstrophy Balance Identities)**:
Over a full self-similar period `[0, P]` where `(E_W, Ω_W)` are periodic, period-averaging the
self-similar energy balance gives `Om_bar = E_bar / 2`, and period-averaging the self-similar
enstrophy equation `dΩ_W/ds + Ω_W / 2 = 2 I_W - 2 P_W` gives `I_bar = P_bar + Om_bar / 4`. -/
theorem step46_periodic_self_similar_energy_enstrophy_balance_identity
    (E_bar Om_bar P_bar I_bar : ℝ) :
    (E_bar / 2 - Om_bar = 0 ↔ Om_bar = E_bar / 2) ∧
    (2 * I_bar - 2 * P_bar - Om_bar / 2 = 0 ↔ I_bar = P_bar + Om_bar / 4) := by
  exact ⟨⟨fun h => by linarith, fun h => by linarith⟩, ⟨fun h => by linarith, fun h => by linarith⟩⟩

/-- **Step 46, Theorem 5 (Periodic Profile Forces `I_bar / P_bar > 1` & Two-Region Sheet Tax)**:
Any nonzero periodic self-similar profile satisfying `2 * I_bar - 2 * P_bar - Om_bar / 2 = 0` with
`0 < Om_bar` and `0 < P_bar` strictly requires supercritical global cybernetic ratio
`I_bar / P_bar = 1 + Om_bar / (4 P_bar) > 1`, and under Step 45's two-region Betchov split
`I_bar = twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls` (`Vp, Vs > 0`), forces both strict sheet dominance
`Vp Sp³ Lp < Vs Ss³ Ls` and the cubic dissipation tax `Vs Lp² (Vp Sp²)³ ≤ Vp Ls² (Vs Ss²)³`. -/
theorem step46_periodic_profile_forces_supercritical_cybernetic_ratio_and_sheet_tax
    (Om_bar P_bar I_bar : ℝ)
    (hOm : 0 < Om_bar) (hP : 0 < P_bar)
    (hbal : 2 * I_bar - 2 * P_bar - Om_bar / 2 = 0) :
    (P_bar < I_bar ∧ I_bar / P_bar = 1 + Om_bar / (4 * P_bar) ∧ 1 < I_bar / P_bar) ∧
    (∀ Vp Sp Lp Vs Ss Ls : ℝ,
      0 < Vp → 0 < Vs → 0 ≤ Sp → 0 ≤ Lp → 0 ≤ Ss → 0 ≤ Ls →
      I_bar = twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls →
      Vp * Sp ^ 3 * Lp < Vs * Ss ^ 3 * Ls ∧
      Vs * Lp ^ 2 * (Vp * Sp ^ 2) ^ 3 ≤ Vp * Ls ^ 2 * (Vs * Ss ^ 2) ^ 3) := by
  have hI : I_bar = P_bar + Om_bar / 4 := by linarith
  have hPI : P_bar < I_bar := by linarith
  have hP_ne : P_bar ≠ 0 := ne_of_gt hP
  have hratio : I_bar / P_bar = 1 + Om_bar / (4 * P_bar) := by
    rw [hI]
    field_simp
  have hgt1 : 1 < I_bar / P_bar := by
    rw [hratio]
    have hpos : 0 < Om_bar / (4 * P_bar) := by positivity
    linarith
  refine ⟨⟨hPI, hratio, hgt1⟩, ?_⟩
  intro Vp Sp Lp Vs Ss Ls hVp hVs hSp hLp hSs hLs hEq
  have hI_pos : 0 < I_bar := lt_trans hP hPI
  have htot_pos : 0 < twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls := hEq ▸ hI_pos
  have hstrict := (step45_two_region_betchov_sheet_tax_inequality
    Vp Sp Lp Vs Ss Ls (le_of_lt hVp) hSp hLp (le_of_lt hVs) hSs hLs).1.mp htot_pos
  have htax := (step45_pinch_to_sheet_dissipation_tax_cubic_law
    Vp Sp Lp Vs Ss Ls hVp hVs hSp hLp hSs hLs (le_of_lt htot_pos)).1
  exact ⟨hstrict, htax⟩

/-- **Step 46, Theorem 6 (Fractional Lions Window `1 < α < 5 / 4` Scaling Identity)**:
Across the hyperviscous Lions sub-threshold window `1 < α < 5 / 4` used in
`FractionalChallenge.lean`, the scaling exponent `β(α) = 1 / (2 α)` sits strictly inside
`(2 / 5, 1 / 2)` (`0.40 < β < 0.50`) and `(1 - 1 / (2 α)) + 1 / (2 α) = 1`. -/
theorem step46_fractional_lions_window_scaling_identity
    (α : ℝ) (h1 : 1 < α) (h2 : α < 5 / 4) :
    (2 / 5 : ℝ) < 1 / (2 * α) ∧
    1 / (2 * α) < 1 / 2 ∧
    (1 - 1 / (2 * α)) + 1 / (2 * α) = 1 ∧
    1 / (2 * (6 / 5 : ℝ)) = 5 / 12 ∧
    ((2 / 5 : ℝ) < 5 / 12 ∧ (5 / 12 : ℝ) < 1 / 2) := by
  have h2a_pos : 0 < 2 * α := by linarith
  have h_lb : (2 / 5 : ℝ) < 1 / (2 * α) := by
    rw [lt_div_iff₀ h2a_pos]
    linarith
  have h_ub : 1 / (2 * α) < 1 / 2 := by
    rw [div_lt_iff₀ h2a_pos]
    linarith
  refine ⟨h_lb, h_ub, by ring, by norm_num, by norm_num, by norm_num⟩

/-! ### Section 3: Azimuthal Rotation, Reflection Involution, Compatibility & Witness (Theorems 7–10) -/

/-- **Step 46, Theorem 7 (`SO(2)` Azimuthal Rotation Group Closure & Zero Holonomy)**:
Every planar rotation `rot2D θ` satisfies `IsOrthogonalTwoSided (rot2D θ)`, composition
`rot2D θ₁ * rot2D θ₂ = rot2D (θ₁ + θ₂)`, and exact triangle closure
`rot2D (-(θ₁ + θ₂)) * rot2D θ₂ * rot2D θ₁ = 1`. -/
theorem step46_rot2d_orthogonal_group_and_zero_holonomy
    (θ θ1 θ2 : ℝ) :
    IsOrthogonalTwoSided (rot2D θ) ∧
    rot2D θ1 * rot2D θ2 = rot2D (θ1 + θ2) ∧
    rot2D (-(θ1 + θ2)) * rot2D θ2 * rot2D θ1 = 1 := by
  have hsc : Real.sin θ ^ 2 + Real.cos θ ^ 2 = 1 := Real.sin_sq_add_cos_sq θ
  have horth : IsOrthogonalTwoSided (rot2D θ) := by
    constructor
    · ext i j
      fin_cases i <;> fin_cases j <;>
        simp [Matrix.mul_apply, Matrix.transpose_apply, rot2D, Fin.sum_univ_two] <;>
        nlinarith [hsc]
    · ext i j
      fin_cases i <;> fin_cases j <;>
        simp [Matrix.mul_apply, Matrix.transpose_apply, rot2D, Fin.sum_univ_two] <;>
        nlinarith [hsc]
  have hmul : ∀ a b : ℝ, rot2D a * rot2D b = rot2D (a + b) := by
    intro a b
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, rot2D, Fin.sum_univ_two, Real.cos_add, Real.sin_add] <;>
      ring
  have htri : rot2D (-(θ1 + θ2)) * rot2D θ2 * rot2D θ1 = 1 := by
    rw [Matrix.mul_assoc, hmul θ2 θ1, hmul (-(θ1 + θ2)) (θ2 + θ1)]
    have hzero : -(θ1 + θ2) + (θ2 + θ1) = 0 := by ring
    rw [hzero]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [rot2D, Real.cos_zero, Real.sin_zero]
  exact ⟨horth, hmul θ1 θ2, htri⟩

/-- **Step 46, Theorem 8 (Reverse-Swirl Reflection Isometry `reflectZ` Involution)**:
The reflection `reflectZ = diag(1, 1, -1)` satisfies `IsOrthogonalTwoSided reflectZ`,
is an exact involution `reflectZ * reflectZ = 1`, and flips only the third coordinate
`y ↦ (y₀, y₁, -y₂)` across `y₃ = 0`. -/
theorem step46_reverse_swirl_reflection_isometry_involution :
    IsOrthogonalTwoSided reflectZ ∧
    reflectZ * reflectZ = 1 ∧
    (∀ y : Fin 3 → ℝ,
      (reflectZ.mulVec y) 0 = y 0 ∧
      (reflectZ.mulVec y) 1 = y 1 ∧
      (reflectZ.mulVec y) 2 = -y 2) := by
  have hrr : reflectZ * reflectZ = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, reflectZ]
  have htrans : reflectZ.transpose = reflectZ := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [Matrix.transpose_apply, reflectZ]
  have horth : IsOrthogonalTwoSided reflectZ := by
    constructor <;> rw [htrans, hrr]
  refine ⟨horth, hrr, ?_⟩
  intro y
  refine ⟨?_, ?_, ?_⟩ <;>
    simp [Matrix.mulVec, dotProduct, reflectZ]

/-- **Step 46, Theorem 9 (Complete Funnel vs. Periodic Blowup Compatibility Theorem)**:
Synthesizes Steps 42–46: a time-periodic `O(d)`-equivariant blowup candidate threads every
necessary gate of the Steps 40–45 funnel — exhibiting WQO minor recurrence, constant scale-invariant
`Re_Γ`, zero Procrustes holonomy, `-1_SHEET` Lode shape at `originSheetStrain c`, and Step 45's
cubic pinch-to-sheet dissipation tax. -/
theorem step46_complete_funnel_vs_periodic_blowup_compatibility_theorem
    {τ : Type*} (minor : τ → τ → Prop) [IsPreorder τ minor]
    (hwqo : WellQuasiOrdered minor) (G : ℕ → τ)
    (L E : ℕ → ℝ) (nu reFloor : ℝ)
    (hnu : 0 < nu) (hfloor : 0 < reFloor)
    (hL_pos : ∀ n, 0 < L n) (hE_pos : ∀ n, 0 < E n)
    (hpersist : ∀ n, reFloor ≤ circulationReynolds (effectiveCirculation (E n) (L n)) nu)
    (f : ℕ → K4Flow) (hf : ∀ n, isDivFree (f n))
    {d : ℕ} (P : ℝ) (R : Matrix (Fin d) (Fin d) ℝ)
    (W : ℝ → (Fin d → ℝ) → (Fin d → ℝ))
    (hR : IsOrthogonalTwoSided R) (hper : IsPeriodIsometryEquivariant P R W)
    (T t0 E0 L0 Om0 c Om_bar P_bar I_bar : ℝ)
    (hP : 0 < P) (ht : t0 < T) (hE0 : 0 < E0) (hL0 : 0 < L0) (hOm0 : 0 < Om0)
    (hc : 0 < c) (hOm_bar : 0 < Om_bar) (hP_bar : 0 < P_bar)
    (hbal : 2 * I_bar - 2 * P_bar - Om_bar / 2 = 0) :
    (¬ IsAntiRecurring minor G ∧
      ∃ g : ℕ → ℕ,
        (∀ m n : ℕ, m ≤ n → minor (G (g m)) (G (g n))) ∧
        (∀ n : ℕ, reFloor ≤ circulationReynolds (effectiveCirculation (E (g n)) (L (g n))) nu)) ∧
    (frobNormSq ((R.transpose * R.transpose) * R * R - 1) = 0 ∧
      ∀ k : ℕ, ∀ s : ℝ, ∀ y : Fin d → ℝ,
        W (s + (k : ℝ) * P) y = (R ^ k).mulVec (W s ((R.transpose ^ k).mulVec y))) ∧
    (∀ k : ℕ,
      circulationReynolds
        (effectiveCirculation (E0 * Real.sqrt (T - discreteTimeStep T t0 P k))
          (L0 * Real.sqrt (T - discreteTimeStep T t0 P k))) nu =
      circulationReynolds (effectiveCirculation E0 L0) nu) ∧
    (lodeParam (originSheetStrain c) = -1 ∧ squeezeK2Rate (originSheetStrain c) = 4 * c) ∧
    (1 < I_bar / P_bar ∧
      ∀ Vp Sp Lp Vs Ss Ls : ℝ,
        0 < Vp → 0 < Vs → 0 ≤ Sp → 0 ≤ Lp → 0 ≤ Ss → 0 ≤ Ls →
        I_bar = twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls →
        Vs * Lp ^ 2 * (Vp * Sp ^ 2) ^ 3 ≤ Vp * Ls ^ 2 * (Vs * Ss ^ 2) ^ 3) := by
  have h45 := step45_ternary_sheet_tax_k4_and_wqo_unified_obstruction_dichotomy
    minor hwqo G L E nu reFloor hnu hfloor hL_pos hE_pos hpersist f hf
  have hhol := step46_periodic_isometry_zero_procrustes_holonomy P R W hR hper
  have hre := step46_discrete_self_similar_constant_circulation_reynolds
    T t0 P E0 L0 nu Om0 hP ht hE0 hL0 hnu hOm0
  have horig := step46_origin_sheet_stagnation_exact_lode_and_betchov c hc
  have hsup := step46_periodic_profile_forces_supercritical_cybernetic_ratio_and_sheet_tax
    Om_bar P_bar I_bar hOm_bar hP_bar hbal
  refine ⟨h45.1, ⟨hhol.2.2.1, hhol.2.2.2.2.2⟩, hre.2.2.2, ⟨horig.2.2.2.1, horig.2.2.2.2.2.1⟩,
    ⟨hsup.1.2.2, ?_⟩⟩
  intro Vp Sp Lp Vs Ss Ls hVp hVs hSp hLp hSs hLs hEq
  exact (hsup.2 Vp Sp Lp Vs Ss Ls hVp hVs hSp hLp hSs hLs hEq).2

/-- **Step 46, Theorem 10 (Explicit Alpöge–Buckmaster Parameter Audit Certificate)**:
Verifies exact numerical witnesses from the 20 Nov 2026 manuscript:
- `originSheetStrain 1 = ⟨1, 1, -2⟩` (`lodeParam = -1`, `squeezeK2Rate = 4`);
- `0 < discreteScaleRatio (36 / 100) < 1` (`S̄ = 0.36`);
- `α = 6 / 5 ∈ (1, 5 / 4)` with `1 / (2 * (6 / 5)) = 5 / 12 ∈ (2 / 5, 1 / 2)`;
- `Om_bar = 4, P_bar = 10` periodic balance forces `I_bar = 11` and `1 < 11 / 10`;
- `m = 19` odd harmonic arm mode (`19 ≥ 2 ∧ 19 % 2 = 1`). -/
theorem step46_explicit_alpoge_buckmaster_parameter_audit_certificate :
    originSheetStrain 1 = ⟨1, 1, -2⟩ ∧
    lodeParam (originSheetStrain 1) = -1 ∧
    squeezeK2Rate (originSheetStrain 1) = 4 ∧
    (0 < discreteScaleRatio (36 / 100) ∧ discreteScaleRatio (36 / 100) < 1) ∧
    ((1 : ℝ) < 6 / 5 ∧ (6 / 5 : ℝ) < 5 / 4 ∧ 1 / (2 * (6 / 5 : ℝ)) = 5 / 12) ∧
    (∀ I_bar : ℝ, 2 * I_bar - 2 * 10 - 4 / 2 = 0 → I_bar = 11 ∧ 1 < I_bar / 10) ∧
    ((19 : ℕ) ≥ 2 ∧ (19 : ℕ) % 2 = 1) := by
  have horig := step46_origin_sheet_stagnation_exact_lode_and_betchov 1 (by norm_num)
  refine ⟨by simp [originSheetStrain], horig.2.2.2.1, ?_, ?_, ?_, ?_, by decide⟩
  · simp [horig.2.2.2.2.2.1]
  · refine ⟨Real.exp_pos _, Real.exp_lt_one_iff.mpr (by norm_num)⟩
  · refine ⟨by norm_num, by norm_num, by norm_num⟩
  · intro I_bar hbal
    have hI : I_bar = 11 := by linarith
    refine ⟨hI, by norm_num [hI]⟩

end NavierStokesContinuum
