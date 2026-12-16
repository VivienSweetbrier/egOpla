module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import NavierStokesContinuum.DeviatoricVonMisesTrescaLodeAndSaddleFeedbackObstruction

/-!
# Step 45 (`NavierStokesContinuum.TernaryLodeSheetTaxAndTwoRegionBetchovObstruction`)
Balanced-Ternary Lode Parameter Trichotomy (`+1 Pinch / 0 Wait / -1 Sheet`), Exact `1:1` to
`4:1` Squeezing-to-Stretching Rate Law, Exponential Sheet-Thinning Crossover, and Two-Region
Betchov Pinch-to-Sheet Dissipation Tax:

1. **Balanced-Ternary Lode & Squeezing Rate Laws (Theorems 1–4)**:
   - `step45_lode_parameter_unit_interval_and_betchov_identity`
     (`-1 ≤ lodeParam s ≤ 1` and `betchovDensity s = -(4 / (3 √6)) * (√‖S‖²)³ * lodeParam s`);
   - `step45_balanced_ternary_betchov_sign_trichotomy`
     (`s.s2 < 0 ↦ +1 pinch (betchov < 0)`, `s.s2 = 0 ↦ 0 wait (betchov = 0)`,
     `0 < s.s2 ↦ -1 sheet (betchov > 0)`);
   - `step45_squeezing_dissipation_ratio_ternary_law`
     (`squeezeK2Rate s = 2 * s.s1 + 2 * s.s2` ranging from `s.s1` up to `4 * s.s1`, strictly
     above `2 * s.s1` on `-1` sheets);
   - `step45_viscous_sheet_thinning_exponential_dominance`
     (crossover time `t ≥ (1 / (4 a)) * log (a / (ν k₀²))` forces `ν k₀² exp (4 a t) ≥ a`).
2. **Two-Region Betchov Pinch-to-Sheet Tax & Cybernetic Contraction (Theorems 5–8)**:
   - `step45_two_region_betchov_sheet_tax_inequality`
     (`0 < twoRegionBetchovTotal ↔ Vp Sp³ Lp < Vs Ss³ Ls`);
   - `step45_pinch_to_sheet_dissipation_tax_cubic_law`
     (exact cubic dissipation tax `Vs Lp² Dp³ ≤ Vp Ls² Ds³`, forcing `Dp ≤ Ds` whenever `Vp ≤ Vs`);
   - `step45_global_cybernetic_contraction_under_sheet_tax`
     (global `twoRegionBetchovTotal ≤ ν P` once sheet viscous damping overtakes sheet strain);
   - `step45_zero_wait_state_forces_immediate_viscous_decay`.
3. **Unified WQO Dichotomy & Numerical Witness (Theorems 9–10)**:
   - `step45_ternary_sheet_tax_k4_and_wqo_unified_obstruction_dichotomy`;
   - `step45_explicit_ternary_pinch_wait_sheet_and_tax_certificate`.

`probabilistic_structural` (standard Lean classical axioms `[propext, Classical.choice, Quot.sound]`
only; `0` `sorryAx`, `0` custom axioms; proving unconditionally whether a compact `+1` pinch pocket
can blow up before surrounding `-1` sheet thinning and viscous dissipation overtake it as `ν → 0`
remains the open Clay Millennium Problem).
-/

@[expose] public section

noncomputable section

namespace NavierStokesContinuum

/-! ### Public Definitions (4) -/

/-- Normalized Lode shape parameter `cos(3 θ_L) = 3 √6 det(S) / ‖S‖_F³ ∈ [-1, 1]`. -/
def lodeParam (s : PrincipalStress3) : ℝ :=
  3 * Real.sqrt 6 * strainDet s / (Real.sqrt (strainNormSq s)) ^ 3

/-- Local Betchov stretching density `-4 det(S)` entering `∫ ωᵀ S ω = -4 ∫ det(S)`. -/
def betchovDensity (s : PrincipalStress3) : ℝ :=
  -4 * strainDet s

/-- Exponential rate `-2 s₃` at which compressive thinning amplifies `k² ~ δ⁻²`. -/
def squeezeK2Rate (s : PrincipalStress3) : ℝ :=
  -2 * s.s3

/-- Net global Betchov stretching integral across a `+1` pinch region `(Vp, Sp, Lp)` and a `-1` sheet region `(Vs, Ss, Ls)`. -/
def twoRegionBetchovTotal (Vp Sp Lp Vs Ss Ls : ℝ) : ℝ :=
  (4 / (3 * Real.sqrt 6)) * (Vs * Ss ^ 3 * Ls - Vp * Sp ^ 3 * Lp)

/-! ### Section 1: Balanced-Ternary Lode & Squeezing Rate Laws (Theorems 1–4) -/

/-- **Step 45, Theorem 1 (Lode Parameter Unit Interval & Exact Betchov Identity)**:
For any nonzero trace-free strain tensor (`isDeviatoric s`, `0 < strainNormSq s`),
`lodeParam s ∈ [-1, 1]` and `betchovDensity s = -(4 / (3 √6)) * (√(strainNormSq s))³ * lodeParam s`. -/
theorem step45_lode_parameter_unit_interval_and_betchov_identity
    (s : PrincipalStress3) (hs : isDeviatoric s) (hnorm : 0 < strainNormSq s) :
    (-1 ≤ lodeParam s ∧ lodeParam s ≤ 1) ∧
    betchovDensity s =
      -(4 / (3 * Real.sqrt 6)) * (Real.sqrt (strainNormSq s)) ^ 3 * lodeParam s := by
  have hsqrt6_pos : 0 < Real.sqrt 6 := Real.sqrt_pos.mpr (by norm_num)
  have hsqrt_norm_pos : 0 < Real.sqrt (strainNormSq s) := Real.sqrt_pos.mpr hnorm
  have hden_pos : 0 < (Real.sqrt (strainNormSq s)) ^ 3 := pow_pos hsqrt_norm_pos 3
  have hden_sq : ((Real.sqrt (strainNormSq s)) ^ 3) ^ 2 = (strainNormSq s) ^ 3 := by
    calc
      ((Real.sqrt (strainNormSq s)) ^ 3) ^ 2 = ((Real.sqrt (strainNormSq s)) ^ 2) ^ 3 := by ring
      _ = (strainNormSq s) ^ 3 := by rw [Real.sq_sqrt (le_of_lt hnorm)]
  have hnum_sq : (3 * Real.sqrt 6 * strainDet s) ^ 2 = 54 * (strainDet s) ^ 2 := by
    calc
      (3 * Real.sqrt 6 * strainDet s) ^ 2 = 9 * (Real.sqrt 6) ^ 2 * (strainDet s) ^ 2 := by ring
      _ = 54 * (strainDet s) ^ 2 := by
        rw [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 6)]
        ring
  have hdet_bound : 54 * (strainDet s) ^ 2 ≤ (strainNormSq s) ^ 3 :=
    (step44_betchov_lode_determinant_exact_sos_bound s hs).2.1
  have hlode_sq : (lodeParam s) ^ 2 ≤ (1 : ℝ) ^ 2 := by
    unfold lodeParam
    rw [div_pow, one_pow, div_le_one (pow_pos hden_pos 2), hnum_sq, hden_sq]
    exact hdet_bound
  have hlode_range : -1 ≤ lodeParam s ∧ lodeParam s ≤ 1 :=
    abs_le_of_sq_le_sq' hlode_sq (by norm_num)
  refine ⟨hlode_range, ?_⟩
  unfold betchovDensity lodeParam
  have hs6_ne : Real.sqrt 6 ≠ 0 := ne_of_gt hsqrt6_pos
  have hd_ne : (Real.sqrt (strainNormSq s)) ^ 3 ≠ 0 := ne_of_gt hden_pos
  field_simp

/-- **Step 45, Theorem 2 (Balanced-Ternary Lode–Betchov Sign Trichotomy)**:
For any ordered nonzero trace-free state (`s₁ ≥ s₂ ≥ s₃`, `isDeviatoric s`, `0 < strainNormSq s`),
`0 < s₁` and `s₃ < 0`, and the middle eigenvalue `s₂` strictly classifies the sign of both
`lodeParam s` and `betchovDensity s` across `+1 Pinch` (`s₂ < 0`), `0 Wait` (`s₂ = 0`), and
`-1 Sheet` (`0 < s₂`). -/
theorem step45_balanced_ternary_betchov_sign_trichotomy
    (s : PrincipalStress3) (hs : isDeviatoric s)
    (h12 : s.s1 ≥ s.s2) (h23 : s.s2 ≥ s.s3) (hnorm : 0 < strainNormSq s) :
    (0 < s.s1 ∧ s.s3 < 0) ∧
    (s.s2 < 0 → 0 < lodeParam s ∧ betchovDensity s < 0) ∧
    (s.s2 = 0 → lodeParam s = 0 ∧ betchovDensity s = 0) ∧
    (0 < s.s2 → lodeParam s < 0 ∧ 0 < betchovDensity s) := by
  have htr : s.s1 + s.s2 + s.s3 = 0 := hs
  have hs1_pos : 0 < s.s1 := by
    by_contra hle
    push Not at hle
    have hs2_le : s.s2 ≤ 0 := by linarith
    have hs3_le : s.s3 ≤ 0 := by linarith
    have hzero : s.s1 = 0 ∧ s.s2 = 0 ∧ s.s3 = 0 := ⟨by linarith, by linarith, by linarith⟩
    simp only [strainNormSq, hzero.1, hzero.2.1, hzero.2.2] at hnorm
    linarith
  have hs3_neg : s.s3 < 0 := by
    by_contra hge
    push Not at hge
    have hs2_ge : 0 ≤ s.s2 := by linarith
    have hs1_ge : 0 ≤ s.s1 := by linarith
    have hzero : s.s1 = 0 ∧ s.s2 = 0 ∧ s.s3 = 0 := ⟨by linarith, by linarith, by linarith⟩
    simp only [strainNormSq, hzero.1, hzero.2.1, hzero.2.2] at hnorm
    linarith
  have hden_pos : 0 < (Real.sqrt (strainNormSq s)) ^ 3 :=
    pow_pos (Real.sqrt_pos.mpr hnorm) 3
  have hsqrt6_pos : 0 < Real.sqrt 6 := Real.sqrt_pos.mpr (by norm_num)
  have hs13_neg : s.s1 * s.s3 < 0 := mul_neg_of_pos_of_neg hs1_pos hs3_neg
  refine ⟨⟨hs1_pos, hs3_neg⟩, ?_, ?_, ?_⟩
  · intro hs2_neg
    have hdet_pos : 0 < strainDet s := by
      unfold strainDet
      nlinarith
    refine ⟨?_, by unfold betchovDensity; linarith⟩
    unfold lodeParam
    exact div_pos (mul_pos (mul_pos (by norm_num) hsqrt6_pos) hdet_pos) hden_pos
  · intro hs2_zero
    have hdet_zero : strainDet s = 0 := by
      unfold strainDet
      rw [hs2_zero]
      ring
    refine ⟨?_, by unfold betchovDensity; rw [hdet_zero]; ring⟩
    unfold lodeParam
    rw [hdet_zero]
    ring
  · intro hs2_pos
    have hdet_neg : strainDet s < 0 := by
      unfold strainDet
      nlinarith
    refine ⟨?_, by unfold betchovDensity; linarith⟩
    unfold lodeParam
    exact div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (mul_pos (by norm_num) hsqrt6_pos) hdet_neg) hden_pos

/-- **Step 45, Theorem 3 (Squeezing-to-Stretching Ratio Ternary Law)**:
For ordered trace-free eigenvalues `s₁ ≥ s₂ ≥ s₃` (`isDeviatoric s`), the compressive thinning
dissipation rate `squeezeK2Rate s = -2 s₃` equals `2 * s₁ + 2 * s₂`, lies everywhere inside
`[s₁, 4 * s₁]`, and strictly crosses `2 * s₁` at `s₂ = 0` (`< 2 s₁` for `+1`, `= 2 s₁` for `0`,
`> 2 s₁` for `-1`). -/
theorem step45_squeezing_dissipation_ratio_ternary_law
    (s : PrincipalStress3) (hs : isDeviatoric s)
    (h12 : s.s1 ≥ s.s2) (h23 : s.s2 ≥ s.s3) :
    squeezeK2Rate s = 2 * s.s1 + 2 * s.s2 ∧
    (s.s1 ≤ squeezeK2Rate s ∧ squeezeK2Rate s ≤ 4 * s.s1) ∧
    (s.s2 < 0 → squeezeK2Rate s < 2 * s.s1) ∧
    (s.s2 = 0 → squeezeK2Rate s = 2 * s.s1) ∧
    (0 < s.s2 → 2 * s.s1 < squeezeK2Rate s) := by
  have htr : s.s1 + s.s2 + s.s3 = 0 := hs
  have hrate : squeezeK2Rate s = 2 * s.s1 + 2 * s.s2 := by
    unfold squeezeK2Rate
    linarith
  refine ⟨hrate, ⟨by linarith, by linarith⟩, ?_, ?_, ?_⟩
  · intro hs2
    linarith
  · intro hs2
    linarith
  · intro hs2
    linarith

/-- **Step 45, Theorem 4 (Exponential Viscous Sheet-Thinning Crossover Time)**:
Along a `-1` sheet of strain rate `a > 0`, where stretching grows at `a * exp(2 a t)` while
compressive thinning amplifies viscous braking `ν k₀² exp(4 a t)`, passing the finite log
crossover time `(1 / (4 a)) * log(a / (ν k₀²)) ≤ t` already bounds `a ≤ ν k₀² exp(4 a t)`, and
`(1 / (2 a)) * log(a / (ν k₀²)) ≤ t` forces `a * exp(2 a t) ≤ ν k₀² exp(4 a t)`. -/
theorem step45_viscous_sheet_thinning_exponential_dominance
    (a nu k0_sq t : ℝ) (ha : 0 < a) (hnu : 0 < nu) (hk0 : 0 < k0_sq) :
    ((1 / (4 * a)) * Real.log (a / (nu * k0_sq)) ≤ t →
      a ≤ nu * k0_sq * Real.exp (4 * a * t)) ∧
    ((1 / (2 * a)) * Real.log (a / (nu * k0_sq)) ≤ t →
      a * Real.exp (2 * a * t) ≤ nu * k0_sq * Real.exp (4 * a * t)) := by
  have hnk_pos : 0 < nu * k0_sq := mul_pos hnu hk0
  have hratio_pos : 0 < a / (nu * k0_sq) := div_pos ha hnk_pos
  refine ⟨?_, ?_⟩
  · intro ht
    have hlog : Real.log (a / (nu * k0_sq)) ≤ 4 * a * t := by
      have hm := mul_le_mul_of_nonneg_left ht (by positivity : 0 ≤ 4 * a)
      have hmul_cancel : 4 * a * ((1 / (4 * a)) * Real.log (a / (nu * k0_sq))) =
          Real.log (a / (nu * k0_sq)) := by
        have hne : 4 * a ≠ 0 := by positivity
        field_simp
      linarith
    have hexp : a / (nu * k0_sq) ≤ Real.exp (4 * a * t) := by
      calc
        a / (nu * k0_sq) = Real.exp (Real.log (a / (nu * k0_sq))) := (Real.exp_log hratio_pos).symm
        _ ≤ Real.exp (4 * a * t) := Real.exp_le_exp.mpr hlog
    have hmul := (div_le_iff₀ hnk_pos).mp hexp
    linarith
  · intro ht
    have hlog : Real.log (a / (nu * k0_sq)) ≤ 2 * a * t := by
      have hm := mul_le_mul_of_nonneg_left ht (by positivity : 0 ≤ 2 * a)
      have hmul_cancel : 2 * a * ((1 / (2 * a)) * Real.log (a / (nu * k0_sq))) =
          Real.log (a / (nu * k0_sq)) := by
        have hne : 2 * a ≠ 0 := by positivity
        field_simp
      linarith
    have hexp : a / (nu * k0_sq) ≤ Real.exp (2 * a * t) := by
      calc
        a / (nu * k0_sq) = Real.exp (Real.log (a / (nu * k0_sq))) := (Real.exp_log hratio_pos).symm
        _ ≤ Real.exp (2 * a * t) := Real.exp_le_exp.mpr hlog
    have ha_le : a ≤ nu * k0_sq * Real.exp (2 * a * t) := by
      have hmul := (div_le_iff₀ hnk_pos).mp hexp
      linarith
    have hm2 := mul_le_mul_of_nonneg_right ha_le (le_of_lt (Real.exp_pos (2 * a * t)))
    have hexp4 : Real.exp (2 * a * t) * Real.exp (2 * a * t) = Real.exp (4 * a * t) := by
      rw [← Real.exp_add]
      ring_nf
    calc
      a * Real.exp (2 * a * t) ≤ nu * k0_sq * Real.exp (2 * a * t) * Real.exp (2 * a * t) := hm2
      _ = nu * k0_sq * (Real.exp (2 * a * t) * Real.exp (2 * a * t)) := by ring
      _ = nu * k0_sq * Real.exp (4 * a * t) := by rw [hexp4]

/-! ### Section 2: Two-Region Betchov Pinch-to-Sheet Tax & Contraction (Theorems 5–8) -/

/-- **Step 45, Theorem 5 (Two-Region Betchov Sheet-Tax Inequality)**:
Across a `+1` pinch pocket `(Vp, Sp, Lp)` and a `-1` sheet sea `(Vs, Ss, Ls)` with nonnegative
inputs, net global stretching `twoRegionBetchovTotal` is strictly positive iff `Vp Sp³ Lp < Vs Ss³ Ls`;
if the `-1` sheet region vanishes (`Vs = 0 ∨ Ss = 0 ∨ Ls = 0`), global stretching cannot be positive;
and for pure extrema (`Lp = 1, Ls ≤ 1`), net positive stretching requires `Vp Sp³ ≤ Vs Ss³`. -/
theorem step45_two_region_betchov_sheet_tax_inequality
    (Vp Sp Lp Vs Ss Ls : ℝ)
    (hVp : 0 ≤ Vp) (hSp : 0 ≤ Sp) (hLp : 0 ≤ Lp)
    (hVs : 0 ≤ Vs) (hSs : 0 ≤ Ss) (hLs : 0 ≤ Ls) :
    (0 < twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls ↔ Vp * Sp ^ 3 * Lp < Vs * Ss ^ 3 * Ls) ∧
    (Vs = 0 ∨ Ss = 0 ∨ Ls = 0 → twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls ≤ 0) ∧
    (0 ≤ twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls → Lp = 1 → Ls ≤ 1 →
      Vp * Sp ^ 3 ≤ Vs * Ss ^ 3) := by
  have hc_pos : 0 < 4 / (3 * Real.sqrt 6) := by positivity
  have hp_nn : 0 ≤ Vp * Sp ^ 3 * Lp := by
    exact mul_nonneg (mul_nonneg hVp (pow_nonneg hSp 3)) hLp
  have hs_nn : 0 ≤ Vs * Ss ^ 3 * Ls := by
    exact mul_nonneg (mul_nonneg hVs (pow_nonneg hSs 3)) hLs
  refine ⟨?_, ?_, ?_⟩
  · unfold twoRegionBetchovTotal
    constructor
    · intro hpos
      have hdiff : 0 < Vs * Ss ^ 3 * Ls - Vp * Sp ^ 3 * Lp :=
        (mul_pos_iff_of_pos_left hc_pos).mp hpos
      linarith
    · intro hlt
      exact mul_pos hc_pos (by linarith)
  · intro hzero
    have hs0 : Vs * Ss ^ 3 * Ls = 0 := by
      rcases hzero with rfl | rfl | rfl <;> ring
    unfold twoRegionBetchovTotal
    rw [hs0]
    have hle : 0 - Vp * Sp ^ 3 * Lp ≤ 0 := by linarith
    exact mul_nonpos_of_nonneg_of_nonpos (le_of_lt hc_pos) hle
  · intro htot hLp1 hLs1
    unfold twoRegionBetchovTotal at htot
    have hdiff : 0 ≤ Vs * Ss ^ 3 * Ls - Vp * Sp ^ 3 * Lp :=
      (mul_nonneg_iff_of_pos_left hc_pos).mp htot
    have hle_Ls : Vs * Ss ^ 3 * Ls ≤ Vs * Ss ^ 3 := by
      have hss3 : 0 ≤ Vs * Ss ^ 3 := mul_nonneg hVs (pow_nonneg hSs 3)
      nlinarith
    rw [hLp1, mul_one] at hdiff
    linarith

/-- **Step 45, Theorem 6 (Pinch-to-Sheet Cubic Strain-Dissipation Tax Law)**:
For positive volumes `Vp, Vs > 0` with regional strain dissipations `Dp = Vp Sp²` and `Ds = Vs Ss²`,
any flow maintaining `0 ≤ twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls` satisfies the exact cubic tax
`Vs * Lp² * Dp³ ≤ Vp * Ls² * Ds³`. In particular, when `Vp ≤ Vs`, `0 < Lp`, and `Ls ≤ Lp`,
a localized `+1` pinch can never carry more dissipation than its `-1` sheet sea (`Dp ≤ Ds`). -/
theorem step45_pinch_to_sheet_dissipation_tax_cubic_law
    (Vp Sp Lp Vs Ss Ls : ℝ)
    (hVp : 0 < Vp) (hVs : 0 < Vs)
    (hSp : 0 ≤ Sp) (hLp : 0 ≤ Lp) (hSs : 0 ≤ Ss) (hLs : 0 ≤ Ls)
    (hpos : 0 ≤ twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls) :
    let Dp := Vp * Sp ^ 2
    let Ds := Vs * Ss ^ 2
    Vs * Lp ^ 2 * Dp ^ 3 ≤ Vp * Ls ^ 2 * Ds ^ 3 ∧
    (Vp ≤ Vs → 0 < Lp → Ls ≤ Lp → Dp ≤ Ds) := by
  intro Dp Ds
  have hc_pos : 0 < 4 / (3 * Real.sqrt 6) := by positivity
  have hle : Vp * Sp ^ 3 * Lp ≤ Vs * Ss ^ 3 * Ls := by
    unfold twoRegionBetchovTotal at hpos
    have hdiff := (mul_nonneg_iff_of_pos_left hc_pos).mp hpos
    linarith
  have hp_nn : 0 ≤ Vp * Sp ^ 3 * Lp := by positivity
  have hs_nn : 0 ≤ Vs * Ss ^ 3 * Ls := by positivity
  have hsq : (Vp * Sp ^ 3 * Lp) ^ 2 ≤ (Vs * Ss ^ 3 * Ls) ^ 2 := by
    nlinarith
  have hVpVs : 0 ≤ Vp * Vs := by positivity
  have hcubic : Vs * Lp ^ 2 * Dp ^ 3 ≤ Vp * Ls ^ 2 * Ds ^ 3 := by
    have h1 : Vs * Lp ^ 2 * Dp ^ 3 = (Vp * Vs) * (Vp * Sp ^ 3 * Lp) ^ 2 := by
      dsimp [Dp]
      ring
    have h2 : Vp * Ls ^ 2 * Ds ^ 3 = (Vp * Vs) * (Vs * Ss ^ 3 * Ls) ^ 2 := by
      dsimp [Ds]
      ring
    rw [h1, h2]
    exact mul_le_mul_of_nonneg_left hsq hVpVs
  refine ⟨hcubic, ?_⟩
  intro hV_le hLp_pos hL_le
  have hDp_nn : 0 ≤ Dp := by dsimp [Dp]; positivity
  have hDs_nn : 0 ≤ Ds := by dsimp [Ds]; positivity
  have hcoeff_pos : 0 < Vs * Lp ^ 2 := by positivity
  have hLs_sq : Ls ^ 2 ≤ Lp ^ 2 := by nlinarith
  have hcoeff_le : Vp * Ls ^ 2 ≤ Vs * Lp ^ 2 := by
    calc
      Vp * Ls ^ 2 ≤ Vp * Lp ^ 2 := mul_le_mul_of_nonneg_left hLs_sq (le_of_lt hVp)
      _ ≤ Vs * Lp ^ 2 := mul_le_mul_of_nonneg_right hV_le (sq_nonneg Lp)
  have hDs3_le : Vp * Ls ^ 2 * Ds ^ 3 ≤ Vs * Lp ^ 2 * Ds ^ 3 :=
    mul_le_mul_of_nonneg_right hcoeff_le (pow_nonneg hDs_nn 3)
  have hDp3_le : Dp ^ 3 ≤ Ds ^ 3 := by
    have hprod : Vs * Lp ^ 2 * Dp ^ 3 ≤ Vs * Lp ^ 2 * Ds ^ 3 := le_trans hcubic hDs3_le
    exact (mul_le_mul_iff_right₀ hcoeff_pos).mp hprod
  by_contra hlt
  push Not at hlt
  have hcube_diff : Dp ^ 3 - Ds ^ 3 = (Dp - Ds) * (Dp ^ 2 + Dp * Ds + Ds ^ 2) := by ring
  have hq : 0 < Dp ^ 2 + Dp * Ds + Ds ^ 2 := by nlinarith
  have hstrict : 0 < Dp ^ 3 - Ds ^ 3 := by
    rw [hcube_diff]
    exact mul_pos (by linarith) hq
  linarith

/-- **Step 45, Theorem 7 (Global Cybernetic Contraction Under Sheet Viscous Dominance)**:
Even with an arbitrary local `+1` pinch contribution `(Vp, Sp, Lp)`, once the surrounding `-1`
sheet region satisfies `Vs * Ss² * k_s² ≤ P` and sheet viscous braking dominates sheet stretching
`(4 / (3 √6)) * Ss * Ls ≤ ν * k_s²`, net global stretching obeys `twoRegionBetchovTotal ≤ ν * P`. -/
theorem step45_global_cybernetic_contraction_under_sheet_tax
    (Vp Sp Lp Vs Ss Ls nu k_s_sq P : ℝ)
    (hVp : 0 ≤ Vp) (hSp : 0 ≤ Sp) (hLp : 0 ≤ Lp)
    (hVs : 0 ≤ Vs) (_hSs : 0 ≤ Ss) (_hLs : 0 ≤ Ls)
    (hnu : 0 < nu) (hP_sheet : Vs * Ss ^ 2 * k_s_sq ≤ P)
    (hvisc : (4 / (3 * Real.sqrt 6)) * Ss * Ls ≤ nu * k_s_sq) :
    twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls ≤ nu * P := by
  have hc_pos : 0 < 4 / (3 * Real.sqrt 6) := by positivity
  have hp_nn : 0 ≤ Vp * Sp ^ 3 * Lp := by positivity
  have hsheet_nn : 0 ≤ Vs * Ss ^ 2 := by positivity
  have hupper : twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls ≤
      (Vs * Ss ^ 2) * ((4 / (3 * Real.sqrt 6)) * Ss * Ls) := by
    unfold twoRegionBetchovTotal
    have hrew : (4 / (3 * Real.sqrt 6)) * (Vs * Ss ^ 3 * Ls) =
        (Vs * Ss ^ 2) * ((4 / (3 * Real.sqrt 6)) * Ss * Ls) := by ring
    nlinarith
  have hmid : (Vs * Ss ^ 2) * ((4 / (3 * Real.sqrt 6)) * Ss * Ls) ≤ nu * (Vs * Ss ^ 2 * k_s_sq) := by
    have hmul := mul_le_mul_of_nonneg_left hvisc hsheet_nn
    linarith
  have htail : nu * (Vs * Ss ^ 2 * k_s_sq) ≤ nu * P :=
    mul_le_mul_of_nonneg_left hP_sheet (le_of_lt hnu)
  exact le_trans hupper (le_trans hmid htail)

/-- **Step 45, Theorem 8 (`0_WAIT` Zero-Betchov State Forces Immediate Viscous Decay)**:
At any stage with zero global Betchov stretching (`I_stretch = 0`), the enstrophy feedback rate
`2 * (I_stretch - ν * P) = -2 * ν * P ≤ 0`, strictly negative whenever palinstrophy `P > 0`. -/
theorem step45_zero_wait_state_forces_immediate_viscous_decay
    (nu P I_stretch : ℝ) (hnu : 0 < nu) (hP : 0 ≤ P) (hI : I_stretch = 0) :
    2 * (I_stretch - nu * P) = -2 * nu * P ∧
    2 * (I_stretch - nu * P) ≤ 0 ∧
    (0 < P → 2 * (I_stretch - nu * P) < 0) := by
  refine ⟨by rw [hI]; ring, ?_, ?_⟩
  · rw [hI]
    nlinarith
  · intro hP_pos
    rw [hI]
    nlinarith

/-! ### Section 3: Unified WQO Dichotomy & Numerical Witness (Theorems 9–10) -/

/-- **Step 45, Theorem 9 (Ternary Sheet-Tax + Triaxial Saddle + K₄ + WQO Unified Obstruction Dichotomy)**:
Composes Step 44 (`step44_triaxial_saddle_k4_and_wqo_unified_obstruction_dichotomy`) with Step 45's
ternary squeezing–dissipation law (`squeezeK2Rate s = 2 * s.s1 + 2 * s.s2`) and cubic pinch-to-sheet
dissipation tax (`Vs * Lp² * Dp³ ≤ Vp * Ls² * Ds³`). -/
theorem step45_ternary_sheet_tax_k4_and_wqo_unified_obstruction_dichotomy
    {τ : Type*} (minor : τ → τ → Prop) [IsPreorder τ minor]
    (hwqo : WellQuasiOrdered minor) (G : ℕ → τ)
    (L E : ℕ → ℝ) (nu reFloor : ℝ)
    (hnu : 0 < nu) (hfloor : 0 < reFloor)
    (hL_pos : ∀ n, 0 < L n) (hE_pos : ∀ n, 0 < E n)
    (hpersist : ∀ n, reFloor ≤ circulationReynolds (effectiveCirculation (E n) (L n)) nu)
    (f : ℕ → K4Flow) (hf : ∀ n, isDivFree (f n)) :
    (¬ IsAntiRecurring minor G ∧
      ∃ g : ℕ → ℕ,
        (∀ m n : ℕ, m ≤ n → minor (G (g m)) (G (g n))) ∧
        (∀ n : ℕ, reFloor ≤ circulationReynolds (effectiveCirculation (E (g n)) (L (g n))) nu)) ∧
    (∀ c1 c2 c3 : ℝ, allSixNonzero (fromLoopFluxes c1 c2 c3) →
      0 < vonMisesSq ⟨c1, c2, c3⟩ ∧
      sumSqCirculation (fromLoopFluxes c1 c2 c3) =
        (c1 ^ 2 + c2 ^ 2 + c3 ^ 2) + 2 * vonMisesSq ⟨c1, c2, c3⟩) ∧
    (∀ s : PrincipalStress3, isDeviatoric s → s.s1 ≥ s.s2 → s.s2 ≥ s.s3 →
      squeezeK2Rate s = 2 * s.s1 + 2 * s.s2 ∧ s.s1 ≤ squeezeK2Rate s ∧ squeezeK2Rate s ≤ 4 * s.s1) ∧
    (∀ Vp Sp Lp Vs Ss Ls : ℝ,
      0 < Vp → 0 < Vs → 0 ≤ Sp → 0 ≤ Lp → 0 ≤ Ss → 0 ≤ Ls →
      0 ≤ twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls →
      Vs * Lp ^ 2 * (Vp * Sp ^ 2) ^ 3 ≤ Vp * Ls ^ 2 * (Vs * Ss ^ 2) ^ 3) := by
  have hdich44 := step44_triaxial_saddle_k4_and_wqo_unified_obstruction_dichotomy
    minor hwqo G L E nu reFloor hnu hfloor hL_pos hE_pos hpersist f hf
  refine ⟨hdich44.1, hdich44.2.1, ?_, ?_⟩
  · intro s hs h12 h23
    have hsq := step45_squeezing_dissipation_ratio_ternary_law s hs h12 h23
    exact ⟨hsq.1, hsq.2.1.1, hsq.2.1.2⟩
  · intro Vp Sp Lp Vs Ss Ls hVp hVs hSp hLp hSs hLs htot
    exact (step45_pinch_to_sheet_dissipation_tax_cubic_law Vp Sp Lp Vs Ss Ls hVp hVs hSp hLp hSs hLs htot).1

/-- **Step 45, Theorem 10 (Explicit Balanced-Ternary Pinch/Wait/Sheet & 10× Sheet-Tax Certificate)**:
Verifies exact witnesses for all three Lode trits plus the `10^-3`-volume pinch tax:
- `+1` pinch `⟨2, -1, -1⟩`: `lodeParam = 1`, `betchovDensity = -8`, `squeezeK2Rate = 2`;
- `0` wait `⟨1, 0, -1⟩`: `lodeParam = 0`, `betchovDensity = 0`, `squeezeK2Rate = 2`;
- `-1` sheet `⟨1, 1, -2⟩`: `lodeParam = -1`, `betchovDensity = 8`, `squeezeK2Rate = 4` (`4:1`);
- Two-region tax: a `Vp = 1/1000` pinch carrying `Dp = (1/1000) * Sp² = 1` with `0 ≤ twoRegionBetchovTotal` forces `10 ≤ Ds = 1 * Ss²`. -/
theorem step45_explicit_ternary_pinch_wait_sheet_and_tax_certificate :
    let s_pinch : PrincipalStress3 := ⟨2, -1, -1⟩
    let s_wait : PrincipalStress3 := ⟨1, 0, -1⟩
    let s_sheet : PrincipalStress3 := ⟨1, 1, -2⟩
    isDeviatoric s_pinch ∧
    lodeParam s_pinch = 1 ∧
    betchovDensity s_pinch = -8 ∧
    squeezeK2Rate s_pinch = 2 ∧
    isDeviatoric s_wait ∧
    lodeParam s_wait = 0 ∧
    betchovDensity s_wait = 0 ∧
    squeezeK2Rate s_wait = 2 ∧
    isDeviatoric s_sheet ∧
    lodeParam s_sheet = -1 ∧
    betchovDensity s_sheet = 8 ∧
    squeezeK2Rate s_sheet = 4 ∧
    (∀ Sp Ss : ℝ, 0 ≤ Sp → 0 ≤ Ss →
      0 ≤ twoRegionBetchovTotal (1 / 1000) Sp 1 1 Ss 1 →
      (1 / 1000 : ℝ) * Sp ^ 2 = 1 →
      10 ≤ (1 : ℝ) * Ss ^ 2) := by
  intro s_pinch s_wait s_sheet
  have hsqrt6_pos : 0 < Real.sqrt 6 := Real.sqrt_pos.mpr (by norm_num)
  have hsqrt6_ne : Real.sqrt 6 ≠ 0 := ne_of_gt hsqrt6_pos
  have hsq6 : Real.sqrt 6 ^ 2 = 6 := Real.sq_sqrt (by norm_num)
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · norm_num [s_pinch, isDeviatoric]
  · unfold lodeParam strainDet strainNormSq
    norm_num [s_pinch]
    have hpow3 : Real.sqrt 6 ^ 3 = 6 * Real.sqrt 6 := by
      calc
        Real.sqrt 6 ^ 3 = Real.sqrt 6 ^ 2 * Real.sqrt 6 := by ring
        _ = 6 * Real.sqrt 6 := by rw [hsq6]
    rw [hpow3]
    field_simp
    norm_num
  · norm_num [s_pinch, betchovDensity, strainDet]
  · norm_num [s_pinch, squeezeK2Rate]
  · norm_num [s_wait, isDeviatoric]
  · norm_num [s_wait, lodeParam, strainDet]
  · norm_num [s_wait, betchovDensity, strainDet]
  · norm_num [s_wait, squeezeK2Rate]
  · norm_num [s_sheet, isDeviatoric]
  · unfold lodeParam strainDet strainNormSq
    norm_num [s_sheet]
    have hpow3 : Real.sqrt 6 ^ 3 = 6 * Real.sqrt 6 := by
      calc
        Real.sqrt 6 ^ 3 = Real.sqrt 6 ^ 2 * Real.sqrt 6 := by ring
        _ = 6 * Real.sqrt 6 := by rw [hsq6]
    rw [hpow3]
    field_simp
    norm_num
  · norm_num [s_sheet, betchovDensity, strainDet]
  · norm_num [s_sheet, squeezeK2Rate]
  · intro Sp Ss hSp hSs htot hDp1
    have htax := (step45_pinch_to_sheet_dissipation_tax_cubic_law
      (1 / 1000) Sp 1 1 Ss 1 (by norm_num) (by norm_num) hSp (by norm_num) hSs (by norm_num) htot).1
    rw [hDp1] at htax
    have hDs3 : (1000 : ℝ) ≤ ((1 : ℝ) * Ss ^ 2) ^ 3 := by linarith
    by_contra hlt
    push Not at hlt
    have hDs_nn : 0 ≤ (1 : ℝ) * Ss ^ 2 := by positivity
    have hlt3 : ((1 : ℝ) * Ss ^ 2) ^ 3 < (10 : ℝ) ^ 3 := pow_lt_pow_left₀ hlt hDs_nn (by norm_num)
    linarith

end NavierStokesContinuum
