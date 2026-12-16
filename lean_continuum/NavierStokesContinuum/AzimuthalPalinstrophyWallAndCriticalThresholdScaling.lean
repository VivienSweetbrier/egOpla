module

public import NavierStokesContinuum.DiscretelySelfSimilarPeriodicIsometryAndOriginSheetAudit

/-!
# Step 47 (`NavierStokesContinuum.AzimuthalPalinstrophyWallAndCriticalThresholdScaling`)
Azimuthal Palinstrophy Wall, Quartic `m⁴` Critical Enstrophy Threshold, Page-72 Log-Spiral
Threshold Reduction, and Galerkin Resolvability Bounds (formalizing Experiment #18):

1. **Amplitude Scaling, Critical Enstrophy & Reynolds Equivalence (Theorems 1–2)**:
   - `step47_amplitude_scaling_critical_enstrophy_law`
     (`u ↦ Λ u` scales `G(Λ u) = Λ G₀` and pins the threshold `Λ G₀ = 1 ↔ Λ² Ω_ref = Ω_ref / G₀²`);
   - `step47_reynolds_equivalence_and_critical_viscosity_scaling`
     (`G(Λ u, ν) = G(u, ν / Λ)`, `ν_crit(Λ u) = Λ ν_crit(u)`, and `G = ν_crit / ν`).
2. **Quartic `m⁴` Palinstrophy Wall & Log-Spiral Reduction (Theorems 3–4)**:
   - `step47_azimuthal_palinstrophy_quartic_critical_enstrophy_wall`
     (`P ≥ k_eff² Ω` with `k_eff² = k₀² + (m / r)²` forces `Ω_crit ≥ (ν / α_eff)² (m / r)⁴`);
   - `step47_log_spiral_twist_threshold_reduction`
     (`(1 + δ)` stretching lift at non-increased palinstrophy drops `Ω_crit` by `1 / (1 + δ)²`).
3. **Viscosity Bracket, Enstrophy Growth, Galerkin Cutoff & Periodic Margin (Theorems 5–8)**:
   - `step47_viscosity_bracket_supercritical_crossing`
     (`2 ν_crit ↦ 1/2`, `ν_crit / 2 ↦ 2`, `ν_crit / 4 ↦ 4`, and `ν < ν_crit ↔ 1 < G`);
   - `step47_enstrophy_growth_sign_and_subcritical_decay`
     (`2 (I - ν P) = 2 ν P (G - 1)` gives exact supercritical growth vs. subcritical decay);
   - `step47_galerkin_azimuthal_arm_resolvability_bound`
     (`m / (2 π r) < M ↔ m < 2 π r M` and `19 / (2 π · 0.24) < 21` on `64³`);
   - `step47_periodic_balance_raises_critical_enstrophy_margin`
     (Step 46's `I_bar = P_bar + Ω_bar / 4` raises `Ω_crit_periodic = Ω_crit · (I_bar / P_bar)²`).
4. **Unified Funnel Compatibility & Experiment #18 Witness Certificate (Theorems 9–10)**:
   - `step47_complete_funnel_and_palinstrophy_threshold_synthesis`;
   - `step47_explicit_experiment18_m19_threshold_certificate`.

`probabilistic_structural` (standard Lean classical axioms `[propext, Classical.choice, Quot.sound]`
only; `0` `sorryAx`, `0` custom axioms; formalizes the exact finite-amplitude threshold laws and
resolvability constraints measured in Experiment #18, without claiming an unconditional Clay
Millennium proof or independent verification of any external certificate).
-/

@[expose] public section

noncomputable section

namespace NavierStokesContinuum

/-! ### Public Definitions (6) -/

/-- Global cybernetic feedback ratio `G_global = I_stretch / (ν P)`. -/
def cyberneticFeedbackRatio (I nu P : ℝ) : ℝ :=
  I / (nu * P)

/-- Critical enstrophy threshold `Ω_crit = Ω_ref / G₀²` where `G_global = 1`. -/
def criticalEnstrophy (OmRef G0 : ℝ) : ℝ :=
  OmRef / G0 ^ 2

/-- Critical viscosity threshold `ν_crit = I_stretch / P` where `G_global = 1`. -/
def criticalViscosity (I P : ℝ) : ℝ :=
  I / P

/-- Effective squared wavenumber `k_eff²(m) = k₀² + (m / r)²` for azimuthal mode `m` at radius `r`. -/
def azimuthalEffWavenumberSq (k0sq r : ℝ) (m : ℕ) : ℝ :=
  k0sq + ((m : ℝ) / r) ^ 2

/-- Instantaneous enstrophy balance growth rate `dΩ/dt = 2 (I_stretch - ν P)`. -/
def enstrophyGrowthRate (I nu P : ℝ) : ℝ :=
  2 * (I - nu * P)

/-- Periodic self-similar critical enstrophy `Ω_crit · (1 + Ω_bar / (4 P_bar))²`. -/
def periodicSupercriticalEnstrophy (OmRef G0 OmBar PBar : ℝ) : ℝ :=
  OmRef * (1 + OmBar / (4 * PBar)) ^ 2 / G0 ^ 2

/-! ### Section 1: Amplitude Scaling, Quartic `m⁴` Wall & Spiral Reduction (Theorems 1–4) -/

/-- **Step 47, Theorem 1 (Amplitude Scaling & Critical Enstrophy Law)**:
Rescaling `u ↦ Λ u` (`0 < Λ`) maps `(I, P, Ω_ref) ↦ (Λ³ I, Λ² P, Λ² Ω_ref)` and sends
`G₀ ↦ Λ G₀`, giving the exact threshold equivalence `Λ G₀ = 1 ↔ Λ² Ω_ref = criticalEnstrophy Ω_ref G₀`
and supercritical crossing `1 < Λ G₀ ↔ criticalEnstrophy Ω_ref G₀ < Λ² Ω_ref`. -/
theorem step47_amplitude_scaling_critical_enstrophy_law
    (Lam OmRef I nu P : ℝ)
    (hLam : 0 < Lam) (hOm : 0 < OmRef) (hI : 0 < I) (hnu : 0 < nu) (hP : 0 < P) :
    let G0 := cyberneticFeedbackRatio I nu P
    cyberneticFeedbackRatio (Lam ^ 3 * I) nu (Lam ^ 2 * P) = Lam * G0 ∧
    0 < G0 ∧
    (Lam * G0 = 1 ↔ Lam ^ 2 * OmRef = criticalEnstrophy OmRef G0) ∧
    (1 < Lam * G0 ↔ criticalEnstrophy OmRef G0 < Lam ^ 2 * OmRef) ∧
    (Lam * G0 < 1 ↔ Lam ^ 2 * OmRef < criticalEnstrophy OmRef G0) := by
  intro G0
  have hG0 : 0 < G0 := div_pos hI (mul_pos hnu hP)
  have hG0sq : 0 < G0 ^ 2 := sq_pos_of_pos hG0
  have hprod_pos : 0 < Lam * G0 := mul_pos hLam hG0
  have hscale : cyberneticFeedbackRatio (Lam ^ 3 * I) nu (Lam ^ 2 * P) = Lam * G0 := by
    simp only [G0, cyberneticFeedbackRatio]
    have hLam_ne : Lam ≠ 0 := ne_of_gt hLam
    have hnu_ne : nu ≠ 0 := ne_of_gt hnu
    have hP_ne : P ≠ 0 := ne_of_gt hP
    field_simp
  refine ⟨hscale, hG0, ?_, ?_, ?_⟩
  · constructor
    · intro h
      have hsq : Lam ^ 2 * G0 ^ 2 = 1 := by nlinarith
      rw [criticalEnstrophy, eq_div_iff (pow_ne_zero 2 (ne_of_gt hG0))]
      calc
        Lam ^ 2 * OmRef * G0 ^ 2 = OmRef * (Lam * G0) ^ 2 := by ring
        _ = OmRef * 1 ^ 2 := by rw [h]
        _ = OmRef := by ring
    · intro h
      rw [criticalEnstrophy] at h
      have hG0_ne : G0 ≠ 0 := ne_of_gt hG0
      have h2 : (Lam * G0) ^ 2 * OmRef = 1 * OmRef := by
        calc
          (Lam * G0) ^ 2 * OmRef = (Lam ^ 2 * OmRef) * G0 ^ 2 := by ring
          _ = (OmRef / G0 ^ 2) * G0 ^ 2 := by rw [h]
          _ = 1 * OmRef := by field_simp
      have hsq : (Lam * G0) ^ 2 = 1 := mul_right_cancel₀ (ne_of_gt hOm) h2
      nlinarith
  · constructor
    · intro h
      rw [criticalEnstrophy, div_lt_iff₀ hG0sq]
      have hsq : 1 < (Lam * G0) ^ 2 := by nlinarith
      have hmul : OmRef * 1 < OmRef * (Lam * G0) ^ 2 := mul_lt_mul_of_pos_left hsq hOm
      linarith
    · intro h
      rw [criticalEnstrophy, div_lt_iff₀ hG0sq] at h
      have hmul : OmRef * 1 < OmRef * (Lam * G0) ^ 2 := by linarith
      have hsq : 1 < (Lam * G0) ^ 2 := (mul_lt_mul_iff_right₀ hOm).mp hmul
      nlinarith
  · constructor
    · intro h
      rw [criticalEnstrophy, lt_div_iff₀ hG0sq]
      have hsq : (Lam * G0) ^ 2 < 1 := by nlinarith
      have hmul : OmRef * (Lam * G0) ^ 2 < OmRef * 1 := mul_lt_mul_of_pos_left hsq hOm
      linarith
    · intro h
      rw [criticalEnstrophy, lt_div_iff₀ hG0sq] at h
      have hmul : OmRef * (Lam * G0) ^ 2 < OmRef * 1 := by linarith
      have hsq : (Lam * G0) ^ 2 < 1 := (mul_lt_mul_iff_right₀ hOm).mp hmul
      nlinarith

/-- **Step 47, Theorem 2 (Reynolds Equivalence & Critical Viscosity Scaling)**:
Rescaling amplitude by `Λ > 0` at fixed `ν` equals keeping amplitude fixed at viscosity `ν / Λ`;
critical viscosity scales linearly `ν_crit(Λ u) = Λ ν_crit(u)`, and `G_global = ν_crit / ν`. -/
theorem step47_reynolds_equivalence_and_critical_viscosity_scaling
    (Lam I nu P : ℝ)
    (hLam : 0 < Lam) (hI : 0 < I) (hnu : 0 < nu) (hP : 0 < P) :
    cyberneticFeedbackRatio (Lam ^ 3 * I) nu (Lam ^ 2 * P) =
      cyberneticFeedbackRatio I (nu / Lam) P ∧
    criticalViscosity (Lam ^ 3 * I) (Lam ^ 2 * P) = Lam * criticalViscosity I P ∧
    cyberneticFeedbackRatio I (criticalViscosity I P) P = 1 ∧
    cyberneticFeedbackRatio I nu P = criticalViscosity I P / nu := by
  have hLam_ne : Lam ≠ 0 := ne_of_gt hLam
  have hI_ne : I ≠ 0 := ne_of_gt hI
  have hnu_ne : nu ≠ 0 := ne_of_gt hnu
  have hP_ne : P ≠ 0 := ne_of_gt hP
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    simp only [cyberneticFeedbackRatio, criticalViscosity] <;>
    field_simp

/-- **Step 47, Theorem 3 (Azimuthal Palinstrophy Floor & Quartic `m⁴` Critical Enstrophy Wall)**:
If an `m`-harmonic configuration at ring radius `r > 0` satisfies the palinstrophy lower bound
`P ≥ (k₀² + (m / r)²) Ω` and the Cauchy–Schwarz stretching cap `I ≤ α_eff Ω^(3/2)`, then
`G_global ≤ α_eff √Ω / (ν k_eff²)` and critical enstrophy rises quartically:
`Ω_crit ≥ (ν / α_eff)² (m / r)⁴`. -/
theorem step47_azimuthal_palinstrophy_quartic_critical_enstrophy_wall
    (k0sq r : ℝ) (m : ℕ) (Om P I nu αEff : ℝ)
    (hk0 : 0 ≤ k0sq) (hr : 0 < r) (hk_pos : 0 < azimuthalEffWavenumberSq k0sq r m)
    (hOm : 0 < Om) (hP : 0 < P) (hI : 0 < I) (hnu : 0 < nu) (hα : 0 < αEff)
    (hPal : azimuthalEffWavenumberSq k0sq r m * Om ≤ P)
    (hStr : I ≤ αEff * Om * Real.sqrt Om) :
    ((m : ℝ) / r) ^ 2 * Om ≤ P ∧
    cyberneticFeedbackRatio I nu P ≤
      (αEff * Real.sqrt Om) / (nu * azimuthalEffWavenumberSq k0sq r m) ∧
    (nu / αEff) ^ 2 * (azimuthalEffWavenumberSq k0sq r m) ^ 2 ≤
      criticalEnstrophy Om (cyberneticFeedbackRatio I nu P) ∧
    (nu / αEff) ^ 2 * ((m : ℝ) / r) ^ 4 ≤
      criticalEnstrophy Om (cyberneticFeedbackRatio I nu P) := by
  have hmr_nonneg : 0 ≤ (m : ℝ) / r := div_nonneg (Nat.cast_nonneg m) (le_of_lt hr)
  have hmr_sq_nonneg : 0 ≤ ((m : ℝ) / r) ^ 2 := sq_nonneg ((m : ℝ) / r)
  have hmr_le_keff : ((m : ℝ) / r) ^ 2 ≤ azimuthalEffWavenumberSq k0sq r m := by
    simp only [azimuthalEffWavenumberSq]
    linarith
  have hPal_m : ((m : ℝ) / r) ^ 2 * Om ≤ P := by
    have hmul : ((m : ℝ) / r) ^ 2 * Om ≤ azimuthalEffWavenumberSq k0sq r m * Om :=
      mul_le_mul_of_nonneg_right hmr_le_keff (le_of_lt hOm)
    exact le_trans hmul hPal
  have hG_upper :
      cyberneticFeedbackRatio I nu P ≤
        (αEff * Real.sqrt Om) / (nu * azimuthalEffWavenumberSq k0sq r m) := by
    have hden_pos : 0 < nu * (azimuthalEffWavenumberSq k0sq r m * Om) :=
      mul_pos hnu (mul_pos hk_pos hOm)
    have hden_le : nu * (azimuthalEffWavenumberSq k0sq r m * Om) ≤ nu * P :=
      mul_le_mul_of_nonneg_left hPal (le_of_lt hnu)
    have hdiv :
        I / (nu * P) ≤ (αEff * Om * Real.sqrt Om) / (nu * (azimuthalEffWavenumberSq k0sq r m * Om)) :=
      div_le_div₀ (by positivity) hStr hden_pos hden_le
    have hOm_ne : Om ≠ 0 := ne_of_gt hOm
    have hnu_ne : nu ≠ 0 := ne_of_gt hnu
    have hk_ne : azimuthalEffWavenumberSq k0sq r m ≠ 0 := ne_of_gt hk_pos
    have hrhs :
        (αEff * Om * Real.sqrt Om) / (nu * (azimuthalEffWavenumberSq k0sq r m * Om)) =
          (αEff * Real.sqrt Om) / (nu * azimuthalEffWavenumberSq k0sq r m) := by
      field_simp
    simp only [cyberneticFeedbackRatio]
    exact hdiv.trans_eq hrhs
  have hcrit_keff :
      (nu / αEff) ^ 2 * (azimuthalEffWavenumberSq k0sq r m) ^ 2 ≤
        criticalEnstrophy Om (cyberneticFeedbackRatio I nu P) := by
    set G0 := cyberneticFeedbackRatio I nu P
    have hG0_pos : 0 < G0 := div_pos hI (mul_pos hnu hP)
    have hnuk_pos : 0 < nu * azimuthalEffWavenumberSq k0sq r m := mul_pos hnu hk_pos
    have hprod_le : G0 * (nu * azimuthalEffWavenumberSq k0sq r m) ≤ αEff * Real.sqrt Om := by
      exact (le_div_iff₀ hnuk_pos).mp hG_upper
    have hsq_le :
        (G0 * (nu * azimuthalEffWavenumberSq k0sq r m)) ^ 2 ≤ (αEff * Real.sqrt Om) ^ 2 :=
      pow_le_pow_left₀ (le_of_lt (mul_pos hG0_pos hnuk_pos)) hprod_le 2
    have hsq_om : (αEff * Real.sqrt Om) ^ 2 = αEff ^ 2 * Om := by
      rw [mul_pow, Real.sq_sqrt (le_of_lt hOm)]
    rw [hsq_om] at hsq_le
    rw [criticalEnstrophy, le_div_iff₀ (sq_pos_of_pos hG0_pos)]
    have hα_ne : αEff ≠ 0 := ne_of_gt hα
    have hident :
        ((nu / αEff) ^ 2 * (azimuthalEffWavenumberSq k0sq r m) ^ 2) * G0 ^ 2 * αEff ^ 2 =
          (G0 * (nu * azimuthalEffWavenumberSq k0sq r m)) ^ 2 := by
      field_simp
    have hαsq_pos : 0 < αEff ^ 2 := sq_pos_of_pos hα
    nlinarith
  have hcrit_m4 :
      (nu / αEff) ^ 2 * ((m : ℝ) / r) ^ 4 ≤
        criticalEnstrophy Om (cyberneticFeedbackRatio I nu P) := by
    have hpow4_le : ((m : ℝ) / r) ^ 4 ≤ (azimuthalEffWavenumberSq k0sq r m) ^ 2 := by
      have h2 := pow_le_pow_left₀ hmr_sq_nonneg hmr_le_keff 2
      have heq : (((m : ℝ) / r) ^ 2) ^ 2 = ((m : ℝ) / r) ^ 4 := by ring
      linarith
    have hmul := mul_le_mul_of_nonneg_left hpow4_le (sq_nonneg (nu / αEff))
    exact le_trans hmul hcrit_keff
  exact ⟨hPal_m, hG_upper, hcrit_keff, hcrit_m4⟩

/-- **Step 47, Theorem 4 (Logarithmic-Spiral Phase-Twist Threshold Reduction)**:
If adding logarithmic-spiral twist lifts stretching `I_sp ≥ (1 + δ) I_un` (`0 < δ`) without
increasing palinstrophy `P_sp ≤ P_un`, then `G_sp ≥ (1 + δ) G_un` and critical enstrophy drops
strictly by at least `(1 + δ)⁻²`: `Ω_crit_sp ≤ Ω_crit_un / (1 + δ)² < Ω_crit_un`. -/
theorem step47_log_spiral_twist_threshold_reduction
    (OmRef I_un I_sp P_un P_sp nu δ : ℝ)
    (hOm : 0 < OmRef) (hI_un : 0 < I_un)
    (hP_un : 0 < P_un) (hP_sp : 0 < P_sp) (hnu : 0 < nu) (hδ : 0 < δ)
    (hLift : (1 + δ) * I_un ≤ I_sp) (hPal : P_sp ≤ P_un) :
    (1 + δ) * cyberneticFeedbackRatio I_un nu P_un ≤ cyberneticFeedbackRatio I_sp nu P_sp ∧
    criticalEnstrophy OmRef (cyberneticFeedbackRatio I_sp nu P_sp) ≤
      criticalEnstrophy OmRef (cyberneticFeedbackRatio I_un nu P_un) / (1 + δ) ^ 2 ∧
    criticalEnstrophy OmRef (cyberneticFeedbackRatio I_sp nu P_sp) <
      criticalEnstrophy OmRef (cyberneticFeedbackRatio I_un nu P_un) := by
  have h1δ : 0 < 1 + δ := by linarith
  have hGun_pos : 0 < cyberneticFeedbackRatio I_un nu P_un :=
    div_pos hI_un (mul_pos hnu hP_un)
  have hG_lift :
      (1 + δ) * cyberneticFeedbackRatio I_un nu P_un ≤ cyberneticFeedbackRatio I_sp nu P_sp := by
    simp only [cyberneticFeedbackRatio]
    have hden_sp_pos : 0 < nu * P_sp := mul_pos hnu hP_sp
    have hden_le : nu * P_sp ≤ nu * P_un := mul_le_mul_of_nonneg_left hPal (le_of_lt hnu)
    have hdiv : ((1 + δ) * I_un) / (nu * P_un) ≤ I_sp / (nu * P_sp) :=
      div_le_div₀ (le_trans (le_of_lt (mul_pos h1δ hI_un)) hLift) hLift hden_sp_pos hden_le
    have heq : (1 + δ) * (I_un / (nu * P_un)) = ((1 + δ) * I_un) / (nu * P_un) := by ring
    exact heq.trans_le hdiv
  have hcrit_drop :
      criticalEnstrophy OmRef (cyberneticFeedbackRatio I_sp nu P_sp) ≤
        criticalEnstrophy OmRef (cyberneticFeedbackRatio I_un nu P_un) / (1 + δ) ^ 2 := by
    set Gun := cyberneticFeedbackRatio I_un nu P_un
    set Gsp := cyberneticFeedbackRatio I_sp nu P_sp
    have hprod_pos : 0 < (1 + δ) * Gun := mul_pos h1δ hGun_pos
    have hsq_le : ((1 + δ) * Gun) ^ 2 ≤ Gsp ^ 2 :=
      pow_le_pow_left₀ (le_of_lt hprod_pos) hG_lift 2
    have hden_pos : 0 < (1 + δ) ^ 2 * Gun ^ 2 :=
      mul_pos (pow_pos h1δ 2) (sq_pos_of_pos hGun_pos)
    have hsq_le' : (1 + δ) ^ 2 * Gun ^ 2 ≤ Gsp ^ 2 := by
      have : ((1 + δ) * Gun) ^ 2 = (1 + δ) ^ 2 * Gun ^ 2 := by ring
      linarith
    have hdiv : OmRef / Gsp ^ 2 ≤ OmRef / ((1 + δ) ^ 2 * Gun ^ 2) :=
      div_le_div_of_nonneg_left (le_of_lt hOm) hden_pos hsq_le'
    have hrhs : OmRef / ((1 + δ) ^ 2 * Gun ^ 2) = (OmRef / Gun ^ 2) / (1 + δ) ^ 2 := by
      have h1δ_ne : 1 + δ ≠ 0 := ne_of_gt h1δ
      have hGun_ne : Gun ≠ 0 := ne_of_gt hGun_pos
      field_simp
    simp only [criticalEnstrophy]
    exact hdiv.trans_eq hrhs
  have hcrit_strict :
      criticalEnstrophy OmRef (cyberneticFeedbackRatio I_sp nu P_sp) <
        criticalEnstrophy OmRef (cyberneticFeedbackRatio I_un nu P_un) := by
    have hcrit_un_pos : 0 < criticalEnstrophy OmRef (cyberneticFeedbackRatio I_un nu P_un) :=
      div_pos hOm (sq_pos_of_pos hGun_pos)
    have hsq_gt_one : 1 < (1 + δ) ^ 2 := by nlinarith
    have hdiv_lt :
        criticalEnstrophy OmRef (cyberneticFeedbackRatio I_un nu P_un) / (1 + δ) ^ 2 <
          criticalEnstrophy OmRef (cyberneticFeedbackRatio I_un nu P_un) :=
      div_lt_self hcrit_un_pos hsq_gt_one
    exact lt_of_le_of_lt hcrit_drop hdiv_lt
  exact ⟨hG_lift, hcrit_drop, hcrit_strict⟩

/-! ### Section 2: Viscosity Bracket, Growth Sign, Galerkin Cutoff & Periodic Margin (Theorems 5–8) -/

/-- **Step 47, Theorem 5 (Viscosity-Sweep Threshold Crossing Bracket)**:
Setting `ν_crit = criticalViscosity I P = I / P` yields exact Experiment #18 Phase B brackets:
`2 ν_crit ↦ G = 1/2`, `ν_crit / 2 ↦ G = 2`, `ν_crit / 4 ↦ G = 4`, and `ν < ν_crit ↔ 1 < G`. -/
theorem step47_viscosity_bracket_supercritical_crossing
    (I P : ℝ) (hI : 0 < I) (hP : 0 < P) :
    let nuCrit := criticalViscosity I P
    0 < nuCrit ∧
    cyberneticFeedbackRatio I (2 * nuCrit) P = 1 / 2 ∧
    cyberneticFeedbackRatio I (nuCrit / 2) P = 2 ∧
    cyberneticFeedbackRatio I (nuCrit / 4) P = 4 ∧
    (∀ nu : ℝ, 0 < nu → (nu < nuCrit ↔ 1 < cyberneticFeedbackRatio I nu P)) := by
  intro nuCrit
  have hnuCrit : 0 < nuCrit := div_pos hI hP
  have hI_ne : I ≠ 0 := ne_of_gt hI
  have hP_ne : P ≠ 0 := ne_of_gt hP
  refine ⟨hnuCrit, ?_, ?_, ?_, ?_⟩
  · simp only [nuCrit, cyberneticFeedbackRatio, criticalViscosity]
    field_simp
  · simp only [nuCrit, cyberneticFeedbackRatio, criticalViscosity]
    field_simp
  · simp only [nuCrit, cyberneticFeedbackRatio, criticalViscosity]
    field_simp
  · intro nu hnu
    simp only [nuCrit, cyberneticFeedbackRatio, criticalViscosity]
    rw [lt_div_iff₀ hP, one_lt_div (mul_pos hnu hP)]

/-- **Step 47, Theorem 6 (Exact Enstrophy Growth Sign vs. Subcritical Decay)**:
For any positive viscosity `ν > 0` and palinstrophy `P > 0`, `enstrophyGrowthRate I ν P =
2 ν P (G_global - 1)`, so positive enstrophy growth occurs iff `1 < G_global` and decay
`≤ 0` holds iff `G_global ≤ 1`. -/
theorem step47_enstrophy_growth_sign_and_subcritical_decay
    (I nu P : ℝ) (hnu : 0 < nu) (hP : 0 < P) :
    (0 < enstrophyGrowthRate I nu P ↔ 1 < cyberneticFeedbackRatio I nu P) ∧
    (enstrophyGrowthRate I nu P ≤ 0 ↔ cyberneticFeedbackRatio I nu P ≤ 1) ∧
    enstrophyGrowthRate I nu P = 2 * nu * P * (cyberneticFeedbackRatio I nu P - 1) := by
  have h2np_pos : 0 < 2 * nu * P := by positivity
  have hfact :
      enstrophyGrowthRate I nu P = 2 * nu * P * (cyberneticFeedbackRatio I nu P - 1) := by
    simp only [enstrophyGrowthRate, cyberneticFeedbackRatio]
    have hnu_ne : nu ≠ 0 := ne_of_gt hnu
    have hP_ne : P ≠ 0 := ne_of_gt hP
    field_simp
  refine ⟨?_, ?_, hfact⟩
  · rw [hfact, mul_pos_iff_of_pos_left h2np_pos]
    exact ⟨fun h => by linarith, fun h => by linarith⟩
  · rw [hfact]
    constructor
    · intro h
      have hle : cyberneticFeedbackRatio I nu P - 1 ≤ 0 := by nlinarith
      linarith
    · intro h
      exact mul_nonpos_of_nonneg_of_nonpos (le_of_lt h2np_pos) (by linarith)

/-- **Step 47, Theorem 7 (Galerkin Azimuthal-Arm Resolvability Bound)**:
Resolving `m` azimuthal modes on a circle of radius `r > 0` within Fourier cutoff `M > 0`
requires `m / (2 π r) < M ↔ m < 2 π r M` (`0 < 2 π r M`). For the Page-72 `19`-arm ring at
`r = 0.24`, `19 / (2 π · 0.24) < 21` (satisfied by `Grid3D(64)` with Nyquist `N / 3 = 21`). -/
theorem step47_galerkin_azimuthal_arm_resolvability_bound
    (m : ℕ) (r M : ℝ) (hr : 0 < r) (hM : 0 < M) :
    0 < 2 * Real.pi * r * M ∧
    ((m : ℝ) / (2 * Real.pi * r) < M ↔ (m : ℝ) < 2 * Real.pi * r * M) ∧
    ((19 : ℕ) : ℝ) / (2 * Real.pi * (24 / 100)) < 21 := by
  have h2pir : 0 < 2 * Real.pi * r := by positivity [Real.pi_pos]
  have h2pirM : 0 < 2 * Real.pi * r * M := mul_pos h2pir hM
  refine ⟨h2pirM, ?_, ?_⟩
  · rw [div_lt_iff₀ h2pir]
    exact ⟨fun h => by linarith, fun h => by linarith⟩
  · have hden : 0 < 2 * Real.pi * (24 / 100 : ℝ) := by positivity [Real.pi_pos]
    rw [div_lt_iff₀ hden]
    nlinarith [Real.pi_gt_three]

/-- **Step 47, Theorem 8 (Periodic Self-Similar Balance Raises Critical Enstrophy Margin)**:
Under Step 46's period-averaged enstrophy balance `2 I_bar - 2 P_bar - Ω_bar / 2 = 0` (`Ω_bar, P_bar > 0`),
maintaining `I_bar / P_bar = 1 + Ω_bar / (4 P_bar) > 1` strictly lifts the required enstrophy
threshold from `criticalEnstrophy Ω_ref G₀` to `periodicSupercriticalEnstrophy Ω_ref G₀ Ω_bar P_bar =
criticalEnstrophy Ω_ref G₀ · (I_bar / P_bar)²`. -/
theorem step47_periodic_balance_raises_critical_enstrophy_margin
    (OmRef G0 OmBar PBar I_bar : ℝ)
    (hOmRef : 0 < OmRef) (hG0 : 0 < G0) (hOm : 0 < OmBar) (hP : 0 < PBar)
    (hbal : 2 * I_bar - 2 * PBar - OmBar / 2 = 0) :
    I_bar / PBar = 1 + OmBar / (4 * PBar) ∧
    criticalEnstrophy OmRef G0 < periodicSupercriticalEnstrophy OmRef G0 OmBar PBar ∧
    periodicSupercriticalEnstrophy OmRef G0 OmBar PBar =
      criticalEnstrophy OmRef G0 * (I_bar / PBar) ^ 2 := by
  have hI : I_bar = PBar + OmBar / 4 := by linarith
  have hP_ne : PBar ≠ 0 := ne_of_gt hP
  have hratio : I_bar / PBar = 1 + OmBar / (4 * PBar) := by
    rw [hI]
    field_simp
  have hcrit_pos : 0 < criticalEnstrophy OmRef G0 := div_pos hOmRef (sq_pos_of_pos hG0)
  have hmargin : 1 < (1 + OmBar / (4 * PBar)) ^ 2 := by
    have hpos : 0 < OmBar / (4 * PBar) := by positivity
    nlinarith
  have heq :
      periodicSupercriticalEnstrophy OmRef G0 OmBar PBar =
        criticalEnstrophy OmRef G0 * (I_bar / PBar) ^ 2 := by
    rw [hratio]
    simp only [periodicSupercriticalEnstrophy, criticalEnstrophy]
    ring
  have hlt : criticalEnstrophy OmRef G0 < periodicSupercriticalEnstrophy OmRef G0 OmBar PBar := by
    have heq2 :
        periodicSupercriticalEnstrophy OmRef G0 OmBar PBar =
          criticalEnstrophy OmRef G0 * (1 + OmBar / (4 * PBar)) ^ 2 := by
      rw [heq, hratio]
    rw [heq2]
    exact lt_mul_of_one_lt_right hcrit_pos hmargin
  exact ⟨hratio, hlt, heq⟩

/-! ### Section 3: Unified Funnel Synthesis & Experiment #18 Certificate (Theorems 9–10) -/

/-- **Step 47, Theorem 9 (Unified Steps 42–47 Funnel & Quartic Palinstrophy Synthesis)**:
Any periodic `O(d)`-equivariant blowup candidate threading Steps 42–46's WQO recurrence,
zero Procrustes holonomy, constant `Re_Γ`, `-1_SHEET` origin, and cubic sheet tax must
simultaneously obey Step 47's quartic `(ν / α_eff)² (m / r)⁴` critical enstrophy wall and
strictly raised `periodicSupercriticalEnstrophy` margin. -/
theorem step47_complete_funnel_and_palinstrophy_threshold_synthesis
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
    (hbal : 2 * I_bar - 2 * P_bar - Om_bar / 2 = 0)
    (k0sq r : ℝ) (m : ℕ) (Om_inst P_inst I_inst αEff : ℝ)
    (hk0 : 0 ≤ k0sq) (hr : 0 < r) (hk_pos : 0 < azimuthalEffWavenumberSq k0sq r m)
    (hOm_inst : 0 < Om_inst) (hP_inst : 0 < P_inst) (hI_inst : 0 < I_inst) (hα : 0 < αEff)
    (hPal : azimuthalEffWavenumberSq k0sq r m * Om_inst ≤ P_inst)
    (hStr : I_inst ≤ αEff * Om_inst * Real.sqrt Om_inst) :
    (¬ IsAntiRecurring minor G ∧
      ∃ g : ℕ → ℕ,
        (∀ m1 n1 : ℕ, m1 ≤ n1 → minor (G (g m1)) (G (g n1))) ∧
        (∀ n : ℕ, reFloor ≤ circulationReynolds (effectiveCirculation (E (g n)) (L (g n))) nu)) ∧
    (frobNormSq ((R.transpose * R.transpose) * R * R - 1) = 0 ∧
      lodeParam (originSheetStrain c) = -1) ∧
    (1 < I_bar / P_bar ∧
      ∀ Vp Sp Lp Vs Ss Ls : ℝ,
        0 < Vp → 0 < Vs → 0 ≤ Sp → 0 ≤ Lp → 0 ≤ Ss → 0 ≤ Ls →
        I_bar = twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls →
        Vs * Lp ^ 2 * (Vp * Sp ^ 2) ^ 3 ≤ Vp * Ls ^ 2 * (Vs * Ss ^ 2) ^ 3) ∧
    ((nu / αEff) ^ 2 * ((m : ℝ) / r) ^ 4 ≤
      criticalEnstrophy Om_inst (cyberneticFeedbackRatio I_inst nu P_inst) ∧
      criticalEnstrophy Om_inst (cyberneticFeedbackRatio I_inst nu P_inst) <
        periodicSupercriticalEnstrophy Om_inst (cyberneticFeedbackRatio I_inst nu P_inst)
          Om_bar P_bar) := by
  have h46 := step46_complete_funnel_vs_periodic_blowup_compatibility_theorem
    minor hwqo G L E nu reFloor hnu hfloor hL_pos hE_pos hpersist f hf
    P R W hR hper T t0 E0 L0 Om0 c Om_bar P_bar I_bar
    hP ht hE0 hL0 hOm0 hc hOm_bar hP_bar hbal
  have hwall := step47_azimuthal_palinstrophy_quartic_critical_enstrophy_wall
    k0sq r m Om_inst P_inst I_inst nu αEff hk0 hr hk_pos hOm_inst hP_inst hI_inst hnu hα
    hPal hStr
  have hG0_pos : 0 < cyberneticFeedbackRatio I_inst nu P_inst :=
    div_pos hI_inst (mul_pos hnu hP_inst)
  have hmargin := step47_periodic_balance_raises_critical_enstrophy_margin
    Om_inst (cyberneticFeedbackRatio I_inst nu P_inst) Om_bar P_bar I_bar
    hOm_inst hG0_pos hOm_bar hP_bar hbal
  exact ⟨h46.1, ⟨h46.2.1.1, h46.2.2.2.1.1⟩, h46.2.2.2.2, ⟨hwall.2.2.2, hmargin.2.1⟩⟩

/-- **Step 47, Theorem 10 (Explicit Experiment #18 `m = 19` Threshold Certificate)**:
Verifies exact numerical witnesses from Experiment #18:
- `19² = 361` and `19⁴ = 130321` (quartic palinstrophy barrier);
- `10⁵ < criticalEnstrophy 350 (58 / 1000)` (`C_W ~ 10⁵` regime);
- `+33%` log-spiral lift drops threshold factor `1 / 1.33² < 0.6` (`< 60000`);
- `19 / (2 π · 0.24) < 21` (`Grid3D(64)` `2/3`-dealiased Nyquist resolvability);
- exact `1/2` and `4` viscosity-sweep crossing brackets. -/
theorem step47_explicit_experiment18_m19_threshold_certificate :
    ((19 : ℕ) ^ 2 = 361 ∧ (19 : ℕ) ^ 4 = 130321) ∧
    (100000 : ℝ) < criticalEnstrophy 350 (58 / 1000) ∧
    1 / (1 + 33 / 100 : ℝ) ^ 2 < 6 / 10 ∧
    criticalEnstrophy 350 (58 / 1000) / (1 + 33 / 100) ^ 2 < 60000 ∧
    ((19 : ℕ) : ℝ) / (2 * Real.pi * (24 / 100)) < 21 ∧
    (cyberneticFeedbackRatio 440 (2 * criticalViscosity 440 3700000) 3700000 = 1 / 2 ∧
      cyberneticFeedbackRatio 440 (criticalViscosity 440 3700000 / 4) 3700000 = 4) := by
  have hgal := step47_galerkin_azimuthal_arm_resolvability_bound 19 (24 / 100) 21
    (by norm_num) (by norm_num)
  have hbrk := step47_viscosity_bracket_supercritical_crossing 440 3700000
    (by norm_num) (by norm_num)
  refine ⟨by norm_num, ?_, by norm_num, ?_, hgal.2.2, ⟨hbrk.2.1, hbrk.2.2.2.1⟩⟩ <;>
    simp only [criticalEnstrophy] <;>
    norm_num

end NavierStokesContinuum
