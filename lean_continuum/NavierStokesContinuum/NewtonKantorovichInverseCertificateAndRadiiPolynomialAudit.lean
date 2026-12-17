module

public import NavierStokesContinuum.HonestyAsRelationCechCocycleAndGoombaObstruction

/-!
# Step 49 (`NavierStokesContinuum.NewtonKantorovichInverseCertificateAndRadiiPolynomialAudit`)
Egöpla Inverse Certificate Duality — Bridging Forward Radii-Polynomial / Newton–Kantorovich
Contraction & Arb Ball Enclosures with Steps 42–48 Necessary-Condition Obstruction Floors:

1. **Radii-Polynomial Discriminant, Banach Contraction & Arb Ball Soundness (Theorems 1–4)**:
   - `step49_radii_polynomial_contraction_discriminant_law`
     (`∃ r > 0, Z₂ r² - (1 - Z₀ - Z₁) r + Y₀ < 0 ↔ 1 - Z₀ - Z₁ > 0 ∧ 4 Z₂ Y₀ < (1 - Z₀ - Z₁)²`);
   - `step49_radii_polynomial_banach_contraction_bound`
     (`Z₀ + Z₁ + 2 Z₂ r < 1` and `Y₀ / (1 - Z₀ - Z₁) < r`);
   - `step49_inverse_defect_floor_defeats_radii_polynomial`
     (`(1 - Z₀ - Z₁)² ≤ 4 Z₂ Y₀` proves `0 ≤ radiiPoly` for every `r` — zero contraction possible);
   - `step49_arb_ball_enclosure_soundness_and_refutation`
     (valid interval arithmetic `RealBall` gives both forward contraction soundness and inverse refutation).
2. **Four Egöpla Inverse Obstruction Defect Floors (Theorems 5–8)**:
   - `step49_periodic_balance_deficit_forces_defect_floor`
     (Step 46 periodic balance deficit `|I_bar - (P_bar + Ω_bar/4)| ≥ ε` implies `Y₀ ≥ 2 C ε` and defeats `radiiPoly`);
   - `step49_quartic_palinstrophy_deficit_forces_subcritical_decay`
     (Step 47 sub-quartic enstrophy `Ω ≤ θ (ν/α)² (m/r)⁴` with `θ < 1` forces `G_global ≤ √θ < 1` and `dΩ/dt < 0`);
   - `step49_cubic_sheet_tax_violation_forces_negative_betchov`
     (Step 45 cubic sheet-tax violation forces `twoRegionBetchovTotal < 0`, incompatible with periodic blowup);
   - `step49_holonomy_defect_defeats_periodic_orbit_closure`
     (Step 48 triangle holonomy `H ≠ I` forbids any global speaker and defeats `radiiPoly` above its defect floor).
3. **Unified Forward/Inverse Duality & Witness Certificate (Theorems 9–10)**:
   - `step49_complete_egoepla_inverse_vs_forward_certificate_duality`;
   - `step49_explicit_arb_radii_polynomial_audit_certificate`.

`probabilistic_structural` (constructive proofs, standard Lean classical axioms
`[propext, Classical.choice, Quot.sound]` only; `0` `sorryAx`, `0` custom axioms).
-/

@[expose] public section

noncomputable section

namespace NavierStokesContinuum

/-! ### Public Definitions (6) -/

/-- Closed verified real interval enclosure `[lo, hi]` modeling an Arb/FLINT ball. -/
structure RealBall where
  lo : ℝ
  hi : ℝ
  valid : lo ≤ hi

/-- Membership of an exact real quantity `x` inside an interval enclosure `B`. -/
def memBall (x : ℝ) (B : RealBall) : Prop :=
  B.lo ≤ x ∧ x ≤ B.hi

/-- Interval addition preserving sound containment. -/
def ballAdd (A B : RealBall) : RealBall :=
  ⟨A.lo + B.lo, A.hi + B.hi, add_le_add A.valid B.valid⟩

/-- Nonnegative scalar multiplication on an interval enclosure. -/
def ballScaleNonneg (c : ℝ) (hc : 0 ≤ c) (B : RealBall) : RealBall :=
  ⟨c * B.lo, c * B.hi, mul_le_mul_of_nonneg_left B.valid hc⟩

/-- Quadratic Newton–Kantorovich radii polynomial `p(r) = Z₂ r² - (1 - Z₀ - Z₁) r + Y₀`. -/
def radiiPoly (Y0 Z0 Z1 Z2 r : ℝ) : ℝ :=
  Z2 * r ^ 2 - (1 - Z0 - Z1) * r + Y0

/-- Derivative contraction factor `κ(r) = Z₀ + Z₁ + 2 Z₂ r` on the radius-`r` ball. -/
def contractionFactor (Z0 Z1 Z2 r : ℝ) : ℝ :=
  Z0 + Z1 + 2 * Z2 * r

/-! ### Private Algebraic Helper -/

private lemma radiiPoly_complete_square (Y0 Z0 Z1 Z2 r : ℝ) :
    4 * Z2 * radiiPoly Y0 Z0 Z1 Z2 r =
      (2 * Z2 * r - (1 - Z0 - Z1)) ^ 2 + (4 * Z2 * Y0 - (1 - Z0 - Z1) ^ 2) := by
  unfold radiiPoly
  ring

/-! ### Section 1: Radii-Polynomial Discriminant, Banach Bound & Arb Soundness (Theorems 1–4) -/

/-- **Step 49, Theorem 1 (Radii-Polynomial Contraction Discriminant Law)**:
For `0 ≤ Y₀` and `0 < Z₂`, the radii polynomial `p(r) = Z₂ r² - m r + Y₀` (`m := 1 - Z₀ - Z₁`)
attains a strict negative contraction witness `p(r) < 0` on `r > 0` iff `0 < m ∧ 4 Z₂ Y₀ < m²`,
and the quadratic midpoint `r* = m / (2 Z₂)` realizes the minimum `Y₀ - m² / (4 Z₂) < 0`. -/
theorem step49_radii_polynomial_contraction_discriminant_law
    (Y0 Z0 Z1 Z2 : ℝ) (hY : 0 ≤ Y0) (hZ2 : 0 < Z2) :
    let m := 1 - Z0 - Z1
    ((∃ r : ℝ, 0 < r ∧ radiiPoly Y0 Z0 Z1 Z2 r < 0) ↔ (0 < m ∧ 4 * Z2 * Y0 < m ^ 2)) ∧
    ((0 < m ∧ 4 * Z2 * Y0 < m ^ 2) →
      0 < m / (2 * Z2) ∧
      radiiPoly Y0 Z0 Z1 Z2 (m / (2 * Z2)) = Y0 - m ^ 2 / (4 * Z2) ∧
      radiiPoly Y0 Z0 Z1 Z2 (m / (2 * Z2)) < 0) := by
  intro m
  have hmin : ∀ hm : 0 < m, ∀ hdisc : 4 * Z2 * Y0 < m ^ 2,
      0 < m / (2 * Z2) ∧
      radiiPoly Y0 Z0 Z1 Z2 (m / (2 * Z2)) = Y0 - m ^ 2 / (4 * Z2) ∧
      radiiPoly Y0 Z0 Z1 Z2 (m / (2 * Z2)) < 0 := by
    intro hm hdisc
    have hr_pos : 0 < m / (2 * Z2) := div_pos hm (by linarith)
    have hZ2_ne : Z2 ≠ 0 := ne_of_gt hZ2
    have hval : radiiPoly Y0 Z0 Z1 Z2 (m / (2 * Z2)) = Y0 - m ^ 2 / (4 * Z2) := by
      simp only [radiiPoly, m]
      field_simp
      ring
    have h4Z2_pos : 0 < 4 * Z2 := by linarith
    have hneg_num : Y0 - m ^ 2 / (4 * Z2) < 0 := by
      rw [sub_lt_zero, lt_div_iff₀ h4Z2_pos]
      linarith
    exact ⟨hr_pos, hval, hval.symm ▸ hneg_num⟩
  refine ⟨?_, fun ⟨hm, hdisc⟩ => hmin hm hdisc⟩
  constructor
  · rintro ⟨r, hr, hp⟩
    have hsq := radiiPoly_complete_square Y0 Z0 Z1 Z2 r
    have h4Z2_pos : 0 < 4 * Z2 := by linarith
    have hlt0 : 4 * Z2 * radiiPoly Y0 Z0 Z1 Z2 r < 0 := mul_neg_of_pos_of_neg h4Z2_pos hp
    have hdisc : 4 * Z2 * Y0 < m ^ 2 := by
      have hsq_nn : 0 ≤ (2 * Z2 * r - m) ^ 2 := sq_nonneg _
      have hm_eq : m = 1 - Z0 - Z1 := rfl
      linarith
    have hm_pos : 0 < m := by
      have hp_unfold : Z2 * r ^ 2 - m * r + Y0 < 0 := hp
      have hzr_pos : 0 < Z2 * r ^ 2 := mul_pos hZ2 (sq_pos_of_pos hr)
      have hmr_pos : 0 < m * r := by linarith
      nlinarith
    exact ⟨hm_pos, hdisc⟩
  · rintro ⟨hm, hdisc⟩
    obtain ⟨hr_pos, _, hp_neg⟩ := hmin hm hdisc
    exact ⟨m / (2 * Z2), hr_pos, hp_neg⟩

/-- **Step 49, Theorem 2 (Radii-Polynomial Banach Contraction Bound)**:
On the left branch `2 Z₂ r < 1 - Z₀ - Z₁` where `radiiPoly Y₀ Z₀ Z₁ Z₂ r < 0` (`r > 0`),
the derivative contraction factor lies in `[0, 1)`, the Newton–Kantorovich step strictly shrinks
below `r`, and `Y₀ / (1 - Z₀ - Z₁) < r`. -/
theorem step49_radii_polynomial_banach_contraction_bound
    (Y0 Z0 Z1 Z2 r : ℝ)
    (hY : 0 ≤ Y0) (hZ0 : 0 ≤ Z0) (hZ1 : 0 ≤ Z1) (hZ2 : 0 < Z2) (hr : 0 < r)
    (hp : radiiPoly Y0 Z0 Z1 Z2 r < 0)
    (hleft : 2 * Z2 * r < 1 - Z0 - Z1) :
    (0 ≤ contractionFactor Z0 Z1 Z2 r ∧ contractionFactor Z0 Z1 Z2 r < 1) ∧
    Y0 + (Z0 + Z1) * r + Z2 * r ^ 2 < r ∧
    (0 ≤ Y0 / (1 - Z0 - Z1) ∧ Y0 / (1 - Z0 - Z1) < r) := by
  have hkap_nn : 0 ≤ contractionFactor Z0 Z1 Z2 r := by
    unfold contractionFactor
    nlinarith
  have hkap_lt : contractionFactor Z0 Z1 Z2 r < 1 := by
    unfold contractionFactor
    linarith
  have hself : Y0 + (Z0 + Z1) * r + Z2 * r ^ 2 < r := by
    have hp' : Z2 * r ^ 2 - (1 - Z0 - Z1) * r + Y0 < 0 := hp
    linarith
  have hm_pos : 0 < 1 - Z0 - Z1 := by nlinarith
  have hzr_pos : 0 < Z2 * r ^ 2 := mul_pos hZ2 (sq_pos_of_pos hr)
  have hy_lt : Y0 < (1 - Z0 - Z1) * r := by
    have hp' : Z2 * r ^ 2 - (1 - Z0 - Z1) * r + Y0 < 0 := hp
    linarith
  have hdiv_nn : 0 ≤ Y0 / (1 - Z0 - Z1) := div_nonneg hY (le_of_lt hm_pos)
  have hdiv : Y0 / (1 - Z0 - Z1) < r := (div_lt_iff₀ hm_pos).mpr (by linarith [hy_lt])
  exact ⟨⟨hkap_nn, hkap_lt⟩, hself, ⟨hdiv_nn, hdiv⟩⟩

/-- **Step 49, Theorem 3 (Inverse Defect Floor Defeats Radii Polynomial)**:
Whenever `(1 - Z₀ - Z₁)² ≤ 4 Z₂ Y₀` (`Z₂ > 0`), `radiiPoly Y₀ Z₀ Z₁ Z₂ r ≥ 0` holds globally
for every `r : ℝ`; moreover, either `1 - Z₀ - Z₁ ≤ 0 ∧ 0 ≤ Y₀` (on `r > 0`) or strict inequality
`(1 - Z₀ - Z₁)² < 4 Z₂ Y₀` makes `radiiPoly > 0` everywhere, blocking Newton–Kantorovich closure. -/
theorem step49_inverse_defect_floor_defeats_radii_polynomial
    (Y0 Z0 Z1 Z2 : ℝ) (hZ2 : 0 < Z2) :
    ((1 - Z0 - Z1) ^ 2 ≤ 4 * Z2 * Y0 → ∀ r : ℝ, 0 ≤ radiiPoly Y0 Z0 Z1 Z2 r) ∧
    (1 - Z0 - Z1 ≤ 0 → 0 ≤ Y0 → ∀ r : ℝ, 0 < r → 0 < radiiPoly Y0 Z0 Z1 Z2 r) ∧
    ((1 - Z0 - Z1) ^ 2 < 4 * Z2 * Y0 → ∀ r : ℝ, 0 < radiiPoly Y0 Z0 Z1 Z2 r) := by
  have h4Z2_pos : 0 < 4 * Z2 := by linarith
  refine ⟨?_, ?_, ?_⟩
  · intro hfloor r
    have hmul : 0 ≤ 4 * Z2 * radiiPoly Y0 Z0 Z1 Z2 r := by
      rw [radiiPoly_complete_square]
      have hsq_nn : 0 ≤ (2 * Z2 * r - (1 - Z0 - Z1)) ^ 2 := sq_nonneg _
      linarith
    exact (mul_nonneg_iff_of_pos_left h4Z2_pos).mp hmul
  · intro hm_le hY r hr
    unfold radiiPoly
    have hzr_pos : 0 < Z2 * r ^ 2 := mul_pos hZ2 (sq_pos_of_pos hr)
    have hlin_nn : 0 ≤ -(1 - Z0 - Z1) * r := mul_nonneg (by linarith) (le_of_lt hr)
    linarith
  · intro hstrict r
    have hmul : 0 < 4 * Z2 * radiiPoly Y0 Z0 Z1 Z2 r := by
      rw [radiiPoly_complete_square]
      have hsq_nn : 0 ≤ (2 * Z2 * r - (1 - Z0 - Z1)) ^ 2 := sq_nonneg _
      linarith
    exact (mul_pos_iff_of_pos_left h4Z2_pos).mp hmul

/-- **Step 49, Theorem 4 (Arb Ball-Arithmetic Soundness & Refutation Bridge)**:
Sound `RealBall` arithmetic preserves containment under addition and nonnegative scaling, certifies
strict signs from endpoint bounds, and transfers both forward contraction (`radiiPoly < 0`) and
inverse refutation (`0 ≤ radiiPoly`) from outer/inner enclosure endpoints to exact reals. -/
theorem step49_arb_ball_enclosure_soundness_and_refutation
    (x y c : ℝ) (hc : 0 ≤ c) (A B : RealBall) (hx : memBall x A) (hy : memBall y B) :
    (memBall (x + y) (ballAdd A B) ∧ memBall (c * x) (ballScaleNonneg c hc A)) ∧
    ((B.hi < 0 → y < 0) ∧ (0 ≤ B.lo → 0 ≤ y) ∧ (0 < B.lo → 0 < y)) ∧
    (∀ Y0 Z0 Z1 Z2 r : ℝ, 0 < r → ∀ BY BZ0 BZ1 BZ2 : RealBall,
      memBall Y0 BY → memBall Z0 BZ0 → memBall Z1 BZ1 → memBall Z2 BZ2 →
      (BZ2.hi * r ^ 2 - (1 - BZ0.hi - BZ1.hi) * r + BY.hi < 0 → radiiPoly Y0 Z0 Z1 Z2 r < 0) ∧
      (0 ≤ BZ2.lo * r ^ 2 - (1 - BZ0.lo - BZ1.lo) * r + BY.lo → 0 ≤ radiiPoly Y0 Z0 Z1 Z2 r)) := by
  refine ⟨⟨⟨add_le_add hx.1 hy.1, add_le_add hx.2 hy.2⟩,
      ⟨mul_le_mul_of_nonneg_left hx.1 hc, mul_le_mul_of_nonneg_left hx.2 hc⟩⟩,
    ⟨fun h => lt_of_le_of_lt hy.2 h, fun h => le_trans h hy.1, fun h => lt_of_lt_of_le h hy.1⟩, ?_⟩
  intro Y0 Z0 Z1 Z2 r hr BY BZ0 BZ1 BZ2 hBY hBZ0 hBZ1 hBZ2
  have hZ2_hi : Z2 * r ^ 2 ≤ BZ2.hi * r ^ 2 := mul_le_mul_of_nonneg_right hBZ2.2 (sq_nonneg r)
  have hZ2_lo : BZ2.lo * r ^ 2 ≤ Z2 * r ^ 2 := mul_le_mul_of_nonneg_right hBZ2.1 (sq_nonneg r)
  have hZ0_hi : Z0 * r ≤ BZ0.hi * r := mul_le_mul_of_nonneg_right hBZ0.2 (le_of_lt hr)
  have hZ0_lo : BZ0.lo * r ≤ Z0 * r := mul_le_mul_of_nonneg_right hBZ0.1 (le_of_lt hr)
  have hZ1_hi : Z1 * r ≤ BZ1.hi * r := mul_le_mul_of_nonneg_right hBZ1.2 (le_of_lt hr)
  have hZ1_lo : BZ1.lo * r ≤ Z1 * r := mul_le_mul_of_nonneg_right hBZ1.1 (le_of_lt hr)
  constructor
  · intro hup
    have hpoly_le : radiiPoly Y0 Z0 Z1 Z2 r ≤ BZ2.hi * r ^ 2 - (1 - BZ0.hi - BZ1.hi) * r + BY.hi := by
      unfold radiiPoly
      linarith [hBY.2]
    exact lt_of_le_of_lt hpoly_le hup
  · intro hlo
    have hpoly_ge : BZ2.lo * r ^ 2 - (1 - BZ0.lo - BZ1.lo) * r + BY.lo ≤ radiiPoly Y0 Z0 Z1 Z2 r := by
      unfold radiiPoly
      linarith [hBY.1]
    exact le_trans hlo hpoly_ge

/-! ### Section 2: Four Egöpla Inverse Obstruction Defect Floors (Theorems 5–8) -/

/-- **Step 49, Theorem 5 (Periodic Enstrophy Balance Deficit Defeats Radii Polynomial)**:
Under Step 46's period-averaged enstrophy identity, any shortfall `ε > 0` separating `I_bar` from
`P_bar + Ω_bar / 4` forces `2 ε ≤ |2 I_bar - 2 P_bar - Ω_bar / 2|`, lifts residual `Y₀ ≥ 2 C_inv ε`,
and defeats every radii-polynomial contraction whenever `(1 - Z₀ - Z₁)² ≤ 8 Z₂ C_inv ε`. -/
theorem step49_periodic_balance_deficit_forces_defect_floor
    (I_bar P_bar Om_bar eps C_inv Y0 Z0 Z1 Z2 : ℝ)
    (heps : 0 < eps) (hC : 0 < C_inv) (hZ2 : 0 < Z2)
    (hshort : I_bar + eps ≤ P_bar + Om_bar / 4 ∨ P_bar + Om_bar / 4 + eps ≤ I_bar)
    (hY_lb : C_inv * |2 * I_bar - 2 * P_bar - Om_bar / 2| ≤ Y0)
    (hfloor : (1 - Z0 - Z1) ^ 2 ≤ 8 * Z2 * C_inv * eps) :
    2 * eps ≤ |2 * I_bar - 2 * P_bar - Om_bar / 2| ∧
    2 * C_inv * eps ≤ Y0 ∧
    0 < Y0 ∧
    (∀ r : ℝ, 0 ≤ radiiPoly Y0 Z0 Z1 Z2 r) := by
  have habs : 2 * eps ≤ |2 * I_bar - 2 * P_bar - Om_bar / 2| := by
    rcases hshort with h1 | h2
    · exact le_trans (by linarith) (neg_le_abs _)
    · exact le_trans (by linarith) (le_abs_self _)
  have hC_nn : 0 ≤ C_inv := le_of_lt hC
  have hY2 : 2 * C_inv * eps ≤ Y0 := by
    have hmul : C_inv * (2 * eps) ≤ C_inv * |2 * I_bar - 2 * P_bar - Om_bar / 2| :=
      mul_le_mul_of_nonneg_left habs hC_nn
    have heq : 2 * C_inv * eps = C_inv * (2 * eps) := by ring
    linarith
  have hdisc : (1 - Z0 - Z1) ^ 2 ≤ 4 * Z2 * Y0 := by
    have heq : 8 * Z2 * C_inv * eps = 4 * Z2 * (2 * C_inv * eps) := by ring
    nlinarith [hZ2, heps]
  have hY_pos : 0 < Y0 := lt_of_lt_of_le (by positivity) hY2
  exact ⟨habs, hY2, hY_pos,
    (step49_inverse_defect_floor_defeats_radii_polynomial Y0 Z0 Z1 Z2 hZ2).1 hdisc⟩

/-- **Step 49, Theorem 6 (Sub-Quartic Enstrophy Deficit Forces `G_global ≤ √θ < 1` & Viscous Decay)**:
If an `m`-harmonic candidate at radius `r_ring` falls below fraction `θ ∈ (0, 1)` of Step 47's
quartic palinstrophy wall `Ω ≤ θ (ν / α_eff)² (m / r_ring)⁴`, then `G_global ≤ √θ < 1` and
enstrophy strictly decays: `dΩ/dt ≤ -2 ν P (1 - √θ) < 0`. -/
theorem step49_quartic_palinstrophy_deficit_forces_subcritical_decay
    (k0sq r_ring : ℝ) (m : ℕ) (Om P I nu αEff θ : ℝ)
    (hk0 : 0 ≤ k0sq) (hr : 0 < r_ring) (hk_pos : 0 < azimuthalEffWavenumberSq k0sq r_ring m)
    (hOm : 0 < Om) (hP : 0 < P) (hI : 0 < I) (hnu : 0 < nu) (hα : 0 < αEff)
    (hPal : azimuthalEffWavenumberSq k0sq r_ring m * Om ≤ P)
    (hStr : I ≤ αEff * Om * Real.sqrt Om)
    (hθ_pos : 0 < θ) (hθ_lt : θ < 1)
    (hsub : Om ≤ θ * ((nu / αEff) ^ 2 * ((m : ℝ) / r_ring) ^ 4)) :
    cyberneticFeedbackRatio I nu P ≤ Real.sqrt θ ∧
    cyberneticFeedbackRatio I nu P < 1 ∧
    enstrophyGrowthRate I nu P ≤ -2 * nu * P * (1 - Real.sqrt θ) ∧
    enstrophyGrowthRate I nu P < 0 := by
  set G0 := cyberneticFeedbackRatio I nu P
  have hG0_pos : 0 < G0 := div_pos hI (mul_pos hnu hP)
  have hwall := (step47_azimuthal_palinstrophy_quartic_critical_enstrophy_wall
    k0sq r_ring m Om P I nu αEff hk0 hr hk_pos hOm hP hI hnu hα hPal hStr).2.2.2
  have hmul_wall : θ * ((nu / αEff) ^ 2 * ((m : ℝ) / r_ring) ^ 4) ≤ θ * criticalEnstrophy Om G0 :=
    mul_le_mul_of_nonneg_left hwall (le_of_lt hθ_pos)
  have hOm_le_crit : Om ≤ θ * (Om / G0 ^ 2) := by
    exact le_trans hsub hmul_wall
  have hG0sq_pos : 0 < G0 ^ 2 := sq_pos_of_pos hG0_pos
  have hOm_mul : Om * G0 ^ 2 ≤ θ * Om := by
    have hmul := mul_le_mul_of_nonneg_right hOm_le_crit (le_of_lt hG0sq_pos)
    have hrhs : θ * (Om / G0 ^ 2) * G0 ^ 2 = θ * Om := by
      have hG0_ne : G0 ≠ 0 := ne_of_gt hG0_pos
      field_simp
    linarith
  have hG0sq_le : G0 ^ 2 ≤ θ := by
    have h1 : Om * G0 ^ 2 ≤ Om * θ := by linarith
    exact (mul_le_mul_iff_right₀ hOm).mp h1
  have hG0_le_sqrt : G0 ≤ Real.sqrt θ := by
    have hs := Real.sqrt_le_sqrt hG0sq_le
    rwa [Real.sqrt_sq (le_of_lt hG0_pos)] at hs
  have hsqrt_lt : Real.sqrt θ < 1 := by
    have hlt := (Real.sqrt_lt' (by norm_num : (0 : ℝ) < 1)).mpr (by linarith : θ < 1 ^ 2)
    simpa using hlt
  have hG0_lt : G0 < 1 := lt_of_le_of_lt hG0_le_sqrt hsqrt_lt
  have h6 := step47_enstrophy_growth_sign_and_subcritical_decay I nu P hnu hP
  have h2np_pos : 0 < 2 * nu * P := by positivity
  have hgrowth_le : enstrophyGrowthRate I nu P ≤ -2 * nu * P * (1 - Real.sqrt θ) := by
    rw [h6.2.2]
    have hmul : 2 * nu * P * (G0 - 1) ≤ 2 * nu * P * (Real.sqrt θ - 1) :=
      mul_le_mul_of_nonneg_left (by linarith [hG0_le_sqrt]) (le_of_lt h2np_pos)
    linarith
  have hgrowth_neg : enstrophyGrowthRate I nu P < 0 := by
    rw [h6.2.2]
    exact mul_neg_of_pos_of_neg h2np_pos (by linarith [hG0_lt])
  exact ⟨hG0_le_sqrt, hG0_lt, hgrowth_le, hgrowth_neg⟩

/-- **Step 49, Theorem 7 (Cubic Sheet-Tax Violation Forces Negative Total Betchov Production)**:
Any candidate whose sheet dissipation fails Step 45's cubic pinch-to-sheet tax
`V_p L_s² (V_s S_s²)³ < V_s L_p² (V_p S_p²)³` forces `twoRegionBetchovTotal < 0`, violating periodic
self-similar positivity `I_bar = P_bar + Ω_bar / 4 > 0`. -/
theorem step49_cubic_sheet_tax_violation_forces_negative_betchov
    (Vp Sp Lp Vs Ss Ls : ℝ)
    (hVp : 0 < Vp) (hVs : 0 < Vs) (hSp : 0 ≤ Sp) (hLp : 0 ≤ Lp) (hSs : 0 ≤ Ss) (hLs : 0 ≤ Ls)
    (hviol : Vp * Ls ^ 2 * (Vs * Ss ^ 2) ^ 3 < Vs * Lp ^ 2 * (Vp * Sp ^ 2) ^ 3) :
    twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls < 0 ∧
    ¬ (0 ≤ twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls) := by
  have hneg : ¬ (0 ≤ twoRegionBetchovTotal Vp Sp Lp Vs Ss Ls) := by
    intro hnn
    have htax := (step45_pinch_to_sheet_dissipation_tax_cubic_law
      Vp Sp Lp Vs Ss Ls hVp hVs hSp hLp hSs hLs hnn).1
    exact (not_le_of_gt hviol) htax
  exact ⟨lt_of_not_ge hneg, hneg⟩

/-- **Step 49, Theorem 8 (Non-Zero `SO(d)` Triangle Holonomy Defeats Periodic Closure & `radiiPoly`)**:
Any transition frame with nontrivial holonomy `triangleHolonomy T i j k ≠ 1` rules out every
global speaker trivialization and forces a positive Frobenius defect floor that defeats
`radiiPoly` whenever `(1 - Z₀ - Z₁)² ≤ 4 Z₂ c_hol ‖H_{ijk} - I‖_F²`. -/
theorem step49_holonomy_defect_defeats_periodic_orbit_closure
    {ι : Type*} {d : ℕ} (T : ι → ι → Matrix (Fin d) (Fin d) ℝ)
    (hT : IsSymmetricOrthogonalFrame T) (i j k : ι)
    (hne : triangleHolonomy T i j k ≠ 1)
    (c_hol Y0 Z0 Z1 Z2 : ℝ) (hc : 0 < c_hol) (hZ2 : 0 < Z2)
    (hY_lb : c_hol * frobNormSq (triangleHolonomy T i j k - 1) ≤ Y0)
    (hfloor : (1 - Z0 - Z1) ^ 2 ≤ 4 * Z2 * c_hol * frobNormSq (triangleHolonomy T i j k - 1)) :
    0 < frobNormSq (triangleHolonomy T i j k - 1) ∧
    0 < Y0 ∧
    (¬ ∃ g : ι → Matrix (Fin d) (Fin d) ℝ, IsGlobalSpeakerTrivialization T g) ∧
    (∀ r : ℝ, 0 ≤ radiiPoly Y0 Z0 Z1 Z2 r) := by
  have hobst := step48_goomba_fallacy_fallacy_holonomy_obstruction T hT i j k hne
  have hfrob : 0 < frobNormSq (triangleHolonomy T i j k - 1) := hobst.1
  have hY_pos : 0 < Y0 := lt_of_lt_of_le (mul_pos hc hfrob) hY_lb
  have hdisc : (1 - Z0 - Z1) ^ 2 ≤ 4 * Z2 * Y0 := by
    have h4Z2 : 0 ≤ 4 * Z2 := by linarith
    have hmul : 4 * Z2 * (c_hol * frobNormSq (triangleHolonomy T i j k - 1)) ≤ 4 * Z2 * Y0 :=
      mul_le_mul_of_nonneg_left hY_lb h4Z2
    linarith
  exact ⟨hfrob, hY_pos, hobst.2.2.1,
    (step49_inverse_defect_floor_defeats_radii_polynomial Y0 Z0 Z1 Z2 hZ2).1 hdisc⟩

/-! ### Section 3: Unified Forward/Inverse Duality & Witness Certificate (Theorems 9–10) -/

/-- **Step 49, Theorem 9 (Complete Egöpla Inverse vs. Forward Certificate Duality)**:
Unifies Step 48's full Navier–Stokes + relational honesty synthesis (`Steps 42–48`) with
Theorem 1 & Theorem 3's exact Newton–Kantorovich radii-polynomial dichotomy (`4 Z₂ Y₀ < m²`
for forward contraction existence vs. `m² ≤ 4 Z₂ Y₀` for global inverse impossibility). -/
theorem step49_complete_egoepla_inverse_vs_forward_certificate_duality
    {τ ι : Type*} (minor : τ → τ → Prop) [IsPreorder τ minor]
    (hwqo : WellQuasiOrdered minor) (G : ℕ → τ)
    (L E : ℕ → ℝ) (nu reFloor : ℝ)
    (hnu : 0 < nu) (hfloor_re : 0 < reFloor)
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
    (k0sq r_ring : ℝ) (m : ℕ) (Om_inst P_inst I_inst αEff : ℝ)
    (hk0 : 0 ≤ k0sq) (hr_ring : 0 < r_ring) (hk_pos : 0 < azimuthalEffWavenumberSq k0sq r_ring m)
    (hOm_inst : 0 < Om_inst) (hP_inst : 0 < P_inst) (hI_inst : 0 < I_inst) (hα : 0 < αEff)
    (hPal : azimuthalEffWavenumberSq k0sq r_ring m * Om_inst ≤ P_inst)
    (hStr : I_inst ≤ αEff * Om_inst * Real.sqrt Om_inst)
    (hne : Nonempty ι) (F : ι → ι → Matrix (Fin d) (Fin d) ℝ)
    (hF : IsSymmetricOrthogonalFrame F) (hcoc : IsCech1Cocycle F)
    (Y0 Z0 Z1 Z2 : ℝ) (hY : 0 ≤ Y0) (hZ2 : 0 < Z2) :
    ((nu / αEff) ^ 2 * ((m : ℝ) / r_ring) ^ 4 ≤
      criticalEnstrophy Om_inst (cyberneticFeedbackRatio I_inst nu P_inst) ∧
      criticalEnstrophy Om_inst (cyberneticFeedbackRatio I_inst nu P_inst) <
        periodicSupercriticalEnstrophy Om_inst (cyberneticFeedbackRatio I_inst nu P_inst)
          Om_bar P_bar) ∧
    (∃ g : ι → Matrix (Fin d) (Fin d) ℝ, IsGlobalSpeakerTrivialization F g) ∧
    ((∃ r : ℝ, 0 < r ∧ radiiPoly Y0 Z0 Z1 Z2 r < 0) ↔
      (0 < 1 - Z0 - Z1 ∧ 4 * Z2 * Y0 < (1 - Z0 - Z1) ^ 2)) ∧
    ((1 - Z0 - Z1) ^ 2 ≤ 4 * Z2 * Y0 → ∀ r : ℝ, 0 ≤ radiiPoly Y0 Z0 Z1 Z2 r) := by
  have h48 := step48_egoepla_navier_stokes_and_relational_honesty_synthesis
    minor hwqo G L E nu reFloor hnu hfloor_re hL_pos hE_pos hpersist f hf
    P R W hR hper T t0 E0 L0 Om0 c Om_bar P_bar I_bar
    hP ht hE0 hL0 hOm0 hc hOm_bar hP_bar hbal
    k0sq r_ring m Om_inst P_inst I_inst αEff hk0 hr_ring hk_pos
    hOm_inst hP_inst hI_inst hα hPal hStr hne F hF hcoc
  have hdisc := (step49_radii_polynomial_contraction_discriminant_law Y0 Z0 Z1 Z2 hY hZ2).1
  have hdef := (step49_inverse_defect_floor_defeats_radii_polynomial Y0 Z0 Z1 Z2 hZ2).1
  exact ⟨h48.2.1, h48.2.2.1, hdisc, hdef⟩

/-- **Step 49, Theorem 10 (Explicit Arb Radii-Polynomial Audit Certificate)**:
Verifies concrete rational witnesses for both sides of the Step 49 audit gate:
- Passing contraction: `Y₀ = 1/1000`, `Z₀ = 1/10`, `Z₁ = 1/10`, `Z₂ = 10`, `r = 1/50` yields
  `radiiPoly = -11/1000 < 0` and contraction factor `3/5 < 1`;
- Refuted Egöpla certificate: `Y₀ = 1/50` breaches the `(1 - Z₀ - Z₁)² = 16/25 < 4/5 = 4 Z₂ Y₀`
  discriminant wall and forces `0 < radiiPoly (1/50) (1/10) (1/10) 10 r` for all `r : ℝ`;
- Subcritical quartic witness: `√(1/4) = 1/2 < 1`. -/
theorem step49_explicit_arb_radii_polynomial_audit_certificate :
    (radiiPoly (1 / 1000) (1 / 10) (1 / 10) 10 (1 / 50) = -(11 / 1000) ∧
      radiiPoly (1 / 1000) (1 / 10) (1 / 10) 10 (1 / 50) < 0 ∧
      contractionFactor (1 / 10) (1 / 10) 10 (1 / 50) = 3 / 5 ∧
      contractionFactor (1 / 10) (1 / 10) 10 (1 / 50) < 1) ∧
    (∀ r : ℝ, 0 < radiiPoly (1 / 50) (1 / 10) (1 / 10) 10 r) ∧
    (Real.sqrt (1 / 4 : ℝ) = 1 / 2 ∧ Real.sqrt (1 / 4 : ℝ) < 1) := by
  have href := (step49_inverse_defect_floor_defeats_radii_polynomial
    (1 / 50) (1 / 10) (1 / 10) 10 (by norm_num)).2.2 (by norm_num)
  have hp1 : radiiPoly (1 / 1000) (1 / 10) (1 / 10) 10 (1 / 50) = -(11 / 1000) := by
    simp only [radiiPoly]
    norm_num
  have hk1 : contractionFactor (1 / 10) (1 / 10) 10 (1 / 50) = 3 / 5 := by
    simp only [contractionFactor]
    norm_num
  have hsqrt : Real.sqrt (1 / 4 : ℝ) = 1 / 2 := by
    rw [show (1 / 4 : ℝ) = (1 / 2) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  exact ⟨⟨hp1, by linarith, hk1, by linarith⟩, href, hsqrt, by linarith⟩

end NavierStokesContinuum
