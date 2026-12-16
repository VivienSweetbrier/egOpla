module

public import NavierStokesContinuum.LargeDataLocalRegularityAndBlowupCriteria
public import Mathlib.Analysis.SpecialFunctions.Pow.Continuity

/-!
# Step 33 (`NavierStokesContinuum.ScaleInvariantCriticalRegularityAndMiddleWindow`)
Scale-Invariant Critical Regularity, Unconditional Global `L^1_t L^\infty_x` & `L^{2/3}_t H^2_x`
Bounds, Middle-Window Compression, and Physical-Space Betchov Geometric Depletion on `Torus3`:

1. **Inverse-Enstrophy Budget & Scale-Invariant `E(0) Ω(0)` Global Regularity**:
   `step33_inv_enstrophy_palinstrophy_budget`,
   `step33_scale_invariant_E0_Omega0_global_regularity` (`E(0) Ω(0) < (16/27) ν⁴`),
   `step33_blowup_energy_burn_quota_and_critical_product_floor`, and
   `step33_scale_invariant_eventual_regularity_quadratic_exit` (`t₀ ≤ (27/(16 ν⁵)) E(0)²`).
2. **Unconditional Global `L^1_t A(T³) ↪ L^1_t L^\infty_x` & `L^{2/3}_t H^2_x` Bounds**:
   `step33_unconditional_large_data_global_L1_wiener_Linf_velocity` and
   `step33_unconditional_large_data_global_L23_H2_palinstrophy` (both finite-time `O(T^{1/2})`
   and genuinely `T`-independent global `[0, ∞)` bounds).
3. **`L^2_t H^1_x` Criterion, Excursion Measure, & Dual-Exit Middle-Window Collapse**:
   `step33_L2_enstrophy_regularity_criterion`,
   `step33_high_enstrophy_set_lebesgue_measure_bound` (`|{Ω ≥ Λ}| ≤ E(0)/(ν Λ)`), and
   `step33_dual_exit_compressed_middle_window`.
4. **Physical-Space Betchov Geometric Depletion `θ₀⁻⁴` Threshold Expansion**:
   `step33_betchov_geometric_depletion_global_regularity`.

`probabilistic_structural` (standard Lean classical axioms; 0 `sorryAx`, 0 custom axioms;
unconditional global regularity for arbitrary supercritical `E(0) Ω(0) ≥ (16/27) ν⁴` without
depletion remains the open Clay Millennium frontier).
-/

@[expose] public section

noncomputable section

open scoped ENNReal ComplexConjugate InnerProductSpace Topology

open MeasureTheory Filter

namespace NavierStokesContinuum

/-- Wiener algebra norm `‖u(t)‖_{A(T³)} = ∑_{k ∈ K} ‖u_k(t)‖`, dominating `sup_x ‖u(t,x)‖`. -/
def galerkinWienerNorm (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  ∑ k ∈ K, vecNorm3C (u t k)

private lemma galerkinEnergy_nonneg33 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) :
    0 ≤ galerkinEnergy K u t := by
  unfold galerkinEnergy
  positivity

private lemma galerkinEnstrophy_nonneg33 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) :
    0 ≤ galerkinEnstrophy K u t := by
  unfold galerkinEnstrophy
  exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

private lemma galerkinPalinstrophy_nonneg33 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) :
    0 ≤ galerkinPalinstrophy K u t := by
  unfold galerkinPalinstrophy
  exact Finset.sum_nonneg fun _ _ =>
    mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)

private lemma galerkinWienerNorm_nonneg33 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) :
    0 ≤ galerkinWienerNorm K u t := by
  unfold galerkinWienerNorm vecNorm3C
  exact Finset.sum_nonneg fun _ _ => Real.sqrt_nonneg _

private lemma rpow_one_third_cubed33 {x : ℝ} (hx : 0 ≤ x) : (x ^ (1 / 3 : ℝ)) ^ 3 = x := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hx]
  norm_num

private lemma continuous_galerkinMode33 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    {k : Fin 3 → ℤ} (hk : k ∈ K) (r : Fin 3) :
    Continuous (fun t => u t k r) :=
  continuous_iff_continuousAt.mpr fun t => (hsol.ode t k hk r).continuousAt

private lemma continuous_galerkinEnergy33 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (galerkinEnergy K u) := by
  unfold galerkinEnergy
  exact continuous_const.mul (continuous_finsetSum K fun k hk =>
    continuous_finsetSum Finset.univ fun r _ =>
      (continuous_galerkinMode33 K ν u hsol hk r).norm.pow 2)

private lemma continuous_galerkinEnstrophy33 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (galerkinEnstrophy K u) := by
  have hu_cont : ∀ {k : Fin 3 → ℤ}, k ∈ K → ∀ r : Fin 3, Continuous (fun t => u t k r) :=
    fun hk r => continuous_galerkinMode33 K ν u hsol hk r
  unfold galerkinEnstrophy fourierVort3 cross3C
  refine continuous_finsetSum K fun k hk => continuous_finsetSum Finset.univ fun r _ => ?_
  refine Continuous.pow (Continuous.norm (Continuous.const_mul ?_ _)) 2
  fin_cases r <;> dsimp <;>
    first
    | exact ((continuous_const.mul (hu_cont hk 2)).sub (continuous_const.mul (hu_cont hk 1)))
    | exact ((continuous_const.mul (hu_cont hk 0)).sub (continuous_const.mul (hu_cont hk 2)))
    | exact ((continuous_const.mul (hu_cont hk 1)).sub (continuous_const.mul (hu_cont hk 0)))

private lemma continuous_galerkinPalinstrophy33 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (galerkinPalinstrophy K u) := by
  unfold galerkinPalinstrophy
  exact continuous_finsetSum K fun k hk =>
    continuous_const.mul (continuous_finsetSum Finset.univ fun r _ =>
      (continuous_galerkinMode33 K ν u hsol hk r).norm.pow 2)

private lemma continuous_galerkinStretching33 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (fun s => galerkinEnstrophyStretching K u s) := by
  have hu_cont : ∀ {k : Fin 3 → ℤ}, k ∈ K → ∀ r : Fin 3, Continuous (fun t => u t k r) :=
    fun hk r => continuous_galerkinMode33 K ν u hsol hk r
  unfold galerkinEnstrophyStretching
  refine (continuous_finsetSum K fun k hk => continuous_const.mul
    (continuous_finsetSum Finset.univ fun r _ => ?_)).neg
  refine Complex.continuous_re.comp ((hu_cont hk r).star.mul ?_)
  have hadv_cont : ∀ j : Fin 3, Continuous (fun s => galerkinAdvection K (u s) (u s) k j) := by
    intro j
    unfold galerkinAdvection
    refine continuous_const.mul (continuous_finsetSum K fun p hp =>
      continuous_finsetSum K fun q hq => ?_)
    by_cases hpq : p + q = k
    · simp only [hpq, ↓reduceIte]
      exact (continuous_finsetSum Finset.univ fun i _ =>
        (hu_cont hp i).mul continuous_const).mul (hu_cont hq j)
    · simp only [hpq, ↓reduceIte]; exact continuous_const
  by_cases hk0 : k = 0
  · subst hk0; simpa [lerayProjMode] using hadv_cont r
  · simp only [lerayProjMode, hk0, ↓reduceIte]
    exact continuous_finsetSum Finset.univ fun j _ => continuous_const.mul (hadv_cont j)

private lemma continuous_galerkinWienerNorm33 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (galerkinWienerNorm K u) := by
  unfold galerkinWienerNorm vecNorm3C
  exact continuous_finsetSum K fun k hk =>
    (continuous_finsetSum Finset.univ fun r _ =>
      (continuous_galerkinMode33 K ν u hsol hk r).norm.pow 2).sqrt

private lemma galerkinEnergy_sub_eq_nu_integral_enstrophy33
    (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    (a b : ℝ) :
    ν * ∫ t in a..b, galerkinEnstrophy K u t =
      galerkinEnergy K u a - galerkinEnergy K u b := by
  have hint : IntervalIntegrable (fun t => -ν * galerkinEnstrophy K u t) volume a b :=
    (continuous_const.mul (continuous_galerkinEnstrophy33 K ν u hsol)).intervalIntegrable a b
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun t _ => step29_galerkin_ns_exact_energy_deriv K ν u hsol t) hint
  rw [intervalIntegral.integral_const_mul] at hftc
  linarith

private lemma isGalerkinNSSolution_shift33
    (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) (t₀ : ℝ) :
    IsGalerkinNSSolution K ν (fun s => u (s + t₀)) :=
  { symK := hsol.symK
    realField := fun s => hsol.realField (s + t₀)
    divFree := fun s => hsol.divFree (s + t₀)
    ode := fun s k hk r => by
      have hlin : HasDerivAt (fun x : ℝ => x + t₀) (1 : ℝ) s := (hasDerivAt_id s).add_const t₀
      have hcomp := (hsol.ode (s + t₀) k hk r).scomp s hlin
      simpa only [Function.comp_def, one_smul] using hcomp }

private lemma physVelR_norm_le_wiener33 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) (x : Torus3) :
    Real.sqrt (normSq3R (physVelR K (u t) x)) ≤ galerkinWienerNorm K u t := by
  let a : Fin 3 → ℝ := fun r => ∑ k ∈ K, ‖u t k r‖
  let S : ℝ := ∑ r : Fin 3, (a r) ^ 2
  have hS_nn : 0 ≤ S := Finset.sum_nonneg fun r _ => sq_nonneg (a r)
  have hS_le : S ≤ (galerkinWienerNorm K u t) ^ 2 := by
    by_cases hS0 : S = 0
    · rw [hS0]; exact sq_nonneg _
    · have hS_pos : 0 < S := lt_of_le_of_ne hS_nn (Ne.symm hS0)
      have hsqrt_pos : 0 < Real.sqrt S := Real.sqrt_pos.mpr hS_pos
      have hS_eq : S = ∑ k ∈ K, ∑ r : Fin 3, a r * ‖u t k r‖ := by
        calc
          S = ∑ r : Fin 3, a r * a r := by
            unfold S; refine Finset.sum_congr rfl fun r _ => sq (a r)
          _ = ∑ r : Fin 3, ∑ k ∈ K, a r * ‖u t k r‖ := by
            refine Finset.sum_congr rfl fun r _ => ?_
            dsimp only [a]; rw [Finset.mul_sum]
          _ = ∑ k ∈ K, ∑ r : Fin 3, a r * ‖u t k r‖ := Finset.sum_comm
      have hcs_k : ∀ k ∈ K, ∑ r : Fin 3, a r * ‖u t k r‖ ≤ Real.sqrt S * vecNorm3C (u t k) := by
        intro k _
        have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
          a (fun r => ‖u t k r‖)
        have hsqrt := Real.le_sqrt_of_sq_le hcs
        rwa [Real.sqrt_mul hS_nn] at hsqrt
      have hS_mul : S ≤ Real.sqrt S * galerkinWienerNorm K u t := by
        conv_lhs => rw [hS_eq]
        unfold galerkinWienerNorm
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum hcs_k
      have hsqrt_le : Real.sqrt S ≤ galerkinWienerNorm K u t := by
        have hmul : Real.sqrt S * Real.sqrt S ≤ Real.sqrt S * galerkinWienerNorm K u t := by
          rwa [Real.mul_self_sqrt hS_nn]
        exact le_of_mul_le_mul_left hmul hsqrt_pos
      calc
        S = (Real.sqrt S) ^ 2 := (Real.sq_sqrt hS_nn).symm
        _ ≤ (galerkinWienerNorm K u t) ^ 2 := pow_le_pow_left₀ hsqrt_pos.le hsqrt_le 2
  have hcomp_x : ∀ r : Fin 3, (physVelR K (u t) x r) ^ 2 ≤ (a r) ^ 2 := by
    intro r
    have hre_le : |physVelR K (u t) x r| ≤ a r := by
      unfold physVelR trigPoly a
      calc
        |(∑ k ∈ K, u t k r * fourierChar3 k x).re|
            ≤ ‖∑ k ∈ K, u t k r * fourierChar3 k x‖ := Complex.abs_re_le_norm _
        _ ≤ ∑ k ∈ K, ‖u t k r * fourierChar3 k x‖ := norm_sum_le _ _
        _ = ∑ k ∈ K, ‖u t k r‖ := by
            refine Finset.sum_congr rfl fun k _ => by
              rw [norm_mul, step27_fourierChar3_norm, mul_one]
    have hsq := pow_le_pow_left₀ (abs_nonneg _) hre_le 2
    rwa [sq_abs] at hsq
  have hnormSq_le : normSq3R (physVelR K (u t) x) ≤ (galerkinWienerNorm K u t) ^ 2 := by
    have hsum_eq : normSq3R (physVelR K (u t) x) = ∑ r : Fin 3, (physVelR K (u t) x r) ^ 2 := by
      unfold normSq3R dot3R; simp only [sq]
    rw [hsum_eq]
    exact le_trans (Finset.sum_le_sum fun r _ => hcomp_x r) hS_le
  exact le_trans (Real.sqrt_le_sqrt hnormSq_le)
    (by rw [Real.sqrt_sq (galerkinWienerNorm_nonneg33 K u t)])

/-- **Inverse-Enstrophy & Regularized Palinstrophy Budget (Uniform in `K`)**:
for any `a ≤ b` and `ε > 0`,
`(1/(ε + Ω(a)) - 1/(ε + Ω(b))) + ν ∫_a^b P(t)/(ε + Ω(t))^2 dt ≤ (27/(16 ν⁴)) (E(a) - E(b))`. -/
theorem step33_inv_enstrophy_palinstrophy_budget
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    {a b ε : ℝ} (hab : a ≤ b) (hε : 0 < ε) :
    (1 / (ε + galerkinEnstrophy K u a) - 1 / (ε + galerkinEnstrophy K u b)) +
        ν * ∫ t in a..b, galerkinPalinstrophy K u t / (ε + galerkinEnstrophy K u t) ^ 2 ≤
      (27 / (16 * ν ^ 4)) * (galerkinEnergy K u a - galerkinEnergy K u b) := by
  set Ω := galerkinEnstrophy K u
  set P := galerkinPalinstrophy K u
  set Ω' : ℝ → ℝ := fun t => -2 * ν * P t + 2 * galerkinEnstrophyStretching K u t
  let W : ℝ → ℝ := fun t => ε + Ω t
  let g : ℝ → ℝ := fun t => -(1 / W t)
  have hW_pos : ∀ t : ℝ, 0 < W t := fun t => add_pos_of_pos_of_nonneg hε (galerkinEnstrophy_nonneg33 K u t)
  have hW_ne : ∀ t : ℝ, W t ≠ 0 := fun t => (hW_pos t).ne'
  have hW_deriv : ∀ t : ℝ, HasDerivAt W (Ω' t) t := fun t =>
    (step30_galerkin_enstrophy_exact_deriv K ν u hsol t).const_add ε
  have hg_deriv : ∀ t : ℝ, HasDerivAt g (Ω' t / (W t) ^ 2) t := by
    intro t
    have hg_eq : g = -(W⁻¹) := by funext s; simp [g, one_div]
    rw [hg_eq]
    convert ((hW_deriv t).inv (hW_ne t)).neg using 1
    ring
  have hΩ_cont := continuous_galerkinEnstrophy33 K ν u hsol
  have hP_cont := continuous_galerkinPalinstrophy33 K ν u hsol
  have hS_cont := continuous_galerkinStretching33 K ν u hsol
  have hΩ'_cont : Continuous Ω' :=
    (continuous_const.mul hP_cont).add (continuous_const.mul hS_cont)
  have hW_cont : Continuous W := continuous_const.add hΩ_cont
  have hg'_cont : Continuous (fun t => Ω' t / (W t) ^ 2) :=
    hΩ'_cont.div (hW_cont.pow 2) fun t => pow_ne_zero 2 (hW_ne t)
  have hPterm_cont : Continuous (fun t => ν * (P t / (W t) ^ 2)) :=
    continuous_const.mul (hP_cont.div (hW_cont.pow 2) fun t => pow_ne_zero 2 (hW_ne t))
  have hint_lhs : IntervalIntegrable (fun t => Ω' t / (W t) ^ 2 + ν * (P t / (W t) ^ 2)) volume a b :=
    (hg'_cont.add hPterm_cont).intervalIntegrable a b
  have hint_rhs : IntervalIntegrable (fun t => (27 / (16 * ν ^ 3)) * Ω t) volume a b :=
    (continuous_const.mul hΩ_cont).intervalIntegrable a b
  have hpoint : ∀ t ∈ Set.Icc a b,
      Ω' t / (W t) ^ 2 + ν * (P t / (W t) ^ 2) ≤ (27 / (16 * ν ^ 3)) * Ω t := by
    intro t _
    have hcubic := step32_large_data_enstrophy_cubic_differential_inequality K h0 ν hν u hsol t
    have hW2_pos : 0 < (W t) ^ 2 := pow_pos (hW_pos t) 2
    have hdiv := div_le_div_of_nonneg_right hcubic hW2_pos.le
    have hΩ3_le : (Ω t) ^ 3 / (W t) ^ 2 ≤ Ω t := by
      have hΩ_nn := galerkinEnstrophy_nonneg33 K u t
      have hΩ_le_W : Ω t ≤ W t := by dsimp only [W]; linarith
      have hΩ2_le : (Ω t) ^ 2 ≤ (W t) ^ 2 := pow_le_pow_left₀ hΩ_nn hΩ_le_W 2
      have h1 : (Ω t) ^ 3 ≤ Ω t * (W t) ^ 2 := by
        calc
          (Ω t) ^ 3 = Ω t * (Ω t) ^ 2 := by ring
          _ ≤ Ω t * (W t) ^ 2 := mul_le_mul_of_nonneg_left hΩ2_le hΩ_nn
      exact (div_le_iff₀ hW2_pos).mpr h1
    have hmul_le : (27 / (16 * ν ^ 3)) * ((Ω t) ^ 3 / (W t) ^ 2) ≤ (27 / (16 * ν ^ 3)) * Ω t :=
      mul_le_mul_of_nonneg_left hΩ3_le (by positivity)
    have heqL : Ω' t / (W t) ^ 2 + ν * (P t / (W t) ^ 2) = (Ω' t + ν * P t) / (W t) ^ 2 := by
      ring
    have heqR : ((27 / (16 * ν ^ 3)) * (Ω t) ^ 3) / (W t) ^ 2 =
        (27 / (16 * ν ^ 3)) * ((Ω t) ^ 3 / (W t) ^ 2) := by
      ring
    linarith
  have hmono := intervalIntegral.integral_mono_on (μ := volume) hab hint_lhs hint_rhs hpoint
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun t _ => hg_deriv t) (hg'_cont.intervalIntegrable a b)
  have hP_int : IntervalIntegrable (fun t => P t / (W t) ^ 2) volume a b :=
    (hP_cont.div (hW_cont.pow 2) fun t => pow_ne_zero 2 (hW_ne t)).intervalIntegrable a b
  rw [intervalIntegral.integral_add (hg'_cont.intervalIntegrable a b)
      (hPterm_cont.intervalIntegrable a b), hftc,
    intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul] at hmono
  have hE_eq := galerkinEnergy_sub_eq_nu_integral_enstrophy33 K ν u hsol a b
  have hR_eq : (27 / (16 * ν ^ 3)) * ∫ t in a..b, Ω t =
      (27 / (16 * ν ^ 4)) * (galerkinEnergy K u a - galerkinEnergy K u b) := by
    change (27 / (16 * ν ^ 3)) * ∫ t in a..b, galerkinEnstrophy K u t =
      (27 / (16 * ν ^ 4)) * (galerkinEnergy K u a - galerkinEnergy K u b)
    rw [← hE_eq]
    field_simp [hν.ne']
  have hL_eq : g b - g a = 1 / W a - 1 / W b := by
    dsimp only [g]; ring
  have hP_cong :
      ∫ t in a..b, ν * (P t / (W t) ^ 2) = ν * ∫ t in a..b, P t / (W t) ^ 2 :=
    intervalIntegral.integral_const_mul ν (fun t => P t / (W t) ^ 2)
  rw [hL_eq, hR_eq] at hmono
  simpa only [P, Ω, W, hP_cong] using hmono

/-- **Scale-Invariant `E(0) Ω(0) < (16/27) ν⁴` Global Regularity (Uniform in `K`)**:
for ANY mean-zero Galerkin solution with `E(0) Ω(0) < (16/27) ν⁴`, the flow is uniformly
bounded in `H^1 ∩ L^2_t H^2` for all `T ≥ 0` with denominator `D = 1 - (27/(16 ν⁴)) E(0) Ω(0) > 0`. -/
theorem step33_scale_invariant_E0_Omega0_global_regularity
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    (hcrit : galerkinEnergy K u 0 * galerkinEnstrophy K u 0 < (16 / 27 : ℝ) * ν ^ 4) :
    let D : ℝ := 1 - (27 / (16 * ν ^ 4)) * (galerkinEnergy K u 0 * galerkinEnstrophy K u 0)
    let M₀ : ℝ := galerkinEnstrophy K u 0 / D
    0 < D ∧
      (∀ T ≥ 0, galerkinEnstrophy K u T ≤ M₀) ∧
      (∀ T ≥ 0, galerkinEnstrophy K u T + ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t ≤
        galerkinEnstrophy K u 0 + (27 / (16 * ν ^ 4)) * M₀ ^ 2 * galerkinEnergy K u 0) := by
  dsimp only
  set E := galerkinEnergy K u
  set Ω := galerkinEnstrophy K u
  set P := galerkinPalinstrophy K u
  set D : ℝ := 1 - (27 / (16 * ν ^ 4)) * (E 0 * Ω 0)
  set M₀ : ℝ := Ω 0 / D
  have hD_pos : 0 < D := by
    have hmul := mul_lt_mul_of_pos_left hcrit (by positivity : (0 : ℝ) < 27 / (16 * ν ^ 4))
    have h1 : (27 / (16 * ν ^ 4)) * ((16 / 27 : ℝ) * ν ^ 4) = 1 := by
      field_simp [hν.ne']
    dsimp only [D]
    linarith
  have hΩ_bound : ∀ T ≥ 0, Ω T ≤ M₀ := by
    intro T hT
    have heps : ∀ ε : ℝ, 0 < ε →
        Ω T - Ω 0 ≤ (27 / (16 * ν ^ 4)) * E 0 * ((ε + Ω 0) * (ε + Ω T)) := by
      intro ε hε
      have hbud := step33_inv_enstrophy_palinstrophy_budget K h0 ν hν u hsol hT hε
      have hP_nn : 0 ≤ ∫ t in (0 : ℝ)..T, P t / (ε + Ω t) ^ 2 :=
        intervalIntegral.integral_nonneg hT fun t _ =>
          div_nonneg (galerkinPalinstrophy_nonneg33 K u t) (sq_nonneg _)
      have hνP_nn : 0 ≤ ν * ∫ t in (0 : ℝ)..T, P t / (ε + Ω t) ^ 2 := mul_nonneg hν.le hP_nn
      have hET_nn : 0 ≤ E T := galerkinEnergy_nonneg33 K u T
      have hinv : 1 / (ε + Ω 0) - 1 / (ε + Ω T) ≤ (27 / (16 * ν ^ 4)) * E 0 := by
        have hE_le : (27 / (16 * ν ^ 4)) * (E 0 - E T) ≤ (27 / (16 * ν ^ 4)) * E 0 :=
          mul_le_mul_of_nonneg_left (sub_le_self _ hET_nn) (by positivity)
        linarith
      have hW0_pos : 0 < ε + Ω 0 := add_pos_of_pos_of_nonneg hε (galerkinEnstrophy_nonneg33 K u 0)
      have hWT_pos : 0 < ε + Ω T := add_pos_of_pos_of_nonneg hε (galerkinEnstrophy_nonneg33 K u T)
      have hmul := mul_le_mul_of_nonneg_right hinv (mul_pos hW0_pos hWT_pos).le
      have hlhs : (1 / (ε + Ω 0) - 1 / (ε + Ω T)) * ((ε + Ω 0) * (ε + Ω T)) = Ω T - Ω 0 := by
        field_simp [hW0_pos.ne', hWT_pos.ne']
        ring
      rwa [hlhs] at hmul
    let f : ℝ → ℝ := fun ε =>
      (Ω T - Ω 0) - (27 / (16 * ν ^ 4)) * E 0 * ((ε + Ω 0) * (ε + Ω T))
    have hf_cont : Continuous f :=
      continuous_const.sub (continuous_const.mul
        ((continuous_id.add continuous_const).mul (continuous_id.add continuous_const)))
    have hf_le : ∀ n : ℕ, f (1 / ((n : ℝ) + 1)) ≤ 0 := fun n => by
      dsimp only [f]
      linarith [heps (1 / ((n : ℝ) + 1)) (by positivity)]
    have htend : Tendsto (fun n : ℕ => f (1 / ((n : ℝ) + 1))) atTop (𝓝 (f 0)) :=
      hf_cont.continuousAt.tendsto.comp tendsto_one_div_add_atTop_nhds_zero_nat
    have hf0 : f 0 ≤ 0 := le_of_tendsto htend (Eventually.of_forall hf_le)
    dsimp only [f] at hf0
    simp only [zero_add] at hf0
    have hD_mul : Ω T * D ≤ Ω 0 := by
      dsimp only [D]
      linarith
    exact (le_div_iff₀ hD_pos).mpr hD_mul
  refine ⟨hD_pos, hΩ_bound, ?_⟩
  intro T hT
  have hM₀_nn : 0 ≤ M₀ := div_nonneg (galerkinEnstrophy_nonneg33 K u 0) hD_pos.le
  have hΩ_cont := continuous_galerkinEnstrophy33 K ν u hsol
  have hP_cont := continuous_galerkinPalinstrophy33 K ν u hsol
  have hS_cont := continuous_galerkinStretching33 K ν u hsol
  have hΩ'_cont : Continuous (fun t => -2 * ν * P t + 2 * galerkinEnstrophyStretching K u t) :=
    (continuous_const.mul hP_cont).add (continuous_const.mul hS_cont)
  have hint_lhs : IntervalIntegrable
      (fun t => (-2 * ν * P t + 2 * galerkinEnstrophyStretching K u t) + ν * P t) volume 0 T :=
    (hΩ'_cont.add (continuous_const.mul hP_cont)).intervalIntegrable 0 T
  have hint_rhs : IntervalIntegrable (fun t => (27 / (16 * ν ^ 3)) * M₀ ^ 2 * Ω t) volume 0 T :=
    (continuous_const.mul hΩ_cont).intervalIntegrable 0 T
  have hpoint : ∀ t ∈ Set.Icc (0 : ℝ) T,
      (-2 * ν * P t + 2 * galerkinEnstrophyStretching K u t) + ν * P t ≤
        (27 / (16 * ν ^ 3)) * M₀ ^ 2 * Ω t := by
    intro t ht
    have hcubic := step32_large_data_enstrophy_cubic_differential_inequality K h0 ν hν u hsol t
    have hΩt_nn := galerkinEnstrophy_nonneg33 K u t
    have hΩt_le := hΩ_bound t ht.1
    have hΩt_sq : (Ω t) ^ 2 ≤ M₀ ^ 2 := pow_le_pow_left₀ hΩt_nn hΩt_le 2
    have hΩt_cube : (Ω t) ^ 3 ≤ M₀ ^ 2 * Ω t := by
      calc
        (Ω t) ^ 3 = (Ω t) ^ 2 * Ω t := by ring
        _ ≤ M₀ ^ 2 * Ω t := mul_le_mul_of_nonneg_right hΩt_sq hΩt_nn
    have hmul := mul_le_mul_of_nonneg_left hΩt_cube (by positivity : (0 : ℝ) ≤ 27 / (16 * ν ^ 3))
    linarith
  have hmono := intervalIntegral.integral_mono_on (μ := volume) hT hint_lhs hint_rhs hpoint
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun t _ => step30_galerkin_enstrophy_exact_deriv K ν u hsol t) (hΩ'_cont.intervalIntegrable 0 T)
  have hνP_int : IntervalIntegrable (fun t => ν * P t) volume 0 T :=
    (continuous_const.mul hP_cont).intervalIntegrable 0 T
  rw [intervalIntegral.integral_add (hΩ'_cont.intervalIntegrable 0 T) hνP_int, hftc,
    intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul] at hmono
  have hdiss := (step29_leray_hopf_energy_equality_and_bound K ν T u hsol hν.le hT).2.2
  have hR_le : (27 / (16 * ν ^ 3)) * M₀ ^ 2 * ∫ t in (0 : ℝ)..T, Ω t ≤
      (27 / (16 * ν ^ 4)) * M₀ ^ 2 * E 0 := by
    have hdiv : ∫ t in (0 : ℝ)..T, Ω t ≤ E 0 / ν := (le_div_iff₀ hν).mpr (by linarith [hdiss])
    have hmul := mul_le_mul_of_nonneg_left hdiv (by positivity : (0 : ℝ) ≤ (27 / (16 * ν ^ 3)) * M₀ ^ 2)
    have heq : (27 / (16 * ν ^ 3)) * M₀ ^ 2 * (E 0 / ν) = (27 / (16 * ν ^ 4)) * M₀ ^ 2 * E 0 := by
      field_simp [hν.ne']
    linarith
  linarith

/-- **Blow-Up Energy-Burn Quota & Critical Product Floor (Uniform in `K`)**:
growing enstrophy from `Ω(a)` to `Ω(b)` burns kinetic energy at rate
`(16/27) ν⁴ (1/Ω(a) - 1/Ω(b)) ≤ E(a) - E(b)`, so `Ω(b) ≥ M` forces `(16/27) ν⁴ (1 - Ω(a)/M) ≤ E(a) Ω(a)`. -/
theorem step33_blowup_energy_burn_quota_and_critical_product_floor
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    {a b : ℝ} (hab : a ≤ b) :
    (galerkinEnstrophy K u b - galerkinEnstrophy K u a ≤
      (27 / (16 * ν ^ 4)) * (galerkinEnergy K u a - galerkinEnergy K u b) *
        galerkinEnstrophy K u a * galerkinEnstrophy K u b) ∧
    (∀ (_ : 0 < galerkinEnstrophy K u a) (_ : 0 < galerkinEnstrophy K u b),
      (16 / 27 : ℝ) * ν ^ 4 * (1 / galerkinEnstrophy K u a - 1 / galerkinEnstrophy K u b) ≤
        galerkinEnergy K u a - galerkinEnergy K u b) ∧
    (∀ M : ℝ, 0 < M → M ≤ galerkinEnstrophy K u b →
      (16 / 27 : ℝ) * ν ^ 4 * (1 - galerkinEnstrophy K u a / M) ≤
        galerkinEnergy K u a * galerkinEnstrophy K u a) := by
  set E := galerkinEnergy K u
  set Ω := galerkinEnstrophy K u
  set P := galerkinPalinstrophy K u
  have hpart1 :
      Ω b - Ω a ≤ (27 / (16 * ν ^ 4)) * (E a - E b) * Ω a * Ω b := by
    have heps : ∀ ε : ℝ, 0 < ε →
        Ω b - Ω a ≤ (27 / (16 * ν ^ 4)) * (E a - E b) * ((ε + Ω a) * (ε + Ω b)) := by
      intro ε hε
      have hbud := step33_inv_enstrophy_palinstrophy_budget K h0 ν hν u hsol hab hε
      have hP_nn : 0 ≤ ν * ∫ t in a..b, P t / (ε + Ω t) ^ 2 :=
        mul_nonneg hν.le (intervalIntegral.integral_nonneg hab fun t _ =>
          div_nonneg (galerkinPalinstrophy_nonneg33 K u t) (sq_nonneg _))
      have hinv : 1 / (ε + Ω a) - 1 / (ε + Ω b) ≤ (27 / (16 * ν ^ 4)) * (E a - E b) := by linarith
      have hWa_pos : 0 < ε + Ω a := add_pos_of_pos_of_nonneg hε (galerkinEnstrophy_nonneg33 K u a)
      have hWb_pos : 0 < ε + Ω b := add_pos_of_pos_of_nonneg hε (galerkinEnstrophy_nonneg33 K u b)
      have hmul := mul_le_mul_of_nonneg_right hinv (mul_pos hWa_pos hWb_pos).le
      have hlhs : (1 / (ε + Ω a) - 1 / (ε + Ω b)) * ((ε + Ω a) * (ε + Ω b)) = Ω b - Ω a := by
        field_simp [hWa_pos.ne', hWb_pos.ne']
        ring
      rwa [hlhs] at hmul
    let f : ℝ → ℝ := fun ε =>
      (Ω b - Ω a) - (27 / (16 * ν ^ 4)) * (E a - E b) * ((ε + Ω a) * (ε + Ω b))
    have hf_cont : Continuous f :=
      continuous_const.sub (continuous_const.mul
        ((continuous_id.add continuous_const).mul (continuous_id.add continuous_const)))
    have hf_le : ∀ n : ℕ, f (1 / ((n : ℝ) + 1)) ≤ 0 := fun n => by
      dsimp only [f]
      linarith [heps (1 / ((n : ℝ) + 1)) (by positivity)]
    have htend : Tendsto (fun n : ℕ => f (1 / ((n : ℝ) + 1))) atTop (𝓝 (f 0)) :=
      hf_cont.continuousAt.tendsto.comp tendsto_one_div_add_atTop_nhds_zero_nat
    have hf0 : f 0 ≤ 0 := le_of_tendsto htend (Eventually.of_forall hf_le)
    dsimp only [f] at hf0
    simp only [zero_add] at hf0
    linarith
  refine ⟨hpart1, ?_, ?_⟩
  · intro ha_pos hb_pos
    have hprod_pos : 0 < Ω a * Ω b := mul_pos ha_pos hb_pos
    have hdiv := div_le_div_of_nonneg_right hpart1 hprod_pos.le
    have hlhs : (Ω b - Ω a) / (Ω a * Ω b) = 1 / Ω a - 1 / Ω b := by
      field_simp [ha_pos.ne', hb_pos.ne']
    have hrhs : (27 / (16 * ν ^ 4)) * (E a - E b) * Ω a * Ω b / (Ω a * Ω b) =
        (27 / (16 * ν ^ 4)) * (E a - E b) := by
      field_simp [ha_pos.ne', hb_pos.ne']
    rw [hlhs, hrhs] at hdiv
    have hmul := mul_le_mul_of_nonneg_left hdiv (by positivity : (0 : ℝ) ≤ (16 / 27 : ℝ) * ν ^ 4)
    have hrhs2 : (16 / 27 : ℝ) * ν ^ 4 * ((27 / (16 * ν ^ 4)) * (E a - E b)) = E a - E b := by
      field_simp [hν.ne']
    linarith
  · intro M hM_pos hM_le
    by_cases ha0 : Ω a = 0
    · rw [ha0, zero_div, sub_zero, mul_zero]
      have hΩb_le : Ω b ≤ 0 := by
        have h1 := hpart1
        rw [ha0] at h1
        linarith
      exfalso
      linarith
    · have ha_pos : 0 < Ω a := lt_of_le_of_ne (galerkinEnstrophy_nonneg33 K u a) (Ne.symm ha0)
      have hb_pos : 0 < Ω b := lt_of_lt_of_le hM_pos hM_le
      have hprod_pos : 0 < Ω a * Ω b := mul_pos ha_pos hb_pos
      have hdiv := div_le_div_of_nonneg_right hpart1 hprod_pos.le
      have hlhs : (Ω b - Ω a) / (Ω a * Ω b) = (1 - Ω a / Ω b) / Ω a := by
        field_simp [ha_pos.ne', hb_pos.ne']
      have hrhs : (27 / (16 * ν ^ 4)) * (E a - E b) * Ω a * Ω b / (Ω a * Ω b) =
          (27 / (16 * ν ^ 4)) * (E a - E b) := by
        field_simp [ha_pos.ne', hb_pos.ne']
      rw [hlhs, hrhs] at hdiv
      have hmul := mul_le_mul_of_nonneg_left hdiv ha_pos.le
      have hlhs2 : Ω a * ((1 - Ω a / Ω b) / Ω a) = 1 - Ω a / Ω b := by
        field_simp [ha_pos.ne']
      rw [hlhs2] at hmul
      have hmul2 := mul_le_mul_of_nonneg_left hmul (by positivity : (0 : ℝ) ≤ (16 / 27 : ℝ) * ν ^ 4)
      have hEb_nn := galerkinEnergy_nonneg33 K u b
      have hEa_nn := galerkinEnergy_nonneg33 K u a
      have hrhs2 : (16 / 27 : ℝ) * ν ^ 4 * (Ω a * ((27 / (16 * ν ^ 4)) * (E a - E b))) =
          (E a - E b) * Ω a := by
        field_simp [hν.ne']
      have hsub_le : (E a - E b) * Ω a ≤ E a * Ω a :=
        mul_le_mul_of_nonneg_right (sub_le_self _ hEb_nn) ha_pos.le
      have hdivM : Ω a / Ω b ≤ Ω a / M :=
        div_le_div_of_nonneg_left ha_pos.le hM_pos hM_le
      have h1M : 1 - Ω a / M ≤ 1 - Ω a / Ω b := by linarith
      have h1M_mul := mul_le_mul_of_nonneg_left h1M (by positivity : (0 : ℝ) ≤ (16 / 27 : ℝ) * ν ^ 4)
      linarith

/-- **Scale-Invariant Eventual Regularity with Quadratic-Energy Exit Time `t₀ ≤ (27/(16 ν⁵)) E(0)²`**:
every arbitrarily large Galerkin solution enters Step 33's scale-invariant basin
`E(t₀) Ω(t₀) ≤ (8/27) ν⁴` by time `(27/(16 ν⁵)) E(0)²` and remains bounded on `[t₀, ∞)`. -/
theorem step33_scale_invariant_eventual_regularity_quadratic_exit
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    ∃ t₀ ∈ Set.Icc (0 : ℝ) ((27 / (16 * ν ^ 5)) * (galerkinEnergy K u 0) ^ 2),
      galerkinEnergy K u t₀ * galerkinEnstrophy K u t₀ ≤ (8 / 27 : ℝ) * ν ^ 4 ∧
      ∀ t ≥ t₀,
        galerkinEnstrophy K u t ≤ 2 * galerkinEnstrophy K u t₀ ∧
        galerkinEnstrophy K u t + ν * ∫ s in t₀..t, galerkinPalinstrophy K u s ≤
          3 * galerkinEnstrophy K u t₀ := by
  set E := galerkinEnergy K u
  set Ω := galerkinEnstrophy K u
  set P := galerkinPalinstrophy K u
  let T_exit : ℝ := (27 / (16 * ν ^ 5)) * (E 0) ^ 2
  have hT_exit_nn : 0 ≤ T_exit := by dsimp only [T_exit]; positivity
  have hex : ∃ t₀ ∈ Set.Icc (0 : ℝ) T_exit, E t₀ * Ω t₀ ≤ (8 / 27 : ℝ) * ν ^ 4 := by
    by_cases hE0 : E 0 = 0
    · refine ⟨0, ⟨le_rfl, hT_exit_nn⟩, ?_⟩
      rw [hE0, zero_mul]
      positivity
    · have hE0_pos : 0 < E 0 := lt_of_le_of_ne (galerkinEnergy_nonneg33 K u 0) (Ne.symm hE0)
      have hT_exit_pos : 0 < T_exit := by dsimp only [T_exit]; positivity
      by_contra hall
      push Not at hall
      have hcont_EO : Continuous (fun t => E t * Ω t) :=
        (continuous_galerkinEnergy33 K ν u hsol).mul (continuous_galerkinEnstrophy33 K ν u hsol)
      have hne_Icc : (Set.Icc (0 : ℝ) T_exit).Nonempty := ⟨0, ⟨le_rfl, hT_exit_nn⟩⟩
      obtain ⟨t_min, ht_min_mem, ht_min⟩ :=
        isCompact_Icc.exists_isMinOn hne_Icc hcont_EO.continuousOn
      have hm_gt : (8 / 27 : ℝ) * ν ^ 4 < E t_min * Ω t_min := hall t_min ht_min_mem
      have hE_deriv : ∀ t : ℝ, HasDerivAt E (-ν * Ω t) t := fun t =>
        step29_galerkin_ns_exact_energy_deriv K ν u hsol t
      have hE2_deriv : ∀ t : ℝ, HasDerivAt (fun s => E s * E s) (-2 * ν * (E t * Ω t)) t := by
        intro t
        have h := (hE_deriv t).fun_mul (hE_deriv t)
        convert h using 1
        ring
      have hE2'_cont : Continuous (fun t => -2 * ν * (E t * Ω t)) :=
        continuous_const.mul hcont_EO
      have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
        (fun t _ => hE2_deriv t) (hE2'_cont.intervalIntegrable 0 T_exit)
      have hm_le : ∀ t ∈ Set.Icc (0 : ℝ) T_exit,
          -2 * ν * (E t * Ω t) ≤ -2 * ν * (E t_min * Ω t_min) := fun t ht => by
        have h := ht_min ht
        change E t_min * Ω t_min ≤ E t * Ω t at h
        linarith [mul_le_mul_of_nonneg_left h (by positivity : (0 : ℝ) ≤ 2 * ν)]
      have hmono := intervalIntegral.integral_mono_on (μ := volume) hT_exit_nn
        (hE2'_cont.intervalIntegrable 0 T_exit) (continuous_const.intervalIntegrable 0 T_exit) hm_le
      rw [hftc, intervalIntegral.integral_const, smul_eq_mul, sub_zero] at hmono
      have hstrict :
          (-2 * ν * (E t_min * Ω t_min)) * T_exit < (-2 * ν * ((8 / 27 : ℝ) * ν ^ 4)) * T_exit := by
        have h1 : (-2 * ν) * (E t_min * Ω t_min) < (-2 * ν) * ((8 / 27 : ℝ) * ν ^ 4) := by nlinarith
        exact mul_lt_mul_of_pos_right h1 hT_exit_pos
      have hkill : (-2 * ν * ((8 / 27 : ℝ) * ν ^ 4)) * T_exit = -(E 0 * E 0) := by
        dsimp only [T_exit]
        field_simp [hν.ne']
        ring
      have hET_sq_neg : E T_exit * E T_exit < 0 := by linarith
      linarith [mul_self_nonneg (E T_exit)]
  rcases hex with ⟨t₀, ht₀, hEO_le⟩
  have hcrit_shift :
      galerkinEnergy K (fun s => u (s + t₀)) 0 *
          galerkinEnstrophy K (fun s => u (s + t₀)) 0 < (16 / 27 : ℝ) * ν ^ 4 := by
    have hE_eq : galerkinEnergy K (fun s => u (s + t₀)) 0 = E t₀ := by
      dsimp only [E]; unfold galerkinEnergy; simp
    have hΩ_eq : galerkinEnstrophy K (fun s => u (s + t₀)) 0 = Ω t₀ := by
      dsimp only [Ω]; unfold galerkinEnstrophy; simp
    rw [hE_eq, hΩ_eq]
    have hpos : (0 : ℝ) < (8 / 27 : ℝ) * ν ^ 4 := by positivity
    linarith
  have hsol_shift := isGalerkinNSSolution_shift33 K ν u hsol t₀
  obtain ⟨hD_pos, hΩ_s, hP_s⟩ :=
    step33_scale_invariant_E0_Omega0_global_regularity K h0 ν hν (fun s => u (s + t₀))
      hsol_shift hcrit_shift
  have hE_eq0 : galerkinEnergy K (fun s => u (s + t₀)) 0 = E t₀ := by
    dsimp only [E]; unfold galerkinEnergy; simp
  have hΩ_eq0 : galerkinEnstrophy K (fun s => u (s + t₀)) 0 = Ω t₀ := by
    dsimp only [Ω]; unfold galerkinEnstrophy; simp
  have hD_ge_half : (1 / 2 : ℝ) ≤
      1 - (27 / (16 * ν ^ 4)) *
        (galerkinEnergy K (fun s => u (s + t₀)) 0 *
          galerkinEnstrophy K (fun s => u (s + t₀)) 0) := by
    rw [hE_eq0, hΩ_eq0]
    have hmul := mul_le_mul_of_nonneg_left hEO_le (by positivity : (0 : ℝ) ≤ 27 / (16 * ν ^ 4))
    have hval : (27 / (16 * ν ^ 4)) * ((8 / 27 : ℝ) * ν ^ 4) = 1 / 2 := by
      field_simp [hν.ne']
      ring
    linarith
  set D_s : ℝ :=
    1 - (27 / (16 * ν ^ 4)) *
      (galerkinEnergy K (fun s => u (s + t₀)) 0 *
        galerkinEnstrophy K (fun s => u (s + t₀)) 0)
  set M_s : ℝ := galerkinEnstrophy K (fun s => u (s + t₀)) 0 / D_s
  have hMs_le : M_s ≤ 2 * Ω t₀ := by
    dsimp only [M_s]
    rw [hΩ_eq0, div_le_iff₀ hD_pos]
    nlinarith [galerkinEnstrophy_nonneg33 K u t₀, hD_ge_half]
  have hMs_nn : 0 ≤ M_s := div_nonneg (galerkinEnstrophy_nonneg33 K u _) hD_pos.le
  have htail_le : (27 / (16 * ν ^ 4)) * M_s ^ 2 * E t₀ ≤ 2 * Ω t₀ := by
    have h1 : M_s ^ 2 ≤ (2 * Ω t₀) ^ 2 := pow_le_pow_left₀ hMs_nn hMs_le 2
    have h2 : (27 / (16 * ν ^ 4)) * M_s ^ 2 * E t₀ ≤
        (27 / (16 * ν ^ 4)) * (2 * Ω t₀) ^ 2 * E t₀ :=
      mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left h1 (by positivity))
        (galerkinEnergy_nonneg33 K u t₀)
    have h3 : (27 / (16 * ν ^ 4)) * (2 * Ω t₀) ^ 2 * E t₀ =
        Ω t₀ * ((27 / (4 * ν ^ 4)) * (E t₀ * Ω t₀)) := by ring
    have h4 : (27 / (4 * ν ^ 4)) * (E t₀ * Ω t₀) ≤ 2 := by
      have hm := mul_le_mul_of_nonneg_left hEO_le (by positivity : (0 : ℝ) ≤ 27 / (4 * ν ^ 4))
      have hv : (27 / (4 * ν ^ 4)) * ((8 / 27 : ℝ) * ν ^ 4) = 2 := by
        field_simp [hν.ne']
        ring
      linarith
    have h5 : Ω t₀ * ((27 / (4 * ν ^ 4)) * (E t₀ * Ω t₀)) ≤ Ω t₀ * 2 :=
      mul_le_mul_of_nonneg_left h4 (galerkinEnstrophy_nonneg33 K u t₀)
    linarith
  refine ⟨t₀, ht₀, hEO_le, fun t ht => ?_⟩
  have hsub_nn : 0 ≤ t - t₀ := sub_nonneg.mpr ht
  have hΩ_t := hΩ_s (t - t₀) hsub_nn
  have hP_t := hP_s (t - t₀) hsub_nn
  have hΩ_at_t : galerkinEnstrophy K (fun s => u (s + t₀)) (t - t₀) = Ω t := by
    unfold Ω galerkinEnstrophy; simp [sub_add_cancel]
  have hP_int_eq :
      ∫ s in (0 : ℝ)..(t - t₀), galerkinPalinstrophy K (fun s => u (s + t₀)) s =
        ∫ s in t₀..t, P s := by
    have hfun : (fun s => galerkinPalinstrophy K (fun r => u (r + t₀)) s) =
        fun s => P (s + t₀) := rfl
    rw [hfun, intervalIntegral.integral_comp_add_right P t₀]
    simp [zero_add, sub_add_cancel]
  rw [hΩ_at_t] at hΩ_t hP_t
  rw [hP_int_eq, hE_eq0, hΩ_eq0] at hP_t
  exact ⟨le_trans hΩ_t hMs_le, by linarith⟩

/-- Shared helper for Theorems 5, 6, and 9: every Galerkin solution enters `Ω(t₀) ≤ (π⁴/8) ν²`
by `t₀ ≤ 8 E(0)/(π⁴ ν³)`, where `δ₀ ≥ ν/2` gives uniform exponential decay and exponentially
weighted palinstrophy control `∫_{t₀}^t exp(π² ν (s - t₀)) P(s) ds ≤ (4/ν) Ω(t₀)`. -/
private lemma poincare_half_threshold_exit33
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    ∃ t₀ ∈ Set.Icc (0 : ℝ) (8 * galerkinEnergy K u 0 / (Real.pi ^ 4 * ν ^ 3)),
      galerkinEnstrophy K u t₀ ≤ (Real.pi ^ 4 / 8) * ν ^ 2 ∧
      (∀ t ≥ t₀,
        galerkinEnstrophy K u t ≤ galerkinEnstrophy K u t₀ ∧
        galerkinEnstrophy K u t ≤
          galerkinEnstrophy K u t₀ * Real.exp (-(2 * Real.pi ^ 2 * ν) * (t - t₀)) ∧
        (1 / 2 : ℝ) * ν * ∫ s in t₀..t, galerkinPalinstrophy K u s ≤ galerkinEnstrophy K u t₀ ∧
        (1 / 4 : ℝ) * ν *
          ∫ s in t₀..t, Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * galerkinPalinstrophy K u s ≤
            galerkinEnstrophy K u t₀) := by
  set E := galerkinEnergy K u
  set Ω := galerkinEnstrophy K u
  set P := galerkinPalinstrophy K u
  let T_p : ℝ := 8 * E 0 / (Real.pi ^ 4 * ν ^ 3)
  have hT_p_nn : 0 ≤ T_p := by
    dsimp only [T_p]
    exact div_nonneg (mul_nonneg (by norm_num) (galerkinEnergy_nonneg33 K u 0)) (by positivity)
  have hex : ∃ t₀ ∈ Set.Icc (0 : ℝ) T_p, Ω t₀ ≤ (Real.pi ^ 4 / 8) * ν ^ 2 := by
    by_cases hE0 : E 0 = 0
    · refine ⟨0, ⟨le_rfl, hT_p_nn⟩, ?_⟩
      have hmode0 : ∀ k ∈ K, ∀ r : Fin 3, u 0 k r = 0 := by
        have hsum0 : ∑ k ∈ K, ∑ r : Fin 3, ‖u 0 k r‖ ^ 2 = 0 := by
          have h0' : (1 / 2 : ℝ) * ∑ k ∈ K, ∑ r : Fin 3, ‖u 0 k r‖ ^ 2 = 0 := hE0
          linarith
        rw [Finset.sum_eq_zero_iff_of_nonneg (fun _ _ =>
          Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hsum0
        intro k hk r
        have hkr := hsum0 k hk
        rw [Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)] at hkr
        have hr0 : ‖u 0 k r‖ ^ 2 = 0 := hkr r (Finset.mem_univ r)
        exact norm_eq_zero.mp (sq_eq_zero_iff.mp hr0)
      have hΩ0 : Ω 0 = 0 := by
        unfold Ω galerkinEnstrophy
        refine Finset.sum_eq_zero fun k hk => Finset.sum_eq_zero fun r _ => ?_
        unfold fourierVort3 cross3C
        simp only [hmode0 k hk 0, hmode0 k hk 1, hmode0 k hk 2, mul_zero, sub_zero]
        fin_cases r <;> simp
      rw [hΩ0]
      positivity
    · have hE0_pos : 0 < E 0 := lt_of_le_of_ne (galerkinEnergy_nonneg33 K u 0) (Ne.symm hE0)
      have hT_p_pos : 0 < T_p := by dsimp only [T_p]; positivity
      by_contra hall
      push Not at hall
      have hΩ_cont := continuous_galerkinEnstrophy33 K ν u hsol
      obtain ⟨t_min, ht_min_mem, ht_min⟩ :=
        isCompact_Icc.exists_isMinOn ⟨0, ⟨le_rfl, hT_p_nn⟩⟩ hΩ_cont.continuousOn
      have hm_gt : (Real.pi ^ 4 / 8) * ν ^ 2 < Ω t_min := hall t_min ht_min_mem
      have hmono := intervalIntegral.integral_mono_on (μ := volume) hT_p_nn
        (continuous_const.intervalIntegrable 0 T_p)
        (hΩ_cont.intervalIntegrable 0 T_p)
        fun t ht => ht_min ht
      rw [intervalIntegral.integral_const, smul_eq_mul, sub_zero] at hmono
      have hdiss := (step29_leray_hopf_energy_equality_and_bound K ν T_p u hsol hν.le hT_p_nn).2.2
      have hstrict : E 0 / ν < T_p * Ω t_min := by
        have hprod : ((Real.pi ^ 4 / 8) * ν ^ 2) * T_p < Ω t_min * T_p :=
          mul_lt_mul_of_pos_right hm_gt hT_p_pos
        have heq : ((Real.pi ^ 4 / 8) * ν ^ 2) * T_p = E 0 / ν := by
          dsimp only [T_p]
          field_simp [Real.pi_ne_zero, hν.ne']
        linarith
      have hdiv : ∫ t in (0 : ℝ)..T_p, Ω t ≤ E 0 / ν := (le_div_iff₀ hν).mpr (by linarith [hdiss])
      linarith
  rcases hex with ⟨t₀, ht₀, hΩt₀⟩
  have hsmall : Ω t₀ < (Real.pi ^ 4 / 4) * ν ^ 2 := by
    have hpos : (0 : ℝ) < (Real.pi ^ 4 / 8) * ν ^ 2 := by positivity
    linarith
  have hΩ_shift_0 : galerkinEnstrophy K (fun s => u (s + t₀)) 0 = Ω t₀ := by
    unfold Ω galerkinEnstrophy; simp
  have hsmall_shift : galerkinEnstrophy K (fun s => u (s + t₀)) 0 < (Real.pi ^ 4 / 4) * ν ^ 2 := by
    rwa [hΩ_shift_0]
  have hsol_shift := isGalerkinNSSolution_shift33 K ν u hsol t₀
  obtain ⟨_, htrap, hdecay, hpal⟩ :=
    step30_uniform_small_data_global_H1_regularity_and_decay K h0 ν hν (fun s => u (s + t₀))
      hsol_shift hsmall_shift
  set δ₀ : ℝ := 2 * ν - (4 / Real.pi ^ 2) * Real.sqrt (galerkinEnstrophy K (fun s => u (s + t₀)) 0)
  have hδ₀_ge : (1 / 2 : ℝ) * ν ≤ δ₀ := by
    dsimp only [δ₀]
    rw [hΩ_shift_0]
    have hsq : Ω t₀ ≤ ((3 / 8 : ℝ) * Real.pi ^ 2 * ν) ^ 2 := by
      calc
        Ω t₀ ≤ (Real.pi ^ 4 / 8) * ν ^ 2 := hΩt₀
        _ ≤ (9 / 64 : ℝ) * Real.pi ^ 4 * ν ^ 2 := by
            have hnn : (0 : ℝ) ≤ Real.pi ^ 4 * ν ^ 2 := by positivity
            linarith
        _ = ((3 / 8 : ℝ) * Real.pi ^ 2 * ν) ^ 2 := by ring
    have hsqrt : Real.sqrt (Ω t₀) ≤ (3 / 8 : ℝ) * Real.pi ^ 2 * ν := by
      calc
        Real.sqrt (Ω t₀) ≤ Real.sqrt (((3 / 8 : ℝ) * Real.pi ^ 2 * ν) ^ 2) := Real.sqrt_le_sqrt hsq
        _ = (3 / 8 : ℝ) * Real.pi ^ 2 * ν := Real.sqrt_sq (by positivity)
    have h4 : (4 / Real.pi ^ 2) * Real.sqrt (Ω t₀) ≤ (3 / 2 : ℝ) * ν := by
      have hm := mul_le_mul_of_nonneg_left hsqrt (by positivity : (0 : ℝ) ≤ 4 / Real.pi ^ 2)
      have heq : (4 / Real.pi ^ 2) * ((3 / 8 : ℝ) * Real.pi ^ 2 * ν) = (3 / 2 : ℝ) * ν := by
        field_simp [Real.pi_ne_zero]
        ring
      linarith
    linarith
  refine ⟨t₀, ht₀, hΩt₀, fun t ht => ?_⟩
  have hsub_nn : 0 ≤ t - t₀ := sub_nonneg.mpr ht
  have htrap_t := htrap (t - t₀) hsub_nn
  have hdecay_t := hdecay (t - t₀) hsub_nn
  have hpal_t := hpal (t - t₀) hsub_nn
  have hΩ_at_t : galerkinEnstrophy K (fun s => u (s + t₀)) (t - t₀) = Ω t := by
    unfold Ω galerkinEnstrophy; simp [sub_add_cancel]
  have hP_int_eq :
      ∫ s in (0 : ℝ)..(t - t₀), galerkinPalinstrophy K (fun s => u (s + t₀)) s =
        ∫ s in t₀..t, P s := by
    have hfun : (fun s => galerkinPalinstrophy K (fun r => u (r + t₀)) s) =
        fun s => P (s + t₀) := rfl
    rw [hfun, intervalIntegral.integral_comp_add_right P t₀]
    simp [zero_add, sub_add_cancel]
  rw [hΩ_at_t, hΩ_shift_0] at htrap_t hdecay_t
  rw [hP_int_eq, hΩ_shift_0] at hpal_t
  have hexp_le :
      Ω t₀ * Real.exp (-4 * Real.pi ^ 2 * δ₀ * (t - t₀)) ≤
        Ω t₀ * Real.exp (-(2 * Real.pi ^ 2 * ν) * (t - t₀)) := by
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (galerkinEnstrophy_nonneg33 K u t₀)
    have hm := mul_le_mul_of_nonneg_left hδ₀_ge (by positivity : (0 : ℝ) ≤ 4 * Real.pi ^ 2 * (t - t₀))
    linarith
  have hpal_half : (1 / 2 : ℝ) * ν * ∫ s in t₀..t, P s ≤ Ω t₀ := by
    have hP_nn : 0 ≤ ∫ s in t₀..t, P s :=
      intervalIntegral.integral_nonneg ht fun s _ => galerkinPalinstrophy_nonneg33 K u s
    have hm := mul_le_mul_of_nonneg_right hδ₀_ge hP_nn
    linarith
  refine ⟨htrap_t, le_trans hdecay_t hexp_le, hpal_half, ?_⟩
  let w : ℝ → ℝ := fun s => Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * Ω s
  set Ω' : ℝ → ℝ := fun s => -2 * ν * P s + 2 * galerkinEnstrophyStretching K u s
  have hw_deriv : ∀ s : ℝ,
      HasDerivAt w
        (Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * (Ω' s + Real.pi ^ 2 * ν * Ω s)) s := by
    intro s
    have harg : HasDerivAt (fun r => Real.pi ^ 2 * ν * (r - t₀)) (Real.pi ^ 2 * ν) s := by
      have h := ((hasDerivAt_id s).sub_const t₀).const_mul (Real.pi ^ 2 * ν)
      simpa using h
    have hexp := harg.exp
    have hm := hexp.mul (step30_galerkin_enstrophy_exact_deriv K ν u hsol s)
    convert hm using 1
    ring
  have hΩ_cont := continuous_galerkinEnstrophy33 K ν u hsol
  have hP_cont := continuous_galerkinPalinstrophy33 K ν u hsol
  have hS_cont := continuous_galerkinStretching33 K ν u hsol
  have hΩ'_cont : Continuous Ω' :=
    (continuous_const.mul hP_cont).add (continuous_const.mul hS_cont)
  have hexp_cont : Continuous (fun s => Real.exp (Real.pi ^ 2 * ν * (s - t₀))) :=
    Real.continuous_exp.comp (continuous_const.mul (continuous_id.sub continuous_const))
  have hw'_cont : Continuous
      (fun s => Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * (Ω' s + Real.pi ^ 2 * ν * Ω s)) :=
    hexp_cont.mul (hΩ'_cont.add (continuous_const.mul hΩ_cont))
  have hR_cont : Continuous (fun s => -(1 / 4 : ℝ) * ν * (Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * P s)) :=
    continuous_const.mul (hexp_cont.mul hP_cont)
  have hpoint : ∀ s ∈ Set.Icc t₀ t,
      Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * (Ω' s + Real.pi ^ 2 * ν * Ω s) ≤
        -(1 / 4 : ℝ) * ν * (Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * P s) := by
    intro s hs
    have hs_sub : 0 ≤ s - t₀ := sub_nonneg.mpr hs.1
    have hΩs_le : Ω s ≤ Ω t₀ := by
      have h := htrap (s - t₀) hs_sub
      have heq : galerkinEnstrophy K (fun r => u (r + t₀)) (s - t₀) = Ω s := by
        unfold Ω galerkinEnstrophy; simp [sub_add_cancel]
      rwa [heq, hΩ_shift_0] at h
    have h4pi : (4 / Real.pi ^ 2) * Real.sqrt (Ω s) ≤ (3 / 2 : ℝ) * ν := by
      have hsq : Ω s ≤ ((3 / 8 : ℝ) * Real.pi ^ 2 * ν) ^ 2 := by
        calc
          Ω s ≤ Ω t₀ := hΩs_le
          _ ≤ (Real.pi ^ 4 / 8) * ν ^ 2 := hΩt₀
          _ ≤ (9 / 64 : ℝ) * Real.pi ^ 4 * ν ^ 2 := by
              have hnn : (0 : ℝ) ≤ Real.pi ^ 4 * ν ^ 2 := by positivity
              linarith
          _ = ((3 / 8 : ℝ) * Real.pi ^ 2 * ν) ^ 2 := by ring
      have hsqrt : Real.sqrt (Ω s) ≤ (3 / 8 : ℝ) * Real.pi ^ 2 * ν := by
        calc
          Real.sqrt (Ω s) ≤ Real.sqrt (((3 / 8 : ℝ) * Real.pi ^ 2 * ν) ^ 2) := Real.sqrt_le_sqrt hsq
          _ = (3 / 8 : ℝ) * Real.pi ^ 2 * ν := Real.sqrt_sq (by positivity)
      have hm := mul_le_mul_of_nonneg_left hsqrt (by positivity : (0 : ℝ) ≤ 4 / Real.pi ^ 2)
      have heq : (4 / Real.pi ^ 2) * ((3 / 8 : ℝ) * Real.pi ^ 2 * ν) = (3 / 2 : ℝ) * ν := by
        field_simp [Real.pi_ne_zero]
        ring
      linarith
    have hup := step30_galerkin_enstrophy_deriv_explicit_upper_bound K h0 ν u hsol s
    have hP_nn := galerkinPalinstrophy_nonneg33 K u s
    have hΩ's_le : Ω' s ≤ -(1 / 2 : ℝ) * ν * P s := by
      have hm := mul_le_mul_of_nonneg_right (by linarith : (4 / Real.pi ^ 2) * Real.sqrt (Ω s) - 2 * ν ≤ -(1 / 2 : ℝ) * ν) hP_nn
      exact le_trans hup hm
    have hpoinc := step30_poincare_palinstrophy_ge K h0 u s (hsol.divFree s)
    have hP_to_Ω : Real.pi ^ 2 * ν * Ω s ≤ (1 / 4 : ℝ) * ν * P s := by
      have hm := mul_le_mul_of_nonneg_left hpoinc hν.le
      linarith
    have hineq_inner : Ω' s + Real.pi ^ 2 * ν * Ω s ≤ -(1 / 4 : ℝ) * ν * P s := by linarith
    have hm := mul_le_mul_of_nonneg_left hineq_inner (Real.exp_pos (Real.pi ^ 2 * ν * (s - t₀))).le
    linarith
  have hmono := intervalIntegral.integral_mono_on (μ := volume) ht
    (hw'_cont.intervalIntegrable t₀ t) (hR_cont.intervalIntegrable t₀ t) hpoint
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun s _ => hw_deriv s) (hw'_cont.intervalIntegrable t₀ t)
  rw [hftc, intervalIntegral.integral_const_mul] at hmono
  have hw0 : w t₀ = Ω t₀ := by dsimp only [w]; simp
  have hwt_nn : 0 ≤ w t := mul_nonneg (Real.exp_pos _).le (galerkinEnstrophy_nonneg33 K u t)
  rw [hw0] at hmono
  linarith

/-- **Unconditional Large-Data Global `L^1_t A(T³) ↪ L^1_t L^\infty_x` Velocity Bound (Uniform in `K`)**:
for ANY arbitrarily large Galerkin solution:
1. `sup_x ‖u(t,x)‖ ≤ ‖u(t)‖_{A(T³)}`,
2. Finite-time regularized bound `(3/(4ν)) ε T + ν²/(4ε) + (75/(64 ν²)) E(0)`,
3. Optimal finite-time bound `√(ν T) + (75/(64 ν²)) E(0)`, and
4. Truly `T`-independent global `[0, ∞)` bound `(13 + π²)/16 + (6/π⁴ + 75/64) (E(0)/ν²)`. -/
theorem step33_unconditional_large_data_global_L1_wiener_Linf_velocity
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    (∀ t : ℝ, ∀ x : Torus3,
      Real.sqrt (normSq3R (physVelR K (u t) x)) ≤ galerkinWienerNorm K u t) ∧
    (∀ T ≥ 0, ∀ ε > 0,
      ∫ t in (0 : ℝ)..T, galerkinWienerNorm K u t ≤
        (3 / (4 * ν)) * ε * T + ν ^ 2 / (4 * ε) +
          (75 / (64 * ν ^ 2)) * galerkinEnergy K u 0) ∧
    (∀ T ≥ 0,
      ∫ t in (0 : ℝ)..T, galerkinWienerNorm K u t ≤
        Real.sqrt (ν * T) + (75 / (64 * ν ^ 2)) * galerkinEnergy K u 0) ∧
    (∀ T ≥ 0,
      ∫ t in (0 : ℝ)..T, galerkinWienerNorm K u t ≤
        (13 + Real.pi ^ 2) / 16 + (6 / Real.pi ^ 4 + 75 / 64) * (galerkinEnergy K u 0 / ν ^ 2)) := by
  set E := galerkinEnergy K u
  set Ω := galerkinEnstrophy K u
  set P := galerkinPalinstrophy K u
  set W := galerkinWienerNorm K u
  have hW_cont := continuous_galerkinWienerNorm33 K ν u hsol
  have hpart1 : ∀ t : ℝ, ∀ x : Torus3, Real.sqrt (normSq3R (physVelR K (u t) x)) ≤ W t :=
    fun t x => physVelR_norm_le_wiener33 K u t x
  have hpart2 : ∀ T ≥ 0, ∀ ε > 0,
      ∫ t in (0 : ℝ)..T, W t ≤
        (3 / (4 * ν)) * ε * T + ν ^ 2 / (4 * ε) + (75 / (64 * ν ^ 2)) * E 0 := by
    intro T hT ε hε
    have hΩ_cont := continuous_galerkinEnstrophy33 K ν u hsol
    have hP_cont := continuous_galerkinPalinstrophy33 K ν u hsol
    have hdenom_pos : ∀ t : ℝ, 0 < ε + Ω t := fun t =>
      add_pos_of_pos_of_nonneg hε (galerkinEnstrophy_nonneg33 K u t)
    have hdenom_cont : Continuous (fun t => ε + Ω t) := continuous_const.add hΩ_cont
    have hQ_cont : Continuous (fun t => P t / (ε + Ω t) ^ 2) :=
      hP_cont.div (hdenom_cont.pow 2) fun t => pow_ne_zero 2 (hdenom_pos t).ne'
    have hR_cont : Continuous (fun t => (3 / (4 * ν)) * ε + (3 / (4 * ν)) * Ω t +
        (ν ^ 2 / 4) * (ν * (P t / (ε + Ω t) ^ 2))) :=
      (continuous_const.add (continuous_const.mul hΩ_cont)).add
        (continuous_const.mul (continuous_const.mul hQ_cont))
    have hpoint : ∀ t ∈ Set.Icc (0 : ℝ) T,
        W t ≤ (3 / (4 * ν)) * ε + (3 / (4 * ν)) * Ω t +
          (ν ^ 2 / 4) * (ν * (P t / (ε + Ω t) ^ 2)) := by
      intro t _
      have haw := (step32_agmon_wiener_constant_one_bound K h0 (u t) (hsol.divFree t)).1
      have hΩ_eq : galerkinEnstrophy K (fun _ => u t) 0 = Ω t := rfl
      have hP_eq : galerkinPalinstrophy K (fun _ => u t) 0 = P t := rfl
      rw [hΩ_eq, hP_eq] at haw
      let s : ℝ := Real.sqrt (Real.sqrt ((ε + Ω t) / ν))
      let r : ℝ := Real.sqrt (Real.sqrt (ν ^ 3 * P t / (ε + Ω t) ^ 2))
      have hs_nn : 0 ≤ s := Real.sqrt_nonneg _
      have hr_nn : 0 ≤ r := Real.sqrt_nonneg _
      have hs4 : s ^ 4 = (ε + Ω t) / ν := by
        dsimp only [s]
        calc
          (Real.sqrt (Real.sqrt ((ε + Ω t) / ν))) ^ 4
              = ((Real.sqrt (Real.sqrt ((ε + Ω t) / ν))) ^ 2) ^ 2 := by ring
          _ = (Real.sqrt ((ε + Ω t) / ν)) ^ 2 := by rw [Real.sq_sqrt (Real.sqrt_nonneg _)]
          _ = (ε + Ω t) / ν := Real.sq_sqrt (div_nonneg (hdenom_pos t).le hν.le)
      have hr4 : r ^ 4 = ν ^ 3 * P t / (ε + Ω t) ^ 2 := by
        dsimp only [r]
        have hnn : 0 ≤ ν ^ 3 * P t / (ε + Ω t) ^ 2 :=
          div_nonneg (mul_nonneg (by positivity) (galerkinPalinstrophy_nonneg33 K u t)) (sq_nonneg _)
        calc
          (Real.sqrt (Real.sqrt (ν ^ 3 * P t / (ε + Ω t) ^ 2))) ^ 4
              = ((Real.sqrt (Real.sqrt (ν ^ 3 * P t / (ε + Ω t) ^ 2))) ^ 2) ^ 2 := by ring
          _ = (Real.sqrt (ν ^ 3 * P t / (ε + Ω t) ^ 2)) ^ 2 := by rw [Real.sq_sqrt (Real.sqrt_nonneg _)]
          _ = ν ^ 3 * P t / (ε + Ω t) ^ 2 := Real.sq_sqrt hnn
      have hW_pow4 : (W t) ^ 4 ≤ (r * s ^ 3) ^ 4 := by
        have hW_le : W t ≤ Real.sqrt (Real.sqrt (Ω t)) * Real.sqrt (Real.sqrt (P t)) := haw
        have hpow4 := pow_le_pow_left₀ (galerkinWienerNorm_nonneg33 K u t) hW_le 4
        have hΩ_sq4 : (Real.sqrt (Real.sqrt (Ω t))) ^ 4 = Ω t := by
          calc
            (Real.sqrt (Real.sqrt (Ω t))) ^ 4 = ((Real.sqrt (Real.sqrt (Ω t))) ^ 2) ^ 2 := by ring
            _ = (Real.sqrt (Ω t)) ^ 2 := by rw [Real.sq_sqrt (Real.sqrt_nonneg _)]
            _ = Ω t := Real.sq_sqrt (galerkinEnstrophy_nonneg33 K u t)
        have hP_sq4 : (Real.sqrt (Real.sqrt (P t))) ^ 4 = P t := by
          calc
            (Real.sqrt (Real.sqrt (P t))) ^ 4 = ((Real.sqrt (Real.sqrt (P t))) ^ 2) ^ 2 := by ring
            _ = (Real.sqrt (P t)) ^ 2 := by rw [Real.sq_sqrt (Real.sqrt_nonneg _)]
            _ = P t := Real.sq_sqrt (galerkinPalinstrophy_nonneg33 K u t)
        have hrs_eq : (r * s ^ 3) ^ 4 = (ε + Ω t) * P t := by
          calc
            (r * s ^ 3) ^ 4 = r ^ 4 * (s ^ 4) ^ 3 := by ring
            _ = (ν ^ 3 * P t / (ε + Ω t) ^ 2) * ((ε + Ω t) / ν) ^ 3 := by rw [hr4, hs4]
            _ = (ε + Ω t) * P t := by
                field_simp [hν.ne', (hdenom_pos t).ne']
        have hΩP_le : Ω t * P t ≤ (ε + Ω t) * P t :=
          mul_le_mul_of_nonneg_right (by linarith) (galerkinPalinstrophy_nonneg33 K u t)
        calc
          (W t) ^ 4 ≤ (Real.sqrt (Real.sqrt (Ω t)) * Real.sqrt (Real.sqrt (P t))) ^ 4 := hpow4
          _ = (Real.sqrt (Real.sqrt (Ω t))) ^ 4 * (Real.sqrt (Real.sqrt (P t))) ^ 4 := by ring
          _ = Ω t * P t := by rw [hΩ_sq4, hP_sq4]
          _ ≤ (ε + Ω t) * P t := hΩP_le
          _ = (r * s ^ 3) ^ 4 := hrs_eq.symm
      have hW_le_rs : W t ≤ r * s ^ 3 := by
        by_contra hlt
        push Not at hlt
        have hp := pow_lt_pow_left₀ hlt (mul_nonneg hr_nn (pow_nonneg hs_nn 3)) (by norm_num : 4 ≠ 0)
        linarith
      have hsos : 0 ≤ r ^ 4 + 3 * s ^ 4 - 4 * (r * s ^ 3) := by
        have hid : r ^ 4 + 3 * s ^ 4 - 4 * (r * s ^ 3) =
            (r - s) ^ 2 * (r ^ 2 + 2 * r * s + 3 * s ^ 2) := by ring
        rw [hid]
        positivity
      rw [hr4, hs4] at hsos
      have heq_rhs :
          (3 / (4 * ν)) * ε + (3 / (4 * ν)) * Ω t + (ν ^ 2 / 4) * (ν * (P t / (ε + Ω t) ^ 2)) =
            (ν ^ 3 * P t / (ε + Ω t) ^ 2 + 3 * ((ε + Ω t) / ν)) / 4 := by
        field_simp [hν.ne', (hdenom_pos t).ne']
        ring
      linarith
    have hmono := intervalIntegral.integral_mono_on (μ := volume) hT
      (hW_cont.intervalIntegrable 0 T) (hR_cont.intervalIntegrable 0 T) hpoint
    have hint1 : IntervalIntegrable (fun t => (3 / (4 * ν)) * ε + (3 / (4 * ν)) * Ω t) volume 0 T :=
      (continuous_const.add (continuous_const.mul hΩ_cont)).intervalIntegrable 0 T
    have hint2 : IntervalIntegrable (fun t => (ν ^ 2 / 4) * (ν * (P t / (ε + Ω t) ^ 2))) volume 0 T :=
      (continuous_const.mul (continuous_const.mul hQ_cont)).intervalIntegrable 0 T
    have hint_c : IntervalIntegrable (fun _ : ℝ => (3 / (4 * ν)) * ε) volume 0 T :=
      continuous_const.intervalIntegrable 0 T
    have hint_Ω34 : IntervalIntegrable (fun t => (3 / (4 * ν)) * Ω t) volume 0 T :=
      (continuous_const.mul hΩ_cont).intervalIntegrable 0 T
    rw [intervalIntegral.integral_add hint1 hint2,
      intervalIntegral.integral_add hint_c hint_Ω34,
      intervalIntegral.integral_const, smul_eq_mul, sub_zero,
      intervalIntegral.integral_const_mul,
      intervalIntegral.integral_const_mul (ν ^ 2 / 4) (fun t => ν * (P t / (ε + Ω t) ^ 2)),
      intervalIntegral.integral_const_mul ν (fun t => P t / (ε + Ω t) ^ 2)] at hmono
    have hbud := step33_inv_enstrophy_palinstrophy_budget K h0 ν hν u hsol hT hε
    have hW0_nn : 0 ≤ 1 / (ε + Ω 0) :=
      div_nonneg zero_le_one (add_pos_of_pos_of_nonneg hε (galerkinEnstrophy_nonneg33 K u 0)).le
    have hWT_le : 1 / (ε + Ω T) ≤ 1 / ε :=
      one_div_le_one_div_of_le hε (by linarith [galerkinEnstrophy_nonneg33 K u T])
    have hE_le : (27 / (16 * ν ^ 4)) * (E 0 - E T) ≤ (27 / (16 * ν ^ 4)) * E 0 :=
      mul_le_mul_of_nonneg_left (sub_le_self _ (galerkinEnergy_nonneg33 K u T)) (by positivity)
    have hQ_bound : ν * ∫ t in (0 : ℝ)..T, P t / (ε + Ω t) ^ 2 ≤
        1 / ε + (27 / (16 * ν ^ 4)) * E 0 := by linarith
    have hQ_mul := mul_le_mul_of_nonneg_left hQ_bound (by positivity : (0 : ℝ) ≤ ν ^ 2 / 4)
    have hdiss := (step29_leray_hopf_energy_equality_and_bound K ν T u hsol hν.le hT).2.2
    have hΩ_int_le : (3 / (4 * ν)) * ∫ t in (0 : ℝ)..T, Ω t ≤ (3 / (4 * ν ^ 2)) * E 0 := by
      have hdiv : ∫ t in (0 : ℝ)..T, Ω t ≤ E 0 / ν := (le_div_iff₀ hν).mpr (by linarith [hdiss])
      have hm := mul_le_mul_of_nonneg_left hdiv (by positivity : (0 : ℝ) ≤ 3 / (4 * ν))
      have heq : (3 / (4 * ν)) * (E 0 / ν) = (3 / (4 * ν ^ 2)) * E 0 := by
        field_simp [hν.ne']
      linarith
    have hcomb :
        (ν ^ 2 / 4) * (1 / ε + (27 / (16 * ν ^ 4)) * E 0) + (3 / (4 * ν ^ 2)) * E 0 =
          ν ^ 2 / (4 * ε) + (75 / (64 * ν ^ 2)) * E 0 := by
      field_simp [hν.ne', hε.ne']
      ring
    linarith
  have hpart3 : ∀ T ≥ 0,
      ∫ t in (0 : ℝ)..T, W t ≤ Real.sqrt (ν * T) + (75 / (64 * ν ^ 2)) * E 0 := by
    intro T hT
    by_cases hT0 : T = 0
    · subst hT0
      simp only [intervalIntegral.integral_same, mul_zero, Real.sqrt_zero, zero_add]
      exact mul_nonneg (by positivity) (galerkinEnergy_nonneg33 K u 0)
    · have hT_pos : 0 < T := lt_of_le_of_ne hT (Ne.symm hT0)
      let ε : ℝ := ν * Real.sqrt (ν / T)
      have hε_pos : 0 < ε := mul_pos hν (Real.sqrt_pos.mpr (div_pos hν hT_pos))
      have hbound := hpart2 T hT ε hε_pos
      have hopt : (3 / (4 * ν)) * ε * T + ν ^ 2 / (4 * ε) = Real.sqrt (ν * T) := by
        dsimp only [ε]
        have hsqrt_ne : Real.sqrt (ν / T) ≠ 0 := (Real.sqrt_pos.mpr (div_pos hν hT_pos)).ne'
        have hsqrt_prod : T * Real.sqrt (ν / T) = Real.sqrt (ν * T) := by
          calc
            T * Real.sqrt (ν / T) = Real.sqrt (T ^ 2) * Real.sqrt (ν / T) := by
              rw [Real.sqrt_sq hT]
            _ = Real.sqrt (T ^ 2 * (ν / T)) := (Real.sqrt_mul (sq_nonneg T) _).symm
            _ = Real.sqrt (ν * T) := by congr 1; field_simp [hT_pos.ne']
        have hdiv_prod : ν / Real.sqrt (ν / T) = Real.sqrt (ν * T) := by
          have h1 : (ν / Real.sqrt (ν / T)) * Real.sqrt (ν / T) = Real.sqrt (ν * T) * Real.sqrt (ν / T) := by
            calc
              (ν / Real.sqrt (ν / T)) * Real.sqrt (ν / T) = ν := div_mul_cancel₀ ν hsqrt_ne
              _ = Real.sqrt (ν * T * (ν / T)) := by
                  rw [show ν * T * (ν / T) = ν ^ 2 by field_simp [hT_pos.ne'], Real.sqrt_sq hν.le]
              _ = Real.sqrt (ν * T) * Real.sqrt (ν / T) := Real.sqrt_mul (mul_nonneg hν.le hT) _
          exact mul_right_cancel₀ hsqrt_ne h1
        calc
          (3 / (4 * ν)) * (ν * Real.sqrt (ν / T)) * T + ν ^ 2 / (4 * (ν * Real.sqrt (ν / T)))
              = (3 / 4 : ℝ) * (T * Real.sqrt (ν / T)) + (1 / 4 : ℝ) * (ν / Real.sqrt (ν / T)) := by
                field_simp [hν.ne', hsqrt_ne]
          _ = (3 / 4 : ℝ) * Real.sqrt (ν * T) + (1 / 4 : ℝ) * Real.sqrt (ν * T) := by
                rw [hsqrt_prod, hdiv_prod]
          _ = Real.sqrt (ν * T) := by ring
      linarith
  refine ⟨hpart1, hpart2, hpart3, ?_⟩
  intro T hT
  obtain ⟨t₀, ht₀, hΩt₀, htail⟩ := poincare_half_threshold_exit33 K h0 ν hν u hsol
  have hhead : ∀ t ∈ Set.Icc (0 : ℝ) (8 * E 0 / (Real.pi ^ 4 * ν ^ 3)),
      ∫ s in (0 : ℝ)..t, W s ≤ 1 / 4 + (6 / Real.pi ^ 4 + 75 / 64) * (E 0 / ν ^ 2) := by
    intro t ht
    have h2 := hpart2 t ht.1 (ν ^ 2) (pow_pos hν 2)
    have hεT : (3 / (4 * ν)) * ν ^ 2 * t ≤ (6 / Real.pi ^ 4) * (E 0 / ν ^ 2) := by
      have hm := mul_le_mul_of_nonneg_left ht.2 (by positivity : (0 : ℝ) ≤ (3 / (4 * ν)) * ν ^ 2)
      have heq : (3 / (4 * ν)) * ν ^ 2 * (8 * E 0 / (Real.pi ^ 4 * ν ^ 3)) =
          (6 / Real.pi ^ 4) * (E 0 / ν ^ 2) := by
        field_simp [hν.ne', Real.pi_ne_zero]
        ring
      linarith
    have hν2 : ν ^ 2 / (4 * ν ^ 2) = 1 / 4 := by field_simp [hν.ne']
    have hE75 : (75 / (64 * ν ^ 2)) * E 0 = (75 / 64 : ℝ) * (E 0 / ν ^ 2) := by ring
    linarith
  by_cases hTt₀ : T ≤ t₀
  · have hT_in : T ∈ Set.Icc (0 : ℝ) (8 * E 0 / (Real.pi ^ 4 * ν ^ 3)) :=
      ⟨hT, le_trans hTt₀ ht₀.2⟩
    have hh := hhead T hT_in
    have hc : (1 / 4 : ℝ) ≤ (13 + Real.pi ^ 2) / 16 := by
      have hpi2 : 0 ≤ Real.pi ^ 2 := sq_nonneg _
      linarith
    linarith
  · have ht₀T : t₀ ≤ T := le_of_not_ge hTt₀
    have hh := hhead t₀ ht₀
    have hsplit : ∫ s in (0 : ℝ)..T, W s =
        (∫ s in (0 : ℝ)..t₀, W s) + ∫ s in t₀..T, W s :=
      (intervalIntegral.integral_add_adjacent_intervals
        (hW_cont.intervalIntegrable 0 t₀) (hW_cont.intervalIntegrable t₀ T)).symm
    have hP_cont := continuous_galerkinPalinstrophy33 K ν u hsol
    have hexp_cont : Continuous (fun s => Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) :=
      Real.continuous_exp.comp (continuous_const.mul (continuous_id.sub continuous_const))
    have hR_cont : Continuous (fun s =>
        (1 / (4 * Real.pi ^ 2 * ν)) * P s +
          (3 * Real.pi ^ 2 * ν / 8) * Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) :=
      (continuous_const.mul hP_cont).add (continuous_const.mul hexp_cont)
    have hpoint_tail : ∀ s ∈ Set.Icc t₀ T,
        W s ≤ (1 / (4 * Real.pi ^ 2 * ν)) * P s +
          (3 * Real.pi ^ 2 * ν / 8) * Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)) := by
      intro s hs
      have haw := (step32_agmon_wiener_constant_one_bound K h0 (u s) (hsol.divFree s)).1
      have hΩ_eq : galerkinEnstrophy K (fun _ => u s) 0 = Ω s := rfl
      have hP_eq : galerkinPalinstrophy K (fun _ => u s) 0 = P s := rfl
      rw [hΩ_eq, hP_eq] at haw
      let r : ℝ := Real.sqrt (Real.sqrt (P s / (Real.pi ^ 2 * ν)))
      let sc : ℝ := Real.sqrt (Real.sqrt
        ((Real.pi ^ 2 * ν / 2) * Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))))
      have hr_nn : 0 ≤ r := Real.sqrt_nonneg _
      have hsc_nn : 0 ≤ sc := Real.sqrt_nonneg _
      have hr4 : r ^ 4 = P s / (Real.pi ^ 2 * ν) := by
        dsimp only [r]
        have hnn : 0 ≤ P s / (Real.pi ^ 2 * ν) :=
          div_nonneg (galerkinPalinstrophy_nonneg33 K u s) (by positivity)
        calc
          (Real.sqrt (Real.sqrt (P s / (Real.pi ^ 2 * ν)))) ^ 4
              = ((Real.sqrt (Real.sqrt (P s / (Real.pi ^ 2 * ν)))) ^ 2) ^ 2 := by ring
          _ = (Real.sqrt (P s / (Real.pi ^ 2 * ν))) ^ 2 := by rw [Real.sq_sqrt (Real.sqrt_nonneg _)]
          _ = P s / (Real.pi ^ 2 * ν) := Real.sq_sqrt hnn
      have hsc4 : sc ^ 4 =
          (Real.pi ^ 2 * ν / 2) * Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)) := by
        dsimp only [sc]
        have hnn : 0 ≤ (Real.pi ^ 2 * ν / 2) * Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)) :=
          mul_nonneg (by positivity) (Real.exp_pos _).le
        calc
          (Real.sqrt (Real.sqrt _)) ^ 4 = ((Real.sqrt (Real.sqrt _)) ^ 2) ^ 2 := by ring
          _ = (Real.sqrt _) ^ 2 := by rw [Real.sq_sqrt (Real.sqrt_nonneg _)]
          _ = _ := Real.sq_sqrt hnn
      have hexp_cube :
          (Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) ^ 3 =
            Real.exp (-(2 * Real.pi ^ 2 * ν) * (s - t₀)) := by
        calc
          (Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) ^ 3
              = Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)) *
                  (Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)) *
                    Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) := by ring
          _ = Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀) +
                  (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀) +
                    -(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) := by
                rw [← Real.exp_add, ← Real.exp_add]
          _ = Real.exp (-(2 * Real.pi ^ 2 * ν) * (s - t₀)) := by congr 1; ring
      have hrs_eq : (r * sc ^ 3) ^ 4 =
          P s * ((Real.pi ^ 4 / 8) * ν ^ 2 * Real.exp (-(2 * Real.pi ^ 2 * ν) * (s - t₀))) := by
        calc
          (r * sc ^ 3) ^ 4 = r ^ 4 * (sc ^ 4) ^ 3 := by ring
          _ = (P s / (Real.pi ^ 2 * ν)) *
                ((Real.pi ^ 2 * ν / 2) ^ 3 *
                  (Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) ^ 3) := by
                rw [hr4, hsc4, mul_pow]
          _ = P s * ((Real.pi ^ 4 / 8) * ν ^ 2 * Real.exp (-(2 * Real.pi ^ 2 * ν) * (s - t₀))) := by
                rw [hexp_cube]
                field_simp [Real.pi_ne_zero, hν.ne']
                ring
      have hΩs_le : Ω s ≤ (Real.pi ^ 4 / 8) * ν ^ 2 * Real.exp (-(2 * Real.pi ^ 2 * ν) * (s - t₀)) := by
        have hd := (htail s hs.1).2.1
        have hm := mul_le_mul_of_nonneg_right hΩt₀ (Real.exp_pos (-(2 * Real.pi ^ 2 * ν) * (s - t₀))).le
        exact le_trans hd hm
      have hW_pow4 : (W s) ^ 4 ≤ (r * sc ^ 3) ^ 4 := by
        have hW_le : W s ≤ Real.sqrt (Real.sqrt (Ω s)) * Real.sqrt (Real.sqrt (P s)) := haw
        have hpow4 := pow_le_pow_left₀ (galerkinWienerNorm_nonneg33 K u s) hW_le 4
        have hΩ_sq4 : (Real.sqrt (Real.sqrt (Ω s))) ^ 4 = Ω s := by
          calc
            (Real.sqrt (Real.sqrt (Ω s))) ^ 4 = ((Real.sqrt (Real.sqrt (Ω s))) ^ 2) ^ 2 := by ring
            _ = (Real.sqrt (Ω s)) ^ 2 := by rw [Real.sq_sqrt (Real.sqrt_nonneg _)]
            _ = Ω s := Real.sq_sqrt (galerkinEnstrophy_nonneg33 K u s)
        have hP_sq4 : (Real.sqrt (Real.sqrt (P s))) ^ 4 = P s := by
          calc
            (Real.sqrt (Real.sqrt (P s))) ^ 4 = ((Real.sqrt (Real.sqrt (P s))) ^ 2) ^ 2 := by ring
            _ = (Real.sqrt (P s)) ^ 2 := by rw [Real.sq_sqrt (Real.sqrt_nonneg _)]
            _ = P s := Real.sq_sqrt (galerkinPalinstrophy_nonneg33 K u s)
        have hprod_le : P s * Ω s ≤
            P s * ((Real.pi ^ 4 / 8) * ν ^ 2 * Real.exp (-(2 * Real.pi ^ 2 * ν) * (s - t₀))) :=
          mul_le_mul_of_nonneg_left hΩs_le (galerkinPalinstrophy_nonneg33 K u s)
        calc
          (W s) ^ 4 ≤ (Real.sqrt (Real.sqrt (Ω s)) * Real.sqrt (Real.sqrt (P s))) ^ 4 := hpow4
          _ = (Real.sqrt (Real.sqrt (Ω s))) ^ 4 * (Real.sqrt (Real.sqrt (P s))) ^ 4 := by ring
          _ = P s * Ω s := by rw [hΩ_sq4, hP_sq4, mul_comm]
          _ ≤ (r * sc ^ 3) ^ 4 := by rw [hrs_eq]; exact hprod_le
      have hW_le_rs : W s ≤ r * sc ^ 3 := by
        by_contra hlt
        push Not at hlt
        have hp := pow_lt_pow_left₀ hlt (mul_nonneg hr_nn (pow_nonneg hsc_nn 3)) (by norm_num : 4 ≠ 0)
        linarith
      have hsos : 0 ≤ r ^ 4 + 3 * sc ^ 4 - 4 * (r * sc ^ 3) := by
        have hid : r ^ 4 + 3 * sc ^ 4 - 4 * (r * sc ^ 3) =
            (r - sc) ^ 2 * (r ^ 2 + 2 * r * sc + 3 * sc ^ 2) := by ring
        rw [hid]
        positivity
      rw [hr4, hsc4] at hsos
      have heq_rhs :
          (1 / (4 * Real.pi ^ 2 * ν)) * P s +
              (3 * Real.pi ^ 2 * ν / 8) * Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)) =
            (P s / (Real.pi ^ 2 * ν) +
              3 * ((Real.pi ^ 2 * ν / 2) *
                Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)))) / 4 := by
        field_simp [Real.pi_ne_zero, hν.ne']
        ring
      linarith
    have hmono_tail := intervalIntegral.integral_mono_on (μ := volume) ht₀T
      (hW_cont.intervalIntegrable t₀ T) (hR_cont.intervalIntegrable t₀ T) hpoint_tail
    have hint_P_t : IntervalIntegrable (fun s => (1 / (4 * Real.pi ^ 2 * ν)) * P s) volume t₀ T :=
      (continuous_const.mul hP_cont).intervalIntegrable t₀ T
    have hint_e_t : IntervalIntegrable
        (fun s => (3 * Real.pi ^ 2 * ν / 8) * Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)))
        volume t₀ T :=
      (continuous_const.mul hexp_cont).intervalIntegrable t₀ T
    rw [intervalIntegral.integral_add hint_P_t hint_e_t,
      intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul] at hmono_tail
    have hP_tail_le : (1 / (4 * Real.pi ^ 2 * ν)) * ∫ s in t₀..T, P s ≤ Real.pi ^ 2 / 16 := by
      have hpal := (htail T ht₀T).2.2.1
      have hP_le_Ω : ∫ s in t₀..T, P s ≤ (2 / ν) * Ω t₀ := by
        have h1 : (1 / 2 : ℝ) * ν * ∫ s in t₀..T, P s ≤ Ω t₀ := hpal
        have hm := mul_le_mul_of_nonneg_left h1 (by positivity : (0 : ℝ) ≤ 2 / ν)
        have hlhs : (2 / ν) * ((1 / 2 : ℝ) * ν * ∫ s in t₀..T, P s) = ∫ s in t₀..T, P s := by
          field_simp [hν.ne']
        linarith
      have hP_le_pi : ∫ s in t₀..T, P s ≤ (Real.pi ^ 4 / 4) * ν := by
        have hm := mul_le_mul_of_nonneg_left hΩt₀ (by positivity : (0 : ℝ) ≤ 2 / ν)
        have heq : (2 / ν) * ((Real.pi ^ 4 / 8) * ν ^ 2) = (Real.pi ^ 4 / 4) * ν := by
          field_simp [hν.ne']
          ring
        linarith
      have hm := mul_le_mul_of_nonneg_left hP_le_pi (by positivity : (0 : ℝ) ≤ 1 / (4 * Real.pi ^ 2 * ν))
      have heq : (1 / (4 * Real.pi ^ 2 * ν)) * ((Real.pi ^ 4 / 4) * ν) = Real.pi ^ 2 / 16 := by
        field_simp [Real.pi_ne_zero, hν.ne']
        ring
      linarith
    have hexp_tail_le :
        (3 * Real.pi ^ 2 * ν / 8) * ∫ s in t₀..T, Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)) ≤
          9 / 16 := by
      let F : ℝ → ℝ := fun s =>
        -(9 / 16 : ℝ) * Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))
      have hF_deriv : ∀ s : ℝ,
          HasDerivAt F
            ((3 * Real.pi ^ 2 * ν / 8) * Real.exp (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) s := by
        intro s
        have harg : HasDerivAt (fun r => -(2 / 3 : ℝ) * Real.pi ^ 2 * ν * (r - t₀))
            (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν) s := by
          have h := ((hasDerivAt_id s).sub_const t₀).const_mul (-(2 / 3 : ℝ) * Real.pi ^ 2 * ν)
          simpa using h
        have hm := harg.exp.const_mul (-(9 / 16 : ℝ))
        convert hm using 1
        ring
      have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
        (fun s _ => hF_deriv s) hint_e_t
      rw [intervalIntegral.integral_const_mul] at hftc
      have hF0 : F t₀ = -(9 / 16 : ℝ) := by dsimp only [F]; simp
      have hFT_le : F T ≤ 0 := by
        dsimp only [F]
        exact mul_nonpos_of_nonpos_of_nonneg (by norm_num) (Real.exp_pos _).le
      linarith
    have hsum_const : 1 / 4 + Real.pi ^ 2 / 16 + 9 / 16 = (13 + Real.pi ^ 2) / 16 := by ring
    linarith

/-- **Unconditional Large-Data Global `L^{2/3}_t H^2_x` Palinstrophy Bound (Uniform in `K`)**:
for ANY arbitrarily large Galerkin solution:
1. Finite-time regularized bound `(2/3) ε T + ν³/(3ε) + (59/(48ν)) E(0)`,
2. Optimal finite-time bound `ν √(ν T) + (59/(48ν)) E(0)`, and
3. Truly `T`-independent global `[0, ∞)` bound `(1/3 + π²/6 + 4/(3π)) ν + (16/(3π⁴) + 59/48) (E(0)/ν)`. -/
theorem step33_unconditional_large_data_global_L23_H2_palinstrophy
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    (∀ T ≥ 0, ∀ ε > 0,
      ∫ t in (0 : ℝ)..T, (ν ^ 4 * galerkinPalinstrophy K u t) ^ (1 / 3 : ℝ) ≤
        (2 / 3 : ℝ) * ε * T + ν ^ 3 / (3 * ε) +
          (59 / (48 * ν)) * galerkinEnergy K u 0) ∧
    (∀ T ≥ 0,
      ∫ t in (0 : ℝ)..T, (ν ^ 4 * galerkinPalinstrophy K u t) ^ (1 / 3 : ℝ) ≤
        ν * Real.sqrt (ν * T) + (59 / (48 * ν)) * galerkinEnergy K u 0) ∧
    (∀ T ≥ 0,
      ∫ t in (0 : ℝ)..T, (ν ^ 4 * galerkinPalinstrophy K u t) ^ (1 / 3 : ℝ) ≤
        (1 / 3 + Real.pi ^ 2 / 6 + 4 / (3 * Real.pi)) * ν +
          (16 / (3 * Real.pi ^ 4) + 59 / 48) * (galerkinEnergy K u 0 / ν)) := by
  set E := galerkinEnergy K u
  set Ω := galerkinEnstrophy K u
  set P := galerkinPalinstrophy K u
  have hP_cont := continuous_galerkinPalinstrophy33 K ν u hsol
  have hΩ_cont := continuous_galerkinEnstrophy33 K ν u hsol
  have hrpow_cont : Continuous (fun t => (ν ^ 4 * P t) ^ (1 / 3 : ℝ)) :=
    (continuous_const.mul hP_cont).rpow_const (fun _ => Or.inr (by norm_num))
  have hpart1 : ∀ T ≥ 0, ∀ ε > 0,
      ∫ t in (0 : ℝ)..T, (ν ^ 4 * P t) ^ (1 / 3 : ℝ) ≤
        (2 / 3 : ℝ) * ε * T + ν ^ 3 / (3 * ε) + (59 / (48 * ν)) * E 0 := by
    intro T hT ε hε
    have hdenom_pos : ∀ t : ℝ, 0 < ε + Ω t := fun t =>
      add_pos_of_pos_of_nonneg hε (galerkinEnstrophy_nonneg33 K u t)
    have hdenom_cont : Continuous (fun t => ε + Ω t) := continuous_const.add hΩ_cont
    have hQ_cont : Continuous (fun t => P t / (ε + Ω t) ^ 2) :=
      hP_cont.div (hdenom_cont.pow 2) fun t => pow_ne_zero 2 (hdenom_pos t).ne'
    have hR_cont : Continuous (fun t => (2 / 3 : ℝ) * ε + (2 / 3 : ℝ) * Ω t +
        (ν ^ 3 / 3) * (ν * (P t / (ε + Ω t) ^ 2))) :=
      (continuous_const.add (continuous_const.mul hΩ_cont)).add
        (continuous_const.mul (continuous_const.mul hQ_cont))
    have hpoint : ∀ t ∈ Set.Icc (0 : ℝ) T,
        (ν ^ 4 * P t) ^ (1 / 3 : ℝ) ≤
          (2 / 3 : ℝ) * ε + (2 / 3 : ℝ) * Ω t + (ν ^ 3 / 3) * (ν * (P t / (ε + Ω t) ^ 2)) := by
      intro t _
      let a : ℝ := (ν ^ 4 * P t / (ε + Ω t) ^ 2) ^ (1 / 3 : ℝ)
      let b : ℝ := (ε + Ω t) ^ (1 / 3 : ℝ)
      have ha_nn : 0 ≤ a := Real.rpow_nonneg
        (div_nonneg (mul_nonneg (by positivity) (galerkinPalinstrophy_nonneg33 K u t)) (sq_nonneg _)) _
      have hb_nn : 0 ≤ b := Real.rpow_nonneg (hdenom_pos t).le _
      have ha3 : a ^ 3 = ν ^ 4 * P t / (ε + Ω t) ^ 2 :=
        rpow_one_third_cubed33
          (div_nonneg (mul_nonneg (by positivity) (galerkinPalinstrophy_nonneg33 K u t)) (sq_nonneg _))
      have hb3 : b ^ 3 = ε + Ω t :=
        rpow_one_third_cubed33 (hdenom_pos t).le
      have hL3 : ((ν ^ 4 * P t) ^ (1 / 3 : ℝ)) ^ 3 = ν ^ 4 * P t :=
        rpow_one_third_cubed33 (mul_nonneg (by positivity) (galerkinPalinstrophy_nonneg33 K u t))
      have hpow_eq : (a * b ^ 2) ^ 3 = ((ν ^ 4 * P t) ^ (1 / 3 : ℝ)) ^ 3 := by
        calc
          (a * b ^ 2) ^ 3 = a ^ 3 * (b ^ 3) ^ 2 := by ring
          _ = (ν ^ 4 * P t / (ε + Ω t) ^ 2) * (ε + Ω t) ^ 2 := by rw [ha3, hb3]
          _ = ν ^ 4 * P t := by field_simp [(hdenom_pos t).ne']
          _ = ((ν ^ 4 * P t) ^ (1 / 3 : ℝ)) ^ 3 := hL3.symm
      have hab_eq : a * b ^ 2 = (ν ^ 4 * P t) ^ (1 / 3 : ℝ) :=
        (Odd.strictMono_pow (by decide : Odd 3)).injective hpow_eq
      have hsos : 0 ≤ a ^ 3 + 2 * b ^ 3 - 3 * (a * b ^ 2) := by
        have hid : a ^ 3 + 2 * b ^ 3 - 3 * (a * b ^ 2) = (a - b) ^ 2 * (a + 2 * b) := by ring
        rw [hid]
        positivity
      rw [ha3, hb3, hab_eq] at hsos
      have heq_rhs :
          (2 / 3 : ℝ) * ε + (2 / 3 : ℝ) * Ω t + (ν ^ 3 / 3) * (ν * (P t / (ε + Ω t) ^ 2)) =
            (ν ^ 4 * P t / (ε + Ω t) ^ 2 + 2 * (ε + Ω t)) / 3 := by
        ring
      linarith
    have hmono := intervalIntegral.integral_mono_on (μ := volume) hT
      (hrpow_cont.intervalIntegrable 0 T) (hR_cont.intervalIntegrable 0 T) hpoint
    have hint1 : IntervalIntegrable (fun t => (2 / 3 : ℝ) * ε + (2 / 3 : ℝ) * Ω t) volume 0 T :=
      (continuous_const.add (continuous_const.mul hΩ_cont)).intervalIntegrable 0 T
    have hint2 : IntervalIntegrable (fun t => (ν ^ 3 / 3) * (ν * (P t / (ε + Ω t) ^ 2))) volume 0 T :=
      (continuous_const.mul (continuous_const.mul hQ_cont)).intervalIntegrable 0 T
    have hint_c : IntervalIntegrable (fun _ : ℝ => (2 / 3 : ℝ) * ε) volume 0 T :=
      continuous_const.intervalIntegrable 0 T
    have hint_Ω23 : IntervalIntegrable (fun t => (2 / 3 : ℝ) * Ω t) volume 0 T :=
      (continuous_const.mul hΩ_cont).intervalIntegrable 0 T
    rw [intervalIntegral.integral_add hint1 hint2,
      intervalIntegral.integral_add hint_c hint_Ω23,
      intervalIntegral.integral_const, smul_eq_mul, sub_zero,
      intervalIntegral.integral_const_mul,
      intervalIntegral.integral_const_mul (ν ^ 3 / 3) (fun t => ν * (P t / (ε + Ω t) ^ 2)),
      intervalIntegral.integral_const_mul ν (fun t => P t / (ε + Ω t) ^ 2)] at hmono
    have hbud := step33_inv_enstrophy_palinstrophy_budget K h0 ν hν u hsol hT hε
    have hW0_nn : 0 ≤ 1 / (ε + Ω 0) :=
      div_nonneg zero_le_one (add_pos_of_pos_of_nonneg hε (galerkinEnstrophy_nonneg33 K u 0)).le
    have hWT_le : 1 / (ε + Ω T) ≤ 1 / ε :=
      one_div_le_one_div_of_le hε (by linarith [galerkinEnstrophy_nonneg33 K u T])
    have hE_le : (27 / (16 * ν ^ 4)) * (E 0 - E T) ≤ (27 / (16 * ν ^ 4)) * E 0 :=
      mul_le_mul_of_nonneg_left (sub_le_self _ (galerkinEnergy_nonneg33 K u T)) (by positivity)
    have hQ_bound : ν * ∫ t in (0 : ℝ)..T, P t / (ε + Ω t) ^ 2 ≤
        1 / ε + (27 / (16 * ν ^ 4)) * E 0 := by linarith
    have hQ_mul := mul_le_mul_of_nonneg_left hQ_bound (by positivity : (0 : ℝ) ≤ ν ^ 3 / 3)
    have hdiss := (step29_leray_hopf_energy_equality_and_bound K ν T u hsol hν.le hT).2.2
    have hΩ_int_le : (2 / 3 : ℝ) * ∫ t in (0 : ℝ)..T, Ω t ≤ (2 / (3 * ν)) * E 0 := by
      have hdiv : ∫ t in (0 : ℝ)..T, Ω t ≤ E 0 / ν := (le_div_iff₀ hν).mpr (by linarith [hdiss])
      have hm := mul_le_mul_of_nonneg_left hdiv (by norm_num : (0 : ℝ) ≤ 2 / 3)
      have heq : (2 / 3 : ℝ) * (E 0 / ν) = (2 / (3 * ν)) * E 0 := by
        field_simp [hν.ne']
      linarith
    have hcomb :
        (ν ^ 3 / 3) * (1 / ε + (27 / (16 * ν ^ 4)) * E 0) + (2 / (3 * ν)) * E 0 =
          ν ^ 3 / (3 * ε) + (59 / (48 * ν)) * E 0 := by
      field_simp [hν.ne', hε.ne']
      ring
    linarith
  have hpart2 : ∀ T ≥ 0,
      ∫ t in (0 : ℝ)..T, (ν ^ 4 * P t) ^ (1 / 3 : ℝ) ≤
        ν * Real.sqrt (ν * T) + (59 / (48 * ν)) * E 0 := by
    intro T hT
    by_cases hT0 : T = 0
    · subst hT0
      simp only [intervalIntegral.integral_same, mul_zero, Real.sqrt_zero, zero_add]
      exact mul_nonneg (by positivity) (galerkinEnergy_nonneg33 K u 0)
    · have hT_pos : 0 < T := lt_of_le_of_ne hT (Ne.symm hT0)
      let ε : ℝ := ν * Real.sqrt (ν / T)
      have hε_pos : 0 < ε := mul_pos hν (Real.sqrt_pos.mpr (div_pos hν hT_pos))
      have hbound := hpart1 T hT ε hε_pos
      have hopt : (2 / 3 : ℝ) * ε * T + ν ^ 3 / (3 * ε) = ν * Real.sqrt (ν * T) := by
        dsimp only [ε]
        have hsqrt_ne : Real.sqrt (ν / T) ≠ 0 := (Real.sqrt_pos.mpr (div_pos hν hT_pos)).ne'
        have hsqrt_prod : T * Real.sqrt (ν / T) = Real.sqrt (ν * T) := by
          calc
            T * Real.sqrt (ν / T) = Real.sqrt (T ^ 2) * Real.sqrt (ν / T) := by
              rw [Real.sqrt_sq hT]
            _ = Real.sqrt (T ^ 2 * (ν / T)) := (Real.sqrt_mul (sq_nonneg T) _).symm
            _ = Real.sqrt (ν * T) := by congr 1; field_simp [hT_pos.ne']
        have hdiv_prod : ν / Real.sqrt (ν / T) = Real.sqrt (ν * T) := by
          have h1 : (ν / Real.sqrt (ν / T)) * Real.sqrt (ν / T) = Real.sqrt (ν * T) * Real.sqrt (ν / T) := by
            calc
              (ν / Real.sqrt (ν / T)) * Real.sqrt (ν / T) = ν := div_mul_cancel₀ ν hsqrt_ne
              _ = Real.sqrt (ν * T * (ν / T)) := by
                  rw [show ν * T * (ν / T) = ν ^ 2 by field_simp [hT_pos.ne'], Real.sqrt_sq hν.le]
              _ = Real.sqrt (ν * T) * Real.sqrt (ν / T) := Real.sqrt_mul (mul_nonneg hν.le hT) _
          exact mul_right_cancel₀ hsqrt_ne h1
        calc
          (2 / 3 : ℝ) * (ν * Real.sqrt (ν / T)) * T + ν ^ 3 / (3 * (ν * Real.sqrt (ν / T)))
              = (2 / 3 : ℝ) * ν * (T * Real.sqrt (ν / T)) + (1 / 3 : ℝ) * ν * (ν / Real.sqrt (ν / T)) := by
                field_simp [hν.ne', hsqrt_ne]
          _ = (2 / 3 : ℝ) * ν * Real.sqrt (ν * T) + (1 / 3 : ℝ) * ν * Real.sqrt (ν * T) := by
                rw [hsqrt_prod, hdiv_prod]
          _ = ν * Real.sqrt (ν * T) := by ring
      linarith
  refine ⟨hpart1, hpart2, ?_⟩
  intro T hT
  obtain ⟨t₀, ht₀, hΩt₀, htail⟩ := poincare_half_threshold_exit33 K h0 ν hν u hsol
  have hhead : ∀ t ∈ Set.Icc (0 : ℝ) (8 * E 0 / (Real.pi ^ 4 * ν ^ 3)),
      ∫ s in (0 : ℝ)..t, (ν ^ 4 * P s) ^ (1 / 3 : ℝ) ≤
        (1 / 3 : ℝ) * ν + (16 / (3 * Real.pi ^ 4) + 59 / 48) * (E 0 / ν) := by
    intro t ht
    have h1 := hpart1 t ht.1 (ν ^ 2) (pow_pos hν 2)
    have hεT : (2 / 3 : ℝ) * ν ^ 2 * t ≤ (16 / (3 * Real.pi ^ 4)) * (E 0 / ν) := by
      have hm := mul_le_mul_of_nonneg_left ht.2 (by positivity : (0 : ℝ) ≤ (2 / 3 : ℝ) * ν ^ 2)
      have heq : (2 / 3 : ℝ) * ν ^ 2 * (8 * E 0 / (Real.pi ^ 4 * ν ^ 3)) =
          (16 / (3 * Real.pi ^ 4)) * (E 0 / ν) := by
        field_simp [hν.ne', Real.pi_ne_zero]
        ring
      linarith
    have hν3 : ν ^ 3 / (3 * ν ^ 2) = (1 / 3 : ℝ) * ν := by
      field_simp [hν.ne']
    have hE59 : (59 / (48 * ν)) * E 0 = (59 / 48 : ℝ) * (E 0 / ν) := by ring
    linarith
  by_cases hTt₀ : T ≤ t₀
  · have hh := hhead T ⟨hT, le_trans hTt₀ ht₀.2⟩
    have hc : (0 : ℝ) ≤ (Real.pi ^ 2 / 6 + 4 / (3 * Real.pi)) * ν := by positivity
    linarith
  · have ht₀T : t₀ ≤ T := le_of_not_ge hTt₀
    have hh := hhead t₀ ht₀
    have hsplit : ∫ s in (0 : ℝ)..T, (ν ^ 4 * P s) ^ (1 / 3 : ℝ) =
        (∫ s in (0 : ℝ)..t₀, (ν ^ 4 * P s) ^ (1 / 3 : ℝ)) +
          ∫ s in t₀..T, (ν ^ 4 * P s) ^ (1 / 3 : ℝ) :=
      (intervalIntegral.integral_add_adjacent_intervals
        (hrpow_cont.intervalIntegrable 0 t₀) (hrpow_cont.intervalIntegrable t₀ T)).symm
    have hexpP_cont : Continuous (fun s => Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * P s) :=
      (Real.continuous_exp.comp (continuous_const.mul (continuous_id.sub continuous_const))).mul hP_cont
    have hexp_half_cont : Continuous (fun s => Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) :=
      Real.continuous_exp.comp (continuous_const.mul (continuous_id.sub continuous_const))
    have hR_cont : Continuous (fun s =>
        (1 / (3 * Real.pi ^ 2)) * (Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * P s) +
          (2 / 3 : ℝ) * Real.pi * ν ^ 2 * Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) :=
      (continuous_const.mul hexpP_cont).add (continuous_const.mul hexp_half_cont)
    have hpoint_tail : ∀ s ∈ Set.Icc t₀ T,
        (ν ^ 4 * P s) ^ (1 / 3 : ℝ) ≤
          (1 / (3 * Real.pi ^ 2)) * (Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * P s) +
            (2 / 3 : ℝ) * Real.pi * ν ^ 2 * Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)) := by
      intro s _
      let a : ℝ := ((1 / Real.pi ^ 2) * Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * P s) ^ (1 / 3 : ℝ)
      let b : ℝ := (Real.pi * ν ^ 2 * Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) ^ (1 / 3 : ℝ)
      have ha_nn : 0 ≤ a := Real.rpow_nonneg
        (mul_nonneg (mul_nonneg (by positivity) (Real.exp_pos _).le) (galerkinPalinstrophy_nonneg33 K u s)) _
      have hb_nn : 0 ≤ b := Real.rpow_nonneg (mul_nonneg (by positivity) (Real.exp_pos _).le) _
      have ha3 : a ^ 3 = (1 / Real.pi ^ 2) * Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * P s :=
        rpow_one_third_cubed33
          (mul_nonneg (mul_nonneg (by positivity) (Real.exp_pos _).le) (galerkinPalinstrophy_nonneg33 K u s))
      have hb3 : b ^ 3 = Real.pi * ν ^ 2 * Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)) :=
        rpow_one_third_cubed33 (mul_nonneg (by positivity) (Real.exp_pos _).le)
      have hL3 : ((ν ^ 4 * P s) ^ (1 / 3 : ℝ)) ^ 3 = ν ^ 4 * P s :=
        rpow_one_third_cubed33 (mul_nonneg (by positivity) (galerkinPalinstrophy_nonneg33 K u s))
      have hexp_cancel :
          Real.exp (Real.pi ^ 2 * ν * (s - t₀)) *
              (Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) ^ 2 = 1 := by
        calc
          Real.exp (Real.pi ^ 2 * ν * (s - t₀)) *
                (Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) ^ 2
              = Real.exp (Real.pi ^ 2 * ν * (s - t₀)) *
                  (Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)) *
                    Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) := by ring
          _ = Real.exp (Real.pi ^ 2 * ν * (s - t₀) +
                  (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀) +
                    -(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) := by
                rw [← Real.exp_add, ← Real.exp_add]
          _ = Real.exp 0 := by congr 1; ring
          _ = 1 := Real.exp_zero
      have hpow_eq : (a * b ^ 2) ^ 3 = ((ν ^ 4 * P s) ^ (1 / 3 : ℝ)) ^ 3 := by
        calc
          (a * b ^ 2) ^ 3 = a ^ 3 * (b ^ 3) ^ 2 := by ring
          _ = ((1 / Real.pi ^ 2) * Real.pi ^ 2) * ν ^ 4 * P s *
                (Real.exp (Real.pi ^ 2 * ν * (s - t₀)) *
                  (Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) ^ 2) := by
                rw [ha3, hb3]; ring
          _ = ν ^ 4 * P s := by
                rw [hexp_cancel, mul_one]
                field_simp [Real.pi_ne_zero]
          _ = ((ν ^ 4 * P s) ^ (1 / 3 : ℝ)) ^ 3 := hL3.symm
      have hab_eq : a * b ^ 2 = (ν ^ 4 * P s) ^ (1 / 3 : ℝ) :=
        (Odd.strictMono_pow (by decide : Odd 3)).injective hpow_eq
      have hsos : 0 ≤ a ^ 3 + 2 * b ^ 3 - 3 * (a * b ^ 2) := by
        have hid : a ^ 3 + 2 * b ^ 3 - 3 * (a * b ^ 2) = (a - b) ^ 2 * (a + 2 * b) := by ring
        rw [hid]
        positivity
      rw [ha3, hb3, hab_eq] at hsos
      have heq_rhs :
          (1 / (3 * Real.pi ^ 2)) * (Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * P s) +
              (2 / 3 : ℝ) * Real.pi * ν ^ 2 * Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)) =
            ((1 / Real.pi ^ 2) * Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * P s +
              2 * (Real.pi * ν ^ 2 * Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)))) / 3 := by
        field_simp [Real.pi_ne_zero]
      linarith
    have hmono_tail := intervalIntegral.integral_mono_on (μ := volume) ht₀T
      (hrpow_cont.intervalIntegrable t₀ T) (hR_cont.intervalIntegrable t₀ T) hpoint_tail
    have hint_P_t : IntervalIntegrable
        (fun s => (1 / (3 * Real.pi ^ 2)) * (Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * P s))
        volume t₀ T :=
      (continuous_const.mul hexpP_cont).intervalIntegrable t₀ T
    have hint_e_t : IntervalIntegrable
        (fun s => (2 / 3 : ℝ) * Real.pi * ν ^ 2 * Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)))
        volume t₀ T :=
      (continuous_const.mul hexp_half_cont).intervalIntegrable t₀ T
    rw [intervalIntegral.integral_add hint_P_t hint_e_t,
      intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul] at hmono_tail
    have hP_tail_le :
        (1 / (3 * Real.pi ^ 2)) *
            ∫ s in t₀..T, Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * P s ≤
          (Real.pi ^ 2 / 6) * ν := by
      have hw := (htail T ht₀T).2.2.2
      have h1 : ∫ s in t₀..T, Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * P s ≤ (4 / ν) * Ω t₀ := by
        have hm := mul_le_mul_of_nonneg_left hw (by positivity : (0 : ℝ) ≤ 4 / ν)
        have hlhs : (4 / ν) * ((1 / 4 : ℝ) * ν *
              ∫ s in t₀..T, Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * P s) =
            ∫ s in t₀..T, Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * P s := by
          field_simp [hν.ne']
        linarith
      have h2 : ∫ s in t₀..T, Real.exp (Real.pi ^ 2 * ν * (s - t₀)) * P s ≤
          (Real.pi ^ 4 / 2) * ν := by
        have hm := mul_le_mul_of_nonneg_left hΩt₀ (by positivity : (0 : ℝ) ≤ 4 / ν)
        have heq : (4 / ν) * ((Real.pi ^ 4 / 8) * ν ^ 2) = (Real.pi ^ 4 / 2) * ν := by
          field_simp [hν.ne']
          ring
        linarith
      have hm := mul_le_mul_of_nonneg_left h2 (by positivity : (0 : ℝ) ≤ 1 / (3 * Real.pi ^ 2))
      have heq : (1 / (3 * Real.pi ^ 2)) * ((Real.pi ^ 4 / 2) * ν) = (Real.pi ^ 2 / 6) * ν := by
        field_simp [Real.pi_ne_zero]
        ring
      linarith
    have hexp_tail_le :
        (2 / 3 : ℝ) * Real.pi * ν ^ 2 *
            ∫ s in t₀..T, Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀)) ≤
          (4 / (3 * Real.pi)) * ν := by
      let F : ℝ → ℝ := fun s =>
        -(4 / (3 * Real.pi)) * ν * Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))
      have hF_deriv : ∀ s : ℝ,
          HasDerivAt F
            ((2 / 3 : ℝ) * Real.pi * ν ^ 2 *
              Real.exp (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (s - t₀))) s := by
        intro s
        have harg : HasDerivAt (fun r => -(1 / 2 : ℝ) * Real.pi ^ 2 * ν * (r - t₀))
            (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν) s := by
          have h := ((hasDerivAt_id s).sub_const t₀).const_mul (-(1 / 2 : ℝ) * Real.pi ^ 2 * ν)
          simpa using h
        have hm := harg.exp.const_mul (-(4 / (3 * Real.pi)) * ν)
        convert hm using 1
        field_simp [Real.pi_ne_zero]
        ring
      have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
        (fun s _ => hF_deriv s) hint_e_t
      rw [intervalIntegral.integral_const_mul] at hftc
      have hF0 : F t₀ = -(4 / (3 * Real.pi)) * ν := by dsimp only [F]; simp
      have hFT_le : F T ≤ 0 := by
        dsimp only [F]
        have hc_neg : -(4 / (3 * Real.pi)) * ν ≤ 0 :=
          mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (by positivity)) hν.le
        exact mul_nonpos_of_nonpos_of_nonneg hc_neg (Real.exp_pos _).le
      linarith
    have hsum_eq :
        (1 / 3 : ℝ) * ν + (Real.pi ^ 2 / 6) * ν + (4 / (3 * Real.pi)) * ν =
          (1 / 3 + Real.pi ^ 2 / 6 + 4 / (3 * Real.pi)) * ν := by ring
    linarith

/-- **`L^2_t H^1_x` Enstrophy Regularity Criterion (Uniform in `K`)**:
bounding `∫_0^T Ω(s)² ds` unconditionally controls `Ω(t)` and `ν ∫_0^T P(s) ds` uniformly in `K`. -/
theorem step33_L2_enstrophy_regularity_criterion
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    {T : ℝ} (hT : 0 ≤ T) :
    (∀ t ∈ Set.Icc (0 : ℝ) T,
      galerkinEnstrophy K u t ≤
        galerkinEnstrophy K u 0 *
          Real.exp ((27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..t, (galerkinEnstrophy K u s) ^ 2)) ∧
    (galerkinEnstrophy K u T + ν * ∫ s in (0 : ℝ)..T, galerkinPalinstrophy K u s ≤
      galerkinEnstrophy K u 0 *
        (1 + ((27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..T, (galerkinEnstrophy K u s) ^ 2) *
          Real.exp ((27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..T, (galerkinEnstrophy K u s) ^ 2))) := by
  set Ω := galerkinEnstrophy K u
  set P := galerkinPalinstrophy K u
  have hΩ_cont := continuous_galerkinEnstrophy33 K ν u hsol
  have hP_cont := continuous_galerkinPalinstrophy33 K ν u hsol
  have hS_cont := continuous_galerkinStretching33 K ν u hsol
  have hpart1 : ∀ t ∈ Set.Icc (0 : ℝ) T,
      Ω t ≤ Ω 0 * Real.exp ((27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..t, (Ω s) ^ 2) := by
    intro t ht
    have hr_cont : Continuous (fun s => (27 / (16 * ν ^ 3)) * (Ω s) ^ 2) :=
      continuous_const.mul (hΩ_cont.pow 2)
    have hgron := step29_smooth_gronwall_bound ht.1 Ω
      (fun s => -2 * ν * P s + 2 * galerkinEnstrophyStretching K u s)
      (fun s => (27 / (16 * ν ^ 3)) * (Ω s) ^ 2)
      hr_cont
      (fun s _ => step30_galerkin_enstrophy_exact_deriv K ν u hsol s)
      (fun s _ => by
        have hcubic := step32_large_data_enstrophy_cubic_differential_inequality K h0 ν hν u hsol s
        have hνP_nn : 0 ≤ ν * P s := mul_nonneg hν.le (galerkinPalinstrophy_nonneg33 K u s)
        have heq : (27 / (16 * ν ^ 3)) * (Ω s) ^ 3 = ((27 / (16 * ν ^ 3)) * (Ω s) ^ 2) * Ω s := by
          ring
        linarith)
    have hm : ∫ s in (0 : ℝ)..t, (27 / (16 * ν ^ 3)) * (Ω s) ^ 2 =
        (27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..t, (Ω s) ^ 2 :=
      intervalIntegral.integral_const_mul _ _
    rwa [hm] at hgron
  refine ⟨hpart1, ?_⟩
  have hΩ'_cont : Continuous (fun s => -2 * ν * P s + 2 * galerkinEnstrophyStretching K u s) :=
    (continuous_const.mul hP_cont).add (continuous_const.mul hS_cont)
  have hint_lhs : IntervalIntegrable
      (fun s => (-2 * ν * P s + 2 * galerkinEnstrophyStretching K u s) + ν * P s) volume 0 T :=
    (hΩ'_cont.add (continuous_const.mul hP_cont)).intervalIntegrable 0 T
  let K_exp : ℝ := Ω 0 * Real.exp ((27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..T, (Ω s) ^ 2)
  have hint_rhs : IntervalIntegrable (fun s => K_exp * ((27 / (16 * ν ^ 3)) * (Ω s) ^ 2)) volume 0 T :=
    (continuous_const.mul (continuous_const.mul (hΩ_cont.pow 2))).intervalIntegrable 0 T
  have hineq : ∀ s ∈ Set.Icc (0 : ℝ) T,
      (-2 * ν * P s + 2 * galerkinEnstrophyStretching K u s) + ν * P s ≤
        K_exp * ((27 / (16 * ν ^ 3)) * (Ω s) ^ 2) := by
    intro s hs
    have hcubic := step32_large_data_enstrophy_cubic_differential_inequality K h0 ν hν u hsol s
    have hΩs_le : Ω s ≤ K_exp := by
      have hs_le := hpart1 s hs
      have hexp_le :
          Real.exp ((27 / (16 * ν ^ 3)) * ∫ r in (0 : ℝ)..s, (Ω r) ^ 2) ≤
            Real.exp ((27 / (16 * ν ^ 3)) * ∫ r in (0 : ℝ)..T, (Ω r) ^ 2) := by
        refine Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left ?_ (by positivity))
        exact intervalIntegral.integral_mono_interval (μ := volume) le_rfl hs.1 hs.2
          (Filter.Eventually.of_forall fun r => sq_nonneg (Ω r))
          ((hΩ_cont.pow 2).intervalIntegrable 0 T)
      exact le_trans hs_le (mul_le_mul_of_nonneg_left hexp_le (galerkinEnstrophy_nonneg33 K u 0))
    have hr_nn : 0 ≤ (27 / (16 * ν ^ 3)) * (Ω s) ^ 2 := by positivity
    have hmul := mul_le_mul_of_nonneg_left hΩs_le hr_nn
    have heq1 : ((27 / (16 * ν ^ 3)) * (Ω s) ^ 2) * Ω s = (27 / (16 * ν ^ 3)) * (Ω s) ^ 3 := by ring
    have heq2 : ((27 / (16 * ν ^ 3)) * (Ω s) ^ 2) * K_exp = K_exp * ((27 / (16 * ν ^ 3)) * (Ω s) ^ 2) := by ring
    linarith
  have hνP_int : IntervalIntegrable (fun s => ν * P s) volume 0 T :=
    (continuous_const.mul hP_cont).intervalIntegrable 0 T
  have hmono := intervalIntegral.integral_mono_on (μ := volume) hT hint_lhs hint_rhs hineq
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun s _ => step30_galerkin_enstrophy_exact_deriv K ν u hsol s) (hΩ'_cont.intervalIntegrable 0 T)
  rw [intervalIntegral.integral_add (hΩ'_cont.intervalIntegrable 0 T) hνP_int, hftc,
    intervalIntegral.integral_const_mul ν P, intervalIntegral.integral_const_mul K_exp,
    intervalIntegral.integral_const_mul (27 / (16 * ν ^ 3)) (fun s => (Ω s) ^ 2)] at hmono
  dsimp only [K_exp] at hmono
  linarith

/-- **High-Enstrophy Excursion Chebyshev Measure Bound (Uniform in `K`)**:
for any `T ≥ 0` and `Λ > 0`, the Lebesgue measure of `{t ∈ (0, T] | Λ ≤ Ω(t)}` is bounded by `E(0)/(ν Λ)`. -/
theorem step33_high_enstrophy_set_lebesgue_measure_bound
    (K : Finset (Fin 3 → ℤ)) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    {T Λ : ℝ} (hT : 0 ≤ T) (hΛ : 0 < Λ) :
    Λ * (MeasureTheory.volume {t ∈ Set.Ioc (0 : ℝ) T | Λ ≤ galerkinEnstrophy K u t}).toReal ≤
      galerkinEnergy K u 0 / ν ∧
    MeasureTheory.volume {t ∈ Set.Ioc (0 : ℝ) T | Λ ≤ galerkinEnstrophy K u t} ≤
      ENNReal.ofReal (galerkinEnergy K u 0 / (ν * Λ)) := by
  set E := galerkinEnergy K u
  set Ω := galerkinEnstrophy K u
  let S : Set ℝ := {t ∈ Set.Ioc (0 : ℝ) T | Λ ≤ Ω t}
  have hΩ_cont := continuous_galerkinEnstrophy33 K ν u hsol
  have hS_meas : MeasurableSet S :=
    measurableSet_Ioc.inter (isClosed_Ici.preimage hΩ_cont).measurableSet
  have hS_le_Ioc : S ⊆ Set.Ioc (0 : ℝ) T := fun _ hx => hx.1
  have hIoc_lt_top : MeasureTheory.volume (Set.Ioc (0 : ℝ) T) < ⊤ := by
    rw [Real.volume_Ioc]
    exact ENNReal.ofReal_lt_top
  have hS_lt_top : MeasureTheory.volume S < ⊤ :=
    lt_of_le_of_lt (MeasureTheory.measure_mono hS_le_Ioc) hIoc_lt_top
  have hΩ_int_Ioc : MeasureTheory.IntegrableOn Ω (Set.Ioc (0 : ℝ) T) MeasureTheory.volume :=
    hΩ_cont.integrableOn_Icc.mono_set Set.Ioc_subset_Icc_self
  have hΩ_int_S : MeasureTheory.IntegrableOn Ω S MeasureTheory.volume :=
    hΩ_int_Ioc.mono_set hS_le_Ioc
  have hconst_int_S : MeasureTheory.IntegrableOn (fun _ : ℝ => Λ) S MeasureTheory.volume :=
    continuous_const.integrableOn_Icc.mono_set (hS_le_Ioc.trans Set.Ioc_subset_Icc_self)
  have hmono_S : ∫ _ in S, Λ ∂MeasureTheory.volume ≤ ∫ t in S, Ω t ∂MeasureTheory.volume :=
    MeasureTheory.setIntegral_mono_on hconst_int_S hΩ_int_S hS_meas fun _ ht => ht.2
  have hmono_Ioc :
      ∫ t in S, Ω t ∂MeasureTheory.volume ≤ ∫ t in Set.Ioc (0 : ℝ) T, Ω t ∂MeasureTheory.volume :=
    MeasureTheory.setIntegral_mono_set hΩ_int_Ioc
      (Filter.Eventually.of_forall fun t => galerkinEnstrophy_nonneg33 K u t) hS_le_Ioc.eventuallyLE
  have hconst_eq : ∫ _ in S, Λ ∂MeasureTheory.volume = (MeasureTheory.volume S).toReal * Λ := by
    simp only [MeasureTheory.setIntegral_const, smul_eq_mul, MeasureTheory.measureReal_def]
  have hIoc_eq : ∫ t in Set.Ioc (0 : ℝ) T, Ω t ∂MeasureTheory.volume = ∫ t in (0 : ℝ)..T, Ω t :=
    (intervalIntegral.integral_of_le hT).symm
  have hdiss := (step29_leray_hopf_energy_equality_and_bound K ν T u hsol hν.le hT).2.2
  have hdiv : ∫ t in (0 : ℝ)..T, Ω t ≤ E 0 / ν := (le_div_iff₀ hν).mpr (by linarith [hdiss])
  have hpart1 : Λ * (MeasureTheory.volume S).toReal ≤ E 0 / ν := by
    rw [hconst_eq] at hmono_S
    rw [hIoc_eq] at hmono_Ioc
    linarith
  refine ⟨hpart1, ?_⟩
  have htoReal : (MeasureTheory.volume S).toReal ≤ E 0 / (ν * Λ) := by
    have hm := mul_le_mul_of_nonneg_left hpart1 (by positivity : (0 : ℝ) ≤ 1 / Λ)
    have hlhs : (1 / Λ) * (Λ * (MeasureTheory.volume S).toReal) = (MeasureTheory.volume S).toReal := by
      field_simp [hΛ.ne']
    have hrhs : (1 / Λ) * (E 0 / ν) = E 0 / (ν * Λ) := by
      field_simp [hΛ.ne', hν.ne']
    linarith
  rw [← ENNReal.ofReal_toReal hS_lt_top.ne]
  exact ENNReal.ofReal_le_ofReal htoReal

/-- **Dual-Exit Compressed Middle Window & 3-Way Window Collapse (Uniform in `K`)**:
1. Global trapping exit occurs by `t₀ ≤ min(8 E(0)/(π⁴ ν³), (27/(16 ν⁵)) E(0)²)`, and
2. The middle window collapses unconditionally (`∃ M, ∀ T ≥ 0, Ω(T) ≤ M`) whenever ANY of
   `Ω(0) < (π⁴/4) ν²`, `E(0) Ω(0) < (16/27) ν⁴`, or `E(0) Ω(0)² < (π⁴/27) ν⁶` holds. -/
theorem step33_dual_exit_compressed_middle_window
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    (∃ t₀ ∈ Set.Icc (0 : ℝ)
        (min (8 * galerkinEnergy K u 0 / (Real.pi ^ 4 * ν ^ 3))
             ((27 / (16 * ν ^ 5)) * (galerkinEnergy K u 0) ^ 2)),
      ∀ t ≥ t₀,
        galerkinEnstrophy K u t ≤ 2 * galerkinEnstrophy K u t₀ ∧
        ν * ∫ s in t₀..t, galerkinPalinstrophy K u s ≤ 3 * galerkinEnstrophy K u t₀) ∧
    ((galerkinEnstrophy K u 0 < (Real.pi ^ 4 / 4) * ν ^ 2 ∨
      galerkinEnergy K u 0 * galerkinEnstrophy K u 0 < (16 / 27 : ℝ) * ν ^ 4 ∨
      galerkinEnergy K u 0 * (galerkinEnstrophy K u 0) ^ 2 < (Real.pi ^ 4 / 27) * ν ^ 6) →
      ∃ M : ℝ, 0 ≤ M ∧ ∀ T ≥ 0, galerkinEnstrophy K u T ≤ M) := by
  set E := galerkinEnergy K u
  set Ω := galerkinEnstrophy K u
  set P := galerkinPalinstrophy K u
  constructor
  · by_cases hmin : 8 * E 0 / (Real.pi ^ 4 * ν ^ 3) ≤ (27 / (16 * ν ^ 5)) * (E 0) ^ 2
    · obtain ⟨t₀, ht₀, _, htail⟩ := poincare_half_threshold_exit33 K h0 ν hν u hsol
      refine ⟨t₀, ⟨ht₀.1, le_min ht₀.2 (le_trans ht₀.2 hmin)⟩, fun t ht => ?_⟩
      obtain ⟨h1, _, h3, _⟩ := htail t ht
      have hΩt₀_nn := galerkinEnstrophy_nonneg33 K u t₀
      exact ⟨by linarith, by linarith⟩
    · have hmin' : (27 / (16 * ν ^ 5)) * (E 0) ^ 2 ≤ 8 * E 0 / (Real.pi ^ 4 * ν ^ 3) :=
        le_of_not_ge hmin
      obtain ⟨t₀, ht₀, _, htail⟩ :=
        step33_scale_invariant_eventual_regularity_quadratic_exit K h0 ν hν u hsol
      refine ⟨t₀, ⟨ht₀.1, le_min (le_trans ht₀.2 hmin') ht₀.2⟩, fun t ht => ?_⟩
      obtain ⟨h1, h2⟩ := htail t ht
      exact ⟨h1, by linarith [galerkinEnstrophy_nonneg33 K u t]⟩
  · rintro (hsmall | hscale | hmix)
    · obtain ⟨_, htrap, _, _⟩ :=
        step30_uniform_small_data_global_H1_regularity_and_decay K h0 ν hν u hsol hsmall
      exact ⟨Ω 0, galerkinEnstrophy_nonneg33 K u 0, htrap⟩
    · obtain ⟨hD_pos, hbound, _⟩ :=
        step33_scale_invariant_E0_Omega0_global_regularity K h0 ν hν u hsol hscale
      let D : ℝ := 1 - (27 / (16 * ν ^ 4)) * (E 0 * Ω 0)
      exact ⟨Ω 0 / D, div_nonneg (galerkinEnstrophy_nonneg33 K u 0) hD_pos.le, hbound⟩
    · by_cases hΩ0_eq : Ω 0 = 0
      · have hsmall : Ω 0 < (Real.pi ^ 4 / 4) * ν ^ 2 := by rw [hΩ0_eq]; positivity
        obtain ⟨_, htrap, _, _⟩ :=
          step30_uniform_small_data_global_H1_regularity_and_decay K h0 ν hν u hsol hsmall
        exact ⟨Ω 0, galerkinEnstrophy_nonneg33 K u 0, htrap⟩
      · have hΩ0_pos : 0 < Ω 0 := lt_of_le_of_ne (galerkinEnstrophy_nonneg33 K u 0) (Ne.symm hΩ0_eq)
        let T_loc : ℝ := 4 * ν ^ 3 / (27 * (Ω 0) ^ 2)
        have hT_loc_pos : 0 < T_loc := by dsimp only [T_loc]; positivity
        have hcond : (27 / (8 * ν ^ 3)) * (Ω 0) ^ 2 * T_loc ≤ 1 / 2 := by
          dsimp only [T_loc]
          have heq : (27 / (8 * ν ^ 3)) * (Ω 0) ^ 2 * (4 * ν ^ 3 / (27 * (Ω 0) ^ 2)) = 1 / 2 := by
            field_simp [hν.ne', hΩ0_pos.ne']
            ring
          exact le_of_eq heq
        have hloc :=
          (step32_uniform_large_data_local_H1_L2H2_regularity K h0 ν hν u hsol hT_loc_pos.le hcond).1
        have hex : ∃ t₀ ∈ Set.Icc (0 : ℝ) T_loc, Ω t₀ < (Real.pi ^ 4 / 4) * ν ^ 2 := by
          by_contra hall
          push Not at hall
          have hΩ_cont := continuous_galerkinEnstrophy33 K ν u hsol
          have hmono := intervalIntegral.integral_mono_on (μ := volume) hT_loc_pos.le
            (continuous_const.intervalIntegrable 0 T_loc) (hΩ_cont.intervalIntegrable 0 T_loc) hall
          rw [intervalIntegral.integral_const, smul_eq_mul, sub_zero] at hmono
          have hdiss := (step29_leray_hopf_energy_equality_and_bound K ν T_loc u hsol hν.le hT_loc_pos.le).2.2
          have hdiv : ∫ t in (0 : ℝ)..T_loc, Ω t ≤ E 0 / ν :=
            (le_div_iff₀ hν).mpr (by linarith [hdiss])
          have hle_prod : (Real.pi ^ 4 / 4) * ν ^ 2 * T_loc ≤ E 0 / ν := by linarith [hmono, hdiv]
          have hm := mul_le_mul_of_nonneg_right hle_prod (by positivity : (0 : ℝ) ≤ 27 * ν * (Ω 0) ^ 2)
          have hlhs : ((Real.pi ^ 4 / 4) * ν ^ 2 * T_loc) * (27 * ν * (Ω 0) ^ 2) =
              Real.pi ^ 4 * ν ^ 6 := by
            dsimp only [T_loc]
            field_simp [hν.ne', hΩ0_pos.ne']
          have hrhs : (E 0 / ν) * (27 * ν * (Ω 0) ^ 2) = 27 * (E 0 * (Ω 0) ^ 2) := by
            field_simp [hν.ne']
          rw [hlhs, hrhs] at hm
          linarith
        rcases hex with ⟨t₀, ht₀, hsmall_t₀⟩
        have hΩ_shift_0 : galerkinEnstrophy K (fun s => u (s + t₀)) 0 = Ω t₀ := by
          unfold Ω galerkinEnstrophy; simp
        have hsmall_shift : galerkinEnstrophy K (fun s => u (s + t₀)) 0 < (Real.pi ^ 4 / 4) * ν ^ 2 := by
          rwa [hΩ_shift_0]
        have hsol_shift := isGalerkinNSSolution_shift33 K ν u hsol t₀
        obtain ⟨_, htrap, _, _⟩ :=
          step30_uniform_small_data_global_H1_regularity_and_decay K h0 ν hν (fun s => u (s + t₀))
            hsol_shift hsmall_shift
        refine ⟨Real.sqrt 2 * Ω 0, mul_nonneg (Real.sqrt_nonneg 2) (galerkinEnstrophy_nonneg33 K u 0),
          fun T hT => ?_⟩
        by_cases hTt₀ : T ≤ t₀
        · exact (hloc T ⟨hT, le_trans hTt₀ ht₀.2⟩).2
        · have ht₀T : t₀ ≤ T := le_of_not_ge hTt₀
          have htrap_t := htrap (T - t₀) (sub_nonneg.mpr ht₀T)
          have hΩ_at_T : galerkinEnstrophy K (fun s => u (s + t₀)) (T - t₀) = Ω T := by
            unfold Ω galerkinEnstrophy; simp [sub_add_cancel]
          rw [hΩ_at_T, hΩ_shift_0] at htrap_t
          exact le_trans htrap_t (hloc t₀ ht₀).2

/-- **Physical-Space Betchov Geometric Depletion & `θ₀⁻⁴` Global Regularity Boost (Uniform in `K`)**:
if physical vortex stretching satisfies `-4 ∫ det(S(t,x)) dx ≤ θ(t) Ω(t)^{3/4} P(t)^{3/4}` on `[0, T]`:
1. `Ω(t) - Ω(0) ≤ (27/(16 ν³)) (∫₀ᵗ θ(s)⁴ Ω(s) ds) Ω(0) Ω(t)`,
2. Integrated smallness yields explicit global `H^1` control on `[0, T]`, and
3. Pointwise depletion `θ(t) ≤ θ₀` expands the scale-invariant threshold by `θ₀⁻⁴`:
   `E(0) Ω(0) < (16/(27 θ₀⁴)) ν⁴` guarantees `H^1` regularity across `[0, T]`. -/
theorem step33_betchov_geometric_depletion_global_regularity
    (K : Finset (Fin 3 → ℤ)) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    {T : ℝ} (hT : 0 ≤ T) (θ : ℝ → ℝ)
    (hθ_cont : ContinuousOn θ (Set.Icc 0 T)) (hθ_nn : ∀ t ∈ Set.Icc 0 T, 0 ≤ θ t)
    (hdepl : ∀ t ∈ Set.Icc (0 : ℝ) T,
      -4 * ∫ x : Torus3, Matrix.det (physStrainMatR K (u t) x) ∂torus3Haar ≤
        θ t * (Real.sqrt (Real.sqrt (galerkinEnstrophy K u t)) ^ 3 *
               Real.sqrt (Real.sqrt (galerkinPalinstrophy K u t)) ^ 3)) :
    (∀ t ∈ Set.Icc (0 : ℝ) T,
      galerkinEnstrophy K u t - galerkinEnstrophy K u 0 ≤
        (27 / (16 * ν ^ 3)) *
          (∫ s in (0 : ℝ)..t, (θ s) ^ 4 * galerkinEnstrophy K u s) *
          galerkinEnstrophy K u 0 * galerkinEnstrophy K u t) ∧
    (galerkinEnstrophy K u 0 *
        ((27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..T, (θ s) ^ 4 * galerkinEnstrophy K u s) < 1 →
      ∀ t ∈ Set.Icc (0 : ℝ) T,
        galerkinEnstrophy K u t ≤
          galerkinEnstrophy K u 0 /
            (1 - galerkinEnstrophy K u 0 *
              ((27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..T, (θ s) ^ 4 * galerkinEnstrophy K u s))) ∧
    (∀ θ₀ : ℝ, 0 < θ₀ → (∀ t ∈ Set.Icc (0 : ℝ) T, θ t ≤ θ₀) →
      galerkinEnergy K u 0 * galerkinEnstrophy K u 0 < (16 / (27 * θ₀ ^ 4)) * ν ^ 4 →
      ∀ t ∈ Set.Icc (0 : ℝ) T,
        galerkinEnstrophy K u t ≤
          galerkinEnstrophy K u 0 /
            (1 - (27 * θ₀ ^ 4 / (16 * ν ^ 4)) *
              (galerkinEnergy K u 0 * galerkinEnstrophy K u 0))) := by
  set E := galerkinEnergy K u
  set Ω := galerkinEnstrophy K u
  set P := galerkinPalinstrophy K u
  set Ω' : ℝ → ℝ := fun s => -2 * ν * P s + 2 * galerkinEnstrophyStretching K u s
  have hΩ_cont := continuous_galerkinEnstrophy33 K ν u hsol
  have hP_cont := continuous_galerkinPalinstrophy33 K ν u hsol
  have hS_cont := continuous_galerkinStretching33 K ν u hsol
  have hΩ'_cont : Continuous Ω' :=
    (continuous_const.mul hP_cont).add (continuous_const.mul hS_cont)
  have hθ4Ω_cont : ContinuousOn (fun s => (θ s) ^ 4 * Ω s) (Set.Icc 0 T) :=
    (hθ_cont.pow 4).mul hΩ_cont.continuousOn
  have hpart1 : ∀ t ∈ Set.Icc (0 : ℝ) T,
      Ω t - Ω 0 ≤
        (27 / (16 * ν ^ 3)) * (∫ s in (0 : ℝ)..t, (θ s) ^ 4 * Ω s) * Ω 0 * Ω t := by
    intro t ht
    have heps : ∀ ε : ℝ, 0 < ε →
        Ω t - Ω 0 ≤
          (27 / (16 * ν ^ 3)) * (∫ s in (0 : ℝ)..t, (θ s) ^ 4 * Ω s) * ((ε + Ω 0) * (ε + Ω t)) := by
      intro ε hε
      let W : ℝ → ℝ := fun s => ε + Ω s
      let g : ℝ → ℝ := fun s => -(1 / W s)
      have hW_pos : ∀ s : ℝ, 0 < W s := fun s =>
        add_pos_of_pos_of_nonneg hε (galerkinEnstrophy_nonneg33 K u s)
      have hW_ne : ∀ s : ℝ, W s ≠ 0 := fun s => (hW_pos s).ne'
      have hW_deriv : ∀ s : ℝ, HasDerivAt W (Ω' s) s := fun s =>
        (step30_galerkin_enstrophy_exact_deriv K ν u hsol s).const_add ε
      have hg_deriv : ∀ s : ℝ, HasDerivAt g (Ω' s / (W s) ^ 2) s := by
        intro s
        have hg_eq : g = -(W⁻¹) := by funext r; simp [g, one_div]
        rw [hg_eq]
        convert ((hW_deriv s).inv (hW_ne s)).neg using 1
        ring
      have hW_cont : Continuous W := continuous_const.add hΩ_cont
      have hg'_cont : Continuous (fun s => Ω' s / (W s) ^ 2) :=
        hΩ'_cont.div (hW_cont.pow 2) fun s => pow_ne_zero 2 (hW_ne s)
      have hθ4Ω_int : IntervalIntegrable (fun s => (27 / (16 * ν ^ 3)) * ((θ s) ^ 4 * Ω s)) volume 0 t :=
        ((continuousOn_const.mul hθ4Ω_cont).mono (Set.Icc_subset_Icc_right ht.2)).intervalIntegrable_of_Icc ht.1
      have hpoint : ∀ s ∈ Set.Icc (0 : ℝ) t,
          Ω' s / (W s) ^ 2 ≤ (27 / (16 * ν ^ 3)) * ((θ s) ^ 4 * Ω s) := by
        intro s hs
        have hsT : s ∈ Set.Icc (0 : ℝ) T := ⟨hs.1, le_trans hs.2 ht.2⟩
        have hbetch := (step32_galerkin_stretching_eq_phys_vortex_stretching_and_betchov
          K hsol.symK u s (hsol.realField s) (hsol.divFree s)).2.1
        have hstretch : galerkinEnstrophyStretching K u s ≤
            θ s * (Real.sqrt (Real.sqrt (Ω s)) ^ 3 * Real.sqrt (Real.sqrt (P s)) ^ 3) := by
          rw [hbetch]
          exact hdepl s hsT
        let w : ℝ := Real.sqrt (Real.sqrt (Ω s))
        let p : ℝ := Real.sqrt (Real.sqrt (P s))
        have hw_nn : 0 ≤ w := Real.sqrt_nonneg _
        have hp_nn : 0 ≤ p := Real.sqrt_nonneg _
        have hw4 : w ^ 4 = Ω s := by
          dsimp only [w]
          calc
            (Real.sqrt (Real.sqrt (Ω s))) ^ 4 = ((Real.sqrt (Real.sqrt (Ω s))) ^ 2) ^ 2 := by ring
            _ = (Real.sqrt (Ω s)) ^ 2 := by rw [Real.sq_sqrt (Real.sqrt_nonneg _)]
            _ = Ω s := Real.sq_sqrt (galerkinEnstrophy_nonneg33 K u s)
        have hp4 : p ^ 4 = P s := by
          dsimp only [p]
          calc
            (Real.sqrt (Real.sqrt (P s))) ^ 4 = ((Real.sqrt (Real.sqrt (P s))) ^ 2) ^ 2 := by ring
            _ = (Real.sqrt (P s)) ^ 2 := by rw [Real.sq_sqrt (Real.sqrt_nonneg _)]
            _ = P s := Real.sq_sqrt (galerkinPalinstrophy_nonneg33 K u s)
        have hsos :
            0 ≤ 2 * ν * p ^ 4 - 2 * (θ s * (w ^ 3 * p ^ 3)) +
              (27 / (16 * ν ^ 3)) * (θ s) ^ 4 * w ^ 12 := by
          have hid :
              2 * ν * p ^ 4 - 2 * (θ s * (w ^ 3 * p ^ 3)) +
                (27 / (16 * ν ^ 3)) * (θ s) ^ 4 * w ^ 12 =
                ν * p ^ 4 +
                  (1 / (16 * ν ^ 3)) * (2 * ν * p - 3 * θ s * w ^ 3) ^ 2 *
                    (4 * ν ^ 2 * p ^ 2 + 4 * ν * θ s * p * w ^ 3 + 3 * (θ s) ^ 2 * w ^ 6) := by
            field_simp [hν.ne']
            ring
          rw [hid]
          have hθs_nn := hθ_nn s hsT
          positivity
        have hw12 : w ^ 12 = (Ω s) ^ 3 := by
          calc
            w ^ 12 = (w ^ 4) ^ 3 := by ring
            _ = (Ω s) ^ 3 := by rw [hw4]
        rw [hp4, hw12] at hsos
        have hΩ'_le : Ω' s ≤ (27 / (16 * ν ^ 3)) * (θ s) ^ 4 * (Ω s) ^ 3 := by
          dsimp only [Ω']
          linarith
        have hW2_pos : 0 < (W s) ^ 2 := pow_pos (hW_pos s) 2
        have hdiv := div_le_div_of_nonneg_right hΩ'_le hW2_pos.le
        have hΩ3_le : (Ω s) ^ 3 / (W s) ^ 2 ≤ Ω s := by
          have hΩs_nn := galerkinEnstrophy_nonneg33 K u s
          have hΩ_le_W : Ω s ≤ W s := by dsimp only [W]; linarith
          have hΩ2_le : (Ω s) ^ 2 ≤ (W s) ^ 2 := pow_le_pow_left₀ hΩs_nn hΩ_le_W 2
          have h1 : (Ω s) ^ 3 ≤ Ω s * (W s) ^ 2 := by
            calc
              (Ω s) ^ 3 = Ω s * (Ω s) ^ 2 := by ring
              _ ≤ Ω s * (W s) ^ 2 := mul_le_mul_of_nonneg_left hΩ2_le hΩs_nn
          exact (div_le_iff₀ hW2_pos).mpr h1
        have hmul_le : (27 / (16 * ν ^ 3)) * (θ s) ^ 4 * ((Ω s) ^ 3 / (W s) ^ 2) ≤
            (27 / (16 * ν ^ 3)) * ((θ s) ^ 4 * Ω s) := by
          have hm := mul_le_mul_of_nonneg_left hΩ3_le (by positivity : (0 : ℝ) ≤ (27 / (16 * ν ^ 3)) * (θ s) ^ 4)
          linarith
        have heqR : ((27 / (16 * ν ^ 3)) * (θ s) ^ 4 * (Ω s) ^ 3) / (W s) ^ 2 =
            (27 / (16 * ν ^ 3)) * (θ s) ^ 4 * ((Ω s) ^ 3 / (W s) ^ 2) := by ring
        linarith
      have hmono := intervalIntegral.integral_mono_on (μ := volume) ht.1
        (hg'_cont.intervalIntegrable 0 t) hθ4Ω_int hpoint
      have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
        (fun s _ => hg_deriv s) (hg'_cont.intervalIntegrable 0 t)
      rw [hftc, intervalIntegral.integral_const_mul] at hmono
      have hinv : 1 / (ε + Ω 0) - 1 / (ε + Ω t) ≤
          (27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..t, (θ s) ^ 4 * Ω s := by
        have hl : g t - g 0 = 1 / (ε + Ω 0) - 1 / (ε + Ω t) := by dsimp only [g, W]; ring
        rwa [hl] at hmono
      have hW0_pos : 0 < ε + Ω 0 := add_pos_of_pos_of_nonneg hε (galerkinEnstrophy_nonneg33 K u 0)
      have hWt_pos : 0 < ε + Ω t := add_pos_of_pos_of_nonneg hε (galerkinEnstrophy_nonneg33 K u t)
      have hmul := mul_le_mul_of_nonneg_right hinv (mul_pos hW0_pos hWt_pos).le
      have hlhs : (1 / (ε + Ω 0) - 1 / (ε + Ω t)) * ((ε + Ω 0) * (ε + Ω t)) = Ω t - Ω 0 := by
        field_simp [hW0_pos.ne', hWt_pos.ne']
        ring
      rwa [hlhs] at hmul
    let I_t : ℝ := ∫ s in (0 : ℝ)..t, (θ s) ^ 4 * Ω s
    let f : ℝ → ℝ := fun ε =>
      (Ω t - Ω 0) - (27 / (16 * ν ^ 3)) * I_t * ((ε + Ω 0) * (ε + Ω t))
    have hf_cont : Continuous f :=
      continuous_const.sub (continuous_const.mul
        ((continuous_id.add continuous_const).mul (continuous_id.add continuous_const)))
    have hf_le : ∀ n : ℕ, f (1 / ((n : ℝ) + 1)) ≤ 0 := fun n => by
      dsimp only [f, I_t]
      linarith [heps (1 / ((n : ℝ) + 1)) (by positivity)]
    have htend : Tendsto (fun n : ℕ => f (1 / ((n : ℝ) + 1))) atTop (𝓝 (f 0)) :=
      hf_cont.continuousAt.tendsto.comp tendsto_one_div_add_atTop_nhds_zero_nat
    have hf0 : f 0 ≤ 0 := le_of_tendsto htend (Eventually.of_forall hf_le)
    dsimp only [f, I_t] at hf0
    simp only [zero_add] at hf0
    linarith
  have hpart2 :
      Ω 0 * ((27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..T, (θ s) ^ 4 * Ω s) < 1 →
        ∀ t ∈ Set.Icc (0 : ℝ) T,
          Ω t ≤ Ω 0 / (1 - Ω 0 * ((27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..T, (θ s) ^ 4 * Ω s)) := by
    intro hsmall t ht
    set J_T : ℝ := (27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..T, (θ s) ^ 4 * Ω s
    set J_t : ℝ := (27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..t, (θ s) ^ 4 * Ω s
    have hD_pos : 0 < 1 - Ω 0 * J_T := by linarith
    have hint_0t : IntervalIntegrable (fun s => (θ s) ^ 4 * Ω s) volume 0 t :=
      (hθ4Ω_cont.mono (Set.Icc_subset_Icc_right ht.2)).intervalIntegrable_of_Icc ht.1
    have hint_tT : IntervalIntegrable (fun s => (θ s) ^ 4 * Ω s) volume t T :=
      (hθ4Ω_cont.mono (Set.Icc_subset_Icc_left ht.1)).intervalIntegrable_of_Icc ht.2
    have hadd := intervalIntegral.integral_add_adjacent_intervals hint_0t hint_tT
    have hnonneg_tT : 0 ≤ ∫ s in t..T, (θ s) ^ 4 * Ω s :=
      intervalIntegral.integral_nonneg ht.2 fun s hs =>
        mul_nonneg (pow_nonneg (hθ_nn s ⟨le_trans ht.1 hs.1, hs.2⟩) 4)
          (galerkinEnstrophy_nonneg33 K u s)
    have hJ_le : J_t ≤ J_T := by
      have hInt : ∫ s in (0 : ℝ)..t, (θ s) ^ 4 * Ω s ≤ ∫ s in (0 : ℝ)..T, (θ s) ^ 4 * Ω s := by
        linarith
      exact mul_le_mul_of_nonneg_left hInt (by positivity)
    have hp1 := hpart1 t ht
    have hmul_Jt : Ω t * (1 - Ω 0 * J_t) ≤ Ω 0 := by
      have heq : Ω t * (1 - Ω 0 * J_t) = Ω t - J_t * Ω 0 * Ω t := by ring
      linarith
    have hD_le : 1 - Ω 0 * J_T ≤ 1 - Ω 0 * J_t := by
      have hm := mul_le_mul_of_nonneg_left hJ_le (galerkinEnstrophy_nonneg33 K u 0)
      linarith
    have hmul_JT : Ω t * (1 - Ω 0 * J_T) ≤ Ω t * (1 - Ω 0 * J_t) :=
      mul_le_mul_of_nonneg_left hD_le (galerkinEnstrophy_nonneg33 K u t)
    exact (le_div_iff₀ hD_pos).mpr (le_trans hmul_JT hmul_Jt)
  refine ⟨hpart1, hpart2, ?_⟩
  intro θ₀ hθ₀_pos hθ_le hcrit t ht
  have hint_θ4Ω : IntervalIntegrable (fun s => (θ s) ^ 4 * Ω s) volume 0 T :=
    hθ4Ω_cont.intervalIntegrable_of_Icc hT
  have hint_θ0Ω : IntervalIntegrable (fun s => θ₀ ^ 4 * Ω s) volume 0 T :=
    (continuous_const.mul hΩ_cont).intervalIntegrable 0 T
  have hmono_int : ∫ s in (0 : ℝ)..T, (θ s) ^ 4 * Ω s ≤ ∫ s in (0 : ℝ)..T, θ₀ ^ 4 * Ω s :=
    intervalIntegral.integral_mono_on (μ := volume) hT hint_θ4Ω hint_θ0Ω fun s hs =>
      mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (hθ_nn s hs) (hθ_le s hs) 4)
        (galerkinEnstrophy_nonneg33 K u s)
  rw [intervalIntegral.integral_const_mul] at hmono_int
  have hdiss := (step29_leray_hopf_energy_equality_and_bound K ν T u hsol hν.le hT).2.2
  have hΩ_int_le : ∫ s in (0 : ℝ)..T, Ω s ≤ E 0 / ν := (le_div_iff₀ hν).mpr (by linarith [hdiss])
  have hJ_bound :
      (27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..T, (θ s) ^ 4 * Ω s ≤
        (27 * θ₀ ^ 4 / (16 * ν ^ 4)) * E 0 := by
    have h1 : θ₀ ^ 4 * ∫ s in (0 : ℝ)..T, Ω s ≤ θ₀ ^ 4 * (E 0 / ν) :=
      mul_le_mul_of_nonneg_left hΩ_int_le (by positivity)
    have hm := mul_le_mul_of_nonneg_left (le_trans hmono_int h1) (by positivity : (0 : ℝ) ≤ 27 / (16 * ν ^ 3))
    have heq : (27 / (16 * ν ^ 3)) * (θ₀ ^ 4 * (E 0 / ν)) = (27 * θ₀ ^ 4 / (16 * ν ^ 4)) * E 0 := by
      field_simp [hν.ne']
    linarith
  have hsmall_JT : Ω 0 * ((27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..T, (θ s) ^ 4 * Ω s) ≤
      (27 * θ₀ ^ 4 / (16 * ν ^ 4)) * (E 0 * Ω 0) := by
    have hm := mul_le_mul_of_nonneg_left hJ_bound (galerkinEnstrophy_nonneg33 K u 0)
    linarith
  have hcrit_lt_1 : (27 * θ₀ ^ 4 / (16 * ν ^ 4)) * (E 0 * Ω 0) < 1 := by
    have hm := mul_lt_mul_of_pos_left hcrit (by positivity : (0 : ℝ) < 27 * θ₀ ^ 4 / (16 * ν ^ 4))
    have heq : (27 * θ₀ ^ 4 / (16 * ν ^ 4)) * ((16 / (27 * θ₀ ^ 4)) * ν ^ 4) = 1 := by
      field_simp [hθ₀_pos.ne', hν.ne']
    linarith
  have hD_small_pos : 0 < 1 - (27 * θ₀ ^ 4 / (16 * ν ^ 4)) * (E 0 * Ω 0) := by linarith
  have hp2 := hpart2 (lt_of_le_of_lt hsmall_JT hcrit_lt_1) t ht
  have hden_le : 1 - (27 * θ₀ ^ 4 / (16 * ν ^ 4)) * (E 0 * Ω 0) ≤
      1 - Ω 0 * ((27 / (16 * ν ^ 3)) * ∫ s in (0 : ℝ)..T, (θ s) ^ 4 * Ω s) := by linarith
  exact le_trans hp2 (div_le_div_of_nonneg_left (galerkinEnstrophy_nonneg33 K u 0) hD_small_pos hden_le)

end NavierStokesContinuum
