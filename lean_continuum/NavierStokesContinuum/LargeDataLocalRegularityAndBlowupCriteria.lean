module

public import NavierStokesContinuum.PhysicalSpaceTorus3AndBetchovIntegral
public import Mathlib.Analysis.SpecificLimits.Basic
public import Mathlib.Analysis.Real.Pi.Bounds

/-!
# Step 32 (`NavierStokesContinuum.LargeDataLocalRegularityAndBlowupCriteria`)
Uniform-in-`K` Large-Data Local Regularity, Exact Galerkin–Betchov Physical-Space Bridge,
Prodi–Serrin `L^2_t L^\infty_x`, Evan Miller `λ₂⁺`, & Leray 1934 Eventual Global Regularity on `Torus3`:

1. **Exact Galerkin-to-Physical-Space Betchov Bridge (Zero Truncation Error at Finite `K`)**:
   `step32_galerkin_stretching_eq_phys_lap_adv`,
   `step32_pointwise_neg_tr_A2AT_eq_betchov`,
   `step32_galerkin_stretching_eq_phys_vortex_stretching_and_betchov`
   (`Stretching_K = ∫ ω · Sω = -4 ∫ det S = -(4/3) ∫ tr(S³)`), and
   `step32_galerkin_enstrophy_exact_phys_betchov_ode`.
2. **Sharp Constant-1 Agmon–Wiener Inequality & Large-Data Local Regularity / Blow-Up Rate**:
   `step32_agmon_wiener_constant_one_bound` (`∑ ‖u_k‖ ≤ Ω^{1/4} P^{1/4}` & `‖u‖_{L^\infty} ≤ Ω^{1/4} P^{1/4}`),
   `step32_large_data_enstrophy_cubic_differential_inequality` (`Ω'(t) + ν P(t) ≤ (27/(16 ν³)) Ω(t)³`),
   `step32_leray_riccati_comparison_and_blowup_rate` (Leray 1934 `(T* - t)^{-1/2}` lower rate), and
   `step32_uniform_large_data_local_H1_L2H2_regularity` (explicit lifespan `T ≤ 4 ν³ / (27 Ω(0)²)`).
3. **Uniform-in-`K` Physical-Space Blow-Up Criteria**:
   `step32_phys_prodi_serrin_L2_Linf_regularity` (`L^2_t L^\infty_x`),
   `step32_phys_betchov_evan_miller_lambda2_regularity` (`λ₂⁺` eigenvalue bound), and
   `step32_phys_nonsheet_nonneg_detS_global_large_data_regularity` (`det S ≥ 0` global decay).
4. **Leray 1934 Large-Data Eventual Global Regularity**:
   `step32_leray_large_data_eventual_global_regularity` (any arbitrarily large `E(0)` enters
   Step 30's trapping basin by `t₀ ≤ 4 E(0) / (π⁴ ν³) + 1` and decays exponentially forever on `[t₀, ∞)`).

`probabilistic_structural` (standard Lean classical axioms; 0 `sorryAx`, 0 custom axioms;
uniform-in-`K` large-data regularity across the compact middle window `(4 ν³/(27 Ω(0)²), 4 E(0)/(π⁴ ν³))`
remains the open Clay Millennium frontier).
-/

@[expose] public section

noncomputable section

open scoped ENNReal ComplexConjugate InnerProductSpace Topology

open MeasureTheory Filter

namespace NavierStokesContinuum

/-- Real-part physical velocity vector `u(x) ∈ Vec3R` on `Torus3`. -/
def physVelR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) : Vec3R :=
  fun r => (trigPoly K (fun k => u k r) x).re

/-- Real-part physical Laplacian vector `(Δu)(x) ∈ Vec3R` on `Torus3`. -/
def physLapR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) : Vec3R :=
  fun r => (trigPoly K (fun k => -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * u k r) x).re

/-- Real-part physical advection vector `((u · ∇) u)(x) ∈ Vec3R` on `Torus3`. -/
def physAdvR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) : Vec3R :=
  fun r => ∑ j : Fin 3, physVelR K u x j * physGradMatR K u x r j

private lemma re_finset_sum_loc32 {ι : Type*} (s : Finset ι) (f : ι → ℂ) :
    (∑ i ∈ s, f i).re = ∑ i ∈ s, (f i).re := by
  classical
  induction s using Finset.induction with
  | empty => simp
  | insert a s ha ih => simp [ha, ih]

private lemma trigPoly_im_eq_zero_loc (K : Finset (Fin 3 → ℤ))
    (hK : IsSymmetricCutoff K) (f : (Fin 3 → ℤ) → ℂ)
    (hf : ∀ k ∈ K, star (f k) = f (-k)) (x : Torus3) :
    (trigPoly K f x).im = 0 := by
  have hstar : star (trigPoly K f x) = trigPoly K f x := by
    unfold trigPoly
    rw [star_sum]
    refine Finset.sum_bij (fun k _ => -k) (fun k hk => hK k hk)
      (fun _ _ _ _ h => neg_inj.mp h) (fun s hs => ⟨-s, hK s hs, neg_neg s⟩) ?_
    intro k hk
    rw [star_mul', hf k hk, step27_fourierChar3_star]
  have him := congrArg Complex.im hstar
  simp only [Complex.star_def, Complex.conj_im] at him
  linarith

private lemma ofReal_physVelR_eq_C (K : Finset (Fin 3 → ℤ))
    (hK : IsSymmetricCutoff K) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hreal : IsRealFourierField K u) (x : Torus3) (r : Fin 3) :
    ((physVelR K u x r : ℝ) : ℂ) = trigPoly K (fun k => u k r) x := by
  have him := (step31_real_field_phys_is_real K hK u hreal x).1 r
  apply Complex.ext
  · simp [physVelR]
  · simp [him]

private lemma ofReal_physGradMatR_eq_C32 (K : Finset (Fin 3 → ℤ))
    (hK : IsSymmetricCutoff K) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hreal : IsRealFourierField K u) (x : Torus3) (i j : Fin 3) :
    ((physGradMatR K u x i j : ℝ) : ℂ) = physGradMatC K u x i j := by
  have him := (step31_real_field_phys_is_real K hK u hreal x).2.1 i j
  apply Complex.ext
  · simp [physGradMatR]
  · simp [him]

private lemma ofReal_physLapR_eq_C (K : Finset (Fin 3 → ℤ))
    (hK : IsSymmetricCutoff K) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hreal : IsRealFourierField K u) (x : Torus3) (r : Fin 3) :
    ((physLapR K u x r : ℝ) : ℂ) =
      trigPoly K (fun k => -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * u k r) x := by
  have him :
      (trigPoly K (fun k => -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * u k r) x).im = 0 := by
    refine trigPoly_im_eq_zero_loc K hK _ (fun k hk => ?_) x
    have hnorm : normSq3R (kVec (-k)) = normSq3R (kVec k) := by
      unfold normSq3R dot3R kVec
      simp only [Pi.neg_apply, Int.cast_neg, Fin.sum_univ_three]
      ring
    rw [star_mul', star_neg, Complex.star_def, Complex.conj_ofReal, hnorm,
      ← Complex.star_def, hreal k hk r]
  apply Complex.ext
  · simp [physLapR]
  · simpa using him.symm

private lemma triple_trig_sum32 (K : Finset (Fin 3 → ℤ))
    (a b c : (Fin 3 → ℤ) → ℂ) (x : Torus3) :
    (∑ p ∈ K, a p * fourierChar3 p x) *
        (∑ q ∈ K, b q * fourierChar3 q x) *
        (∑ r ∈ K, c r * fourierChar3 r x) =
      ∑ p ∈ K, ∑ q ∈ K, ∑ r ∈ K, (a p * b q * c r) * fourierChar3 (p + q + r) x := by
  have h1 :
      (∑ p ∈ K, a p * fourierChar3 p x) * (∑ q ∈ K, b q * fourierChar3 q x) =
        ∑ p ∈ K, ∑ q ∈ K, a p * fourierChar3 p x * (b q * fourierChar3 q x) := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun p _ => Finset.mul_sum _ _ _
  rw [h1, Finset.sum_mul]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [step27_fourierChar3_add, step27_fourierChar3_add]
  ring

private lemma continuous_trigPoly_re32 (K : Finset (Fin 3 → ℤ)) (f : (Fin 3 → ℤ) → ℂ) :
    Continuous (fun x : Torus3 => (∑ k ∈ K, f k * fourierChar3 k x).re) :=
  Complex.continuous_re.comp
    (continuous_finsetSum K fun k _ => continuous_const.mul (step27_fourierChar3_continuous k))

private lemma continuous_physVelR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (r : Fin 3) : Continuous (fun x : Torus3 => physVelR K u x r) := by
  unfold physVelR trigPoly
  exact continuous_trigPoly_re32 K (fun k => u k r)

private lemma continuous_physLapR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (r : Fin 3) : Continuous (fun x : Torus3 => physLapR K u x r) := by
  unfold physLapR trigPoly
  exact continuous_trigPoly_re32 K _

private lemma continuous_physGradMatR32 (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (i j : Fin 3) : Continuous (fun x : Torus3 => physGradMatR K u x i j) := by
  unfold physGradMatR physGradMatC
  simpa using continuous_trigPoly_re32 K (fun k => fourierGrad3 k (u k) i j)

private lemma continuous_physStrainMatR32 (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (i j : Fin 3) : Continuous (fun x : Torus3 => physStrainMatR K u x i j) := by
  unfold physStrainMatR
  simpa using continuous_trigPoly_re32 K (fun k => fourierStrain3 k (u k) i j)

private lemma continuous_physVortVecR32 (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (r : Fin 3) : Continuous (fun x : Torus3 => physVortVecR K u x r) := by
  unfold physVortVecR
  simpa using continuous_trigPoly_re32 K (fun k => fourierVort3 k (u k) r)

private lemma continuous_physAdvR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (r : Fin 3) : Continuous (fun x : Torus3 => physAdvR K u x r) := by
  unfold physAdvR
  exact continuous_finsetSum Finset.univ fun j _ =>
    (continuous_physVelR K u j).mul (continuous_physGradMatR32 K u r j)

private lemma galerkinEnstrophy_eq_weighted_sum32 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hdiv : IsDivFreeOn K u) :
    galerkinEnstrophy K (fun _ => u) 0 =
      ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u k r‖ ^ 2 := by
  unfold galerkinEnstrophy
  refine Finset.sum_congr rfl fun k hk => ?_
  have hvisc :
      4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u k r‖ ^ 2 =
        ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierGrad3 k (u k) i j‖ ^ 2 := by
    simp only [Complex.sq_norm, Complex.normSq_apply, fourierGrad3, Fin.sum_univ_three,
      normSq3R, dot3R, kVec, Complex.mul_re, Complex.mul_im, Complex.ofReal_re,
      Complex.ofReal_im, Complex.intCast_re, Complex.intCast_im, Complex.I_re, Complex.I_im,
      zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
    ring
  rw [← (step28_mode_enstrophy_eq_two_strain_eq_grad k (u k) (hdiv k hk)).1, ← hvisc]

private lemma re_sq_eq_norm_sq_loc {z : ℂ} (hz : z.im = 0) : z.re ^ 2 = ‖z‖ ^ 2 := by
  rw [Complex.sq_norm, Complex.normSq_apply, hz]
  ring

private lemma galerkinEnstrophy_eq_phys_grad_integral (K : Finset (Fin 3 → ℤ))
    (hK : IsSymmetricCutoff K) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hreal : IsRealFourierField K u) (hdiv : IsDivFreeOn K u) :
    ∫ x : Torus3, frobSq3R (physGradMatR K u x) ∂torus3Haar =
      galerkinEnstrophy K (fun _ => u) 0 := by
  have hcomp : ∀ i j : Fin 3,
      ∫ x : Torus3, (physGradMatR K u x i j) ^ 2 ∂torus3Haar =
        ∑ k ∈ K, ‖fourierGrad3 k (u k) i j‖ ^ 2 := by
    intro i j
    have hpt : (fun x : Torus3 => (physGradMatR K u x i j) ^ 2) =
        fun x : Torus3 => ‖∑ k ∈ K, fourierGrad3 k (u k) i j * fourierChar3 k x‖ ^ 2 := funext fun x =>
      re_sq_eq_norm_sq_loc ((step31_real_field_phys_is_real K hK u hreal x).2.1 i j)
    rw [hpt, step27_parseval_finite_trig_poly]
  have hint_ij : ∀ i ∈ (Finset.univ : Finset (Fin 3)),
      MeasureTheory.Integrable (fun x : Torus3 => ∑ j : Fin 3, (physGradMatR K u x i j) ^ 2)
        torus3Haar := fun i _ =>
    (continuous_finsetSum Finset.univ fun j _ => (continuous_physGradMatR32 K u i j).pow 2)
      |>.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
  have hint_j : ∀ i j : Fin 3,
      MeasureTheory.Integrable (fun x : Torus3 => (physGradMatR K u x i j) ^ 2) torus3Haar := fun i j =>
    ((continuous_physGradMatR32 K u i j).pow 2).integrable_of_hasCompactSupport
      (HasCompactSupport.of_compactSpace _)
  unfold frobSq3R
  rw [MeasureTheory.integral_finsetSum Finset.univ hint_ij]
  have hswap :
      ∑ i : Fin 3, ∫ x : Torus3, ∑ j : Fin 3, (physGradMatR K u x i j) ^ 2 ∂torus3Haar =
        ∑ i : Fin 3, ∑ j : Fin 3, ∑ k ∈ K, ‖fourierGrad3 k (u k) i j‖ ^ 2 := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [MeasureTheory.integral_finsetSum Finset.univ fun j _ => hint_j i j]
    exact Finset.sum_congr rfl fun j _ => hcomp i j
  rw [hswap]
  simp_rw [Finset.sum_comm (s := Finset.univ) (t := K)]
  unfold galerkinEnstrophy
  refine Finset.sum_congr rfl fun k hk => ?_
  exact (step28_mode_enstrophy_eq_two_strain_eq_grad k (u k) (hdiv k hk)).1

private lemma galerkinEnstrophy_eq_phys_vort_integral (K : Finset (Fin 3 → ℤ))
    (hK : IsSymmetricCutoff K) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hreal : IsRealFourierField K u) :
    ∫ x : Torus3, normSq3R (physVortVecR K u x) ∂torus3Haar =
      galerkinEnstrophy K (fun _ => u) 0 := by
  have hcomp : ∀ r : Fin 3,
      ∫ x : Torus3, (physVortVecR K u x r) ^ 2 ∂torus3Haar =
        ∑ k ∈ K, ‖fourierVort3 k (u k) r‖ ^ 2 := by
    intro r
    have hpt : (fun x : Torus3 => (physVortVecR K u x r) ^ 2) =
        fun x : Torus3 => ‖∑ k ∈ K, fourierVort3 k (u k) r * fourierChar3 k x‖ ^ 2 := funext fun x =>
      re_sq_eq_norm_sq_loc ((step31_real_field_phys_is_real K hK u hreal x).2.2.2 r)
    rw [hpt, step27_parseval_finite_trig_poly]
  have hint_r : ∀ r ∈ (Finset.univ : Finset (Fin 3)),
      MeasureTheory.Integrable (fun x : Torus3 => (physVortVecR K u x r) ^ 2) torus3Haar := fun r _ =>
    ((continuous_physVortVecR32 K u r).pow 2).integrable_of_hasCompactSupport
      (HasCompactSupport.of_compactSpace _)
  have hpt : (fun x : Torus3 => normSq3R (physVortVecR K u x)) =
      fun x : Torus3 => ∑ r : Fin 3, (physVortVecR K u x r) ^ 2 := funext fun x => by
    unfold normSq3R dot3R
    simp only [sq]
  rw [hpt, MeasureTheory.integral_finsetSum Finset.univ hint_r]
  simp_rw [hcomp]
  unfold galerkinEnstrophy
  exact Finset.sum_comm

private lemma galerkinPalinstrophy_eq_phys_lap_integral (K : Finset (Fin 3 → ℤ))
    (hK : IsSymmetricCutoff K) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hreal : IsRealFourierField K u) :
    ∫ x : Torus3, normSq3R (physLapR K u x) ∂torus3Haar =
      galerkinPalinstrophy K (fun _ => u) 0 := by
  have him : ∀ (r : Fin 3) (x : Torus3),
      (trigPoly K (fun k => -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * u k r) x).im = 0 := by
    intro r x
    have h := ofReal_physLapR_eq_C K hK u hreal x r
    have h1 := congrArg Complex.im h
    simpa using h1.symm
  have hcomp : ∀ r : Fin 3,
      ∫ x : Torus3, (physLapR K u x r) ^ 2 ∂torus3Haar =
        ∑ k ∈ K, 16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2 * ‖u k r‖ ^ 2 := by
    intro r
    have hpt : (fun x : Torus3 => (physLapR K u x r) ^ 2) =
        fun x : Torus3 =>
          ‖∑ k ∈ K, (-((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * u k r) * fourierChar3 k x‖ ^ 2 :=
      funext fun x => re_sq_eq_norm_sq_loc (him r x)
    rw [hpt, step27_parseval_finite_trig_poly]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [norm_mul, norm_neg, Complex.norm_real, Real.norm_of_nonneg
      (mul_nonneg (by positivity) (step27_normSq3R_nonneg _)), mul_pow]
    ring
  have hint_r : ∀ r ∈ (Finset.univ : Finset (Fin 3)),
      MeasureTheory.Integrable (fun x : Torus3 => (physLapR K u x r) ^ 2) torus3Haar := fun r _ =>
    ((continuous_physLapR K u r).pow 2).integrable_of_hasCompactSupport
      (HasCompactSupport.of_compactSpace _)
  have hpt : (fun x : Torus3 => normSq3R (physLapR K u x)) =
      fun x : Torus3 => ∑ r : Fin 3, (physLapR K u x r) ^ 2 := funext fun x => by
    unfold normSq3R dot3R
    simp only [sq]
  rw [hpt, MeasureTheory.integral_finsetSum Finset.univ hint_r]
  simp_rw [hcomp]
  rw [Finset.sum_comm]
  unfold galerkinPalinstrophy
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [← Finset.mul_sum]

/-- **Galerkin-to-Physical Laplacian-Advection Stretching Identity**:
for any symmetric, real, divergence-free trigonometric polynomial field `u(t)`,
`galerkinEnstrophyStretching K u t = ∫_{T^3} (Δu(t,x)) · ((u · ∇) u(t,x)) dx`. -/
theorem step32_galerkin_stretching_eq_phys_lap_adv (K : Finset (Fin 3 → ℤ))
    (hK : IsSymmetricCutoff K) (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ)
    (hreal : IsRealFourierField K (u t)) (hdiv : IsDivFreeOn K (u t)) :
    galerkinEnstrophyStretching K u t =
      ∫ x : Torus3, ∑ r : Fin 3, physLapR K (u t) x r * physAdvR K (u t) x r ∂torus3Haar := by
  let lapC : Torus3 → Fin 3 → ℂ := fun x r =>
    ∑ k ∈ K, (-((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * u t k r) * fourierChar3 k x
  let advC : Torus3 → Fin 3 → ℂ := fun x r =>
    ∑ j : Fin 3, trigPoly K (fun p => u t p j) x * physGradMatC K (u t) x r j
  have hlap_eq : ∀ x r, ((physLapR K (u t) x r : ℝ) : ℂ) = lapC x r := fun x r =>
    ofReal_physLapR_eq_C K hK (u t) hreal x r
  have hadv_eq : ∀ x r, ((physAdvR K (u t) x r : ℝ) : ℂ) = advC x r := by
    intro x r
    unfold physAdvR advC
    push_cast
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [ofReal_physVelR_eq_C K hK (u t) hreal x j,
      ofReal_physGradMatR_eq_C32 K hK (u t) hreal x r j]
  have hlap_star : ∀ x r, star (lapC x r) = lapC x r := by
    intro x r
    have h0 := hlap_eq x r
    rw [← h0, Complex.star_def, Complex.conj_ofReal]
  have hadv_expand : ∀ x r,
      advC x r =
        ∑ p ∈ K, ∑ q ∈ K,
          (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
            (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r) * fourierChar3 (p + q) x := by
    intro x r
    unfold advC trigPoly physGradMatC
    simp only [Matrix.of_apply]
    have h1 :
        ∑ j : Fin 3, (∑ p ∈ K, u t p j * fourierChar3 p x) *
            (∑ q ∈ K, fourierGrad3 q (u t q) r j * fourierChar3 q x) =
          ∑ j : Fin 3, ∑ p ∈ K, ∑ q ∈ K,
            (u t p j * fourierGrad3 q (u t q) r j) * fourierChar3 (p + q) x := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => ?_
      rw [step27_fourierChar3_add]
      ring
    rw [h1, Finset.sum_comm]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun q _ => ?_
    simp_rw [← Finset.sum_mul]
    refine congrArg (· * fourierChar3 (p + q) x) ?_
    rw [Finset.mul_sum, Finset.sum_mul]
    unfold fourierGrad3
    refine Finset.sum_congr rfl fun j _ => by ring
  have hint_comp : ∀ r : Fin 3,
      ∫ x : Torus3, star (lapC x r) * advC x r ∂torus3Haar =
        ∑ k ∈ K, -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
          (star (u t k r) * galerkinAdvection K (u t) (u t) k r) := by
    intro r
    have hpoint : ∀ x : Torus3,
        star (lapC x r) * advC x r =
          ∑ k ∈ K, ∑ p ∈ K, ∑ q ∈ K,
            (-((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * star (u t k r) *
              (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r)) *
              fourierChar3 (-k + (p + q)) x := by
      intro x
      rw [hadv_expand x r]
      dsimp only [lapC]
      rw [star_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => ?_
      rw [star_mul', star_mul', star_neg, Complex.star_def, Complex.conj_ofReal,
        ← Complex.star_def]
      simp_rw [step27_fourierChar3_star, step27_fourierChar3_add]
      ring
    simp_rw [hpoint]
    have hint_kpq : ∀ k ∈ K, ∀ p ∈ K, ∀ q ∈ K,
        MeasureTheory.Integrable (fun x : Torus3 =>
          (-((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * star (u t k r) *
            (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
              (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r)) *
            fourierChar3 (-k + (p + q)) x) torus3Haar := fun k _ p _ q _ =>
      (continuous_const.mul (step27_fourierChar3_continuous (-k + (p + q)))).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
    rw [MeasureTheory.integral_finsetSum K (fun k hk =>
      MeasureTheory.integrable_finsetSum K fun p hp =>
        MeasureTheory.integrable_finsetSum K fun q hq => hint_kpq k hk p hp q hq)]
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [MeasureTheory.integral_finsetSum K (fun p hp =>
      MeasureTheory.integrable_finsetSum K fun q hq => hint_kpq k hk p hp q hq)]
    have hsub : ∀ p ∈ K,
        ∫ x : Torus3,
            ∑ q ∈ K,
              (-((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * star (u t k r) *
                (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                  (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r)) *
                fourierChar3 (-k + (p + q)) x ∂torus3Haar =
          ∑ q ∈ K,
            if p + q = k then
              -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * star (u t k r) *
                (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                  (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r)
            else 0 := by
      intro p hp
      rw [MeasureTheory.integral_finsetSum K fun q hq => hint_kpq k hk p hp q hq]
      refine Finset.sum_congr rfl fun q _ => ?_
      rw [MeasureTheory.integral_const_mul, step27_integral_fourierChar3]
      have hiff : (-k + (p + q) = 0) ↔ (p + q = k) := by
        constructor
        · intro h
          have h' := congrArg (k + ·) h
          simpa [add_neg_cancel_left] using h'
        · intro h
          subst h
          simp
      by_cases hpq : p + q = k
      · simp [hpq]
      · have hnz : -k + (p + q) ≠ 0 := fun h => hpq (hiff.mp h)
        simp [hpq, hnz]
    rw [Finset.sum_congr rfl hsub]
    unfold galerkinAdvection
    have hmul_rhs :
        -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
            (star (u t k r) *
              (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                ∑ p ∈ K, ∑ q ∈ K,
                  if p + q = k then (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r else 0)) =
          ∑ p ∈ K, ∑ q ∈ K,
            if p + q = k then
              -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * star (u t k r) *
                (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                  (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r)
            else 0 := by
      have h1 :
          -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
              (star (u t k r) *
                (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                  ∑ p ∈ K, ∑ q ∈ K,
                    if p + q = k then (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r else 0)) =
            (-((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * star (u t k r) *
                (((2 * Real.pi : ℝ) : ℂ) * Complex.I)) *
              ∑ p ∈ K, ∑ q ∈ K,
                if p + q = k then (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r else 0 := by ring
      rw [h1, Finset.mul_sum]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => ?_
      split_ifs <;> ring
    exact hmul_rhs.symm
  have hsumC :
      ∫ x : Torus3, ((∑ r : Fin 3, physLapR K (u t) x r * physAdvR K (u t) x r : ℝ) : ℂ)
        ∂torus3Haar =
        ∑ k ∈ K, -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
          ∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r := by
    have hpt : ∀ x : Torus3,
        ((∑ r : Fin 3, physLapR K (u t) x r * physAdvR K (u t) x r : ℝ) : ℂ) =
          ∑ r : Fin 3, star (lapC x r) * advC x r := by
      intro x
      push_cast
      refine Finset.sum_congr rfl fun r _ => ?_
      rw [hlap_star x r, hlap_eq x r, hadv_eq x r]
    simp_rw [hpt]
    have hint_r : ∀ r ∈ (Finset.univ : Finset (Fin 3)),
        MeasureTheory.Integrable (fun x : Torus3 => star (lapC x r) * advC x r) torus3Haar := by
      intro r _
      have hcont : Continuous (fun x : Torus3 => star (lapC x r) * advC x r) := by
        have hpt' : (fun x : Torus3 => star (lapC x r) * advC x r) =
            fun x : Torus3 => ((physLapR K (u t) x r * physAdvR K (u t) x r : ℝ) : ℂ) :=
          funext fun x => by rw [hlap_star x r, ← hlap_eq x r, ← hadv_eq x r]; push_cast; rfl
        rw [hpt']
        exact Complex.continuous_ofReal.comp
          ((continuous_physLapR K (u t) r).mul (continuous_physAdvR K (u t) r))
      exact hcont.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
    rw [MeasureTheory.integral_finsetSum Finset.univ hint_r]
    simp_rw [hint_comp]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [← Finset.mul_sum]
  rw [integral_complex_ofReal] at hsumC
  have hre := congrArg Complex.re hsumC
  simp only [Complex.ofReal_re] at hre
  have hgal_eq :
      galerkinEnstrophyStretching K u t =
        (∑ k ∈ K, -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
          ∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re := by
    rw [step30_enstrophy_stretching_leray_drop K u t hdiv, re_finset_sum_loc32, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hcast : ∀ z : ℂ,
        (-((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * z).re =
          -(4 * Real.pi ^ 2 * normSq3R (kVec k) * z.re) := fun z => by
      rw [Complex.mul_re, Complex.neg_re, Complex.neg_im, Complex.ofReal_re, Complex.ofReal_im]
      ring
    rw [hcast, re_finset_sum_loc32]
  rw [hgal_eq, ← hre]

/-- **Pointwise 3D Tensor Identity `-tr(A² Aᵀ) = -tr(S³) + ¼ ωᵀ S ω`**
for any divergence-free velocity gradient `A = ∇u = S + ½ W`. -/
theorem step32_pointwise_neg_tr_A2AT_eq_betchov (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hdiv : IsDivFreeOn K u) (x : Torus3) :
    -(∑ r : Fin 3, ∑ j : Fin 3, ∑ m : Fin 3,
        physGradMatR K u x r m * physGradMatR K u x j m * physGradMatR K u x r j) =
      -Matrix.trace (physStrainMatR K u x * physStrainMatR K u x * physStrainMatR K u x) +
        (1 / 4 : ℝ) * quadForm3R (physStrainMatR K u x) (physVortVecR K u x) := by
  obtain ⟨hS, hω0, hω1, hω2⟩ := step31_phys_strain_vort_from_grad K u x
  have htr : physGradMatR K u x 0 0 + physGradMatR K u x 1 1 + physGradMatR K u x 2 2 = 0 := by
    have h0 := (step31_phys_incompressible_and_sym_trace_free K u hdiv x).1
    unfold Matrix.trace Matrix.diag at h0
    rwa [Fin.sum_univ_three] at h0
  have h22 : physGradMatR K u x 2 2 = -(physGradMatR K u x 0 0 + physGradMatR K u x 1 1) := by
    linarith
  unfold Matrix.trace Matrix.diag quadForm3R
  simp only [Matrix.mul_apply, Fin.sum_univ_three, hS, hω0, hω1, hω2]
  rw [h22]
  ring

/-- **Exact Physical-Space Galerkin–Betchov Vortex-Stretching Identity**:
at every finite cutoff `K`, `galerkinEnstrophyStretching K u t` equals all three exact physical-space
1956 Betchov integrals with zero truncation error:
`∫ ω · (S ω) dx = -4 ∫ det(S) dx = -(4/3) ∫ tr(S³) dx`. -/
theorem step32_galerkin_stretching_eq_phys_vortex_stretching_and_betchov
    (K : Finset (Fin 3 → ℤ)) (hK : IsSymmetricCutoff K)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ)
    (hreal : IsRealFourierField K (u t)) (hdiv : IsDivFreeOn K (u t)) :
    (galerkinEnstrophyStretching K u t =
      ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar) ∧
    (galerkinEnstrophyStretching K u t =
      -4 * ∫ x : Torus3, Matrix.det (physStrainMatR K (u t) x) ∂torus3Haar) ∧
    (galerkinEnstrophyStretching K u t =
      -(4 / 3 : ℝ) *
        ∫ x : Torus3,
          Matrix.trace (physStrainMatR K (u t) x * physStrainMatR K (u t) x * physStrainMatR K (u t) x)
          ∂torus3Haar) := by
  let c2piI3 : ℂ := (((2 * Real.pi : ℝ) : ℂ) * Complex.I) ^ 3
  let C_gal : ℂ :=
    c2piI3 * ∑ s ∈ K, ∑ p ∈ K, ∑ q ∈ K,
      if s + p + q = 0 then
        (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((s m : ℤ) : ℂ)) *
          (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
          (∑ r : Fin 3, u t s r * u t q r)
      else 0
  let C_phys : ℂ :=
    -c2piI3 * ∑ s ∈ K, ∑ p ∈ K, ∑ q ∈ K,
      if s + p + q = 0 then
        (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((p m : ℤ) : ℂ)) *
          (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
          (∑ r : Fin 3, u t s r * u t q r)
      else 0
  have hCgal_eq : C_gal.re = galerkinEnstrophyStretching K u t := by
    have hbij :
        C_gal =
          -∑ k ∈ K, ((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
            ∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r := by
      have h1 :
          ∑ s ∈ K, ∑ p ∈ K, ∑ q ∈ K,
              (if s + p + q = 0 then
                (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((s m : ℤ) : ℂ)) *
                  (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                  (∑ r : Fin 3, u t s r * u t q r)
              else 0) =
            ∑ k ∈ K, ∑ p ∈ K, ∑ q ∈ K,
              (if p + q = k then
                (∑ m : Fin 3, ((k m : ℤ) : ℂ) * ((k m : ℤ) : ℂ)) *
                  (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                  (∑ r : Fin 3, star (u t k r) * u t q r)
              else 0) := by
        refine Finset.sum_bij (fun s _ => -s) (fun s hs => hK s hs)
          (fun _ _ _ _ h => neg_inj.mp h) (fun k hk => ⟨-k, hK k hk, neg_neg k⟩) ?_
        intro s hs
        refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
        have htri : (s + p + q = 0) ↔ (p + q = -s) := by
          constructor
          · intro h
            have h' := congrArg (· - s) h
            simpa [add_comm, add_left_comm, add_assoc] using h'
          · intro h
            rw [← add_neg_cancel s, add_comm s (-s), add_assoc, ← h]
            ring
        by_cases hspq : s + p + q = 0
        · have hspq' : p + q = -s := htri.mp hspq
          simp only [hspq, hspq', ↓reduceIte, Pi.neg_apply, Int.cast_neg, neg_mul, mul_neg, neg_neg]
          have hr : (∑ r : Fin 3, u t s r * u t q r) = ∑ r : Fin 3, star (u t (-s) r) * u t q r := by
            refine Finset.sum_congr rfl fun r _ => ?_
            rw [hreal s hs r, star_star]
          rw [hr]
        · have hspq' : ¬(p + q = -s) := fun h => hspq (htri.mpr h)
          simp [hspq, hspq']
      dsimp only [C_gal]
      rw [h1, Finset.mul_sum]
      have hsub_neg :
          ∑ k ∈ K, c2piI3 * ∑ p ∈ K, ∑ q ∈ K,
              (if p + q = k then
                (∑ m : Fin 3, ((k m : ℤ) : ℂ) * ((k m : ℤ) : ℂ)) *
                  (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                  (∑ r : Fin 3, star (u t k r) * u t q r)
              else 0) =
            -∑ k ∈ K, ((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
              ∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r := by
        rw [← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun k _ => ?_
        have hc_eq :
            c2piI3 * (∑ m : Fin 3, ((k m : ℤ) : ℂ) * ((k m : ℤ) : ℂ)) =
              -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * (((2 * Real.pi : ℝ) : ℂ) * Complex.I) := by
          dsimp only [c2piI3]
          unfold normSq3R dot3R kVec
          simp only [Fin.sum_univ_three]
          push_cast
          have hI3 : Complex.I ^ 3 = -Complex.I := by
            calc
              Complex.I ^ 3 = Complex.I ^ 2 * Complex.I := by ring
              _ = -Complex.I := by rw [Complex.I_sq]; ring
          ring_nf
          rw [hI3]
          ring
        have hl :
            c2piI3 *
                ∑ p ∈ K, ∑ q ∈ K,
                  (if p + q = k then
                    (∑ m : Fin 3, ((k m : ℤ) : ℂ) * ((k m : ℤ) : ℂ)) *
                      (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                      (∑ r : Fin 3, star (u t k r) * u t q r)
                  else 0) =
              -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
                (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                  ∑ p ∈ K, ∑ q ∈ K,
                    if p + q = k then
                      (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, star (u t k r) * u t q r)
                    else 0) := by
          rw [Finset.mul_sum]
          have hright :
              -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
                  (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                    ∑ p ∈ K, ∑ q ∈ K,
                      if p + q = k then
                        (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, star (u t k r) * u t q r)
                      else 0) =
                (-((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * (((2 * Real.pi : ℝ) : ℂ) * Complex.I)) *
                  ∑ p ∈ K, ∑ q ∈ K,
                    if p + q = k then
                      (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, star (u t k r) * u t q r)
                    else 0 := by ring
          rw [hright, Finset.mul_sum]
          refine Finset.sum_congr rfl fun p _ => ?_
          rw [Finset.mul_sum, Finset.mul_sum]
          refine Finset.sum_congr rfl fun q _ => ?_
          split_ifs
          · calc
              c2piI3 * ((∑ m : Fin 3, ((k m : ℤ) : ℂ) * ((k m : ℤ) : ℂ)) *
                    (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                    (∑ r : Fin 3, star (u t k r) * u t q r)) =
                  (c2piI3 * (∑ m : Fin 3, ((k m : ℤ) : ℂ) * ((k m : ℤ) : ℂ))) *
                    ((∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                      (∑ r : Fin 3, star (u t k r) * u t q r)) := by ring
              _ = (-((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
                    (((2 * Real.pi : ℝ) : ℂ) * Complex.I)) *
                      ((∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                        (∑ r : Fin 3, star (u t k r) * u t q r)) := by rw [hc_eq]
          · simp
        rw [hl, neg_mul_eq_neg_mul]
        refine congrArg (-((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * ·) ?_
        unfold galerkinAdvection
        have hr : ∀ r : Fin 3,
            star (u t k r) * (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                ∑ p ∈ K, ∑ q ∈ K,
                  if p + q = k then (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r else 0) =
              ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                ∑ p ∈ K, ∑ q ∈ K,
                  if p + q = k then
                    (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * (star (u t k r) * u t q r)
                  else 0 := by
          intro r
          have hcomm :
              star (u t k r) * (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                  ∑ p ∈ K, ∑ q ∈ K,
                    if p + q = k then (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r else 0) =
                ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                  (star (u t k r) * ∑ p ∈ K, ∑ q ∈ K,
                    if p + q = k then (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r else 0) := by
            ring
          rw [hcomm, Finset.mul_sum]
          refine congrArg (((2 * Real.pi : ℝ) : ℂ) * Complex.I * ·)
            (Finset.sum_congr rfl fun p _ => ?_)
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun q _ => ?_
          split_ifs <;> ring
        rw [Finset.sum_congr rfl fun r _ => hr r, ← Finset.mul_sum]
        refine congrArg (((2 * Real.pi : ℝ) : ℂ) * Complex.I * ·) ?_
        have hswap_r :
            (∑ r : Fin 3, ∑ p ∈ K, ∑ q ∈ K,
                if p + q = k then (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * (star (u t k r) * u t q r)
                else 0) =
              ∑ p ∈ K, ∑ q ∈ K,
                if p + q = k then
                  (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, star (u t k r) * u t q r)
                else 0 := by
          simp only [Fin.sum_univ_three, ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
          split_ifs <;> ring
        exact hswap_r.symm
      exact hsub_neg
    rw [hbij, Complex.neg_re, re_finset_sum_loc32, step30_enstrophy_stretching_leray_drop K u t hdiv]
    congr 1
    refine Finset.sum_congr rfl fun k _ => ?_
    have hcast : ∀ z : ℂ,
        (((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * z).re =
          4 * Real.pi ^ 2 * normSq3R (kVec k) * z.re := fun z => by
      rw [Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, zero_mul, sub_zero]
    rw [hcast, re_finset_sum_loc32]
  have hCphys_eq :
      C_phys =
        -(∫ x : Torus3, ∑ r : Fin 3, ∑ j : Fin 3, ∑ m : Fin 3,
            physGradMatC K (u t) x r m * physGradMatC K (u t) x j m *
              physGradMatC K (u t) x r j ∂torus3Haar) := by
    have hexpand : ∀ x : Torus3,
        (∑ r : Fin 3, ∑ j : Fin 3, ∑ m : Fin 3,
            physGradMatC K (u t) x r m * physGradMatC K (u t) x j m *
              physGradMatC K (u t) x r j) =
          ∑ s ∈ K, ∑ p ∈ K, ∑ q ∈ K,
            (c2piI3 *
              (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((p m : ℤ) : ℂ)) *
              (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
              (∑ r : Fin 3, u t s r * u t q r)) * fourierChar3 (s + p + q) x := by
      intro x
      have hterm : ∀ r j m : Fin 3,
          physGradMatC K (u t) x r m * physGradMatC K (u t) x j m * physGradMatC K (u t) x r j =
            ∑ s ∈ K, ∑ p ∈ K, ∑ q ∈ K,
              (fourierGrad3 s (u t s) r m * fourierGrad3 p (u t p) j m *
                fourierGrad3 q (u t q) r j) * fourierChar3 (s + p + q) x := fun r j m => by
        unfold physGradMatC
        simp only [Matrix.of_apply]
        exact triple_trig_sum32 K (fun s => fourierGrad3 s (u t s) r m)
          (fun p => fourierGrad3 p (u t p) j m) (fun q => fourierGrad3 q (u t q) r j) x
      simp_rw [hterm]
      have hswap :
          (∑ r : Fin 3, ∑ j : Fin 3, ∑ m : Fin 3, ∑ s ∈ K, ∑ p ∈ K, ∑ q ∈ K,
              (fourierGrad3 s (u t s) r m * fourierGrad3 p (u t p) j m *
                fourierGrad3 q (u t q) r j) * fourierChar3 (s + p + q) x) =
            ∑ s ∈ K, ∑ p ∈ K, ∑ q ∈ K, ∑ r : Fin 3, ∑ j : Fin 3, ∑ m : Fin 3,
              (fourierGrad3 s (u t s) r m * fourierGrad3 p (u t p) j m *
                fourierGrad3 q (u t q) r j) * fourierChar3 (s + p + q) x := by
        simp only [Fin.sum_univ_three, Finset.sum_add_distrib]
      rw [hswap]
      refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun p _ =>
        Finset.sum_congr rfl fun q _ => ?_
      dsimp only [c2piI3]
      unfold fourierGrad3
      simp only [Fin.sum_univ_three]
      ring
    simp_rw [hexpand]
    have hint_spq : ∀ s ∈ K, ∀ p ∈ K, ∀ q ∈ K,
        MeasureTheory.Integrable (fun x : Torus3 =>
          (c2piI3 *
            (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((p m : ℤ) : ℂ)) *
            (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
            (∑ r : Fin 3, u t s r * u t q r)) * fourierChar3 (s + p + q) x) torus3Haar :=
      fun s _ p _ q _ =>
        (continuous_const.mul (step27_fourierChar3_continuous (s + p + q))).integrable_of_hasCompactSupport
          (HasCompactSupport.of_compactSpace _)
    rw [MeasureTheory.integral_finsetSum K (fun s hs =>
      MeasureTheory.integrable_finsetSum K fun p hp =>
        MeasureTheory.integrable_finsetSum K fun q hq => hint_spq s hs p hp q hq)]
    have hsplit :
        ∑ s ∈ K, ∫ x : Torus3,
            ∑ p ∈ K, ∑ q ∈ K,
              (c2piI3 *
                (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((p m : ℤ) : ℂ)) *
                (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                (∑ r : Fin 3, u t s r * u t q r)) * fourierChar3 (s + p + q) x ∂torus3Haar =
          c2piI3 * ∑ s ∈ K, ∑ p ∈ K, ∑ q ∈ K,
            if s + p + q = 0 then
              (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((p m : ℤ) : ℂ)) *
                (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                (∑ r : Fin 3, u t s r * u t q r)
            else 0 := by
      conv_rhs => rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun s hs => ?_
      rw [MeasureTheory.integral_finsetSum K fun p hp =>
        MeasureTheory.integrable_finsetSum K fun q hq => hint_spq s hs p hp q hq]
      conv_rhs => rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun p hp => ?_
      rw [MeasureTheory.integral_finsetSum K fun q hq => hint_spq s hs p hp q hq]
      conv_rhs => rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => ?_
      rw [MeasureTheory.integral_const_mul, step27_integral_fourierChar3]
      by_cases hspq : s + p + q = 0
      · simp [hspq, mul_assoc]
      · simp [hspq]
    rw [hsplit]
    dsimp only [C_phys]
    ring
  have hC_eq : C_gal = C_phys := by
    let T : ℂ :=
      ∑ s ∈ K, ∑ p ∈ K, ∑ q ∈ K,
        if s + p + q = 0 then
          (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((q m : ℤ) : ℂ)) *
            (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
            (∑ r : Fin 3, u t s r * u t q r)
        else 0
    have hdiff : C_gal - C_phys = -c2piI3 * T := by
      dsimp only [C_gal, C_phys, T]
      have hsub :
          c2piI3 * ∑ s ∈ K, ∑ p ∈ K, ∑ q ∈ K,
              (if s + p + q = 0 then
                (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((s m : ℤ) : ℂ)) *
                  (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                  (∑ r : Fin 3, u t s r * u t q r)
              else 0) -
            (-c2piI3 * ∑ s ∈ K, ∑ p ∈ K, ∑ q ∈ K,
              (if s + p + q = 0 then
                (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((p m : ℤ) : ℂ)) *
                  (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                  (∑ r : Fin 3, u t s r * u t q r)
              else 0)) =
            -c2piI3 * ∑ s ∈ K, ∑ p ∈ K, ∑ q ∈ K,
              -((if s + p + q = 0 then
                  (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((s m : ℤ) : ℂ)) *
                    (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                    (∑ r : Fin 3, u t s r * u t q r)
                else 0) +
                (if s + p + q = 0 then
                  (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((p m : ℤ) : ℂ)) *
                    (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                    (∑ r : Fin 3, u t s r * u t q r)
                else 0)) := by
        have hfact : ∀ a b : ℂ, c2piI3 * a - (-c2piI3 * b) = -c2piI3 * -(a + b) := fun a b => by ring
        rw [hfact, ← Finset.sum_add_distrib, ← Finset.sum_neg_distrib]
        refine congrArg (-c2piI3 * ·) (Finset.sum_congr rfl fun s _ => ?_)
        rw [← Finset.sum_add_distrib, ← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [← Finset.sum_add_distrib, ← Finset.sum_neg_distrib]
      rw [hsub]
      refine congrArg (-c2piI3 * ·) (Finset.sum_congr rfl fun s _ =>
        Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_)
      by_cases hspq : s + p + q = 0
      · simp only [hspq, ↓reduceIte]
        have hqm : ∀ m : Fin 3, ((s m : ℤ) : ℂ) + ((p m : ℤ) : ℂ) = -((q m : ℤ) : ℂ) := by
          intro m
          have hm := congr_fun hspq m
          simp only [Pi.add_apply, Pi.zero_apply] at hm
          have hz : s m + p m = -q m := by omega
          exact_mod_cast hz
        have hcomb : ∀ m : Fin 3,
            ((s m : ℤ) : ℂ) * ((s m : ℤ) : ℂ) + ((s m : ℤ) : ℂ) * ((p m : ℤ) : ℂ) =
              ((s m : ℤ) : ℂ) * (-((q m : ℤ) : ℂ)) := fun m => by
          rw [← mul_add, hqm m]
        have hfac :
            -(∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((s m : ℤ) : ℂ) +
                ∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((p m : ℤ) : ℂ)) =
              ∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((q m : ℤ) : ℂ) := by
          simp only [Fin.sum_univ_three]
          calc
            -((s 0 : ℂ) * (s 0 : ℂ) + (s 1 : ℂ) * (s 1 : ℂ) + (s 2 : ℂ) * (s 2 : ℂ) +
                ((s 0 : ℂ) * (p 0 : ℂ) + (s 1 : ℂ) * (p 1 : ℂ) + (s 2 : ℂ) * (p 2 : ℂ))) =
              -(((s 0 : ℂ) * (s 0 : ℂ) + (s 0 : ℂ) * (p 0 : ℂ)) +
                ((s 1 : ℂ) * (s 1 : ℂ) + (s 1 : ℂ) * (p 1 : ℂ)) +
                ((s 2 : ℂ) * (s 2 : ℂ) + (s 2 : ℂ) * (p 2 : ℂ))) := by ring
            _ = -((s 0 : ℂ) * -(q 0 : ℂ) + (s 1 : ℂ) * -(q 1 : ℂ) + (s 2 : ℂ) * -(q 2 : ℂ)) := by
              rw [hcomb 0, hcomb 1, hcomb 2]
            _ = (s 0 : ℂ) * (q 0 : ℂ) + (s 1 : ℂ) * (q 1 : ℂ) + (s 2 : ℂ) * (q 2 : ℂ) := by ring
        calc
            -((∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((s m : ℤ) : ℂ)) *
                  (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                  (∑ r : Fin 3, u t s r * u t q r) +
                (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((p m : ℤ) : ℂ)) *
                  (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                  (∑ r : Fin 3, u t s r * u t q r)) =
              -(∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((s m : ℤ) : ℂ) +
                  ∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((p m : ℤ) : ℂ)) *
                (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                (∑ r : Fin 3, u t s r * u t q r) := by ring
          _ = (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((q m : ℤ) : ℂ)) *
                (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                (∑ r : Fin 3, u t s r * u t q r) := by rw [hfac]
      · simp [hspq]
    have hT_swap :
        T =
          ∑ s ∈ K, ∑ p ∈ K, ∑ q ∈ K,
            if s + p + q = 0 then
              (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((q m : ℤ) : ℂ)) *
                (∑ j : Fin 3, u t p j * ((s j : ℤ) : ℂ)) *
                (∑ r : Fin 3, u t s r * u t q r)
            else 0 := by
      dsimp only [T]
      rw [Finset.sum_comm]
      have hmid :
          ∑ p ∈ K, ∑ s ∈ K, ∑ q ∈ K,
              (if s + p + q = 0 then
                (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((q m : ℤ) : ℂ)) *
                  (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                  (∑ r : Fin 3, u t s r * u t q r)
              else 0) =
            ∑ q ∈ K, ∑ p ∈ K, ∑ s ∈ K,
              if s + p + q = 0 then
                (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((q m : ℤ) : ℂ)) *
                  (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                  (∑ r : Fin 3, u t s r * u t q r)
              else 0 := by
        have h1 :
            ∑ p ∈ K, ∑ s ∈ K, ∑ q ∈ K,
                (if s + p + q = 0 then
                  (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((q m : ℤ) : ℂ)) *
                    (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                    (∑ r : Fin 3, u t s r * u t q r)
                else 0) =
              ∑ p ∈ K, ∑ q ∈ K, ∑ s ∈ K,
                if s + p + q = 0 then
                  (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((q m : ℤ) : ℂ)) *
                    (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                    (∑ r : Fin 3, u t s r * u t q r)
                else 0 :=
          Finset.sum_congr rfl fun p _ => Finset.sum_comm
        rw [h1, Finset.sum_comm]
      rw [hmid]
      refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun p _ =>
        Finset.sum_congr rfl fun q _ => ?_
      have hcomm : q + p + s = s + p + q := by ring
      by_cases hspq : s + p + q = 0
      · have hqps : q + p + s = 0 := hcomm.trans hspq
        simp only [hqps, hspq, ↓reduceIte]
        have hm : (∑ m : Fin 3, ((q m : ℤ) : ℂ) * ((s m : ℤ) : ℂ)) =
            ∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((q m : ℤ) : ℂ) :=
          Finset.sum_congr rfl fun m _ => mul_comm _ _
        have hr : (∑ r : Fin 3, u t q r * u t s r) =
            ∑ r : Fin 3, u t s r * u t q r :=
          Finset.sum_congr rfl fun r _ => mul_comm _ _
        rw [hm, hr]
      · have hqps : ¬(q + p + s = 0) := fun h => hspq (hcomm.symm.trans h)
        simp [hqps, hspq]
    have hT_add : T + T = 0 := by
      conv_lhs =>
        arg 1
        dsimp only [T]
      conv_lhs =>
        arg 2
        rw [hT_swap]
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_eq_zero fun s _ => ?_
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_eq_zero fun p hp => ?_
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_eq_zero fun q _ => ?_
      by_cases hspq : s + p + q = 0
      · simp only [hspq, ↓reduceIte]
        have hqs_p : ∀ j : Fin 3, ((q j : ℤ) : ℂ) + ((s j : ℤ) : ℂ) = -((p j : ℤ) : ℂ) := by
          intro j
          have hj := congr_fun hspq j
          simp only [Pi.add_apply, Pi.zero_apply] at hj
          have hz : q j + s j = -p j := by omega
          exact_mod_cast hz
        have hdivp : ∑ j : Fin 3, u t p j * (((q j : ℤ) : ℂ) + ((s j : ℤ) : ℂ)) = 0 := by
          simp_rw [hqs_p, mul_neg, Finset.sum_neg_distrib]
          have h0 : ∑ j : Fin 3, u t p j * ((p j : ℤ) : ℂ) = 0 := by
            simpa only [mul_comm] using hdiv p hp
          rw [h0, neg_zero]
        calc
          (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((q m : ℤ) : ℂ)) *
                (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) *
                (∑ r : Fin 3, u t s r * u t q r) +
              (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((q m : ℤ) : ℂ)) *
                (∑ j : Fin 3, u t p j * ((s j : ℤ) : ℂ)) *
                (∑ r : Fin 3, u t s r * u t q r) =
            (∑ m : Fin 3, ((s m : ℤ) : ℂ) * ((q m : ℤ) : ℂ)) *
              (∑ j : Fin 3, u t p j * (((q j : ℤ) : ℂ) + ((s j : ℤ) : ℂ))) *
              (∑ r : Fin 3, u t s r * u t q r) := by
              simp only [mul_add, Finset.sum_add_distrib]
              ring
          _ = 0 := by rw [hdivp, mul_zero, zero_mul]
      · simp [hspq]
    have hT0 : T = 0 := by
      have : (2 : ℂ) * T = 0 := by
        calc
          (2 : ℂ) * T = T + T := two_mul T
          _ = 0 := hT_add
      exact (mul_eq_zero.mp this).resolve_left two_ne_zero
    rw [hT0, mul_zero] at hdiff
    exact sub_eq_zero.mp hdiff
  have hCphys_re :
      C_phys.re =
        -(∫ x : Torus3, ∑ r : Fin 3, ∑ j : Fin 3, ∑ m : Fin 3,
            physGradMatR K (u t) x r m * physGradMatR K (u t) x j m *
              physGradMatR K (u t) x r j ∂torus3Haar) := by
    have hcast :
        -((∫ x : Torus3, ∑ r : Fin 3, ∑ j : Fin 3, ∑ m : Fin 3,
            physGradMatC K (u t) x r m * physGradMatC K (u t) x j m *
              physGradMatC K (u t) x r j ∂torus3Haar)) =
          -((∫ x : Torus3, ((∑ r : Fin 3, ∑ j : Fin 3, ∑ m : Fin 3,
              physGradMatR K (u t) x r m * physGradMatR K (u t) x j m *
                physGradMatR K (u t) x r j : ℝ) : ℂ) ∂torus3Haar)) := by
      congr 2
      funext x
      push_cast
      simp only [ofReal_physGradMatR_eq_C32 K hK (u t) hreal x]
    rw [hCphys_eq, hcast, integral_complex_ofReal, Complex.neg_re, Complex.ofReal_re]
  have hstretch_trA :
      galerkinEnstrophyStretching K u t =
        -(∫ x : Torus3, ∑ r : Fin 3, ∑ j : Fin 3, ∑ m : Fin 3,
            physGradMatR K (u t) x r m * physGradMatR K (u t) x j m *
              physGradMatR K (u t) x r j ∂torus3Haar) := by
    rw [← hCgal_eq, hC_eq, hCphys_re]
  have hcont_trS3 :
      Continuous (fun x : Torus3 =>
        Matrix.trace (physStrainMatR K (u t) x * physStrainMatR K (u t) x * physStrainMatR K (u t) x)) := by
    unfold Matrix.trace Matrix.diag
    exact continuous_finsetSum Finset.univ fun i _ =>
      continuous_finsetSum Finset.univ fun k _ =>
        (continuous_finsetSum Finset.univ fun j _ =>
          (continuous_physStrainMatR32 K (u t) i j).mul (continuous_physStrainMatR32 K (u t) j k)).mul
          (continuous_physStrainMatR32 K (u t) k i)
  have hcont_quad :
      Continuous (fun x : Torus3 => quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x)) := by
    unfold quadForm3R
    exact continuous_finsetSum Finset.univ fun i _ =>
      continuous_finsetSum Finset.univ fun j _ =>
        ((continuous_physVortVecR32 K (u t) i).mul (continuous_physStrainMatR32 K (u t) i j)).mul
          (continuous_physVortVecR32 K (u t) j)
  have hint_trS3 :
      MeasureTheory.Integrable (fun x : Torus3 =>
        Matrix.trace (physStrainMatR K (u t) x * physStrainMatR K (u t) x * physStrainMatR K (u t) x))
        torus3Haar :=
    hcont_trS3.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
  have hint_quad :
      MeasureTheory.Integrable
        (fun x : Torus3 => quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x))
        torus3Haar :=
    hcont_quad.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
  have hsplit_betchov :
      -(∫ x : Torus3, ∑ r : Fin 3, ∑ j : Fin 3, ∑ m : Fin 3,
          physGradMatR K (u t) x r m * physGradMatR K (u t) x j m *
            physGradMatR K (u t) x r j ∂torus3Haar) =
        -(∫ x : Torus3,
            Matrix.trace (physStrainMatR K (u t) x * physStrainMatR K (u t) x * physStrainMatR K (u t) x)
            ∂torus3Haar) +
          (1 / 4 : ℝ) *
            ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar := by
    have hpt :
        (fun x : Torus3 => -(∑ r : Fin 3, ∑ j : Fin 3, ∑ m : Fin 3,
            physGradMatR K (u t) x r m * physGradMatR K (u t) x j m *
              physGradMatR K (u t) x r j)) =
          fun x : Torus3 =>
            -Matrix.trace (physStrainMatR K (u t) x * physStrainMatR K (u t) x * physStrainMatR K (u t) x) +
              (1 / 4 : ℝ) * quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) :=
      funext fun x => step32_pointwise_neg_tr_A2AT_eq_betchov K (u t) hdiv x
    have hint_neg_trS3 :
        MeasureTheory.Integrable (fun x : Torus3 =>
          -Matrix.trace (physStrainMatR K (u t) x * physStrainMatR K (u t) x * physStrainMatR K (u t) x))
          torus3Haar :=
      hcont_trS3.neg.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
    rw [← MeasureTheory.integral_neg, hpt,
      MeasureTheory.integral_add hint_neg_trS3 (hint_quad.const_mul _),
      MeasureTheory.integral_neg, MeasureTheory.integral_const_mul]
  obtain ⟨hB1, hB2⟩ := step31_phys_betchov_vortex_stretching_identity K hK (u t) hreal hdiv
  have hpart1 :
      galerkinEnstrophyStretching K u t =
        ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar := by
    linarith
  exact ⟨hpart1, by linarith, by linarith⟩

/-- **Exact Physical-Space Galerkin–Betchov Enstrophy ODE**:
for every `IsGalerkinNSSolution`, `Ω'(t) = -2 ν P(t) + 2 ∫ ω · Sω = -2 ν P(t) - 8 ∫ det S`. -/
theorem step32_galerkin_enstrophy_exact_phys_betchov_ode
    (K : Finset (Fin 3 → ℤ)) (ν : ℝ) (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hsol : IsGalerkinNSSolution K ν u) (t : ℝ) :
    HasDerivAt (galerkinEnstrophy K u)
      (-2 * ν * galerkinPalinstrophy K u t +
        2 * ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar) t ∧
    HasDerivAt (galerkinEnstrophy K u)
      (-2 * ν * galerkinPalinstrophy K u t -
        8 * ∫ x : Torus3, Matrix.det (physStrainMatR K (u t) x) ∂torus3Haar) t := by
  have hderiv := step30_galerkin_enstrophy_exact_deriv K ν u hsol t
  obtain ⟨h1, h2, _⟩ :=
    step32_galerkin_stretching_eq_phys_vortex_stretching_and_betchov K hsol.symK u t
      (hsol.realField t) (hsol.divFree t)
  constructor
  · rwa [← h1]
  · rw [h2] at hderiv
    convert hderiv using 2
    ring

private lemma shellRadius_eq_zero_iff32 (k : Fin 3 → ℤ) : shellRadius k = 0 ↔ k = 0 := by
  unfold shellRadius
  constructor
  · intro h
    funext i
    have h0 : (k 0).natAbs = 0 := Nat.eq_zero_of_le_zero (h ▸ le_max_left _ _)
    have h12 : max (k 1).natAbs (k 2).natAbs = 0 := Nat.eq_zero_of_le_zero (h ▸ le_max_right _ _)
    have h1 : (k 1).natAbs = 0 := Nat.eq_zero_of_le_zero (h12 ▸ le_max_left _ _)
    have h2 : (k 2).natAbs = 0 := Nat.eq_zero_of_le_zero (h12 ▸ le_max_right _ _)
    fin_cases i
    · exact Int.natAbs_eq_zero.mp h0
    · exact Int.natAbs_eq_zero.mp h1
    · exact Int.natAbs_eq_zero.mp h2
  · intro hk
    subst hk
    simp

private lemma shellRadius_sq_le_normSq32 (k : Fin 3 → ℤ) :
    ((shellRadius k : ℝ) ^ 2) ≤ normSq3R (kVec k) := by
  have hi_le : ∀ i : Fin 3, ((k i).natAbs : ℝ) ^ 2 ≤ normSq3R (kVec k) := by
    intro i
    have hsq_eq : ((k i).natAbs : ℝ) ^ 2 = (kVec k i) ^ 2 := by
      unfold kVec; simp
    rw [hsq_eq]
    have hsum : normSq3R (kVec k) = ∑ j : Fin 3, (kVec k j) ^ 2 := by
      unfold normSq3R dot3R; simp only [sq]
    rw [hsum]
    exact Finset.single_le_sum (fun j _ => sq_nonneg (kVec k j)) (Finset.mem_univ i)
  unfold shellRadius
  rcases le_total (k 1).natAbs (k 2).natAbs with h12 | h12 <;>
    rcases le_total (k 0).natAbs (max (k 1).natAbs (k 2).natAbs) with h0 | h0
  · rw [max_eq_right h0, max_eq_right h12]; exact hi_le 2
  · rw [max_eq_left h0]; exact hi_le 0
  · rw [max_eq_right h0, max_eq_left h12]; exact hi_le 1
  · rw [max_eq_left h0]; exact hi_le 0

private def box1_32 (m : ℕ) : Finset ℤ := Finset.Icc (-(m : ℤ)) (m : ℤ)

private lemma mem_box1_32_iff (m : ℕ) (z : ℤ) : z ∈ box1_32 m ↔ z.natAbs ≤ m := by
  unfold box1_32; rw [Finset.mem_Icc]; omega

private lemma card_box1_32 (m : ℕ) : (box1_32 m).card = 2 * m + 1 := by
  unfold box1_32; rw [Int.card_Icc]; omega

private def triadEmb32 : ℤ × ℤ × ℤ ↪ Fin 3 → ℤ where
  toFun p := ![p.1, p.2.1, p.2.2]
  inj' p q h := by
    have h0 : p.1 = q.1 := congr_fun h 0
    have h1 : p.2.1 = q.2.1 := congr_fun h 1
    have h2 : p.2.2 = q.2.2 := congr_fun h 2
    exact Prod.ext h0 (Prod.ext h1 h2)

private def cube3_32 (m : ℕ) : Finset (Fin 3 → ℤ) :=
  (box1_32 m ×ˢ (box1_32 m ×ˢ box1_32 m)).map triadEmb32

private lemma mem_cube3_32_iff (m : ℕ) (k : Fin 3 → ℤ) : k ∈ cube3_32 m ↔ shellRadius k ≤ m := by
  unfold cube3_32
  rw [Finset.mem_map]
  constructor
  · rintro ⟨⟨a, b, c⟩, habc, rfl⟩
    simp only [Finset.mem_product, mem_box1_32_iff] at habc
    change max a.natAbs (max b.natAbs c.natAbs) ≤ m
    exact max_le habc.1 (max_le habc.2.1 habc.2.2)
  · intro hk
    refine ⟨(k 0, k 1, k 2), ?_, ?_⟩
    · simp only [Finset.mem_product, mem_box1_32_iff]
      unfold shellRadius at hk
      exact ⟨le_trans (le_max_left _ _) hk,
        le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hk,
        le_trans (le_trans (le_max_right _ _) (le_max_right _ _)) hk⟩
    · ext i; fin_cases i <;> rfl

private lemma card_cube3_32 (m : ℕ) : (cube3_32 m).card = (2 * m + 1) ^ 3 := by
  unfold cube3_32; rw [Finset.card_map, Finset.card_product, Finset.card_product, card_box1_32]; ring

private def shell3_32 (m : ℕ) : Finset (Fin 3 → ℤ) := cube3_32 m \ cube3_32 (m - 1)

private lemma mem_shell3_32_iff {m : ℕ} (hm : 1 ≤ m) (k : Fin 3 → ℤ) :
    k ∈ shell3_32 m ↔ shellRadius k = m := by
  unfold shell3_32; rw [Finset.mem_sdiff, mem_cube3_32_iff, mem_cube3_32_iff]; omega

private lemma card_shell3_32_le {m : ℕ} (hm : 1 ≤ m) : (shell3_32 m).card ≤ 26 * m ^ 2 := by
  have hsub : cube3_32 (m - 1) ⊆ cube3_32 m := fun k hk => by
    rw [mem_cube3_32_iff] at hk ⊢; omega
  have hsdiff : (shell3_32 m).card + (cube3_32 (m - 1)).card = (cube3_32 m).card :=
    Finset.card_sdiff_add_card_eq_card hsub
  rw [card_cube3_32, card_cube3_32] at hsdiff
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : m ≠ 0)
  simp only [Nat.succ_sub_succ_eq_sub, Nat.sub_zero] at hsdiff
  nlinarith

private lemma telescoping_inv_sq_tail (R N : ℕ) (hR : 1 ≤ R) (hRN : R ≤ N) :
    ∑ m ∈ Finset.Icc (R + 1) N, (1 : ℝ) / ((m : ℝ) ^ 2) ≤ 1 / (R : ℝ) - 1 / (N : ℝ) := by
  induction N, hRN using Nat.le_induction with
  | base =>
    have hemp : Finset.Icc (R + 1) R = ∅ := by
      ext m; simp only [Finset.mem_Icc, Finset.notMem_empty, iff_false]; omega
    rw [hemp, Finset.sum_empty, sub_self]
  | succ n hn ih =>
    have hsplit : Finset.Icc (R + 1) (n + 1) = insert (n + 1) (Finset.Icc (R + 1) n) := by
      ext m; simp only [Finset.mem_Icc, Finset.mem_insert]; omega
    have hnot : n + 1 ∉ Finset.Icc (R + 1) n := by simp only [Finset.mem_Icc]; omega
    rw [hsplit, Finset.sum_insert hnot]
    have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (by omega)
    have hn1_pos : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
    have hstep : (1 : ℝ) / (((n + 1 : ℕ) : ℝ) ^ 2) ≤
        1 / (n : ℝ) - 1 / ((n + 1 : ℕ) : ℝ) := by
      push_cast
      rw [div_sub_div _ _ hn_pos.ne' (by positivity)]
      rw [div_le_div_iff₀ (by positivity) (mul_pos hn_pos (by positivity))]
      nlinarith
    linarith

private def invSq3 (k : Fin 3 → ℤ) : ℝ :=
  if k = 0 then 0 else 1 / normSq3R (kVec k)

private lemma invSq3_nonneg (k : Fin 3 → ℤ) : 0 ≤ invSq3 k := by
  unfold invSq3; split_ifs
  · exact le_rfl
  · exact div_nonneg zero_le_one (step27_normSq3R_nonneg _)

private lemma invQuartic3_nonneg32 (k : Fin 3 → ℤ) : 0 ≤ invQuartic3 k := by
  unfold invQuartic3; split_ifs
  · exact le_rfl
  · exact div_nonneg zero_le_one (sq_nonneg _)

/-- **Sharp Constant-1 Agmon–Wiener Inequality on `Torus3`**:
for any mean-zero (`0 ∉ K`) divergence-free field `u`,
`∑_{k ∈ K} ‖u_k‖ ≤ Ω^{1/4} P^{1/4}` AND `sup_x ‖u(x)‖ ≤ Ω^{1/4} P^{1/4}` (constant `1`). -/
theorem step32_agmon_wiener_constant_one_bound (K : Finset (Fin 3 → ℤ))
    (h0 : (0 : Fin 3 → ℤ) ∉ K) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hdiv : IsDivFreeOn K u) :
    let Ω := galerkinEnstrophy K (fun _ => u) 0
    let P := galerkinPalinstrophy K (fun _ => u) 0
    (∑ k ∈ K, vecNorm3C (u k) ≤ Real.sqrt (Real.sqrt Ω) * Real.sqrt (Real.sqrt P)) ∧
    (∀ x : Torus3, Real.sqrt (normSq3R (physVelR K u x)) ≤ Real.sqrt (Real.sqrt Ω) * Real.sqrt (Real.sqrt P)) := by
  dsimp only
  set Ω := galerkinEnstrophy K (fun _ => u) 0
  set P := galerkinPalinstrophy K (fun _ => u) 0
  have hΩ_eq : Ω = ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u k r‖ ^ 2 :=
    galerkinEnstrophy_eq_weighted_sum32 K u hdiv
  have hΩ_nn : 0 ≤ Ω := by
    unfold Ω galerkinEnstrophy
    exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hP_nn : 0 ≤ P := by
    unfold P galerkinPalinstrophy
    exact Finset.sum_nonneg fun _ _ => mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hwiener : ∑ k ∈ K, vecNorm3C (u k) ≤ Real.sqrt (Real.sqrt Ω) * Real.sqrt (Real.sqrt P) := by
    by_cases hΩ0 : Ω = 0
    · have hzero : ∀ k ∈ K, vecNorm3C (u k) = 0 := by
        intro k hk
        have hk0 : k ≠ 0 := fun hz => h0 (hz ▸ hk)
        have hpos_k : 0 < 4 * Real.pi ^ 2 * normSq3R (kVec k) :=
          mul_pos (by positivity)
            (step27_normSq3R_pos_of_ne_zero fun hz => hk0 (funext fun i => Int.cast_eq_zero.mp (congr_fun hz i)))
        have hterm0 : 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u k r‖ ^ 2 = 0 := by
          have hle := Finset.single_le_sum (s := K)
            (f := fun m => 4 * Real.pi ^ 2 * normSq3R (kVec m) * ∑ r : Fin 3, ‖u m r‖ ^ 2)
            (fun m _ => mul_nonneg (mul_nonneg (by positivity) (step27_normSq3R_nonneg _))
              (Finset.sum_nonneg fun _ _ => sq_nonneg _)) hk
          rw [← hΩ_eq, hΩ0] at hle
          have hnn : 0 ≤ 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u k r‖ ^ 2 :=
            mul_nonneg hpos_k.le (Finset.sum_nonneg fun _ _ => sq_nonneg _)
          linarith
        have hsum0 : ∑ r : Fin 3, ‖u k r‖ ^ 2 = 0 := (mul_eq_zero.mp hterm0).resolve_left hpos_k.ne'
        unfold vecNorm3C
        rw [hsum0, Real.sqrt_zero]
      rw [Finset.sum_eq_zero hzero]
      exact mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    · have hΩ_pos : 0 < Ω := lt_of_le_of_ne hΩ_nn (Ne.symm hΩ0)
      have hpoinc : 4 * Real.pi ^ 2 * Ω ≤ P :=
        step30_poincare_palinstrophy_ge K h0 (fun _ => u) 0 (fun k hk => hdiv k hk)
      have hP_pos : 0 < P := lt_of_lt_of_le (mul_pos (by positivity) hΩ_pos) hpoinc
      have hsqrtΩ_pos : 0 < Real.sqrt Ω := Real.sqrt_pos.mpr hΩ_pos
      have hsqrtP_pos : 0 < Real.sqrt P := Real.sqrt_pos.mpr hP_pos
      let X : ℝ := Real.sqrt P / (2 * Real.pi * Real.sqrt Ω)
      have hX_ge_one : 1 ≤ X := by
        dsimp only [X]
        rw [le_div_iff₀ (mul_pos (by positivity) hsqrtΩ_pos), one_mul]
        have hsq : (2 * Real.pi * Real.sqrt Ω) ^ 2 ≤ (Real.sqrt P) ^ 2 := by
          rw [mul_pow, mul_pow, Real.sq_sqrt hΩ_nn, Real.sq_sqrt hP_nn]
          linarith
        have hle := Real.le_sqrt_of_sq_le hsq
        rwa [Real.sqrt_sq (Real.sqrt_nonneg P)] at hle
      let R : ℕ := Nat.floor X
      have hR_ge : 1 ≤ R := Nat.le_floor (by exact_mod_cast hX_ge_one)
      have hR_pos : (0 : ℝ) < (R : ℝ) := Nat.cast_pos.mpr (by omega)
      have hR_le_X : (R : ℝ) ≤ X := Nat.floor_le (by linarith)
      have hX_lt_2R : X < 2 * (R : ℝ) := by
        have h1 : X < (R : ℝ) + 1 := Nat.lt_floor_add_one X
        have h2 : (1 : ℝ) ≤ (R : ℝ) := Nat.one_le_cast.mpr hR_ge
        linarith
      let K_lo : Finset (Fin 3 → ℤ) := K.filter (fun k => shellRadius k ≤ R)
      let K_hi : Finset (Fin 3 → ℤ) := K.filter (fun k => ¬ shellRadius k ≤ R)
      have hsplit_K : ∑ k ∈ K, vecNorm3C (u k) =
          (∑ k ∈ K_lo, vecNorm3C (u k)) + ∑ k ∈ K_hi, vecNorm3C (u k) :=
        (Finset.sum_filter_add_sum_filter_not K (fun k => shellRadius k ≤ R) (fun k => vecNorm3C (u k))).symm
      have hlo_inv : ∑ k ∈ K_lo, invSq3 k ≤ 26 * (R : ℝ) := by
        have hsub : K_lo ⊆ (Finset.Icc 1 R).biUnion shell3_32 := by
          intro k hk
          simp only [K_lo, Finset.mem_filter] at hk
          rw [Finset.mem_biUnion]
          have hk0 : k ≠ 0 := fun hz => h0 (hz ▸ hk.1)
          have hrad_pos : 1 ≤ shellRadius k := by
            by_contra hlt
            have hz : shellRadius k = 0 := by omega
            exact hk0 ((shellRadius_eq_zero_iff32 k).mp hz)
          exact ⟨shellRadius k, Finset.mem_Icc.mpr ⟨hrad_pos, hk.2⟩,
            (mem_shell3_32_iff hrad_pos k).mpr rfl⟩
        have hdisj : (Finset.Icc 1 R : Set ℕ).PairwiseDisjoint shell3_32 := by
          intro m₁ hm₁ m₂ hm₂ hne
          refine Finset.disjoint_left.mpr fun k hk₁ hk₂ => hne ?_
          rw [← (mem_shell3_32_iff (Finset.mem_Icc.mp hm₁).1 k).mp hk₁,
            (mem_shell3_32_iff (Finset.mem_Icc.mp hm₂).1 k).mp hk₂]
        have hbound1 : ∑ k ∈ K_lo, invSq3 k ≤
            ∑ m ∈ Finset.Icc 1 R, ∑ k ∈ shell3_32 m, invSq3 k := by
          refine le_trans (Finset.sum_le_sum_of_subset_of_nonneg hsub fun _ _ _ => invSq3_nonneg _) ?_
          rw [Finset.sum_biUnion hdisj]
        have hshell : ∀ m ∈ Finset.Icc 1 R, ∑ k ∈ shell3_32 m, invSq3 k ≤ 26 := by
          intro m hm
          rw [Finset.mem_Icc] at hm
          have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (by omega)
          have hterm : ∀ k ∈ shell3_32 m, invSq3 k ≤ 1 / ((m : ℝ) ^ 2) := by
            intro k hk
            have hrad : shellRadius k = m := (mem_shell3_32_iff hm.1 k).mp hk
            have hk0 : k ≠ 0 := fun hz => by
              have := (shellRadius_eq_zero_iff32 k).mpr hz
              omega
            simp only [invSq3, hk0, ↓reduceIte]
            have hsq := shellRadius_sq_le_normSq32 k
            rw [hrad] at hsq
            exact one_div_le_one_div_of_le (by positivity) hsq
          have hsum_s := Finset.sum_le_sum hterm
          rw [Finset.sum_const, nsmul_eq_mul] at hsum_s
          have hcard : ((shell3_32 m).card : ℝ) ≤ 26 * (m : ℝ) ^ 2 := by
            exact_mod_cast card_shell3_32_le hm.1
          calc
            ∑ k ∈ shell3_32 m, invSq3 k ≤ ((shell3_32 m).card : ℝ) * (1 / (m : ℝ) ^ 2) := hsum_s
            _ ≤ (26 * (m : ℝ) ^ 2) * (1 / (m : ℝ) ^ 2) :=
              mul_le_mul_of_nonneg_right hcard (by positivity)
            _ = 26 := by field_simp [hm_pos.ne']
        calc
          ∑ k ∈ K_lo, invSq3 k ≤ ∑ m ∈ Finset.Icc 1 R, ∑ k ∈ shell3_32 m, invSq3 k := hbound1
          _ ≤ ∑ _m ∈ Finset.Icc 1 R, (26 : ℝ) := Finset.sum_le_sum hshell
          _ = 26 * (R : ℝ) := by
              rw [Finset.sum_const, Nat.card_Icc, nsmul_eq_mul]
              simp [mul_comm]
      have hlo_bound :
          ∑ k ∈ K_lo, vecNorm3C (u k) ≤
            (4 / 10 : ℝ) * (Real.sqrt (Real.sqrt Ω) * Real.sqrt (Real.sqrt P)) := by
        let a_lo : (Fin 3 → ℤ) → ℝ := fun k => 1 / (2 * Real.pi * Real.sqrt (normSq3R (kVec k)))
        let b_lo : (Fin 3 → ℤ) → ℝ := fun k => 2 * Real.pi * Real.sqrt (normSq3R (kVec k)) * vecNorm3C (u k)
        have heq_ab : ∑ k ∈ K_lo, vecNorm3C (u k) = ∑ k ∈ K_lo, a_lo k * b_lo k := by
          refine Finset.sum_congr rfl fun k hk => ?_
          have hk0 : k ≠ 0 := fun hz => h0 (hz ▸ (Finset.mem_filter.mp hk).1)
          have hpos : 0 < normSq3R (kVec k) :=
            step27_normSq3R_pos_of_ne_zero fun hz => hk0 (funext fun i => Int.cast_eq_zero.mp (congr_fun hz i))
          have hne : 2 * Real.pi * Real.sqrt (normSq3R (kVec k)) ≠ 0 :=
            mul_ne_zero (by positivity) (Real.sqrt_pos.mpr hpos).ne'
          dsimp only [a_lo, b_lo]
          rw [← mul_assoc, one_div_mul_cancel hne, one_mul]
        have hcs := Finset.sum_mul_sq_le_sq_mul_sq K_lo a_lo b_lo
        rw [← heq_ab] at hcs
        have ha2 : ∑ k ∈ K_lo, a_lo k ^ 2 ≤ (26 * (R : ℝ)) / (4 * Real.pi ^ 2) := by
          have heq : ∑ k ∈ K_lo, a_lo k ^ 2 = (1 / (4 * Real.pi ^ 2)) * ∑ k ∈ K_lo, invSq3 k := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun k hk => ?_
            have hk0 : k ≠ 0 := fun hz => h0 (hz ▸ (Finset.mem_filter.mp hk).1)
            simp only [a_lo, invSq3, hk0, ↓reduceIte, div_pow, mul_pow,
              Real.sq_sqrt (step27_normSq3R_nonneg _)]
            ring
          rw [heq]
          calc
            (1 / (4 * Real.pi ^ 2)) * ∑ k ∈ K_lo, invSq3 k ≤ (1 / (4 * Real.pi ^ 2)) * (26 * (R : ℝ)) :=
              mul_le_mul_of_nonneg_left hlo_inv (by positivity)
            _ = (26 * (R : ℝ)) / (4 * Real.pi ^ 2) := by ring
        have hb2 : ∑ k ∈ K_lo, b_lo k ^ 2 ≤ Ω := by
          have heq : ∑ k ∈ K_lo, b_lo k ^ 2 =
              ∑ k ∈ K_lo, 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u k r‖ ^ 2 := by
            refine Finset.sum_congr rfl fun k _ => ?_
            dsimp only [b_lo, vecNorm3C]
            rw [mul_pow, mul_pow, mul_pow,
              Real.sq_sqrt (step27_normSq3R_nonneg _),
              Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
            ring
          rw [heq, hΩ_eq]
          exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ K) fun _ _ _ =>
            mul_nonneg (mul_nonneg (by positivity) (step27_normSq3R_nonneg _))
              (Finset.sum_nonneg fun _ _ => sq_nonneg _)
        have hpi3 := Real.pi_gt_three
        have hconst : (26 / (8 * Real.pi ^ 3)) ≤ (4 / 10 : ℝ) ^ 2 := by
          rw [div_le_iff₀ (by positivity)]
          have hpi3_pow : (27 : ℝ) < Real.pi ^ 3 := by nlinarith
          nlinarith
        have hprod_eq :
            ((26 * X) / (4 * Real.pi ^ 2)) * Ω = (26 / (8 * Real.pi ^ 3)) * (Real.sqrt Ω * Real.sqrt P) := by
          dsimp only [X]
          have hΩ_sq : Ω = Real.sqrt Ω * Real.sqrt Ω := (Real.mul_self_sqrt hΩ_nn).symm
          calc
            ((26 * (Real.sqrt P / (2 * Real.pi * Real.sqrt Ω))) / (4 * Real.pi ^ 2)) * Ω
                = ((26 * (Real.sqrt P / (2 * Real.pi * Real.sqrt Ω))) / (4 * Real.pi ^ 2)) *
                    (Real.sqrt Ω * Real.sqrt Ω) := by rw [← hΩ_sq]
            _ = (26 / (8 * Real.pi ^ 3)) * (Real.sqrt Ω * Real.sqrt P) := by
                field_simp [Real.pi_ne_zero, hsqrtΩ_pos.ne']
                ring
        have hcs2 : (∑ k ∈ K_lo, vecNorm3C (u k)) ^ 2 ≤
            ((4 / 10 : ℝ) * (Real.sqrt (Real.sqrt Ω) * Real.sqrt (Real.sqrt P))) ^ 2 := by
          have ha2_nn : 0 ≤ ∑ k ∈ K_lo, a_lo k ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
          have hb2_nn : 0 ≤ ∑ k ∈ K_lo, b_lo k ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
          calc
            (∑ k ∈ K_lo, vecNorm3C (u k)) ^ 2
                ≤ (∑ k ∈ K_lo, a_lo k ^ 2) * (∑ k ∈ K_lo, b_lo k ^ 2) := hcs
            _ ≤ ((26 * (R : ℝ)) / (4 * Real.pi ^ 2)) * Ω :=
                mul_le_mul ha2 hb2 hb2_nn (by positivity)
            _ ≤ ((26 * X) / (4 * Real.pi ^ 2)) * Ω := by
                have h1 : (26 * (R : ℝ)) / (4 * Real.pi ^ 2) ≤ (26 * X) / (4 * Real.pi ^ 2) := by
                  gcongr
                exact mul_le_mul_of_nonneg_right h1 hΩ_nn
            _ = (26 / (8 * Real.pi ^ 3)) * (Real.sqrt Ω * Real.sqrt P) := hprod_eq
            _ ≤ (4 / 10 : ℝ) ^ 2 * (Real.sqrt Ω * Real.sqrt P) :=
                mul_le_mul_of_nonneg_right hconst (mul_nonneg hsqrtΩ_pos.le hsqrtP_pos.le)
            _ = ((4 / 10 : ℝ) * (Real.sqrt (Real.sqrt Ω) * Real.sqrt (Real.sqrt P))) ^ 2 := by
                rw [mul_pow, mul_pow, Real.sq_sqrt (Real.sqrt_nonneg Ω), Real.sq_sqrt (Real.sqrt_nonneg P)]
        have hlt := Real.le_sqrt_of_sq_le hcs2
        rwa [Real.sqrt_sq (mul_nonneg (by positivity) (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)))] at hlt
      have hhi_inv : ∑ k ∈ K_hi, invQuartic3 k ≤ 26 / (R : ℝ) := by
        let N := max R (K.sup shellRadius)
        have hRN : R ≤ N := le_max_left _ _
        have hsub : K_hi ⊆ (Finset.Icc (R + 1) N).biUnion shell3_32 := by
          intro k hk
          simp only [K_hi, Finset.mem_filter, not_le] at hk
          rw [Finset.mem_biUnion]
          exact ⟨shellRadius k, Finset.mem_Icc.mpr ⟨hk.2, le_trans (Finset.le_sup hk.1) (le_max_right _ _)⟩,
            (mem_shell3_32_iff (by omega) k).mpr rfl⟩
        have hdisj : (Finset.Icc (R + 1) N : Set ℕ).PairwiseDisjoint shell3_32 := by
          intro m₁ hm₁ m₂ hm₂ hne
          refine Finset.disjoint_left.mpr fun k hk₁ hk₂ => hne ?_
          rw [← (mem_shell3_32_iff (by have := (Finset.mem_Icc.mp hm₁).1; omega) k).mp hk₁,
            (mem_shell3_32_iff (by have := (Finset.mem_Icc.mp hm₂).1; omega) k).mp hk₂]
        have hbound1 : ∑ k ∈ K_hi, invQuartic3 k ≤
            ∑ m ∈ Finset.Icc (R + 1) N, ∑ k ∈ shell3_32 m, invQuartic3 k := by
          refine le_trans (Finset.sum_le_sum_of_subset_of_nonneg hsub fun _ _ _ => invQuartic3_nonneg32 _) ?_
          rw [Finset.sum_biUnion hdisj]
        have hshell : ∀ m ∈ Finset.Icc (R + 1) N,
            ∑ k ∈ shell3_32 m, invQuartic3 k ≤ 26 * (1 / ((m : ℝ) ^ 2)) := by
          intro m hm
          rw [Finset.mem_Icc] at hm
          have hm1 : 1 ≤ m := by omega
          have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (by omega)
          have hterm : ∀ k ∈ shell3_32 m, invQuartic3 k ≤ 1 / ((m : ℝ) ^ 4) := by
            intro k hk
            have hrad : shellRadius k = m := (mem_shell3_32_iff hm1 k).mp hk
            have hk0 : k ≠ 0 := fun hz => by
              have := (shellRadius_eq_zero_iff32 k).mpr hz
              omega
            simp only [invQuartic3, hk0, ↓reduceIte]
            have hsq := shellRadius_sq_le_normSq32 k
            rw [hrad] at hsq
            have hpow : (m : ℝ) ^ 4 ≤ (normSq3R (kVec k)) ^ 2 := by
              have : ((m : ℝ) ^ 2) ^ 2 ≤ (normSq3R (kVec k)) ^ 2 :=
                pow_le_pow_left₀ (by positivity) hsq 2
              linarith
            exact one_div_le_one_div_of_le (by positivity) hpow
          have hsum_s := Finset.sum_le_sum hterm
          rw [Finset.sum_const, nsmul_eq_mul] at hsum_s
          have hcard : ((shell3_32 m).card : ℝ) ≤ 26 * (m : ℝ) ^ 2 := by
            exact_mod_cast card_shell3_32_le hm1
          calc
            ∑ k ∈ shell3_32 m, invQuartic3 k ≤ ((shell3_32 m).card : ℝ) * (1 / (m : ℝ) ^ 4) := hsum_s
            _ ≤ (26 * (m : ℝ) ^ 2) * (1 / (m : ℝ) ^ 4) :=
              mul_le_mul_of_nonneg_right hcard (by positivity)
            _ = 26 * (1 / (m : ℝ) ^ 2) := by field_simp [hm_pos.ne']
        have htele := telescoping_inv_sq_tail R N hR_ge hRN
        have hN_nn : (0 : ℝ) ≤ 1 / (N : ℝ) := by positivity
        calc
          ∑ k ∈ K_hi, invQuartic3 k ≤ ∑ m ∈ Finset.Icc (R + 1) N, ∑ k ∈ shell3_32 m, invQuartic3 k := hbound1
          _ ≤ ∑ m ∈ Finset.Icc (R + 1) N, 26 * (1 / ((m : ℝ) ^ 2)) := Finset.sum_le_sum hshell
          _ = 26 * ∑ m ∈ Finset.Icc (R + 1) N, (1 : ℝ) / ((m : ℝ) ^ 2) := (Finset.mul_sum _ _ _).symm
          _ ≤ 26 * (1 / (R : ℝ) - 1 / (N : ℝ)) := by nlinarith
          _ ≤ 26 * (1 / (R : ℝ)) := by
              exact mul_le_mul_of_nonneg_left (sub_le_self (1 / (R : ℝ)) hN_nn) (by norm_num)
          _ = 26 / (R : ℝ) := by ring
      have hhi_bound :
          ∑ k ∈ K_hi, vecNorm3C (u k) ≤
            (6 / 10 : ℝ) * (Real.sqrt (Real.sqrt Ω) * Real.sqrt (Real.sqrt P)) := by
        let a_hi : (Fin 3 → ℤ) → ℝ := fun k => 1 / (4 * Real.pi ^ 2 * normSq3R (kVec k))
        let b_hi : (Fin 3 → ℤ) → ℝ := fun k => 4 * Real.pi ^ 2 * normSq3R (kVec k) * vecNorm3C (u k)
        have heq_ab : ∑ k ∈ K_hi, vecNorm3C (u k) = ∑ k ∈ K_hi, a_hi k * b_hi k := by
          refine Finset.sum_congr rfl fun k hk => ?_
          have hk0 : k ≠ 0 := fun hz => h0 (hz ▸ (Finset.mem_filter.mp hk).1)
          have hpos : 0 < normSq3R (kVec k) :=
            step27_normSq3R_pos_of_ne_zero fun hz => hk0 (funext fun i => Int.cast_eq_zero.mp (congr_fun hz i))
          have hne : 4 * Real.pi ^ 2 * normSq3R (kVec k) ≠ 0 :=
            mul_ne_zero (by positivity) hpos.ne'
          dsimp only [a_hi, b_hi]
          rw [← mul_assoc, one_div_mul_cancel hne, one_mul]
        have hcs := Finset.sum_mul_sq_le_sq_mul_sq K_hi a_hi b_hi
        rw [← heq_ab] at hcs
        have ha2 : ∑ k ∈ K_hi, a_hi k ^ 2 ≤ 26 / (16 * Real.pi ^ 4 * (R : ℝ)) := by
          have heq : ∑ k ∈ K_hi, a_hi k ^ 2 = (1 / (16 * Real.pi ^ 4)) * ∑ k ∈ K_hi, invQuartic3 k := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun k hk => ?_
            have hk0 : k ≠ 0 := fun hz => h0 (hz ▸ (Finset.mem_filter.mp hk).1)
            simp only [a_hi, invQuartic3, hk0, ↓reduceIte]
            ring
          rw [heq]
          calc
            (1 / (16 * Real.pi ^ 4)) * ∑ k ∈ K_hi, invQuartic3 k
                ≤ (1 / (16 * Real.pi ^ 4)) * (26 / (R : ℝ)) :=
                  mul_le_mul_of_nonneg_left hhi_inv (by positivity)
            _ = 26 / (16 * Real.pi ^ 4 * (R : ℝ)) := by ring
        have hb2 : ∑ k ∈ K_hi, b_hi k ^ 2 ≤ P := by
          have heq : ∑ k ∈ K_hi, b_hi k ^ 2 =
              ∑ k ∈ K_hi, 16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2 * ∑ r : Fin 3, ‖u k r‖ ^ 2 := by
            refine Finset.sum_congr rfl fun k _ => ?_
            dsimp only [b_hi, vecNorm3C]
            rw [mul_pow, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
            ring
          rw [heq]
          unfold P galerkinPalinstrophy
          exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ K) fun _ _ _ =>
            mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
        have hR_inv : 1 / (R : ℝ) ≤ 2 / X := by
          have hX_pos : 0 < X := by positivity
          rw [div_le_div_iff₀ hR_pos hX_pos, one_mul]
          linarith
        have hpi3 := Real.pi_gt_three
        have hconst : (52 / (8 * Real.pi ^ 3)) ≤ (6 / 10 : ℝ) ^ 2 := by
          rw [div_le_iff₀ (by positivity)]
          have hpi3_pow : (27 : ℝ) < Real.pi ^ 3 := by nlinarith
          nlinarith
        have hprod_eq :
            ((52 / (16 * Real.pi ^ 4)) / X) * P = (52 / (8 * Real.pi ^ 3)) * (Real.sqrt Ω * Real.sqrt P) := by
          dsimp only [X]
          have hP_sq : P = Real.sqrt P * Real.sqrt P := (Real.mul_self_sqrt hP_nn).symm
          calc
            ((52 / (16 * Real.pi ^ 4)) / (Real.sqrt P / (2 * Real.pi * Real.sqrt Ω))) * P
                = ((52 / (16 * Real.pi ^ 4)) / (Real.sqrt P / (2 * Real.pi * Real.sqrt Ω))) *
                    (Real.sqrt P * Real.sqrt P) := by rw [← hP_sq]
            _ = (52 / (8 * Real.pi ^ 3)) * (Real.sqrt Ω * Real.sqrt P) := by
                field_simp [Real.pi_ne_zero, hsqrtΩ_pos.ne', hsqrtP_pos.ne']
                ring
        have hcs2 : (∑ k ∈ K_hi, vecNorm3C (u k)) ^ 2 ≤
            ((6 / 10 : ℝ) * (Real.sqrt (Real.sqrt Ω) * Real.sqrt (Real.sqrt P))) ^ 2 := by
          have ha2_nn : 0 ≤ ∑ k ∈ K_hi, a_hi k ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
          have hb2_nn : 0 ≤ ∑ k ∈ K_hi, b_hi k ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
          calc
            (∑ k ∈ K_hi, vecNorm3C (u k)) ^ 2
                ≤ (∑ k ∈ K_hi, a_hi k ^ 2) * (∑ k ∈ K_hi, b_hi k ^ 2) := hcs
            _ ≤ (26 / (16 * Real.pi ^ 4 * (R : ℝ))) * P :=
                mul_le_mul ha2 hb2 hb2_nn (by positivity)
            _ = ((26 / (16 * Real.pi ^ 4)) * (1 / (R : ℝ))) * P := by ring
            _ ≤ ((26 / (16 * Real.pi ^ 4)) * (2 / X)) * P := by
                gcongr
            _ = ((52 / (16 * Real.pi ^ 4)) / X) * P := by ring
            _ = (52 / (8 * Real.pi ^ 3)) * (Real.sqrt Ω * Real.sqrt P) := hprod_eq
            _ ≤ (6 / 10 : ℝ) ^ 2 * (Real.sqrt Ω * Real.sqrt P) :=
                mul_le_mul_of_nonneg_right hconst (mul_nonneg hsqrtΩ_pos.le hsqrtP_pos.le)
            _ = ((6 / 10 : ℝ) * (Real.sqrt (Real.sqrt Ω) * Real.sqrt (Real.sqrt P))) ^ 2 := by
                rw [mul_pow, mul_pow, Real.sq_sqrt (Real.sqrt_nonneg Ω), Real.sq_sqrt (Real.sqrt_nonneg P)]
        have hlt := Real.le_sqrt_of_sq_le hcs2
        rwa [Real.sqrt_sq (mul_nonneg (by positivity) (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)))] at hlt
      rw [hsplit_K]
      linarith
  refine ⟨hwiener, ?_⟩
  intro x
  let a : Fin 3 → ℝ := fun r => ∑ k ∈ K, ‖u k r‖
  let S : ℝ := ∑ r : Fin 3, (a r) ^ 2
  have ha_nn : ∀ r : Fin 3, 0 ≤ a r := fun r => Finset.sum_nonneg fun _ _ => norm_nonneg _
  have hS_nn : 0 ≤ S := Finset.sum_nonneg fun r _ => sq_nonneg (a r)
  have hS_le : S ≤ (∑ k ∈ K, vecNorm3C (u k)) ^ 2 := by
    by_cases hS0 : S = 0
    · rw [hS0]; exact sq_nonneg _
    · have hS_pos : 0 < S := lt_of_le_of_ne hS_nn (Ne.symm hS0)
      have hsqrt_pos : 0 < Real.sqrt S := Real.sqrt_pos.mpr hS_pos
      have hS_eq : S = ∑ k ∈ K, ∑ r : Fin 3, a r * ‖u k r‖ := by
        calc
          S = ∑ r : Fin 3, a r * a r := by
            unfold S; refine Finset.sum_congr rfl fun r _ => sq (a r)
          _ = ∑ r : Fin 3, ∑ k ∈ K, a r * ‖u k r‖ := by
            refine Finset.sum_congr rfl fun r _ => ?_
            dsimp only [a]; rw [Finset.mul_sum]
          _ = ∑ k ∈ K, ∑ r : Fin 3, a r * ‖u k r‖ := Finset.sum_comm
      have hcs_k : ∀ k ∈ K, ∑ r : Fin 3, a r * ‖u k r‖ ≤ Real.sqrt S * vecNorm3C (u k) := by
        intro k _
        have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
          a (fun r => ‖u k r‖)
        have hsqrt := Real.le_sqrt_of_sq_le hcs
        rwa [Real.sqrt_mul hS_nn] at hsqrt
      have hS_mul : S ≤ Real.sqrt S * ∑ k ∈ K, vecNorm3C (u k) := by
        conv_lhs => rw [hS_eq]
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum hcs_k
      have hsqrt_le : Real.sqrt S ≤ ∑ k ∈ K, vecNorm3C (u k) := by
        have hmul : Real.sqrt S * Real.sqrt S ≤ Real.sqrt S * ∑ k ∈ K, vecNorm3C (u k) := by
          rwa [Real.mul_self_sqrt hS_nn]
        exact le_of_mul_le_mul_left hmul hsqrt_pos
      calc
        S = (Real.sqrt S) ^ 2 := (Real.sq_sqrt hS_nn).symm
        _ ≤ (∑ k ∈ K, vecNorm3C (u k)) ^ 2 := pow_le_pow_left₀ hsqrt_pos.le hsqrt_le 2
  have hcomp_x : ∀ r : Fin 3, (physVelR K u x r) ^ 2 ≤ (a r) ^ 2 := by
    intro r
    have hre_le : |physVelR K u x r| ≤ a r := by
      unfold physVelR trigPoly a
      calc
        |(∑ k ∈ K, u k r * fourierChar3 k x).re|
            ≤ ‖∑ k ∈ K, u k r * fourierChar3 k x‖ := Complex.abs_re_le_norm _
        _ ≤ ∑ k ∈ K, ‖u k r * fourierChar3 k x‖ := norm_sum_le _ _
        _ = ∑ k ∈ K, ‖u k r‖ := by
            refine Finset.sum_congr rfl fun k _ => by rw [norm_mul, step27_fourierChar3_norm, mul_one]
    have hsq := pow_le_pow_left₀ (abs_nonneg _) hre_le 2
    rwa [sq_abs] at hsq
  have hnormSq_le : normSq3R (physVelR K u x) ≤ (∑ k ∈ K, vecNorm3C (u k)) ^ 2 := by
    have hsum_eq : normSq3R (physVelR K u x) = ∑ r : Fin 3, (physVelR K u x r) ^ 2 := by
      unfold normSq3R dot3R; simp only [sq]
    rw [hsum_eq]
    exact le_trans (Finset.sum_le_sum fun r _ => hcomp_x r) hS_le
  have hsum_nn : 0 ≤ ∑ k ∈ K, vecNorm3C (u k) :=
    Finset.sum_nonneg fun _ _ => Real.sqrt_nonneg _
  exact le_trans (Real.sqrt_le_sqrt hnormSq_le) (by
    rw [Real.sqrt_sq hsum_nn]
    exact hwiener)

/-- **Large-Data Cubic Enstrophy Differential Inequality**:
for ANY arbitrarily large divergence-free solution on mean-zero cutoff `K` (`0 ∉ K`) with `ν > 0`,
`Ω'(t) + ν P(t) ≤ (27 / (16 ν³)) Ω(t)³`. -/
theorem step32_large_data_enstrophy_cubic_differential_inequality
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) (t : ℝ) :
    (-2 * ν * galerkinPalinstrophy K u t + 2 * galerkinEnstrophyStretching K u t) +
        ν * galerkinPalinstrophy K u t ≤
      (27 / (16 * ν ^ 3)) * (galerkinEnstrophy K u t) ^ 3 := by
  set Ω := galerkinEnstrophy K u t
  set P := galerkinPalinstrophy K u t
  let w : ℝ := Real.sqrt (Real.sqrt Ω)
  let p : ℝ := Real.sqrt (Real.sqrt P)
  have hΩ_nn : 0 ≤ Ω := by
    unfold Ω galerkinEnstrophy
    exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hP_nn : 0 ≤ P := by
    unfold P galerkinPalinstrophy
    exact Finset.sum_nonneg fun _ _ => mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hw4 : w ^ 4 = Ω := by
    dsimp only [w]
    calc
      (Real.sqrt (Real.sqrt Ω)) ^ 4 = ((Real.sqrt (Real.sqrt Ω)) ^ 2) ^ 2 := by ring
      _ = (Real.sqrt Ω) ^ 2 := by rw [Real.sq_sqrt (Real.sqrt_nonneg Ω)]
      _ = Ω := Real.sq_sqrt hΩ_nn
  have hp4 : p ^ 4 = P := by
    dsimp only [p]
    calc
      (Real.sqrt (Real.sqrt P)) ^ 4 = ((Real.sqrt (Real.sqrt P)) ^ 2) ^ 2 := by ring
      _ = (Real.sqrt P) ^ 2 := by rw [Real.sq_sqrt (Real.sqrt_nonneg P)]
      _ = P := Real.sq_sqrt hP_nn
  have hstretch :
      galerkinEnstrophyStretching K u t ≤ w ^ 3 * p ^ 3 := by
    have h1 := step30_galerkin_enstrophy_stretching_wiener_bound K u t (hsol.divFree t)
    have h2 := (step32_agmon_wiener_constant_one_bound K h0 (u t) (hsol.divFree t)).1
    have hΩ_eq : galerkinEnstrophy K (fun _ => u t) 0 = Ω := rfl
    have hP_eq : galerkinPalinstrophy K (fun _ => u t) 0 = P := rfl
    rw [hΩ_eq, hP_eq] at h2
    have hle := le_trans (le_abs_self _) h1
    have hsqrt_Ω : Real.sqrt Ω = w ^ 2 := (Real.sq_sqrt (Real.sqrt_nonneg Ω)).symm
    have hsqrt_P : Real.sqrt P = p ^ 2 := (Real.sq_sqrt (Real.sqrt_nonneg P)).symm
    have hmul := mul_le_mul_of_nonneg_right h2 (mul_nonneg (Real.sqrt_nonneg Ω) (Real.sqrt_nonneg P))
    calc
      galerkinEnstrophyStretching K u t
          ≤ (∑ q ∈ K, vecNorm3C (u t q)) * Real.sqrt Ω * Real.sqrt P := hle
      _ = (∑ q ∈ K, vecNorm3C (u t q)) * (Real.sqrt Ω * Real.sqrt P) := by ring
      _ ≤ (w * p) * (Real.sqrt Ω * Real.sqrt P) := hmul
      _ = (w * p) * (w ^ 2 * p ^ 2) := by rw [hsqrt_Ω, hsqrt_P]
      _ = w ^ 3 * p ^ 3 := by ring
  have hsos :
      0 ≤ ν * p ^ 4 - 2 * (w ^ 3 * p ^ 3) + (27 / (16 * ν ^ 3)) * w ^ 12 := by
    have hid :
        ν * p ^ 4 - 2 * (w ^ 3 * p ^ 3) + (27 / (16 * ν ^ 3)) * w ^ 12 =
          (1 / (16 * ν ^ 3)) * (2 * ν * p - 3 * w ^ 3) ^ 2 *
            (4 * ν ^ 2 * p ^ 2 + 4 * ν * p * w ^ 3 + 3 * w ^ 6) := by
      field_simp [hν.ne']
      ring
    rw [hid]
    have hw_nn : 0 ≤ w := Real.sqrt_nonneg _
    have hp_nn : 0 ≤ p := Real.sqrt_nonneg _
    positivity
  have hw12 : w ^ 12 = Ω ^ 3 := by
    calc
      w ^ 12 = (w ^ 4) ^ 3 := by ring
      _ = Ω ^ 3 := by rw [hw4]
  rw [hp4, hw12] at hsos
  linarith

/-- **Leray 1934 Riccati Comparison & Blow-Up Lower Rate `(T* - t)^{-1/2}`**:
for any `t ≤ T`, `Ω(T)² (1 - (27/(8 ν³)) Ω(t)² (T - t)) ≤ Ω(t)²`. -/
theorem step32_leray_riccati_comparison_and_blowup_rate
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    {t T : ℝ} (htT : t ≤ T) :
    (galerkinEnstrophy K u T) ^ 2 *
        (1 - (27 / (8 * ν ^ 3)) * (galerkinEnstrophy K u t) ^ 2 * (T - t)) ≤
      (galerkinEnstrophy K u t) ^ 2 := by
  set Ω := galerkinEnstrophy K u
  set P := galerkinPalinstrophy K u
  set C : ℝ := 27 / (16 * ν ^ 3)
  have hC_nn : 0 ≤ C := by dsimp only [C]; positivity
  have hΩ_nn : ∀ s : ℝ, 0 ≤ Ω s := fun s => by
    unfold Ω galerkinEnstrophy
    exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hP_nn : ∀ s : ℝ, 0 ≤ P s := fun s => by
    unfold P galerkinPalinstrophy
    exact Finset.sum_nonneg fun _ _ => mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have heps : ∀ ε : ℝ, 0 < ε →
      (Ω T + ε) ^ 2 * (1 - 2 * C * (Ω t + ε) ^ 2 * (T - t)) ≤ (Ω t + ε) ^ 2 := by
    intro ε hε
    let W : ℝ → ℝ := fun s => Ω s + ε
    let q : ℝ → ℝ := fun s => -(1 / (2 * (W s) ^ 2)) - C * s
    have hW_pos : ∀ s : ℝ, 0 < W s := fun s => add_pos_of_nonneg_of_pos (hΩ_nn s) hε
    have hderiv_W : ∀ s : ℝ,
        HasDerivAt W (-2 * ν * P s + 2 * galerkinEnstrophyStretching K u s) s := fun s =>
      HasDerivAt.add_const ε (step30_galerkin_enstrophy_exact_deriv K ν u hsol s)
    have hderiv_q : ∀ s : ℝ,
        HasDerivAt q ((-2 * ν * P s + 2 * galerkinEnstrophyStretching K u s) / (W s) ^ 3 - C) s := by
      intro s
      set Ω's := -2 * ν * P s + 2 * galerkinEnstrophyStretching K u s
      have hsq : HasDerivAt (fun r => W r * W r) (Ω's * W s + W s * Ω's) s :=
        (hderiv_W s).fun_mul (hderiv_W s)
      have hmul : HasDerivAt (fun r => 2 * (W r * W r)) (2 * (Ω's * W s + W s * Ω's)) s :=
        hsq.const_mul 2
      have hne : 2 * (W s * W s) ≠ 0 :=
        mul_ne_zero two_ne_zero (mul_ne_zero (hW_pos s).ne' (hW_pos s).ne')
      have hinv := HasDerivAt.inv hmul hne
      have hneg := hinv.neg
      have hsub := hneg.sub ((hasDerivAt_id s).const_mul C)
      convert hsub using 1
      · funext r; dsimp only [q]; simp [sq, one_div]
      · field_simp [(hW_pos s).ne']; ring
    have hq_cont : ContinuousOn q Set.univ := fun s _ =>
      (hderiv_q s).continuousAt.continuousWithinAt
    have hq_diff : DifferentiableOn ℝ q (interior Set.univ) := fun s _ =>
      (hderiv_q s).differentiableAt.differentiableWithinAt
    have hq_nonpos : ∀ s ∈ interior (Set.univ : Set ℝ), deriv q s ≤ 0 := by
      intro s _
      rw [(hderiv_q s).deriv]
      have hcubic := step32_large_data_enstrophy_cubic_differential_inequality K h0 ν hν u hsol s
      have hνP_nn : 0 ≤ ν * P s := mul_nonneg hν.le (hP_nn s)
      have hW_pow3 : (Ω s) ^ 3 ≤ (W s) ^ 3 :=
        pow_le_pow_left₀ (hΩ_nn s) (by dsimp only [W]; linarith) 3
      have hC_pow3 : C * (Ω s) ^ 3 ≤ C * (W s) ^ 3 :=
        mul_le_mul_of_nonneg_left hW_pow3 hC_nn
      have hnum : -2 * ν * P s + 2 * galerkinEnstrophyStretching K u s ≤ C * (W s) ^ 3 := by
        dsimp only [C]
        linarith
      have hdiv_le' :
          (-2 * ν * P s + 2 * galerkinEnstrophyStretching K u s) / (W s) ^ 3 ≤ C := by
        have h1 : (-2 * ν * P s + 2 * galerkinEnstrophyStretching K u s) / (W s) ^ 3 ≤
            (C * (W s) ^ 3) / (W s) ^ 3 :=
          div_le_div_of_nonneg_right hnum (pow_nonneg (hW_pos s).le 3)
        rwa [mul_div_cancel_right₀ C (pow_ne_zero 3 (hW_pos s).ne')] at h1
      linarith
    have hanti : AntitoneOn q Set.univ :=
      antitoneOn_of_deriv_nonpos convex_univ hq_cont hq_diff hq_nonpos
    have hq_le : q T ≤ q t := hanti (Set.mem_univ t) (Set.mem_univ T) htT
    have hinv_le : 1 / (2 * (W t) ^ 2) - C * (T - t) ≤ 1 / (2 * (W T) ^ 2) := by
      dsimp only [q] at hq_le
      linarith
    have hpos_prod : 0 < 2 * (W t) ^ 2 * (W T) ^ 2 :=
      mul_pos (mul_pos two_pos (pow_pos (hW_pos t) 2)) (pow_pos (hW_pos T) 2)
    have hmul := mul_le_mul_of_nonneg_right hinv_le hpos_prod.le
    have hlhs :
        (1 / (2 * (W t) ^ 2) - C * (T - t)) * (2 * (W t) ^ 2 * (W T) ^ 2) =
          (W T) ^ 2 * (1 - 2 * C * (W t) ^ 2 * (T - t)) := by
      field_simp [(hW_pos t).ne', (hW_pos T).ne']
    have hrhs :
        (1 / (2 * (W T) ^ 2)) * (2 * (W t) ^ 2 * (W T) ^ 2) = (W t) ^ 2 := by
      field_simp [(hW_pos t).ne', (hW_pos T).ne']
    rw [hlhs, hrhs] at hmul
    exact hmul
  let f : ℝ → ℝ := fun ε =>
    (Ω T + ε) ^ 2 * (1 - (27 / (8 * ν ^ 3)) * (Ω t + ε) ^ 2 * (T - t)) - (Ω t + ε) ^ 2
  have hf_cont : Continuous f :=
    ((continuous_const.add continuous_id).pow 2).mul
      (continuous_const.sub ((continuous_const.mul ((continuous_const.add continuous_id).pow 2)).mul continuous_const))
    |>.sub ((continuous_const.add continuous_id).pow 2)
  have hf_le : ∀ n : ℕ, f (1 / ((n : ℝ) + 1)) ≤ 0 := by
    intro n
    have hn : 0 < 1 / ((n : ℝ) + 1) := by positivity
    have h := heps (1 / ((n : ℝ) + 1)) hn
    have h2C : 2 * C = 27 / (8 * ν ^ 3) := by dsimp only [C]; ring
    rw [h2C] at h
    dsimp only [f]
    linarith
  have htend : Tendsto (fun n : ℕ => f (1 / ((n : ℝ) + 1))) atTop (𝓝 (f 0)) :=
    hf_cont.continuousAt.tendsto.comp tendsto_one_div_add_atTop_nhds_zero_nat
  have hf0 : f 0 ≤ 0 := le_of_tendsto htend (Eventually.of_forall hf_le)
  dsimp only [f] at hf0
  simp only [add_zero] at hf0
  linarith

/-- **Uniform-in-`K` Large-Data Local `H¹ ∩ L²_t H²` Regularity (Fujita–Kato / Leray Lifespan)**:
for ANY arbitrarily large initial enstrophy `Ω(0)` and any `T ≥ 0` satisfying
`(27 / (8 ν³)) Ω(0)² T ≤ 1/2`, uniformly across ALL cutoffs `K` (`0 ∉ K`):
`Ω(t) ≤ √2 Ω(0)` on `[0, T]` and `ν ∫_0^T P(s) ds ≤ 2 Ω(0)`. -/
theorem step32_uniform_large_data_local_H1_L2H2_regularity
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    {T : ℝ} (hT0 : 0 ≤ T)
    (hT_loc : (27 / (8 * ν ^ 3)) * (galerkinEnstrophy K u 0) ^ 2 * T ≤ 1 / 2) :
    (∀ t ∈ Set.Icc (0 : ℝ) T,
      (galerkinEnstrophy K u t) ^ 2 ≤ 2 * (galerkinEnstrophy K u 0) ^ 2 ∧
        galerkinEnstrophy K u t ≤ Real.sqrt 2 * galerkinEnstrophy K u 0) ∧
    (ν * ∫ s in (0 : ℝ)..T, galerkinPalinstrophy K u s ≤ 2 * galerkinEnstrophy K u 0) := by
  set Ω := galerkinEnstrophy K u
  set P := galerkinPalinstrophy K u
  have hΩ_nn : ∀ s : ℝ, 0 ≤ Ω s := fun s => by
    unfold Ω galerkinEnstrophy
    exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hP_nn : ∀ s : ℝ, 0 ≤ P s := fun s => by
    unfold P galerkinPalinstrophy
    exact Finset.sum_nonneg fun _ _ => mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hloc : ∀ t ∈ Set.Icc (0 : ℝ) T,
      (Ω t) ^ 2 ≤ 2 * (Ω 0) ^ 2 ∧ Ω t ≤ Real.sqrt 2 * Ω 0 := by
    intro t ht
    have hcoeff_nn : 0 ≤ (27 / (8 * ν ^ 3)) * (Ω 0) ^ 2 := by positivity
    have ht_le : (27 / (8 * ν ^ 3)) * (Ω 0) ^ 2 * (t - 0) ≤ 1 / 2 := by
      rw [sub_zero]
      exact le_trans (mul_le_mul_of_nonneg_left ht.2 hcoeff_nn) hT_loc
    have hric := step32_leray_riccati_comparison_and_blowup_rate K h0 ν hν u hsol ht.1
    have hhalf : (1 / 2 : ℝ) * (Ω t) ^ 2 ≤ (Ω t) ^ 2 * (1 - (27 / (8 * ν ^ 3)) * (Ω 0) ^ 2 * (t - 0)) := by
      have h1 : (1 / 2 : ℝ) ≤ 1 - (27 / (8 * ν ^ 3)) * (Ω 0) ^ 2 * (t - 0) := by linarith
      have h2 := mul_le_mul_of_nonneg_left h1 (sq_nonneg (Ω t))
      linarith
    have hsq : (Ω t) ^ 2 ≤ 2 * (Ω 0) ^ 2 := by linarith
    have hsqrt : Ω t ≤ Real.sqrt 2 * Ω 0 := by
      have h := Real.le_sqrt_of_sq_le hsq
      rw [Real.sqrt_mul (by norm_num), Real.sqrt_sq (hΩ_nn 0)] at h
      exact h
    exact ⟨hsq, hsqrt⟩
  refine ⟨hloc, ?_⟩
  have hu_cont : ∀ k ∈ K, ∀ r : Fin 3, Continuous (fun s => u s k r) := fun k hk r =>
    continuous_iff_continuousAt.mpr fun s => (hsol.ode s k hk r).continuousAt
  have hP_cont : Continuous P := by
    unfold P galerkinPalinstrophy
    exact continuous_finsetSum K fun k hk =>
      continuous_const.mul (continuous_finsetSum Finset.univ fun r _ => (hu_cont k hk r).norm.pow 2)
  have hS_cont : Continuous (fun s => galerkinEnstrophyStretching K u s) := by
    unfold galerkinEnstrophyStretching
    refine (continuous_finsetSum K fun k hk => continuous_const.mul
      (continuous_finsetSum Finset.univ fun r _ => ?_)).neg
    refine Complex.continuous_re.comp ((hu_cont k hk r).star.mul ?_)
    have hadv_cont : ∀ j : Fin 3, Continuous (fun s => galerkinAdvection K (u s) (u s) k j) := by
      intro j; unfold galerkinAdvection
      refine continuous_const.mul (continuous_finsetSum K fun p hp =>
        continuous_finsetSum K fun q hq => ?_)
      by_cases hpq : p + q = k
      · simp only [hpq, ↓reduceIte]
        exact (continuous_finsetSum Finset.univ fun i _ =>
          (hu_cont p hp i).mul continuous_const).mul (hu_cont q hq j)
      · simp only [hpq, ↓reduceIte]; exact continuous_const
    by_cases hk0 : k = 0
    · subst hk0; simpa [lerayProjMode] using hadv_cont r
    · simp only [lerayProjMode, hk0, ↓reduceIte]
      exact continuous_finsetSum Finset.univ fun j _ => continuous_const.mul (hadv_cont j)
  have hΩ'_cont : Continuous (fun s => -2 * ν * P s + 2 * galerkinEnstrophyStretching K u s) :=
    (continuous_const.mul hP_cont).add (continuous_const.mul hS_cont)
  have hint_P : IntervalIntegrable (fun s => ν * P s) volume 0 T :=
    (continuous_const.mul hP_cont).intervalIntegrable 0 T
  have hint_rhs :
      IntervalIntegrable
        (fun s => -(-2 * ν * P s + 2 * galerkinEnstrophyStretching K u s) +
          (27 / (16 * ν ^ 3)) * (2 * Real.sqrt 2 * (Ω 0) ^ 3)) volume 0 T :=
    (hΩ'_cont.neg.add continuous_const).intervalIntegrable 0 T
  have hineq : ∀ s ∈ Set.Icc 0 T,
      ν * P s ≤ -(-2 * ν * P s + 2 * galerkinEnstrophyStretching K u s) +
        (27 / (16 * ν ^ 3)) * (2 * Real.sqrt 2 * (Ω 0) ^ 3) := by
    intro s hs
    have hcubic := step32_large_data_enstrophy_cubic_differential_inequality K h0 ν hν u hsol s
    have hΩs_le : Ω s ≤ Real.sqrt 2 * Ω 0 := (hloc s hs).2
    have hΩs_pow3 : (Ω s) ^ 3 ≤ (Real.sqrt 2 * Ω 0) ^ 3 :=
      pow_le_pow_left₀ (hΩ_nn s) hΩs_le 3
    have hpow_eq : (Real.sqrt 2 * Ω 0) ^ 3 = 2 * Real.sqrt 2 * (Ω 0) ^ 3 := by
      have h2 : Real.sqrt 2 ^ 3 = Real.sqrt 2 ^ 2 * Real.sqrt 2 := by ring
      rw [mul_pow, h2, Real.sq_sqrt (by norm_num)]
    rw [hpow_eq] at hΩs_pow3
    have hC_nn : 0 ≤ 27 / (16 * ν ^ 3) := by positivity
    have hm := mul_le_mul_of_nonneg_left hΩs_pow3 hC_nn
    linarith
  have hint_neg :
      IntervalIntegrable (fun s => -(-2 * ν * P s + 2 * galerkinEnstrophyStretching K u s)) volume 0 T :=
    hΩ'_cont.neg.intervalIntegrable 0 T
  have hint_c :
      IntervalIntegrable (fun _ : ℝ => (27 / (16 * ν ^ 3)) * (2 * Real.sqrt 2 * (Ω 0) ^ 3)) volume 0 T :=
    continuous_const.intervalIntegrable 0 T
  have hmono := intervalIntegral.integral_mono_on (μ := volume) hT0 hint_P hint_rhs hineq
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun s _ => step30_galerkin_enstrophy_exact_deriv K ν u hsol s) (hΩ'_cont.intervalIntegrable 0 T)
  rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_add hint_neg hint_c,
    intervalIntegral.integral_neg, intervalIntegral.integral_const, smul_eq_mul, sub_zero] at hmono
  have htail :
      ((27 / (16 * ν ^ 3)) * (2 * Real.sqrt 2 * (Ω 0) ^ 3)) * T ≤ Ω 0 := by
    have hfac :
        ((27 / (16 * ν ^ 3)) * (2 * Real.sqrt 2 * (Ω 0) ^ 3)) * T =
          (Real.sqrt 2 * Ω 0) * ((27 / (8 * ν ^ 3)) * (Ω 0) ^ 2 * T) := by ring
    rw [hfac]
    have h1 : (Real.sqrt 2 * Ω 0) * ((27 / (8 * ν ^ 3)) * (Ω 0) ^ 2 * T) ≤ (Real.sqrt 2 * Ω 0) * (1 / 2) :=
      mul_le_mul_of_nonneg_left hT_loc (mul_nonneg (Real.sqrt_nonneg 2) (hΩ_nn 0))
    have hsqrt2_le2 : Real.sqrt 2 ≤ 2 := by
      have h := Real.le_sqrt_of_sq_le (by norm_num : (Real.sqrt 2) ^ 2 ≤ 2 ^ 2)
      rwa [Real.sqrt_sq (by norm_num)] at h
    have h2 : (Real.sqrt 2 * Ω 0) * (1 / 2) ≤ Ω 0 := by nlinarith [hΩ_nn 0]
    exact le_trans h1 h2
  have hΩT_nn := hΩ_nn T
  linarith

/-- **Physical-Space Prodi–Serrin `L^2_t L^\infty_x` Criterion (Uniform in `K`)**:
if `sup_x |u(t, x)|^2 ≤ M(t)^2` on `[0, T]` with continuous `M`, then uniformly in `K`:
`Ω(t) ≤ Ω(0) exp((1/ν) ∫_0^t M(s)^2 ds)` and
`Ω(T) + ν ∫_0^T P(s) ds ≤ Ω(0) (1 + ((1/ν) ∫_0^T M(s)^2 ds) exp((1/ν) ∫_0^T M(s)^2 ds))`. -/
theorem step32_phys_prodi_serrin_L2_Linf_regularity
    (K : Finset (Fin 3 → ℤ)) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    {T : ℝ} (hT : 0 ≤ T) (M : ℝ → ℝ) (hM_cont : ContinuousOn M (Set.Icc 0 T))
    (hM_bound : ∀ t ∈ Set.Icc 0 T, ∀ x : Torus3, normSq3R (physVelR K (u t) x) ≤ (M t) ^ 2) :
    (∀ t ∈ Set.Icc (0 : ℝ) T,
      galerkinEnstrophy K u t ≤
        galerkinEnstrophy K u 0 * Real.exp ((1 / ν) * ∫ s in (0 : ℝ)..t, (M s) ^ 2)) ∧
    (galerkinEnstrophy K u T + ν * ∫ s in (0 : ℝ)..T, galerkinPalinstrophy K u s ≤
      galerkinEnstrophy K u 0 *
        (1 + ((1 / ν) * ∫ s in (0 : ℝ)..T, (M s) ^ 2) *
          Real.exp ((1 / ν) * ∫ s in (0 : ℝ)..T, (M s) ^ 2))) := by
  set Ω := galerkinEnstrophy K u
  set P := galerkinPalinstrophy K u
  let M_ext : ℝ → ℝ := fun s => M (max 0 (min T s))
  have hMext_cont : Continuous M_ext :=
    hM_cont.comp_continuous (continuous_const.max (continuous_const.min continuous_id))
      fun s => ⟨le_max_left _ _, max_le hT (min_le_left _ _)⟩
  have hMext_eq : ∀ {s : ℝ}, s ∈ Set.Icc 0 T → M_ext s = M s := fun {s} hs => by
    dsimp only [M_ext]
    rw [min_eq_right hs.2, max_eq_right hs.1]
  have hint_Mext : ∀ t ∈ Set.Icc 0 T,
      ∫ s in (0 : ℝ)..t, (M_ext s) ^ 2 = ∫ s in (0 : ℝ)..t, (M s) ^ 2 := by
    intro t ht
    refine intervalIntegral.integral_congr fun s hs => ?_
    rw [Set.uIcc_of_le ht.1] at hs
    rw [hMext_eq ⟨hs.1, le_trans hs.2 ht.2⟩]
  have hdiff_ineq : ∀ s ∈ Set.Icc 0 T,
      (-2 * ν * P s + 2 * galerkinEnstrophyStretching K u s) + ν * P s ≤
        ((M_ext s) ^ 2 / ν) * Ω s := by
    intro s hs
    have hpoint : ∀ x : Torus3,
        2 * (∑ r : Fin 3, physLapR K (u s) x r * physAdvR K (u s) x r) ≤
          ν * normSq3R (physLapR K (u s) x) + ((M s) ^ 2 / ν) * frobSq3R (physGradMatR K (u s) x) := by
      intro x
      have hadv_r : ∀ r : Fin 3,
          (physAdvR K (u s) x r) ^ 2 ≤
            normSq3R (physVelR K (u s) x) * ∑ j : Fin 3, (physGradMatR K (u s) x r j) ^ 2 := by
        intro r
        unfold physAdvR normSq3R dot3R
        simp only [← sq]
        exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
          (fun j => physVelR K (u s) x j) (fun j => physGradMatR K (u s) x r j)
      have hadv_norm :
          normSq3R (physAdvR K (u s) x) ≤ (M s) ^ 2 * frobSq3R (physGradMatR K (u s) x) := by
        have hsum_adv : normSq3R (physAdvR K (u s) x) = ∑ r : Fin 3, (physAdvR K (u s) x r) ^ 2 := by
          unfold normSq3R dot3R; simp only [sq]
        rw [hsum_adv]
        calc
          ∑ r : Fin 3, (physAdvR K (u s) x r) ^ 2
              ≤ ∑ r : Fin 3, normSq3R (physVelR K (u s) x) * ∑ j : Fin 3, (physGradMatR K (u s) x r j) ^ 2 :=
                Finset.sum_le_sum fun r _ => hadv_r r
          _ = normSq3R (physVelR K (u s) x) * frobSq3R (physGradMatR K (u s) x) := by
              unfold frobSq3R; rw [Finset.mul_sum]
          _ ≤ (M s) ^ 2 * frobSq3R (physGradMatR K (u s) x) :=
              mul_le_mul_of_nonneg_right (hM_bound s hs x) (step27_frobSq3R_nonneg _)
      have hyoung : ∀ r : Fin 3,
          2 * (physLapR K (u s) x r * physAdvR K (u s) x r) ≤
            ν * (physLapR K (u s) x r) ^ 2 + (1 / ν) * (physAdvR K (u s) x r) ^ 2 := by
        intro r
        have hsq : 0 ≤ (ν * physLapR K (u s) x r - physAdvR K (u s) x r) ^ 2 / ν :=
          div_nonneg (sq_nonneg _) hν.le
        have hid :
            (ν * physLapR K (u s) x r - physAdvR K (u s) x r) ^ 2 / ν =
              (ν * (physLapR K (u s) x r) ^ 2 + (1 / ν) * (physAdvR K (u s) x r) ^ 2) -
                2 * (physLapR K (u s) x r * physAdvR K (u s) x r) := by
          field_simp [hν.ne']
          ring
        linarith
      calc
        2 * ∑ r : Fin 3, physLapR K (u s) x r * physAdvR K (u s) x r
            = ∑ r : Fin 3, 2 * (physLapR K (u s) x r * physAdvR K (u s) x r) := Finset.mul_sum _ _ _
        _ ≤ ∑ r : Fin 3, (ν * (physLapR K (u s) x r) ^ 2 + (1 / ν) * (physAdvR K (u s) x r) ^ 2) :=
            Finset.sum_le_sum fun r _ => hyoung r
        _ = ν * normSq3R (physLapR K (u s) x) + (1 / ν) * normSq3R (physAdvR K (u s) x) := by
            unfold normSq3R dot3R
            simp only [Finset.sum_add_distrib, ← Finset.mul_sum, ← sq]
        _ ≤ ν * normSq3R (physLapR K (u s) x) + (1 / ν) * ((M s) ^ 2 * frobSq3R (physGradMatR K (u s) x)) := by
            gcongr
        _ = ν * normSq3R (physLapR K (u s) x) + ((M s) ^ 2 / ν) * frobSq3R (physGradMatR K (u s) x) := by
            ring
    have hcont_l : Continuous (fun x : Torus3 => 2 * ∑ r : Fin 3, physLapR K (u s) x r * physAdvR K (u s) x r) :=
      continuous_const.mul (continuous_finsetSum Finset.univ fun r _ =>
        (continuous_physLapR K (u s) r).mul (continuous_physAdvR K (u s) r))
    have hcont_lap : Continuous (fun x : Torus3 => normSq3R (physLapR K (u s) x)) := by
      unfold normSq3R dot3R
      exact continuous_finsetSum Finset.univ fun r _ =>
        (continuous_physLapR K (u s) r).mul (continuous_physLapR K (u s) r)
    have hcont_grad : Continuous (fun x : Torus3 => frobSq3R (physGradMatR K (u s) x)) := by
      unfold frobSq3R
      exact continuous_finsetSum Finset.univ fun i _ =>
        continuous_finsetSum Finset.univ fun j _ => (continuous_physGradMatR32 K (u s) i j).pow 2
    have hcont_r : Continuous (fun x : Torus3 =>
        ν * normSq3R (physLapR K (u s) x) + ((M s) ^ 2 / ν) * frobSq3R (physGradMatR K (u s) x)) :=
      (continuous_const.mul hcont_lap).add (continuous_const.mul hcont_grad)
    have hint_l :
        MeasureTheory.Integrable (fun x : Torus3 => 2 * ∑ r : Fin 3, physLapR K (u s) x r * physAdvR K (u s) x r)
          torus3Haar :=
      hcont_l.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
    have hint_r :
        MeasureTheory.Integrable (fun x : Torus3 =>
          ν * normSq3R (physLapR K (u s) x) + ((M s) ^ 2 / ν) * frobSq3R (physGradMatR K (u s) x))
          torus3Haar :=
      hcont_r.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
    have hint_mono := MeasureTheory.integral_mono hint_l hint_r hpoint
    have hint_lap : MeasureTheory.Integrable (fun x : Torus3 => ν * normSq3R (physLapR K (u s) x)) torus3Haar :=
      (continuous_const.mul hcont_lap).integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
    have hint_grad : MeasureTheory.Integrable
        (fun x : Torus3 => ((M s) ^ 2 / ν) * frobSq3R (physGradMatR K (u s) x)) torus3Haar :=
      (continuous_const.mul hcont_grad).integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
    rw [MeasureTheory.integral_const_mul, MeasureTheory.integral_add hint_lap hint_grad,
      MeasureTheory.integral_const_mul, MeasureTheory.integral_const_mul] at hint_mono
    rw [← step32_galerkin_stretching_eq_phys_lap_adv K hsol.symK u s (hsol.realField s) (hsol.divFree s),
      galerkinPalinstrophy_eq_phys_lap_integral K hsol.symK (u s) (hsol.realField s),
      galerkinEnstrophy_eq_phys_grad_integral K hsol.symK (u s) (hsol.realField s) (hsol.divFree s)] at hint_mono
    have hPs : galerkinPalinstrophy K (fun _ => u s) 0 = P s := rfl
    have hΩs : galerkinEnstrophy K (fun _ => u s) 0 = Ω s := rfl
    rw [hPs, hΩs] at hint_mono
    rw [hMext_eq hs]
    change (-2 * ν * P s + 2 * galerkinEnstrophyStretching K u s) + ν * P s ≤ ((M s) ^ 2 / ν) * Ω s
    linarith
  have hP_nn : ∀ s : ℝ, 0 ≤ P s := fun s => by
    unfold P galerkinPalinstrophy
    exact Finset.sum_nonneg fun _ _ => mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hpart1 : ∀ t ∈ Set.Icc (0 : ℝ) T,
      Ω t ≤ Ω 0 * Real.exp ((1 / ν) * ∫ s in (0 : ℝ)..t, (M s) ^ 2) := by
    intro t ht
    have hgron := step29_smooth_gronwall_bound ht.1 Ω
      (fun s => -2 * ν * P s + 2 * galerkinEnstrophyStretching K u s)
      (fun s => (M_ext s) ^ 2 / ν)
      ((hMext_cont.pow 2).div_const ν)
      (fun s _ => step30_galerkin_enstrophy_exact_deriv K ν u hsol s)
      (fun s hs => by
        have hsT : s ∈ Set.Icc 0 T := ⟨hs.1, le_trans hs.2 ht.2⟩
        have hνP : 0 ≤ ν * P s := mul_nonneg hν.le (hP_nn s)
        linarith [hdiff_ineq s hsT])
    have heq_int : ∫ s in (0 : ℝ)..t, (M_ext s) ^ 2 / ν =
        (1 / ν) * ∫ s in (0 : ℝ)..t, (M s) ^ 2 := by
      have h1 : (fun s => (M_ext s) ^ 2 / ν) = fun s => (1 / ν) * (M_ext s) ^ 2 := by
        funext s; ring
      rw [h1, intervalIntegral.integral_const_mul, hint_Mext t ht]
    rwa [heq_int] at hgron
  refine ⟨hpart1, ?_⟩
  have hu_cont : ∀ k ∈ K, ∀ r : Fin 3, Continuous (fun s => u s k r) := fun k hk r =>
    continuous_iff_continuousAt.mpr fun s => (hsol.ode s k hk r).continuousAt
  have hP_cont : Continuous P := by
    unfold P galerkinPalinstrophy
    exact continuous_finsetSum K fun k hk =>
      continuous_const.mul (continuous_finsetSum Finset.univ fun r _ => (hu_cont k hk r).norm.pow 2)
  have hS_cont : Continuous (fun s => galerkinEnstrophyStretching K u s) := by
    unfold galerkinEnstrophyStretching
    refine (continuous_finsetSum K fun k hk => continuous_const.mul
      (continuous_finsetSum Finset.univ fun r _ => ?_)).neg
    refine Complex.continuous_re.comp ((hu_cont k hk r).star.mul ?_)
    have hadv_cont : ∀ j : Fin 3, Continuous (fun s => galerkinAdvection K (u s) (u s) k j) := by
      intro j; unfold galerkinAdvection
      refine continuous_const.mul (continuous_finsetSum K fun p hp =>
        continuous_finsetSum K fun q hq => ?_)
      by_cases hpq : p + q = k
      · simp only [hpq, ↓reduceIte]
        exact (continuous_finsetSum Finset.univ fun i _ =>
          (hu_cont p hp i).mul continuous_const).mul (hu_cont q hq j)
      · simp only [hpq, ↓reduceIte]; exact continuous_const
    by_cases hk0 : k = 0
    · subst hk0; simpa [lerayProjMode] using hadv_cont r
    · simp only [lerayProjMode, hk0, ↓reduceIte]
      exact continuous_finsetSum Finset.univ fun j _ => continuous_const.mul (hadv_cont j)
  have hΩ'_cont : Continuous (fun s => -2 * ν * P s + 2 * galerkinEnstrophyStretching K u s) :=
    (continuous_const.mul hP_cont).add (continuous_const.mul hS_cont)
  have hint_lhs :
      IntervalIntegrable
        (fun s => (-2 * ν * P s + 2 * galerkinEnstrophyStretching K u s) + ν * P s) volume 0 T :=
    (hΩ'_cont.add (continuous_const.mul hP_cont)).intervalIntegrable 0 T
  let K_exp : ℝ := Ω 0 * Real.exp ((1 / ν) * ∫ s in (0 : ℝ)..T, (M s) ^ 2)
  have hint_rhs : IntervalIntegrable (fun s => K_exp * ((M_ext s) ^ 2 / ν)) volume 0 T :=
    (continuous_const.mul ((hMext_cont.pow 2).div_const ν)).intervalIntegrable 0 T
  have hineq2 : ∀ s ∈ Set.Icc 0 T,
      (-2 * ν * P s + 2 * galerkinEnstrophyStretching K u s) + ν * P s ≤
        K_exp * ((M_ext s) ^ 2 / ν) := by
    intro s hs
    have h1 := hdiff_ineq s hs
    have h2 : Ω s ≤ K_exp := by
      have hs_le := hpart1 s hs
      have hexp_le :
          Real.exp ((1 / ν) * ∫ r in (0 : ℝ)..s, (M r) ^ 2) ≤
            Real.exp ((1 / ν) * ∫ r in (0 : ℝ)..T, (M r) ^ 2) := by
        refine Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left ?_ (by positivity))
        rw [← hint_Mext s hs, ← hint_Mext T ⟨hT, le_rfl⟩]
        exact intervalIntegral.integral_mono_interval (μ := volume) le_rfl hs.1 hs.2
          (Filter.Eventually.of_forall fun r => sq_nonneg (M_ext r)) ((hMext_cont.pow 2).intervalIntegrable 0 T)
      have hΩ0_nn : 0 ≤ Ω 0 := by
        unfold Ω galerkinEnstrophy
        exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
      exact le_trans hs_le (mul_le_mul_of_nonneg_left hexp_le hΩ0_nn)
    have h3 : 0 ≤ (M_ext s) ^ 2 / ν := div_nonneg (sq_nonneg _) hν.le
    exact le_trans h1 (by rw [mul_comm K_exp]; exact mul_le_mul_of_nonneg_left h2 h3)
  have hint_P_int : IntervalIntegrable (fun s => ν * P s) volume 0 T :=
    (continuous_const.mul hP_cont).intervalIntegrable 0 T
  have hmono := intervalIntegral.integral_mono_on (μ := volume) hT hint_lhs hint_rhs hineq2
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun s _ => step30_galerkin_enstrophy_exact_deriv K ν u hsol s) (hΩ'_cont.intervalIntegrable 0 T)
  rw [intervalIntegral.integral_add (hΩ'_cont.intervalIntegrable 0 T) hint_P_int, hftc,
    intervalIntegral.integral_const_mul ν P, intervalIntegral.integral_const_mul K_exp] at hmono
  have heq_intT : ∫ s in (0 : ℝ)..T, (M_ext s) ^ 2 / ν =
      (1 / ν) * ∫ s in (0 : ℝ)..T, (M s) ^ 2 := by
    have h1 : (fun s => (M_ext s) ^ 2 / ν) = fun s => (1 / ν) * (M_ext s) ^ 2 := by
      funext s; ring
    rw [h1, intervalIntegral.integral_const_mul, hint_Mext T ⟨hT, le_rfl⟩]
  rw [heq_intT] at hmono
  dsimp only [K_exp] at hmono
  linarith

/-- **Physical-Space Evan Miller `λ₂⁺` Criterion via 1956 Betchov Identity (Uniform in `K`)**:
whenever `-4 det(S(t,x)) ≤ 2 M₂(t) ‖S(t,x)‖_F^2` (e.g. `M₂(t) = sup_x λ₂⁺(t,x)`) on `[0, T]`,
`Ω(t) ≤ Ω(0) exp(∫_0^t (2 M₂(s) - 8 π² ν) ds)`. -/
theorem step32_phys_betchov_evan_miller_lambda2_regularity
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    {T : ℝ} (hT : 0 ≤ T) (M₂ : ℝ → ℝ) (hM₂_cont : ContinuousOn M₂ (Set.Icc 0 T))
    (hM₂_bound : ∀ t ∈ Set.Icc 0 T, ∀ x : Torus3,
      -4 * Matrix.det (physStrainMatR K (u t) x) ≤
        2 * M₂ t * frobSq3R (physStrainMatR K (u t) x)) :
    ∀ t ∈ Set.Icc (0 : ℝ) T,
      galerkinEnstrophy K u t ≤
        galerkinEnstrophy K u 0 *
          Real.exp (∫ s in (0 : ℝ)..t, (2 * M₂ s - 8 * Real.pi ^ 2 * ν)) := by
  let M_ext : ℝ → ℝ := fun s => M₂ (max 0 (min T s))
  have hMext_cont : Continuous M_ext :=
    hM₂_cont.comp_continuous (continuous_const.max (continuous_const.min continuous_id))
      fun s => ⟨le_max_left _ _, max_le hT (min_le_left _ _)⟩
  have hMext_eq : ∀ {s : ℝ}, s ∈ Set.Icc 0 T → M_ext s = M₂ s := fun {s} hs => by
    dsimp only [M_ext]
    rw [min_eq_right hs.2, max_eq_right hs.1]
  intro t ht
  have hgron := step29_smooth_gronwall_bound ht.1 (galerkinEnstrophy K u)
    (fun s => -2 * ν * galerkinPalinstrophy K u s + 2 * galerkinEnstrophyStretching K u s)
    (fun s => 2 * M_ext s - 8 * Real.pi ^ 2 * ν)
    ((continuous_const.mul hMext_cont).sub continuous_const)
    (fun s _ => step30_galerkin_enstrophy_exact_deriv K ν u hsol s)
    (fun s hs => by
      have hsT : s ∈ Set.Icc 0 T := ⟨hs.1, le_trans hs.2 ht.2⟩
      have hcont_det : Continuous (fun x : Torus3 => -4 * Matrix.det (physStrainMatR K (u s) x)) := by
        refine continuous_const.mul ?_
        simp_rw [Matrix.det_fin_three]
        have hc := continuous_physStrainMatR32 K (u s)
        exact (((((hc 0 0).mul (hc 1 1)).mul (hc 2 2)).sub
            (((hc 0 0).mul (hc 1 2)).mul (hc 2 1))).sub
            (((hc 0 1).mul (hc 1 0)).mul (hc 2 2))).add
            (((hc 0 1).mul (hc 1 2)).mul (hc 2 0)) |>.add
            (((hc 0 2).mul (hc 1 0)).mul (hc 2 1)) |>.sub
            (((hc 0 2).mul (hc 1 1)).mul (hc 2 0))
      have hcont_S : Continuous (fun x : Torus3 => 2 * M₂ s * frobSq3R (physStrainMatR K (u s) x)) := by
        unfold frobSq3R
        exact continuous_const.mul (continuous_finsetSum Finset.univ fun i _ =>
          continuous_finsetSum Finset.univ fun j _ => (continuous_physStrainMatR32 K (u s) i j).pow 2)
      have hint_det :
          MeasureTheory.Integrable (fun x : Torus3 => -4 * Matrix.det (physStrainMatR K (u s) x))
            torus3Haar :=
        hcont_det.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
      have hint_S :
          MeasureTheory.Integrable (fun x : Torus3 => 2 * M₂ s * frobSq3R (physStrainMatR K (u s) x))
            torus3Haar :=
        hcont_S.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
      have hint_mono := MeasureTheory.integral_mono hint_det hint_S (hM₂_bound s hsT)
      rw [MeasureTheory.integral_const_mul, MeasureTheory.integral_const_mul] at hint_mono
      have hstretch_eq :=
        (step32_galerkin_stretching_eq_phys_vortex_stretching_and_betchov K hsol.symK u s
          (hsol.realField s) (hsol.divFree s)).2.1
      have how := (step31_phys_okubo_weiss_zero_mean K hsol.symK (u s)
        (hsol.realField s) (hsol.divFree s)).1
      have hvort := galerkinEnstrophy_eq_phys_vort_integral K hsol.symK (u s) (hsol.realField s)
      have hvort_s : galerkinEnstrophy K (fun _ => u s) 0 = galerkinEnstrophy K u s := rfl
      rw [hvort_s] at hvort
      have hmul_eq :
          2 * M₂ s * ∫ x : Torus3, frobSq3R (physStrainMatR K (u s) x) ∂torus3Haar =
            M₂ s * galerkinEnstrophy K u s := by
        calc
          2 * M₂ s * ∫ x : Torus3, frobSq3R (physStrainMatR K (u s) x) ∂torus3Haar =
              M₂ s * (2 * ∫ x : Torus3, frobSq3R (physStrainMatR K (u s) x) ∂torus3Haar) := by ring
          _ = M₂ s * ∫ x : Torus3, normSq3R (physVortVecR K (u s) x) ∂torus3Haar := by rw [← how]
          _ = M₂ s * galerkinEnstrophy K u s := by rw [hvort]
      have hstretch_le : galerkinEnstrophyStretching K u s ≤ M₂ s * galerkinEnstrophy K u s := by
        linarith
      have hpoinc := step30_poincare_palinstrophy_ge K h0 u s (hsol.divFree s)
      have hvisc : -2 * ν * galerkinPalinstrophy K u s ≤ -(8 * Real.pi ^ 2 * ν) * galerkinEnstrophy K u s := by
        have hm := mul_le_mul_of_nonneg_left hpoinc hν.le
        linarith
      rw [hMext_eq hsT]
      linarith)
  have heq_int :
      ∫ s in (0 : ℝ)..t, (2 * M_ext s - 8 * Real.pi ^ 2 * ν) =
        ∫ s in (0 : ℝ)..t, (2 * M₂ s - 8 * Real.pi ^ 2 * ν) := by
    refine intervalIntegral.integral_congr fun s hs => ?_
    rw [Set.uIcc_of_le ht.1] at hs
    rw [hMext_eq ⟨hs.1, le_trans hs.2 ht.2⟩]
  rwa [heq_int] at hgron

/-- **Pure Non-Sheet Global Large-Data Regularity (`det S ≥ 0`)**:
for ANY arbitrarily large initial data whose physical strain satisfies `0 ≤ det(S(t,x))` for all `t ≥ 0`
(i.e. `λ₂(t,x) ≤ 0`, ruling out vortex sheets via Step 25/27), uniformly in `K`:
`Ω(T) ≤ Ω(0) exp(-8 π² ν T)` and `2 ν ∫_0^T P(s) ds ≤ Ω(0)`. -/
theorem step32_phys_nonsheet_nonneg_detS_global_large_data_regularity
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    (hdet : ∀ t ≥ 0, ∀ x : Torus3, 0 ≤ Matrix.det (physStrainMatR K (u t) x)) :
    ∀ T ≥ 0,
      galerkinEnstrophy K u T ≤
        galerkinEnstrophy K u 0 * Real.exp (-(8 * Real.pi ^ 2 * ν) * T) ∧
      2 * ν * ∫ s in (0 : ℝ)..T, galerkinPalinstrophy K u s ≤ galerkinEnstrophy K u 0 := by
  intro T hT
  have hpart1 :
      galerkinEnstrophy K u T ≤
        galerkinEnstrophy K u 0 * Real.exp (-(8 * Real.pi ^ 2 * ν) * T) := by
    have hm := step32_phys_betchov_evan_miller_lambda2_regularity K h0 ν hν u hsol hT
      (fun _ => 0) continuousOn_const
      (fun t ht x => by
        have hd := hdet t ht.1 x
        have hS_nn : 0 ≤ frobSq3R (physStrainMatR K (u t) x) := step27_frobSq3R_nonneg _
        linarith)
      T ⟨hT, le_rfl⟩
    convert hm using 3
    simp only [mul_zero, zero_sub, intervalIntegral.integral_const, smul_eq_mul, sub_zero]
    ring
  refine ⟨hpart1, ?_⟩
  have hu_cont : ∀ k ∈ K, ∀ r : Fin 3, Continuous (fun s => u s k r) := fun k hk r =>
    continuous_iff_continuousAt.mpr fun s => (hsol.ode s k hk r).continuousAt
  have hP_cont : Continuous (galerkinPalinstrophy K u) := by
    unfold galerkinPalinstrophy
    exact continuous_finsetSum K fun k hk =>
      continuous_const.mul (continuous_finsetSum Finset.univ fun r _ => (hu_cont k hk r).norm.pow 2)
  have hS_cont : Continuous (fun s => galerkinEnstrophyStretching K u s) := by
    unfold galerkinEnstrophyStretching
    refine (continuous_finsetSum K fun k hk => continuous_const.mul
      (continuous_finsetSum Finset.univ fun r _ => ?_)).neg
    refine Complex.continuous_re.comp ((hu_cont k hk r).star.mul ?_)
    have hadv_cont : ∀ j : Fin 3, Continuous (fun s => galerkinAdvection K (u s) (u s) k j) := by
      intro j; unfold galerkinAdvection
      refine continuous_const.mul (continuous_finsetSum K fun p hp =>
        continuous_finsetSum K fun q hq => ?_)
      by_cases hpq : p + q = k
      · simp only [hpq, ↓reduceIte]
        exact (continuous_finsetSum Finset.univ fun i _ =>
          (hu_cont p hp i).mul continuous_const).mul (hu_cont q hq j)
      · simp only [hpq, ↓reduceIte]; exact continuous_const
    by_cases hk0 : k = 0
    · subst hk0; simpa [lerayProjMode] using hadv_cont r
    · simp only [lerayProjMode, hk0, ↓reduceIte]
      exact continuous_finsetSum Finset.univ fun j _ => continuous_const.mul (hadv_cont j)
  have hΩ'_cont :
      Continuous (fun s => -2 * ν * galerkinPalinstrophy K u s + 2 * galerkinEnstrophyStretching K u s) :=
    (continuous_const.mul hP_cont).add (continuous_const.mul hS_cont)
  have hstretch_nonpos : ∀ s ≥ 0, galerkinEnstrophyStretching K u s ≤ 0 := by
    intro s hs
    have hdet_int : 0 ≤ ∫ x : Torus3, Matrix.det (physStrainMatR K (u s) x) ∂torus3Haar :=
      MeasureTheory.integral_nonneg (hdet s hs)
    have hst := (step32_galerkin_stretching_eq_phys_vortex_stretching_and_betchov K hsol.symK u s
      (hsol.realField s) (hsol.divFree s)).2.1
    linarith
  have hint_P_neg :
      IntervalIntegrable (fun s => (-2 * ν) * galerkinPalinstrophy K u s) volume 0 T :=
    (continuous_const.mul hP_cont).intervalIntegrable 0 T
  have hmono := intervalIntegral.integral_mono_on (μ := volume) hT
    (hΩ'_cont.intervalIntegrable 0 T) hint_P_neg
    (fun s hs => by linarith [hstretch_nonpos s hs.1])
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun s _ => step30_galerkin_enstrophy_exact_deriv K ν u hsol s) (hΩ'_cont.intervalIntegrable 0 T)
  rw [intervalIntegral.integral_const_mul] at hmono
  have hΩT_nn : 0 ≤ galerkinEnstrophy K u T := by
    unfold galerkinEnstrophy
    exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  linarith

/-- **Leray 1934 Large-Data Eventual Global Regularity on `Torus3` (Uniform in `K`)**:
for ANY arbitrarily large initial energy `E(0)` and enstrophy `Ω(0)` on mean-zero cutoff `K` (`0 ∉ K`)
with `ν > 0`, the flow MUST enter Step 30's global trapping basin `Ω(t₀) < (π⁴ / 4) ν²` at some
time `t₀ ≤ 4 E(0) / (π⁴ ν³) + 1`, and thereafter remains bounded and decays exponentially forever on
`[t₀, ∞)` with global `L^2([t₀, ∞); H²)` integrability. -/
theorem step32_leray_large_data_eventual_global_regularity
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    ∃ t₀ ∈ Set.Icc (0 : ℝ) (4 * galerkinEnergy K u 0 / (Real.pi ^ 4 * ν ^ 3) + 1),
      galerkinEnstrophy K u t₀ < (Real.pi ^ 4 / 4) * ν ^ 2 ∧
      ∃ δ₀ : ℝ, 0 < δ₀ ∧ ∀ t ≥ t₀,
        galerkinEnstrophy K u t ≤
          galerkinEnstrophy K u t₀ * Real.exp (-(4 * Real.pi ^ 2 * δ₀) * (t - t₀)) ∧
        δ₀ * ∫ s in t₀..t, galerkinPalinstrophy K u s ≤ galerkinEnstrophy K u t₀ := by
  let T_wait : ℝ := 4 * galerkinEnergy K u 0 / (Real.pi ^ 4 * ν ^ 3) + 1
  have hE0_nn : 0 ≤ galerkinEnergy K u 0 := by
    unfold galerkinEnergy; positivity
  have hT_wait_pos : 0 < T_wait := by dsimp only [T_wait]; positivity
  have hex : ∃ t₀ ∈ Set.Icc (0 : ℝ) T_wait, galerkinEnstrophy K u t₀ < (Real.pi ^ 4 / 4) * ν ^ 2 := by
    by_contra hall
    push Not at hall
    have hu_cont : ∀ k ∈ K, ∀ r : Fin 3, Continuous (fun s => u s k r) := fun k hk r =>
      continuous_iff_continuousAt.mpr fun s => (hsol.ode s k hk r).continuousAt
    have hΩ_cont : Continuous (galerkinEnstrophy K u) := by
      unfold galerkinEnstrophy fourierVort3 cross3C
      refine continuous_finsetSum K fun k hk => continuous_finsetSum Finset.univ fun r _ => ?_
      refine Continuous.pow (Continuous.norm (Continuous.const_mul ?_ _)) 2
      fin_cases r <;> dsimp <;>
        first
        | exact ((continuous_const.mul (hu_cont k hk 2)).sub (continuous_const.mul (hu_cont k hk 1)))
        | exact ((continuous_const.mul (hu_cont k hk 0)).sub (continuous_const.mul (hu_cont k hk 2)))
        | exact ((continuous_const.mul (hu_cont k hk 1)).sub (continuous_const.mul (hu_cont k hk 0)))
    have hmono := intervalIntegral.integral_mono_on (μ := volume) hT_wait_pos.le
      (continuous_const.intervalIntegrable 0 T_wait)
      (hΩ_cont.intervalIntegrable 0 T_wait)
      (fun s hs => hall s hs)
    rw [intervalIntegral.integral_const, smul_eq_mul, sub_zero] at hmono
    have hleray := (step29_leray_hopf_energy_equality_and_bound K ν T_wait u hsol hν.le hT_wait_pos.le).2.2
    have hlow : T_wait * ((Real.pi ^ 4 / 4) * ν ^ 2) ≤
        ∫ s in (0 : ℝ)..T_wait, galerkinEnstrophy K u s := hmono
    have hlow_ν : ν * (T_wait * ((Real.pi ^ 4 / 4) * ν ^ 2)) ≤ galerkinEnergy K u 0 :=
      le_trans (mul_le_mul_of_nonneg_left hlow hν.le) hleray
    have hgt : galerkinEnergy K u 0 < ν * (T_wait * ((Real.pi ^ 4 / 4) * ν ^ 2)) := by
      dsimp only [T_wait]
      have hden : Real.pi ^ 4 * ν ^ 3 ≠ 0 := by positivity
      calc
        galerkinEnergy K u 0 < galerkinEnergy K u 0 + (Real.pi ^ 4 / 4) * ν ^ 3 := by
          have : 0 < (Real.pi ^ 4 / 4) * ν ^ 3 := by positivity
          linarith
        _ = ν * ((4 * galerkinEnergy K u 0 / (Real.pi ^ 4 * ν ^ 3) + 1) * ((Real.pi ^ 4 / 4) * ν ^ 2)) := by
          field_simp [hden]
    linarith
  rcases hex with ⟨t₀, ht₀, hsmall⟩
  let u_shift : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ := fun s => u (s + t₀)
  have hsol_shift : IsGalerkinNSSolution K ν u_shift :=
    { symK := hsol.symK
      realField := fun s => hsol.realField (s + t₀)
      divFree := fun s => hsol.divFree (s + t₀)
      ode := fun s k hk r => by
        have hlin : HasDerivAt (fun x : ℝ => x + t₀) (1 : ℝ) s := (hasDerivAt_id s).add_const t₀
        have hcomp := (hsol.ode (s + t₀) k hk r).scomp s hlin
        simpa only [Function.comp_def, one_smul] using hcomp }
  have hsmall_shift : galerkinEnstrophy K u_shift 0 < (Real.pi ^ 4 / 4) * ν ^ 2 := by
    have heq : galerkinEnstrophy K u_shift 0 = galerkinEnstrophy K u t₀ := by
      unfold galerkinEnstrophy u_shift; simp
    rwa [heq]
  let δ₀ : ℝ := 2 * ν - (4 / Real.pi ^ 2) * Real.sqrt (galerkinEnstrophy K u t₀)
  have hδ₀_eq : 2 * ν - (4 / Real.pi ^ 2) * Real.sqrt (galerkinEnstrophy K u_shift 0) = δ₀ := by
    have heq : galerkinEnstrophy K u_shift 0 = galerkinEnstrophy K u t₀ := by
      unfold galerkinEnstrophy u_shift; simp
    rw [heq]
  obtain ⟨hδ₀_pos, _, hdecay, hpal⟩ :=
    step30_uniform_small_data_global_H1_regularity_and_decay K h0 ν hν u_shift hsol_shift hsmall_shift
  rw [hδ₀_eq] at hδ₀_pos hdecay hpal
  refine ⟨t₀, ht₀, hsmall, δ₀, hδ₀_pos, fun t ht => ?_⟩
  have ht_sub : 0 ≤ t - t₀ := sub_nonneg.mpr ht
  have hdecay_t := hdecay (t - t₀) ht_sub
  have hpal_t := hpal (t - t₀) ht_sub
  have hΩ_eq : galerkinEnstrophy K u_shift (t - t₀) = galerkinEnstrophy K u t := by
    unfold galerkinEnstrophy u_shift; simp [sub_add_cancel]
  have hΩ0_eq : galerkinEnstrophy K u_shift 0 = galerkinEnstrophy K u t₀ := by
    unfold galerkinEnstrophy u_shift; simp
  have hpal_eq :
      ∫ s in (0 : ℝ)..(t - t₀), galerkinPalinstrophy K u_shift s =
        ∫ s in t₀..t, galerkinPalinstrophy K u s := by
    have hfun : (fun s => galerkinPalinstrophy K u_shift s) =
        fun s => galerkinPalinstrophy K u (s + t₀) := rfl
    rw [hfun, intervalIntegral.integral_comp_add_right (galerkinPalinstrophy K u) t₀]
    simp [zero_add, sub_add_cancel]
  rw [hΩ_eq, hΩ0_eq] at hdecay_t
  rw [hpal_eq, hΩ0_eq] at hpal_t
  refine ⟨?_, hpal_t⟩
  convert hdecay_t using 3
  ring

end NavierStokesContinuum
