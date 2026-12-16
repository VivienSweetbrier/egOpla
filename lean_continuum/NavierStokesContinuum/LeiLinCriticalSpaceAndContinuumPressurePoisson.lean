module

public import NavierStokesContinuum.ScaleInvariantCriticalRegularityAndMiddleWindow
public import Mathlib.Analysis.SpecialFunctions.Sqrt

/-!
# Step 34 (`NavierStokesContinuum.LeiLinCriticalSpaceAndContinuumPressurePoisson`)
Critical Lei–Lin `χ⁻¹(T³)` Global Regularity (Breaking Step 30–33 Energy/Enstrophy Barriers)
& Continuum Physical-Space Pressure Poisson / Calderón–Zygmund Isometry on `Torus3`:

1. **Critical Lei–Lin (2011) `χ⁻¹(T³)` Space & Sharp Advection Closure (Uniform in `K`)**:
   `step34_wiener_sq_le_chi_minus_one_mul_chi_one` (`‖u‖_A² ≤ ‖u‖_{χ⁻¹} ‖u‖_{χ¹}`),
   `step34_galerkin_advection_chi_minus_one_bound`,
   `step34_lei_lin_chi_minus_one_integral_inequality`,
   `step34_lei_lin_critical_global_trapping_decay_and_H1_L2H2` (`‖u(0)‖_{χ⁻¹} < ν →` global regularity),
   and `step34_supercritical_barrier_break_witness_in_lei_lin_basin` (explicit nonlinearly interacting
   2-pair witness exceeding arbitrary `B` in `E(0)`, `Ω(0)`, `E(0)Ω(0)`, `E(0)Ω(0)²` simultaneously).
2. **Continuum Physical-Space Pressure Poisson, Helmholtz–Leray, & 2-to-1 Calderón–Zygmund Isometry**:
   `step34_fourier_pressure_source_zero_mean_and_real`,
   `step34_phys_pressure_poisson_and_advection_helmholtz`
   (`-Δp = ‖S‖_F² - ½|ω|²` and `adv + ∇p = P(adv)`),
   `step34_phys_calderon_zygmund_pressure_hessian_isometry`
   (`∫ ‖Π‖_F² = ∫ (‖S‖_F² - ½|ω|²)²` and `∫ ‖Π^{dev}‖_F² = (2/3) ∫ (‖S‖_F² - ½|ω|²)²`),
   `step34_phys_pressure_poincare_and_orthogonality`, and
   `step34_phys_pressure_L2_hessian_galerkin_control` (`L¹_t L²_x` global pressure-Hessian bound).

`probabilistic_structural` (standard Lean classical axioms; 0 `sorryAx`, 0 custom axioms;
global regularity for arbitrary initial data with large critical norm `‖u(0)‖_{χ⁻¹} ≥ ν` remains
the open Clay Millennium frontier).
-/

@[expose] public section

noncomputable section

open scoped ENNReal ComplexConjugate InnerProductSpace Topology

open MeasureTheory Filter

namespace NavierStokesContinuum

/-- Critical Lei–Lin (2011) `χ⁻¹(T³)` norm `∑_{k ∈ K} ‖u_k(t)‖ / (2π |k|)`. -/
def galerkinChiMinusOne (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  ∑ k ∈ K, vecNorm3C (u t k) / (2 * Real.pi * Real.sqrt (normSq3R (kVec k)))

/-- Critical Lei–Lin dissipation norm `χ¹(T³)`: `∑_{k ∈ K} (2π |k|) ‖u_k(t)‖`. -/
def galerkinChiOne (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  ∑ k ∈ K, (2 * Real.pi * Real.sqrt (normSq3R (kVec k))) * vecNorm3C (u t k)

/-- Minkowski-sum quadratic frequency cutoff `K + K`. -/
def quadCutoff (K : Finset (Fin 3 → ℤ)) : Finset (Fin 3 → ℤ) :=
  K.biUnion fun p => K.image fun q => p + q

/-- Fourier mode of the quadratic pressure source `Q = tr((∇u)²) = ‖S‖_F² - ½|ω|²`. -/
def fourierPressureSource (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (m : Fin 3 → ℤ) : ℂ :=
  ∑ p ∈ K, ∑ q ∈ K,
    if p + q = m then
      ∑ i : Fin 3, ∑ j : Fin 3, fourierGrad3 p (u p) i j * fourierGrad3 q (u q) j i
    else 0

/-- Fourier mode of the zero-mean pressure `p` solving `-Δp = Q`. -/
def fourierPressureMode (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (m : Fin 3 → ℤ) : ℂ :=
  if m = 0 then 0
  else fourierPressureSource K u m / ((4 * Real.pi ^ 2 * normSq3R (kVec m) : ℝ) : ℂ)

/-- Fourier mode of the pressure gradient `∇p`. -/
def fourierPressureGradMode (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (m : Fin 3 → ℤ) (i : Fin 3) : ℂ :=
  ((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((m i : ℤ) : ℂ) * fourierPressureMode K u m

/-- Fourier mode of the pressure Hessian `Π_{ij} = ∂_i ∂_j p = -R_i R_j Q`. -/
def fourierPressureHessMode (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (m : Fin 3 → ℤ) (i j : Fin 3) : ℂ :=
  if m = 0 then 0
  else -(((kVec m i * kVec m j / normSq3R (kVec m) : ℝ) : ℂ)) * fourierPressureSource K u m

/-- Real physical-space pressure `p(x)` on `Torus3`. -/
def physPressureR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) : ℝ :=
  (trigPoly (quadCutoff K) (fourierPressureMode K u) x).re

/-- Real physical-space pressure gradient `∇p(x)` on `Torus3`. -/
def physPressureGradR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) : Vec3R :=
  fun i => (trigPoly (quadCutoff K) (fun m => fourierPressureGradMode K u m i) x).re

/-- Real physical-space pressure Hessian `Π(x) = ∇²p(x)` on `Torus3`. -/
def physPressureHessR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) : Mat3R :=
  Matrix.of fun i j => (trigPoly (quadCutoff K) (fun m => fourierPressureHessMode K u m i j) x).re

/-- Deviatoric (nonlocal trace-free) pressure Hessian `Π^{dev}(x) = Π(x) - ⅓ tr(Π(x)) I₃`. -/
def physPressureHessDevR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) : Mat3R :=
  Matrix.of fun i j =>
    physPressureHessR K u x i j -
      (if i = j then (1 / 3 : ℝ) * Matrix.trace (physPressureHessR K u x) else 0)

/-! ### Private Arithmetic, Smoothness, & Calculus Helpers -/

private lemma normSq3R_kVec_ge_one34 {k : Fin 3 → ℤ} (hk : k ≠ 0) :
    (1 : ℝ) ≤ normSq3R (kVec k) := by
  have hex : ∃ r : Fin 3, k r ≠ 0 := by
    by_contra hall
    push Not at hall
    exact hk (funext hall)
  rcases hex with ⟨r, hr⟩
  have h1 : (1 : ℤ) ≤ (k r) * (k r) := by
    have hpos : 0 < k r * k r := mul_self_pos.mpr hr
    omega
  have h1R : (1 : ℝ) ≤ (kVec k r) * (kVec k r) := by
    unfold kVec
    exact_mod_cast h1
  unfold normSq3R dot3R
  have hmem : r ∈ (Finset.univ : Finset (Fin 3)) := Finset.mem_univ r
  have hsingle := Finset.single_le_sum (fun j _ => mul_self_nonneg (kVec k j)) hmem
  exact le_trans h1R hsingle

private lemma freq_weight_pos34 {k : Fin 3 → ℤ} (hk : k ≠ 0) :
    0 < 2 * Real.pi * Real.sqrt (normSq3R (kVec k)) := by
  have h1 : (0 : ℝ) < normSq3R (kVec k) := lt_of_lt_of_le zero_lt_one (normSq3R_kVec_ge_one34 hk)
  exact mul_pos (mul_pos two_pos Real.pi_pos) (Real.sqrt_pos.mpr h1)

private lemma vecNorm3C_nonneg34 (v : Fin 3 → ℂ) : 0 ≤ vecNorm3C v :=
  Real.sqrt_nonneg _

private lemma vecNorm3C_smul34 (c : ℂ) (v : Fin 3 → ℂ) :
    vecNorm3C (fun r => c * v r) = ‖c‖ * vecNorm3C v := by
  unfold vecNorm3C
  have hsum : (∑ r : Fin 3, ‖c * v r‖ ^ 2) = ‖c‖ ^ 2 * ∑ r : Fin 3, ‖v r‖ ^ 2 := by
    simp_rw [norm_mul, mul_pow, ← Finset.mul_sum]
  rw [hsum, Real.sqrt_mul (sq_nonneg ‖c‖), Real.sqrt_sq (norm_nonneg c)]

private lemma vecNorm3C_sum_le34 {ι : Type*} (s : Finset ι) (f : ι → Fin 3 → ℂ) :
    vecNorm3C (fun r => ∑ i ∈ s, f i r) ≤ ∑ i ∈ s, vecNorm3C (f i) := by
  let a : Fin 3 → ℝ := fun r => ∑ i ∈ s, ‖f i r‖
  let S : ℝ := ∑ r : Fin 3, (a r) ^ 2
  have hS_nn : 0 ≤ S := Finset.sum_nonneg fun r _ => sq_nonneg (a r)
  have hS_le : S ≤ (∑ i ∈ s, vecNorm3C (f i)) ^ 2 := by
    by_cases hS0 : S = 0
    · rw [hS0]; exact sq_nonneg _
    · have hS_pos : 0 < S := lt_of_le_of_ne hS_nn (Ne.symm hS0)
      have hsqrt_pos : 0 < Real.sqrt S := Real.sqrt_pos.mpr hS_pos
      have hS_eq : S = ∑ i ∈ s, ∑ r : Fin 3, a r * ‖f i r‖ := by
        calc
          S = ∑ r : Fin 3, a r * a r := by
            unfold S; refine Finset.sum_congr rfl fun r _ => sq (a r)
          _ = ∑ r : Fin 3, ∑ i ∈ s, a r * ‖f i r‖ := by
            refine Finset.sum_congr rfl fun r _ => ?_
            dsimp only [a]; rw [Finset.mul_sum]
          _ = ∑ i ∈ s, ∑ r : Fin 3, a r * ‖f i r‖ := Finset.sum_comm
      have hcs_i : ∀ i ∈ s, ∑ r : Fin 3, a r * ‖f i r‖ ≤ Real.sqrt S * vecNorm3C (f i) := by
        intro i _
        have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
          a (fun r => ‖f i r‖)
        have hsqrt := Real.le_sqrt_of_sq_le hcs
        rwa [Real.sqrt_mul hS_nn] at hsqrt
      have hS_mul : S ≤ Real.sqrt S * ∑ i ∈ s, vecNorm3C (f i) := by
        conv_lhs => rw [hS_eq]
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum hcs_i
      have hsqrt_le : Real.sqrt S ≤ ∑ i ∈ s, vecNorm3C (f i) := by
        have hmul : Real.sqrt S * Real.sqrt S ≤ Real.sqrt S * ∑ i ∈ s, vecNorm3C (f i) := by
          rwa [Real.mul_self_sqrt hS_nn]
        exact le_of_mul_le_mul_left hmul hsqrt_pos
      calc
        S = (Real.sqrt S) ^ 2 := (Real.sq_sqrt hS_nn).symm
        _ ≤ (∑ i ∈ s, vecNorm3C (f i)) ^ 2 := pow_le_pow_left₀ hsqrt_pos.le hsqrt_le 2
  have hcomp_le : ∀ r : Fin 3, ‖∑ i ∈ s, f i r‖ ^ 2 ≤ (a r) ^ 2 := fun r =>
    pow_le_pow_left₀ (norm_nonneg _) (norm_sum_le s fun i => f i r) 2
  have hsum_le : (∑ r : Fin 3, ‖∑ i ∈ s, f i r‖ ^ 2) ≤ (∑ i ∈ s, vecNorm3C (f i)) ^ 2 :=
    le_trans (Finset.sum_le_sum fun r _ => hcomp_le r) hS_le
  unfold vecNorm3C
  calc
    Real.sqrt (∑ r : Fin 3, ‖∑ i ∈ s, f i r‖ ^ 2)
        ≤ Real.sqrt ((∑ i ∈ s, vecNorm3C (f i)) ^ 2) := Real.sqrt_le_sqrt hsum_le
    _ = ∑ i ∈ s, vecNorm3C (f i) :=
        Real.sqrt_sq (Finset.sum_nonneg fun _ _ => vecNorm3C_nonneg34 _)

private lemma galerkinChiMinusOne_nonneg34 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) :
    0 ≤ galerkinChiMinusOne K u t := by
  unfold galerkinChiMinusOne
  exact Finset.sum_nonneg fun _ _ => div_nonneg (vecNorm3C_nonneg34 _) (by positivity)

private lemma galerkinChiOne_nonneg34 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) :
    0 ≤ galerkinChiOne K u t := by
  unfold galerkinChiOne
  exact Finset.sum_nonneg fun _ _ => mul_nonneg (by positivity) (vecNorm3C_nonneg34 _)

private lemma galerkinWienerNorm_nonneg34 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) :
    0 ≤ galerkinWienerNorm K u t := by
  unfold galerkinWienerNorm
  exact Finset.sum_nonneg fun _ _ => vecNorm3C_nonneg34 _

private lemma galerkinEnstrophy_nonneg34 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) :
    0 ≤ galerkinEnstrophy K u t := by
  unfold galerkinEnstrophy
  exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

private lemma continuous_mode34 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    {k : Fin 3 → ℤ} (hk : k ∈ K) (r : Fin 3) :
    Continuous (fun t => u t k r) :=
  continuous_iff_continuousAt.mpr fun t => (hsol.ode t k hk r).continuousAt

private lemma continuous_chiMinusOne34 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (galerkinChiMinusOne K u) := by
  unfold galerkinChiMinusOne vecNorm3C
  exact continuous_finsetSum K fun k hk =>
    ((continuous_finsetSum Finset.univ fun r _ =>
      (continuous_mode34 K ν u hsol hk r).norm.pow 2).sqrt).div_const _

private lemma continuous_chiOne34 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (galerkinChiOne K u) := by
  unfold galerkinChiOne vecNorm3C
  exact continuous_finsetSum K fun k hk =>
    continuous_const.mul ((continuous_finsetSum Finset.univ fun r _ =>
      (continuous_mode34 K ν u hsol hk r).norm.pow 2).sqrt)

private lemma continuous_wiener34 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (galerkinWienerNorm K u) := by
  unfold galerkinWienerNorm vecNorm3C
  exact continuous_finsetSum K fun k hk =>
    (continuous_finsetSum Finset.univ fun r _ =>
      (continuous_mode34 K ν u hsol hk r).norm.pow 2).sqrt

private lemma hasDerivAt_norm_sq_complex34 {f : ℝ → ℂ} {df : ℂ} {t : ℝ}
    (hf : HasDerivAt f df t) :
    HasDerivAt (fun s => ‖f s‖ ^ 2) (2 * (star (f t) * df).re) t := by
  have hre : HasDerivAt (fun s => (f s).re) df.re t :=
    Complex.reCLM.hasFDerivAt.comp_hasDerivAt t hf
  have him : HasDerivAt (fun s => (f s).im) df.im t :=
    Complex.imCLM.hasFDerivAt.comp_hasDerivAt t hf
  have hsum := (hre.fun_mul hre).fun_add (him.fun_mul him)
  have heq : (fun s => (f s).re * (f s).re + (f s).im * (f s).im) = (fun s => ‖f s‖ ^ 2) := by
    funext s
    rw [Complex.sq_norm, Complex.normSq_apply]
  have hderiv :
      (df.re * (f t).re + (f t).re * df.re) + (df.im * (f t).im + (f t).im * df.im) =
        2 * (star (f t) * df).re := by
    rw [Complex.star_def, Complex.mul_re, Complex.conj_re, Complex.conj_im]
    ring
  rw [heq, hderiv] at hsum
  exact hsum

private lemma mode_normSq_deriv34 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    (t : ℝ) {k : Fin 3 → ℤ} (hk : k ∈ K) :
    HasDerivAt (fun s => ∑ r : Fin 3, ‖u s k r‖ ^ 2)
      (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u t k r‖ ^ 2) -
        2 * (∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re) t := by
  have hmode :
      HasDerivAt (fun s => ∑ r : Fin 3, ‖u s k r‖ ^ 2)
        (∑ r : Fin 3, 2 * (star (u t k r) *
          (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * u t k r -
            lerayProjMode k (galerkinAdvection K (u t) (u t) k) r)).re) t :=
    HasDerivAt.fun_sum fun r _ => hasDerivAt_norm_sq_complex34 (hsol.ode t k hk r)
  have hleray_drop :
      ∑ r : Fin 3, star (u t k r) * lerayProjMode k (galerkinAdvection K (u t) (u t) k) r =
        ∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r := by
    rw [step29_lerayProjMode_hermitian]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [step29_lerayProjMode_fix_div_free k (u t k) (hsol.divFree t k hk) r]
  have hleray_re :
      (∑ r : Fin 3, (star (u t k r) * lerayProjMode k (galerkinAdvection K (u t) (u t) k) r).re) =
        (∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re := by
    have hre := congrArg Complex.re hleray_drop
    have hre_sum : ∀ f : Fin 3 → ℂ, (∑ r : Fin 3, f r).re = ∑ r : Fin 3, (f r).re := fun f => by
      simp [Fin.sum_univ_three]
    rw [← hre_sum, hre]
  have hterm : ∀ r : Fin 3,
      2 * (star (u t k r) *
        (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * u t k r -
          lerayProjMode k (galerkinAdvection K (u t) (u t) k) r)).re =
        (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ‖u t k r‖ ^ 2) -
          2 * (star (u t k r) * lerayProjMode k (galerkinAdvection K (u t) (u t) k) r).re := by
    intro r
    have hsub :
        star (u t k r) *
            (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * u t k r -
              lerayProjMode k (galerkinAdvection K (u t) (u t) k) r) =
          -((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * (star (u t k r) * u t k r) -
            star (u t k r) * lerayProjMode k (galerkinAdvection K (u t) (u t) k) r := by ring
    have hconj :
        (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * (star (u t k r) * u t k r)).re =
          -(4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ‖u t k r‖ ^ 2 := by
      rw [neg_mul, Complex.neg_re, Complex.star_def, Complex.conj_mul',
        ← Complex.ofReal_pow, ← Complex.ofReal_mul, Complex.ofReal_re]
      ring
    rw [hsub, Complex.sub_re, hconj]
    ring
  convert hmode using 1
  simp_rw [Finset.sum_congr rfl fun r _ => hterm r, Finset.sum_sub_distrib, ← Finset.mul_sum,
    hleray_re]

private lemma re_finset_sum34 {ι : Type*} (s : Finset ι) (f : ι → ℂ) :
    (∑ i ∈ s, f i).re = ∑ i ∈ s, (f i).re := by
  classical
  induction s using Finset.induction with
  | empty => simp
  | insert a s ha ih => simp [ha, ih]

private lemma trigPoly_im_eq_zero34 (M : Finset (Fin 3 → ℤ))
    (hM : IsSymmetricCutoff M) (f : (Fin 3 → ℤ) → ℂ)
    (hf : ∀ m ∈ M, star (f m) = f (-m)) (x : Torus3) :
    (trigPoly M f x).im = 0 := by
  have hstar : star (trigPoly M f x) = trigPoly M f x := by
    unfold trigPoly
    rw [star_sum]
    refine Finset.sum_bij (fun m _ => -m) (fun m hm => hM m hm)
      (fun _ _ _ _ h => neg_inj.mp h) (fun s hs => ⟨-s, hM s hs, neg_neg s⟩) ?_
    intro m hm
    rw [star_mul', hf m hm, step27_fourierChar3_star]
  have him := congrArg Complex.im hstar
  simp only [Complex.star_def, Complex.conj_im] at him
  linarith

private lemma re_sq_eq_norm_sq34 {z : ℂ} (hz : z.im = 0) : z.re ^ 2 = ‖z‖ ^ 2 := by
  rw [Complex.sq_norm, Complex.normSq_apply, hz]
  ring

private lemma quadCutoff_sum_eq34 (K : Finset (Fin 3 → ℤ))
    (c : (Fin 3 → ℤ) → (Fin 3 → ℤ) → ℂ) (f : (Fin 3 → ℤ) → ℂ) :
    ∑ m ∈ quadCutoff K, (∑ p ∈ K, ∑ q ∈ K, if p + q = m then c p q else 0) * f m =
      ∑ p ∈ K, ∑ q ∈ K, c p q * f (p + q) := by
  simp_rw [Finset.sum_mul, ite_mul, zero_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun p hp => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun q hq => ?_
  have hmem : p + q ∈ quadCutoff K := Finset.mem_biUnion.mpr ⟨p, hp, Finset.mem_image.mpr ⟨q, hq, rfl⟩⟩
  simp [hmem]

/-! ### Part I: Critical Lei–Lin `χ⁻¹(T³)` Space (Theorems 1–5) -/

/-- **Wiener–Sobolev Critical Interpolation**:
`‖u(t)‖_{A(T³)}² ≤ ‖u(t)‖_{χ⁻¹} · ‖u(t)‖_{χ¹}` and `4π² ‖u(t)‖_{χ⁻¹} ≤ ‖u(t)‖_{χ¹}`. -/
theorem step34_wiener_sq_le_chi_minus_one_mul_chi_one
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) :
    (galerkinWienerNorm K u t) ^ 2 ≤ galerkinChiMinusOne K u t * galerkinChiOne K u t ∧
    4 * Real.pi ^ 2 * galerkinChiMinusOne K u t ≤ galerkinChiOne K u t := by
  let w : (Fin 3 → ℤ) → ℝ := fun k => 2 * Real.pi * Real.sqrt (normSq3R (kVec k))
  have hw_pos : ∀ k ∈ K, 0 < w k := fun k hk =>
    freq_weight_pos34 (fun hk0 => h0 (hk0 ▸ hk))
  constructor
  · let a : (Fin 3 → ℤ) → ℝ := fun k => Real.sqrt (vecNorm3C (u t k) / w k)
    let b : (Fin 3 → ℤ) → ℝ := fun k => Real.sqrt (w k * vecNorm3C (u t k))
    have hab : ∀ k ∈ K, a k * b k = vecNorm3C (u t k) := by
      intro k hk
      dsimp only [a, b]
      rw [← Real.sqrt_mul (div_nonneg (vecNorm3C_nonneg34 _) (hw_pos k hk).le)]
      have hprod : (vecNorm3C (u t k) / w k) * (w k * vecNorm3C (u t k)) = (vecNorm3C (u t k)) ^ 2 := by
        field_simp [(hw_pos k hk).ne']
      rw [hprod, Real.sqrt_sq (vecNorm3C_nonneg34 _)]
    have ha2 : ∀ k ∈ K, (a k) ^ 2 = vecNorm3C (u t k) / w k := fun k hk =>
      Real.sq_sqrt (div_nonneg (vecNorm3C_nonneg34 _) (hw_pos k hk).le)
    have hb2 : ∀ k ∈ K, (b k) ^ 2 = w k * vecNorm3C (u t k) := fun k hk =>
      Real.sq_sqrt (mul_nonneg (hw_pos k hk).le (vecNorm3C_nonneg34 _))
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq K a b
    have hsum_ab : ∑ k ∈ K, a k * b k = galerkinWienerNorm K u t := by
      unfold galerkinWienerNorm
      exact Finset.sum_congr rfl hab
    have hsum_a2 : ∑ k ∈ K, (a k) ^ 2 = galerkinChiMinusOne K u t := by
      unfold galerkinChiMinusOne
      exact Finset.sum_congr rfl ha2
    have hsum_b2 : ∑ k ∈ K, (b k) ^ 2 = galerkinChiOne K u t := by
      unfold galerkinChiOne
      exact Finset.sum_congr rfl hb2
    rw [hsum_ab, hsum_a2, hsum_b2] at hcs
    exact hcs
  · unfold galerkinChiMinusOne galerkinChiOne
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun k hk => ?_
    have hk_ne : k ≠ 0 := fun hk0 => h0 (hk0 ▸ hk)
    have hnorm_ge : (1 : ℝ) ≤ normSq3R (kVec k) := normSq3R_kVec_ge_one34 hk_ne
    have hw_eq : (w k) ^ 2 = 4 * Real.pi ^ 2 * normSq3R (kVec k) := by
      dsimp only [w]
      rw [mul_pow, mul_pow, Real.sq_sqrt (le_trans zero_le_one hnorm_ge)]
      ring
    have h4pi2_le : 4 * Real.pi ^ 2 ≤ (w k) ^ 2 := by
      rw [hw_eq]
      nlinarith [sq_nonneg Real.pi]
    have hdiv_le : 4 * Real.pi ^ 2 / w k ≤ w k := by
      rw [div_le_iff₀ (hw_pos k hk)]
      simpa [sq] using h4pi2_le
    have hmul := mul_le_mul_of_nonneg_right hdiv_le (vecNorm3C_nonneg34 (u t k))
    have hlhs : 4 * Real.pi ^ 2 * (vecNorm3C (u t k) / w k) = (4 * Real.pi ^ 2 / w k) * vecNorm3C (u t k) := by
      ring
    dsimp only [w] at hmul hlhs
    linarith

/-- **Sharp `χ⁻¹(T³)` Bilinear Advection Bound**:
`∑_{k ∈ K} ‖((u · ∇) u)_k‖ / (2π |k|) ≤ ‖u‖_{A(T³)}² ≤ ‖u‖_{χ⁻¹} · ‖u‖_{χ¹}`. -/
theorem step34_galerkin_advection_chi_minus_one_bound
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) (hdiv : IsDivFreeOn K (u t)) :
    (∀ k ∈ K, vecNorm3C (galerkinAdvection K (u t) (u t) k) ≤
      (2 * Real.pi * Real.sqrt (normSq3R (kVec k))) *
        ∑ p ∈ K, ∑ q ∈ K, if p + q = k then vecNorm3C (u t p) * vecNorm3C (u t q) else 0) ∧
    (∑ k ∈ K, vecNorm3C (galerkinAdvection K (u t) (u t) k) /
        (2 * Real.pi * Real.sqrt (normSq3R (kVec k))) ≤
      (galerkinWienerNorm K u t) ^ 2) ∧
    (∑ k ∈ K, vecNorm3C (galerkinAdvection K (u t) (u t) k) /
        (2 * Real.pi * Real.sqrt (normSq3R (kVec k))) ≤
      galerkinChiMinusOne K u t * galerkinChiOne K u t) := by
  have hmode_bound : ∀ k ∈ K, vecNorm3C (galerkinAdvection K (u t) (u t) k) ≤
      (2 * Real.pi * Real.sqrt (normSq3R (kVec k))) *
        ∑ p ∈ K, ∑ q ∈ K, if p + q = k then vecNorm3C (u t p) * vecNorm3C (u t q) else 0 := by
    intro k _
    let g : Finset.univ.subtype (fun _ : Unit => True) → Unit := fun _ => ()
    have hadv_eq :
        galerkinAdvection K (u t) (u t) k =
          fun r => (((2 * Real.pi : ℝ) : ℂ) * Complex.I) *
            ∑ p ∈ K, ∑ q ∈ K,
              if p + q = k then (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r else 0 := by
      rfl
    rw [hadv_eq, vecNorm3C_smul34]
    have hcoeff_norm : ‖((2 * Real.pi : ℝ) : ℂ) * Complex.I‖ = 2 * Real.pi := by
      rw [norm_mul, Complex.norm_real, Complex.norm_I, mul_one,
        Real.norm_of_nonneg (mul_nonneg two_pos.le Real.pi_pos.le)]
    rw [hcoeff_norm]
    have htri :
        vecNorm3C (fun r => ∑ p ∈ K, ∑ q ∈ K,
            if p + q = k then (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r else 0) ≤
          ∑ p ∈ K, ∑ q ∈ K,
            vecNorm3C (fun r =>
              if p + q = k then (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r else 0) := by
      refine le_trans (vecNorm3C_sum_le34 K _) (Finset.sum_le_sum fun p _ => vecNorm3C_sum_le34 K _)
    have hterm_le : ∀ p ∈ K, ∀ q ∈ K,
        vecNorm3C (fun r =>
            if p + q = k then (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r else 0) ≤
          if p + q = k then Real.sqrt (normSq3R (kVec k)) * (vecNorm3C (u t p) * vecNorm3C (u t q)) else 0 := by
      intro p hp q _
      by_cases hpq : p + q = k
      · simp only [hpq, ↓reduceIte]
        rw [vecNorm3C_smul34]
        have hdot_eq :
            ∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ) = ∑ j : Fin 3, u t p j * ((k j : ℤ) : ℂ) := by
          have hdivp : ∑ j : Fin 3, u t p j * ((p j : ℤ) : ℂ) = 0 := by
            simpa only [mul_comm] using hdiv p hp
          have hadd :
              (∑ j : Fin 3, u t p j * ((p j : ℤ) : ℂ)) +
                  (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) =
                ∑ j : Fin 3, u t p j * ((k j : ℤ) : ℂ) := by
            rw [← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun j _ => ?_
            have hj : p j + q j = k j := by simpa using congr_fun hpq j
            have hjC : ((p j : ℤ) : ℂ) + ((q j : ℤ) : ℂ) = ((k j : ℤ) : ℂ) := by exact_mod_cast hj
            rw [← mul_add, hjC]
          rw [← hadd, hdivp, zero_add]
        have hcs_norm :
            ‖∑ j : Fin 3, u t p j * ((k j : ℤ) : ℂ)‖ ≤
              vecNorm3C (u t p) * Real.sqrt (normSq3R (kVec k)) := by
          have h1 : ‖∑ j : Fin 3, u t p j * ((k j : ℤ) : ℂ)‖ ≤
              ∑ j : Fin 3, ‖u t p j‖ * |(kVec k j)| := by
            calc
              ‖∑ j : Fin 3, u t p j * ((k j : ℤ) : ℂ)‖
                  ≤ ∑ j : Fin 3, ‖u t p j * ((k j : ℤ) : ℂ)‖ := norm_sum_le _ _
              _ = ∑ j : Fin 3, ‖u t p j‖ * |(kVec k j)| := by
                  refine Finset.sum_congr rfl fun j _ => ?_
                  rw [norm_mul, Complex.norm_intCast]
                  rfl
          have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
            (fun j => ‖u t p j‖) (fun j => |(kVec k j)|)
          have hnormSq : ∑ j : Fin 3, |(kVec k j)| ^ 2 = normSq3R (kVec k) := by
            unfold normSq3R dot3R
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [sq_abs, sq]
          rw [hnormSq] at hcs
          have hsqrt := Real.le_sqrt_of_sq_le hcs
          rw [Real.sqrt_mul (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hsqrt
          exact le_trans h1 hsqrt
        rw [hdot_eq]
        have hm := mul_le_mul_of_nonneg_right hcs_norm (vecNorm3C_nonneg34 (u t q))
        linarith [show Real.sqrt (normSq3R (kVec k)) * (vecNorm3C (u t p) * vecNorm3C (u t q)) =
          vecNorm3C (u t p) * Real.sqrt (normSq3R (kVec k)) * vecNorm3C (u t q) by ring]
      · simp only [hpq, ↓reduceIte]
        unfold vecNorm3C
        simp
    have hsum_le := le_trans htri (Finset.sum_le_sum fun p hp => Finset.sum_le_sum fun q hq => hterm_le p hp q hq)
    have hpull :
        ∑ p ∈ K, ∑ q ∈ K,
            (if p + q = k then Real.sqrt (normSq3R (kVec k)) * (vecNorm3C (u t p) * vecNorm3C (u t q)) else 0) =
          Real.sqrt (normSq3R (kVec k)) *
            ∑ p ∈ K, ∑ q ∈ K, if p + q = k then vecNorm3C (u t p) * vecNorm3C (u t q) else 0 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => ?_
      split_ifs <;> ring
    rw [hpull] at hsum_le
    have hm := mul_le_mul_of_nonneg_left hsum_le (by positivity : (0 : ℝ) ≤ 2 * Real.pi)
    linarith
  have hwiener :
      ∑ k ∈ K, vecNorm3C (galerkinAdvection K (u t) (u t) k) /
          (2 * Real.pi * Real.sqrt (normSq3R (kVec k))) ≤
        (galerkinWienerNorm K u t) ^ 2 := by
    have hterm : ∀ k ∈ K,
        vecNorm3C (galerkinAdvection K (u t) (u t) k) /
            (2 * Real.pi * Real.sqrt (normSq3R (kVec k))) ≤
          ∑ p ∈ K, ∑ q ∈ K, if p + q = k then vecNorm3C (u t p) * vecNorm3C (u t q) else 0 := by
      intro k hk
      have hw_pos : 0 < 2 * Real.pi * Real.sqrt (normSq3R (kVec k)) :=
        freq_weight_pos34 (fun hk0 => h0 (hk0 ▸ hk))
      rw [div_le_iff₀ hw_pos]
      simpa [mul_comm] using hmode_bound k hk
    have hsum1 := Finset.sum_le_sum hterm
    have hswap :
        ∑ k ∈ K, ∑ p ∈ K, ∑ q ∈ K,
            (if p + q = k then vecNorm3C (u t p) * vecNorm3C (u t q) else 0) =
          ∑ p ∈ K, ∑ q ∈ K,
            (∑ k ∈ K, if p + q = k then vecNorm3C (u t p) * vecNorm3C (u t q) else 0) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun p _ => Finset.sum_comm
    have hdrop :
        ∑ p ∈ K, ∑ q ∈ K,
            (∑ k ∈ K, if p + q = k then vecNorm3C (u t p) * vecNorm3C (u t q) else 0) ≤
          ∑ p ∈ K, ∑ q ∈ K, vecNorm3C (u t p) * vecNorm3C (u t q) := by
      refine Finset.sum_le_sum fun p _ => Finset.sum_le_sum fun q _ => ?_
      by_cases hpq : p + q ∈ K
      · simp [hpq]
      · have hzero : (∑ k ∈ K, if p + q = k then vecNorm3C (u t p) * vecNorm3C (u t q) else 0) = 0 := by
          refine Finset.sum_eq_zero fun k hk => ?_
          have hne : p + q ≠ k := fun heq => hpq (heq ▸ hk)
          simp [hne]
        rw [hzero]
        exact mul_nonneg (vecNorm3C_nonneg34 _) (vecNorm3C_nonneg34 _)
    have hsq :
        ∑ p ∈ K, ∑ q ∈ K, vecNorm3C (u t p) * vecNorm3C (u t q) = (galerkinWienerNorm K u t) ^ 2 := by
      unfold galerkinWienerNorm
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun p _ => (Finset.mul_sum _ _ _).symm
    exact le_trans hsum1 (by rw [hswap, ← hsq]; exact hdrop)
  have hchi := le_trans hwiener (step34_wiener_sq_le_chi_minus_one_mul_chi_one K h0 u t).1
  exact ⟨hmode_bound, hwiener, hchi⟩

/-- **Exact Lei–Lin `χ⁻¹(T³)` Integral Inequality (Uniform in `K`)**:
for any `a ≤ b`, `‖u(b)‖_{χ⁻¹} + ∫_a^b (ν - ‖u(t)‖_{χ⁻¹}) ‖u(t)‖_{χ¹} dt ≤ ‖u(a)‖_{χ⁻¹}`. -/
theorem step34_lei_lin_chi_minus_one_integral_inequality
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    {a b : ℝ} (hab : a ≤ b) :
    galerkinChiMinusOne K u b +
        ∫ t in a..b, (ν - galerkinChiMinusOne K u t) * galerkinChiOne K u t ≤
      galerkinChiMinusOne K u a := by
  let w : (Fin 3 → ℤ) → ℝ := fun k => 2 * Real.pi * Real.sqrt (normSq3R (kVec k))
  have hw_pos : ∀ k ∈ K, 0 < w k := fun k hk =>
    freq_weight_pos34 (fun hk0 => h0 (hk0 ▸ hk))
  let C_K : ℝ := ∑ k ∈ K, w k
  let X_reg : ℝ → ℝ → ℝ := fun δ t =>
    ∑ k ∈ K, Real.sqrt ((∑ r : Fin 3, ‖u t k r‖ ^ 2) + δ ^ 2) / w k
  have hX_cont_t := continuous_chiMinusOne34 K ν u hsol
  have hX1_cont_t := continuous_chiOne34 K ν u hsol
  have hI_cont : Continuous (fun t => (ν - galerkinChiMinusOne K u t) * galerkinChiOne K u t) :=
    (continuous_const.sub hX_cont_t).mul hX1_cont_t
  have hδ_ineq : ∀ δ : ℝ, 0 < δ →
      X_reg δ b - X_reg δ a +
          ∫ t in a..b, (ν - galerkinChiMinusOne K u t) * galerkinChiOne K u t ≤
        δ * ν * C_K * (b - a) := by
    intro δ hδ
    let X'δ : ℝ → ℝ := fun t =>
      ∑ k ∈ K, (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u t k r‖ ^ 2) -
          2 * (∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re) /
        (2 * Real.sqrt ((∑ r : Fin 3, ‖u t k r‖ ^ 2) + δ ^ 2) * w k)
    have hderiv : ∀ t : ℝ, HasDerivAt (X_reg δ) (X'δ t) t := by
      intro t
      have hterm : ∀ k ∈ K,
          HasDerivAt (fun s => Real.sqrt ((∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2) / w k)
            ((-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u t k r‖ ^ 2) -
                2 * (∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re) /
              (2 * Real.sqrt ((∑ r : Fin 3, ‖u t k r‖ ^ 2) + δ ^ 2) * w k)) t := by
        intro k hk
        have hm : HasDerivAt (fun s => (∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2) _ t :=
          (mode_normSq_deriv34 K ν u hsol t hk).add_const (δ ^ 2)
        have hpos : ((∑ r : Fin 3, ‖u t k r‖ ^ 2) + δ ^ 2) ≠ 0 := by
          have hnn : 0 ≤ ∑ r : Fin 3, ‖u t k r‖ ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
          linarith [sq_pos_of_pos hδ]
        have hsqrt := (HasDerivAt.sqrt hm hpos).div_const (w k)
        convert hsqrt using 1
        rw [div_div]
      exact HasDerivAt.fun_sum hterm
    have hmode_cont : ∀ {k}, k ∈ K → ∀ r, Continuous (fun t => u t k r) :=
      fun hk r => continuous_mode34 K ν u hsol hk r
    have hX'δ_cont : Continuous X'δ := by
      unfold X'δ
      refine continuous_finsetSum K fun k hk => Continuous.div ?_ ?_ ?_
      · have hnorm2_cont : Continuous (fun t => ∑ r : Fin 3, ‖u t k r‖ ^ 2) :=
          continuous_finsetSum Finset.univ fun r _ => (hmode_cont hk r).norm.pow 2
        have hadv_cont : ∀ r : Fin 3, Continuous (fun t => galerkinAdvection K (u t) (u t) k r) := by
          intro r; unfold galerkinAdvection
          refine continuous_const.mul (continuous_finsetSum K fun p hp =>
            continuous_finsetSum K fun q hq => ?_)
          by_cases hpq : p + q = k
          · simp only [hpq, ↓reduceIte]
            exact (continuous_finsetSum Finset.univ fun j _ =>
              (hmode_cont hp j).mul continuous_const).mul (hmode_cont hq r)
          · simp only [hpq, ↓reduceIte]; exact continuous_const
        have hre_cont : Continuous (fun t =>
            (∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re) :=
          Complex.continuous_re.comp (continuous_finsetSum Finset.univ fun r _ =>
            (hmode_cont hk r).star.mul (hadv_cont r))
        exact (continuous_const.mul hnorm2_cont).sub (continuous_const.mul hre_cont)
      · refine Continuous.mul (continuous_const.mul ?_) continuous_const
        exact (continuous_finsetSum Finset.univ fun r _ =>
          (hmode_cont hk r).norm.pow 2).add continuous_const |>.sqrt
      · intro t
        have hnn : 0 ≤ ∑ r : Fin 3, ‖u t k r‖ ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
        have hpos : 0 < (∑ r : Fin 3, ‖u t k r‖ ^ 2) + δ ^ 2 := by linarith [sq_pos_of_pos hδ]
        exact mul_ne_zero (mul_ne_zero two_ne_zero (Real.sqrt_pos.mpr hpos).ne') (hw_pos k hk).ne'
    have hpoint : ∀ t ∈ Set.Icc a b,
        X'δ t + (ν - galerkinChiMinusOne K u t) * galerkinChiOne K u t ≤ δ * ν * C_K := by
      intro t _
      have hterm_le : ∀ k ∈ K,
          ((-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u t k r‖ ^ 2) -
              2 * (∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re) /
            (2 * Real.sqrt ((∑ r : Fin 3, ‖u t k r‖ ^ 2) + δ ^ 2) * w k)) ≤
            -(w k * ν) * vecNorm3C (u t k) + δ * ν * w k +
              vecNorm3C (galerkinAdvection K (u t) (u t) k) / w k := by
        intro k hk
        let N := vecNorm3C (u t k)
        let R := Real.sqrt ((∑ r : Fin 3, ‖u t k r‖ ^ 2) + δ ^ 2)
        have hsum_nn : 0 ≤ ∑ r : Fin 3, ‖u t k r‖ ^ 2 :=
          Finset.sum_nonneg fun _ _ => sq_nonneg _
        have hN_sq : N ^ 2 = ∑ r : Fin 3, ‖u t k r‖ ^ 2 := Real.sq_sqrt hsum_nn
        have hN_nn : 0 ≤ N := vecNorm3C_nonneg34 (u t k)
        have hR_pos : 0 < R := by
          dsimp only [R]
          exact Real.sqrt_pos.mpr (by linarith [hsum_nn, sq_pos_of_pos hδ])
        have hN_le_R : N ≤ R := by
          dsimp only [N, R, vecNorm3C]
          exact Real.sqrt_le_sqrt (by linarith [sq_nonneg δ])
        have hR_le : R ≤ N + δ := by
          have hsq : R ^ 2 ≤ (N + δ) ^ 2 := by
            dsimp only [R]
            rw [Real.sq_sqrt (by linarith [hsum_nn, sq_pos_of_pos hδ]), ← hN_sq]
            nlinarith
          calc
            R ≤ Real.sqrt ((N + δ) ^ 2) := by
              rw [← Real.sqrt_sq hR_pos.le]
              exact Real.sqrt_le_sqrt hsq
            _ = N + δ := Real.sqrt_sq (by linarith)
        have hvisc_num : (N - δ) * R ≤ N ^ 2 := by nlinarith
        have hvisc_div : N - δ ≤ N ^ 2 / R := (le_div_iff₀ hR_pos).mpr hvisc_num
        have hw2_eq : 4 * Real.pi ^ 2 * normSq3R (kVec k) = (w k) ^ 2 := by
          dsimp only [w]
          have h1 : 0 ≤ normSq3R (kVec k) := step27_normSq3R_nonneg _
          rw [mul_pow, mul_pow, Real.sq_sqrt h1]
          ring
        have hvisc_term :
            (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u t k r‖ ^ 2)) /
                (2 * R * w k) ≤
              -(w k * ν) * N + δ * ν * w k := by
          have heq :
              (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u t k r‖ ^ 2)) /
                  (2 * R * w k) =
                -(w k * ν) * (N ^ 2 / R) := by
            rw [← hN_sq, show 4 * Real.pi ^ 2 * ν * normSq3R (kVec k) =
                ν * (4 * Real.pi ^ 2 * normSq3R (kVec k)) by ring, hw2_eq]
            field_simp [(hw_pos k hk).ne', hR_pos.ne']
          rw [heq]
          have hm := mul_le_mul_of_nonneg_left hvisc_div (mul_nonneg (hw_pos k hk).le hν.le)
          linarith
        have hadv_num :
            -(∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re ≤
              N * vecNorm3C (galerkinAdvection K (u t) (u t) k) := by
          have hre_le :
              -(∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re ≤
                ‖∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r‖ :=
            le_trans (neg_le_abs _) (Complex.abs_re_le_norm _)
          have htri :
              ‖∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r‖ ≤
                ∑ r : Fin 3, ‖u t k r‖ * ‖galerkinAdvection K (u t) (u t) k r‖ := by
            calc
              ‖∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r‖
                  ≤ ∑ r : Fin 3, ‖star (u t k r) * galerkinAdvection K (u t) (u t) k r‖ :=
                    norm_sum_le _ _
              _ = ∑ r : Fin 3, ‖u t k r‖ * ‖galerkinAdvection K (u t) (u t) k r‖ := by
                  refine Finset.sum_congr rfl fun r _ => by rw [norm_mul, norm_star]
          have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
            (fun r => ‖u t k r‖) (fun r => ‖galerkinAdvection K (u t) (u t) k r‖)
          have hsqrt := Real.le_sqrt_of_sq_le hcs
          rw [Real.sqrt_mul (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hsqrt
          exact le_trans (le_trans hre_le htri) hsqrt
        have hadv_term :
            (-2 * (∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re) /
                (2 * R * w k) ≤
              vecNorm3C (galerkinAdvection K (u t) (u t) k) / w k := by
          have heq :
              (-2 * (∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re) /
                  (2 * R * w k) =
                -(∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re / (R * w k) := by
            ring
          rw [heq, div_le_div_iff₀ (mul_pos hR_pos (hw_pos k hk)) (hw_pos k hk)]
          have h1 : -(∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re ≤
              R * vecNorm3C (galerkinAdvection K (u t) (u t) k) := by
            have hm := mul_le_mul_of_nonneg_right hN_le_R
              (vecNorm3C_nonneg34 (galerkinAdvection K (u t) (u t) k))
            linarith
          have hm := mul_le_mul_of_nonneg_right h1 (hw_pos k hk).le
          linarith
        have hsplit_div :
            (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u t k r‖ ^ 2) -
                2 * (∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re) /
              (2 * R * w k) =
              ((-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u t k r‖ ^ 2)) /
                  (2 * R * w k)) +
                ((-2 * (∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re) /
                  (2 * R * w k)) := by ring
        change ((-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u t k r‖ ^ 2) -
            2 * (∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r).re) /
          (2 * R * w k)) ≤ _
        rw [hsplit_div]
        linarith
      have hsum_X' := Finset.sum_le_sum hterm_le
      simp_rw [Finset.sum_add_distrib] at hsum_X'
      have hvisc_sum : ∑ k ∈ K, -(w k * ν) * vecNorm3C (u t k) = -(ν * galerkinChiOne K u t) := by
        unfold galerkinChiOne
        rw [Finset.mul_sum, ← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun k _ => by dsimp only [w]; ring
      have hδ_sum : ∑ k ∈ K, δ * ν * w k = δ * ν * C_K := by
        dsimp only [C_K]
        rw [← Finset.mul_sum]
      have hadv_sum :=
        (step34_galerkin_advection_chi_minus_one_bound K h0 u t (hsol.divFree t)).2.2
      dsimp only [X'δ]
      have hadv_eq :
          ∑ k ∈ K, vecNorm3C (galerkinAdvection K (u t) (u t) k) / w k =
            ∑ k ∈ K, vecNorm3C (galerkinAdvection K (u t) (u t) k) /
              (2 * Real.pi * Real.sqrt (normSq3R (kVec k))) := rfl
      rw [hvisc_sum, hδ_sum, hadv_eq] at hsum_X'
      rw [sub_mul]
      linarith
    have hint_sum : IntervalIntegrable
        (fun t => X'δ t + (ν - galerkinChiMinusOne K u t) * galerkinChiOne K u t) volume a b :=
      (hX'δ_cont.add hI_cont).intervalIntegrable a b
    have hmono := intervalIntegral.integral_mono_on (μ := volume) hab
      hint_sum (continuous_const.intervalIntegrable a b) hpoint
    have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun t _ => hderiv t) (hX'δ_cont.intervalIntegrable a b)
    rw [intervalIntegral.integral_add (hX'δ_cont.intervalIntegrable a b) (hI_cont.intervalIntegrable a b),
      hftc, intervalIntegral.integral_const, smul_eq_mul] at hmono
    linarith
  let f : ℝ → ℝ := fun δ =>
    ((X_reg δ b - X_reg δ a) +
      (∫ t in a..b, (ν - galerkinChiMinusOne K u t) * galerkinChiOne K u t)) -
      δ * ν * C_K * (b - a)
  have hf_cont : Continuous f := by
    have hXreg_cont : ∀ t : ℝ, Continuous (fun δ : ℝ => X_reg δ t) := fun t => by
      dsimp only [X_reg]
      exact continuous_finsetSum K fun k _ =>
        ((continuous_const.add (continuous_id.pow 2)).sqrt).div_const _
    exact (((hXreg_cont b).sub (hXreg_cont a)).add continuous_const).sub
      (((continuous_id.mul continuous_const).mul continuous_const).mul continuous_const)
  have hf_le : ∀ n : ℕ, f (1 / ((n : ℝ) + 1)) ≤ 0 := fun n => by
    dsimp only [f]
    exact sub_nonpos.mpr (hδ_ineq (1 / ((n : ℝ) + 1)) (by positivity))
  have htend : Tendsto (fun n : ℕ => f (1 / ((n : ℝ) + 1))) atTop (𝓝 (f 0)) :=
    hf_cont.continuousAt.tendsto.comp tendsto_one_div_add_atTop_nhds_zero_nat
  have hf0 : f 0 ≤ 0 := le_of_tendsto htend (Eventually.of_forall hf_le)
  have hXreg0 : ∀ t : ℝ, X_reg 0 t = galerkinChiMinusOne K u t := fun t => by
    dsimp only [X_reg]
    unfold galerkinChiMinusOne vecNorm3C
    refine Finset.sum_congr rfl fun k _ => ?_
    simp [w]
  dsimp only [f] at hf0
  rw [hXreg0 b, hXreg0 a, zero_mul, zero_mul, zero_mul, sub_zero] at hf0
  linarith

/-- **Critical Lei–Lin Global Trapping, Exponential Decay, `L^2_t A(T³)` Wiener Bound, &
Uniform-in-`K` Global `H¹ ∩ L²_t H²` Regularity**:
any solution with critical norm `‖u(0)‖_{χ⁻¹} < ν` remains trapped, decays exponentially in `χ⁻¹`,
has bounded `L²_t L^∞_x`, and stays globally bounded in `H¹ ∩ L²_t H²` uniformly in `K`. -/
theorem step34_lei_lin_critical_global_trapping_decay_and_H1_L2H2
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    (hsmall : galerkinChiMinusOne K u 0 < ν) :
    let γ : ℝ := ν - galerkinChiMinusOne K u 0
    let B_L2 : ℝ := (galerkinChiMinusOne K u 0) ^ 2 / (ν * γ)
    0 < γ ∧
      (∀ t ≥ 0, galerkinChiMinusOne K u t ≤ galerkinChiMinusOne K u 0) ∧
      (∀ t ≥ 0, galerkinChiMinusOne K u t ≤
        galerkinChiMinusOne K u 0 * Real.exp (-4 * Real.pi ^ 2 * γ * t)) ∧
      (∀ T ≥ 0, γ * ∫ t in (0 : ℝ)..T, galerkinChiOne K u t ≤ galerkinChiMinusOne K u 0) ∧
      (∀ T ≥ 0, ∫ t in (0 : ℝ)..T, (galerkinWienerNorm K u t) ^ 2 ≤
        (galerkinChiMinusOne K u 0) ^ 2 / γ) ∧
      (∀ T ≥ 0, galerkinEnstrophy K u T ≤ galerkinEnstrophy K u 0 * Real.exp B_L2) ∧
      (∀ T ≥ 0, galerkinEnstrophy K u T + ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t ≤
        galerkinEnstrophy K u 0 * (1 + B_L2 * Real.exp B_L2)) := by
  dsimp only
  set X := galerkinChiMinusOne K u
  set X₁ := galerkinChiOne K u
  set W := galerkinWienerNorm K u
  set Ω := galerkinEnstrophy K u
  set P := galerkinPalinstrophy K u
  set γ : ℝ := ν - X 0
  set B_L2 : ℝ := (X 0) ^ 2 / (ν * γ)
  have hγ_pos : 0 < γ := sub_pos.mpr hsmall
  have hX_cont := continuous_chiMinusOne34 K ν u hsol
  have hX1_cont := continuous_chiOne34 K ν u hsol
  have htrap : ∀ t ≥ 0, X t ≤ X 0 := by
    by_contra hnot
    push Not at hnot
    rcases hnot with ⟨t₁, ht₁_ge, hgt⟩
    let S : Set ℝ := Set.Icc 0 t₁ ∩ X ⁻¹' Set.Iic (X 0)
    have hS_ne : S.Nonempty := ⟨0, ⟨⟨le_rfl, ht₁_ge⟩, le_rfl⟩⟩
    have hS_bdd : BddAbove S := ⟨t₁, fun _ hx => hx.1.2⟩
    have hS_closed : IsClosed S :=
      hX_cont.continuousOn.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Iic
    let t₀ := sSup S
    have ht₀_mem : t₀ ∈ S := hS_closed.csSup_mem hS_ne hS_bdd
    have ht₀_ge : 0 ≤ t₀ := ht₀_mem.1.1
    have ht₀_le : t₀ ≤ t₁ := ht₀_mem.1.2
    have hXt₀_le : X t₀ ≤ X 0 := ht₀_mem.2
    have ht₀_lt : t₀ < t₁ := by
      refine lt_of_le_of_ne ht₀_le fun heq => ?_
      rw [heq] at hXt₀_le
      linarith
    have hgt_after : ∀ t ∈ Set.Ioc t₀ t₁, X 0 < X t := by
      intro t ht
      by_contra hle
      have hle' : X t ≤ X 0 := le_of_not_gt hle
      have ht_mem : t ∈ S := ⟨⟨le_trans ht₀_ge ht.1.le, ht.2⟩, hle'⟩
      have := le_csSup hS_bdd ht_mem
      linarith [ht.1]
    have hXt₀_lt : X t₀ < ν := lt_of_le_of_lt hXt₀_le hsmall
    have hcont_t₀ : ContinuousAt X t₀ := hX_cont.continuousAt
    rw [Metric.continuousAt_iff] at hcont_t₀
    rcases hcont_t₀ ((ν - X t₀) / 2) (by linarith) with ⟨δ, hδ_pos, hδ⟩
    let t₂ := min t₁ (t₀ + δ / 2)
    have ht₀_lt_t₂ : t₀ < t₂ := lt_min ht₀_lt (by linarith)
    have ht₂_le_t₁ : t₂ ≤ t₁ := min_le_left _ _
    have hXt₂_gt : X t₀ < X t₂ := lt_of_le_of_lt hXt₀_le (hgt_after t₂ ⟨ht₀_lt_t₂, ht₂_le_t₁⟩)
    have hbud := step34_lei_lin_chi_minus_one_integral_inequality K h0 ν hν u hsol ht₀_lt_t₂.le
    have hnonneg : 0 ≤ ∫ t in t₀..t₂, (ν - X t) * X₁ t := by
      refine intervalIntegral.integral_nonneg ht₀_lt_t₂.le fun t ht => ?_
      have hdist : dist t t₀ < δ := by
        rw [Real.dist_eq, abs_of_nonneg (sub_nonneg.mpr ht.1)]
        have ht_le : t ≤ t₀ + δ / 2 := le_trans ht.2 (min_le_right _ _)
        linarith
      have hbd := hδ hdist
      rw [Real.dist_eq] at hbd
      have hXt_lt : X t < ν := by linarith [(abs_lt.mp hbd).2]
      exact mul_nonneg (sub_nonneg.mpr hXt_lt.le) (galerkinChiOne_nonneg34 K u t)
    linarith
  have hdecay : ∀ t ≥ 0, X t ≤ X 0 * Real.exp (-4 * Real.pi ^ 2 * γ * t) := by
    intro t ht
    let w : (Fin 3 → ℤ) → ℝ := fun k => 2 * Real.pi * Real.sqrt (normSq3R (kVec k))
    have hw_pos : ∀ k ∈ K, 0 < w k := fun k hk =>
      freq_weight_pos34 (fun hk0 => h0 (hk0 ▸ hk))
    let C_K : ℝ := ∑ k ∈ K, w k
    let D_K : ℝ := ∑ k ∈ K, 1 / w k
    let X_reg : ℝ → ℝ → ℝ := fun δ s =>
      ∑ k ∈ K, Real.sqrt ((∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2) / w k
    have hδ_decay : ∀ δ : ℝ, 0 < δ →
        Real.exp (4 * Real.pi ^ 2 * γ * t) * X_reg δ t - X_reg δ 0 ≤
          δ * (ν * C_K + 4 * Real.pi ^ 2 * γ * D_K) *
            ∫ s in (0 : ℝ)..t, Real.exp (4 * Real.pi ^ 2 * γ * s) := by
      intro δ hδ
      let Y'δ : ℝ → ℝ := fun s =>
        Real.exp (4 * Real.pi ^ 2 * γ * s) *
          ((∑ k ∈ K, (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u s k r‖ ^ 2) -
                2 * (∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re) /
              (2 * Real.sqrt ((∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2) * w k)) +
            4 * Real.pi ^ 2 * γ * X_reg δ s)
      have hderiv : ∀ s : ℝ, HasDerivAt (fun r => Real.exp (4 * Real.pi ^ 2 * γ * r) * X_reg δ r) (Y'δ s) s := by
        intro s
        have hexp : HasDerivAt (fun r => Real.exp (4 * Real.pi ^ 2 * γ * r))
            (Real.exp (4 * Real.pi ^ 2 * γ * s) * (4 * Real.pi ^ 2 * γ)) s := by
          have h := ((hasDerivAt_id s).const_mul (4 * Real.pi ^ 2 * γ)).exp
          simpa using h
        have hX_deriv : HasDerivAt (X_reg δ)
            (∑ k ∈ K, (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u s k r‖ ^ 2) -
                2 * (∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re) /
              (2 * Real.sqrt ((∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2) * w k)) s := by
          refine HasDerivAt.fun_sum fun k hk => ?_
          have hm : HasDerivAt (fun r => (∑ i : Fin 3, ‖u r k i‖ ^ 2) + δ ^ 2) _ s :=
            (mode_normSq_deriv34 K ν u hsol s hk).add_const (δ ^ 2)
          have hpos : ((∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2) ≠ 0 := by
            have hnn : 0 ≤ ∑ r : Fin 3, ‖u s k r‖ ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
            linarith [sq_pos_of_pos hδ]
          have hsqrt := (HasDerivAt.sqrt hm hpos).div_const (w k)
          convert hsqrt using 1
          rw [div_div]
        have hm := hexp.mul hX_deriv
        convert hm using 1
        dsimp only [Y'δ]
        ring
      have hmode_cont : ∀ {k}, k ∈ K → ∀ r, Continuous (fun s => u s k r) :=
        fun hk r => continuous_mode34 K ν u hsol hk r
      have hY'_cont : Continuous Y'δ := by
        have hX_cont_δ : Continuous (X_reg δ) := by
          dsimp only [X_reg]
          exact continuous_finsetSum K fun k hk =>
            (((continuous_finsetSum Finset.univ fun r _ =>
              (hmode_cont hk r).norm.pow 2).add continuous_const).sqrt).div_const _
        have hX'δ_cont : Continuous (fun s =>
            ∑ k ∈ K, (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u s k r‖ ^ 2) -
                2 * (∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re) /
              (2 * Real.sqrt ((∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2) * w k)) := by
          refine continuous_finsetSum K fun k hk => Continuous.div ?_ ?_ ?_
          · have hnorm2_cont : Continuous (fun s => ∑ r : Fin 3, ‖u s k r‖ ^ 2) :=
              continuous_finsetSum Finset.univ fun r _ => (hmode_cont hk r).norm.pow 2
            have hadv_cont : ∀ r : Fin 3, Continuous (fun s => galerkinAdvection K (u s) (u s) k r) := by
              intro r; unfold galerkinAdvection
              refine continuous_const.mul (continuous_finsetSum K fun p hp =>
                continuous_finsetSum K fun q hq => ?_)
              by_cases hpq : p + q = k
              · simp only [hpq, ↓reduceIte]
                exact (continuous_finsetSum Finset.univ fun j _ =>
                  (hmode_cont hp j).mul continuous_const).mul (hmode_cont hq r)
              · simp only [hpq, ↓reduceIte]; exact continuous_const
            have hre_cont : Continuous (fun s =>
                (∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re) :=
              Complex.continuous_re.comp (continuous_finsetSum Finset.univ fun r _ =>
                (hmode_cont hk r).star.mul (hadv_cont r))
            exact (continuous_const.mul hnorm2_cont).sub (continuous_const.mul hre_cont)
          · refine Continuous.mul (continuous_const.mul ?_) continuous_const
            exact (continuous_finsetSum Finset.univ fun r _ =>
              (hmode_cont hk r).norm.pow 2).add continuous_const |>.sqrt
          · intro s
            have hnn : 0 ≤ ∑ r : Fin 3, ‖u s k r‖ ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
            have hpos : 0 < (∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2 := by linarith [sq_pos_of_pos hδ]
            exact mul_ne_zero (mul_ne_zero two_ne_zero (Real.sqrt_pos.mpr hpos).ne') (hw_pos k hk).ne'
        exact (Real.continuous_exp.comp (continuous_const.mul continuous_id)).mul
          (hX'δ_cont.add (continuous_const.mul hX_cont_δ))
      have hpoint : ∀ s ∈ Set.Icc (0 : ℝ) t,
          Y'δ s ≤ δ * (ν * C_K + 4 * Real.pi ^ 2 * γ * D_K) * Real.exp (4 * Real.pi ^ 2 * γ * s) := by
        intro s hs
        have hX'δ_le :
            (∑ k ∈ K, (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u s k r‖ ^ 2) -
                  2 * (∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re) /
                (2 * Real.sqrt ((∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2) * w k)) ≤
              -(ν - X s) * X₁ s + δ * ν * C_K := by
          have hterm_le : ∀ k ∈ K,
              ((-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u s k r‖ ^ 2) -
                  2 * (∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re) /
                (2 * Real.sqrt ((∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2) * w k)) ≤
                -(w k * ν) * vecNorm3C (u s k) + δ * ν * w k +
                  vecNorm3C (galerkinAdvection K (u s) (u s) k) / w k := by
            intro k hk
            let N := vecNorm3C (u s k)
            let R := Real.sqrt ((∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2)
            have hsum_nn : 0 ≤ ∑ r : Fin 3, ‖u s k r‖ ^ 2 :=
              Finset.sum_nonneg fun _ _ => sq_nonneg _
            have hN_sq : N ^ 2 = ∑ r : Fin 3, ‖u s k r‖ ^ 2 := Real.sq_sqrt hsum_nn
            have hN_nn : 0 ≤ N := vecNorm3C_nonneg34 (u s k)
            have hR_pos : 0 < R := by
              dsimp only [R]
              exact Real.sqrt_pos.mpr (by linarith [hsum_nn, sq_pos_of_pos hδ])
            have hN_le_R : N ≤ R := by
              dsimp only [N, R, vecNorm3C]
              exact Real.sqrt_le_sqrt (by linarith [sq_nonneg δ])
            have hR_le : R ≤ N + δ := by
              have hsq : R ^ 2 ≤ (N + δ) ^ 2 := by
                dsimp only [R]
                rw [Real.sq_sqrt (by linarith [hsum_nn, sq_pos_of_pos hδ]), ← hN_sq]
                nlinarith
              calc
                R ≤ Real.sqrt ((N + δ) ^ 2) := by
                  rw [← Real.sqrt_sq hR_pos.le]; exact Real.sqrt_le_sqrt hsq
                _ = N + δ := Real.sqrt_sq (by linarith)
            have hvisc_div : N - δ ≤ N ^ 2 / R := (le_div_iff₀ hR_pos).mpr (by nlinarith)
            have hw2_eq : 4 * Real.pi ^ 2 * normSq3R (kVec k) = (w k) ^ 2 := by
              dsimp only [w]
              rw [mul_pow, mul_pow, Real.sq_sqrt (step27_normSq3R_nonneg _)]
              ring
            have hvisc_term :
                (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u s k r‖ ^ 2)) /
                    (2 * R * w k) ≤
                  -(w k * ν) * N + δ * ν * w k := by
              have heq :
                  (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u s k r‖ ^ 2)) /
                      (2 * R * w k) =
                    -(w k * ν) * (N ^ 2 / R) := by
                rw [← hN_sq, show 4 * Real.pi ^ 2 * ν * normSq3R (kVec k) =
                    ν * (4 * Real.pi ^ 2 * normSq3R (kVec k)) by ring, hw2_eq]
                field_simp [(hw_pos k hk).ne', hR_pos.ne']
              rw [heq]
              have hm := mul_le_mul_of_nonneg_left hvisc_div (mul_nonneg (hw_pos k hk).le hν.le)
              linarith
            have hadv_num :
                -(∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re ≤
                  N * vecNorm3C (galerkinAdvection K (u s) (u s) k) := by
              have hre_le :
                  -(∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re ≤
                    ‖∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r‖ :=
                le_trans (neg_le_abs _) (Complex.abs_re_le_norm _)
              have htri :
                  ‖∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r‖ ≤
                    ∑ r : Fin 3, ‖u s k r‖ * ‖galerkinAdvection K (u s) (u s) k r‖ := by
                calc
                  ‖∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r‖
                      ≤ ∑ r : Fin 3, ‖star (u s k r) * galerkinAdvection K (u s) (u s) k r‖ :=
                        norm_sum_le _ _
                  _ = ∑ r : Fin 3, ‖u s k r‖ * ‖galerkinAdvection K (u s) (u s) k r‖ := by
                      refine Finset.sum_congr rfl fun r _ => by rw [norm_mul, norm_star]
              have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
                (fun r => ‖u s k r‖) (fun r => ‖galerkinAdvection K (u s) (u s) k r‖)
              have hsqrt := Real.le_sqrt_of_sq_le hcs
              rw [Real.sqrt_mul (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hsqrt
              exact le_trans (le_trans hre_le htri) hsqrt
            have hadv_term :
                (-2 * (∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re) /
                    (2 * R * w k) ≤
                  vecNorm3C (galerkinAdvection K (u s) (u s) k) / w k := by
              have heq :
                  (-2 * (∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re) /
                      (2 * R * w k) =
                    -(∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re / (R * w k) := by
                ring
              rw [heq, div_le_div_iff₀ (mul_pos hR_pos (hw_pos k hk)) (hw_pos k hk)]
              have h1 : -(∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re ≤
                  R * vecNorm3C (galerkinAdvection K (u s) (u s) k) := by
                have hm := mul_le_mul_of_nonneg_right hN_le_R
                  (vecNorm3C_nonneg34 (galerkinAdvection K (u s) (u s) k))
                linarith
              have hm := mul_le_mul_of_nonneg_right h1 (hw_pos k hk).le
              linarith
            have hsplit_div :
                (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u s k r‖ ^ 2) -
                    2 * (∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re) /
                  (2 * R * w k) =
                  ((-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u s k r‖ ^ 2)) /
                      (2 * R * w k)) +
                    ((-2 * (∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re) /
                      (2 * R * w k)) := by ring
            change ((-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u s k r‖ ^ 2) -
                2 * (∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re) /
              (2 * R * w k)) ≤ _
            rw [hsplit_div]
            linarith
          have hsum_X' := Finset.sum_le_sum hterm_le
          simp_rw [Finset.sum_add_distrib] at hsum_X'
          have hvisc_sum : ∑ k ∈ K, -(w k * ν) * vecNorm3C (u s k) = -(ν * X₁ s) := by
            unfold X₁ galerkinChiOne
            rw [Finset.mul_sum, ← Finset.sum_neg_distrib]
            refine Finset.sum_congr rfl fun k _ => by dsimp only [w]; ring
          have hδ_sum : ∑ k ∈ K, δ * ν * w k = δ * ν * C_K := by
            dsimp only [C_K]; rw [← Finset.mul_sum]
          have hadv_sum :=
            (step34_galerkin_advection_chi_minus_one_bound K h0 u s (hsol.divFree s)).2.2
          have hadv_eq :
              ∑ k ∈ K, vecNorm3C (galerkinAdvection K (u s) (u s) k) / w k =
                ∑ k ∈ K, vecNorm3C (galerkinAdvection K (u s) (u s) k) /
                  (2 * Real.pi * Real.sqrt (normSq3R (kVec k))) := rfl
          rw [hvisc_sum, hδ_sum, hadv_eq] at hsum_X'
          have hX1_eq : galerkinChiOne K u s = X₁ s := rfl
          rw [hX1_eq] at hadv_sum
          have hgoal_rw : -(ν - X s) * X₁ s = -(ν * X₁ s) + galerkinChiMinusOne K u s * X₁ s := by
            dsimp only [X, X₁]; ring
          rw [hgoal_rw]
          linarith
        have hXreg_le : X_reg δ s ≤ X s + δ * D_K := by
          dsimp only [X_reg, D_K]
          have hterm : ∀ k ∈ K, Real.sqrt ((∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2) / w k ≤
              vecNorm3C (u s k) / w k + δ * (1 / w k) := by
            intro k hk
            have hle : Real.sqrt ((∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2) ≤ vecNorm3C (u s k) + δ := by
              have hsq : (∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2 ≤ (vecNorm3C (u s k) + δ) ^ 2 := by
                have hnsq : (vecNorm3C (u s k)) ^ 2 = ∑ r : Fin 3, ‖u s k r‖ ^ 2 :=
                  Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
                rw [← hnsq]
                nlinarith [vecNorm3C_nonneg34 (u s k), hδ.le]
              calc
                Real.sqrt ((∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2)
                    ≤ Real.sqrt ((vecNorm3C (u s k) + δ) ^ 2) := Real.sqrt_le_sqrt hsq
                _ = vecNorm3C (u s k) + δ := Real.sqrt_sq (by linarith [vecNorm3C_nonneg34 (u s k)])
            have hdiv := div_le_div_of_nonneg_right hle (hw_pos k hk).le
            linarith [show (vecNorm3C (u s k) + δ) / w k = vecNorm3C (u s k) / w k + δ * (1 / w k) by ring]
          have hs := Finset.sum_le_sum hterm
          simp_rw [Finset.sum_add_distrib, ← Finset.mul_sum] at hs
          exact hs
        have hXs_le : X s ≤ X 0 := htrap s hs.1
        have hγ_le : γ ≤ ν - X s := by dsimp only [γ]; linarith
        have hX1_ge := (step34_wiener_sq_le_chi_minus_one_mul_chi_one K h0 u s).2
        have hνX1_le : -(ν - X s) * X₁ s ≤ -γ * (4 * Real.pi ^ 2 * X s) := by
          have h1 : -(ν - X s) * X₁ s ≤ -γ * X₁ s := by
            have hm := mul_le_mul_of_nonneg_right hγ_le (galerkinChiOne_nonneg34 K u s)
            linarith
          have h2 : γ * (4 * Real.pi ^ 2 * X s) ≤ γ * X₁ s :=
            mul_le_mul_of_nonneg_left hX1_ge hγ_pos.le
          linarith
        have hinner_le :
            ((∑ k ∈ K, (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (∑ r : Fin 3, ‖u s k r‖ ^ 2) -
                  2 * (∑ r : Fin 3, star (u s k r) * galerkinAdvection K (u s) (u s) k r).re) /
                (2 * Real.sqrt ((∑ r : Fin 3, ‖u s k r‖ ^ 2) + δ ^ 2) * w k)) +
              4 * Real.pi ^ 2 * γ * X_reg δ s) ≤
              δ * (ν * C_K + 4 * Real.pi ^ 2 * γ * D_K) := by
          have hmul : 4 * Real.pi ^ 2 * γ * X_reg δ s ≤ 4 * Real.pi ^ 2 * γ * (X s + δ * D_K) :=
            mul_le_mul_of_nonneg_left hXreg_le (by positivity)
          linarith
        have hm := mul_le_mul_of_nonneg_left hinner_le
          (Real.exp_pos (4 * Real.pi ^ 2 * γ * s)).le
        dsimp only [Y'δ]
        linarith
      have hint_rhs : IntervalIntegrable
          (fun s => δ * (ν * C_K + 4 * Real.pi ^ 2 * γ * D_K) * Real.exp (4 * Real.pi ^ 2 * γ * s))
          volume 0 t :=
        (continuous_const.mul (Real.continuous_exp.comp (continuous_const.mul continuous_id))).intervalIntegrable 0 t
      have hmono := intervalIntegral.integral_mono_on (μ := volume) ht
        (hY'_cont.intervalIntegrable 0 t) hint_rhs hpoint
      have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
        (fun s _ => hderiv s) (hY'_cont.intervalIntegrable 0 t)
      rw [hftc, intervalIntegral.integral_const_mul] at hmono
      simpa only [mul_zero, Real.exp_zero, one_mul] using hmono
    let I_e : ℝ := ∫ s in (0 : ℝ)..t, Real.exp (4 * Real.pi ^ 2 * γ * s)
    let f : ℝ → ℝ := fun δ =>
      (Real.exp (4 * Real.pi ^ 2 * γ * t) * X_reg δ t - X_reg δ 0) -
        δ * (ν * C_K + 4 * Real.pi ^ 2 * γ * D_K) * I_e
    have hf_cont : Continuous f := by
      have hXreg_cont : ∀ s : ℝ, Continuous (fun δ : ℝ => X_reg δ s) := fun s => by
        dsimp only [X_reg]
        exact continuous_finsetSum K fun k _ =>
          ((continuous_const.add (continuous_id.pow 2)).sqrt).div_const _
      exact ((continuous_const.mul (hXreg_cont t)).sub (hXreg_cont 0)).sub
        ((continuous_id.mul continuous_const).mul continuous_const)
    have hf_le : ∀ n : ℕ, f (1 / ((n : ℝ) + 1)) ≤ 0 := fun n => by
      dsimp only [f, I_e]
      linarith [hδ_decay (1 / ((n : ℝ) + 1)) (by positivity)]
    have htend : Tendsto (fun n : ℕ => f (1 / ((n : ℝ) + 1))) atTop (𝓝 (f 0)) :=
      hf_cont.continuousAt.tendsto.comp tendsto_one_div_add_atTop_nhds_zero_nat
    have hf0 : f 0 ≤ 0 := le_of_tendsto htend (Eventually.of_forall hf_le)
    have hXreg0 : ∀ s : ℝ, X_reg 0 s = X s := fun s => by
      dsimp only [X_reg]
      unfold X galerkinChiMinusOne vecNorm3C
      refine Finset.sum_congr rfl fun k _ => by simp [w]
    dsimp only [f] at hf0
    rw [hXreg0 t, hXreg0 0, zero_mul, zero_mul, sub_zero] at hf0
    have hmul := mul_le_mul_of_nonneg_left (show Real.exp (4 * Real.pi ^ 2 * γ * t) * X t ≤ X 0 by linarith)
      (Real.exp_pos (-4 * Real.pi ^ 2 * γ * t)).le
    calc
      X t = Real.exp (-4 * Real.pi ^ 2 * γ * t) * (Real.exp (4 * Real.pi ^ 2 * γ * t) * X t) := by
            rw [← mul_assoc, ← Real.exp_add]
            have h0_exp : -4 * Real.pi ^ 2 * γ * t + 4 * Real.pi ^ 2 * γ * t = 0 := by ring
            rw [h0_exp, Real.exp_zero, one_mul]
      _ ≤ Real.exp (-4 * Real.pi ^ 2 * γ * t) * X 0 := hmul
      _ = X 0 * Real.exp (-4 * Real.pi ^ 2 * γ * t) := by ring
  have hL1_chi1 : ∀ T ≥ 0, γ * ∫ t in (0 : ℝ)..T, X₁ t ≤ X 0 := by
    intro T hT
    have hbud := step34_lei_lin_chi_minus_one_integral_inequality K h0 ν hν u hsol hT
    have hint_g : IntervalIntegrable (fun t => γ * X₁ t) volume 0 T :=
      (continuous_const.mul hX1_cont).intervalIntegrable 0 T
    have hint_n : IntervalIntegrable (fun t => (ν - X t) * X₁ t) volume 0 T :=
      ((continuous_const.sub hX_cont).mul hX1_cont).intervalIntegrable 0 T
    have hmono := intervalIntegral.integral_mono_on (μ := volume) hT hint_g hint_n
      fun t ht => mul_le_mul_of_nonneg_right (by dsimp only [γ]; linarith [htrap t ht.1])
        (galerkinChiOne_nonneg34 K u t)
    rw [intervalIntegral.integral_const_mul] at hmono
    linarith [galerkinChiMinusOne_nonneg34 K u T]
  have hL2_wiener : ∀ T ≥ 0, ∫ t in (0 : ℝ)..T, (W t) ^ 2 ≤ (X 0) ^ 2 / γ := by
    intro T hT
    have hW_cont := continuous_wiener34 K ν u hsol
    have hint_w : IntervalIntegrable (fun t => (W t) ^ 2) volume 0 T :=
      (hW_cont.pow 2).intervalIntegrable 0 T
    have hint_x : IntervalIntegrable (fun t => X 0 * X₁ t) volume 0 T :=
      (continuous_const.mul hX1_cont).intervalIntegrable 0 T
    have hmono := intervalIntegral.integral_mono_on (μ := volume) hT hint_w hint_x
      fun t ht => by
        have h1 := (step34_wiener_sq_le_chi_minus_one_mul_chi_one K h0 u t).1
        have h2 := mul_le_mul_of_nonneg_right (htrap t ht.1) (galerkinChiOne_nonneg34 K u t)
        exact le_trans h1 h2
    rw [intervalIntegral.integral_const_mul (X 0) (f := X₁)] at hmono
    have hX1_le : ∫ t in (0 : ℝ)..T, X₁ t ≤ X 0 / γ :=
      (le_div_iff₀ hγ_pos).mpr (by rw [mul_comm]; exact hL1_chi1 T hT)
    have hm := mul_le_mul_of_nonneg_left hX1_le (galerkinChiMinusOne_nonneg34 K u 0)
    have heq : X 0 * (X 0 / γ) = (X 0) ^ 2 / γ := by ring
    linarith
  have hreg : ∀ T ≥ 0,
      (Ω T ≤ Ω 0 * Real.exp B_L2) ∧
      (Ω T + ν * ∫ t in (0 : ℝ)..T, P t ≤ Ω 0 * (1 + B_L2 * Real.exp B_L2)) := by
    intro T hT
    have hW_cont := continuous_wiener34 K ν u hsol
    have hM_bound : ∀ t ∈ Set.Icc (0 : ℝ) T, ∀ x : Torus3,
        normSq3R (physVelR K (u t) x) ≤ (W t) ^ 2 := by
      intro t _ x
      have hsqrt := (step33_unconditional_large_data_global_L1_wiener_Linf_velocity K h0 ν hν u hsol).1 t x
      have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) hsqrt 2
      rwa [Real.sq_sqrt (step27_normSq3R_nonneg _)] at hsq
    obtain ⟨h1, h2⟩ := step32_phys_prodi_serrin_L2_Linf_regularity K ν hν u hsol hT W
      hW_cont.continuousOn hM_bound
    have hB_ge : (1 / ν) * ∫ s in (0 : ℝ)..T, (W s) ^ 2 ≤ B_L2 := by
      have hm := mul_le_mul_of_nonneg_left (hL2_wiener T hT) (by positivity : (0 : ℝ) ≤ 1 / ν)
      have heq : (1 / ν) * ((X 0) ^ 2 / γ) = B_L2 := by
        dsimp only [B_L2]; rw [div_mul_div_comm, one_mul]
      linarith
    have hB_nn : 0 ≤ (1 / ν) * ∫ s in (0 : ℝ)..T, (W s) ^ 2 :=
      mul_nonneg (by positivity) (intervalIntegral.integral_nonneg hT fun s _ => sq_nonneg _)
    have hexp_le : Real.exp ((1 / ν) * ∫ s in (0 : ℝ)..T, (W s) ^ 2) ≤ Real.exp B_L2 :=
      Real.exp_le_exp.mpr hB_ge
    have hp1 := le_trans (h1 T ⟨hT, le_rfl⟩)
      (mul_le_mul_of_nonneg_left hexp_le (galerkinEnstrophy_nonneg34 K u 0))
    have hprod_le :
        ((1 / ν) * ∫ s in (0 : ℝ)..T, (W s) ^ 2) * Real.exp ((1 / ν) * ∫ s in (0 : ℝ)..T, (W s) ^ 2) ≤
          B_L2 * Real.exp B_L2 :=
      mul_le_mul hB_ge hexp_le (Real.exp_pos _).le (by dsimp only [B_L2]; positivity)
    have hp2 := le_trans h2
      (mul_le_mul_of_nonneg_left (add_le_add le_rfl hprod_le) (galerkinEnstrophy_nonneg34 K u 0))
    exact ⟨hp1, hp2⟩
  exact ⟨hγ_pos, htrap, hdecay, hL1_chi1, hL2_wiener, fun T hT => (hreg T hT).1, fun T hT => (hreg T hT).2⟩

/-- **Explicit Nonlinearly-Interacting Supercritical Witness Inside the Lei–Lin Basin**:
for ANY `ν > 0` and ANY barrier `B : ℝ`, constructs a real, divergence-free, non-collinear
(nonvanishing advection) 2-pair field `(K₀, u₀)` with `‖u₀‖_{χ⁻¹} = ν/2 < ν` that
simultaneously breaks ALL FOUR Step 30–33 thresholds (`E(0), Ω(0), E(0)Ω(0), E(0)Ω(0)² > B`),
while remaining globally regular for all `T ≥ 0` on EVERY cutoff `K ⊇ K₀` (`0 ∉ K`). -/
theorem step34_supercritical_barrier_break_witness_in_lei_lin_basin
    (ν : ℝ) (hν : 0 < ν) (B : ℝ) :
    ∃ (K₀ : Finset (Fin 3 → ℤ)) (u₀ : (Fin 3 → ℤ) → Fin 3 → ℂ),
      IsSymmetricCutoff K₀ ∧ (0 : Fin 3 → ℤ) ∉ K₀ ∧
      IsRealFourierField K₀ u₀ ∧ IsDivFreeOn K₀ u₀ ∧
      (∃ m : Fin 3 → ℤ, ∃ r : Fin 3, galerkinAdvection K₀ u₀ u₀ m r ≠ 0) ∧
      galerkinChiMinusOne K₀ (fun _ => u₀) 0 = ν / 2 ∧
      galerkinChiMinusOne K₀ (fun _ => u₀) 0 < ν ∧
      B < galerkinEnergy K₀ (fun _ => u₀) 0 ∧
      B < galerkinEnstrophy K₀ (fun _ => u₀) 0 ∧
      B < galerkinEnergy K₀ (fun _ => u₀) 0 * galerkinEnstrophy K₀ (fun _ => u₀) 0 ∧
      B < galerkinEnergy K₀ (fun _ => u₀) 0 * (galerkinEnstrophy K₀ (fun _ => u₀) 0) ^ 2 ∧
      (∀ (K : Finset (Fin 3 → ℤ)), K₀ ⊆ K → (0 : Fin 3 → ℤ) ∉ K →
        (∀ k ∈ K, k ∉ K₀ → ∀ r : Fin 3, u₀ k r = 0) →
        ∀ (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ), IsGalerkinNSSolution K ν u → u 0 = u₀ →
        ∀ T ≥ 0,
          galerkinEnstrophy K u T ≤ galerkinEnstrophy K u 0 * Real.exp (1 / 2) ∧
          galerkinEnstrophy K u T + ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t ≤
            galerkinEnstrophy K u 0 * (1 + (1 / 2) * Real.exp (1 / 2))) := by
  let Bpos : ℝ := max B 1
  have hBpos_ge1 : 1 ≤ Bpos := le_max_right B 1
  have hB_le : B ≤ Bpos := le_max_left B 1
  let target : ℝ := max 1 (8 * Bpos / (Real.pi ^ 2 * ν ^ 2))
  obtain ⟨N, hN_gt⟩ := exists_nat_gt target
  have hN_ge1 : (1 : ℝ) ≤ (N : ℝ) := by
    have ht : (1 : ℝ) ≤ target := le_max_left _ _
    linarith
  have hN_pos : (0 : ℝ) < (N : ℝ) := by linarith
  have hN_int_pos : (N : ℤ) ≠ 0 := by
    intro hz
    have : (N : ℝ) = 0 := by exact_mod_cast hz
    linarith
  have hN_nat_pos : N ≠ 0 := by exact_mod_cast hN_int_pos
  let k₁ : Fin 3 → ℤ := fun i => if i = 0 then (N : ℤ) else 0
  let k₂ : Fin 3 → ℤ := fun i => if i = 1 then (N : ℤ) else 0
  let K₀ : Finset (Fin 3 → ℤ) := {k₁, -k₁, k₂, -k₂}
  let A : ℝ := Real.pi * ν * (N : ℝ) / 4
  have hA_pos : 0 < A := by dsimp only [A]; positivity
  let u₀ : (Fin 3 → ℤ) → Fin 3 → ℂ := fun k r =>
    if k = k₁ ∨ k = -k₁ then (if r = 1 then (A : ℂ) else 0)
    else if k = k₂ ∨ k = -k₂ then (if r = 0 then (A : ℂ) else 0)
    else 0
  have hk₁_ne0 : k₁ ≠ 0 := by
    intro hz; have h := congr_fun hz 0; simp [k₁] at h; exact hN_nat_pos h
  have hk₂_ne0 : k₂ ≠ 0 := by
    intro hz; have h := congr_fun hz 1; simp [k₂] at h; exact hN_nat_pos h
  have hk_neg_ne₁ : k₁ ≠ -k₁ := by
    intro hz; have h := congr_fun hz 0; simp [k₁] at h; exact hN_nat_pos (by omega)
  have hk_neg_ne₂ : k₂ ≠ -k₂ := by
    intro hz; have h := congr_fun hz 1; simp [k₂] at h; exact hN_nat_pos (by omega)
  have hk₁_ne_k₂ : k₁ ≠ k₂ := by
    intro hz; have h := congr_fun hz 0; simp [k₁, k₂] at h; exact hN_nat_pos h
  have hk₁_ne_negk₂ : k₁ ≠ -k₂ := by
    intro hz; have h := congr_fun hz 0; simp [k₁, k₂] at h; exact hN_nat_pos h
  have hnegk₁_ne_k₂ : -k₁ ≠ k₂ := by
    intro hz; have h := congr_fun hz 0; simp [k₁, k₂] at h; exact hN_nat_pos h
  have hnegk₁_ne_negk₂ : -k₁ ≠ -k₂ := by
    intro hz; have h := congr_fun hz 0; simp [k₁, k₂] at h; exact hN_nat_pos h
  have hsymK₀ : IsSymmetricCutoff K₀ := by
    intro k hk
    simp only [K₀, Finset.mem_insert, Finset.mem_singleton] at hk ⊢
    rcases hk with rfl | rfl | rfl | rfl <;> simp
  have h0K₀ : (0 : Fin 3 → ℤ) ∉ K₀ := by
    simp only [K₀, Finset.mem_insert, Finset.mem_singleton]
    rintro (h | h | h | h)
    · exact hk₁_ne0 h.symm
    · exact hk₁_ne0 (neg_eq_zero.mp h.symm)
    · exact hk₂_ne0 h.symm
    · exact hk₂_ne0 (neg_eq_zero.mp h.symm)
  have hu₀_k1 : ∀ r, u₀ k₁ r = if r = 1 then (A : ℂ) else 0 := fun r => by simp [u₀]
  have hu₀_nk1 : ∀ r, u₀ (-k₁) r = if r = 1 then (A : ℂ) else 0 := fun r => by simp [u₀]
  have hu₀_k2 : ∀ r, u₀ k₂ r = if r = 0 then (A : ℂ) else 0 := fun r => by
    simp [u₀, hk₁_ne_k₂.symm, hnegk₁_ne_k₂.symm]
  have hu₀_nk2 : ∀ r, u₀ (-k₂) r = if r = 0 then (A : ℂ) else 0 := fun r => by
    simp [u₀, hk₁_ne_negk₂.symm, hnegk₁_ne_negk₂.symm]
  have hreal₀ : IsRealFourierField K₀ u₀ := by
    intro k hk r
    simp only [K₀, Finset.mem_insert, Finset.mem_singleton] at hk
    rcases hk with rfl | rfl | rfl | rfl <;>
      simp [hu₀_k1, hu₀_nk1, hu₀_k2, hu₀_nk2] <;>
      split_ifs <;> simp
  have hdiv₀ : IsDivFreeOn K₀ u₀ := by
    intro k hk
    simp only [K₀, Finset.mem_insert, Finset.mem_singleton] at hk
    rcases hk with rfl | rfl | rfl | rfl
    · rw [Fin.sum_univ_three]; simp [hu₀_k1, k₁]
    · rw [Fin.sum_univ_three]; simp [hu₀_nk1, k₁]
    · rw [Fin.sum_univ_three]; simp [hu₀_k2, k₂]
    · rw [Fin.sum_univ_three]; simp [hu₀_nk2, k₂]
  have hadv_nz : ∃ m : Fin 3 → ℤ, ∃ r : Fin 3, galerkinAdvection K₀ u₀ u₀ m r ≠ 0 := by
    refine ⟨k₁ + k₂, 0, ?_⟩
    unfold galerkinAdvection
    have hsum_eq :
        (∑ p ∈ K₀, ∑ q ∈ K₀,
            if p + q = k₁ + k₂ then (∑ j : Fin 3, u₀ p j * ((q j : ℤ) : ℂ)) * u₀ q 0 else 0) =
          (A : ℂ) * (N : ℂ) * (A : ℂ) := by
      have hsub1 : ∀ q ∈ K₀,
          (if k₁ + q = k₁ + k₂ then (∑ j : Fin 3, u₀ k₁ j * ((q j : ℤ) : ℂ)) * u₀ q 0 else 0) =
            if q = k₂ then (A : ℂ) * (N : ℂ) * (A : ℂ) else 0 := by
        intro q _
        by_cases hq : q = k₂
        · subst hq
          rw [Fin.sum_univ_three]; simp [hu₀_k1, hu₀_k2, k₂]
        · have hne : k₁ + q ≠ k₁ + k₂ := fun h => hq (add_left_cancel h)
          simp [hq, hne]
      have hsub_zero : ∀ p ∈ K₀, p ≠ k₁ →
          (∑ q ∈ K₀, if p + q = k₁ + k₂ then
              (∑ j : Fin 3, u₀ p j * ((q j : ℤ) : ℂ)) * u₀ q 0 else 0) = 0 := by
        intro p hp hp1
        refine Finset.sum_eq_zero fun q hq => ?_
        by_cases hpq : p + q = k₁ + k₂
        · simp only [hpq, ↓reduceIte]
          simp only [K₀, Finset.mem_insert, Finset.mem_singleton] at hp hq
          rcases hp with rfl | rfl | rfl | rfl
          · exact absurd rfl hp1
          · rcases hq with rfl | rfl | rfl | rfl
            · have h0' := congr_fun hpq 0; simp [k₁, k₂] at h0'; omega
            · have h0' := congr_fun hpq 0; simp [k₁, k₂] at h0'; omega
            · have h0' := congr_fun hpq 0; simp [k₁, k₂] at h0'; omega
            · have h0' := congr_fun hpq 0; simp [k₁, k₂] at h0'; omega
          · rcases hq with rfl | rfl | rfl | rfl
            · simp [hu₀_k1]
            · have h0' := congr_fun hpq 0; simp [k₁, k₂] at h0'; omega
            · have h0' := congr_fun hpq 0; simp [k₁, k₂] at h0'; omega
            · have h0' := congr_fun hpq 0; simp [k₁, k₂] at h0'; omega
          · rcases hq with rfl | rfl | rfl | rfl
            · have h1' := congr_fun hpq 1; simp [k₁, k₂] at h1'; omega
            · have h0' := congr_fun hpq 0; simp [k₁, k₂] at h0'; omega
            · have h1' := congr_fun hpq 1; simp [k₁, k₂] at h1'; omega
            · have h1' := congr_fun hpq 1; simp [k₁, k₂] at h1'; omega
        · simp [hpq]
      rw [Finset.sum_eq_single k₁ (fun p hp hp1 => hsub_zero p hp hp1) (fun h => absurd (by simp [K₀]) h)]
      rw [Finset.sum_congr rfl hsub1]
      simp [K₀]
    rw [hsum_eq]
    refine mul_ne_zero (mul_ne_zero (Complex.ofReal_ne_zero.mpr (by positivity)) Complex.I_ne_zero) ?_
    exact mul_ne_zero (mul_ne_zero (Complex.ofReal_ne_zero.mpr hA_pos.ne')
      (Int.cast_ne_zero.mpr hN_int_pos)) (Complex.ofReal_ne_zero.mpr hA_pos.ne')
  have hnorm_k : ∀ k ∈ ({k₁, -k₁, k₂, -k₂} : Finset (Fin 3 → ℤ)),
      normSq3R (kVec k) = (N : ℝ) ^ 2 ∧ Real.sqrt (normSq3R (kVec k)) = (N : ℝ) := by
    intro k hk
    have hns : normSq3R (kVec k) = (N : ℝ) ^ 2 := by
      simp only [Finset.mem_insert, Finset.mem_singleton] at hk
      rcases hk with rfl | rfl | rfl | rfl <;>
        · unfold normSq3R dot3R kVec; simp [k₁, k₂, sq]
    exact ⟨hns, by rw [hns, Real.sqrt_sq hN_pos.le]⟩
  have hvec_u0 : ∀ k ∈ K₀, vecNorm3C (u₀ k) = A := by
    intro k hk
    unfold vecNorm3C
    have hsum : ∑ r : Fin 3, ‖u₀ k r‖ ^ 2 = A ^ 2 := by
      simp only [K₀, Finset.mem_insert, Finset.mem_singleton] at hk
      rcases hk with rfl | rfl | rfl | rfl
      · rw [Fin.sum_univ_three]; simp [hu₀_k1, Real.norm_of_nonneg hA_pos.le]
      · rw [Fin.sum_univ_three]; simp [hu₀_nk1, Real.norm_of_nonneg hA_pos.le]
      · rw [Fin.sum_univ_three]; simp [hu₀_k2, Real.norm_of_nonneg hA_pos.le]
      · rw [Fin.sum_univ_three]; simp [hu₀_nk2, Real.norm_of_nonneg hA_pos.le]
    rw [hsum, Real.sqrt_sq hA_pos.le]
  have hcardK₀ : K₀.card = 4 := by
    have hm1 : k₁ ∉ ({-k₁, k₂, -k₂} : Finset (Fin 3 → ℤ)) := by
      simp [hk_neg_ne₁, hk₁_ne_k₂, hk₁_ne_negk₂]
    have hm2 : -k₁ ∉ ({k₂, -k₂} : Finset (Fin 3 → ℤ)) := by
      simp [hnegk₁_ne_k₂, hnegk₁_ne_negk₂]
    have hm3 : k₂ ∉ ({-k₂} : Finset (Fin 3 → ℤ)) := by
      simp [hk_neg_ne₂]
    dsimp only [K₀]
    rw [Finset.card_insert_of_notMem hm1, Finset.card_insert_of_notMem hm2,
      Finset.card_insert_of_notMem hm3, Finset.card_singleton]
  have hchi0 : galerkinChiMinusOne K₀ (fun _ => u₀) 0 = ν / 2 := by
    unfold galerkinChiMinusOne
    have hterm : ∀ k ∈ K₀, vecNorm3C (u₀ k) / (2 * Real.pi * Real.sqrt (normSq3R (kVec k))) = ν / 8 := by
      intro k hk
      rw [hvec_u0 k hk, (hnorm_k k hk).2]
      dsimp only [A]
      field_simp [Real.pi_ne_zero, hN_pos.ne']
      ring
    rw [Finset.sum_congr rfl hterm, Finset.sum_const, hcardK₀, nsmul_eq_mul]
    ring
  have hE0 : galerkinEnergy K₀ (fun _ => u₀) 0 = 2 * A ^ 2 := by
    unfold galerkinEnergy
    have hterm : ∀ k ∈ K₀, ∑ r : Fin 3, ‖u₀ k r‖ ^ 2 = A ^ 2 := by
      intro k hk
      have hv := hvec_u0 k hk
      unfold vecNorm3C at hv
      have hsq := congrArg (· ^ 2) hv
      rwa [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hsq
    rw [Finset.sum_congr rfl hterm, Finset.sum_const, hcardK₀, nsmul_eq_mul]
    ring
  have hΩ0 : galerkinEnstrophy K₀ (fun _ => u₀) 0 = 16 * Real.pi ^ 2 * (N : ℝ) ^ 2 * A ^ 2 := by
    unfold galerkinEnstrophy
    have hterm : ∀ k ∈ K₀, ∑ r : Fin 3, ‖fourierVort3 k (u₀ k) r‖ ^ 2 =
        4 * Real.pi ^ 2 * (N : ℝ) ^ 2 * A ^ 2 := by
      intro k hk
      have h0_k := (step28_mode_enstrophy_eq_two_strain_eq_grad k (u₀ k) (hdiv₀ k hk)).1
      have hvisc :
          ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierGrad3 k (u₀ k) i j‖ ^ 2 =
            4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u₀ k r‖ ^ 2 := by
        simp only [Complex.sq_norm, Complex.normSq_apply, fourierGrad3, Fin.sum_univ_three,
          normSq3R, dot3R, kVec, Complex.mul_re, Complex.mul_im, Complex.ofReal_re,
          Complex.ofReal_im, Complex.intCast_re, Complex.intCast_im, Complex.I_re, Complex.I_im,
          zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
        ring
      have hsum : ∑ r : Fin 3, ‖u₀ k r‖ ^ 2 = A ^ 2 := by
        have hv := hvec_u0 k hk
        unfold vecNorm3C at hv
        have hsq := congrArg (· ^ 2) hv
        rwa [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hsq
      rw [← h0_k, hvisc, (hnorm_k k hk).1, hsum]
    rw [Finset.sum_congr rfl hterm, Finset.sum_const, hcardK₀, nsmul_eq_mul]
    ring
  have hE_gt_Bpos : Bpos < galerkinEnergy K₀ (fun _ => u₀) 0 := by
    have hE0_val : galerkinEnergy K₀ (fun _ => u₀) 0 = (Real.pi ^ 2 * ν ^ 2 / 8) * (N : ℝ) ^ 2 := by
      rw [hE0]; dsimp only [A]; ring
    have hN_ge_prod : 8 * Bpos / (Real.pi ^ 2 * ν ^ 2) < (N : ℝ) :=
      lt_of_le_of_lt (le_max_right _ _) hN_gt
    have hN_sq : (N : ℝ) ≤ (N : ℝ) ^ 2 := by nlinarith
    rw [hE0_val]
    have hm := mul_lt_mul_of_pos_left (lt_of_lt_of_le hN_ge_prod hN_sq)
      (by positivity : (0 : ℝ) < Real.pi ^ 2 * ν ^ 2 / 8)
    have heq : (Real.pi ^ 2 * ν ^ 2 / 8) * (8 * Bpos / (Real.pi ^ 2 * ν ^ 2)) = Bpos := by
      field_simp [Real.pi_ne_zero, hν.ne']
    linarith
  have hE0_gt : B < galerkinEnergy K₀ (fun _ => u₀) 0 := by linarith
  have hΩ_ge_E : galerkinEnergy K₀ (fun _ => u₀) 0 ≤ galerkinEnstrophy K₀ (fun _ => u₀) 0 := by
    rw [hE0, hΩ0]
    have hpi2 : (9 : ℝ) ≤ Real.pi ^ 2 := by nlinarith [Real.pi_gt_three]
    have hN2 : (1 : ℝ) ≤ (N : ℝ) ^ 2 := by nlinarith
    have hfac : (2 : ℝ) ≤ 16 * Real.pi ^ 2 * (N : ℝ) ^ 2 := by nlinarith
    exact mul_le_mul_of_nonneg_right hfac (sq_nonneg A)
  have hΩ0_gt : B < galerkinEnstrophy K₀ (fun _ => u₀) 0 := by linarith
  have hΩ_ge_1 : 1 ≤ galerkinEnstrophy K₀ (fun _ => u₀) 0 := by linarith
  have hEO_gt : B < galerkinEnergy K₀ (fun _ => u₀) 0 * galerkinEnstrophy K₀ (fun _ => u₀) 0 := by
    have hprod : Bpos * 1 < galerkinEnergy K₀ (fun _ => u₀) 0 * galerkinEnstrophy K₀ (fun _ => u₀) 0 :=
      by nlinarith
    linarith
  have hEO2_gt : B < galerkinEnergy K₀ (fun _ => u₀) 0 * (galerkinEnstrophy K₀ (fun _ => u₀) 0) ^ 2 := by
    have hΩ2_ge : galerkinEnstrophy K₀ (fun _ => u₀) 0 ≤ (galerkinEnstrophy K₀ (fun _ => u₀) 0) ^ 2 := by
      nlinarith
    have hE_nn : 0 ≤ galerkinEnergy K₀ (fun _ => u₀) 0 := by rw [hE0]; positivity
    nlinarith [mul_le_mul_of_nonneg_left hΩ2_ge hE_nn]
  refine ⟨K₀, u₀, hsymK₀, h0K₀, hreal₀, hdiv₀, hadv_nz, hchi0,
    by rw [hchi0]; linarith, hE0_gt, hΩ0_gt, hEO_gt, hEO2_gt, ?_⟩
  intro K hsub h0K hzero u hsol hu0 T hT
  have hchi_K : galerkinChiMinusOne K u 0 = ν / 2 := by
    rw [← hchi0]
    unfold galerkinChiMinusOne
    rw [← Finset.sum_subset hsub]
    · refine Finset.sum_congr rfl fun k _ => ?_
      rw [hu0]
    · intro k hk hnk
      have huz : vecNorm3C (u 0 k) = 0 := by
        unfold vecNorm3C
        have hsum : ∑ r : Fin 3, ‖u 0 k r‖ ^ 2 = 0 := by
          refine Finset.sum_eq_zero fun r _ => ?_
          rw [hu0, hzero k hk hnk r, norm_zero, zero_pow two_ne_zero]
        rw [hsum, Real.sqrt_zero]
      rw [huz, zero_div]
  have hsmall_K : galerkinChiMinusOne K u 0 < ν := by rw [hchi_K]; linarith
  have hcrit := step34_lei_lin_critical_global_trapping_decay_and_H1_L2H2 K h0K ν hν u hsol hsmall_K
  have hγ_eq : ν - galerkinChiMinusOne K u 0 = ν / 2 := by rw [hchi_K]; ring
  have hB_eq : (galerkinChiMinusOne K u 0) ^ 2 / (ν * (ν - galerkinChiMinusOne K u 0)) = 1 / 2 := by
    rw [hγ_eq, hchi_K]
    field_simp [hν.ne']
  have hp1 := hcrit.2.2.2.2.2.1 T hT
  have hp2 := hcrit.2.2.2.2.2.2 T hT
  rw [hB_eq] at hp1 hp2
  exact ⟨hp1, hp2⟩

/-! ### Part II: Continuum Physical-Space Pressure Poisson & Calderón–Zygmund Isometry (Theorems 6–10) -/

/-- **Quadratic Pressure Source `Q` Zero-Mean, Reality, & Physical-Space Zero Integral**:
`quadCutoff K` is symmetric, `Q_0 = 0`, all pressure/gradient/Hessian trigonometric polynomials are
real-valued on `Torus3`, and their normalized Haar integrals vanish. -/
theorem step34_fourier_pressure_source_zero_mean_and_real
    (K : Finset (Fin 3 → ℤ)) (hK : IsSymmetricCutoff K)
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : IsRealFourierField K u)
    (hdiv : IsDivFreeOn K u) :
    IsSymmetricCutoff (quadCutoff K) ∧
      fourierPressureSource K u 0 = 0 ∧
      (∀ x : Torus3,
        (trigPoly (quadCutoff K) (fourierPressureSource K u) x).im = 0 ∧
        (trigPoly (quadCutoff K) (fourierPressureMode K u) x).im = 0 ∧
        (∀ i : Fin 3, (trigPoly (quadCutoff K) (fun m => fourierPressureGradMode K u m i) x).im = 0) ∧
        (∀ i j : Fin 3, (trigPoly (quadCutoff K) (fun m => fourierPressureHessMode K u m i j) x).im = 0)) ∧
      (∫ x : Torus3, physPressureR K u x ∂torus3Haar = 0) ∧
      (∀ i : Fin 3, ∫ x : Torus3, physPressureGradR K u x i ∂torus3Haar = 0) ∧
      (∀ i j : Fin 3, ∫ x : Torus3, physPressureHessR K u x i j ∂torus3Haar = 0) := by
  have hsymQ : IsSymmetricCutoff (quadCutoff K) := by
    intro m hm
    rcases Finset.mem_biUnion.mp hm with ⟨p, hp, hqm⟩
    rcases Finset.mem_image.mp hqm with ⟨q, hq, rfl⟩
    refine Finset.mem_biUnion.mpr ⟨-p, hK p hp, Finset.mem_image.mpr ⟨-q, hK q hq, ?_⟩⟩
    ext r; simp; ring
  have hQ0 : fourierPressureSource K u 0 = 0 := by
    unfold fourierPressureSource
    refine Finset.sum_eq_zero fun p hp => Finset.sum_eq_zero fun q hq => ?_
    by_cases hpq : p + q = 0
    · simp only [hpq, ↓reduceIte]
      have hqp : q = -p := eq_neg_of_add_eq_zero_right hpq
      have hdiv_p : ∑ i : Fin 3, ((p i : ℤ) : ℂ) * u p i = 0 := hdiv p hp
      have hfac :
          ∑ i : Fin 3, ∑ j : Fin 3, fourierGrad3 p (u p) i j * fourierGrad3 q (u q) j i =
            4 * ((Real.pi : ℂ) ^ 2) * (∑ j : Fin 3, ((p j : ℤ) : ℂ) * u (-p) j) *
              (∑ i : Fin 3, ((p i : ℤ) : ℂ) * u p i) := by
        rw [hqp]
        unfold fourierGrad3
        simp only [Fin.sum_univ_three, Pi.neg_apply, Int.cast_neg]
        push_cast
        ring_nf
        rw [Complex.I_sq]
        ring
      rw [hfac, hdiv_p, mul_zero]
    · simp [hpq]
  have hstar_grad : ∀ p ∈ K, ∀ i j : Fin 3,
      star (fourierGrad3 p (u p) i j) = fourierGrad3 (-p) (u (-p)) i j := by
    intro p hp i j
    unfold fourierGrad3
    rw [star_mul', star_mul', star_mul', star_intCast, Complex.star_def, Complex.conj_ofReal,
      Complex.conj_I, ← Complex.star_def, hreal p hp i]
    simp only [Pi.neg_apply, Int.cast_neg]
    ring
  have hreal_Q : ∀ m ∈ quadCutoff K,
      star (fourierPressureSource K u m) = fourierPressureSource K u (-m) := by
    intro m _
    unfold fourierPressureSource
    rw [star_sum]
    refine Finset.sum_bij (fun p _ => -p) (fun p hp => hK p hp)
      (fun _ _ _ _ h => neg_inj.mp h) (fun p' hp' => ⟨-p', hK p' hp', neg_neg p'⟩) ?_
    intro p hp
    rw [star_sum]
    refine Finset.sum_bij (fun q _ => -q) (fun q hq => hK q hq)
      (fun _ _ _ _ h => neg_inj.mp h) (fun q' hq' => ⟨-q', hK q' hq', neg_neg q'⟩) ?_
    intro q hq
    have heqv : (p + q = m) ↔ (-p + -q = -m) := by
      constructor
      · intro h; rw [← neg_add, h]
      · intro h; rw [← neg_add] at h; exact neg_inj.mp h
    by_cases hpq : p + q = m
    · have hpq' : -p + -q = -m := heqv.mp hpq
      simp only [hpq, hpq', ↓reduceIte, star_sum, star_mul']
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      rw [hstar_grad p hp i j, hstar_grad q hq j i]
    · have hpq' : ¬(-p + -q = -m) := fun h => hpq (heqv.mpr h)
      simp [hpq, hpq']
  have hreal_p : ∀ m ∈ quadCutoff K,
      star (fourierPressureMode K u m) = fourierPressureMode K u (-m) := by
    intro m hm
    unfold fourierPressureMode
    by_cases hm0 : m = 0
    · subst hm0; simp
    · have hm0' : -m ≠ 0 := neg_ne_zero.mpr hm0
      have hnorm : normSq3R (kVec (-m)) = normSq3R (kVec m) := by
        unfold normSq3R dot3R kVec; simp [Fin.sum_univ_three]
      simp only [hm0, hm0', ↓reduceIte, hnorm]
      rw [star_div₀, hreal_Q m hm, Complex.star_def, Complex.conj_ofReal]
  have hreal_gp : ∀ (i : Fin 3), ∀ m ∈ quadCutoff K,
      star (fourierPressureGradMode K u m i) = fourierPressureGradMode K u (-m) i := by
    intro i m hm
    unfold fourierPressureGradMode
    rw [star_mul', star_mul', star_mul', star_intCast, Complex.star_def, Complex.conj_ofReal,
      Complex.conj_I, ← Complex.star_def, hreal_p m hm]
    simp only [Pi.neg_apply, Int.cast_neg]
    ring
  have hreal_H : ∀ (i j : Fin 3), ∀ m ∈ quadCutoff K,
      star (fourierPressureHessMode K u m i j) = fourierPressureHessMode K u (-m) i j := by
    intro i j m hm
    unfold fourierPressureHessMode
    by_cases hm0 : m = 0
    · subst hm0; simp
    · have hm0' : -m ≠ 0 := neg_ne_zero.mpr hm0
      have hsym_mat : kVec (-m) i * kVec (-m) j / normSq3R (kVec (-m)) =
          kVec m i * kVec m j / normSq3R (kVec m) := by
        unfold normSq3R dot3R kVec; simp [Fin.sum_univ_three]
      simp only [hm0, hm0', ↓reduceIte, hsym_mat]
      rw [star_mul', star_neg, Complex.star_def, Complex.conj_ofReal, ← Complex.star_def, hreal_Q m hm]
  have him : ∀ x : Torus3,
      (trigPoly (quadCutoff K) (fourierPressureSource K u) x).im = 0 ∧
      (trigPoly (quadCutoff K) (fourierPressureMode K u) x).im = 0 ∧
      (∀ i : Fin 3, (trigPoly (quadCutoff K) (fun m => fourierPressureGradMode K u m i) x).im = 0) ∧
      (∀ i j : Fin 3, (trigPoly (quadCutoff K) (fun m => fourierPressureHessMode K u m i j) x).im = 0) :=
    fun x =>
      ⟨trigPoly_im_eq_zero34 (quadCutoff K) hsymQ _ hreal_Q x,
       trigPoly_im_eq_zero34 (quadCutoff K) hsymQ _ hreal_p x,
       fun i => trigPoly_im_eq_zero34 (quadCutoff K) hsymQ _ (hreal_gp i) x,
       fun i j => trigPoly_im_eq_zero34 (quadCutoff K) hsymQ _ (hreal_H i j) x⟩
  have hint_zero : ∀ (c : (Fin 3 → ℤ) → ℂ), c 0 = 0 →
      (∀ x : Torus3, (trigPoly (quadCutoff K) c x).im = 0) →
      ∫ x : Torus3, (trigPoly (quadCutoff K) c x).re ∂torus3Haar = 0 := by
    intro c hc0 hc_im
    have hofReal : (fun x : Torus3 => ((trigPoly (quadCutoff K) c x).re : ℂ)) =
        trigPoly (quadCutoff K) c := by
      funext x
      apply Complex.ext <;> simp [hc_im x]
    have hintC : ∫ x : Torus3, trigPoly (quadCutoff K) c x ∂torus3Haar = 0 := by
      unfold trigPoly
      have hint_m : ∀ m ∈ quadCutoff K,
          MeasureTheory.Integrable (fun x : Torus3 => c m * fourierChar3 m x) torus3Haar := fun m _ =>
        (continuous_const.mul (step27_fourierChar3_continuous m)).integrable_of_hasCompactSupport
          (HasCompactSupport.of_compactSpace _)
      rw [MeasureTheory.integral_finsetSum (quadCutoff K) hint_m]
      refine Finset.sum_eq_zero fun m _ => ?_
      rw [MeasureTheory.integral_const_mul, step27_integral_fourierChar3]
      by_cases hm0 : m = 0
      · subst hm0; simp [hc0]
      · simp [hm0]
    rw [← hofReal, integral_complex_ofReal] at hintC
    exact Complex.ofReal_eq_zero.mp hintC
  refine ⟨hsymQ, hQ0, him, ?_, ?_, ?_⟩
  · exact hint_zero (fourierPressureMode K u) (by simp [fourierPressureMode]) (fun x => (him x).2.1)
  · intro i
    exact hint_zero (fun m => fourierPressureGradMode K u m i)
      (by simp [fourierPressureGradMode, fourierPressureMode]) (fun x => (him x).2.2.1 i)
  · intro i j
    exact hint_zero (fun m => fourierPressureHessMode K u m i j)
      (by simp [fourierPressureHessMode]) (fun x => (him x).2.2.2 i j)

/-- **Continuum Physical-Space Pressure Poisson Equation & Helmholtz–Leray Decomposition**:
1. `-tr(Π(x)) = ‖S(x)‖_F² - ½|ω(x)|²` pointwise at every `x : Torus3`,
2. `Π(x)` is symmetric and `Π^{dev}(x)` is symmetric trace-free at every `x : Torus3`, and
3. `(u · ∇) u_hat(m) + (∇p)_hat(m) = P(m) ((u · ∇) u_hat(m))` identically in Fourier space. -/
theorem step34_phys_pressure_poisson_and_advection_helmholtz
    (K : Finset (Fin 3 → ℤ)) (hK : IsSymmetricCutoff K)
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : IsRealFourierField K u)
    (hdiv : IsDivFreeOn K u) :
    (∀ x : Torus3,
      -Matrix.trace (physPressureHessR K u x) =
        frobSq3R (physStrainMatR K u x) - (1 / 2 : ℝ) * normSq3R (physVortVecR K u x)) ∧
    (∀ x : Torus3,
      IsSym3R (physPressureHessR K u x) ∧ IsSymTraceFree3R (physPressureHessDevR K u x)) ∧
    (∀ m : Fin 3 → ℤ, ∀ r : Fin 3,
      galerkinAdvection K u u m r + fourierPressureGradMode K u m r =
        lerayProjMode m (galerkinAdvection K u u m) r) := by
  have hQinfo := step34_fourier_pressure_source_zero_mean_and_real K hK u hreal hdiv
  have hQ0 := hQinfo.2.1
  have him := hQinfo.2.2.1
  have hQ_eq_C : ∀ x : Torus3,
      ((frobSq3R (physStrainMatR K u x) - (1 / 2 : ℝ) * normSq3R (physVortVecR K u x) : ℝ) : ℂ) =
        trigPoly (quadCutoff K) (fourierPressureSource K u) x := by
    intro x
    have hpt_R :
        frobSq3R (physStrainMatR K u x) - (1 / 2 : ℝ) * normSq3R (physVortVecR K u x) =
          ∑ i : Fin 3, ∑ j : Fin 3, physGradMatR K u x i j * physGradMatR K u x j i := by
      obtain ⟨hS, hω0, hω1, hω2⟩ := step31_phys_strain_vort_from_grad K u x
      unfold frobSq3R normSq3R dot3R
      simp only [Fin.sum_univ_three]
      rw [hω0, hω1, hω2]
      simp only [hS]
      ring
    have hgradC : ∀ i j : Fin 3, ((physGradMatR K u x i j : ℝ) : ℂ) = physGradMatC K u x i j := by
      intro i j
      have him_g := (step31_real_field_phys_is_real K hK u hreal x).2.1 i j
      apply Complex.ext <;> simp [physGradMatR, him_g]
    rw [hpt_R]
    push_cast
    simp_rw [hgradC]
    unfold physGradMatC trigPoly fourierPressureSource
    simp only [Matrix.of_apply]
    have hswap :
        (∑ i : Fin 3, ∑ j : Fin 3,
            (∑ p ∈ K, fourierGrad3 p (u p) i j * fourierChar3 p x) *
              (∑ q ∈ K, fourierGrad3 q (u q) j i * fourierChar3 q x)) =
          ∑ p ∈ K, ∑ q ∈ K,
            (∑ i : Fin 3, ∑ j : Fin 3, fourierGrad3 p (u p) i j * fourierGrad3 q (u q) j i) *
              fourierChar3 (p + q) x := by
      have hinner : ∀ i j : Fin 3,
          (∑ p ∈ K, fourierGrad3 p (u p) i j * fourierChar3 p x) *
              (∑ q ∈ K, fourierGrad3 q (u q) j i * fourierChar3 q x) =
            ∑ p ∈ K, ∑ q ∈ K,
              (fourierGrad3 p (u p) i j * fourierGrad3 q (u q) j i) * fourierChar3 (p + q) x := by
        intro i j
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun q _ => ?_
        rw [step27_fourierChar3_add]
        ring
      simp_rw [hinner]
      rw [Finset.sum_comm]
      have h1 : ∀ j : Fin 3,
          (∑ i : Fin 3, ∑ p ∈ K, ∑ q ∈ K,
              (fourierGrad3 p (u p) i j * fourierGrad3 q (u q) j i) * fourierChar3 (p + q) x) =
            ∑ p ∈ K, ∑ q ∈ K, ∑ i : Fin 3,
              (fourierGrad3 p (u p) i j * fourierGrad3 q (u q) j i) * fourierChar3 (p + q) x := by
        intro j
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun p _ => Finset.sum_comm
      simp_rw [h1]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun q _ => ?_
      simp_rw [← Finset.sum_mul]
      refine congrArg (· * fourierChar3 (p + q) x) Finset.sum_comm
    rw [hswap]
    exact (quadCutoff_sum_eq34 K
      (fun p q => ∑ i : Fin 3, ∑ j : Fin 3, fourierGrad3 p (u p) i j * fourierGrad3 q (u q) j i)
      (fun m => fourierChar3 m x)).symm
  refine ⟨?_, ?_, ?_⟩
  · intro x
    have htr_C :
        ((-Matrix.trace (physPressureHessR K u x) : ℝ) : ℂ) =
          trigPoly (quadCutoff K) (fourierPressureSource K u) x := by
      have him_H : ∀ i j : Fin 3,
          ((physPressureHessR K u x i j : ℝ) : ℂ) =
            trigPoly (quadCutoff K) (fun m => fourierPressureHessMode K u m i j) x := by
        intro i j
        apply Complex.ext
        · simp [physPressureHessR]
        · simpa [physPressureHessR] using ((him x).2.2.2 i j).symm
      unfold Matrix.trace Matrix.diag
      push_cast
      simp_rw [him_H]
      unfold trigPoly
      rw [Fin.sum_univ_three, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun m _ => ?_
      by_cases hm0 : m = 0
      · subst hm0; simp [fourierPressureHessMode, hQ0]
      · have hnorm_ne : normSq3R (kVec m) ≠ 0 :=
          (lt_of_lt_of_le zero_lt_one (normSq3R_kVec_ge_one34 hm0)).ne'
        have hdiag_sum :
            kVec m 0 * kVec m 0 / normSq3R (kVec m) +
              kVec m 1 * kVec m 1 / normSq3R (kVec m) +
              kVec m 2 * kVec m 2 / normSq3R (kVec m) = 1 := by
          have hnorm : normSq3R (kVec m) =
              kVec m 0 * kVec m 0 + kVec m 1 * kVec m 1 + kVec m 2 * kVec m 2 := by
            unfold normSq3R dot3R; simp [Fin.sum_univ_three]
          rw [← add_div, ← add_div, ← hnorm, div_self hnorm_ne]
        simp only [fourierPressureHessMode, hm0, ↓reduceIte]
        have hfac :
            -( -(((kVec m 0 * kVec m 0 / normSq3R (kVec m) : ℝ) : ℂ)) *
                  fourierPressureSource K u m * fourierChar3 m x +
                -(((kVec m 1 * kVec m 1 / normSq3R (kVec m) : ℝ) : ℂ)) *
                  fourierPressureSource K u m * fourierChar3 m x +
                -(((kVec m 2 * kVec m 2 / normSq3R (kVec m) : ℝ) : ℂ)) *
                  fourierPressureSource K u m * fourierChar3 m x) =
              ((kVec m 0 * kVec m 0 / normSq3R (kVec m) +
                kVec m 1 * kVec m 1 / normSq3R (kVec m) +
                kVec m 2 * kVec m 2 / normSq3R (kVec m) : ℝ) : ℂ) *
                (fourierPressureSource K u m * fourierChar3 m x) := by
          push_cast; ring
        rw [hfac, hdiag_sum]
        simp
    have heqC := htr_C.trans (hQ_eq_C x).symm
    exact Complex.ofReal_injective heqC
  · intro x
    constructor
    · ext i j
      simp only [Matrix.transpose_apply, physPressureHessR, Matrix.of_apply]
      refine congrArg Complex.re (Finset.sum_congr rfl fun m _ => ?_)
      dsimp only [fourierPressureHessMode]
      split_ifs <;> simp [mul_comm (kVec m i) (kVec m j)]
    · constructor
      · ext i j
        simp only [Matrix.transpose_apply, physPressureHessDevR, Matrix.of_apply]
        by_cases hij : i = j
        · subst hij; simp
        · have hji : j ≠ i := fun h => hij h.symm
          simp only [hij, hji, ↓reduceIte, sub_zero]
          have hsym : physPressureHessR K u x i j = physPressureHessR K u x j i := by
            simp only [physPressureHessR, Matrix.of_apply]
            refine congrArg Complex.re (Finset.sum_congr rfl fun m _ => ?_)
            dsimp only [fourierPressureHessMode]
            split_ifs <;> simp [mul_comm (kVec m i) (kVec m j)]
          exact hsym.symm
      · unfold Matrix.trace Matrix.diag physPressureHessDevR
        simp only [Matrix.of_apply, Fin.sum_univ_three, ↓reduceIte]
        have htr : Matrix.trace (physPressureHessR K u x) =
            physPressureHessR K u x 0 0 + physPressureHessR K u x 1 1 + physPressureHessR K u x 2 2 := by
          unfold Matrix.trace Matrix.diag; simp [Fin.sum_univ_three]
        rw [htr]
        ring
  · intro m r
    by_cases hm0 : m = 0
    · subst hm0
      simp [lerayProjMode, fourierPressureGradMode]
    · have hdiv_adv :
          ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
              ∑ j : Fin 3, ((m j : ℤ) : ℂ) * galerkinAdvection K u u m j =
            fourierPressureSource K u m := by
        unfold galerkinAdvection fourierPressureSource
        have hpull :
            ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                ∑ j : Fin 3, ((m j : ℤ) : ℂ) *
                  (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                    ∑ p ∈ K, ∑ q ∈ K,
                      if p + q = m then (∑ l : Fin 3, u p l * ((q l : ℤ) : ℂ)) * u q j else 0) =
              ∑ p ∈ K, ∑ q ∈ K,
                if p + q = m then
                  ((2 * Real.pi : ℝ) : ℂ) * Complex.I * (((2 * Real.pi : ℝ) : ℂ) * Complex.I) *
                    (∑ l : Fin 3, u p l * ((q l : ℤ) : ℂ)) *
                    (∑ j : Fin 3, ((m j : ℤ) : ℂ) * u q j)
                else 0 := by
          simp_rw [Finset.mul_sum]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun p _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun q _ => ?_
          by_cases hpq : p + q = m
          · simp only [hpq, ↓reduceIte]
            refine Finset.sum_congr rfl fun j _ => ?_
            simp_rw [Finset.sum_mul, Finset.mul_sum]
            refine Finset.sum_congr rfl fun l _ => ?_
            ring
          · simp [hpq]
        rw [hpull]
        refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q hq => ?_
        by_cases hpq : p + q = m
        · simp only [hpq, ↓reduceIte]
          have hdot_q : ∑ j : Fin 3, ((m j : ℤ) : ℂ) * u q j =
              ∑ j : Fin 3, ((p j : ℤ) : ℂ) * u q j := by
            have hdivq : ∑ j : Fin 3, ((q j : ℤ) : ℂ) * u q j = 0 := hdiv q hq
            have hadd : (∑ j : Fin 3, ((p j : ℤ) : ℂ) * u q j) +
                  (∑ j : Fin 3, ((q j : ℤ) : ℂ) * u q j) =
                ∑ j : Fin 3, ((m j : ℤ) : ℂ) * u q j := by
              rw [← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl fun j _ => ?_
              have hj : p j + q j = m j := by simpa using congr_fun hpq j
              have hjC : ((p j : ℤ) : ℂ) + ((q j : ℤ) : ℂ) = ((m j : ℤ) : ℂ) := by exact_mod_cast hj
              rw [← add_mul, hjC]
            rw [← hadd, hdivq, add_zero]
          rw [hdot_q]
          unfold fourierGrad3
          simp only [Fin.sum_univ_three]
          ring
        · simp [hpq]
      have hnorm_ne : ((normSq3R (kVec m) : ℝ) : ℂ) ≠ 0 :=
        Complex.ofReal_ne_zero.mpr (lt_of_lt_of_le zero_lt_one (normSq3R_kVec_ge_one34 hm0)).ne'
      have hgp_eq :
          fourierPressureGradMode K u m r =
            -(((m r : ℤ) : ℂ) / ((normSq3R (kVec m) : ℝ) : ℂ)) *
              ∑ j : Fin 3, ((m j : ℤ) : ℂ) * galerkinAdvection K u u m j := by
        unfold fourierPressureGradMode fourierPressureMode
        simp only [hm0, ↓reduceIte]
        rw [← hdiv_adv]
        have h4pi2 : ((4 * Real.pi ^ 2 * normSq3R (kVec m) : ℝ) : ℂ) =
            (4 * ((Real.pi : ℂ) ^ 2)) * ((normSq3R (kVec m) : ℝ) : ℂ) := by
          push_cast; ring
        rw [h4pi2]
        field_simp [Real.pi_ne_zero, hnorm_ne]
        ring_nf
        rw [Complex.I_sq]
        push_cast
        ring
      simp only [lerayProjMode, hm0, ↓reduceIte, leraySymbol3R, Matrix.of_apply]
      rw [hgp_eq]
      have hleray_split :
          ∑ j : Fin 3, (((if r = j then (1 : ℝ) else 0) - kVec m r * kVec m j / normSq3R (kVec m) : ℝ) : ℂ) *
              galerkinAdvection K u u m j =
            galerkinAdvection K u u m r -
              (((m r : ℤ) : ℂ) / ((normSq3R (kVec m) : ℝ) : ℂ)) *
                ∑ j : Fin 3, ((m j : ℤ) : ℂ) * galerkinAdvection K u u m j := by
        have hterm : ∀ j : Fin 3,
            (((if r = j then (1 : ℝ) else 0) - kVec m r * kVec m j / normSq3R (kVec m) : ℝ) : ℂ) *
                galerkinAdvection K u u m j =
              (if r = j then galerkinAdvection K u u m j else 0) -
                (((m r : ℤ) : ℂ) / ((normSq3R (kVec m) : ℝ) : ℂ)) *
                  (((m j : ℤ) : ℂ) * galerkinAdvection K u u m j) := by
          intro j
          by_cases hrj : r = j <;>
            · simp only [hrj, ↓reduceIte, kVec]
              push_cast
              ring
        simp_rw [Finset.sum_congr rfl fun j _ => hterm j, Finset.sum_sub_distrib, ← Finset.mul_sum]
        have hdiag : (∑ j : Fin 3, if r = j then galerkinAdvection K u u m j else 0) =
            galerkinAdvection K u u m r := by simp
        rw [hdiag]
      rw [hleray_split]
      ring

/-- **Exact Continuum `L²(T³)` Calderón–Zygmund Pressure-Hessian Isometry & 2-to-1 Nonlocal Split**:
`∫_{T³} ‖Π‖_F² = ∫_{T³} (‖S‖_F² - ½|ω|²)²` and `∫_{T³} ‖Π^{dev}‖_F² = (2/3) ∫_{T³} (‖S‖_F² - ½|ω|²)²`. -/
theorem step34_phys_calderon_zygmund_pressure_hessian_isometry
    (K : Finset (Fin 3 → ℤ)) (hK : IsSymmetricCutoff K)
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : IsRealFourierField K u)
    (hdiv : IsDivFreeOn K u) :
    (∫ x : Torus3, frobSq3R (physPressureHessR K u x) ∂torus3Haar =
      ∑ m ∈ quadCutoff K, ‖fourierPressureSource K u m‖ ^ 2) ∧
    (∫ x : Torus3, frobSq3R (physPressureHessR K u x) ∂torus3Haar =
      ∫ x : Torus3,
        (frobSq3R (physStrainMatR K u x) - (1 / 2 : ℝ) * normSq3R (physVortVecR K u x)) ^ 2
        ∂torus3Haar) ∧
    (∫ x : Torus3, frobSq3R (physPressureHessDevR K u x) ∂torus3Haar =
      (2 / 3 : ℝ) * ∫ x : Torus3,
        (frobSq3R (physStrainMatR K u x) - (1 / 2 : ℝ) * normSq3R (physVortVecR K u x)) ^ 2
        ∂torus3Haar) ∧
    (∫ x : Torus3, frobSq3R (physPressureHessR K u x) ∂torus3Haar =
      ∫ x : Torus3, frobSq3R (physPressureHessDevR K u x) ∂torus3Haar +
        (1 / 3 : ℝ) * ∫ x : Torus3, (Matrix.trace (physPressureHessR K u x)) ^ 2 ∂torus3Haar) := by
  have hQinfo := step34_fourier_pressure_source_zero_mean_and_real K hK u hreal hdiv
  have hQ0 := hQinfo.2.1
  have him := hQinfo.2.2.1
  have hcont_H : ∀ i j : Fin 3, Continuous (fun x : Torus3 => physPressureHessR K u x i j) := fun i j =>
    Complex.continuous_re.comp (continuous_finsetSum (quadCutoff K) fun m _ =>
      continuous_const.mul (step27_fourierChar3_continuous m))
  have hint_H : ∀ i j : Fin 3,
      MeasureTheory.Integrable (fun x : Torus3 => (physPressureHessR K u x i j) ^ 2) torus3Haar := fun i j =>
    ((hcont_H i j).pow 2).integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
  have hint_Hi : ∀ i ∈ (Finset.univ : Finset (Fin 3)),
      MeasureTheory.Integrable (fun x : Torus3 => ∑ j : Fin 3, (physPressureHessR K u x i j) ^ 2)
        torus3Haar := fun i _ =>
    (continuous_finsetSum Finset.univ fun j _ => (hcont_H i j).pow 2).integrable_of_hasCompactSupport
      (HasCompactSupport.of_compactSpace _)
  have hcomp_H : ∀ i j : Fin 3,
      ∫ x : Torus3, (physPressureHessR K u x i j) ^ 2 ∂torus3Haar =
        ∑ m ∈ quadCutoff K, ‖fourierPressureHessMode K u m i j‖ ^ 2 := by
    intro i j
    have hpt : (fun x : Torus3 => (physPressureHessR K u x i j) ^ 2) =
        fun x : Torus3 => ‖∑ m ∈ quadCutoff K, fourierPressureHessMode K u m i j * fourierChar3 m x‖ ^ 2 :=
      funext fun x => re_sq_eq_norm_sq34 ((him x).2.2.2 i j)
    rw [hpt, step27_parseval_finite_trig_poly]
  have hpart1 :
      ∫ x : Torus3, frobSq3R (physPressureHessR K u x) ∂torus3Haar =
        ∑ m ∈ quadCutoff K, ‖fourierPressureSource K u m‖ ^ 2 := by
    unfold frobSq3R
    rw [MeasureTheory.integral_finsetSum Finset.univ hint_Hi]
    have hswap :
        ∑ i : Fin 3, ∫ x : Torus3, ∑ j : Fin 3, (physPressureHessR K u x i j) ^ 2 ∂torus3Haar =
          ∑ i : Fin 3, ∑ j : Fin 3, ∑ m ∈ quadCutoff K, ‖fourierPressureHessMode K u m i j‖ ^ 2 := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [MeasureTheory.integral_finsetSum Finset.univ fun j _ => hint_H i j]
      exact Finset.sum_congr rfl fun j _ => hcomp_H i j
    rw [hswap]
    simp_rw [Finset.sum_comm (s := Finset.univ) (t := quadCutoff K)]
    refine Finset.sum_congr rfl fun m _ => ?_
    by_cases hm0 : m = 0
    · subst hm0; simp [fourierPressureHessMode, hQ0]
    · have hnorm_ne : normSq3R (kVec m) ≠ 0 :=
        (lt_of_lt_of_le zero_lt_one (normSq3R_kVec_ge_one34 hm0)).ne'
      have hterm : ∀ i j : Fin 3,
          ‖fourierPressureHessMode K u m i j‖ ^ 2 =
            (kVec m i * kVec m j / normSq3R (kVec m)) ^ 2 * ‖fourierPressureSource K u m‖ ^ 2 := by
        intro i j
        simp only [fourierPressureHessMode, hm0, ↓reduceIte, norm_mul, norm_neg, Complex.norm_real,
          mul_pow, Real.norm_eq_abs, sq_abs]
      simp_rw [hterm, ← Finset.sum_mul]
      have hsum_ij :
          ∑ i : Fin 3, ∑ j : Fin 3, (kVec m i * kVec m j / normSq3R (kVec m)) ^ 2 = 1 := by
        have hnorm : normSq3R (kVec m) =
            kVec m 0 * kVec m 0 + kVec m 1 * kVec m 1 + kVec m 2 * kVec m 2 := by
          unfold normSq3R dot3R; simp [Fin.sum_univ_three]
        simp only [Fin.sum_univ_three]
        field_simp [hnorm_ne]
        rw [hnorm]
        ring
      rw [hsum_ij, one_mul]
  have hQ_frob_eq :
      ∫ x : Torus3,
          (frobSq3R (physStrainMatR K u x) - (1 / 2 : ℝ) * normSq3R (physVortVecR K u x)) ^ 2
        ∂torus3Haar =
        ∑ m ∈ quadCutoff K, ‖fourierPressureSource K u m‖ ^ 2 := by
    have hpois := (step34_phys_pressure_poisson_and_advection_helmholtz K hK u hreal hdiv).1
    have hpt :
        (fun x : Torus3 =>
            (frobSq3R (physStrainMatR K u x) - (1 / 2 : ℝ) * normSq3R (physVortVecR K u x)) ^ 2) =
          fun x : Torus3 => (Matrix.trace (physPressureHessR K u x)) ^ 2 :=
      funext fun x => by rw [← hpois x, neg_sq]
    have htr_parseval :
        ∫ x : Torus3, (Matrix.trace (physPressureHessR K u x)) ^ 2 ∂torus3Haar =
          ∑ m ∈ quadCutoff K, ‖fourierPressureSource K u m‖ ^ 2 := by
      have him_tr : ∀ x : Torus3,
          (trigPoly (quadCutoff K) (fun m => ∑ i : Fin 3, fourierPressureHessMode K u m i i) x).im = 0 := by
        intro x
        have heq : trigPoly (quadCutoff K) (fun m => ∑ i : Fin 3, fourierPressureHessMode K u m i i) x =
            ∑ i : Fin 3, trigPoly (quadCutoff K) (fun m => fourierPressureHessMode K u m i i) x := by
          unfold trigPoly
          simp_rw [Finset.sum_mul]
          exact Finset.sum_comm
        rw [heq]
        simp only [Complex.add_im, Fin.sum_univ_three, (him x).2.2.2 0 0,
          (him x).2.2.2 1 1, (him x).2.2.2 2 2, add_zero]
      have htr_re : ∀ x : Torus3,
          Matrix.trace (physPressureHessR K u x) =
            (trigPoly (quadCutoff K) (fun m => ∑ i : Fin 3, fourierPressureHessMode K u m i i) x).re := by
        intro x
        unfold Matrix.trace Matrix.diag physPressureHessR trigPoly
        simp only [Matrix.of_apply, ← re_finset_sum34]
        refine congrArg Complex.re ?_
        simp_rw [Finset.sum_mul]
        exact Finset.sum_comm.symm
      have hpt2 : (fun x : Torus3 => (Matrix.trace (physPressureHessR K u x)) ^ 2) =
          fun x : Torus3 => ‖∑ m ∈ quadCutoff K,
            (∑ i : Fin 3, fourierPressureHessMode K u m i i) * fourierChar3 m x‖ ^ 2 := funext fun x => by
        rw [htr_re x]
        exact re_sq_eq_norm_sq34 (him_tr x)
      rw [hpt2, step27_parseval_finite_trig_poly]
      refine Finset.sum_congr rfl fun m _ => ?_
      by_cases hm0 : m = 0
      · subst hm0; simp [fourierPressureHessMode, hQ0]
      · have hnorm_ne : normSq3R (kVec m) ≠ 0 :=
          (lt_of_lt_of_le zero_lt_one (normSq3R_kVec_ge_one34 hm0)).ne'
        have hdiag_sum :
            kVec m 0 * kVec m 0 / normSq3R (kVec m) +
              kVec m 1 * kVec m 1 / normSq3R (kVec m) +
              kVec m 2 * kVec m 2 / normSq3R (kVec m) = 1 := by
          have hnorm : normSq3R (kVec m) =
              kVec m 0 * kVec m 0 + kVec m 1 * kVec m 1 + kVec m 2 * kVec m 2 := by
            unfold normSq3R dot3R; simp [Fin.sum_univ_three]
          rw [← add_div, ← add_div, ← hnorm, div_self hnorm_ne]
        have hsum_mode : (∑ i : Fin 3, fourierPressureHessMode K u m i i) =
            -fourierPressureSource K u m := by
          simp only [fourierPressureHessMode, hm0, ↓reduceIte, Fin.sum_univ_three]
          have hfac :
              -(((kVec m 0 * kVec m 0 / normSq3R (kVec m) : ℝ) : ℂ)) * fourierPressureSource K u m +
                -(((kVec m 1 * kVec m 1 / normSq3R (kVec m) : ℝ) : ℂ)) * fourierPressureSource K u m +
                -(((kVec m 2 * kVec m 2 / normSq3R (kVec m) : ℝ) : ℂ)) * fourierPressureSource K u m =
                -((kVec m 0 * kVec m 0 / normSq3R (kVec m) +
                  kVec m 1 * kVec m 1 / normSq3R (kVec m) +
                  kVec m 2 * kVec m 2 / normSq3R (kVec m) : ℝ) : ℂ) *
                  fourierPressureSource K u m := by push_cast; ring
          rw [hfac, hdiag_sum]
          simp
        rw [hsum_mode, norm_neg]
    rw [hpt, htr_parseval]
  have hpart2 :
      ∫ x : Torus3, frobSq3R (physPressureHessR K u x) ∂torus3Haar =
        ∫ x : Torus3,
          (frobSq3R (physStrainMatR K u x) - (1 / 2 : ℝ) * normSq3R (physVortVecR K u x)) ^ 2
          ∂torus3Haar := by
    rw [hpart1, hQ_frob_eq]
  have hpoint_pyth : ∀ x : Torus3,
      frobSq3R (physPressureHessR K u x) =
        frobSq3R (physPressureHessDevR K u x) + (1 / 3 : ℝ) * (Matrix.trace (physPressureHessR K u x)) ^ 2 := by
    intro x
    unfold frobSq3R physPressureHessDevR Matrix.trace Matrix.diag
    simp only [Matrix.of_apply, Fin.sum_univ_three, Fin.isValue, Fin.reduceEq, ↓reduceIte]
    ring
  have hcont_frobH : Continuous (fun x : Torus3 => frobSq3R (physPressureHessR K u x)) := by
    unfold frobSq3R
    exact continuous_finsetSum Finset.univ fun i _ =>
      continuous_finsetSum Finset.univ fun j _ => (hcont_H i j).pow 2
  have hcont_tr : Continuous (fun x : Torus3 => Matrix.trace (physPressureHessR K u x)) := by
    unfold Matrix.trace Matrix.diag
    exact continuous_finsetSum Finset.univ fun i _ => hcont_H i i
  have hcont_dev : Continuous (fun x : Torus3 => frobSq3R (physPressureHessDevR K u x)) := by
    unfold frobSq3R physPressureHessDevR
    exact continuous_finsetSum Finset.univ fun i _ =>
      continuous_finsetSum Finset.univ fun j _ =>
        ((hcont_H i j).sub (by
          by_cases hij : i = j
          · simp [hij]; exact continuous_const.mul hcont_tr
          · simp [hij]; exact continuous_const)).pow 2
  have hint_dev : MeasureTheory.Integrable
      (fun x : Torus3 => frobSq3R (physPressureHessDevR K u x)) torus3Haar :=
    hcont_dev.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
  have hint_tr2 : MeasureTheory.Integrable
      (fun x : Torus3 => (1 / 3 : ℝ) * (Matrix.trace (physPressureHessR K u x)) ^ 2) torus3Haar :=
    (continuous_const.mul (hcont_tr.pow 2)).integrable_of_hasCompactSupport
      (HasCompactSupport.of_compactSpace _)
  have hpart4 :
      ∫ x : Torus3, frobSq3R (physPressureHessR K u x) ∂torus3Haar =
        ∫ x : Torus3, frobSq3R (physPressureHessDevR K u x) ∂torus3Haar +
          (1 / 3 : ℝ) * ∫ x : Torus3, (Matrix.trace (physPressureHessR K u x)) ^ 2 ∂torus3Haar := by
    have hpt : (fun x : Torus3 => frobSq3R (physPressureHessR K u x)) =
        fun x : Torus3 => frobSq3R (physPressureHessDevR K u x) +
          (1 / 3 : ℝ) * (Matrix.trace (physPressureHessR K u x)) ^ 2 := funext hpoint_pyth
    rw [hpt, MeasureTheory.integral_add hint_dev hint_tr2, MeasureTheory.integral_const_mul]
  have hpart3 :
      ∫ x : Torus3, frobSq3R (physPressureHessDevR K u x) ∂torus3Haar =
        (2 / 3 : ℝ) * ∫ x : Torus3,
          (frobSq3R (physStrainMatR K u x) - (1 / 2 : ℝ) * normSq3R (physVortVecR K u x)) ^ 2
          ∂torus3Haar := by
    have hpois := (step34_phys_pressure_poisson_and_advection_helmholtz K hK u hreal hdiv).1
    have htr_eq :
        ∫ x : Torus3, (Matrix.trace (physPressureHessR K u x)) ^ 2 ∂torus3Haar =
          ∫ x : Torus3,
            (frobSq3R (physStrainMatR K u x) - (1 / 2 : ℝ) * normSq3R (physVortVecR K u x)) ^ 2
            ∂torus3Haar := by
      refine MeasureTheory.integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
      dsimp only
      rw [← hpois x, neg_sq]
    linarith
  exact ⟨hpart1, hpart2, hpart3, hpart4⟩

/-- **Continuum Pressure Poincaré Chain & `L²(T³)` Velocity/Laplacian–Pressure Orthogonality**:
1. `4π² ∫ p² ≤ ∫ |∇p|²` and `4π² ∫ |∇p|² ≤ ∫ ‖∇²p‖_F²`, and
2. `∫ u · ∇p = 0` and `∫ Δu · ∇p = 0` over `Torus3`. -/
theorem step34_phys_pressure_poincare_and_orthogonality
    (K : Finset (Fin 3 → ℤ)) (hK : IsSymmetricCutoff K)
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : IsRealFourierField K u)
    (hdiv : IsDivFreeOn K u) :
    (4 * Real.pi ^ 2 * ∫ x : Torus3, (physPressureR K u x) ^ 2 ∂torus3Haar ≤
      ∫ x : Torus3, normSq3R (physPressureGradR K u x) ∂torus3Haar) ∧
    (4 * Real.pi ^ 2 * ∫ x : Torus3, normSq3R (physPressureGradR K u x) ∂torus3Haar ≤
      ∫ x : Torus3, frobSq3R (physPressureHessR K u x) ∂torus3Haar) ∧
    (∫ x : Torus3, dot3R (physVelR K u x) (physPressureGradR K u x) ∂torus3Haar = 0) ∧
    (∫ x : Torus3, dot3R (physLapR K u x) (physPressureGradR K u x) ∂torus3Haar = 0) := by
  have hQinfo := step34_fourier_pressure_source_zero_mean_and_real K hK u hreal hdiv
  have him := hQinfo.2.2.1
  have hp_parseval :
      ∫ x : Torus3, (physPressureR K u x) ^ 2 ∂torus3Haar =
        ∑ m ∈ quadCutoff K, ‖fourierPressureMode K u m‖ ^ 2 := by
    have hpt : (fun x : Torus3 => (physPressureR K u x) ^ 2) =
        fun x : Torus3 => ‖∑ m ∈ quadCutoff K, fourierPressureMode K u m * fourierChar3 m x‖ ^ 2 :=
      funext fun x => re_sq_eq_norm_sq34 ((him x).2.1)
    rw [hpt, step27_parseval_finite_trig_poly]
  have hgp_parseval :
      ∫ x : Torus3, normSq3R (physPressureGradR K u x) ∂torus3Haar =
        ∑ m ∈ quadCutoff K, 4 * Real.pi ^ 2 * normSq3R (kVec m) * ‖fourierPressureMode K u m‖ ^ 2 := by
    have hcont_gp : ∀ i : Fin 3, Continuous (fun x : Torus3 => physPressureGradR K u x i) := fun i =>
      Complex.continuous_re.comp (continuous_finsetSum (quadCutoff K) fun m _ =>
        continuous_const.mul (step27_fourierChar3_continuous m))
    have hint_gp : ∀ i ∈ (Finset.univ : Finset (Fin 3)),
        MeasureTheory.Integrable (fun x : Torus3 => (physPressureGradR K u x i) ^ 2) torus3Haar := fun i _ =>
      ((hcont_gp i).pow 2).integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
    have hcomp_gp : ∀ i : Fin 3,
        ∫ x : Torus3, (physPressureGradR K u x i) ^ 2 ∂torus3Haar =
          ∑ m ∈ quadCutoff K, ‖fourierPressureGradMode K u m i‖ ^ 2 := fun i => by
      have hpt : (fun x : Torus3 => (physPressureGradR K u x i) ^ 2) =
          fun x : Torus3 => ‖∑ m ∈ quadCutoff K, fourierPressureGradMode K u m i * fourierChar3 m x‖ ^ 2 :=
        funext fun x => re_sq_eq_norm_sq34 ((him x).2.2.1 i)
      rw [hpt, step27_parseval_finite_trig_poly]
    have hpt : (fun x : Torus3 => normSq3R (physPressureGradR K u x)) =
        fun x : Torus3 => ∑ i : Fin 3, (physPressureGradR K u x i) ^ 2 := funext fun x => by
      unfold normSq3R dot3R; simp [sq]
    rw [hpt, MeasureTheory.integral_finsetSum Finset.univ hint_gp]
    simp_rw [hcomp_gp]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun m _ => ?_
    unfold fourierPressureGradMode
    have hnorm : ∀ i : Fin 3,
        ‖((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((m i : ℤ) : ℂ) * fourierPressureMode K u m‖ ^ 2 =
          4 * Real.pi ^ 2 * (kVec m i) ^ 2 * ‖fourierPressureMode K u m‖ ^ 2 := fun i => by
      rw [norm_mul, norm_mul, norm_mul, Complex.norm_real, Complex.norm_I, Complex.norm_intCast,
        Real.norm_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * Real.pi), mul_one, mul_pow, mul_pow, mul_pow]
      unfold kVec
      rw [sq_abs]
      ring
    simp_rw [hnorm, ← Finset.sum_mul, ← Finset.mul_sum]
    unfold normSq3R dot3R
    simp [sq]
  have hhess_parseval := (step34_phys_calderon_zygmund_pressure_hessian_isometry K hK u hreal hdiv).1
  have hpoinc1 :
      4 * Real.pi ^ 2 * ∫ x : Torus3, (physPressureR K u x) ^ 2 ∂torus3Haar ≤
        ∫ x : Torus3, normSq3R (physPressureGradR K u x) ∂torus3Haar := by
    rw [hp_parseval, hgp_parseval, Finset.mul_sum]
    refine Finset.sum_le_sum fun m _ => ?_
    by_cases hm0 : m = 0
    · subst hm0; simp [fourierPressureMode]
    · have h1 := normSq3R_kVec_ge_one34 hm0
      have hnn : 0 ≤ 4 * Real.pi ^ 2 * ‖fourierPressureMode K u m‖ ^ 2 := by positivity
      calc
        4 * Real.pi ^ 2 * ‖fourierPressureMode K u m‖ ^ 2
            = (4 * Real.pi ^ 2 * ‖fourierPressureMode K u m‖ ^ 2) * 1 := by ring
        _ ≤ (4 * Real.pi ^ 2 * ‖fourierPressureMode K u m‖ ^ 2) * normSq3R (kVec m) :=
            mul_le_mul_of_nonneg_left h1 hnn
        _ = 4 * Real.pi ^ 2 * normSq3R (kVec m) * ‖fourierPressureMode K u m‖ ^ 2 := by ring
  have hpoinc2 :
      4 * Real.pi ^ 2 * ∫ x : Torus3, normSq3R (physPressureGradR K u x) ∂torus3Haar ≤
        ∫ x : Torus3, frobSq3R (physPressureHessR K u x) ∂torus3Haar := by
    rw [hgp_parseval, hhess_parseval, Finset.mul_sum]
    refine Finset.sum_le_sum fun m _ => ?_
    by_cases hm0 : m = 0
    · subst hm0; simp [fourierPressureMode]
    · have hnorm_pos : 0 < normSq3R (kVec m) := lt_of_lt_of_le zero_lt_one (normSq3R_kVec_ge_one34 hm0)
      have hp_norm : ‖fourierPressureMode K u m‖ ^ 2 =
          ‖fourierPressureSource K u m‖ ^ 2 / (4 * Real.pi ^ 2 * normSq3R (kVec m)) ^ 2 := by
        simp only [fourierPressureMode, hm0, ↓reduceIte, norm_div, Complex.norm_real,
          Real.norm_of_nonneg (by positivity : (0 : ℝ) ≤ 4 * Real.pi ^ 2 * normSq3R (kVec m)), div_pow]
      rw [hp_norm]
      have heq :
          4 * Real.pi ^ 2 * (4 * Real.pi ^ 2 * normSq3R (kVec m) *
              (‖fourierPressureSource K u m‖ ^ 2 / (4 * Real.pi ^ 2 * normSq3R (kVec m)) ^ 2)) =
            ‖fourierPressureSource K u m‖ ^ 2 / normSq3R (kVec m) := by
        field_simp [Real.pi_ne_zero, hnorm_pos.ne']
      rw [heq]
      exact div_le_self (sq_nonneg _) (normSq3R_kVec_ge_one34 hm0)
  have hortho_gen : ∀ (v : (Fin 3 → ℤ) → Fin 3 → ℂ),
      (∀ k ∈ K, star (v k) = v (-k)) →
      (∀ k ∈ K, ∑ i : Fin 3, ((k i : ℤ) : ℂ) * v k i = 0) →
      ∫ x : Torus3, ∑ i : Fin 3,
          (trigPoly K (fun k => v k i) x).re * physPressureGradR K u x i ∂torus3Haar = 0 := by
    intro v hv_real hv_div
    have him_v : ∀ (i : Fin 3) (x : Torus3), (trigPoly K (fun k => v k i) x).im = 0 := fun i x =>
      trigPoly_im_eq_zero34 K hK (fun k => v k i) (fun k hk => congr_fun (hv_real k hk) i) x
    have hptC : (fun x : Torus3 => ((∑ i : Fin 3,
          (trigPoly K (fun k => v k i) x).re * physPressureGradR K u x i : ℝ) : ℂ)) =
        fun x : Torus3 => ∑ i : Fin 3,
          star (trigPoly K (fun k => v k i) x) *
            trigPoly (quadCutoff K) (fun m => fourierPressureGradMode K u m i) x := by
      funext x
      push_cast
      refine Finset.sum_congr rfl fun i _ => ?_
      have h1 : star (trigPoly K (fun k => v k i) x) = ((trigPoly K (fun k => v k i) x).re : ℂ) := by
        apply Complex.ext <;> simp [him_v i x]
      have h2 : ((physPressureGradR K u x i : ℝ) : ℂ) =
          trigPoly (quadCutoff K) (fun m => fourierPressureGradMode K u m i) x := by
        apply Complex.ext
        · simp [physPressureGradR]
        · simpa [physPressureGradR] using ((him x).2.2.1 i).symm
      rw [h1, h2]
    have hint_C :
        ∫ x : Torus3, ∑ i : Fin 3,
            star (trigPoly K (fun k => v k i) x) *
              trigPoly (quadCutoff K) (fun m => fourierPressureGradMode K u m i) x ∂torus3Haar = 0 := by
      have hswap : (fun x : Torus3 => ∑ i : Fin 3,
            star (trigPoly K (fun k => v k i) x) *
              trigPoly (quadCutoff K) (fun m => fourierPressureGradMode K u m i) x) =
          fun x : Torus3 => ∑ k ∈ K, ∑ m ∈ quadCutoff K,
            (∑ i : Fin 3, star (v k i) * fourierPressureGradMode K u m i) *
              (star (fourierChar3 k x) * fourierChar3 m x) := by
        funext x
        have hterm : ∀ i : Fin 3,
            star (trigPoly K (fun k => v k i) x) *
                trigPoly (quadCutoff K) (fun m => fourierPressureGradMode K u m i) x =
              ∑ k ∈ K, ∑ m ∈ quadCutoff K,
                (star (v k i) * fourierPressureGradMode K u m i) *
                  (star (fourierChar3 k x) * fourierChar3 m x) := by
          intro i
          unfold trigPoly
          rw [star_sum, Finset.sum_mul]
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun m _ => ?_
          rw [star_mul']
          ring
        simp_rw [hterm]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun m _ => ?_
        simp_rw [← Finset.sum_mul]
      rw [hswap]
      have hint_km : ∀ k ∈ K, ∀ m ∈ quadCutoff K,
          MeasureTheory.Integrable (fun x : Torus3 =>
            (∑ i : Fin 3, star (v k i) * fourierPressureGradMode K u m i) *
              (star (fourierChar3 k x) * fourierChar3 m x)) torus3Haar := fun k _ m _ =>
        (continuous_const.mul ((step27_fourierChar3_continuous k).star.mul
          (step27_fourierChar3_continuous m))).integrable_of_hasCompactSupport
          (HasCompactSupport.of_compactSpace _)
      rw [MeasureTheory.integral_finsetSum K (fun k hk =>
        MeasureTheory.integrable_finsetSum (quadCutoff K) fun m hm => hint_km k hk m hm)]
      refine Finset.sum_eq_zero fun k hk => ?_
      rw [MeasureTheory.integral_finsetSum (quadCutoff K) fun m hm => hint_km k hk m hm]
      refine Finset.sum_eq_zero fun m _ => ?_
      rw [MeasureTheory.integral_const_mul, step27_fourierChar3_orthonormal_integral]
      by_cases hkm : k = m
      · subst hkm
        simp only [↓reduceIte, mul_one]
        have hdiv_star : ∑ i : Fin 3, ((k i : ℤ) : ℂ) * star (v k i) = 0 := by
          have h0 := congrArg star (hv_div k hk)
          rw [star_sum, star_zero] at h0
          simpa [star_mul', star_intCast, mul_comm] using h0
        unfold fourierPressureGradMode
        have hfac :
            ∑ i : Fin 3, star (v k i) *
                (((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k i : ℤ) : ℂ) * fourierPressureMode K u k) =
              (((2 * Real.pi : ℝ) : ℂ) * Complex.I * fourierPressureMode K u k) *
                ∑ i : Fin 3, ((k i : ℤ) : ℂ) * star (v k i) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => by ring
        rw [hfac, hdiv_star, mul_zero]
      · simp [hkm]
    have hofReal : ∫ x : Torus3, ((∑ i : Fin 3,
          (trigPoly K (fun k => v k i) x).re * physPressureGradR K u x i : ℝ) : ℂ) ∂torus3Haar = 0 := by
      rw [hptC]
      exact hint_C
    rw [integral_complex_ofReal] at hofReal
    exact Complex.ofReal_eq_zero.mp hofReal
  have hortho_u : ∫ x : Torus3, dot3R (physVelR K u x) (physPressureGradR K u x) ∂torus3Haar = 0 := by
    unfold dot3R physVelR
    exact hortho_gen u
      (fun k hk => funext fun i => by rw [Pi.star_apply, hreal k hk i])
      hdiv
  have hortho_lap : ∫ x : Torus3, dot3R (physLapR K u x) (physPressureGradR K u x) ∂torus3Haar = 0 := by
    unfold dot3R physLapR
    refine hortho_gen (fun k i => -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * u k i)
      (fun k hk => funext fun i => ?_) (fun k hk => ?_)
    · have hnorm : normSq3R (kVec (-k)) = normSq3R (kVec k) := by
        unfold normSq3R dot3R kVec; simp [Fin.sum_univ_three]
      simp only [Pi.star_apply]
      rw [star_mul', star_neg, Complex.star_def, Complex.conj_ofReal, hnorm,
        ← Complex.star_def, hreal k hk i]
    · have hfac :
          ∑ i : Fin 3, ((k i : ℤ) : ℂ) *
              (-((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * u k i) =
            -((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
              ∑ i : Fin 3, ((k i : ℤ) : ℂ) * u k i := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by ring
      rw [hfac, hdiv k hk, mul_zero]
  exact ⟨hpoinc1, hpoinc2, hortho_u, hortho_lap⟩

/-- **Continuum `L²(T³)` Pressure-Hessian Control & Global `L¹_t L²_x` Bound in the Lei–Lin Basin**:
1. Pointwise-in-time: `∫_{T³} ‖Π(t,x)‖_F² dx ≤ ‖u(t)‖_{χ¹}² · Ω(t)`, and
2. Whenever `‖u(0)‖_{χ⁻¹} < ν`, `∫₀ᵀ (∫_{T³} ‖Π(t,x)‖_F² dx)^{1/2} dt` is globally bounded
   independently of `T` and `K`. -/
theorem step34_phys_pressure_L2_hessian_galerkin_control
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    (∀ t : ℝ,
      ∫ x : Torus3, frobSq3R (physPressureHessR K (u t) x) ∂torus3Haar ≤
        (galerkinChiOne K u t) ^ 2 * galerkinEnstrophy K u t) ∧
    (galerkinChiMinusOne K u 0 < ν →
      let γ : ℝ := ν - galerkinChiMinusOne K u 0
      let B_L2 : ℝ := (galerkinChiMinusOne K u 0) ^ 2 / (ν * γ)
      ∀ T ≥ 0,
        ∫ t in (0 : ℝ)..T,
            Real.sqrt (∫ x : Torus3, frobSq3R (physPressureHessR K (u t) x) ∂torus3Haar) ≤
          Real.sqrt (galerkinEnstrophy K u 0 * Real.exp B_L2) *
            (galerkinChiMinusOne K u 0 / γ)) := by
  have hpart1 : ∀ t : ℝ,
      ∫ x : Torus3, frobSq3R (physPressureHessR K (u t) x) ∂torus3Haar ≤
        (galerkinChiOne K u t) ^ 2 * galerkinEnstrophy K u t := by
    intro t
    have hisom := (step34_phys_calderon_zygmund_pressure_hessian_isometry K hsol.symK (u t)
      (hsol.realField t) (hsol.divFree t)).2.1
    have hgrad_bound : ∀ x : Torus3,
        frobSq3R (physGradMatR K (u t) x) ≤ (galerkinChiOne K u t) ^ 2 := by
      intro x
      let a : Fin 3 → Fin 3 → ℝ := fun i j => ∑ k ∈ K, ‖fourierGrad3 k (u t k) i j‖
      have hcomp : ∀ i j : Fin 3, (physGradMatR K (u t) x i j) ^ 2 ≤ (a i j) ^ 2 := fun i j => by
        have hre : |physGradMatR K (u t) x i j| ≤ a i j := by
          unfold physGradMatR physGradMatC a
          simp only [Matrix.of_apply]
          calc
            |(∑ k ∈ K, fourierGrad3 k (u t k) i j * fourierChar3 k x).re|
                ≤ ‖∑ k ∈ K, fourierGrad3 k (u t k) i j * fourierChar3 k x‖ :=
                  Complex.abs_re_le_norm _
            _ ≤ ∑ k ∈ K, ‖fourierGrad3 k (u t k) i j * fourierChar3 k x‖ := norm_sum_le _ _
            _ = ∑ k ∈ K, ‖fourierGrad3 k (u t k) i j‖ := by
                refine Finset.sum_congr rfl fun k _ => by
                  rw [norm_mul, step27_fourierChar3_norm, mul_one]
        have hsq := pow_le_pow_left₀ (abs_nonneg _) hre 2
        rwa [sq_abs] at hsq
      let S : ℝ := ∑ p : Fin 3 × Fin 3, (a p.1 p.2) ^ 2
      have hS_nn : 0 ≤ S := Finset.sum_nonneg fun _ _ => sq_nonneg _
      have hS_le : S ≤ (galerkinChiOne K u t) ^ 2 := by
        by_cases hS0 : S = 0
        · rw [hS0]; exact sq_nonneg _
        · have hS_pos : 0 < S := lt_of_le_of_ne hS_nn (Ne.symm hS0)
          have hsqrt_pos : 0 < Real.sqrt S := Real.sqrt_pos.mpr hS_pos
          have hS_eq : S = ∑ k ∈ K, ∑ p : Fin 3 × Fin 3, a p.1 p.2 * ‖fourierGrad3 k (u t k) p.1 p.2‖ := by
            calc
              S = ∑ p : Fin 3 × Fin 3, a p.1 p.2 * a p.1 p.2 := by
                unfold S; refine Finset.sum_congr rfl fun p _ => sq (a p.1 p.2)
              _ = ∑ p : Fin 3 × Fin 3, ∑ k ∈ K, a p.1 p.2 * ‖fourierGrad3 k (u t k) p.1 p.2‖ := by
                refine Finset.sum_congr rfl fun p _ => ?_
                dsimp only [a]; rw [Finset.mul_sum]
              _ = ∑ k ∈ K, ∑ p : Fin 3 × Fin 3, a p.1 p.2 * ‖fourierGrad3 k (u t k) p.1 p.2‖ :=
                Finset.sum_comm
          have hcs_k : ∀ k ∈ K,
              ∑ p : Fin 3 × Fin 3, a p.1 p.2 * ‖fourierGrad3 k (u t k) p.1 p.2‖ ≤
                Real.sqrt S * (2 * Real.pi * Real.sqrt (normSq3R (kVec k)) * vecNorm3C (u t k)) := by
            intro k _
            have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3 × Fin 3))
              (fun p => a p.1 p.2) (fun p => ‖fourierGrad3 k (u t k) p.1 p.2‖)
            have hgrad_sq :
                ∑ p : Fin 3 × Fin 3, ‖fourierGrad3 k (u t k) p.1 p.2‖ ^ 2 =
                  (2 * Real.pi * Real.sqrt (normSq3R (kVec k)) * vecNorm3C (u t k)) ^ 2 := by
              rw [Fintype.sum_prod_type]
              have hv :
                  ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierGrad3 k (u t k) i j‖ ^ 2 =
                    4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2 := by
                simp only [Complex.sq_norm, Complex.normSq_apply, fourierGrad3, Fin.sum_univ_three,
                  normSq3R, dot3R, kVec, Complex.mul_re, Complex.mul_im, Complex.ofReal_re,
                  Complex.ofReal_im, Complex.intCast_re, Complex.intCast_im, Complex.I_re, Complex.I_im,
                  zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
                ring
              rw [hv, mul_pow, mul_pow, Real.sq_sqrt (step27_normSq3R_nonneg _)]
              unfold vecNorm3C
              rw [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
              ring
            rw [hgrad_sq] at hcs
            have hsqrt := Real.le_sqrt_of_sq_le hcs
            rwa [Real.sqrt_mul hS_nn, Real.sqrt_sq (mul_nonneg (by positivity) (vecNorm3C_nonneg34 _))] at hsqrt
          have hS_mul : S ≤ Real.sqrt S * galerkinChiOne K u t := by
            conv_lhs => rw [hS_eq]
            unfold galerkinChiOne
            rw [Finset.mul_sum]
            exact Finset.sum_le_sum hcs_k
          have hsqrt_le : Real.sqrt S ≤ galerkinChiOne K u t := by
            have hmul : Real.sqrt S * Real.sqrt S ≤ Real.sqrt S * galerkinChiOne K u t := by
              rwa [Real.mul_self_sqrt hS_nn]
            exact le_of_mul_le_mul_left hmul hsqrt_pos
          calc
            S = (Real.sqrt S) ^ 2 := (Real.sq_sqrt hS_nn).symm
            _ ≤ (galerkinChiOne K u t) ^ 2 := pow_le_pow_left₀ hsqrt_pos.le hsqrt_le 2
      unfold frobSq3R
      calc
        ∑ i : Fin 3, ∑ j : Fin 3, (physGradMatR K (u t) x i j) ^ 2
            ≤ ∑ i : Fin 3, ∑ j : Fin 3, (a i j) ^ 2 :=
              Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hcomp i j
        _ = S := by dsimp only [S]; rw [Fintype.sum_prod_type]
        _ ≤ (galerkinChiOne K u t) ^ 2 := hS_le
    have hpt_le : ∀ x : Torus3,
        (frobSq3R (physStrainMatR K (u t) x) - (1 / 2 : ℝ) * normSq3R (physVortVecR K (u t) x)) ^ 2 ≤
          (galerkinChiOne K u t) ^ 2 * frobSq3R (physGradMatR K (u t) x) := by
      intro x
      have hgrad_split :
          frobSq3R (physGradMatR K (u t) x) =
            frobSq3R (physStrainMatR K (u t) x) + (1 / 2 : ℝ) * normSq3R (physVortVecR K (u t) x) := by
        obtain ⟨hS, hω0, hω1, hω2⟩ := step31_phys_strain_vort_from_grad K (u t) x
        unfold frobSq3R normSq3R dot3R
        simp only [Fin.sum_univ_three]
        rw [hω0, hω1, hω2]
        simp only [hS]
        ring
      have hS_nn : 0 ≤ frobSq3R (physStrainMatR K (u t) x) := step27_frobSq3R_nonneg _
      have hw_nn : 0 ≤ (1 / 2 : ℝ) * normSq3R (physVortVecR K (u t) x) :=
        mul_nonneg (by norm_num) (step27_normSq3R_nonneg _)
      have hsq1 :
          (frobSq3R (physStrainMatR K (u t) x) - (1 / 2 : ℝ) * normSq3R (physVortVecR K (u t) x)) ^ 2 ≤
            (frobSq3R (physGradMatR K (u t) x)) ^ 2 := by
        rw [hgrad_split]
        nlinarith
      have hsq2 : (frobSq3R (physGradMatR K (u t) x)) ^ 2 ≤
          (galerkinChiOne K u t) ^ 2 * frobSq3R (physGradMatR K (u t) x) := by
        rw [sq]
        exact mul_le_mul_of_nonneg_right (hgrad_bound x) (step27_frobSq3R_nonneg _)
      exact le_trans hsq1 hsq2
    have hcont_l : Continuous (fun x : Torus3 =>
        (frobSq3R (physStrainMatR K (u t) x) - (1 / 2 : ℝ) * normSq3R (physVortVecR K (u t) x)) ^ 2) := by
      have hcS : Continuous (fun x : Torus3 => frobSq3R (physStrainMatR K (u t) x)) := by
        unfold frobSq3R physStrainMatR
        exact continuous_finsetSum Finset.univ fun i _ => continuous_finsetSum Finset.univ fun j _ =>
          (Complex.continuous_re.comp (continuous_finsetSum K fun k _ =>
            continuous_const.mul (step27_fourierChar3_continuous k))).pow 2
      have hcW : Continuous (fun x : Torus3 => normSq3R (physVortVecR K (u t) x)) := by
        unfold normSq3R dot3R physVortVecR
        exact continuous_finsetSum Finset.univ fun r _ =>
          (Complex.continuous_re.comp (continuous_finsetSum K fun k _ =>
            continuous_const.mul (step27_fourierChar3_continuous k))).mul
            (Complex.continuous_re.comp (continuous_finsetSum K fun k _ =>
              continuous_const.mul (step27_fourierChar3_continuous k)))
      exact (hcS.sub (continuous_const.mul hcW)).pow 2
    have hcont_r : Continuous (fun x : Torus3 =>
        (galerkinChiOne K u t) ^ 2 * frobSq3R (physGradMatR K (u t) x)) := by
      unfold frobSq3R physGradMatR physGradMatC
      exact continuous_const.mul (continuous_finsetSum Finset.univ fun i _ =>
        continuous_finsetSum Finset.univ fun j _ =>
          (Complex.continuous_re.comp (continuous_finsetSum K fun k _ =>
            continuous_const.mul (step27_fourierChar3_continuous k))).pow 2)
    have hint_l : MeasureTheory.Integrable _ torus3Haar :=
      hcont_l.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
    have hint_r : MeasureTheory.Integrable _ torus3Haar :=
      hcont_r.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
    have hmono := MeasureTheory.integral_mono hint_l hint_r hpt_le
    rw [MeasureTheory.integral_const_mul] at hmono
    have hgrad_int :
        ∫ x : Torus3, frobSq3R (physGradMatR K (u t) x) ∂torus3Haar = galerkinEnstrophy K u t := by
      have hcomp_grad : ∀ i j : Fin 3,
          ∫ x : Torus3, (physGradMatR K (u t) x i j) ^ 2 ∂torus3Haar =
            ∑ k ∈ K, ‖fourierGrad3 k (u t k) i j‖ ^ 2 := by
        intro i j
        have hpt : (fun x : Torus3 => (physGradMatR K (u t) x i j) ^ 2) =
            fun x : Torus3 => ‖∑ k ∈ K, fourierGrad3 k (u t k) i j * fourierChar3 k x‖ ^ 2 :=
          funext fun x => re_sq_eq_norm_sq34 ((step31_real_field_phys_is_real K hsol.symK (u t)
            (hsol.realField t) x).2.1 i j)
        rw [hpt, step27_parseval_finite_trig_poly]
      have hcont_grad : ∀ i j : Fin 3, Continuous (fun x : Torus3 => physGradMatR K (u t) x i j) := by
        intro i j
        unfold physGradMatR physGradMatC
        exact Complex.continuous_re.comp (continuous_finsetSum K fun k _ =>
          continuous_const.mul (step27_fourierChar3_continuous k))
      have hint_gi : ∀ i ∈ (Finset.univ : Finset (Fin 3)),
          MeasureTheory.Integrable (fun x : Torus3 => ∑ j : Fin 3, (physGradMatR K (u t) x i j) ^ 2)
            torus3Haar := fun i _ =>
        (continuous_finsetSum Finset.univ fun j _ => (hcont_grad i j).pow 2).integrable_of_hasCompactSupport
          (HasCompactSupport.of_compactSpace _)
      have hint_gj : ∀ i j : Fin 3,
          MeasureTheory.Integrable (fun x : Torus3 => (physGradMatR K (u t) x i j) ^ 2) torus3Haar := fun i j =>
        ((hcont_grad i j).pow 2).integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
      unfold frobSq3R
      rw [MeasureTheory.integral_finsetSum Finset.univ hint_gi]
      have hswap :
          ∑ i : Fin 3, ∫ x : Torus3, ∑ j : Fin 3, (physGradMatR K (u t) x i j) ^ 2 ∂torus3Haar =
            ∑ i : Fin 3, ∑ j : Fin 3, ∑ k ∈ K, ‖fourierGrad3 k (u t k) i j‖ ^ 2 := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [MeasureTheory.integral_finsetSum Finset.univ fun j _ => hint_gj i j]
        exact Finset.sum_congr rfl fun j _ => hcomp_grad i j
      rw [hswap]
      simp_rw [Finset.sum_comm (s := Finset.univ) (t := K)]
      unfold galerkinEnstrophy
      refine Finset.sum_congr rfl fun k hk => ?_
      exact (step28_mode_enstrophy_eq_two_strain_eq_grad k (u t k) (hsol.divFree t k hk)).1
    rw [← hisom, hgrad_int] at hmono
    exact hmono
  refine ⟨hpart1, ?_⟩
  intro hsmall
  dsimp only
  set γ : ℝ := ν - galerkinChiMinusOne K u 0
  set B_L2 : ℝ := (galerkinChiMinusOne K u 0) ^ 2 / (ν * γ)
  have hcrit := step34_lei_lin_critical_global_trapping_decay_and_H1_L2H2 K h0 ν hν u hsol hsmall
  have hγ_pos : 0 < γ := hcrit.1
  have hL1_chi1 := hcrit.2.2.2.1
  have hΩ_bound := hcrit.2.2.2.2.2.1
  intro T hT
  have hfn_eq :
      (fun t : ℝ => Real.sqrt (∫ x : Torus3, frobSq3R (physPressureHessR K (u t) x) ∂torus3Haar)) =
        fun t : ℝ => Real.sqrt (∑ m ∈ quadCutoff K, ‖fourierPressureSource K (u t) m‖ ^ 2) := by
    funext t
    rw [(step34_phys_calderon_zygmund_pressure_hessian_isometry K hsol.symK (u t)
      (hsol.realField t) (hsol.divFree t)).1]
  have hQ_cont : ∀ m : Fin 3 → ℤ, Continuous (fun t => fourierPressureSource K (u t) m) := by
    intro m; unfold fourierPressureSource
    refine continuous_finsetSum K fun p hp => continuous_finsetSum K fun q hq => ?_
    by_cases hpq : p + q = m
    · simp only [hpq, ↓reduceIte]
      refine continuous_finsetSum Finset.univ fun i _ => continuous_finsetSum Finset.univ fun j _ => ?_
      unfold fourierGrad3
      exact (continuous_const.mul (continuous_mode34 K ν u hsol hp i)).mul
        (continuous_const.mul (continuous_mode34 K ν u hsol hq j))
    · simp only [hpq, ↓reduceIte]; exact continuous_const
  have hsqrt_cont : Continuous
      (fun t : ℝ => Real.sqrt (∫ x : Torus3, frobSq3R (physPressureHessR K (u t) x) ∂torus3Haar)) := by
    rw [hfn_eq]
    exact (continuous_finsetSum (quadCutoff K) fun m _ => (hQ_cont m).norm.pow 2).sqrt
  have hX1_cont := continuous_chiOne34 K ν u hsol
  have hpoint : ∀ t ∈ Set.Icc (0 : ℝ) T,
      Real.sqrt (∫ x : Torus3, frobSq3R (physPressureHessR K (u t) x) ∂torus3Haar) ≤
        Real.sqrt (galerkinEnstrophy K u 0 * Real.exp B_L2) * galerkinChiOne K u t := by
    intro t ht
    have hp := hpart1 t
    have hΩt := hΩ_bound t ht.1
    have hmul : (galerkinChiOne K u t) ^ 2 * galerkinEnstrophy K u t ≤
        (galerkinChiOne K u t) ^ 2 * (galerkinEnstrophy K u 0 * Real.exp B_L2) :=
      mul_le_mul_of_nonneg_left hΩt (sq_nonneg _)
    have hsqrt := Real.sqrt_le_sqrt (le_trans hp hmul)
    rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (galerkinChiOne_nonneg34 K u t)] at hsqrt
    linarith
  have hint_r : IntervalIntegrable
      (fun t => Real.sqrt (galerkinEnstrophy K u 0 * Real.exp B_L2) * galerkinChiOne K u t)
      volume 0 T :=
    (continuous_const.mul hX1_cont).intervalIntegrable 0 T
  have hmono := intervalIntegral.integral_mono_on (μ := volume) hT
    (hsqrt_cont.intervalIntegrable 0 T) hint_r hpoint
  rw [intervalIntegral.integral_const_mul] at hmono
  have hX1_le : ∫ t in (0 : ℝ)..T, galerkinChiOne K u t ≤ galerkinChiMinusOne K u 0 / γ :=
    (le_div_iff₀ hγ_pos).mpr (by rw [mul_comm]; exact hL1_chi1 T hT)
  have hm := mul_le_mul_of_nonneg_left hX1_le
    (Real.sqrt_nonneg (galerkinEnstrophy K u 0 * Real.exp B_L2))
  exact le_trans hmono hm

end NavierStokesContinuum
