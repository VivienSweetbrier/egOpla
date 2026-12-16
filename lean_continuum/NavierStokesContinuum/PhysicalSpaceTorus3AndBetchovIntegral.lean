module

public import NavierStokesContinuum.GalerkinEnstrophyAndSobolevEmbedding
public import Mathlib.Analysis.Normed.Group.FunctionSeries

/-!
# Step 31 (`NavierStokesContinuum.PhysicalSpaceTorus3AndBetchovIntegral`)
Physical-Space `Torus3` Calculus, Weierstrass $H^2 \hookrightarrow C^0$ Reconstruction,
& Genuine Lebesgue-Integral 1956 Betchov Null-Lagrangian Identities:

1. **Weierstrass Uniform Reconstruction & $H^2(\mathbb{T}^3) \hookrightarrow C^0(\mathbb{T}^3)$**:
   `physEval`, `step31_weierstrass_continuous_and_sup_bound`, and sharp 3D Minkowski bound
   `step31_H2_implies_physical_continuous_Linf` (`∑ r, ‖u_r(x)‖^2 ≤ 52 ∑' |k|^4 ‖u_k‖^2`).
2. **True Physical-Space `HasDerivAt` Coordinate-Circle Derivatives & Periodic IBP**:
   `torusShift`, `trigPoly`, `trigPolyPartial`, `step31_fourierChar3_hasDerivAt_coord`,
   `step31_trigPoly_hasDerivAt_coord`, `step31_real_field_phys_is_real`, and
   `step31_phys_periodic_divergence_and_ibp`.
3. **Physical-Space Velocity Gradient, Strain, Vorticity, & Pointwise Betchov Cubic**:
   `physGradMatC`, `physGradMatR`, `physStrainMatR`, `physVortVecR`,
   `step31_phys_incompressible_and_sym_trace_free`, `step31_phys_strain_vort_from_grad`, and
   `step31_phys_pointwise_betchov_cubic` (`det(∇u) = det(S) + (1/4) ωᵀ S ω`).
4. **Genuine Lebesgue-Integral 1956 Betchov & Okubo–Weiss Laws on `Torus3`**:
   `step31_phys_integral_det_grad_zero` (`∫_{T^3} det(∇u) dx = 0`),
   `step31_phys_betchov_vortex_stretching_identity`
   (`∫_{T^3} ω · Sω dx = -4 ∫_{T^3} det(S) dx = -(4/3) ∫_{T^3} tr(S^3) dx`), and
   `step31_phys_okubo_weiss_zero_mean` (`∫_{T^3} |ω|^2 = 2 ∫_{T^3} ||S||_F^2`, `∫_{T^3} ρ_OW = 0`).

`probabilistic_structural` (standard Lean classical axioms; 0 `sorryAx`, 0 custom axioms;
uniform-in-`K` large-data `H¹` control remains the open Clay Millennium frontier).
-/

@[expose] public section

noncomputable section

open scoped ENNReal ComplexConjugate InnerProductSpace Topology

open MeasureTheory Filter

namespace NavierStokesContinuum

/-- Infinite-mode Weierstrass Fourier evaluation on `Torus3`. -/
def physEval (c : (Fin 3 → ℤ) → ℂ) (x : Torus3) : ℂ :=
  ∑' k : Fin 3 → ℤ, c k * fourierChar3 k x

/-- Physical-space coordinate shift along the `j`-th circle `S^1 = ℝ / ℤ` of `Torus3`. -/
def torusShift (x : Torus3) (j : Fin 3) (h : ℝ) : Torus3 :=
  Function.update x j (x j + (h : AddCircle (1 : ℝ)))

/-- Finite-mode trigonometric polynomial evaluation on `Torus3`. -/
def trigPoly (K : Finset (Fin 3 → ℤ)) (c : (Fin 3 → ℤ) → ℂ) (x : Torus3) : ℂ :=
  ∑ k ∈ K, c k * fourierChar3 k x

/-- Physical-space `j`-th partial derivative of `trigPoly K c` on `Torus3`. -/
def trigPolyPartial (K : Finset (Fin 3 → ℤ)) (c : (Fin 3 → ℤ) → ℂ) (j : Fin 3) (x : Torus3) : ℂ :=
  ∑ k ∈ K, ((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k j : ℤ) : ℂ) * c k * fourierChar3 k x

/-- Complex-valued physical velocity gradient matrix `(∇u)_{ij}(x)` for mode cutoff `K`. -/
def physGradMatC (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) :
    Matrix (Fin 3) (Fin 3) ℂ :=
  Matrix.of fun i j => ∑ k ∈ K, fourierGrad3 k (u k) i j * fourierChar3 k x

/-- Real-part physical velocity gradient matrix `A(x) = ∇u(x) ∈ Mat3R`. -/
def physGradMatR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) : Mat3R :=
  Matrix.of fun i j => (physGradMatC K u x i j).re

/-- Real-part physical symmetric strain tensor `S(x) = ½(∇u + ∇uᵀ)(x) ∈ Mat3R`. -/
def physStrainMatR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) : Mat3R :=
  Matrix.of fun i j => (∑ k ∈ K, fourierStrain3 k (u k) i j * fourierChar3 k x).re

/-- Real-part physical vorticity vector `ω(x) = (∇ × u)(x) ∈ Vec3R`. -/
def physVortVecR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) : Vec3R :=
  fun r => (∑ k ∈ K, fourierVort3 k (u k) r * fourierChar3 k x).re

private lemma tsum_fin3_loc {α : Type*} [AddCommMonoid α] [TopologicalSpace α]
    [T2Space α] [ContinuousAdd α]
    (f : Fin 3 → (Fin 3 → ℤ) → α) (hf : ∀ i : Fin 3, Summable (f i)) :
    (∑ i : Fin 3, ∑' k : Fin 3 → ℤ, f i k) = ∑' k : Fin 3 → ℤ, ∑ i : Fin 3, f i k := by
  simp only [Fin.sum_univ_three]
  rw [← (hf 0).tsum_add (hf 1), ← ((hf 0).add (hf 1)).tsum_add (hf 2)]

private lemma re_finset_sum_loc' {ι : Type*} (s : Finset ι) (f : ι → ℂ) :
    (∑ i ∈ s, f i).re = ∑ i ∈ s, (f i).re := by
  classical
  induction s using Finset.induction with
  | empty => simp
  | insert a s ha ih => simp [ha, ih]

private lemma im_finset_sum_loc {ι : Type*} (s : Finset ι) (f : ι → ℂ) :
    (∑ i ∈ s, f i).im = ∑ i ∈ s, (f i).im := by
  classical
  induction s using Finset.induction with
  | empty => simp
  | insert a s ha ih => simp [ha, ih]

/-- **Weierstrass M-Test Uniform Reconstruction on `Torus3`**:
any `ℓ¹(ℤ³)` Fourier coefficient sequence defines an everywhere-summable, continuous
function `physEval c : Torus3 → ℂ` with `sup_x ‖physEval c x‖ ≤ ∑' k, ‖c k‖`. -/
theorem step31_weierstrass_continuous_and_sup_bound (c : (Fin 3 → ℤ) → ℂ)
    (hc : Summable (fun k => ‖c k‖)) :
    (∀ x : Torus3, Summable (fun k => c k * fourierChar3 k x)) ∧
      Continuous (physEval c) ∧
      (∀ x : Torus3, ‖physEval c x‖ ≤ ∑' k, ‖c k‖) := by
  have hnorm : ∀ (k : Fin 3 → ℤ) (x : Torus3), ‖c k * fourierChar3 k x‖ = ‖c k‖ := fun k x => by
    rw [norm_mul, step27_fourierChar3_norm, mul_one]
  refine ⟨?_, ?_, ?_⟩
  · intro x
    exact Summable.of_norm_bounded hc (fun k => (hnorm k x).le)
  · unfold physEval
    refine continuous_tsum
      (fun k => continuous_const.mul (step27_fourierChar3_continuous k))
      hc (fun k x => (hnorm k x).le)
  · intro x
    unfold physEval
    have hsum_norm : Summable (fun k => ‖c k * fourierChar3 k x‖) := by
      have heq : (fun k => ‖c k * fourierChar3 k x‖) = (fun k => ‖c k‖) := funext fun k => hnorm k x
      rwa [heq]
    refine le_trans (norm_tsum_le_tsum_norm hsum_norm) (le_of_eq ?_)
    exact tsum_congr fun k => hnorm k x

/-- **Sharp `H²(T³) ↪ C⁰(T³)` Physical-Space Reconstruction**:
every mean-zero `u ∈ H²(T³)` reconstructs to a continuous velocity field `Torus3 → ℂ³`
satisfying the sharp pointwise bound `∑ r, ‖u_r(x)‖² ≤ 52 ∑' |k|⁴ ∑ r, ‖u_hat k r‖²`. -/
theorem step31_H2_implies_physical_continuous_Linf
    (u_hat : (Fin 3 → ℤ) → Fin 3 → ℂ) (h0 : u_hat 0 = 0)
    (hH2 : Summable (fun k : Fin 3 → ℤ =>
      (normSq3R (kVec k)) ^ 2 * ∑ r : Fin 3, ‖u_hat k r‖ ^ 2)) :
    (∀ r : Fin 3, Continuous (physEval (fun k => u_hat k r))) ∧
      (∀ x : Torus3,
        ∑ r : Fin 3, ‖physEval (fun k => u_hat k r) x‖ ^ 2 ≤
          52 * ∑' k : Fin 3 → ℤ, (normSq3R (kVec k)) ^ 2 * ∑ r : Fin 3, ‖u_hat k r‖ ^ 2) := by
  obtain ⟨hsumm, h52⟩ := step30_infinite_H2_wiener_embedding u_hat h0 hH2
  have hcomp_le : ∀ (r : Fin 3) (k : Fin 3 → ℤ), ‖u_hat k r‖ ≤ vecNorm3C (u_hat k) := by
    intro r k
    unfold vecNorm3C
    refine Real.le_sqrt_of_sq_le ?_
    exact Finset.single_le_sum (fun j _ => sq_nonneg ‖u_hat k j‖) (Finset.mem_univ r)
  have hsumm_r : ∀ r : Fin 3, Summable (fun k : Fin 3 → ℤ => ‖u_hat k r‖) := fun r =>
    Summable.of_nonneg_of_le (fun _ => norm_nonneg _) (fun k => hcomp_le r k) hsumm
  refine ⟨fun r => (step31_weierstrass_continuous_and_sup_bound _ (hsumm_r r)).2.1, ?_⟩
  let a : Fin 3 → ℝ := fun r => ∑' k : Fin 3 → ℤ, ‖u_hat k r‖
  let S : ℝ := ∑ r : Fin 3, (a r) ^ 2
  have ha_nn : ∀ r : Fin 3, 0 ≤ a r := fun r => tsum_nonneg fun _ => norm_nonneg _
  have hS_nn : 0 ≤ S := Finset.sum_nonneg fun r _ => sq_nonneg (a r)
  have hS_bound : S ≤ 52 * ∑' k : Fin 3 → ℤ, (normSq3R (kVec k)) ^ 2 * ∑ r : Fin 3, ‖u_hat k r‖ ^ 2 := by
    by_cases hS0 : S = 0
    · rw [hS0]
      exact mul_nonneg (by norm_num) (tsum_nonneg fun k =>
        mul_nonneg (sq_nonneg _) (Finset.sum_nonneg fun _ _ => sq_nonneg _))
    · have hS_pos : 0 < S := lt_of_le_of_ne hS_nn (Ne.symm hS0)
      have hsqrt_pos : 0 < Real.sqrt S := Real.sqrt_pos.mpr hS_pos
      have hsumm_prod : ∀ r : Fin 3, Summable (fun k : Fin 3 → ℤ => a r * ‖u_hat k r‖) := fun r =>
        (hsumm_r r).mul_left (a r)
      have hS_eq : S = ∑' k : Fin 3 → ℤ, ∑ r : Fin 3, a r * ‖u_hat k r‖ := by
        calc
          S = ∑ r : Fin 3, a r * a r := by
            unfold S
            refine Finset.sum_congr rfl fun r _ => sq (a r)
          _ = ∑ r : Fin 3, ∑' k : Fin 3 → ℤ, a r * ‖u_hat k r‖ := by
            refine Finset.sum_congr rfl fun r _ => ?_
            exact (tsum_mul_left (a := a r) (f := fun k => ‖u_hat k r‖)).symm
          _ = ∑' k : Fin 3 → ℤ, ∑ r : Fin 3, a r * ‖u_hat k r‖ :=
            tsum_fin3_loc (fun r k => a r * ‖u_hat k r‖) hsumm_prod
      have hsumm_lhs : Summable (fun k : Fin 3 → ℤ => ∑ r : Fin 3, a r * ‖u_hat k r‖) := by
        simp only [Fin.sum_univ_three]
        exact ((hsumm_prod 0).add (hsumm_prod 1)).add (hsumm_prod 2)
      have hsumm_rhs : Summable (fun k : Fin 3 → ℤ => Real.sqrt S * vecNorm3C (u_hat k)) :=
        hsumm.mul_left (Real.sqrt S)
      have hcs_k : ∀ k : Fin 3 → ℤ, ∑ r : Fin 3, a r * ‖u_hat k r‖ ≤ Real.sqrt S * vecNorm3C (u_hat k) := by
        intro k
        have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
          a (fun r => ‖u_hat k r‖)
        have hsqrt := Real.le_sqrt_of_sq_le hcs
        rwa [Real.sqrt_mul hS_nn] at hsqrt
      have hS_le : S ≤ Real.sqrt S * ∑' k : Fin 3 → ℤ, vecNorm3C (u_hat k) := by
        have hrhs : (∑' k : Fin 3 → ℤ, Real.sqrt S * vecNorm3C (u_hat k)) =
            Real.sqrt S * ∑' k : Fin 3 → ℤ, vecNorm3C (u_hat k) := tsum_mul_left
        conv_lhs => rw [hS_eq]
        rw [← hrhs]
        exact hsumm_lhs.tsum_le_tsum hcs_k hsumm_rhs
      have hsqrt_le : Real.sqrt S ≤ ∑' k : Fin 3 → ℤ, vecNorm3C (u_hat k) := by
        have hmul : Real.sqrt S * Real.sqrt S ≤ Real.sqrt S * ∑' k : Fin 3 → ℤ, vecNorm3C (u_hat k) := by
          rwa [Real.mul_self_sqrt hS_nn]
        exact le_of_mul_le_mul_left hmul hsqrt_pos
      have htsum_nn : 0 ≤ ∑' k : Fin 3 → ℤ, vecNorm3C (u_hat k) :=
        tsum_nonneg fun _ => Real.sqrt_nonneg _
      have hsq : S ≤ (∑' k : Fin 3 → ℤ, vecNorm3C (u_hat k)) ^ 2 := by
        calc
          S = (Real.sqrt S) ^ 2 := (Real.sq_sqrt hS_nn).symm
          _ ≤ (∑' k : Fin 3 → ℤ, vecNorm3C (u_hat k)) ^ 2 :=
            pow_le_pow_left₀ hsqrt_pos.le hsqrt_le 2
      exact le_trans hsq h52
  intro x
  have hcomp_x : ∀ r : Fin 3, ‖physEval (fun k => u_hat k r) x‖ ^ 2 ≤ (a r) ^ 2 := by
    intro r
    have hsup := (step31_weierstrass_continuous_and_sup_bound _ (hsumm_r r)).2.2 x
    exact pow_le_pow_left₀ (norm_nonneg _) hsup 2
  exact le_trans (Finset.sum_le_sum fun r _ => hcomp_x r) hS_bound

private lemma fourier_add_arg (n : ℤ) (a b : AddCircle (1 : ℝ)) :
    fourier (T := (1 : ℝ)) n (a + b) =
      fourier (T := (1 : ℝ)) n a * fourier (T := (1 : ℝ)) n b := by
  simp_rw [fourier_apply, smul_add, AddCircle.toCircle_add, Circle.coe_mul]

private lemma fourierChar3_torusShift (k : Fin 3 → ℤ) (x : Torus3) (j : Fin 3) (h : ℝ) :
    fourierChar3 k (torusShift x j h) =
      fourierChar3 k x *
        Complex.exp (((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k j : ℤ) : ℂ) * (h : ℂ)) := by
  unfold fourierChar3 torusShift
  rw [Fin.prod_univ_three, Fin.prod_univ_three]
  fin_cases j
  · rw [show ((fun i : Fin 3 => i) ⟨0, by decide⟩) = 0 from rfl]
    rw [Function.update_self, Function.update_of_ne (by decide), Function.update_of_ne (by decide)]
    rw [fourier_add_arg, fourier_coe_apply]
    have hexp : (2 * (Real.pi : ℂ) * Complex.I * ((k 0 : ℤ) : ℂ) * (h : ℂ)) / ((1 : ℝ) : ℂ) =
        ((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k 0 : ℤ) : ℂ) * (h : ℂ) := by
      push_cast; ring
    rw [hexp]
    ring
  · rw [show ((fun i : Fin 3 => i) ⟨1, by decide⟩) = 1 from rfl]
    rw [Function.update_of_ne (by decide), Function.update_self, Function.update_of_ne (by decide)]
    rw [fourier_add_arg, fourier_coe_apply]
    have hexp : (2 * (Real.pi : ℂ) * Complex.I * ((k 1 : ℤ) : ℂ) * (h : ℂ)) / ((1 : ℝ) : ℂ) =
        ((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k 1 : ℤ) : ℂ) * (h : ℂ) := by
      push_cast; ring
    rw [hexp]
    ring
  · rw [show ((fun i : Fin 3 => i) ⟨2, by decide⟩) = 2 from rfl]
    rw [Function.update_of_ne (by decide), Function.update_of_ne (by decide), Function.update_self]
    rw [fourier_add_arg, fourier_coe_apply]
    have hexp : (2 * (Real.pi : ℂ) * Complex.I * ((k 2 : ℤ) : ℂ) * (h : ℂ)) / ((1 : ℝ) : ℂ) =
        ((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k 2 : ℤ) : ℂ) * (h : ℂ) := by
      push_cast; ring
    rw [hexp]
    ring

/-- **True Physical-Space Coordinate-Circle Derivative of `fourierChar3`**:
`d/dh|_{h=0} e^{2π i k · (x + h e_j)} = 2π i k_j e^{2π i k · x}`. -/
theorem step31_fourierChar3_hasDerivAt_coord (k : Fin 3 → ℤ) (x : Torus3) (j : Fin 3) :
    HasDerivAt (fun h : ℝ => fourierChar3 k (torusShift x j h))
      (((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k j : ℤ) : ℂ) * fourierChar3 k x) 0 := by
  let c : ℂ := ((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k j : ℤ) : ℂ)
  have hofReal : HasDerivAt (fun h : ℝ => (h : ℂ)) (1 : ℂ) 0 :=
    Complex.ofRealCLM.hasFDerivAt.comp_hasDerivAt (0 : ℝ) (hasDerivAt_id 0)
  have hexp :
      HasDerivAt (fun h : ℝ => Complex.exp (c * (h : ℂ)))
        (Complex.exp (c * ((0 : ℝ) : ℂ)) * (c * 1)) 0 :=
    (hofReal.const_mul c).cexp
  have hprod :
      HasDerivAt (fun h : ℝ => fourierChar3 k x * Complex.exp (c * (h : ℂ)))
        (fourierChar3 k x * (Complex.exp (c * ((0 : ℝ) : ℂ)) * (c * 1))) 0 :=
    hexp.const_mul (fourierChar3 k x)
  have hfun : (fun h : ℝ => fourierChar3 k x * Complex.exp (c * (h : ℂ))) =
      fun h : ℝ => fourierChar3 k (torusShift x j h) := by
    funext h
    exact (fourierChar3_torusShift k x j h).symm
  have hval :
      fourierChar3 k x * (Complex.exp (c * ((0 : ℝ) : ℂ)) * (c * 1)) = c * fourierChar3 k x := by
    simp only [Complex.ofReal_zero, mul_zero, Complex.exp_zero, one_mul, mul_one]
    ring
  rw [hfun, hval] at hprod
  exact hprod

/-- **True Physical-Space Coordinate-Circle Derivative of Finite Trig Polynomials**:
`d/dh|_{h=0} trigPoly K c (torusShift x j h) = trigPolyPartial K c j x`. -/
theorem step31_trigPoly_hasDerivAt_coord (K : Finset (Fin 3 → ℤ))
    (c : (Fin 3 → ℤ) → ℂ) (x : Torus3) (j : Fin 3) :
    HasDerivAt (fun h : ℝ => trigPoly K c (torusShift x j h))
      (trigPolyPartial K c j x) 0 := by
  unfold trigPoly trigPolyPartial
  have hsum :
      HasDerivAt (fun h : ℝ => ∑ k ∈ K, c k * fourierChar3 k (torusShift x j h))
        (∑ k ∈ K, c k * (((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k j : ℤ) : ℂ) * fourierChar3 k x))
        0 :=
    HasDerivAt.fun_sum fun k _ => (step31_fourierChar3_hasDerivAt_coord k x j).const_mul (c k)
  have hval :
      ∑ k ∈ K, c k * (((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k j : ℤ) : ℂ) * fourierChar3 k x) =
        ∑ k ∈ K, ((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k j : ℤ) : ℂ) * c k * fourierChar3 k x := by
    refine Finset.sum_congr rfl fun k _ => by ring
  rw [hval] at hsum
  exact hsum

private lemma trigPoly_im_eq_zero_of_hermitian (K : Finset (Fin 3 → ℤ))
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

/-- **Physical-Space Reality Preservation on `Torus3`**:
for any symmetric cutoff `K` and real Fourier field `u` (`u(-k) = conj(u(k))`),
velocity, `∇u`, strain `S`, and vorticity `ω` all have identically zero imaginary part. -/
theorem step31_real_field_phys_is_real (K : Finset (Fin 3 → ℤ))
    (hK : IsSymmetricCutoff K) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hreal : IsRealFourierField K u) (x : Torus3) :
    (∀ r : Fin 3, (trigPoly K (fun k => u k r) x).im = 0) ∧
      (∀ i j : Fin 3, (physGradMatC K u x i j).im = 0) ∧
      (∀ i j : Fin 3, (trigPoly K (fun k => fourierStrain3 k (u k) i j) x).im = 0) ∧
      (∀ r : Fin 3, (trigPoly K (fun k => fourierVort3 k (u k) r) x).im = 0) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro r
    exact trigPoly_im_eq_zero_of_hermitian K hK (fun k => u k r)
      (fun k hk => (hreal k hk r).symm) x
  · intro i j
    change (trigPoly K (fun k => fourierGrad3 k (u k) i j) x).im = 0
    refine trigPoly_im_eq_zero_of_hermitian K hK (fun k => fourierGrad3 k (u k) i j) ?_ x
    intro k hk
    unfold fourierGrad3
    rw [star_mul', star_mul', star_mul', Complex.star_def, Complex.conj_ofReal, Complex.conj_I,
      map_intCast, Pi.neg_apply, Int.cast_neg, hreal k hk i, ← Complex.star_def]
    ring
  · intro i j
    refine trigPoly_im_eq_zero_of_hermitian K hK (fun k => fourierStrain3 k (u k) i j) ?_ x
    intro k hk
    unfold fourierStrain3
    rw [star_mul', star_mul', star_add, star_mul', star_mul', Complex.star_def,
      Complex.conj_ofReal, Complex.conj_I, map_intCast, map_intCast,
      hreal k hk i, hreal k hk j, ← Complex.star_def]
    simp only [Pi.neg_apply, Int.cast_neg]
    ring
  · intro r
    refine trigPoly_im_eq_zero_of_hermitian K hK (fun k => fourierVort3 k (u k) r) ?_ x
    intro k hk
    unfold fourierVort3 cross3C
    fin_cases r <;>
      · dsimp
        simp only [map_mul, map_sub, Complex.conj_ofReal, Complex.conj_I,
          map_intCast, Int.cast_neg]
        rw [hreal k hk _, hreal k hk _]
        simp_rw [← Complex.star_def]
        ring

private lemma ofReal_physGradMatR_eq_C (K : Finset (Fin 3 → ℤ))
    (hK : IsSymmetricCutoff K) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hreal : IsRealFourierField K u) (x : Torus3) (i j : Fin 3) :
    ((physGradMatR K u x i j : ℝ) : ℂ) = physGradMatC K u x i j := by
  have him := (step31_real_field_phys_is_real K hK u hreal x).2.1 i j
  apply Complex.ext
  · simp [physGradMatR]
  · simp [him]

/-- **Periodic Divergence Theorem & Integration by Parts on `Torus3`**:
`∫_{T^3} ∂_j f dx = 0` and `∫_{T^3} f ∂_j g dx = - ∫_{T^3} (∂_j f) g dx`. -/
theorem step31_phys_periodic_divergence_and_ibp (K : Finset (Fin 3 → ℤ))
    (c d : (Fin 3 → ℤ) → ℂ) (j : Fin 3) :
    (∫ x : Torus3, trigPolyPartial K c j x ∂torus3Haar = 0) ∧
      (∫ x : Torus3, trigPoly K c x * trigPolyPartial K d j x ∂torus3Haar =
        -∫ x : Torus3, trigPolyPartial K c j x * trigPoly K d x ∂torus3Haar) := by
  have hcont_poly : ∀ f : (Fin 3 → ℤ) → ℂ, Continuous (trigPoly K f) := fun f => by
    unfold trigPoly
    exact continuous_finsetSum K fun k _ => continuous_const.mul (step27_fourierChar3_continuous k)
  have hcont_partial : ∀ f : (Fin 3 → ℤ) → ℂ, Continuous (trigPolyPartial K f j) := fun f => by
    unfold trigPolyPartial
    exact continuous_finsetSum K fun k _ => continuous_const.mul (step27_fourierChar3_continuous k)
  constructor
  · unfold trigPolyPartial
    have hint : ∀ k ∈ K,
        MeasureTheory.Integrable
          (fun x : Torus3 => ((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k j : ℤ) : ℂ) * c k * fourierChar3 k x)
          torus3Haar := fun k _ =>
      (continuous_const.mul (step27_fourierChar3_continuous k)).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
    rw [MeasureTheory.integral_finsetSum K hint]
    refine Finset.sum_eq_zero fun k _ => ?_
    rw [MeasureTheory.integral_const_mul, step27_integral_fourierChar3]
    by_cases hk : k = 0
    · subst hk; simp
    · simp [hk]
  · have hsum_zero :
        ∫ x : Torus3,
          (trigPoly K c x * trigPolyPartial K d j x + trigPolyPartial K c j x * trigPoly K d x)
          ∂torus3Haar = 0 := by
      have hpoint : ∀ x : Torus3,
          trigPoly K c x * trigPolyPartial K d j x + trigPolyPartial K c j x * trigPoly K d x =
            ∑ p ∈ K, ∑ q ∈ K,
              (((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((((p + q) j : ℤ) : ℂ)) * (c p * d q)) *
                fourierChar3 (p + q) x := by
        intro x
        unfold trigPoly trigPolyPartial
        rw [Finset.sum_mul, Finset.sum_mul]
        simp_rw [Finset.mul_sum]
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun q _ => ?_
        rw [step27_fourierChar3_add]
        simp only [Pi.add_apply, Int.cast_add]
        ring
      simp_rw [hpoint]
      have hint_pq : ∀ p ∈ K, ∀ q ∈ K,
          MeasureTheory.Integrable
            (fun x : Torus3 =>
              (((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((((p + q) j : ℤ) : ℂ)) * (c p * d q)) *
                fourierChar3 (p + q) x)
            torus3Haar := fun p _ q _ =>
        (continuous_const.mul (step27_fourierChar3_continuous (p + q))).integrable_of_hasCompactSupport
          (HasCompactSupport.of_compactSpace _)
      rw [MeasureTheory.integral_finsetSum K (fun p hp =>
        MeasureTheory.integrable_finsetSum K fun q hq => hint_pq p hp q hq)]
      refine Finset.sum_eq_zero fun p hp => ?_
      rw [MeasureTheory.integral_finsetSum K (fun q hq => hint_pq p hp q hq)]
      refine Finset.sum_eq_zero fun q _ => ?_
      rw [MeasureTheory.integral_const_mul, step27_integral_fourierChar3]
      by_cases hpq : p + q = 0
      · have hcj : ((p j : ℤ) : ℂ) + ((q j : ℤ) : ℂ) = 0 := by
          have hj : p j + q j = 0 := congr_fun hpq j
          exact_mod_cast hj
        simp [hpq, hcj]
      · simp [hpq]
    have hint1 : MeasureTheory.Integrable (fun x : Torus3 => trigPoly K c x * trigPolyPartial K d j x) torus3Haar :=
      ((hcont_poly c).mul (hcont_partial d)).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
    have hint2 : MeasureTheory.Integrable (fun x : Torus3 => trigPolyPartial K c j x * trigPoly K d x) torus3Haar :=
      ((hcont_partial c).mul (hcont_poly d)).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
    rw [MeasureTheory.integral_add hint1 hint2] at hsum_zero
    exact eq_neg_of_add_eq_zero_left hsum_zero

/-- **Physical-Space Incompressibility & Strain Trace-Freeness**:
`IsDivFreeOn K u` implies `tr(∇u(x)) = 0` and `IsSymTraceFree3R (S(x))` at every `x : Torus3`. -/
theorem step31_phys_incompressible_and_sym_trace_free (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hdiv : IsDivFreeOn K u) (x : Torus3) :
    Matrix.trace (physGradMatR K u x) = 0 ∧ IsSymTraceFree3R (physStrainMatR K u x) := by
  have htr_grad : Matrix.trace (physGradMatR K u x) = 0 := by
    unfold Matrix.trace Matrix.diag physGradMatR physGradMatC
    simp only [Matrix.of_apply, Fin.sum_univ_three, ← Complex.add_re]
    have hsum :
        (∑ k ∈ K, fourierGrad3 k (u k) 0 0 * fourierChar3 k x) +
            (∑ k ∈ K, fourierGrad3 k (u k) 1 1 * fourierChar3 k x) +
            (∑ k ∈ K, fourierGrad3 k (u k) 2 2 * fourierChar3 k x) = 0 := by
      rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_eq_zero fun k hk => ?_
      have hk_div : ((k 0 : ℤ) : ℂ) * u k 0 + ((k 1 : ℤ) : ℂ) * u k 1 + ((k 2 : ℤ) : ℂ) * u k 2 = 0 := by
        simpa [Fin.sum_univ_three] using hdiv k hk
      have hfac :
          fourierGrad3 k (u k) 0 0 * fourierChar3 k x +
              fourierGrad3 k (u k) 1 1 * fourierChar3 k x +
              fourierGrad3 k (u k) 2 2 * fourierChar3 k x =
            ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
              (((k 0 : ℤ) : ℂ) * u k 0 + ((k 1 : ℤ) : ℂ) * u k 1 + ((k 2 : ℤ) : ℂ) * u k 2) *
              fourierChar3 k x := by
        unfold fourierGrad3
        ring
      rw [hfac, hk_div, mul_zero, zero_mul]
    rw [hsum, Complex.zero_re]
  refine ⟨htr_grad, ?_, ?_⟩
  · ext i j
    simp only [Matrix.transpose_apply, physStrainMatR, Matrix.of_apply]
    refine congrArg Complex.re (Finset.sum_congr rfl fun k _ => ?_)
    unfold fourierStrain3
    ring_nf
  · have hdiag : ∀ i : Fin 3, physStrainMatR K u x i i = physGradMatR K u x i i := by
      intro i
      simp only [physStrainMatR, physGradMatR, physGradMatC, Matrix.of_apply]
      refine congrArg Complex.re (Finset.sum_congr rfl fun k _ => ?_)
      unfold fourierStrain3 fourierGrad3
      push_cast
      ring
    unfold Matrix.trace Matrix.diag at htr_grad ⊢
    simp_rw [hdiag]
    exact htr_grad

/-- **Exact Strain & Vorticity Relations from Physical Velocity Gradient**:
`S_{ij}(x) = ½(A_{ij}(x) + A_{ji}(x))` and `ω(x) = (A₂₁ - A₁₂, A₀₂ - A₂₀, A₁₀ - A₀₁)(x)`. -/
theorem step31_phys_strain_vort_from_grad (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) :
    (∀ i j : Fin 3,
      physStrainMatR K u x i j =
        (1 / 2 : ℝ) * (physGradMatR K u x i j + physGradMatR K u x j i)) ∧
      (physVortVecR K u x 0 = physGradMatR K u x 2 1 - physGradMatR K u x 1 2 ∧
        physVortVecR K u x 1 = physGradMatR K u x 0 2 - physGradMatR K u x 2 0 ∧
        physVortVecR K u x 2 = physGradMatR K u x 1 0 - physGradMatR K u x 0 1) := by
  constructor
  · intro i j
    have hsum_eq :
        ∑ k ∈ K, fourierStrain3 k (u k) i j * fourierChar3 k x =
          ((1 / 2 : ℝ) : ℂ) *
            ((∑ k ∈ K, fourierGrad3 k (u k) i j * fourierChar3 k x) +
             (∑ k ∈ K, fourierGrad3 k (u k) j i * fourierChar3 k x)) := by
      rw [← Finset.sum_add_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      unfold fourierStrain3 fourierGrad3
      push_cast
      ring
    have hre := congrArg Complex.re hsum_eq
    have hre_half : ∀ z : ℂ, (((1 / 2 : ℝ) : ℂ) * z).re = (1 / 2 : ℝ) * z.re := fun z => by simp
    rw [re_finset_sum_loc', hre_half, Complex.add_re] at hre
    simpa [physStrainMatR, physGradMatR, physGradMatC] using hre
  · refine ⟨?_, ?_, ?_⟩ <;>
      · simp only [physVortVecR, physGradMatR, physGradMatC, Matrix.of_apply]
        rw [← Complex.sub_re, ← Finset.sum_sub_distrib]
        refine congrArg Complex.re (Finset.sum_congr rfl fun k _ => ?_)
        unfold fourierVort3 cross3C fourierGrad3
        simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, Fin.isValue]
        ring

/-- **Pointwise 3D Betchov Cubic Identity on `Torus3`**:
at every point `x : Torus3` of a divergence-free field,
`det(∇u(x)) = det(S(x)) + (1/4) ω(x)ᵀ S(x) ω(x)` and `tr(S(x)³) = 3 det(S(x))`. -/
theorem step31_phys_pointwise_betchov_cubic (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hdiv : IsDivFreeOn K u) (x : Torus3) :
    Matrix.det (physGradMatR K u x) =
      Matrix.det (physStrainMatR K u x) +
        (1 / 4 : ℝ) * quadForm3R (physStrainMatR K u x) (physVortVecR K u x) ∧
    Matrix.trace (physStrainMatR K u x * physStrainMatR K u x * physStrainMatR K u x) =
      3 * Matrix.det (physStrainMatR K u x) := by
  obtain ⟨hS, hω0, hω1, hω2⟩ := step31_phys_strain_vort_from_grad K u x
  constructor
  · have htr : physGradMatR K u x 0 0 + physGradMatR K u x 1 1 + physGradMatR K u x 2 2 = 0 := by
      have h0 := (step31_phys_incompressible_and_sym_trace_free K u hdiv x).1
      unfold Matrix.trace Matrix.diag at h0
      rwa [Fin.sum_univ_three] at h0
    have _ := htr
    rw [Matrix.det_fin_three, Matrix.det_fin_three, quadForm3R, Fin.sum_univ_three]
    simp only [Fin.sum_univ_three, hS, hω0, hω1, hω2]
    ring
  · exact step27_trace_cube_eq_three_det (physStrainMatR K u x)
      (step31_phys_incompressible_and_sym_trace_free K u hdiv x).2

private lemma triple_trig_sum (K : Finset (Fin 3 → ℤ))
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

/-- **1956 Betchov Null-Lagrangian Integral Theorem on `Torus3`**:
for any symmetric cutoff `K` and real Fourier field `u`,
the Jacobian determinant of `∇u` has exact Lebesgue integral zero: `∫_{T^3} det(∇u(x)) dx = 0`. -/
theorem step31_phys_integral_det_grad_zero (K : Finset (Fin 3 → ℤ))
    (hK : IsSymmetricCutoff K) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hreal : IsRealFourierField K u) :
    ∫ x : Torus3, Matrix.det (physGradMatR K u x) ∂torus3Haar = 0 := by
  let coeffDet : (Fin 3 → ℤ) → (Fin 3 → ℤ) → (Fin 3 → ℤ) → ℂ := fun p q r =>
    (((2 * Real.pi : ℝ) : ℂ) * Complex.I) ^ 3 * (u p 0 * u q 1 * u r 2) *
      (((p 0 : ℤ) : ℂ) * ((q 1 : ℤ) : ℂ) * ((r 2 : ℤ) : ℂ) -
        ((p 0 : ℤ) : ℂ) * ((q 2 : ℤ) : ℂ) * ((r 1 : ℤ) : ℂ) -
        ((p 1 : ℤ) : ℂ) * ((q 0 : ℤ) : ℂ) * ((r 2 : ℤ) : ℂ) +
        ((p 1 : ℤ) : ℂ) * ((q 2 : ℤ) : ℂ) * ((r 0 : ℤ) : ℂ) +
        ((p 2 : ℤ) : ℂ) * ((q 0 : ℤ) : ℂ) * ((r 1 : ℤ) : ℂ) -
        ((p 2 : ℤ) : ℂ) * ((q 1 : ℤ) : ℂ) * ((r 0 : ℤ) : ℂ))
  have hdetC_eq : ∀ x : Torus3,
      ((Matrix.det (physGradMatR K u x) : ℝ) : ℂ) = Matrix.det (physGradMatC K u x) := by
    intro x
    rw [Matrix.det_fin_three, Matrix.det_fin_three]
    push_cast
    simp only [ofReal_physGradMatR_eq_C K hK u hreal x]
  have hexpand : ∀ x : Torus3,
      Matrix.det (physGradMatC K u x) =
        ∑ p ∈ K, ∑ q ∈ K, ∑ r ∈ K, coeffDet p q r * fourierChar3 (p + q + r) x := by
    intro x
    rw [Matrix.det_fin_three]
    simp only [physGradMatC, Matrix.of_apply]
    rw [triple_trig_sum K (fun p => fourierGrad3 p (u p) 0 0) (fun q => fourierGrad3 q (u q) 1 1)
        (fun r => fourierGrad3 r (u r) 2 2) x,
      triple_trig_sum K (fun p => fourierGrad3 p (u p) 0 0) (fun q => fourierGrad3 q (u q) 1 2)
        (fun r => fourierGrad3 r (u r) 2 1) x,
      triple_trig_sum K (fun p => fourierGrad3 p (u p) 0 1) (fun q => fourierGrad3 q (u q) 1 0)
        (fun r => fourierGrad3 r (u r) 2 2) x,
      triple_trig_sum K (fun p => fourierGrad3 p (u p) 0 1) (fun q => fourierGrad3 q (u q) 1 2)
        (fun r => fourierGrad3 r (u r) 2 0) x,
      triple_trig_sum K (fun p => fourierGrad3 p (u p) 0 2) (fun q => fourierGrad3 q (u q) 1 0)
        (fun r => fourierGrad3 r (u r) 2 1) x,
      triple_trig_sum K (fun p => fourierGrad3 p (u p) 0 2) (fun q => fourierGrad3 q (u q) 1 1)
        (fun r => fourierGrad3 r (u r) 2 0) x]
    have hsplit :
        ∀ (f₁ f₂ f₃ f₄ f₅ f₆ : (Fin 3 → ℤ) → (Fin 3 → ℤ) → (Fin 3 → ℤ) → ℂ),
          (∑ p ∈ K, ∑ q ∈ K, ∑ r ∈ K,
              (f₁ p q r - f₂ p q r - f₃ p q r + f₄ p q r + f₅ p q r - f₆ p q r)) =
            (∑ p ∈ K, ∑ q ∈ K, ∑ r ∈ K, f₁ p q r) -
              (∑ p ∈ K, ∑ q ∈ K, ∑ r ∈ K, f₂ p q r) -
              (∑ p ∈ K, ∑ q ∈ K, ∑ r ∈ K, f₃ p q r) +
              (∑ p ∈ K, ∑ q ∈ K, ∑ r ∈ K, f₄ p q r) +
              (∑ p ∈ K, ∑ q ∈ K, ∑ r ∈ K, f₅ p q r) -
              (∑ p ∈ K, ∑ q ∈ K, ∑ r ∈ K, f₆ p q r) := by
      intro f₁ f₂ f₃ f₄ f₅ f₆
      simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib]
    have hpoint :
        (∑ p ∈ K, ∑ q ∈ K, ∑ r ∈ K, coeffDet p q r * fourierChar3 (p + q + r) x) =
          ∑ p ∈ K, ∑ q ∈ K, ∑ r ∈ K,
            (fourierGrad3 p (u p) 0 0 * fourierGrad3 q (u q) 1 1 * fourierGrad3 r (u r) 2 2 *
                fourierChar3 (p + q + r) x -
              fourierGrad3 p (u p) 0 0 * fourierGrad3 q (u q) 1 2 * fourierGrad3 r (u r) 2 1 *
                fourierChar3 (p + q + r) x -
              fourierGrad3 p (u p) 0 1 * fourierGrad3 q (u q) 1 0 * fourierGrad3 r (u r) 2 2 *
                fourierChar3 (p + q + r) x +
              fourierGrad3 p (u p) 0 1 * fourierGrad3 q (u q) 1 2 * fourierGrad3 r (u r) 2 0 *
                fourierChar3 (p + q + r) x +
              fourierGrad3 p (u p) 0 2 * fourierGrad3 q (u q) 1 0 * fourierGrad3 r (u r) 2 1 *
                fourierChar3 (p + q + r) x -
              fourierGrad3 p (u p) 0 2 * fourierGrad3 q (u q) 1 1 * fourierGrad3 r (u r) 2 0 *
                fourierChar3 (p + q + r) x) := by
      refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ =>
        Finset.sum_congr rfl fun r _ => ?_
      dsimp only [coeffDet]
      unfold fourierGrad3
      ring
    exact (hpoint.trans (hsplit _ _ _ _ _ _)).symm
  have hint_pqr : ∀ p ∈ K, ∀ q ∈ K, ∀ r ∈ K,
      MeasureTheory.Integrable (fun x : Torus3 => coeffDet p q r * fourierChar3 (p + q + r) x)
        torus3Haar := fun p _ q _ r _ =>
    (continuous_const.mul (step27_fourierChar3_continuous (p + q + r))).integrable_of_hasCompactSupport
      (HasCompactSupport.of_compactSpace _)
  have hintC :
      ∫ x : Torus3, Matrix.det (physGradMatC K u x) ∂torus3Haar = 0 := by
    simp_rw [hexpand]
    rw [MeasureTheory.integral_finsetSum K (fun p hp =>
      MeasureTheory.integrable_finsetSum K fun q hq =>
        MeasureTheory.integrable_finsetSum K fun r hr => hint_pqr p hp q hq r hr)]
    refine Finset.sum_eq_zero fun p hp => ?_
    rw [MeasureTheory.integral_finsetSum K (fun q hq =>
      MeasureTheory.integrable_finsetSum K fun r hr => hint_pqr p hp q hq r hr)]
    refine Finset.sum_eq_zero fun q hq => ?_
    rw [MeasureTheory.integral_finsetSum K (fun r hr => hint_pqr p hp q hq r hr)]
    refine Finset.sum_eq_zero fun r _ => ?_
    rw [MeasureTheory.integral_const_mul, step27_integral_fourierChar3]
    by_cases hsum : p + q + r = 0
    · simp only [hsum, ↓reduceIte, mul_one]
      have hri : ∀ i : Fin 3, ((r i : ℤ) : ℂ) = -(((p i : ℤ) : ℂ) + ((q i : ℤ) : ℂ)) := by
        intro i
        have hi := congr_fun hsum i
        simp only [Pi.add_apply, Pi.zero_apply] at hi
        have hr : r i = -(p i + q i) := by omega
        rw [hr]
        push_cast
        ring
      dsimp only [coeffDet]
      rw [hri 0, hri 1, hri 2]
      ring
    · simp [hsum]
  have hint_ofReal :
      ∫ x : Torus3, ((Matrix.det (physGradMatR K u x) : ℝ) : ℂ) ∂torus3Haar = 0 := by
    simpa only [hdetC_eq] using hintC
  rw [integral_complex_ofReal] at hint_ofReal
  exact Complex.ofReal_injective hint_ofReal

private lemma continuous_trigPoly_re (K : Finset (Fin 3 → ℤ)) (f : (Fin 3 → ℤ) → ℂ) :
    Continuous (fun x : Torus3 => (∑ k ∈ K, f k * fourierChar3 k x).re) :=
  Complex.continuous_re.comp
    (continuous_finsetSum K fun k _ => continuous_const.mul (step27_fourierChar3_continuous k))

private lemma continuous_physGradMatR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (i j : Fin 3) : Continuous (fun x : Torus3 => physGradMatR K u x i j) := by
  unfold physGradMatR physGradMatC
  simpa using continuous_trigPoly_re K (fun k => fourierGrad3 k (u k) i j)

private lemma continuous_physStrainMatR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (i j : Fin 3) : Continuous (fun x : Torus3 => physStrainMatR K u x i j) := by
  unfold physStrainMatR
  simpa using continuous_trigPoly_re K (fun k => fourierStrain3 k (u k) i j)

private lemma continuous_physVortVecR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (r : Fin 3) : Continuous (fun x : Torus3 => physVortVecR K u x r) := by
  unfold physVortVecR
  simpa using continuous_trigPoly_re K (fun k => fourierVort3 k (u k) r)

/-- **1956 Betchov Physical-Space Vortex-Stretching Identity on `Torus3`**:
for any symmetric, real, divergence-free trigonometric polynomial velocity field on `Torus3`,
`∫_{T^3} ω(x) · (S(x) ω(x)) dx = -4 ∫_{T^3} det(S(x)) dx = -(4/3) ∫_{T^3} tr(S(x)^3) dx`. -/
theorem step31_phys_betchov_vortex_stretching_identity (K : Finset (Fin 3 → ℤ))
    (hK : IsSymmetricCutoff K) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hreal : IsRealFourierField K u) (hdiv : IsDivFreeOn K u) :
    (∫ x : Torus3, quadForm3R (physStrainMatR K u x) (physVortVecR K u x) ∂torus3Haar =
      -4 * ∫ x : Torus3, Matrix.det (physStrainMatR K u x) ∂torus3Haar) ∧
    (∫ x : Torus3, quadForm3R (physStrainMatR K u x) (physVortVecR K u x) ∂torus3Haar =
      -(4 / 3 : ℝ) *
        ∫ x : Torus3,
          Matrix.trace (physStrainMatR K u x * physStrainMatR K u x * physStrainMatR K u x)
          ∂torus3Haar) := by
  have hcont_detS : Continuous (fun x : Torus3 => Matrix.det (physStrainMatR K u x)) := by
    simp_rw [Matrix.det_fin_three]
    have hc := continuous_physStrainMatR K u
    exact (((((hc 0 0).mul (hc 1 1)).mul (hc 2 2)).sub
        (((hc 0 0).mul (hc 1 2)).mul (hc 2 1))).sub
        (((hc 0 1).mul (hc 1 0)).mul (hc 2 2))).add
        (((hc 0 1).mul (hc 1 2)).mul (hc 2 0)) |>.add
        (((hc 0 2).mul (hc 1 0)).mul (hc 2 1)) |>.sub
        (((hc 0 2).mul (hc 1 1)).mul (hc 2 0))
  have hcont_quad :
      Continuous (fun x : Torus3 => quadForm3R (physStrainMatR K u x) (physVortVecR K u x)) := by
    unfold quadForm3R
    exact continuous_finsetSum Finset.univ fun i _ =>
      continuous_finsetSum Finset.univ fun j _ =>
        ((continuous_physVortVecR K u i).mul (continuous_physStrainMatR K u i j)).mul
          (continuous_physVortVecR K u j)
  have hint_detS : MeasureTheory.Integrable (fun x : Torus3 => Matrix.det (physStrainMatR K u x)) torus3Haar :=
    hcont_detS.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
  have hint_quad :
      MeasureTheory.Integrable (fun x : Torus3 => quadForm3R (physStrainMatR K u x) (physVortVecR K u x))
        torus3Haar :=
    hcont_quad.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
  have hzero := step31_phys_integral_det_grad_zero K hK u hreal
  have hsplit :
      ∫ x : Torus3, Matrix.det (physGradMatR K u x) ∂torus3Haar =
        (∫ x : Torus3, Matrix.det (physStrainMatR K u x) ∂torus3Haar) +
          (1 / 4 : ℝ) *
            ∫ x : Torus3, quadForm3R (physStrainMatR K u x) (physVortVecR K u x) ∂torus3Haar := by
    have hpt : (fun x : Torus3 => Matrix.det (physGradMatR K u x)) =
        fun x : Torus3 => Matrix.det (physStrainMatR K u x) +
          (1 / 4 : ℝ) * quadForm3R (physStrainMatR K u x) (physVortVecR K u x) := funext fun x =>
      (step31_phys_pointwise_betchov_cubic K u hdiv x).1
    rw [hpt, MeasureTheory.integral_add hint_detS (hint_quad.const_mul _),
      MeasureTheory.integral_const_mul]
  rw [hzero] at hsplit
  have hpart1 :
      ∫ x : Torus3, quadForm3R (physStrainMatR K u x) (physVortVecR K u x) ∂torus3Haar =
        -4 * ∫ x : Torus3, Matrix.det (physStrainMatR K u x) ∂torus3Haar := by
    linarith
  refine ⟨hpart1, ?_⟩
  have htr_eq :
      (fun x : Torus3 =>
          Matrix.trace (physStrainMatR K u x * physStrainMatR K u x * physStrainMatR K u x)) =
        fun x : Torus3 => 3 * Matrix.det (physStrainMatR K u x) := funext fun x =>
    (step31_phys_pointwise_betchov_cubic K u hdiv x).2
  rw [htr_eq, MeasureTheory.integral_const_mul, hpart1]
  ring

private lemma re_sq_eq_norm_sq_of_im_zero {z : ℂ} (hz : z.im = 0) : z.re ^ 2 = ‖z‖ ^ 2 := by
  rw [Complex.sq_norm, Complex.normSq_apply, hz]
  ring

/-- **Physical-Space Okubo–Weiss Zero-Mean & Enstrophy–Strain Identity on `Torus3`**:
`∫_{T^3} |ω(x)|^2 dx = 2 ∫_{T^3} ||S(x)||_F^2 dx` and
`∫_{T^3} (½ |ω(x)|^2 - ||S(x)||_F^2) dx = 0`. -/
theorem step31_phys_okubo_weiss_zero_mean (K : Finset (Fin 3 → ℤ))
    (hK : IsSymmetricCutoff K) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hreal : IsRealFourierField K u) (hdiv : IsDivFreeOn K u) :
    (∫ x : Torus3, normSq3R (physVortVecR K u x) ∂torus3Haar =
      2 * ∫ x : Torus3, frobSq3R (physStrainMatR K u x) ∂torus3Haar) ∧
    (∫ x : Torus3, okuboWeissRho (physStrainMatR K u x) (physVortVecR K u x) ∂torus3Haar = 0) := by
  have hvort_comp : ∀ r : Fin 3,
      ∫ x : Torus3, (physVortVecR K u x r) ^ 2 ∂torus3Haar =
        ∑ k ∈ K, ‖fourierVort3 k (u k) r‖ ^ 2 := by
    intro r
    have hpt : (fun x : Torus3 => (physVortVecR K u x r) ^ 2) =
        fun x : Torus3 => ‖trigPoly K (fun k => fourierVort3 k (u k) r) x‖ ^ 2 := funext fun x => by
      exact re_sq_eq_norm_sq_of_im_zero ((step31_real_field_phys_is_real K hK u hreal x).2.2.2 r)
    rw [hpt]
    unfold trigPoly
    rw [step27_parseval_finite_trig_poly]
  have hstrain_comp : ∀ i j : Fin 3,
      ∫ x : Torus3, (physStrainMatR K u x i j) ^ 2 ∂torus3Haar =
        ∑ k ∈ K, ‖fourierStrain3 k (u k) i j‖ ^ 2 := by
    intro i j
    have hpt : (fun x : Torus3 => (physStrainMatR K u x i j) ^ 2) =
        fun x : Torus3 => ‖trigPoly K (fun k => fourierStrain3 k (u k) i j) x‖ ^ 2 := funext fun x => by
      exact re_sq_eq_norm_sq_of_im_zero
        ((step31_real_field_phys_is_real K hK u hreal x).2.2.1 i j)
    rw [hpt]
    unfold trigPoly
    rw [step27_parseval_finite_trig_poly]
  have hvort_int :
      ∫ x : Torus3, normSq3R (physVortVecR K u x) ∂torus3Haar =
        ∑ k ∈ K, ∑ r : Fin 3, ‖fourierVort3 k (u k) r‖ ^ 2 := by
    have hpt : (fun x : Torus3 => normSq3R (physVortVecR K u x)) =
        fun x : Torus3 => ∑ r : Fin 3, (physVortVecR K u x r) ^ 2 := funext fun x => by
      unfold normSq3R dot3R
      simp only [sq]
    have hint_r : ∀ r ∈ (Finset.univ : Finset (Fin 3)),
        MeasureTheory.Integrable (fun x : Torus3 => (physVortVecR K u x r) ^ 2) torus3Haar := fun r _ =>
      ((continuous_physVortVecR K u r).pow 2).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
    rw [hpt, MeasureTheory.integral_finsetSum Finset.univ hint_r]
    simp_rw [hvort_comp]
    exact Finset.sum_comm
  have hstrain_int :
      ∫ x : Torus3, frobSq3R (physStrainMatR K u x) ∂torus3Haar =
        ∑ k ∈ K, ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierStrain3 k (u k) i j‖ ^ 2 := by
    have hint_ij : ∀ i ∈ (Finset.univ : Finset (Fin 3)),
        MeasureTheory.Integrable (fun x : Torus3 => ∑ j : Fin 3, (physStrainMatR K u x i j) ^ 2)
          torus3Haar := fun i _ =>
      (continuous_finsetSum Finset.univ fun j _ => (continuous_physStrainMatR K u i j).pow 2)
        |>.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
    have hint_j : ∀ i j : Fin 3,
        MeasureTheory.Integrable (fun x : Torus3 => (physStrainMatR K u x i j) ^ 2) torus3Haar := fun i j =>
      ((continuous_physStrainMatR K u i j).pow 2).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
    unfold frobSq3R
    rw [MeasureTheory.integral_finsetSum Finset.univ hint_ij]
    have hswap :
        ∑ i : Fin 3, ∫ x : Torus3, ∑ j : Fin 3, (physStrainMatR K u x i j) ^ 2 ∂torus3Haar =
          ∑ i : Fin 3, ∑ j : Fin 3, ∑ k ∈ K, ‖fourierStrain3 k (u k) i j‖ ^ 2 := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [MeasureTheory.integral_finsetSum Finset.univ fun j _ => hint_j i j]
      exact Finset.sum_congr rfl fun j _ => hstrain_comp i j
    rw [hswap]
    simp_rw [Finset.sum_comm (s := Finset.univ) (t := K)]
  have hpart1 :
      ∫ x : Torus3, normSq3R (physVortVecR K u x) ∂torus3Haar =
        2 * ∫ x : Torus3, frobSq3R (physStrainMatR K u x) ∂torus3Haar := by
    rw [hvort_int, hstrain_int, Finset.mul_sum]
    refine Finset.sum_congr rfl fun k hk => ?_
    exact (step28_mode_enstrophy_eq_two_strain_eq_grad k (u k) (hdiv k hk)).2
  refine ⟨hpart1, ?_⟩
  have hcont_w : Continuous (fun x : Torus3 => normSq3R (physVortVecR K u x)) := by
    unfold normSq3R dot3R
    exact continuous_finsetSum Finset.univ fun r _ =>
      (continuous_physVortVecR K u r).mul (continuous_physVortVecR K u r)
  have hcont_S : Continuous (fun x : Torus3 => frobSq3R (physStrainMatR K u x)) := by
    unfold frobSq3R
    exact continuous_finsetSum Finset.univ fun i _ =>
      continuous_finsetSum Finset.univ fun j _ => (continuous_physStrainMatR K u i j).pow 2
  have hint_w : MeasureTheory.Integrable (fun x : Torus3 => normSq3R (physVortVecR K u x)) torus3Haar :=
    hcont_w.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
  have hint_S : MeasureTheory.Integrable (fun x : Torus3 => frobSq3R (physStrainMatR K u x)) torus3Haar :=
    hcont_S.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
  unfold okuboWeissRho
  rw [MeasureTheory.integral_sub (hint_w.const_mul _) hint_S, MeasureTheory.integral_const_mul,
    hpart1]
  linarith

end NavierStokesContinuum
