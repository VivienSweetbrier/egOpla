module

public import NavierStokesContinuum.FourierBasisTorus3

/-!
# Step 28 (`NavierStokesContinuum.InfiniteRieszSobolevBiotSavart`)
Infinite-dimensional continuum fluid-dynamics operators and exact isometries on
`Torus3 = Fin 3 → AddCircle 1`:
1. `rieszOp3L2` — bounded `L^2(T^3)` Riesz pressure-Hessian multiplier & exact `(2/3)` isometry
   (`step28_infinite_L2_riesz_plancherel_isometry`).
2. `sobolevNormSq` — all-orders Sobolev `H^s(T^3)` Riesz–Plancherel isometry
   (`step28_sobolev_Hs_riesz_plancherel_identity`).
3. `lerayOp3L2` — infinite-dimensional continuum Leray–Helmholtz divergence-free projector
   (symmetric, idempotent, divergence-free on nonzero modes, `L^2` contraction).
4. 3D Biot–Savart mode inversion (`step28_biot_savart_mode_inversion`), infinite-dimensional
   `Enstrophy = 2 * Strain = ‖∇u‖_{L^2}^2` (`step28_infinite_enstrophy_eq_two_strain_eq_H1`),
   and infinite-dimensional `L^2(T^3)` Pressure-Hessian Orthogonality
   (`step28_infinite_L2_pressure_hessian_orthogonality`).

`probabilistic_structural` (standard Lean classical axioms; 0 `sorryAx`, 0 custom axioms).
-/

@[expose] public section

noncomputable section

open scoped ENNReal ComplexConjugate InnerProductSpace

namespace NavierStokesContinuum

/-- Cast integer wavevector `k : Fin 3 → ℤ` to `Vec3R`. -/
def kVec (k : Fin 3 → ℤ) : Vec3R := fun r => (k r : ℝ)

private lemma kVec_ne_zero_of_ne_zero {k : Fin 3 → ℤ} (hk : k ≠ 0) : kVec k ≠ 0 := by
  intro hz
  apply hk
  funext r
  have hr : (k r : ℝ) = 0 := congr_fun hz r
  exact Int.cast_eq_zero.mp hr

private lemma tsum_fin3 {α : Type*} [AddCommMonoid α] [TopologicalSpace α]
    [T2Space α] [ContinuousAdd α]
    (f : Fin 3 → (Fin 3 → ℤ) → α) (hf : ∀ i : Fin 3, Summable (f i)) :
    (∑ i : Fin 3, ∑' k : Fin 3 → ℤ, f i k) = ∑' k : Fin 3 → ℤ, ∑ i : Fin 3, f i k := by
  simp only [Fin.sum_univ_three]
  rw [← (hf 0).tsum_add (hf 1), ← ((hf 0).add (hf 1)).tsum_add (hf 2)]

private lemma tsum_fin3_fin3 {α : Type*} [AddCommMonoid α] [TopologicalSpace α]
    [T2Space α] [ContinuousAdd α]
    (f : Fin 3 → Fin 3 → (Fin 3 → ℤ) → α) (hf : ∀ i j : Fin 3, Summable (f i j)) :
    (∑ i : Fin 3, ∑ j : Fin 3, ∑' k : Fin 3 → ℤ, f i j k) =
      ∑' k : Fin 3 → ℤ, ∑ i : Fin 3, ∑ j : Fin 3, f i j k := by
  have hinner : ∀ i : Fin 3,
      (∑ j : Fin 3, ∑' k : Fin 3 → ℤ, f i j k) = ∑' k : Fin 3 → ℤ, ∑ j : Fin 3, f i j k :=
    fun i => tsum_fin3 (f i) (hf i)
  rw [Finset.sum_congr rfl fun i _ => hinner i]
  refine tsum_fin3 (fun i k => ∑ j : Fin 3, f i j k) fun i => ?_
  simp only [Fin.sum_univ_three]
  exact ((hf i 0).add (hf i 1)).add (hf i 2)

/-- Complexified Fourier multiplier symbol for the `(i, j)` trace-free Riesz pressure Hessian. -/
def rieszMult (i j : Fin 3) (k : Fin 3 → ℤ) : ℂ :=
  if k = 0 then 0 else ((rieszSymbol3R (kVec k) i j : ℝ) : ℂ)

lemma rieszMult_norm_le_one (i j : Fin 3) (k : Fin 3 → ℤ) :
    ‖rieszMult i j k‖ ≤ 1 := by
  by_cases hk : k = 0
  · simp [rieszMult, hk]
  · simp only [rieszMult, hk, ↓reduceIte, Complex.norm_real, Real.norm_eq_abs]
    have hsq_le : (rieszSymbol3R (kVec k) i j) ^ 2 ≤ frobSq3R (rieszSymbol3R (kVec k)) := by
      unfold frobSq3R
      refine le_trans (Finset.single_le_sum (fun _ _ => sq_nonneg _) (Finset.mem_univ j)) ?_
      exact Finset.single_le_sum
        (fun a _ => Finset.sum_nonneg fun b _ => sq_nonneg _) (Finset.mem_univ i)
    rw [step27_riesz_symbol_frob_sq (kVec_ne_zero_of_ne_zero hk)] at hsq_le
    exact abs_le.mpr ⟨by nlinarith, by nlinarith⟩

/-- Bounded infinite-dimensional `L^2(Torus3)` Riesz operator sending `ρ` to `Π_{ij}`. -/
def rieszOp3L2 (i j : Fin 3) (ρ : MeasureTheory.Lp ℂ 2 torus3Haar) :
    MeasureTheory.Lp ℂ 2 torus3Haar :=
  fourierMultiplierL2 (rieszMult i j) 1 zero_le_one (rieszMult_norm_le_one i j) ρ

/-- **Infinite-Dimensional `L^2(T^3)` Riesz–Plancherel Pressure Isometry**:
for any mean-zero `ρ ∈ Lp ℂ 2 torus3Haar`, `∑_{i,j} ‖Π_{ij}‖_{L^2}^2 = (2/3) ‖ρ‖_{L^2}^2`. -/
theorem step28_infinite_L2_riesz_plancherel_isometry
    (ρ : MeasureTheory.Lp ℂ 2 torus3Haar) (hmean : fourierBasis3.repr ρ 0 = 0) :
    ∑ i : Fin 3, ∑ j : Fin 3, ‖rieszOp3L2 i j ρ‖ ^ 2 = (2 / 3 : ℝ) * ‖ρ‖ ^ 2 := by
  have hterm : ∀ i j : Fin 3,
      ‖rieszOp3L2 i j ρ‖ ^ 2 =
        ∑' k : Fin 3 → ℤ, ‖rieszMult i j k * fourierBasis3.repr ρ k‖ ^ 2 := by
    intro i j
    rw [← step28_fourierBasis3_parseval_sq]
    refine tsum_congr fun k => ?_
    unfold rieszOp3L2
    rw [step28_fourierMultiplierL2_repr]
  have hsum : ∀ i j : Fin 3,
      Summable (fun k : Fin 3 → ℤ => ‖rieszMult i j k * fourierBasis3.repr ρ k‖ ^ 2) := by
    intro i j
    refine Summable.of_nonneg_of_le (fun _ => sq_nonneg _) ?_
      (step28_fourierBasis3_summable_norm_sq ρ)
    intro k
    rw [norm_mul, mul_pow]
    have h1 : ‖rieszMult i j k‖ ^ 2 ≤ 1 := by
      have h := rieszMult_norm_le_one i j k
      nlinarith [norm_nonneg (rieszMult i j k)]
    nlinarith [sq_nonneg ‖fourierBasis3.repr ρ k‖]
  rw [Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => hterm i j]
  rw [tsum_fin3_fin3 (fun i j k => ‖rieszMult i j k * fourierBasis3.repr ρ k‖ ^ 2) hsum]
  rw [← step28_fourierBasis3_parseval_sq ρ, ← tsum_mul_left]
  refine tsum_congr fun k => ?_
  by_cases hk : k = 0
  · subst hk
    simp [hmean]
  · have hk_ne : kVec k ≠ 0 := kVec_ne_zero_of_ne_zero hk
    have hmult : ∀ i j : Fin 3,
        ‖rieszMult i j k * fourierBasis3.repr ρ k‖ ^ 2 =
          (rieszSymbol3R (kVec k) i j) ^ 2 * ‖fourierBasis3.repr ρ k‖ ^ 2 := by
      intro i j
      simp [rieszMult, hk, mul_pow]
    rw [Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => hmult i j]
    have hfac :
        (∑ i : Fin 3, ∑ j : Fin 3, (rieszSymbol3R (kVec k) i j) ^ 2 * ‖fourierBasis3.repr ρ k‖ ^ 2) =
          frobSq3R (rieszSymbol3R (kVec k)) * ‖fourierBasis3.repr ρ k‖ ^ 2 := by
      unfold frobSq3R
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_mul]
    rw [hfac, step27_riesz_symbol_frob_sq hk_ne]

/-- Sobolev weight `(1 + |k|^2)^s` on `Torus3`. -/
def sobolevWeight (s : ℝ) (k : Fin 3 → ℤ) : ℝ :=
  (1 + normSq3R (kVec k)) ^ s

private lemma sobolevWeight_nonneg (s : ℝ) (k : Fin 3 → ℤ) : 0 ≤ sobolevWeight s k := by
  unfold sobolevWeight
  have hnn : 0 ≤ 1 + normSq3R (kVec k) := by
    have := step27_normSq3R_nonneg (kVec k)
    linarith
  exact Real.rpow_nonneg hnn s

/-- Squared Sobolev `H^s(Torus3)` norm on Fourier mode sequences. -/
def sobolevNormSq (s : ℝ) (c : (Fin 3 → ℤ) → ℂ) : ℝ :=
  ∑' k : Fin 3 → ℤ, sobolevWeight s k * ‖c k‖ ^ 2

/-- **All-Orders Sobolev `H^s(T^3)` Riesz–Plancherel Isometry**:
for every `s : ℝ` and mean-zero `ρ_hat ∈ H^s(T^3)`,
`∑_{i,j} ‖Π_{ij}‖_{H^s}^2 = (2/3) ‖ρ‖_{H^s}^2`. -/
theorem step28_sobolev_Hs_riesz_plancherel_identity (s : ℝ)
    (ρ_hat : (Fin 3 → ℤ) → ℂ) (hmean : ρ_hat 0 = 0)
    (hHs : Summable (fun k : Fin 3 → ℤ => sobolevWeight s k * ‖ρ_hat k‖ ^ 2)) :
    ∑ i : Fin 3, ∑ j : Fin 3, sobolevNormSq s (fun k => rieszMult i j k * ρ_hat k) =
      (2 / 3 : ℝ) * sobolevNormSq s ρ_hat := by
  unfold sobolevNormSq
  have hsum : ∀ i j : Fin 3,
      Summable (fun k : Fin 3 → ℤ => sobolevWeight s k * ‖rieszMult i j k * ρ_hat k‖ ^ 2) := by
    intro i j
    refine Summable.of_nonneg_of_le
      (fun k => mul_nonneg (sobolevWeight_nonneg s k) (sq_nonneg _)) ?_ hHs
    intro k
    refine mul_le_mul_of_nonneg_left ?_ (sobolevWeight_nonneg s k)
    rw [norm_mul, mul_pow]
    have h1 : ‖rieszMult i j k‖ ^ 2 ≤ 1 := by
      have h := rieszMult_norm_le_one i j k
      nlinarith [norm_nonneg (rieszMult i j k)]
    nlinarith [sq_nonneg ‖ρ_hat k‖]
  rw [tsum_fin3_fin3 (fun i j k => sobolevWeight s k * ‖rieszMult i j k * ρ_hat k‖ ^ 2) hsum]
  rw [← tsum_mul_left]
  refine tsum_congr fun k => ?_
  by_cases hk : k = 0
  · subst hk
    simp [hmean]
  · have hk_ne : kVec k ≠ 0 := kVec_ne_zero_of_ne_zero hk
    have hmult : ∀ i j : Fin 3,
        sobolevWeight s k * ‖rieszMult i j k * ρ_hat k‖ ^ 2 =
          (rieszSymbol3R (kVec k) i j) ^ 2 * (sobolevWeight s k * ‖ρ_hat k‖ ^ 2) := by
      intro i j
      simp only [rieszMult, hk, ↓reduceIte, norm_mul, Complex.norm_real, mul_pow,
        Real.norm_eq_abs, sq_abs]
      ring
    rw [Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => hmult i j]
    have hfac :
        (∑ i : Fin 3, ∑ j : Fin 3,
            (rieszSymbol3R (kVec k) i j) ^ 2 * (sobolevWeight s k * ‖ρ_hat k‖ ^ 2)) =
          frobSq3R (rieszSymbol3R (kVec k)) * (sobolevWeight s k * ‖ρ_hat k‖ ^ 2) := by
      unfold frobSq3R
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_mul]
    rw [hfac, step27_riesz_symbol_frob_sq hk_ne]

/-- Fourier symbol of the 3D Leray–Helmholtz projection `P(k) = I - (k k^T)/|k|^2`. -/
def leraySymbol3R (k : Vec3R) : Mat3R :=
  Matrix.of fun i j => (if i = j then (1 : ℝ) else 0) - (k i * k j) / normSq3R k

/-- The Leray symbol `P(k)` is symmetric, idempotent (`P(k)^2 = P(k)`), and
orthogonal to `k` (`P(k) k = 0`) for every `k ≠ 0`. -/
theorem step28_leraySymbol3R_sym_idempotent_divfree {k : Vec3R} (hk : k ≠ 0) :
    IsSym3R (leraySymbol3R k) ∧
      (leraySymbol3R k * leraySymbol3R k = leraySymbol3R k) ∧
      (∀ i : Fin 3, ∑ j : Fin 3, leraySymbol3R k i j * k j = 0) := by
  have hpos : normSq3R k ≠ 0 := ne_of_gt (step27_normSq3R_pos_of_ne_zero hk)
  refine ⟨?_, ?_, ?_⟩
  · ext i j
    simp only [Matrix.transpose_apply, leraySymbol3R, Matrix.of_apply]
    by_cases hij : i = j
    · subst hij; simp
    · simp [hij, Ne.symm hij, mul_comm]
  · ext i j
    rw [Matrix.mul_apply, Fin.sum_univ_three]
    simp only [leraySymbol3R, Matrix.of_apply]
    fin_cases i <;> fin_cases j <;>
      · simp only [Fin.ext_iff, Fin.val_zero, Fin.val_one, Fin.val_two]
        norm_num
        field_simp [hpos]
        unfold normSq3R dot3R
        simp only [Fin.sum_univ_three]
        ring
  · intro i
    rw [Fin.sum_univ_three]
    simp only [leraySymbol3R, Matrix.of_apply]
    fin_cases i <;>
      · simp only [Fin.ext_iff, Fin.val_zero, Fin.val_one, Fin.val_two]
        norm_num
        field_simp [hpos]
        unfold normSq3R dot3R
        simp only [Fin.sum_univ_three]
        ring

/-- Pointwise Pythagorean `ℂ^3` contraction of the Leray symbol:
`‖P(k) v‖^2 ≤ ‖v‖^2` for every `k ≠ 0` and `v : Fin 3 → ℂ`. -/
theorem step28_leraySymbol3R_complex_contraction {k : Vec3R} (hk : k ≠ 0)
    (v : Fin 3 → ℂ) :
    ∑ i : Fin 3, ‖∑ j : Fin 3, ((leraySymbol3R k i j : ℝ) : ℂ) * v j‖ ^ 2 ≤
      ∑ i : Fin 3, ‖v i‖ ^ 2 := by
  have hpos_strict : 0 < normSq3R k := step27_normSq3R_pos_of_ne_zero hk
  have hpos : normSq3R k ≠ 0 := ne_of_gt hpos_strict
  have hpyth :
      ∑ i : Fin 3, Complex.normSq (∑ j : Fin 3, ((leraySymbol3R k i j : ℝ) : ℂ) * v j) +
          Complex.normSq (∑ j : Fin 3, (k j : ℂ) * v j) / normSq3R k =
        ∑ i : Fin 3, Complex.normSq (v i) := by
    simp only [Fin.sum_univ_three, Complex.normSq_apply, leraySymbol3R, Matrix.of_apply,
      Complex.add_re, Complex.add_im, Complex.mul_re, Complex.mul_im,
      Complex.ofReal_re, Complex.ofReal_im, Fin.reduceEq, ↓reduceIte,
      zero_mul, sub_zero, add_zero]
    field_simp [hpos]
    unfold normSq3R dot3R
    simp only [Fin.sum_univ_three]
    ring
  have hnn : 0 ≤ Complex.normSq (∑ j : Fin 3, (k j : ℂ) * v j) / normSq3R k :=
    div_nonneg (Complex.normSq_nonneg _) hpos_strict.le
  simp_rw [Complex.normSq_eq_norm_sq] at hpyth hnn
  linarith

private lemma leray_coeff_summable (u : Fin 3 → MeasureTheory.Lp ℂ 2 torus3Haar) :
    Summable (fun k : Fin 3 → ℤ => ∑ r : Fin 3, ‖fourierBasis3.repr (u r) k‖ ^ 2) := by
  simp only [Fin.sum_univ_three]
  exact ((step28_fourierBasis3_summable_norm_sq (u 0)).add
    (step28_fourierBasis3_summable_norm_sq (u 1))).add
    (step28_fourierBasis3_summable_norm_sq (u 2))

lemma leray_coeff_memℓp (u : Fin 3 → MeasureTheory.Lp ℂ 2 torus3Haar) (i : Fin 3) :
    Memℓp
      (fun k : Fin 3 → ℤ =>
        if k = 0 then fourierBasis3.repr (u i) 0
        else ∑ j : Fin 3, ((leraySymbol3R (kVec k) i j : ℝ) : ℂ) * fourierBasis3.repr (u j) k)
      2 := by
  rw [memℓp_gen_iff (by norm_num : (0 : ℝ) < (2 : ℝ≥0∞).toReal)]
  simp only [ENNReal.toReal_ofNat, Real.rpow_two]
  refine Summable.of_nonneg_of_le (fun _ => sq_nonneg _) ?_ (leray_coeff_summable u)
  intro k
  by_cases hk : k = 0
  · simp only [hk, ↓reduceIte]
    exact Finset.single_le_sum (fun r _ => sq_nonneg ‖fourierBasis3.repr (u r) 0‖)
      (Finset.mem_univ i)
  · simp only [hk, ↓reduceIte]
    have hle1 :
        ‖∑ j : Fin 3, ((leraySymbol3R (kVec k) i j : ℝ) : ℂ) * fourierBasis3.repr (u j) k‖ ^ 2 ≤
          ∑ r : Fin 3, ‖∑ j : Fin 3,
            ((leraySymbol3R (kVec k) r j : ℝ) : ℂ) * fourierBasis3.repr (u j) k‖ ^ 2 :=
      Finset.single_le_sum
        (fun r _ => sq_nonneg ‖∑ j : Fin 3,
          ((leraySymbol3R (kVec k) r j : ℝ) : ℂ) * fourierBasis3.repr (u j) k‖)
        (Finset.mem_univ i)
    have hle2 := step28_leraySymbol3R_complex_contraction (kVec_ne_zero_of_ne_zero hk)
      (fun j => fourierBasis3.repr (u j) k)
    exact le_trans hle1 hle2

/-- Infinite-dimensional continuum Leray–Helmholtz projector on `(Lp ℂ 2 torus3Haar)^3`. -/
def lerayOp3L2 (u : Fin 3 → MeasureTheory.Lp ℂ 2 torus3Haar) (i : Fin 3) :
    MeasureTheory.Lp ℂ 2 torus3Haar :=
  fourierBasis3.repr.symm
    ⟨fun k =>
      if k = 0 then fourierBasis3.repr (u i) 0
      else ∑ j : Fin 3, ((leraySymbol3R (kVec k) i j : ℝ) : ℂ) * fourierBasis3.repr (u j) k,
      leray_coeff_memℓp u i⟩

@[simp]
lemma lerayOp3L2_repr (u : Fin 3 → MeasureTheory.Lp ℂ 2 torus3Haar) (i : Fin 3)
    (k : Fin 3 → ℤ) :
    fourierBasis3.repr (lerayOp3L2 u i) k =
      if k = 0 then fourierBasis3.repr (u i) 0
      else ∑ j : Fin 3, ((leraySymbol3R (kVec k) i j : ℝ) : ℂ) * fourierBasis3.repr (u j) k := by
  unfold lerayOp3L2
  rw [fourierBasis3.repr.apply_symm_apply]

/-- Continuum Leray–Helmholtz projector is idempotent (`ℙ (ℙ u) = ℙ u`). -/
theorem step28_lerayOp3L2_idempotent (u : Fin 3 → MeasureTheory.Lp ℂ 2 torus3Haar) :
    lerayOp3L2 (lerayOp3L2 u) = lerayOp3L2 u := by
  funext i
  apply fourierBasis3.repr.injective
  ext k
  by_cases hk : k = 0
  · simp [hk]
  · simp only [lerayOp3L2_repr, hk, ↓reduceIte]
    have hmul :
        ∑ j : Fin 3, ((leraySymbol3R (kVec k) i j : ℝ) : ℂ) *
            ∑ m : Fin 3, ((leraySymbol3R (kVec k) j m : ℝ) : ℂ) * fourierBasis3.repr (u m) k =
          ∑ m : Fin 3,
            (∑ j : Fin 3, ((leraySymbol3R (kVec k) i j : ℝ) : ℂ) *
              ((leraySymbol3R (kVec k) j m : ℝ) : ℂ)) * fourierBasis3.repr (u m) k := by
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun m _ => ?_
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hmul]
    refine Finset.sum_congr rfl fun m _ => ?_
    have hidem := (step28_leraySymbol3R_sym_idempotent_divfree (kVec_ne_zero_of_ne_zero hk)).2.1
    have hij := congr_fun (congr_fun hidem i) m
    rw [Matrix.mul_apply] at hij
    have hcast :
        (∑ j : Fin 3, ((leraySymbol3R (kVec k) i j : ℝ) : ℂ) *
            ((leraySymbol3R (kVec k) j m : ℝ) : ℂ)) =
          ((leraySymbol3R (kVec k) i m : ℝ) : ℂ) := by
      rw [← hij]
      push_cast
      rfl
    rw [hcast]

/-- Every nonzero Fourier mode of `lerayOp3L2 u` is exactly divergence-free. -/
theorem step28_lerayOp3L2_div_free (u : Fin 3 → MeasureTheory.Lp ℂ 2 torus3Haar)
    (k : Fin 3 → ℤ) (hk : k ≠ 0) :
    ∑ r : Fin 3, ((k r : ℤ) : ℂ) * fourierBasis3.repr (lerayOp3L2 u r) k = 0 := by
  simp only [lerayOp3L2_repr, hk, ↓reduceIte]
  have hswap :
      ∑ r : Fin 3, ((k r : ℤ) : ℂ) *
          ∑ j : Fin 3, ((leraySymbol3R (kVec k) r j : ℝ) : ℂ) * fourierBasis3.repr (u j) k =
        ∑ j : Fin 3,
          (∑ r : Fin 3, ((leraySymbol3R (kVec k) j r : ℝ) : ℂ) * ((k r : ℤ) : ℂ)) *
            fourierBasis3.repr (u j) k := by
    have hsym := (step28_leraySymbol3R_sym_idempotent_divfree (kVec_ne_zero_of_ne_zero hk)).1
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun r _ => ?_
    have hsym_rj : leraySymbol3R (kVec k) r j = leraySymbol3R (kVec k) j r := by
      have := congr_fun (congr_fun hsym j) r
      simpa [Matrix.transpose_apply] using this
    rw [hsym_rj]
    ring
  rw [hswap]
  refine Finset.sum_eq_zero fun j _ => ?_
  have hdiv := (step28_leraySymbol3R_sym_idempotent_divfree (kVec_ne_zero_of_ne_zero hk)).2.2 j
  have hcast :
      (∑ r : Fin 3, ((leraySymbol3R (kVec k) j r : ℝ) : ℂ) * ((k r : ℤ) : ℂ)) = 0 := by
    have h0 : ((∑ r : Fin 3, leraySymbol3R (kVec k) j r * kVec k r : ℝ) : ℂ) = 0 := by
      rw [hdiv, Complex.ofReal_zero]
    rw [← h0]
    unfold kVec
    push_cast
    rfl
  rw [hcast, zero_mul]

/-- The continuum Leray–Helmholtz projector is an `L^2(T^3)` contraction:
`‖ℙ u‖_{L^2}^2 ≤ ‖u‖_{L^2}^2`. -/
theorem step28_lerayOp3L2_L2_contraction (u : Fin 3 → MeasureTheory.Lp ℂ 2 torus3Haar) :
    ∑ r : Fin 3, ‖lerayOp3L2 u r‖ ^ 2 ≤ ∑ r : Fin 3, ‖u r‖ ^ 2 := by
  have hleft : ∀ r : Fin 3,
      ‖lerayOp3L2 u r‖ ^ 2 = ∑' k : Fin 3 → ℤ, ‖fourierBasis3.repr (lerayOp3L2 u r) k‖ ^ 2 :=
    fun r => (step28_fourierBasis3_parseval_sq (lerayOp3L2 u r)).symm
  have hright : ∀ r : Fin 3,
      ‖u r‖ ^ 2 = ∑' k : Fin 3 → ℤ, ‖fourierBasis3.repr (u r) k‖ ^ 2 :=
    fun r => (step28_fourierBasis3_parseval_sq (u r)).symm
  rw [Finset.sum_congr rfl fun r _ => hleft r, Finset.sum_congr rfl fun r _ => hright r]
  rw [tsum_fin3 (fun r k => ‖fourierBasis3.repr (lerayOp3L2 u r) k‖ ^ 2)
    (fun r => step28_fourierBasis3_summable_norm_sq (lerayOp3L2 u r))]
  rw [tsum_fin3 (fun r k => ‖fourierBasis3.repr (u r) k‖ ^ 2)
    (fun r => step28_fourierBasis3_summable_norm_sq (u r))]
  refine Summable.tsum_le_tsum ?_ ?_ (leray_coeff_summable u)
  · intro k
    by_cases hk : k = 0
    · simp [hk]
    · simp only [lerayOp3L2_repr, hk, ↓reduceIte]
      exact step28_leraySymbol3R_complex_contraction (kVec_ne_zero_of_ne_zero hk)
        (fun j => fourierBasis3.repr (u j) k)
  · simp only [Fin.sum_univ_three]
    exact ((step28_fourierBasis3_summable_norm_sq (lerayOp3L2 u 0)).add
      (step28_fourierBasis3_summable_norm_sq (lerayOp3L2 u 1))).add
      (step28_fourierBasis3_summable_norm_sq (lerayOp3L2 u 2))

/-- 3D complex cross product `a × b`. -/
def cross3C (a b : Fin 3 → ℂ) : Fin 3 → ℂ :=
  ![a 1 * b 2 - a 2 * b 1, a 2 * b 0 - a 0 * b 2, a 0 * b 1 - a 1 * b 0]

/-- Exact unit-torus Fourier velocity gradient symbol `2π i k_j u_i`. -/
def fourierGrad3 (k : Fin 3 → ℤ) (u : Fin 3 → ℂ) (i j : Fin 3) : ℂ :=
  ((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k j : ℤ) : ℂ) * u i

/-- Exact unit-torus Fourier symmetric strain symbol `π i (k_j u_i + k_i u_j)`. -/
def fourierStrain3 (k : Fin 3 → ℤ) (u : Fin 3 → ℂ) (i j : Fin 3) : ℂ :=
  ((Real.pi : ℝ) : ℂ) * Complex.I * (((k j : ℤ) : ℂ) * u i + ((k i : ℤ) : ℂ) * u j)

/-- Exact unit-torus Fourier vorticity symbol `ω_hat = 2π i (k × u)`. -/
def fourierVort3 (k : Fin 3 → ℤ) (u : Fin 3 → ℂ) : Fin 3 → ℂ :=
  fun r => ((2 * Real.pi : ℝ) : ℂ) * Complex.I * cross3C (fun j => ((k j : ℤ) : ℂ)) u r

/-- **3D Continuum Biot–Savart Inversion**:
for every `k ≠ 0` and divergence-free `u`, `u = (i / (2π |k|^2)) k × ω_hat`. -/
theorem step28_biot_savart_mode_inversion (k : Fin 3 → ℤ) (hk : k ≠ 0) (u : Fin 3 → ℂ)
    (hdiv : ∑ r : Fin 3, ((k r : ℤ) : ℂ) * u r = 0) :
    ∀ r : Fin 3,
      (Complex.I / (((2 * Real.pi : ℝ) : ℂ) * ((normSq3R (kVec k) : ℝ) : ℂ))) *
          cross3C (fun j => ((k j : ℤ) : ℂ)) (fourierVort3 k u) r =
        u r := by
  have hpi : ((2 * Real.pi : ℝ) : ℂ) ≠ 0 := by
    rw [Ne, Complex.ofReal_eq_zero]
    exact mul_ne_zero two_ne_zero Real.pi_ne_zero
  have hnorm_pos : 0 < normSq3R (kVec k) := step27_normSq3R_pos_of_ne_zero (kVec_ne_zero_of_ne_zero hk)
  have hnorm_ne : ((normSq3R (kVec k) : ℝ) : ℂ) ≠ 0 := by
    rw [Ne, Complex.ofReal_eq_zero]
    exact ne_of_gt hnorm_pos
  have hdiv' : ((k 0 : ℤ) : ℂ) * u 0 + ((k 1 : ℤ) : ℂ) * u 1 + ((k 2 : ℤ) : ℂ) * u 2 = 0 := by
    rwa [Fin.sum_univ_three] at hdiv
  have hnorm_eq : ((normSq3R (kVec k) : ℝ) : ℂ) =
      ((k 0 : ℤ) : ℂ) ^ 2 + ((k 1 : ℤ) : ℂ) ^ 2 + ((k 2 : ℤ) : ℂ) ^ 2 := by
    unfold normSq3R dot3R kVec
    rw [Fin.sum_univ_three]
    push_cast
    ring
  intro r
  have halg :
      Complex.I * cross3C (fun j => ((k j : ℤ) : ℂ)) (fourierVort3 k u) r =
        ((2 * Real.pi : ℝ) : ℂ) *
          ((((k 0 : ℤ) : ℂ) ^ 2 + ((k 1 : ℤ) : ℂ) ^ 2 + ((k 2 : ℤ) : ℂ) ^ 2) * u r -
            ((k r : ℤ) : ℂ) *
              (((k 0 : ℤ) : ℂ) * u 0 + ((k 1 : ℤ) : ℂ) * u 1 + ((k 2 : ℤ) : ℂ) * u 2)) := by
    fin_cases r <;>
      · simp only [fourierVort3, cross3C, Matrix.cons_val_zero, Matrix.cons_val_one, Fin.isValue]
        dsimp
        ring_nf
        rw [Complex.I_sq]
        ring
  rw [hdiv', mul_zero, sub_zero, ← hnorm_eq] at halg
  rw [div_mul_eq_mul_div, halg, ← mul_assoc]
  exact mul_div_cancel_left₀ (u r) (mul_ne_zero hpi hnorm_ne)

/-- Mode-by-mode divergence-free identity: `|∇_k u|^2 = |ω_k|^2 = 2 |S_k|^2`. -/
theorem step28_mode_enstrophy_eq_two_strain_eq_grad (k : Fin 3 → ℤ) (u : Fin 3 → ℂ)
    (hdiv : ∑ r : Fin 3, ((k r : ℤ) : ℂ) * u r = 0) :
    (∑ i : Fin 3, ∑ j : Fin 3, ‖fourierGrad3 k u i j‖ ^ 2 =
        ∑ r : Fin 3, ‖fourierVort3 k u r‖ ^ 2) ∧
      (∑ r : Fin 3, ‖fourierVort3 k u r‖ ^ 2 =
        2 * ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierStrain3 k u i j‖ ^ 2) := by
  have hdiv_re : (k 0 : ℝ) * (u 0).re + (k 1 : ℝ) * (u 1).re + (k 2 : ℝ) * (u 2).re = 0 := by
    have h := congrArg Complex.re hdiv
    simp only [Fin.sum_univ_three, Complex.add_re, Complex.mul_re, Complex.intCast_re,
      Complex.intCast_im, zero_mul, sub_zero, Complex.zero_re] at h
    exact h
  have hdiv_im : (k 0 : ℝ) * (u 0).im + (k 1 : ℝ) * (u 1).im + (k 2 : ℝ) * (u 2).im = 0 := by
    have h := congrArg Complex.im hdiv
    simp only [Fin.sum_univ_three, Complex.add_im, Complex.mul_im, Complex.intCast_re,
      Complex.intCast_im, zero_mul, add_zero, Complex.zero_im] at h
    exact h
  have hgrad_vort :
      ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierGrad3 k u i j‖ ^ 2 -
          ∑ r : Fin 3, ‖fourierVort3 k u r‖ ^ 2 =
        4 * Real.pi ^ 2 *
          (((k 0 : ℝ) * (u 0).re + (k 1 : ℝ) * (u 1).re + (k 2 : ℝ) * (u 2).re) ^ 2 +
            ((k 0 : ℝ) * (u 0).im + (k 1 : ℝ) * (u 1).im + (k 2 : ℝ) * (u 2).im) ^ 2) := by
    simp only [Complex.sq_norm, Complex.normSq_apply, Fin.sum_univ_three, fourierGrad3, fourierVort3,
      cross3C, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val,
      Complex.sub_re, Complex.sub_im, Complex.mul_re, Complex.mul_im,
      Complex.ofReal_re, Complex.ofReal_im, Complex.intCast_re, Complex.intCast_im,
      Complex.I_re, Complex.I_im, zero_mul, mul_zero, mul_one,
      sub_zero, zero_sub, add_zero, zero_add]
    ring
  have hvort_strain :
      2 * ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierStrain3 k u i j‖ ^ 2 -
          ∑ r : Fin 3, ‖fourierVort3 k u r‖ ^ 2 =
        8 * Real.pi ^ 2 *
          (((k 0 : ℝ) * (u 0).re + (k 1 : ℝ) * (u 1).re + (k 2 : ℝ) * (u 2).re) ^ 2 +
            ((k 0 : ℝ) * (u 0).im + (k 1 : ℝ) * (u 1).im + (k 2 : ℝ) * (u 2).im) ^ 2) := by
    simp only [Complex.sq_norm, Complex.normSq_apply, Fin.sum_univ_three, fourierStrain3, fourierVort3,
      cross3C, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val,
      Complex.add_re, Complex.add_im, Complex.sub_re, Complex.sub_im,
      Complex.mul_re, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im,
      Complex.intCast_re, Complex.intCast_im, Complex.I_re, Complex.I_im,
      zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
    ring
  rw [hdiv_re, hdiv_im] at hgrad_vort hvort_strain
  constructor <;> linarith

/-- **Infinite-Dimensional Enstrophy = 2 × Strain = `Ḣ^1(T^3)`**:
for any divergence-free velocity Fourier spectrum `u_hat`, total `L^2` gradient norm
equals total `L^2` vorticity norm equals `2` times total `L^2` symmetric strain norm. -/
theorem step28_infinite_enstrophy_eq_two_strain_eq_H1
    (u_hat : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hdiv : ∀ k : Fin 3 → ℤ, ∑ r : Fin 3, ((k r : ℤ) : ℂ) * u_hat k r = 0) :
    (∑' k : Fin 3 → ℤ, ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierGrad3 k (u_hat k) i j‖ ^ 2 =
        ∑' k : Fin 3 → ℤ, ∑ r : Fin 3, ‖fourierVort3 k (u_hat k) r‖ ^ 2) ∧
      (∑' k : Fin 3 → ℤ, ∑ r : Fin 3, ‖fourierVort3 k (u_hat k) r‖ ^ 2 =
        2 * ∑' k : Fin 3 → ℤ, ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierStrain3 k (u_hat k) i j‖ ^ 2) := by
  constructor
  · refine tsum_congr fun k => (step28_mode_enstrophy_eq_two_strain_eq_grad k (u_hat k) (hdiv k)).1
  · rw [← tsum_mul_left]
    refine tsum_congr fun k => (step28_mode_enstrophy_eq_two_strain_eq_grad k (u_hat k) (hdiv k)).2

/-- **Infinite-Dimensional `L^2(T^3)` Pressure-Hessian Orthogonality**:
for any genuine infinite-dimensional `L^2(T^3)` divergence-free strain tensor `S_L2`
and scalar pressure Hessian `H_L2 = D^2 p`, `∑_{i,j} ⟪S_{ij}, H_{ij}⟫_{L^2(T^3)} = 0`. -/
theorem step28_infinite_L2_pressure_hessian_orthogonality
    (u_hat : (Fin 3 → ℤ) → Fin 3 → ℂ) (p_hat : (Fin 3 → ℤ) → ℂ)
    (hdiv : ∀ k : Fin 3 → ℤ, ∑ r : Fin 3, ((k r : ℤ) : ℂ) * u_hat k r = 0)
    (S_L2 H_L2 : Fin 3 → Fin 3 → MeasureTheory.Lp ℂ 2 torus3Haar)
    (hS : ∀ i j k, fourierBasis3.repr (S_L2 i j) k = fourierStrain3 k (u_hat k) i j)
    (hH : ∀ i j k, fourierBasis3.repr (H_L2 i j) k =
      -((4 * Real.pi ^ 2 : ℝ) : ℂ) * ((k i : ℤ) : ℂ) * ((k j : ℤ) : ℂ) * p_hat k) :
    ∑ i : Fin 3, ∑ j : Fin 3, ⟪S_L2 i j, H_L2 i j⟫_ℂ = 0 := by
  have hinner : ∀ i j : Fin 3,
      ⟪S_L2 i j, H_L2 i j⟫_ℂ =
        ∑' k : Fin 3 → ℤ,
          star (fourierStrain3 k (u_hat k) i j) *
            (-((4 * Real.pi ^ 2 : ℝ) : ℂ) * ((k i : ℤ) : ℂ) * ((k j : ℤ) : ℂ) * p_hat k) := by
    intro i j
    rw [step28_fourierBasis3_inner_eq_tsum (S_L2 i j) (H_L2 i j)]
    refine tsum_congr fun k => ?_
    rw [hS i j k, hH i j k]
  have hsum : ∀ i j : Fin 3,
      Summable (fun k : Fin 3 → ℤ =>
        star (fourierStrain3 k (u_hat k) i j) *
          (-((4 * Real.pi ^ 2 : ℝ) : ℂ) * ((k i : ℤ) : ℂ) * ((k j : ℤ) : ℂ) * p_hat k)) := by
    intro i j
    have hs := fourierBasis3.summable_inner_mul_inner (S_L2 i j) (H_L2 i j)
    convert hs using 1
    ext k
    rw [← inner_conj_symm (S_L2 i j) (fourierBasis3 k), ← Complex.star_def,
      ← fourierBasis3.repr_apply_apply (S_L2 i j) k,
      ← fourierBasis3.repr_apply_apply (H_L2 i j) k, hS i j k, hH i j k]
  rw [Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => hinner i j]
  rw [tsum_fin3_fin3 _ hsum]
  have hzero : ∀ k : Fin 3 → ℤ,
      ∑ i : Fin 3, ∑ j : Fin 3,
          star (fourierStrain3 k (u_hat k) i j) *
            (-((4 * Real.pi ^ 2 : ℝ) : ℂ) * ((k i : ℤ) : ℂ) * ((k j : ℤ) : ℂ) * p_hat k) = 0 := by
    intro k
    have hk_star : ∀ r : Fin 3, star ((k r : ℤ) : ℂ) = ((k r : ℤ) : ℂ) := fun r => by
      rw [Complex.star_def, map_intCast]
    have hdiv_star : ∑ r : Fin 3, star (u_hat k r) * ((k r : ℤ) : ℂ) = 0 := by
      have h0 : ∑ r : Fin 3, star (((k r : ℤ) : ℂ) * u_hat k r) = 0 := by
        rw [← star_sum, hdiv k, star_zero]
      rw [← h0]
      refine Finset.sum_congr rfl fun r _ => ?_
      rw [star_mul', hk_star, mul_comm]
    have hk_fac :
        ∑ i : Fin 3, ∑ j : Fin 3,
            star (fourierStrain3 k (u_hat k) i j) *
              (-((4 * Real.pi ^ 2 : ℝ) : ℂ) * ((k i : ℤ) : ℂ) * ((k j : ℤ) : ℂ) * p_hat k) =
          (((Real.pi : ℂ) * Complex.I) * (-((4 * Real.pi ^ 2 : ℝ) : ℂ)) * p_hat k) *
            (-2 * (∑ r : Fin 3, ((k r : ℤ) : ℂ) ^ 2)) *
              (∑ r : Fin 3, star (u_hat k r) * ((k r : ℤ) : ℂ)) := by
      simp only [fourierStrain3, star_mul', star_add, Complex.star_def, Complex.conj_ofReal,
        Complex.conj_I, map_intCast, Fin.sum_univ_three]
      ring
    rw [hk_fac, hdiv_star, mul_zero]
  simp_rw [hzero]
  exact tsum_zero

end NavierStokesContinuum
