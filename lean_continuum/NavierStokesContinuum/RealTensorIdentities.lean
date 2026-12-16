module

public import NavierStokesContinuum.Torus3D
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.FieldSimp

/-!
# Step 27 (`NavierStokesContinuum.RealTensorIdentities`)
Exact continuum `ℝ` / `Matrix (Fin 3) (Fin 3) ℝ` lifts of the flagship algebraic,
spectral, and Riesz–Plancherel identities from standalone `Steps 16, 18, 20, 21, 24, 25, 26`.

Zero integer rescaling factors are needed here: exact rational constants such as
`2 / 3`, `2 / 27`, `-1 / 3 ≤ · ≤ 2 / 3`, and `1 / 6` hold directly over `ℝ`.
`probabilistic_structural`
-/

@[expose] public section

noncomputable section

namespace NavierStokesContinuum

/-- Continuum Step 16: For any 3×3 symmetric trace-free matrix `S : Mat3R`,
`tr(S^3) = 3 det(S)`. -/
theorem step27_trace_cube_eq_three_det (S : Mat3R) (hS : IsSymTraceFree3R S) :
    Matrix.trace (S * S * S) = 3 * Matrix.det S := by
  rcases hS with ⟨hsym, htr⟩
  have h10 : S 1 0 = S 0 1 := by
    have := congr_fun (congr_fun hsym 0) 1
    simpa [Matrix.transpose_apply] using this
  have h20 : S 2 0 = S 0 2 := by
    have := congr_fun (congr_fun hsym 0) 2
    simpa [Matrix.transpose_apply] using this
  have h21 : S 2 1 = S 1 2 := by
    have := congr_fun (congr_fun hsym 1) 2
    simpa [Matrix.transpose_apply] using this
  have htr' : S 0 0 + S 1 1 + S 2 2 = 0 := by
    unfold Matrix.trace Matrix.diag at htr
    rwa [Fin.sum_univ_three] at htr
  have h22 : S 2 2 = -(S 0 0 + S 1 1) := by linarith
  unfold Matrix.trace Matrix.diag
  rw [Fin.sum_univ_three]
  simp only [Matrix.mul_apply, Fin.sum_univ_three, Matrix.det_fin_three]
  rw [h10, h20, h21, h22]
  ring

/-- Continuum Steps 18 & 21: Evan Miller identity `-2 λ₁ λ₂ λ₃ = λ₂ (‖S‖_F^2 - 2 λ₂^2)`
and spectral-margin factorization `‖S‖_F^2 - 6 λ₂^2 = 2 (λ₁ - λ₂)(λ₂ - λ₃)`. -/
theorem step27_evan_miller_eigenvalue_identity (l1 l2 l3 : ℝ) (htr : l1 + l2 + l3 = 0) :
    (-2 * (l1 * l2 * l3) = l2 * ((l1 ^ 2 + l2 ^ 2 + l3 ^ 2) - 2 * l2 ^ 2)) ∧
      ((l1 ^ 2 + l2 ^ 2 + l3 ^ 2) - 6 * l2 ^ 2 = 2 * (l1 - l2) * (l2 - l3)) := by
  have hl3 : l3 = -(l1 + l2) := by linarith
  rw [hl3]
  constructor <;> ring

/-- Continuum Step 24: `rieszSymbol3R k` is symmetric and trace-free for every `k ≠ 0`. -/
theorem step27_riesz_symbol_sym_trace_free {k : Vec3R} (hk : k ≠ 0) :
    IsSymTraceFree3R (rieszSymbol3R k) := by
  have hpos : normSq3R k ≠ 0 := ne_of_gt (step27_normSq3R_pos_of_ne_zero hk)
  constructor
  · ext i j
    simp only [Matrix.transpose_apply, rieszSymbol3R, Matrix.of_apply]
    by_cases hij : i = j
    · subst hij; simp
    · simp [hij, Ne.symm hij, mul_comm]
  · unfold Matrix.trace Matrix.diag rieszSymbol3R
    rw [Fin.sum_univ_three]
    simp only [Matrix.of_apply, ↓reduceIte]
    field_simp [hpos]
    unfold normSq3R dot3R
    simp only [Fin.sum_univ_three]
    ring

/-- Continuum Step 24: Exact universal Riesz–Plancherel symbol norm `‖M(k)‖_F^2 = 2 / 3`
for every `k ≠ 0`. -/
theorem step27_riesz_symbol_frob_sq {k : Vec3R} (hk : k ≠ 0) :
    frobSq3R (rieszSymbol3R k) = 2 / 3 := by
  have hpos : normSq3R k ≠ 0 := ne_of_gt (step27_normSq3R_pos_of_ne_zero hk)
  unfold frobSq3R rieszSymbol3R
  rw [Fin.sum_univ_three]
  simp only [Fin.sum_univ_three, Matrix.of_apply, ↓reduceIte]
  have h01 : ((0 : Fin 3) = 1) = False := by decide
  have h02 : ((0 : Fin 3) = 2) = False := by decide
  have h10 : ((1 : Fin 3) = 0) = False := by decide
  have h12 : ((1 : Fin 3) = 2) = False := by decide
  have h20 : ((2 : Fin 3) = 0) = False := by decide
  have h21 : ((2 : Fin 3) = 1) = False := by decide
  simp only [h01, h02, h10, h12, h20, h21, ↓reduceIte, sub_zero]
  field_simp [hpos]
  unfold normSq3R dot3R
  rw [Fin.sum_univ_three]
  ring

/-- Continuum Step 25: Exact Riesz symbol determinant `det M(k) = 2 / 27` for every `k ≠ 0`. -/
theorem step27_riesz_symbol_det {k : Vec3R} (hk : k ≠ 0) :
    Matrix.det (rieszSymbol3R k) = 2 / 27 := by
  have hpos : normSq3R k ≠ 0 := ne_of_gt (step27_normSq3R_pos_of_ne_zero hk)
  unfold rieszSymbol3R
  rw [Matrix.det_fin_three]
  simp only [Matrix.of_apply, ↓reduceIte]
  have h01 : ((0 : Fin 3) = 1) = False := by decide
  have h02 : ((0 : Fin 3) = 2) = False := by decide
  have h10 : ((1 : Fin 3) = 0) = False := by decide
  have h12 : ((1 : Fin 3) = 2) = False := by decide
  have h20 : ((2 : Fin 3) = 0) = False := by decide
  have h21 : ((2 : Fin 3) = 1) = False := by decide
  simp only [h01, h02, h10, h12, h20, h21, ↓reduceIte, sub_zero]
  field_simp [hpos]
  unfold normSq3R dot3R
  rw [Fin.sum_univ_three]
  ring

/-- Continuum Step 25: Exact 2-to-1 Riesz quadratic-form asymmetry
`-(1/3)|w|^2 ≤ w^T M(k) w ≤ (2/3)|w|^2`. -/
theorem step27_riesz_symbol_two_to_one_asymmetry {k : Vec3R} (hk : k ≠ 0) (w : Vec3R) :
    -(1 / 3 : ℝ) * normSq3R w ≤ quadForm3R (rieszSymbol3R k) w ∧
      quadForm3R (rieszSymbol3R k) w ≤ (2 / 3 : ℝ) * normSq3R w := by
  have hpos_strict : 0 < normSq3R k := step27_normSq3R_pos_of_ne_zero hk
  have hpos : normSq3R k ≠ 0 := ne_of_gt hpos_strict
  have hquad : quadForm3R (rieszSymbol3R k) w =
      (dot3R k w) ^ 2 / normSq3R k - (1 / 3 : ℝ) * normSq3R w := by
    unfold quadForm3R rieszSymbol3R
    rw [Fin.sum_univ_three]
    simp only [Fin.sum_univ_three, Matrix.of_apply, ↓reduceIte]
    have h01 : ((0 : Fin 3) = 1) = False := by decide
    have h02 : ((0 : Fin 3) = 2) = False := by decide
    have h10 : ((1 : Fin 3) = 0) = False := by decide
    have h12 : ((1 : Fin 3) = 2) = False := by decide
    have h20 : ((2 : Fin 3) = 0) = False := by decide
    have h21 : ((2 : Fin 3) = 1) = False := by decide
    simp only [h01, h02, h10, h12, h20, h21, ↓reduceIte, sub_zero]
    field_simp [hpos]
    unfold normSq3R dot3R
    simp only [Fin.sum_univ_three]
    ring
  have hlagrange : normSq3R k * normSq3R w - (dot3R k w) ^ 2 =
      (k 0 * w 1 - k 1 * w 0) ^ 2 + (k 0 * w 2 - k 2 * w 0) ^ 2 +
        (k 1 * w 2 - k 2 * w 1) ^ 2 := by
    unfold normSq3R dot3R
    simp only [Fin.sum_univ_three]
    ring
  have hcs : (dot3R k w) ^ 2 ≤ normSq3R k * normSq3R w := by
    have hnn : 0 ≤ (k 0 * w 1 - k 1 * w 0) ^ 2 + (k 0 * w 2 - k 2 * w 0) ^ 2 +
        (k 1 * w 2 - k 2 * w 1) ^ 2 := by positivity
    linarith
  have hdiv_nonneg : 0 ≤ (dot3R k w) ^ 2 / normSq3R k :=
    div_nonneg (sq_nonneg _) hpos_strict.le
  have hdiv_le : (dot3R k w) ^ 2 / normSq3R k ≤ normSq3R w := by
    rw [div_le_iff₀ hpos_strict]
    simpa [mul_comm] using hcs
  rw [hquad]
  constructor <;> linarith

/-- Continuum Step 26: Exact real orthogonal decomposition of the trace-free
pressure Hessian Frobenius norm into axial saddle excess, transverse imbalance,
and off-diagonal energy. -/
theorem step27_axial_saddle_plancherel_decomposition (H : Mat3R) (hH : IsSym3R H) :
    let ρ := Matrix.trace H
    let PiH := H - (ρ / 3 : ℝ) • (1 : Mat3R)
    frobSq3R PiH = (1 / 6 : ℝ) * (ρ - 3 * H 0 0) ^ 2 + (1 / 2 : ℝ) * (H 1 1 - H 2 2) ^ 2 +
      2 * (H 0 1 ^ 2 + H 0 2 ^ 2 + H 1 2 ^ 2) := by
  have h10 : H 1 0 = H 0 1 := by
    have := congr_fun (congr_fun hH 0) 1
    simpa [Matrix.transpose_apply] using this
  have h20 : H 2 0 = H 0 2 := by
    have := congr_fun (congr_fun hH 0) 2
    simpa [Matrix.transpose_apply] using this
  have h21 : H 2 1 = H 1 2 := by
    have := congr_fun (congr_fun hH 1) 2
    simpa [Matrix.transpose_apply] using this
  dsimp only
  unfold frobSq3R Matrix.trace Matrix.diag
  rw [Fin.sum_univ_three]
  simp only [Fin.sum_univ_three, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul,
    Matrix.one_apply]
  have h01 : ((0 : Fin 3) = 1) = False := by decide
  have h02 : ((0 : Fin 3) = 2) = False := by decide
  have h10' : ((1 : Fin 3) = 0) = False := by decide
  have h12 : ((1 : Fin 3) = 2) = False := by decide
  have h20' : ((2 : Fin 3) = 0) = False := by decide
  have h21' : ((2 : Fin 3) = 1) = False := by decide
  simp only [h01, h02, h10', h12, h20', h21', ↓reduceIte, mul_zero, sub_zero]
  rw [h10, h20, h21]
  ring

/-- Continuum Step 26: Exact axial-saddle Plancherel excess inequality
`1/2 (-3 H₀₀ - ρ)(ρ - H₀₀) ≤ ‖Π‖_F^2 - (2/3) ρ^2`. -/
theorem step27_axial_saddle_plancherel_excess (H : Mat3R) (hH : IsSym3R H) :
    let ρ := Matrix.trace H
    let PiH := H - (ρ / 3 : ℝ) • (1 : Mat3R)
    (1 / 2 : ℝ) * (-3 * H 0 0 - ρ) * (ρ - H 0 0) ≤ frobSq3R PiH - (2 / 3 : ℝ) * ρ ^ 2 := by
  dsimp only
  rw [step27_axial_saddle_plancherel_decomposition H hH]
  have hquad : (1 / 6 : ℝ) * (Matrix.trace H - 3 * H 0 0) ^ 2 - (2 / 3 : ℝ) * (Matrix.trace H) ^ 2 =
      (1 / 2 : ℝ) * (-3 * H 0 0 - Matrix.trace H) * (Matrix.trace H - H 0 0) := by ring
  have hnn : 0 ≤ (1 / 2 : ℝ) * (H 1 1 - H 2 2) ^ 2 +
      2 * (H 0 1 ^ 2 + H 0 2 ^ 2 + H 1 2 ^ 2) := by positivity
  linarith

/-- Continuum Step 20: Real triad Fourier Betchov null-Lagrangian identity
`det(u_p p^T + u_q q^T + u_r r^T) = 0` whenever `p + q + r = 0`. -/
theorem step27_real_fourier_triad_betchov_zero (u_p u_q u_r p q r : Vec3R)
    (htriad : p + q + r = 0) :
    Matrix.det (outer3R u_p p + outer3R u_q q + outer3R u_r r) = 0 := by
  have hr0 : r 0 = -(p 0 + q 0) := by
    have := congr_fun htriad 0
    simp only [Pi.add_apply, Pi.zero_apply] at this
    linarith
  have hr1 : r 1 = -(p 1 + q 1) := by
    have := congr_fun htriad 1
    simp only [Pi.add_apply, Pi.zero_apply] at this
    linarith
  have hr2 : r 2 = -(p 2 + q 2) := by
    have := congr_fun htriad 2
    simp only [Pi.add_apply, Pi.zero_apply] at this
    linarith
  rw [Matrix.det_fin_three]
  simp only [Matrix.add_apply, outer3R, Matrix.of_apply, hr0, hr1, hr2]
  ring

end NavierStokesContinuum
