module

public import NavierStokesContinuum.RealTensorIdentities

/-!
# Step 27 (`NavierStokesContinuum.FourierTorusL2`)
Genuine Lebesgue-integral `L^2(Torus3)` Fourier Plancherel and pressure-Hessian
orthogonality theorems on `Torus3 = Fin 3 → AddCircle 1` with normalized product
Haar measure `torus3Haar`.

Every integral here is an authentic Bochner Lebesgue integral over `T^3` (`∫ x : Torus3, ... ∂torus3Haar`)
for finite trigonometric polynomials `K : Finset (Fin 3 → ℤ)`.
`probabilistic_structural`
-/

@[expose] public section

noncomputable section

namespace NavierStokesContinuum

private lemma integral_fourier_one (n : ℤ) :
    ∫ t : AddCircle (1 : ℝ), (fourier (T := (1 : ℝ)) n t : ℂ)
      ∂AddCircle.haarAddCircle = if n = 0 then (1 : ℂ) else 0 := by
  by_cases hn : n = 0
  · subst hn
    simp only [↓reduceIte, fourier_zero, MeasureTheory.integral_const,
      MeasureTheory.measureReal_def, MeasureTheory.measure_univ, ENNReal.toReal_one,
      one_smul]
  · simp only [hn, ↓reduceIte]
    exact MeasureTheory.integral_eq_zero_of_add_right_eq_neg (μ := AddCircle.haarAddCircle)
      (fourier_add_half_inv_index hn (by norm_num : (0 : ℝ) < 1))

private lemma integrable_fourierChar3 (k : Fin 3 → ℤ) :
    MeasureTheory.Integrable (fourierChar3 k) torus3Haar :=
  (step27_fourierChar3_continuous k).integrable_of_hasCompactSupport
    (HasCompactSupport.of_compactSpace _)

/-- 3D product Haar integral of `fourierChar3 k` vanishes unless `k = 0`. -/
theorem step27_integral_fourierChar3 (k : Fin 3 → ℤ) :
    ∫ x : Torus3, fourierChar3 k x ∂torus3Haar = if k = 0 then (1 : ℂ) else 0 := by
  unfold fourierChar3 torus3Haar
  rw [MeasureTheory.integral_fintype_prod_eq_prod
    (fun j (t : AddCircle (1 : ℝ)) => (fourier (T := (1 : ℝ)) (k j) t : ℂ))]
  simp_rw [integral_fourier_one]
  by_cases hk : k = 0
  · subst hk
    simp
  · simp only [hk, ↓reduceIte]
    have hex : ∃ j : Fin 3, k j ≠ 0 := by
      by_contra hall
      push Not at hall
      exact hk (funext hall)
    rcases hex with ⟨j, hj⟩
    exact Finset.prod_eq_zero (Finset.mem_univ j) (by simp [hj])

/-- Orthonormality of 3D Fourier characters under Lebesgue integration on `Torus3`. -/
theorem step27_fourierChar3_orthonormal_integral (k m : Fin 3 → ℤ) :
    ∫ x : Torus3, star (fourierChar3 k x) * fourierChar3 m x ∂torus3Haar =
      if k = m then (1 : ℂ) else 0 := by
  have hfun : (fun x : Torus3 => star (fourierChar3 k x) * fourierChar3 m x) =
      fourierChar3 (-k + m) := by
    funext x
    rw [step27_fourierChar3_star, ← step27_fourierChar3_add]
  rw [hfun, step27_integral_fourierChar3]
  have hkm : (-k + m = 0) ↔ (k = m) := by
    constructor
    · intro h
      have h' : -k + m + k = 0 + k := congrArg (· + k) h
      simpa using h'.symm
    · intro h
      subst h
      simp
  by_cases hk : k = m
  · simp [hk]
  · have hneg : -k + m ≠ 0 := fun h => hk (hkm.mp h)
    simp [hk, hneg]

private lemma parseval_complex (K : Finset (Fin 3 → ℤ)) (c : (Fin 3 → ℤ) → ℂ) :
    ∫ x : Torus3,
        star (∑ k ∈ K, c k * fourierChar3 k x) * (∑ m ∈ K, c m * fourierChar3 m x)
      ∂torus3Haar =
      ∑ k ∈ K, ((‖c k‖ ^ 2 : ℝ) : ℂ) := by
  have hpoint : ∀ x : Torus3,
      star (∑ k ∈ K, c k * fourierChar3 k x) * (∑ m ∈ K, c m * fourierChar3 m x) =
        ∑ k ∈ K, ∑ m ∈ K, (star (c k) * c m) * (star (fourierChar3 k x) * fourierChar3 m x) := by
    intro x
    rw [star_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [star_mul']
    ring
  simp_rw [hpoint]
  have hint_inner : ∀ k ∈ K, ∀ m ∈ K,
      MeasureTheory.Integrable
        (fun x : Torus3 => (star (c k) * c m) * (star (fourierChar3 k x) * fourierChar3 m x))
        torus3Haar := by
    intro k _ m _
    refine MeasureTheory.Integrable.const_mul ?_ (star (c k) * c m)
    have hcont : Continuous (fun x : Torus3 => star (fourierChar3 k x) * fourierChar3 m x) :=
      (step27_fourierChar3_continuous k).star.mul (step27_fourierChar3_continuous m)
    exact hcont.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
  rw [MeasureTheory.integral_finsetSum K (fun k hk =>
    MeasureTheory.integrable_finsetSum K fun m hm => hint_inner k hk m hm)]
  refine Finset.sum_congr rfl fun k hk => ?_
  rw [MeasureTheory.integral_finsetSum K (fun m hm => hint_inner k hk m hm)]
  have hsingle : ∀ m ∈ K,
      ∫ x : Torus3, (star (c k) * c m) * (star (fourierChar3 k x) * fourierChar3 m x) ∂torus3Haar =
        if k = m then ((‖c k‖ ^ 2 : ℝ) : ℂ) else 0 := by
    intro m _
    rw [MeasureTheory.integral_const_mul, step27_fourierChar3_orthonormal_integral]
    by_cases hkm : k = m
    · subst hkm
      simp only [↓reduceIte, mul_one, Complex.star_def, Complex.conj_mul', Complex.ofReal_pow]
    · simp [hkm]
  rw [Finset.sum_congr rfl hsingle]
  simp [hk]

/-- Genuine Lebesgue-integral Parseval identity on `Torus3` for finite trigonometric polynomials. -/
theorem step27_parseval_finite_trig_poly (K : Finset (Fin 3 → ℤ)) (c : (Fin 3 → ℤ) → ℂ) :
    ∫ x : Torus3, ‖∑ k ∈ K, c k * fourierChar3 k x‖ ^ 2 ∂torus3Haar = ∑ k ∈ K, ‖c k‖ ^ 2 := by
  have hc := parseval_complex K c
  have hnorm : (fun x : Torus3 =>
      star (∑ k ∈ K, c k * fourierChar3 k x) * (∑ m ∈ K, c m * fourierChar3 m x)) =
      fun x : Torus3 => ((‖∑ k ∈ K, c k * fourierChar3 k x‖ ^ 2 : ℝ) : ℂ) := by
    funext x
    rw [Complex.star_def, Complex.conj_mul', Complex.ofReal_pow]
  rw [hnorm, integral_complex_ofReal] at hc
  have hsum : ∑ k ∈ K, ((‖c k‖ ^ 2 : ℝ) : ℂ) = (((∑ k ∈ K, ‖c k‖ ^ 2 : ℝ) : ℝ) : ℂ) := by
    push_cast
    rfl
  rw [hsum] at hc
  exact Complex.ofReal_injective hc

/-- Continuum Step 24 on `Torus3`: Global `L^2(T^3)` Riesz–Plancherel Pressure Budget.
For any mean-zero finite-mode vorticity-strain source `ρ = ∑ k ∈ K, ρ_hat k e^{2π i k · x}`,
`∑_{i,j} ∫_{T^3} |Π_{ij}(x)|^2 dx = (2 / 3) ∫_{T^3} |ρ(x)|^2 dx`. -/
theorem step27_global_L2_riesz_plancherel_budget
    (K : Finset (Fin 3 → ℤ)) (hK : (0 : Fin 3 → ℤ) ∉ K) (ρ_hat : (Fin 3 → ℤ) → ℂ) :
    let kVec : (Fin 3 → ℤ) → Vec3R := fun k r => (k r : ℝ)
    let ρ : Torus3 → ℂ := fun x => ∑ k ∈ K, ρ_hat k * fourierChar3 k x
    let PiH : Fin 3 → Fin 3 → Torus3 → ℂ :=
      fun i j x => ∑ k ∈ K, ((rieszSymbol3R (kVec k) i j : ℝ) : ℂ) * ρ_hat k * fourierChar3 k x
    ∑ i : Fin 3, ∑ j : Fin 3, ∫ x : Torus3, ‖PiH i j x‖ ^ 2 ∂torus3Haar =
      (2 / 3 : ℝ) * ∫ x : Torus3, ‖ρ x‖ ^ 2 ∂torus3Haar := by
  dsimp only
  have hPi : ∀ i j : Fin 3,
      ∫ x : Torus3,
          ‖∑ k ∈ K, (((rieszSymbol3R (fun r => (k r : ℝ)) i j : ℝ) : ℂ) * ρ_hat k) *
            fourierChar3 k x‖ ^ 2 ∂torus3Haar =
        ∑ k ∈ K, (rieszSymbol3R (fun r => (k r : ℝ)) i j) ^ 2 * ‖ρ_hat k‖ ^ 2 := by
    intro i j
    rw [step27_parseval_finite_trig_poly K
      (fun k => ((rieszSymbol3R (fun r => (k r : ℝ)) i j : ℝ) : ℂ) * ρ_hat k)]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [norm_mul, Complex.norm_real, mul_pow, Real.norm_eq_abs, sq_abs]
  simp_rw [mul_assoc]
  rw [step27_parseval_finite_trig_poly K ρ_hat]
  have hlhs :
      ∑ i : Fin 3, ∑ j : Fin 3,
          ∫ x : Torus3,
            ‖∑ k ∈ K, (((rieszSymbol3R (fun r => (k r : ℝ)) i j : ℝ) : ℂ) *
              (ρ_hat k * fourierChar3 k x))‖ ^ 2 ∂torus3Haar =
        ∑ k ∈ K, (frobSq3R (rieszSymbol3R (fun r => (k r : ℝ))) * ‖ρ_hat k‖ ^ 2) := by
    have hrewrite :
        ∑ i : Fin 3, ∑ j : Fin 3,
            ∫ x : Torus3,
              ‖∑ k ∈ K, (((rieszSymbol3R (fun r => (k r : ℝ)) i j : ℝ) : ℂ) *
                (ρ_hat k * fourierChar3 k x))‖ ^ 2 ∂torus3Haar =
          ∑ i : Fin 3, ∑ j : Fin 3,
            ∑ k ∈ K, (rieszSymbol3R (fun r => (k r : ℝ)) i j) ^ 2 * ‖ρ_hat k‖ ^ 2 := by
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      simpa only [mul_assoc] using hPi i j
    rw [hrewrite]
    simp_rw [Finset.sum_comm (s := Finset.univ) (t := K)]
    refine Finset.sum_congr rfl fun k _ => ?_
    unfold frobSq3R
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_mul]
  rw [hlhs]
  have hbudget : ∀ k ∈ K,
      frobSq3R (rieszSymbol3R (fun r => (k r : ℝ))) * ‖ρ_hat k‖ ^ 2 =
        (2 / 3 : ℝ) * ‖ρ_hat k‖ ^ 2 := by
    intro k hk
    have hk_ne : (fun r : Fin 3 => (k r : ℝ)) ≠ 0 := by
      intro hz
      apply hK
      convert hk
      symm
      funext r
      have hr : (k r : ℝ) = 0 := congr_fun hz r
      exact Int.cast_eq_zero.mp hr
    rw [step27_riesz_symbol_frob_sq hk_ne]
  rw [Finset.sum_congr rfl hbudget, ← Finset.mul_sum]

/-- Continuum Step 20 on `Torus3`: Global `L^2(T^3)` Pressure-Hessian Orthogonality.
For any divergence-free finite-mode velocity field `u_hat` (`∑ r, k_r u_hat_{k,r} = 0`),
the `L^2(T^3)` inner product of the symmetrized strain with the pressure Hessian `H = D^2 p`
vanishes identically (`0`). -/
theorem step27_global_L2_pressure_hessian_orthogonality
    (K : Finset (Fin 3 → ℤ)) (u_hat : (Fin 3 → ℤ) → Fin 3 → ℂ) (p_hat : (Fin 3 → ℤ) → ℂ)
    (hdiv : ∀ k ∈ K, ∑ r : Fin 3, ((k r : ℤ) : ℂ) * u_hat k r = 0) :
    let S_hat : (Fin 3 → ℤ) → Fin 3 → Fin 3 → ℂ :=
      fun k i j => ((k i : ℤ) : ℂ) * u_hat k j + u_hat k i * ((k j : ℤ) : ℂ)
    let H_hat : (Fin 3 → ℤ) → Fin 3 → Fin 3 → ℂ :=
      fun k i j => ((k i : ℤ) : ℂ) * ((k j : ℤ) : ℂ) * p_hat k
    let S : Fin 3 → Fin 3 → Torus3 → ℂ :=
      fun i j x => ∑ k ∈ K, S_hat k i j * fourierChar3 k x
    let H : Fin 3 → Fin 3 → Torus3 → ℂ :=
      fun i j x => ∑ k ∈ K, H_hat k i j * fourierChar3 k x
    ∑ i : Fin 3, ∑ j : Fin 3, ∫ x : Torus3, star (S i j x) * H i j x ∂torus3Haar = 0 := by
  dsimp only
  have hint_comp : ∀ i j : Fin 3,
      ∫ x : Torus3,
          star (∑ k ∈ K, (((k i : ℤ) : ℂ) * u_hat k j + u_hat k i * ((k j : ℤ) : ℂ)) *
            fourierChar3 k x) *
            (∑ m ∈ K, ((m i : ℤ) : ℂ) * ((m j : ℤ) : ℂ) * p_hat m * fourierChar3 m x)
          ∂torus3Haar =
        ∑ k ∈ K,
          star (((k i : ℤ) : ℂ) * u_hat k j + u_hat k i * ((k j : ℤ) : ℂ)) *
            (((k i : ℤ) : ℂ) * ((k j : ℤ) : ℂ) * p_hat k) := by
    intro i j
    have hpoint : ∀ x : Torus3,
        star (∑ k ∈ K, (((k i : ℤ) : ℂ) * u_hat k j + u_hat k i * ((k j : ℤ) : ℂ)) *
            fourierChar3 k x) *
            (∑ m ∈ K, ((m i : ℤ) : ℂ) * ((m j : ℤ) : ℂ) * p_hat m * fourierChar3 m x) =
          ∑ k ∈ K, ∑ m ∈ K,
            (star (((k i : ℤ) : ℂ) * u_hat k j + u_hat k i * ((k j : ℤ) : ℂ)) *
              (((m i : ℤ) : ℂ) * ((m j : ℤ) : ℂ) * p_hat m)) *
              (star (fourierChar3 k x) * fourierChar3 m x) := by
      intro x
      rw [star_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun m _ => ?_
      rw [star_mul']
      ring
    simp_rw [hpoint]
    have hint_inner : ∀ k ∈ K, ∀ m ∈ K,
        MeasureTheory.Integrable
          (fun x : Torus3 =>
            (star (((k i : ℤ) : ℂ) * u_hat k j + u_hat k i * ((k j : ℤ) : ℂ)) *
              (((m i : ℤ) : ℂ) * ((m j : ℤ) : ℂ) * p_hat m)) *
              (star (fourierChar3 k x) * fourierChar3 m x))
          torus3Haar := by
      intro k _ m _
      refine MeasureTheory.Integrable.const_mul ?_ _
      have hcont : Continuous (fun x : Torus3 => star (fourierChar3 k x) * fourierChar3 m x) :=
        (step27_fourierChar3_continuous k).star.mul (step27_fourierChar3_continuous m)
      exact hcont.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
    rw [MeasureTheory.integral_finsetSum K (fun k hk =>
      MeasureTheory.integrable_finsetSum K fun m hm => hint_inner k hk m hm)]
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [MeasureTheory.integral_finsetSum K (fun m hm => hint_inner k hk m hm)]
    have hsingle : ∀ m ∈ K,
        ∫ x : Torus3,
            (star (((k i : ℤ) : ℂ) * u_hat k j + u_hat k i * ((k j : ℤ) : ℂ)) *
              (((m i : ℤ) : ℂ) * ((m j : ℤ) : ℂ) * p_hat m)) *
              (star (fourierChar3 k x) * fourierChar3 m x) ∂torus3Haar =
          if k = m then
            star (((k i : ℤ) : ℂ) * u_hat k j + u_hat k i * ((k j : ℤ) : ℂ)) *
              (((k i : ℤ) : ℂ) * ((k j : ℤ) : ℂ) * p_hat k)
          else 0 := by
      intro m _
      rw [MeasureTheory.integral_const_mul, step27_fourierChar3_orthonormal_integral]
      by_cases hkm : k = m
      · subst hkm; simp
      · simp [hkm]
    rw [Finset.sum_congr rfl hsingle]
    simp [hk]
  have hrewrite :
      ∑ i : Fin 3, ∑ j : Fin 3,
          ∫ x : Torus3,
            star (∑ k ∈ K, (((k i : ℤ) : ℂ) * u_hat k j + u_hat k i * ((k j : ℤ) : ℂ)) *
              fourierChar3 k x) *
              (∑ m ∈ K, ((m i : ℤ) : ℂ) * ((m j : ℤ) : ℂ) * p_hat m * fourierChar3 m x)
            ∂torus3Haar =
        ∑ k ∈ K, ∑ i : Fin 3, ∑ j : Fin 3,
          star (((k i : ℤ) : ℂ) * u_hat k j + u_hat k i * ((k j : ℤ) : ℂ)) *
            (((k i : ℤ) : ℂ) * ((k j : ℤ) : ℂ) * p_hat k) := by
    have h0 :
        ∑ i : Fin 3, ∑ j : Fin 3,
            ∫ x : Torus3,
              star (∑ k ∈ K, (((k i : ℤ) : ℂ) * u_hat k j + u_hat k i * ((k j : ℤ) : ℂ)) *
                fourierChar3 k x) *
                (∑ m ∈ K, ((m i : ℤ) : ℂ) * ((m j : ℤ) : ℂ) * p_hat m * fourierChar3 m x)
              ∂torus3Haar =
          ∑ i : Fin 3, ∑ j : Fin 3, ∑ k ∈ K,
            star (((k i : ℤ) : ℂ) * u_hat k j + u_hat k i * ((k j : ℤ) : ℂ)) *
              (((k i : ℤ) : ℂ) * ((k j : ℤ) : ℂ) * p_hat k) :=
      Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => hint_comp i j
    rw [h0]
    simp_rw [Finset.sum_comm (s := Finset.univ) (t := K)]
  rw [hrewrite]
  refine Finset.sum_eq_zero fun k hk => ?_
  have hk_star : ∀ r : Fin 3, star ((k r : ℤ) : ℂ) = ((k r : ℤ) : ℂ) := fun r => by
    rw [Complex.star_def, map_intCast]
  have hdiv_star : ∑ r : Fin 3, star (u_hat k r) * ((k r : ℤ) : ℂ) = 0 := by
    have h0 : ∑ r : Fin 3, star (((k r : ℤ) : ℂ) * u_hat k r) = 0 := by
      rw [← star_sum, hdiv k hk, star_zero]
    rw [← h0]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [star_mul', hk_star, mul_comm]
  have hk_fac :
      ∑ i : Fin 3, ∑ j : Fin 3,
          star (((k i : ℤ) : ℂ) * u_hat k j + u_hat k i * ((k j : ℤ) : ℂ)) *
            (((k i : ℤ) : ℂ) * ((k j : ℤ) : ℂ) * p_hat k) =
        2 * (∑ r : Fin 3, ((k r : ℤ) : ℂ) ^ 2) * p_hat k *
          (∑ r : Fin 3, star (u_hat k r) * ((k r : ℤ) : ℂ)) := by
    simp only [star_add, star_mul', hk_star, Fin.sum_univ_three]
    ring
  rw [hk_fac, hdiv_star, mul_zero]

end NavierStokesContinuum
