module

public import NavierStokesContinuum.LargeCriticalDataAnd3DStabilityAround25D

/-!
# Step 36 (`NavierStokesContinuum.PythagoreanPalinstrophyAndDirectionalCoherence`)
Pythagorean Palinstrophy Split, Constantin–Fefferman / Deng–Hou–Yu Directional-Coherence
Global Regularity, Unforced High-Frequency Viscous Burn-Off, Coupled `#2 ↔ #1`
Coherence–Pressure-Hessian Bridge, & Explicit Tao-Barrier Separation on `Torus3`:

1. **Exact Pointwise & Physical-Space Pythagorean Palinstrophy Split (Theorems 1–3)**:
   `step36_pointwise_pythagorean_vorticity_gradient_split`,
   `step36_phys_vort_grad_deriv_and_mag_dir_calculus`, and
   `step36_phys_palinstrophy_eq_galerkin_and_pythagorean_split`
   (`|∇ω|² = |∇|ω||² + |ω|²|∇ω̂|²` everywhere without singularity, `P = P_mag + P_dir`).
2. **Unforced (`f ≡ 0`) High-Frequency Viscous Burn-Off (Theorem 4)**:
   `step36_unforced_hf_band_viscous_tax_and_burnoff` (`P_hf ≥ 4π² kSqCut Ω_hf` quadratic viscous
   tax and exponential burn-off of localized high-frequency oscillatory pulses).
3. **Directional-Coherence Enstrophy Depletion & Global Regularity (Theorems 5–8)**:
   `step36_directional_depletion_enstrophy_differential_inequality` (`2ν P_mag` preserved intact!),
   `step36_directional_coherence_L2_CF_global_regularity` (`L²_t` CF uniform-in-`K` global bounds),
   `step36_scale_critical_CF_leray_hopf_time_independent_regularity` (time-independent arbitrary
   large-data global regularity `Ω(T) + ν ∫ P ≤ Ω(0) exp(η c² E(0) / ν²)`), and
   `step36_directional_share_cubic_compression_and_parallel_vortex_decay` (`η³` cubic blow-up wall
   compression & exact parallel-vortex-line `P_dir = 0` exponential decay).
4. **Coupled `#2 ↔ #1` Pressure-Hessian Bridge & Explicit 3D Tao Separation (Theorems 9–10)**:
   `step36_coupled_coherence_pressure_hessian_tao_barrier_bridge` and
   `step36_explicit_3D_pythagorean_tao_separation_witness` (identical mode norms &
   `‖·‖_{χ⁻¹} > max B ν`, opposite `(P_mag, P_dir) = (P, 0)` vs `(0, P)`).

`probabilistic_structural` (standard Lean classical axioms `[propext, Classical.choice, Quot.sound]`
only; 0 `sorryAx`, 0 custom axioms; proving an unconditional uniform-in-`K` global a priori bound on
`R_CF` or `P_dir` / negative `det S` episodes for arbitrary large unforced 3D data as `ν → 0`
remains the open Clay Millennium frontier).
-/

@[expose] public section

noncomputable section

open scoped ENNReal ComplexConjugate InnerProductSpace Topology

open MeasureTheory Filter Topology

namespace NavierStokesContinuum

/-! ### Public Definitions -/

/-- Real 3D cross product `u × v : Vec3R`. -/
def cross3R (u v : Vec3R) : Vec3R :=
  ![u 1 * v 2 - u 2 * v 1, u 2 * v 0 - u 0 * v 2, u 0 * v 1 - u 1 * v 0]

/-- Unit-torus Fourier symbol for the vorticity gradient tensor `(∇ω)_{ij} = 2π i k_j (ω_hat)_i`. -/
def fourierVortGrad3 (k : Fin 3 → ℤ) (v : Fin 3 → ℂ) (i j : Fin 3) : ℂ :=
  ((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k j : ℤ) : ℂ) * fourierVort3 k v i

/-- Real physical-space vorticity gradient tensor `(∇ω)(x) ∈ Mat3R` on `Torus3`. -/
def physVortGradMatR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) :
    Mat3R :=
  Matrix.of fun i j => (trigPoly K (fun k => fourierVortGrad3 k (u k) i j) x).re

/-- Everywhere-exact magnitude-gradient density `|∇|ω||²` (equals `‖G‖_F²` when `ω = 0`). -/
def vortMagGradSqDens (ω : Vec3R) (G : Mat3R) : ℝ :=
  if normSq3R ω = 0 then frobSq3R G
  else (∑ j : Fin 3, (∑ i : Fin 3, ω i * G i j) ^ 2) / normSq3R ω

/-- Everywhere-exact directional-gradient density `|ω|² |∇ω̂|²` (equals `0` when `ω = 0`). -/
def vortDirGradSqDens (ω : Vec3R) (G : Mat3R) : ℝ :=
  if normSq3R ω = 0 then 0
  else (∑ j : Fin 3, normSq3R (cross3R ω (fun i => G i j))) / normSq3R ω

/-- Physical-space magnitude palinstrophy `P_mag = ∫_{T³} |∇|ω||² dx`. -/
def physPalinstrophyMag (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) : ℝ :=
  ∫ x : Torus3, vortMagGradSqDens (physVortVecR K u x) (physVortGradMatR K u x) ∂torus3Haar

/-- Physical-space directional palinstrophy `P_dir = ∫_{T³} |ω|² |∇ω̂|² dx`. -/
def physPalinstrophyDir (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) : ℝ :=
  ∫ x : Torus3, vortDirGradSqDens (physVortVecR K u x) (physVortGradMatR K u x) ∂torus3Haar

/-- Integer squared wavenumber magnitude `|k|² = k₀² + k₁² + k₂² : ℕ`. -/
def kSqNat (k : Fin 3 → ℤ) : ℕ :=
  (k 0).natAbs ^ 2 + (k 1).natAbs ^ 2 + (k 2).natAbs ^ 2

/-- Low-frequency Galerkin enstrophy band (`|k|² < kSqCut`). -/
def galerkinLowEnstrophy (K : Finset (Fin 3 → ℤ)) (kSqCut : ℕ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  ∑ k ∈ K, if kSqNat k < kSqCut then ∑ r : Fin 3, ‖fourierVort3 k (u t k) r‖ ^ 2 else 0

/-- High-frequency Galerkin enstrophy band (`kSqCut ≤ |k|²`). -/
def galerkinHighEnstrophy (K : Finset (Fin 3 → ℤ)) (kSqCut : ℕ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  ∑ k ∈ K, if kSqCut ≤ kSqNat k then ∑ r : Fin 3, ‖fourierVort3 k (u t k) r‖ ^ 2 else 0

/-- Low-frequency Galerkin palinstrophy band (`|k|² < kSqCut`). -/
def galerkinLowPalinstrophy (K : Finset (Fin 3 → ℤ)) (kSqCut : ℕ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  ∑ k ∈ K,
    if kSqNat k < kSqCut then 16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2 * ∑ r : Fin 3, ‖u t k r‖ ^ 2
    else 0

/-- High-frequency Galerkin palinstrophy band (`kSqCut ≤ |k|²`). -/
def galerkinHighPalinstrophy (K : Finset (Fin 3 → ℤ)) (kSqCut : ℕ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  ∑ k ∈ K,
    if kSqCut ≤ kSqNat k then 16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2 * ∑ r : Fin 3, ‖u t k r‖ ^ 2
    else 0

/-! ### Private Arithmetic, Continuity, Calculus, & Integration Helpers -/

private lemma lagrange_identity3R (u v : Vec3R) :
    normSq3R u * normSq3R v = (dot3R u v) ^ 2 + normSq3R (cross3R u v) := by
  unfold normSq3R dot3R cross3R
  simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
  ring

private lemma frobSq3R_eq_col_sum36 (G : Mat3R) :
    frobSq3R G = ∑ j : Fin 3, normSq3R (fun i => G i j) := by
  unfold frobSq3R normSq3R dot3R
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
  ring

private lemma kSqNat_cast_eq_normSq3R36 (k : Fin 3 → ℤ) :
    (kSqNat k : ℝ) = normSq3R (kVec k) := by
  have hsq : ∀ z : ℤ, ((z.natAbs : ℝ) ^ 2) = (z : ℝ) ^ 2 := fun z => by
    have h : ((z.natAbs : ℤ) ^ 2) = z ^ 2 := Int.natAbs_sq z
    have hr := congrArg (fun n : ℤ => (n : ℝ)) h
    simp only [Int.cast_pow, Int.cast_natCast] at hr
    exact hr
  unfold kSqNat normSq3R dot3R kVec
  simp only [Fin.sum_univ_three, Nat.cast_add, Nat.cast_pow, hsq]
  ring

private lemma continuous_finsetSum36 {α β : Type*} [TopologicalSpace α] [TopologicalSpace β]
    [AddCommMonoid β] [ContinuousAdd β] {ι : Type*} (s : Finset ι) (f : ι → α → β)
    (hf : ∀ i ∈ s, Continuous (f i)) : Continuous (fun x => ∑ i ∈ s, f i x) :=
  continuous_finsetSum s hf

private lemma continuous_trigPoly_re36 (K : Finset (Fin 3 → ℤ)) (f : (Fin 3 → ℤ) → ℂ) :
    Continuous (fun x : Torus3 => (trigPoly K f x).re) := by
  unfold trigPoly
  exact Complex.continuous_re.comp
    (continuous_finsetSum36 K (fun k x => f k * fourierChar3 k x) fun k _ =>
      continuous_const.mul (step27_fourierChar3_continuous k))

private lemma continuous_physVortVecR36 (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (r : Fin 3) : Continuous (physVortVecR K u · r) := by
  unfold physVortVecR
  simpa only [trigPoly] using continuous_trigPoly_re36 K (fun k => fourierVort3 k (u k) r)

private lemma continuous_physVortGradMatR36 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (i j : Fin 3) :
    Continuous (fun x : Torus3 => physVortGradMatR K u x i j) := by
  unfold physVortGradMatR
  simpa only [Matrix.of_apply] using continuous_trigPoly_re36 K (fun k => fourierVortGrad3 k (u k) i j)

private lemma continuous_normSq_physVort36 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) :
    Continuous (fun x : Torus3 => normSq3R (physVortVecR K u x)) := by
  unfold normSq3R dot3R
  exact continuous_finsetSum36 Finset.univ (fun i x => physVortVecR K u x i * physVortVecR K u x i)
    fun i _ => (continuous_physVortVecR36 K u i).mul (continuous_physVortVecR36 K u i)

private lemma continuous_frobSq_physVortGrad36 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) :
    Continuous (fun x : Torus3 => frobSq3R (physVortGradMatR K u x)) := by
  unfold frobSq3R
  exact continuous_finsetSum36 Finset.univ
    (fun i x => ∑ j : Fin 3, (physVortGradMatR K u x i j) ^ 2) fun i _ =>
      continuous_finsetSum36 Finset.univ (fun j x => (physVortGradMatR K u x i j) ^ 2) fun j _ =>
        (continuous_physVortGradMatR36 K u i j).pow 2

private lemma fourierVort3_hermitian36 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : IsRealFourierField K u)
    {k : Fin 3 → ℤ} (hk : k ∈ K) (i : Fin 3) :
    star (fourierVort3 k (u k) i) = fourierVort3 (-k) (u (-k)) i := by
  unfold fourierVort3 cross3C
  rw [Complex.star_def, map_mul, map_mul, Complex.conj_ofReal, Complex.conj_I]
  fin_cases i
  · change _ * (starRingEnd ℂ) (((k 1 : ℤ) : ℂ) * u k 2 - ((k 2 : ℤ) : ℂ) * u k 1) =
      _ * ((((-k) 1 : ℤ) : ℂ) * u (-k) 2 - (((-k) 2 : ℤ) : ℂ) * u (-k) 1)
    simp only [map_sub, map_mul, map_intCast, ← Complex.star_def, hreal k hk, Pi.neg_apply,
      Int.cast_neg]
    ring
  · change _ * (starRingEnd ℂ) (((k 2 : ℤ) : ℂ) * u k 0 - ((k 0 : ℤ) : ℂ) * u k 2) =
      _ * ((((-k) 2 : ℤ) : ℂ) * u (-k) 0 - (((-k) 0 : ℤ) : ℂ) * u (-k) 2)
    simp only [map_sub, map_mul, map_intCast, ← Complex.star_def, hreal k hk, Pi.neg_apply,
      Int.cast_neg]
    ring
  · change _ * (starRingEnd ℂ) (((k 0 : ℤ) : ℂ) * u k 1 - ((k 1 : ℤ) : ℂ) * u k 0) =
      _ * ((((-k) 0 : ℤ) : ℂ) * u (-k) 1 - (((-k) 1 : ℤ) : ℂ) * u (-k) 0)
    simp only [map_sub, map_mul, map_intCast, ← Complex.star_def, hreal k hk, Pi.neg_apply,
      Int.cast_neg]
    ring

private lemma fourierVortGrad3_hermitian36 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : IsRealFourierField K u)
    {k : Fin 3 → ℤ} (hk : k ∈ K) (i j : Fin 3) :
    star (fourierVortGrad3 k (u k) i j) = fourierVortGrad3 (-k) (u (-k)) i j := by
  unfold fourierVortGrad3
  rw [star_mul', star_mul', star_mul', Complex.star_def, Complex.conj_ofReal, Complex.conj_I,
    map_intCast, ← Complex.star_def, fourierVort3_hermitian36 K u hreal hk i]
  simp only [Pi.neg_apply, Int.cast_neg]
  ring

private lemma trigPoly_im_zero_of_hermitian36 (K : Finset (Fin 3 → ℤ))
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

private lemma re_sq_eq_norm_sq36 {z : ℂ} (hz : z.im = 0) : z.re ^ 2 = ‖z‖ ^ 2 := by
  rw [Complex.sq_norm, Complex.normSq_apply, hz]
  ring

private lemma fourier_vortGrad_normSq_mode36 (k : Fin 3 → ℤ) (v : Fin 3 → ℂ) :
    ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierVortGrad3 k v i j‖ ^ 2 =
      4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ i : Fin 3, ‖fourierVort3 k v i‖ ^ 2 := by
  have hterm : ∀ i j : Fin 3,
      ‖fourierVortGrad3 k v i j‖ ^ 2 =
        4 * Real.pi ^ 2 * (kVec k j) ^ 2 * ‖fourierVort3 k v i‖ ^ 2 := by
    intro i j
    unfold fourierVortGrad3 kVec
    rw [norm_mul, norm_mul, norm_mul, Complex.norm_real,
      Real.norm_of_nonneg (by positivity), Complex.norm_I, Complex.norm_intCast, mul_one]
    rw [mul_pow, mul_pow, mul_pow, sq_abs]
    ring
  simp_rw [hterm]
  unfold normSq3R dot3R
  simp only [Fin.sum_univ_three]
  ring

private lemma galerkin_sol_coeff_continuous36 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    ∀ k ∈ K, ∀ r : Fin 3, Continuous (fun t => u t k r) := fun k hk r =>
  continuous_iff_continuousAt.mpr fun t => (hsol.ode t k hk r).continuousAt

private lemma galerkin_enstrophy_continuous36 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (galerkinEnstrophy K u) := by
  have hcont := galerkin_sol_coeff_continuous36 K ν u hsol
  unfold galerkinEnstrophy
  refine continuous_finsetSum36 K _ fun k hk =>
    continuous_finsetSum36 Finset.univ _ fun r _ => ?_
  have hvort : Continuous (fun t => fourierVort3 k (u t k) r) := by
    unfold fourierVort3 cross3C
    fin_cases r <;>
      exact continuous_const.mul
        ((continuous_const.mul (hcont k hk _)).sub (continuous_const.mul (hcont k hk _)))
  exact hvort.norm.pow 2

private lemma galerkin_palinstrophy_continuous36 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (galerkinPalinstrophy K u) := by
  have hcont := galerkin_sol_coeff_continuous36 K ν u hsol
  unfold galerkinPalinstrophy
  exact continuous_finsetSum36 K _ fun k hk =>
    continuous_const.mul (continuous_finsetSum36 Finset.univ _ fun r _ => (hcont k hk r).norm.pow 2)

private lemma galerkin_stretching_continuous36 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (fun t => ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x)
      (physVortVecR K (u t) x) ∂torus3Haar) := by
  have hfun : (fun t => ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x)
      (physVortVecR K (u t) x) ∂torus3Haar) = galerkinEnstrophyStretching K u := by
    funext t
    exact (step32_galerkin_stretching_eq_phys_vortex_stretching_and_betchov K hsol.symK u t
      (hsol.realField t) (hsol.divFree t)).1.symm
  rw [hfun]
  have hcont := galerkin_sol_coeff_continuous36 K ν u hsol
  unfold galerkinEnstrophyStretching
  refine Continuous.neg (continuous_finsetSum36 K _ fun k hk => continuous_const.mul
    (continuous_finsetSum36 Finset.univ _ fun r _ => Complex.continuous_re.comp ?_))
  have hstar : Continuous (fun t => star (u t k r)) := continuous_star.comp (hcont k hk r)
  have hadv : Continuous (fun t => galerkinAdvection K (u t) (u t) k r) := by
    unfold galerkinAdvection
    refine continuous_const.mul (continuous_finsetSum36 K _ fun p hp =>
      continuous_finsetSum36 K _ fun q hq => ?_)
    by_cases hpq : p + q = k
    · simp only [hpq, ↓reduceIte]
      exact (continuous_finsetSum36 Finset.univ _ fun j _ =>
        (hcont p hp j).mul continuous_const).mul (hcont q hq r)
    · simp only [hpq, ↓reduceIte]
      exact continuous_const
  have hleray : Continuous (fun t => lerayProjMode k (galerkinAdvection K (u t) (u t) k) r) := by
    unfold lerayProjMode
    by_cases hk0 : k = 0
    · simp only [hk0, ↓reduceIte]; simpa [hk0] using hadv
    · simp only [hk0, ↓reduceIte]
      exact continuous_finsetSum36 Finset.univ _ fun j _ =>
        continuous_const.mul (by
          unfold galerkinAdvection
          refine continuous_const.mul (continuous_finsetSum36 K _ fun p hp =>
            continuous_finsetSum36 K _ fun q hq => ?_)
          by_cases hpq : p + q = k
          · simp only [hpq, ↓reduceIte]
            exact (continuous_finsetSum36 Finset.univ _ fun l _ =>
              (hcont p hp l).mul continuous_const).mul (hcont q hq j)
          · simp only [hpq, ↓reduceIte]; exact continuous_const)
  exact hstar.mul hleray

/-- Core Gronwall + integrated `L²_t H²_x` bootstrap for any continuous coefficient `g t ≥ 0`
satisfying `Ω'(t) + ν P(t) ≤ g t * Ω(t)` on `[0, T]`. -/
private lemma directional_gronwall_and_integrated_palinstrophy36 (K : Finset (Fin 3 → ℤ))
    (ν T : ℝ) (hν : 0 < ν) (hT : 0 ≤ T) (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hsol : IsGalerkinNSSolution K ν u) (g : ℝ → ℝ) (hg_cont : Continuous g)
    (hg_nn : ∀ t ∈ Set.Icc 0 T, 0 ≤ g t)
    (hineq : ∀ t ∈ Set.Icc 0 T,
      (-2 * ν * galerkinPalinstrophy K u t +
          2 * ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x)
            ∂torus3Haar) +
        ν * galerkinPalinstrophy K u t ≤ g t * galerkinEnstrophy K u t) :
    let I_T : ℝ := ∫ s in (0 : ℝ)..T, g s
    galerkinEnstrophy K u T ≤ galerkinEnstrophy K u 0 * Real.exp I_T ∧
      galerkinEnstrophy K u T + ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t ≤
        galerkinEnstrophy K u 0 * Real.exp I_T := by
  dsimp only
  let Ω : ℝ → ℝ := galerkinEnstrophy K u
  let P : ℝ → ℝ := galerkinPalinstrophy K u
  let Ω' : ℝ → ℝ := fun t =>
    -2 * ν * P t +
      2 * ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar
  let I : ℝ → ℝ := fun t => ∫ s in (0 : ℝ)..t, g s
  have hΩ_deriv : ∀ t : ℝ, HasDerivAt Ω (Ω' t) t := fun t =>
    (step32_galerkin_enstrophy_exact_phys_betchov_ode K ν u hsol t).1
  have hI_deriv : ∀ t : ℝ, HasDerivAt I (g t) t := fun t =>
    intervalIntegral.integral_hasDerivAt_right
      (hg_cont.intervalIntegrable 0 t)
      (hg_cont.stronglyMeasurableAtFilter MeasureTheory.volume (𝓝 t))
      hg_cont.continuousAt
  have hI0 : I 0 = 0 := intervalIntegral.integral_same
  have hP_nn : ∀ t : ℝ, 0 ≤ P t := fun t => by
    unfold P galerkinPalinstrophy
    exact Finset.sum_nonneg fun _ _ =>
      mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hΩ_le : ∀ t ∈ Set.Icc 0 T, Ω t ≤ Ω 0 * Real.exp (I t) := by
    intro t ht
    refine step29_gronwall_antideriv ht.1 Ω Ω' I g
      (fun s _ => hΩ_deriv s) (fun s _ => hI_deriv s) hI0 ?_
    intro s hs
    have hsT : s ∈ Set.Icc 0 T := ⟨hs.1, le_trans hs.2 ht.2⟩
    have hνP : 0 ≤ ν * P s := mul_nonneg hν.le (hP_nn s)
    linarith [hineq s hsT]
  have hT_bound : Ω T ≤ Ω 0 * Real.exp (I T) := hΩ_le T ⟨hT, le_rfl⟩
  let H : ℝ → ℝ := fun t => Ω 0 * Real.exp (I t)
  let H' : ℝ → ℝ := fun t => Ω 0 * (Real.exp (I t) * g t)
  have hH_deriv : ∀ t : ℝ, HasDerivAt H (H' t) t := fun t =>
    (hI_deriv t).exp.const_mul (Ω 0)
  have hpoint : ∀ t ∈ Set.Icc 0 T, Ω' t + ν * P t ≤ H' t := by
    intro t ht
    have h1 : Ω' t + ν * P t ≤ g t * Ω t := hineq t ht
    have h2 : g t * Ω t ≤ g t * (Ω 0 * Real.exp (I t)) :=
      mul_le_mul_of_nonneg_left (hΩ_le t ht) (hg_nn t ht)
    have heq : g t * (Ω 0 * Real.exp (I t)) = H' t := by
      dsimp only [H']
      ring
    linarith
  have hΩ_cont : Continuous Ω := galerkin_enstrophy_continuous36 K ν u hsol
  have hP_cont : Continuous P := galerkin_palinstrophy_continuous36 K ν u hsol
  have hS_cont : Continuous (fun t => ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x)
      (physVortVecR K (u t) x) ∂torus3Haar) := galerkin_stretching_continuous36 K ν u hsol
  have hΩ'_cont : Continuous Ω' :=
    ((continuous_const.mul hP_cont).add (continuous_const.mul hS_cont))
  have hI_cont : Continuous I := continuous_iff_continuousAt.mpr fun t => (hI_deriv t).continuousAt
  have hH'_cont : Continuous H' :=
    continuous_const.mul ((Real.continuous_exp.comp hI_cont).mul hg_cont)
  have hint_Ω' : IntervalIntegrable Ω' MeasureTheory.volume 0 T :=
    hΩ'_cont.intervalIntegrable 0 T
  have hint_νP : IntervalIntegrable (fun t => ν * P t) MeasureTheory.volume 0 T :=
    (continuous_const.mul hP_cont).intervalIntegrable 0 T
  have hint_sum : IntervalIntegrable (fun t => Ω' t + ν * P t) MeasureTheory.volume 0 T :=
    hint_Ω'.add hint_νP
  have hint_H' : IntervalIntegrable H' MeasureTheory.volume 0 T :=
    hH'_cont.intervalIntegrable 0 T
  have hmono := intervalIntegral.integral_mono_on hT hint_sum hint_H' hpoint
  have hftc_Ω : ∫ t in (0 : ℝ)..T, Ω' t = Ω T - Ω 0 :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hΩ_deriv t) hint_Ω'
  have hftc_H : ∫ t in (0 : ℝ)..T, H' t = H T - H 0 :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hH_deriv t) hint_H'
  have hadd_int :
      ∫ t in (0 : ℝ)..T, (Ω' t + ν * P t) =
        (∫ t in (0 : ℝ)..T, Ω' t) + ∫ t in (0 : ℝ)..T, (fun s => ν * P s) t :=
    intervalIntegral.integral_add hint_Ω' hint_νP
  have hconst_mul : ∫ t in (0 : ℝ)..T, (fun s => ν * P s) t = ν * ∫ t in (0 : ℝ)..T, P t :=
    intervalIntegral.integral_const_mul ν P
  have hH0 : H 0 = Ω 0 := by simp [H, hI0]
  rw [hadd_int, hftc_Ω, hconst_mul, hftc_H, hH0] at hmono
  refine ⟨hT_bound, by linarith⟩

/-! ### Pillar A: Exact Pointwise & Physical-Space Pythagorean Palinstrophy Split (Theorems 1–3) -/

/-- **Theorem 1 — Pointwise Exact Pythagorean Vorticity-Gradient Split**:
for EVERY `ω : Vec3R` and `G : Mat3R` (with zero singularity even when `ω = 0`),
`vortMagGradSqDens ω G ≥ 0`, `vortDirGradSqDens ω G ≥ 0`,
`vortMagGradSqDens ω G + vortDirGradSqDens ω G = frobSq3R G`, and whenever `ω ≠ 0`, they equal
the exact orthogonal projections onto `ω̂ = ω / |ω|` and `(ω̂)⊥`: `∑_j (ω̂ · ∂_j ω)²` and
`∑_j |∂_j ω - (ω̂ · ∂_j ω) ω̂|²`. -/
theorem step36_pointwise_pythagorean_vorticity_gradient_split (ω : Vec3R) (G : Mat3R) :
    (0 ≤ vortMagGradSqDens ω G) ∧
      (0 ≤ vortDirGradSqDens ω G) ∧
      (vortMagGradSqDens ω G + vortDirGradSqDens ω G = frobSq3R G) ∧
      (∀ _ : normSq3R ω ≠ 0,
        let w_hat : Vec3R := fun i => ω i / Real.sqrt (normSq3R ω)
        vortMagGradSqDens ω G = ∑ j : Fin 3, (dot3R w_hat (fun i => G i j)) ^ 2 ∧
        vortDirGradSqDens ω G =
          ∑ j : Fin 3, normSq3R (fun i => G i j - dot3R w_hat (fun l => G l j) * w_hat i)) := by
  have hω_nn : 0 ≤ normSq3R ω := step27_normSq3R_nonneg ω
  have hfrob_nn : 0 ≤ frobSq3R G := step27_frobSq3R_nonneg G
  have hmag_nn : 0 ≤ vortMagGradSqDens ω G := by
    unfold vortMagGradSqDens
    split_ifs
    · exact hfrob_nn
    · exact div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) hω_nn
  have hdir_nn : 0 ≤ vortDirGradSqDens ω G := by
    unfold vortDirGradSqDens
    split_ifs
    · exact le_rfl
    · exact div_nonneg (Finset.sum_nonneg fun j _ => step27_normSq3R_nonneg _) hω_nn
  have hsplit : vortMagGradSqDens ω G + vortDirGradSqDens ω G = frobSq3R G := by
    by_cases h0 : normSq3R ω = 0
    · simp [vortMagGradSqDens, vortDirGradSqDens, h0]
    · simp only [vortMagGradSqDens, vortDirGradSqDens, h0, ↓reduceIte]
      have hlag : normSq3R ω * frobSq3R G =
          (∑ j : Fin 3, (∑ i : Fin 3, ω i * G i j) ^ 2) +
            (∑ j : Fin 3, normSq3R (cross3R ω (fun i => G i j))) := by
        rw [frobSq3R_eq_col_sum36, Finset.mul_sum, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_
        exact lagrange_identity3R ω (fun i => G i j)
      rw [← add_div, ← hlag]
      field_simp [h0]
  refine ⟨hmag_nn, hdir_nn, hsplit, ?_⟩
  intro hω
  dsimp only
  have hr_pos : 0 < Real.sqrt (normSq3R ω) :=
    Real.sqrt_pos.mpr (lt_of_le_of_ne hω_nn (Ne.symm hω))
  have hr_sq : Real.sqrt (normSq3R ω) ^ 2 = normSq3R ω := Real.sq_sqrt hω_nn
  have hmag_eq :
      vortMagGradSqDens ω G =
        ∑ j : Fin 3, (dot3R (fun i => ω i / Real.sqrt (normSq3R ω)) (fun i => G i j)) ^ 2 := by
    simp only [vortMagGradSqDens, hω, ↓reduceIte, dot3R]
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hfac :
        ∑ i : Fin 3, (ω i / Real.sqrt (normSq3R ω)) * G i j =
          (∑ i : Fin 3, ω i * G i j) / Real.sqrt (normSq3R ω) := by
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hfac, div_pow, hr_sq]
  have hdir_eq :
      vortDirGradSqDens ω G =
        ∑ j : Fin 3, normSq3R (fun i =>
          G i j - dot3R (fun i => ω i / Real.sqrt (normSq3R ω)) (fun l => G l j) *
            (ω i / Real.sqrt (normSq3R ω))) := by
    have horth_sum :
        (∑ j : Fin 3, (dot3R (fun i => ω i / Real.sqrt (normSq3R ω)) (fun i => G i j)) ^ 2) +
          (∑ j : Fin 3, normSq3R (fun i =>
            G i j - dot3R (fun i => ω i / Real.sqrt (normSq3R ω)) (fun l => G l j) *
              (ω i / Real.sqrt (normSq3R ω)))) =
          frobSq3R G := by
      rw [← Finset.sum_add_distrib, frobSq3R_eq_col_sum36]
      refine Finset.sum_congr rfl fun j _ => ?_
      have hwh_norm :
          ∑ i : Fin 3, (ω i / Real.sqrt (normSq3R ω)) ^ 2 = 1 := by
        have h1 :
            ∑ i : Fin 3, (ω i / Real.sqrt (normSq3R ω)) ^ 2 =
              normSq3R ω / Real.sqrt (normSq3R ω) ^ 2 := by
          unfold normSq3R dot3R
          rw [Finset.sum_div]
          refine Finset.sum_congr rfl fun i _ => by ring
        rw [h1, hr_sq]
        field_simp [hω]
      unfold normSq3R dot3R at hwh_norm ⊢
      simp only [Fin.sum_univ_three] at hwh_norm ⊢
      let d : ℝ :=
        (ω 0 / Real.sqrt (ω 0 * ω 0 + ω 1 * ω 1 + ω 2 * ω 2)) * G 0 j +
        (ω 1 / Real.sqrt (ω 0 * ω 0 + ω 1 * ω 1 + ω 2 * ω 2)) * G 1 j +
        (ω 2 / Real.sqrt (ω 0 * ω 0 + ω 1 * ω 1 + ω 2 * ω 2)) * G 2 j
      let s : ℝ := Real.sqrt (ω 0 * ω 0 + ω 1 * ω 1 + ω 2 * ω 2)
      change d ^ 2 + ((G 0 j - d * (ω 0 / s)) * (G 0 j - d * (ω 0 / s)) +
        (G 1 j - d * (ω 1 / s)) * (G 1 j - d * (ω 1 / s)) +
        (G 2 j - d * (ω 2 / s)) * (G 2 j - d * (ω 2 / s))) =
        G 0 j * G 0 j + G 1 j * G 1 j + G 2 j * G 2 j
      have h1 :
          d ^ 2 + ((G 0 j - d * (ω 0 / s)) * (G 0 j - d * (ω 0 / s)) +
            (G 1 j - d * (ω 1 / s)) * (G 1 j - d * (ω 1 / s)) +
            (G 2 j - d * (ω 2 / s)) * (G 2 j - d * (ω 2 / s))) =
            (G 0 j * G 0 j + G 1 j * G 1 j + G 2 j * G 2 j) +
              d ^ 2 * ((ω 0 / s) ^ 2 + (ω 1 / s) ^ 2 + (ω 2 / s) ^ 2 - 1) := by ring
      change (ω 0 / s) ^ 2 + (ω 1 / s) ^ 2 + (ω 2 / s) ^ 2 = 1 at hwh_norm
      rw [h1, hwh_norm]
      ring
    linarith [hsplit, hmag_eq, horth_sum]
  exact ⟨hmag_eq, hdir_eq⟩

/-- **Theorem 2 — Physical-Space `Torus3` `HasDerivAt` Calculus for `|ω|` & `ω̂`**:
for any symmetric real field `u`, `physVortGradMatR` is real-valued, equals the exact coordinate-circle
derivative `d/dh|_{h=0} ω(x + h e_j)`, and whenever `ω(x) ≠ 0`, both `|ω|` and `ω̂ = ω/|ω|` admit
exact `HasDerivAt` directional derivatives whose squared norms equal `vortMagGradSqDens` and
`vortDirGradSqDens / |ω|²` respectively. -/
theorem step36_phys_vort_grad_deriv_and_mag_dir_calculus
    (K : Finset (Fin 3 → ℤ)) (hK : IsSymmetricCutoff K)
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : IsRealFourierField K u)
    (x : Torus3) (j : Fin 3) :
    (∀ i : Fin 3, (trigPoly K (fun k => fourierVortGrad3 k (u k) i j) x).im = 0) ∧
      (∀ i : Fin 3,
        HasDerivAt (fun h : ℝ => physVortVecR K u (torusShift x j h) i)
          (physVortGradMatR K u x i j) 0) ∧
      (∀ _ : normSq3R (physVortVecR K u x) ≠ 0,
        let ω : Vec3R := physVortVecR K u x
        let G : Mat3R := physVortGradMatR K u x
        let r : ℝ := Real.sqrt (normSq3R ω)
        HasDerivAt
          (fun h : ℝ => Real.sqrt (normSq3R (physVortVecR K u (torusShift x j h))))
          ((∑ i : Fin 3, ω i * G i j) / r) 0 ∧
        (∀ i : Fin 3,
          HasDerivAt
            (fun h : ℝ =>
              physVortVecR K u (torusShift x j h) i /
                Real.sqrt (normSq3R (physVortVecR K u (torusShift x j h))))
            (G i j / r - ((∑ l : Fin 3, ω l * G l j) / r ^ 3) * ω i) 0) ∧
        vortMagGradSqDens ω G = ∑ m : Fin 3, ((∑ i : Fin 3, ω i * G i m) / r) ^ 2 ∧
        vortDirGradSqDens ω G =
          normSq3R ω *
            ∑ m : Fin 3, ∑ i : Fin 3,
              (G i m / r - ((∑ l : Fin 3, ω l * G l m) / r ^ 3) * ω i) ^ 2) := by
  have him : ∀ i : Fin 3, (trigPoly K (fun k => fourierVortGrad3 k (u k) i j) x).im = 0 :=
    fun i => trigPoly_im_zero_of_hermitian36 K hK (fun k => fourierVortGrad3 k (u k) i j)
      (fun k hk => fourierVortGrad3_hermitian36 K u hreal hk i j) x
  have hvort_deriv : ∀ i : Fin 3,
      HasDerivAt (fun h : ℝ => physVortVecR K u (torusShift x j h) i)
        (physVortGradMatR K u x i j) 0 := by
    intro i
    have hC :
        HasDerivAt (fun h : ℝ => trigPoly K (fun k => fourierVort3 k (u k) i) (torusShift x j h))
          (trigPolyPartial K (fun k => fourierVort3 k (u k) i) j x) 0 :=
      step31_trigPoly_hasDerivAt_coord K (fun k => fourierVort3 k (u k) i) x j
    have hre :
        HasDerivAt
          (fun h : ℝ => (trigPoly K (fun k => fourierVort3 k (u k) i) (torusShift x j h)).re)
          (trigPolyPartial K (fun k => fourierVort3 k (u k) i) j x).re 0 :=
      Complex.reCLM.hasFDerivAt.comp_hasDerivAt 0 hC
    have heq_part :
        trigPolyPartial K (fun k => fourierVort3 k (u k) i) j x =
          trigPoly K (fun k => fourierVortGrad3 k (u k) i j) x := by
      unfold trigPolyPartial trigPoly fourierVortGrad3
      refine Finset.sum_congr rfl fun k _ => by ring
    rw [heq_part] at hre
    exact hre
  refine ⟨him, hvort_deriv, ?_⟩
  intro hω
  dsimp only
  set ω : Vec3R := physVortVecR K u x
  set G : Mat3R := physVortGradMatR K u x
  set r : ℝ := Real.sqrt (normSq3R ω)
  have hr_pos : 0 < r :=
    Real.sqrt_pos.mpr (lt_of_le_of_ne (step27_normSq3R_nonneg ω) (Ne.symm hω))
  have hr_ne : r ≠ 0 := hr_pos.ne'
  have hr_sq : r ^ 2 = normSq3R ω := Real.sq_sqrt (step27_normSq3R_nonneg ω)
  have hshift0 : torusShift x j 0 = x := by
    unfold torusShift
    ext l
    by_cases hlj : l = j
    · subst hlj; simp
    · simp [Function.update_of_ne hlj]
  have hnorm_deriv :
      HasDerivAt (fun h : ℝ => normSq3R (physVortVecR K u (torusShift x j h)))
        (2 * ∑ i : Fin 3, ω i * G i j) 0 := by
    have hterm : ∀ i : Fin 3,
        HasDerivAt (fun h : ℝ => (physVortVecR K u (torusShift x j h) i) *
            (physVortVecR K u (torusShift x j h) i))
          (G i j * ω i + ω i * G i j) 0 := by
      intro i
      have hd := hvort_deriv i
      have hd0 := hd.fun_mul hd
      simpa only [hshift0] using hd0
    have hsum := HasDerivAt.fun_sum (u := (Finset.univ : Finset (Fin 3))) fun i _ => hterm i
    have hval : (∑ i : Fin 3, (G i j * ω i + ω i * G i j)) = 2 * ∑ i : Fin 3, ω i * G i j := by
      simp only [Fin.sum_univ_three]; ring
    rw [hval] at hsum
    simpa only [normSq3R, dot3R] using hsum
  have hnorm0 : normSq3R (physVortVecR K u (torusShift x j 0)) ≠ 0 := by
    simpa only [hshift0] using hω
  have hsqrt_deriv :
      HasDerivAt (fun h : ℝ => Real.sqrt (normSq3R (physVortVecR K u (torusShift x j h))))
        ((∑ i : Fin 3, ω i * G i j) / r) 0 := by
    have hs := hnorm_deriv.sqrt hnorm0
    have hval : (2 * ∑ i : Fin 3, ω i * G i j) /
        (2 * Real.sqrt (normSq3R (physVortVecR K u (torusShift x j 0)))) =
          (∑ i : Fin 3, ω i * G i j) / r := by
      rw [hshift0]
      change (2 * ∑ i : Fin 3, ω i * G i j) / (2 * r) = (∑ i : Fin 3, ω i * G i j) / r
      field_simp [hr_ne]
    rwa [hval] at hs
  refine ⟨hsqrt_deriv, ?_, ?_, ?_⟩
  · intro i
    have hq := (hvort_deriv i).div hsqrt_deriv (by simpa only [hshift0] using hr_ne)
    have hval :
        (G i j * Real.sqrt (normSq3R (physVortVecR K u (torusShift x j 0))) -
            physVortVecR K u (torusShift x j 0) i * ((∑ i : Fin 3, ω i * G i j) / r)) /
            Real.sqrt (normSq3R (physVortVecR K u (torusShift x j 0))) ^ 2 =
          G i j / r - ((∑ l : Fin 3, ω l * G l j) / r ^ 3) * ω i := by
      rw [hshift0]
      change (G i j * r - ω i * ((∑ l : Fin 3, ω l * G l j) / r)) / r ^ 2 =
        G i j / r - ((∑ l : Fin 3, ω l * G l j) / r ^ 3) * ω i
      field_simp [hr_ne]
    rwa [hval] at hq
  · have hpt := (step36_pointwise_pythagorean_vorticity_gradient_split ω G).2.2.2 hω
    dsimp only at hpt
    rw [hpt.1]
    refine Finset.sum_congr rfl fun m _ => ?_
    have hdot : dot3R (fun i => ω i / r) (fun i => G i m) = (∑ i : Fin 3, ω i * G i m) / r := by
      unfold dot3R
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hdot]
  · have hpt := (step36_pointwise_pythagorean_vorticity_gradient_split ω G).2.2.2 hω
    dsimp only at hpt
    have hpt2 :
        vortDirGradSqDens ω G =
          ∑ m : Fin 3,
            normSq3R (fun i => G i m - dot3R (fun l => ω l / r) (fun l => G l m) * (ω i / r)) :=
      hpt.2
    rw [hpt2, Finset.mul_sum]
    refine Finset.sum_congr rfl fun m _ => ?_
    unfold normSq3R dot3R
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    dsimp only
    have hdot :
        (∑ l : Fin 3, (ω l / r) * G l m) * (ω i / r) =
          ((∑ l : Fin 3, ω l * G l m) / r ^ 2) * ω i := by
      have hfac : ∑ l : Fin 3, (ω l / r) * G l m = (∑ l : Fin 3, ω l * G l m) / r := by
        rw [Finset.sum_div]
        refine Finset.sum_congr rfl fun l _ => by ring
      rw [hfac]
      ring
    rw [hdot]
    have hmul :
        normSq3R ω *
            ((G i m / r - ((∑ l : Fin 3, ω l * G l m) / r ^ 3) * ω i) *
              (G i m / r - ((∑ l : Fin 3, ω l * G l m) / r ^ 3) * ω i)) =
          (G i m - ((∑ l : Fin 3, ω l * G l m) / r ^ 2) * ω i) *
            (G i m - ((∑ l : Fin 3, ω l * G l m) / r ^ 2) * ω i) := by
      rw [← hr_sq]
      field_simp [hr_ne]
    have hsq_eq : (G i m / r - ((∑ l : Fin 3, ω l * G l m) / r ^ 3) * ω i) ^ 2 =
        (G i m / r - ((∑ l : Fin 3, ω l * G l m) / r ^ 3) * ω i) *
          (G i m / r - ((∑ l : Fin 3, ω l * G l m) / r ^ 3) * ω i) := sq _
    have hns_eq : normSq3R ω = ∑ i : Fin 3, ω i * ω i := rfl
    rw [← hns_eq, hsq_eq]
    exact hmul.symm

/-- **Theorem 3 — Exact Physical-Space `Torus3` Palinstrophy Identity & Pythagorean Split**:
for any symmetric, real, divergence-free field `u`,
`∫_{T³} ‖∇ω(x)‖_F² dx = P(u)` and `P(u) = physPalinstrophyMag K u + physPalinstrophyDir K u`
with both `0 ≤ physPalinstrophyMag K u` and `0 ≤ physPalinstrophyDir K u`. -/
theorem step36_phys_palinstrophy_eq_galerkin_and_pythagorean_split
    (K : Finset (Fin 3 → ℤ)) (hK : IsSymmetricCutoff K)
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : IsRealFourierField K u)
    (hdiv : IsDivFreeOn K u) :
    (∫ x : Torus3, frobSq3R (physVortGradMatR K u x) ∂torus3Haar =
        galerkinPalinstrophy K (fun _ => u) 0) ∧
      (0 ≤ physPalinstrophyMag K u) ∧
      (0 ≤ physPalinstrophyDir K u) ∧
      (galerkinPalinstrophy K (fun _ => u) 0 =
        physPalinstrophyMag K u + physPalinstrophyDir K u) := by
  have hcomp : ∀ i j : Fin 3,
      ∫ x : Torus3, (physVortGradMatR K u x i j) ^ 2 ∂torus3Haar =
        ∑ k ∈ K, ‖fourierVortGrad3 k (u k) i j‖ ^ 2 := by
    intro i j
    have him : ∀ x : Torus3,
        (trigPoly K (fun k => fourierVortGrad3 k (u k) i j) x).im = 0 := fun x =>
      (step36_phys_vort_grad_deriv_and_mag_dir_calculus K hK u hreal x j).1 i
    have hpt : (fun x : Torus3 => (physVortGradMatR K u x i j) ^ 2) =
        fun x : Torus3 => ‖∑ k ∈ K, fourierVortGrad3 k (u k) i j * fourierChar3 k x‖ ^ 2 :=
      funext fun x => re_sq_eq_norm_sq36 (him x)
    rw [hpt, step27_parseval_finite_trig_poly]
  have hint_ij : ∀ i ∈ (Finset.univ : Finset (Fin 3)),
      MeasureTheory.Integrable (fun x : Torus3 => ∑ j : Fin 3, (physVortGradMatR K u x i j) ^ 2)
        torus3Haar := fun i _ =>
    (continuous_finsetSum36 Finset.univ (fun j x => (physVortGradMatR K u x i j) ^ 2) fun j _ =>
      (continuous_physVortGradMatR36 K u i j).pow 2).integrable_of_hasCompactSupport
      (HasCompactSupport.of_compactSpace _)
  have hint_j : ∀ i j : Fin 3,
      MeasureTheory.Integrable (fun x : Torus3 => (physVortGradMatR K u x i j) ^ 2) torus3Haar :=
    fun i j =>
      ((continuous_physVortGradMatR36 K u i j).pow 2).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
  have hpal_eq :
      ∫ x : Torus3, frobSq3R (physVortGradMatR K u x) ∂torus3Haar =
        galerkinPalinstrophy K (fun _ => u) 0 := by
    unfold frobSq3R
    rw [MeasureTheory.integral_finsetSum Finset.univ hint_ij]
    have hswap :
        ∑ i : Fin 3, ∫ x : Torus3, ∑ j : Fin 3, (physVortGradMatR K u x i j) ^ 2 ∂torus3Haar =
          ∑ k ∈ K, ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierVortGrad3 k (u k) i j‖ ^ 2 := by
      have h1 :
          ∑ i : Fin 3, ∫ x : Torus3, ∑ j : Fin 3, (physVortGradMatR K u x i j) ^ 2 ∂torus3Haar =
            ∑ i : Fin 3, ∑ j : Fin 3, ∑ k ∈ K, ‖fourierVortGrad3 k (u k) i j‖ ^ 2 := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [MeasureTheory.integral_finsetSum Finset.univ fun j _ => hint_j i j]
        exact Finset.sum_congr rfl fun j _ => hcomp i j
      rw [h1]
      simp_rw [Finset.sum_comm (s := Finset.univ) (t := K)]
    rw [hswap]
    unfold galerkinPalinstrophy
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [fourier_vortGrad_normSq_mode36]
    rw [← (step28_mode_enstrophy_eq_two_strain_eq_grad k (u k) (hdiv k hk)).1]
    have hvisc :
        ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierGrad3 k (u k) i j‖ ^ 2 =
          4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u k r‖ ^ 2 := by
      simp only [Complex.sq_norm, Complex.normSq_apply, fourierGrad3, Fin.sum_univ_three,
        normSq3R, dot3R, kVec, Complex.mul_re, Complex.mul_im, Complex.ofReal_re,
        Complex.ofReal_im, Complex.intCast_re, Complex.intCast_im, Complex.I_re, Complex.I_im,
        zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
      ring
    rw [hvisc]
    ring
  have hcont_frob : Continuous (fun x : Torus3 => frobSq3R (physVortGradMatR K u x)) :=
    continuous_frobSq_physVortGrad36 K u
  have hint_frob :
      MeasureTheory.Integrable (fun x : Torus3 => frobSq3R (physVortGradMatR K u x)) torus3Haar :=
    hcont_frob.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
  have hcont_normSq : Continuous (fun x : Torus3 => normSq3R (physVortVecR K u x)) :=
    continuous_normSq_physVort36 K u
  have hmset : MeasurableSet {x : Torus3 | normSq3R (physVortVecR K u x) = 0} :=
    (isClosed_eq hcont_normSq continuous_const).measurableSet
  have hcont_num_mag :
      Continuous (fun x : Torus3 =>
        ∑ j : Fin 3, (∑ i : Fin 3, physVortVecR K u x i * physVortGradMatR K u x i j) ^ 2) :=
    continuous_finsetSum36 Finset.univ _ fun j _ =>
      (continuous_finsetSum36 Finset.univ _ fun i _ =>
        (continuous_physVortVecR36 K u i).mul (continuous_physVortGradMatR36 K u i j)).pow 2
  have hcont_num_dir :
      Continuous (fun x : Torus3 =>
        ∑ j : Fin 3, normSq3R (cross3R (physVortVecR K u x) (fun i => physVortGradMatR K u x i j))) :=
    continuous_finsetSum36 Finset.univ _ fun j _ => by
      unfold normSq3R dot3R cross3R
      exact continuous_finsetSum36 Finset.univ _ fun l _ => by
        fin_cases l
        · exact (((continuous_physVortVecR36 K u 1).mul (continuous_physVortGradMatR36 K u 2 j)).sub
            ((continuous_physVortVecR36 K u 2).mul (continuous_physVortGradMatR36 K u 1 j))).mul
            (((continuous_physVortVecR36 K u 1).mul (continuous_physVortGradMatR36 K u 2 j)).sub
            ((continuous_physVortVecR36 K u 2).mul (continuous_physVortGradMatR36 K u 1 j)))
        · exact (((continuous_physVortVecR36 K u 2).mul (continuous_physVortGradMatR36 K u 0 j)).sub
            ((continuous_physVortVecR36 K u 0).mul (continuous_physVortGradMatR36 K u 2 j))).mul
            (((continuous_physVortVecR36 K u 2).mul (continuous_physVortGradMatR36 K u 0 j)).sub
            ((continuous_physVortVecR36 K u 0).mul (continuous_physVortGradMatR36 K u 2 j)))
        · exact (((continuous_physVortVecR36 K u 0).mul (continuous_physVortGradMatR36 K u 1 j)).sub
            ((continuous_physVortVecR36 K u 1).mul (continuous_physVortGradMatR36 K u 0 j))).mul
            (((continuous_physVortVecR36 K u 0).mul (continuous_physVortGradMatR36 K u 1 j)).sub
            ((continuous_physVortVecR36 K u 1).mul (continuous_physVortGradMatR36 K u 0 j)))
  have hmeas_mag :
      Measurable (fun x : Torus3 => vortMagGradSqDens (physVortVecR K u x) (physVortGradMatR K u x)) :=
    Measurable.ite hmset hcont_frob.measurable (hcont_num_mag.measurable.div hcont_normSq.measurable)
  have hmeas_dir :
      Measurable (fun x : Torus3 => vortDirGradSqDens (physVortVecR K u x) (physVortGradMatR K u x)) :=
    Measurable.ite hmset measurable_const (hcont_num_dir.measurable.div hcont_normSq.measurable)
  have hint_mag :
      MeasureTheory.Integrable
        (fun x : Torus3 => vortMagGradSqDens (physVortVecR K u x) (physVortGradMatR K u x))
        torus3Haar := by
    refine hint_frob.mono' hmeas_mag.aestronglyMeasurable (Filter.Eventually.of_forall fun x => ?_)
    have hpt := step36_pointwise_pythagorean_vorticity_gradient_split
      (physVortVecR K u x) (physVortGradMatR K u x)
    rw [Real.norm_of_nonneg hpt.1]
    linarith [hpt.2.1, hpt.2.2.1]
  have hint_dir :
      MeasureTheory.Integrable
        (fun x : Torus3 => vortDirGradSqDens (physVortVecR K u x) (physVortGradMatR K u x))
        torus3Haar := by
    refine hint_frob.mono' hmeas_dir.aestronglyMeasurable (Filter.Eventually.of_forall fun x => ?_)
    have hpt := step36_pointwise_pythagorean_vorticity_gradient_split
      (physVortVecR K u x) (physVortGradMatR K u x)
    rw [Real.norm_of_nonneg hpt.2.1]
    linarith [hpt.1, hpt.2.2.1]
  have hmag_nn : 0 ≤ physPalinstrophyMag K u :=
    MeasureTheory.integral_nonneg fun x =>
      (step36_pointwise_pythagorean_vorticity_gradient_split
        (physVortVecR K u x) (physVortGradMatR K u x)).1
  have hdir_nn : 0 ≤ physPalinstrophyDir K u :=
    MeasureTheory.integral_nonneg fun x =>
      (step36_pointwise_pythagorean_vorticity_gradient_split
        (physVortVecR K u x) (physVortGradMatR K u x)).2.1
  have hsum_eq :
      galerkinPalinstrophy K (fun _ => u) 0 =
        physPalinstrophyMag K u + physPalinstrophyDir K u := by
    rw [← hpal_eq]
    unfold physPalinstrophyMag physPalinstrophyDir
    rw [← MeasureTheory.integral_add hint_mag hint_dir]
    refine MeasureTheory.integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
    exact (step36_pointwise_pythagorean_vorticity_gradient_split
      (physVortVecR K u x) (physVortGradMatR K u x)).2.2.1.symm
  exact ⟨hpal_eq, hmag_nn, hdir_nn, hsum_eq⟩

/-! ### Pillar B: Unforced High-Frequency Viscous Burn-Off (Theorem 4) -/

/-- **Theorem 4 — Unforced (`f ≡ 0`) High-Frequency Viscous Tax & Pulse Burn-Off**:
for any high-frequency cutoff `kSqCut : ℕ`, `Ω = Ω_low + Ω_hf` and `P = P_low + P_hf` with
`P_hf ≥ 4π² kSqCut Ω_hf`, giving `2ν P_low + 8π² ν kSqCut Ω_hf ≤ 2ν P`. When nonlinear HF
pumping rate `α` stays subcritical (`< 8π² ν kSqCut`), HF oscillatory pulses decay exponentially. -/
theorem step36_unforced_hf_band_viscous_tax_and_burnoff
    (K : Finset (Fin 3 → ℤ)) (ν : ℝ) (kSqCut : ℕ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) (hν : 0 < ν) :
    (∀ t : ℝ,
      galerkinEnstrophy K u t =
          galerkinLowEnstrophy K kSqCut u t + galerkinHighEnstrophy K kSqCut u t ∧
        galerkinPalinstrophy K u t =
          galerkinLowPalinstrophy K kSqCut u t + galerkinHighPalinstrophy K kSqCut u t ∧
        4 * Real.pi ^ 2 * (kSqCut : ℝ) * galerkinHighEnstrophy K kSqCut u t ≤
          galerkinHighPalinstrophy K kSqCut u t ∧
        2 * ν * galerkinLowPalinstrophy K kSqCut u t +
            8 * Real.pi ^ 2 * ν * (kSqCut : ℝ) * galerkinHighEnstrophy K kSqCut u t ≤
          2 * ν * galerkinPalinstrophy K u t) ∧
      (∀ (T α : ℝ) (D_hf : ℝ → ℝ), 0 ≤ T →
        (∀ t ∈ Set.Icc 0 T, HasDerivAt (galerkinHighEnstrophy K kSqCut u) (D_hf t) t) →
        (∀ t ∈ Set.Icc 0 T,
          D_hf t ≤ -2 * ν * galerkinHighPalinstrophy K kSqCut u t +
            α * galerkinHighEnstrophy K kSqCut u t) →
        galerkinHighEnstrophy K kSqCut u T ≤
          galerkinHighEnstrophy K kSqCut u 0 *
            Real.exp (-(8 * Real.pi ^ 2 * ν * (kSqCut : ℝ) - α) * T)) := by
  have hpart1 : ∀ t : ℝ,
      galerkinEnstrophy K u t =
          galerkinLowEnstrophy K kSqCut u t + galerkinHighEnstrophy K kSqCut u t ∧
        galerkinPalinstrophy K u t =
          galerkinLowPalinstrophy K kSqCut u t + galerkinHighPalinstrophy K kSqCut u t ∧
        4 * Real.pi ^ 2 * (kSqCut : ℝ) * galerkinHighEnstrophy K kSqCut u t ≤
          galerkinHighPalinstrophy K kSqCut u t ∧
        2 * ν * galerkinLowPalinstrophy K kSqCut u t +
            8 * Real.pi ^ 2 * ν * (kSqCut : ℝ) * galerkinHighEnstrophy K kSqCut u t ≤
          2 * ν * galerkinPalinstrophy K u t := by
    intro t
    have hΩ_split :
        galerkinEnstrophy K u t =
          galerkinLowEnstrophy K kSqCut u t + galerkinHighEnstrophy K kSqCut u t := by
      unfold galerkinEnstrophy galerkinLowEnstrophy galerkinHighEnstrophy
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun k _ => ?_
      by_cases hlt : kSqNat k < kSqCut
      · have hge : ¬(kSqCut ≤ kSqNat k) := not_le.mpr hlt
        simp [hlt, hge]
      · have hge : kSqCut ≤ kSqNat k := le_of_not_gt hlt
        simp [hlt, hge]
    have hP_split :
        galerkinPalinstrophy K u t =
          galerkinLowPalinstrophy K kSqCut u t + galerkinHighPalinstrophy K kSqCut u t := by
      unfold galerkinPalinstrophy galerkinLowPalinstrophy galerkinHighPalinstrophy
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun k _ => ?_
      by_cases hlt : kSqNat k < kSqCut
      · have hge : ¬(kSqCut ≤ kSqNat k) := not_le.mpr hlt
        simp [hlt, hge]
      · have hge : kSqCut ≤ kSqNat k := le_of_not_gt hlt
        simp [hlt, hge]
    have hhf_ge :
        4 * Real.pi ^ 2 * (kSqCut : ℝ) * galerkinHighEnstrophy K kSqCut u t ≤
          galerkinHighPalinstrophy K kSqCut u t := by
      unfold galerkinHighEnstrophy galerkinHighPalinstrophy
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun k hk => ?_
      by_cases hge : kSqCut ≤ kSqNat k
      · simp only [hge, ↓reduceIte]
        have hvisc :
            ∑ r : Fin 3, ‖fourierVort3 k (u t k) r‖ ^ 2 =
              4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2 := by
          rw [← (step28_mode_enstrophy_eq_two_strain_eq_grad k (u t k) (hsol.divFree t k hk)).1]
          simp only [Complex.sq_norm, Complex.normSq_apply, fourierGrad3, Fin.sum_univ_three,
            normSq3R, dot3R, kVec, Complex.mul_re, Complex.mul_im, Complex.ofReal_re,
            Complex.ofReal_im, Complex.intCast_re, Complex.intCast_im, Complex.I_re, Complex.I_im,
            zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
          ring
        rw [hvisc]
        have hk_le : (kSqCut : ℝ) ≤ normSq3R (kVec k) := by
          rw [← kSqNat_cast_eq_normSq3R36]
          exact Nat.cast_le.mpr hge
        have hsq :
            (kSqCut : ℝ) * normSq3R (kVec k) ≤ (normSq3R (kVec k)) ^ 2 := by
          have hnn : 0 ≤ normSq3R (kVec k) := step27_normSq3R_nonneg _
          nlinarith
        have hnn_u : 0 ≤ ∑ r : Fin 3, ‖u t k r‖ ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
        have hmul :
            16 * Real.pi ^ 4 * ((kSqCut : ℝ) * normSq3R (kVec k)) * ∑ r : Fin 3, ‖u t k r‖ ^ 2 ≤
              16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2 * ∑ r : Fin 3, ‖u t k r‖ ^ 2 :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hsq (by positivity)) hnn_u
        linarith
      · simp [hge]
    have htax :
        2 * ν * galerkinLowPalinstrophy K kSqCut u t +
            8 * Real.pi ^ 2 * ν * (kSqCut : ℝ) * galerkinHighEnstrophy K kSqCut u t ≤
          2 * ν * galerkinPalinstrophy K u t := by
      have hmul := mul_le_mul_of_nonneg_left hhf_ge (mul_nonneg zero_le_two hν.le)
      rw [hP_split]
      linarith
    exact ⟨hΩ_split, hP_split, hhf_ge, htax⟩
  refine ⟨hpart1, ?_⟩
  intro T α D_hf hT hD_deriv hD_ineq
  let rate : ℝ := -(8 * Real.pi ^ 2 * ν * (kSqCut : ℝ) - α)
  refine step29_gronwall_antideriv hT (galerkinHighEnstrophy K kSqCut u) D_hf
    (fun t => rate * t) (fun _ => rate) hD_deriv
    (fun t _ => by
      have hid := (hasDerivAt_id t).const_mul rate
      simpa using hid)
    (by simp) ?_
  intro t ht
  have hhf := (hpart1 t).2.2.1
  have hmul : 8 * Real.pi ^ 2 * ν * (kSqCut : ℝ) * galerkinHighEnstrophy K kSqCut u t ≤
      2 * ν * galerkinHighPalinstrophy K kSqCut u t := by
    have h2ν := mul_le_mul_of_nonneg_left hhf (mul_nonneg zero_le_two hν.le)
    linarith
  have h1 := hD_ineq t ht
  have h2 : D_hf t ≤
      (-8 * Real.pi ^ 2 * ν * (kSqCut : ℝ) + α) * galerkinHighEnstrophy K kSqCut u t := by
    linarith
  have hrate : (-8 * Real.pi ^ 2 * ν * (kSqCut : ℝ) + α) = rate := by
    dsimp only [rate]; ring
  rwa [← hrate]

/-! ### Pillar C: Directional-Coherence Depletion & Global Regularity (Theorems 5–8) -/

/-- **Theorem 5 — Exact Directional-Depletion Enstrophy Differential Inequality**:
applying Young's inequality ONLY against `physPalinstrophyDir` preserves the ENTIRE magnitude
dissipation `2ν P_mag` untouched:
`Ω'(t) + 2ν P_mag(t) + ν P_dir(t) ≤ (C_CF² / ν) Ω(t)`. -/
theorem step36_directional_depletion_enstrophy_differential_inequality
    (K : Finset (Fin 3 → ℤ)) (ν : ℝ) (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hsol : IsGalerkinNSSolution K ν u) (hν : 0 < ν) (t C_CF : ℝ) (_hCF : 0 ≤ C_CF)
    (hstretch :
      |∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar| ≤
        C_CF * Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (physPalinstrophyDir K (u t))) :
    let Ω'_t : ℝ :=
      -2 * ν * galerkinPalinstrophy K u t +
        2 * ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar
    HasDerivAt (galerkinEnstrophy K u) Ω'_t t ∧
      Ω'_t + 2 * ν * physPalinstrophyMag K (u t) + ν * physPalinstrophyDir K (u t) ≤
        (C_CF ^ 2 / ν) * galerkinEnstrophy K u t ∧
      Ω'_t + ν * galerkinPalinstrophy K u t ≤ (C_CF ^ 2 / ν) * galerkinEnstrophy K u t := by
  dsimp only
  have hderiv := (step32_galerkin_enstrophy_exact_phys_betchov_ode K ν u hsol t).1
  obtain ⟨_, hmag_nn, _, hsplit⟩ := step36_phys_palinstrophy_eq_galerkin_and_pythagorean_split
    K hsol.symK (u t) (hsol.realField t) (hsol.divFree t)
  change galerkinPalinstrophy K u t =
    physPalinstrophyMag K (u t) + physPalinstrophyDir K (u t) at hsplit
  have hΩ_nn : 0 ≤ galerkinEnstrophy K u t := by
    unfold galerkinEnstrophy
    exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hdir_nn : 0 ≤ physPalinstrophyDir K (u t) :=
    (step36_phys_palinstrophy_eq_galerkin_and_pythagorean_split
      K hsol.symK (u t) (hsol.realField t) (hsol.divFree t)).2.2.1
  have hyoung :
      2 * C_CF * Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (physPalinstrophyDir K (u t)) ≤
        ν * physPalinstrophyDir K (u t) + (C_CF ^ 2 / ν) * galerkinEnstrophy K u t := by
    have hsq :
        0 ≤ (Real.sqrt ν * Real.sqrt (physPalinstrophyDir K (u t)) -
          (C_CF / Real.sqrt ν) * Real.sqrt (galerkinEnstrophy K u t)) ^ 2 := sq_nonneg _
    have hν_sq : Real.sqrt ν ^ 2 = ν := Real.sq_sqrt hν.le
    have hP_sq : Real.sqrt (physPalinstrophyDir K (u t)) ^ 2 = physPalinstrophyDir K (u t) :=
      Real.sq_sqrt hdir_nn
    have hΩ_sq : Real.sqrt (galerkinEnstrophy K u t) ^ 2 = galerkinEnstrophy K u t :=
      Real.sq_sqrt hΩ_nn
    have hsqrt_ν_ne : Real.sqrt ν ≠ 0 := (Real.sqrt_pos.mpr hν).ne'
    have hexpand :
        (Real.sqrt ν * Real.sqrt (physPalinstrophyDir K (u t)) -
            (C_CF / Real.sqrt ν) * Real.sqrt (galerkinEnstrophy K u t)) ^ 2 =
          Real.sqrt ν ^ 2 * Real.sqrt (physPalinstrophyDir K (u t)) ^ 2 +
            (C_CF ^ 2 / Real.sqrt ν ^ 2) * Real.sqrt (galerkinEnstrophy K u t) ^ 2 -
            2 * C_CF * Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (physPalinstrophyDir K (u t)) := by
      field_simp [hsqrt_ν_ne]
      ring
    rw [hexpand, hν_sq, hP_sq, hΩ_sq] at hsq
    linarith
  have hS_le :
      2 * ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar ≤
        ν * physPalinstrophyDir K (u t) + (C_CF ^ 2 / ν) * galerkinEnstrophy K u t := by
    have habs := (abs_le.mp hstretch).2
    linarith
  have hineq1 :
      (-2 * ν * galerkinPalinstrophy K u t +
          2 * ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x)
            ∂torus3Haar) +
        2 * ν * physPalinstrophyMag K (u t) + ν * physPalinstrophyDir K (u t) ≤
          (C_CF ^ 2 / ν) * galerkinEnstrophy K u t := by
    have hP_eq :
        2 * ν * galerkinPalinstrophy K u t =
          2 * ν * physPalinstrophyMag K (u t) + 2 * ν * physPalinstrophyDir K (u t) := by
      rw [hsplit]; ring
    linarith
  have hνmag : 0 ≤ ν * physPalinstrophyMag K (u t) := mul_nonneg hν.le hmag_nn
  have hineq2 :
      (-2 * ν * galerkinPalinstrophy K u t +
          2 * ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x)
            ∂torus3Haar) +
        ν * galerkinPalinstrophy K u t ≤ (C_CF ^ 2 / ν) * galerkinEnstrophy K u t := by
    have hP_eq2 :
        ν * galerkinPalinstrophy K u t =
          ν * physPalinstrophyMag K (u t) + ν * physPalinstrophyDir K (u t) := by
      rw [hsplit]; ring
    linarith
  exact ⟨hderiv, hineq1, hineq2⟩

/-- **Theorem 6 — Directional-Coherence `L²_t` CF Uniform-in-`K` Global `H¹ ∩ L²_t H²` Regularity**:
for ANY arbitrarily large initial data, if `∫₀ᵀ C_CF(t)² dt < ∞` uniformly in `K`, then
`Ω(T) + ν ∫₀ᵀ P(t) dt ≤ Ω(0) exp((1/ν) ∫₀ᵀ C_CF(s)² ds)`. -/
theorem step36_directional_coherence_L2_CF_global_regularity
    (K : Finset (Fin 3 → ℤ)) (ν T : ℝ) (hν : 0 < ν) (hT : 0 ≤ T)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    (C_CF : ℝ → ℝ) (hCF_cont : Continuous C_CF) (hCF_nn : ∀ t ∈ Set.Icc 0 T, 0 ≤ C_CF t)
    (hstretch : ∀ t ∈ Set.Icc 0 T,
      |∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar| ≤
        C_CF t * Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (physPalinstrophyDir K (u t))) :
    let I_CF : ℝ := (1 / ν) * ∫ s in (0 : ℝ)..T, (C_CF s) ^ 2
    galerkinEnstrophy K u T ≤ galerkinEnstrophy K u 0 * Real.exp I_CF ∧
      galerkinEnstrophy K u T + ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t ≤
        galerkinEnstrophy K u 0 * Real.exp I_CF := by
  dsimp only
  let g : ℝ → ℝ := fun t => (C_CF t) ^ 2 / ν
  have hg_cont : Continuous g := (hCF_cont.pow 2).div_const ν
  have hg_nn : ∀ t ∈ Set.Icc 0 T, 0 ≤ g t := fun t _ => div_nonneg (sq_nonneg _) hν.le
  have hineq : ∀ t ∈ Set.Icc 0 T,
      (-2 * ν * galerkinPalinstrophy K u t +
          2 * ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x)
            ∂torus3Haar) +
        ν * galerkinPalinstrophy K u t ≤ g t * galerkinEnstrophy K u t := fun t ht =>
    (step36_directional_depletion_enstrophy_differential_inequality K ν u hsol hν t
      (C_CF t) (hCF_nn t ht) (hstretch t ht)).2.2
  have hres := directional_gronwall_and_integrated_palinstrophy36 K ν T hν hT u hsol g hg_cont
    hg_nn hineq
  have hI_eq : (∫ s in (0 : ℝ)..T, g s) = (1 / ν) * ∫ s in (0 : ℝ)..T, (C_CF s) ^ 2 := by
    have hfun : g = fun s => (1 / ν) * (C_CF s) ^ 2 := funext fun s => by
      dsimp only [g]; ring
    rw [hfun, intervalIntegral.integral_const_mul (1 / ν) (fun s => (C_CF s) ^ 2)]
  rwa [hI_eq] at hres

/-- **Theorem 7 — Scale-Critical Directional Coherence + Leray–Hopf Time-Independent Global Regularity**:
whenever `|∫ ω · Sω| ≤ c Ω(t) √P_dir(t)` and `P_dir(t) ≤ η P(t)` (`0 ≤ η ≤ 1`), coupling with Step 29's
Leray–Hopf global energy bound `ν ∫₀ᵀ Ω ≤ E(0)` yields the **time-independent** arbitrary-large-data
global bound `Ω(T) + ν ∫₀ᵀ P(t) dt ≤ Ω(0) exp(η c² E(0) / ν²)`. -/
theorem step36_scale_critical_CF_leray_hopf_time_independent_regularity
    (K : Finset (Fin 3 → ℤ)) (ν T c η : ℝ) (hν : 0 < ν) (hT : 0 ≤ T)
    (hc : 0 ≤ c) (hη0 : 0 ≤ η) (_hη1 : η ≤ 1)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    (hstretch : ∀ t ∈ Set.Icc 0 T,
      |∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar| ≤
        c * galerkinEnstrophy K u t * Real.sqrt (physPalinstrophyDir K (u t)))
    (hdir_share : ∀ t ∈ Set.Icc 0 T,
      physPalinstrophyDir K (u t) ≤ η * galerkinPalinstrophy K u t) :
    galerkinEnstrophy K u T ≤
        galerkinEnstrophy K u 0 * Real.exp (η * c ^ 2 * galerkinEnergy K u 0 / ν ^ 2) ∧
      galerkinEnstrophy K u T + ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t ≤
        galerkinEnstrophy K u 0 * Real.exp (η * c ^ 2 * galerkinEnergy K u 0 / ν ^ 2) := by
  let g : ℝ → ℝ := fun t => (η * c ^ 2 / ν) * galerkinEnstrophy K u t
  have hΩ_cont : Continuous (galerkinEnstrophy K u) := galerkin_enstrophy_continuous36 K ν u hsol
  have hg_cont : Continuous g := continuous_const.mul hΩ_cont
  have hΩ_nn : ∀ t : ℝ, 0 ≤ galerkinEnstrophy K u t := fun t => by
    unfold galerkinEnstrophy
    exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hg_nn : ∀ t ∈ Set.Icc 0 T, 0 ≤ g t := fun t _ =>
    mul_nonneg (div_nonneg (mul_nonneg hη0 (sq_nonneg c)) hν.le) (hΩ_nn t)
  have hineq : ∀ t ∈ Set.Icc 0 T,
      (-2 * ν * galerkinPalinstrophy K u t +
          2 * ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x)
            ∂torus3Haar) +
        ν * galerkinPalinstrophy K u t ≤ g t * galerkinEnstrophy K u t := by
    intro t ht
    have hP_nn : 0 ≤ galerkinPalinstrophy K u t := by
      unfold galerkinPalinstrophy
      exact Finset.sum_nonneg fun _ _ =>
        mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    have hsqrt_dir : Real.sqrt (physPalinstrophyDir K (u t)) ≤
        Real.sqrt η * Real.sqrt (galerkinPalinstrophy K u t) := by
      rw [← Real.sqrt_mul hη0]
      exact Real.sqrt_le_sqrt (hdir_share t ht)
    have hC_CF : c * Real.sqrt η * Real.sqrt (galerkinEnstrophy K u t) ≥ 0 :=
      mul_nonneg (mul_nonneg hc (Real.sqrt_nonneg η)) (Real.sqrt_nonneg (galerkinEnstrophy K u t))
    have h1 :
        c * galerkinEnstrophy K u t * Real.sqrt (physPalinstrophyDir K (u t)) ≤
          (c * Real.sqrt η * Real.sqrt (galerkinEnstrophy K u t)) *
            Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (galerkinPalinstrophy K u t) := by
      have hΩ_sq : Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (galerkinEnstrophy K u t) =
          galerkinEnstrophy K u t := Real.mul_self_sqrt (hΩ_nn t)
      have hmul := mul_le_mul_of_nonneg_left hsqrt_dir (mul_nonneg hc (hΩ_nn t))
      calc
        c * galerkinEnstrophy K u t * Real.sqrt (physPalinstrophyDir K (u t))
            ≤ c * galerkinEnstrophy K u t * (Real.sqrt η * Real.sqrt (galerkinPalinstrophy K u t)) := hmul
        _ = (c * Real.sqrt η * (Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (galerkinEnstrophy K u t))) *
              Real.sqrt (galerkinPalinstrophy K u t) := by rw [hΩ_sq]; ring
        _ = (c * Real.sqrt η * Real.sqrt (galerkinEnstrophy K u t)) *
              Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (galerkinPalinstrophy K u t) := by ring
    have hS_le :
        2 * ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar ≤
          ν * galerkinPalinstrophy K u t + g t * galerkinEnstrophy K u t := by
      have habs :
          |∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar| ≤
            (c * Real.sqrt η * Real.sqrt (galerkinEnstrophy K u t)) *
              Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (galerkinPalinstrophy K u t) :=
        le_trans (hstretch t ht) h1
      have hyoung_sq :
          0 ≤ (Real.sqrt ν * Real.sqrt (galerkinPalinstrophy K u t) -
            (c * Real.sqrt η / Real.sqrt ν) * galerkinEnstrophy K u t) ^ 2 := sq_nonneg _
      have hexp :
          (Real.sqrt ν * Real.sqrt (galerkinPalinstrophy K u t) -
              (c * Real.sqrt η / Real.sqrt ν) * galerkinEnstrophy K u t) ^ 2 =
            ν * galerkinPalinstrophy K u t +
              (c ^ 2 * η / ν) * galerkinEnstrophy K u t * galerkinEnstrophy K u t -
              2 * (c * Real.sqrt η * galerkinEnstrophy K u t) *
                Real.sqrt (galerkinPalinstrophy K u t) := by
        have hsqrt_ν_ne : Real.sqrt ν ≠ 0 := (Real.sqrt_pos.mpr hν).ne'
        rw [sub_sq, mul_pow, mul_pow, div_pow, mul_pow, Real.sq_sqrt hν.le, Real.sq_sqrt hP_nn,
          Real.sq_sqrt hη0]
        field_simp [hsqrt_ν_ne]
        ring
      have h1_alt :
          c * galerkinEnstrophy K u t * Real.sqrt (physPalinstrophyDir K (u t)) ≤
            (c * Real.sqrt η * galerkinEnstrophy K u t) *
              Real.sqrt (galerkinPalinstrophy K u t) := by
        have hmul := mul_le_mul_of_nonneg_left hsqrt_dir (mul_nonneg hc (hΩ_nn t))
        calc
          c * galerkinEnstrophy K u t * Real.sqrt (physPalinstrophyDir K (u t))
              ≤ c * galerkinEnstrophy K u t * (Real.sqrt η * Real.sqrt (galerkinPalinstrophy K u t)) := hmul
          _ = (c * Real.sqrt η * galerkinEnstrophy K u t) * Real.sqrt (galerkinPalinstrophy K u t) := by
            ring
      have habs :
          |∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar| ≤
            (c * Real.sqrt η * galerkinEnstrophy K u t) *
              Real.sqrt (galerkinPalinstrophy K u t) :=
        le_trans (hstretch t ht) h1_alt
      rw [hexp] at hyoung_sq
      have habs2 := (abs_le.mp habs).2
      have hg_eq : g t * galerkinEnstrophy K u t =
          (c ^ 2 * η / ν) * galerkinEnstrophy K u t * galerkinEnstrophy K u t := by
        dsimp only [g]; ring
      linarith
    linarith
  have hres := directional_gronwall_and_integrated_palinstrophy36 K ν T hν hT u hsol g hg_cont
    hg_nn hineq
  have hleray := (step29_leray_hopf_energy_equality_and_bound K ν T u hsol hν.le hT).2.2
  have hI_le : (∫ s in (0 : ℝ)..T, g s) ≤ η * c ^ 2 * galerkinEnergy K u 0 / ν ^ 2 := by
    have hfun : g = fun s => (η * c ^ 2 / ν) * galerkinEnstrophy K u s := rfl
    rw [hfun, intervalIntegral.integral_const_mul (η * c ^ 2 / ν) (galerkinEnstrophy K u)]
    have hint_le : ∫ s in (0 : ℝ)..T, galerkinEnstrophy K u s ≤ galerkinEnergy K u 0 / ν :=
      (le_div_iff₀' hν).mpr hleray
    have hmul := mul_le_mul_of_nonneg_left hint_le (div_nonneg (mul_nonneg hη0 (sq_nonneg c)) hν.le)
    have hcomb : (η * c ^ 2 / ν) * (galerkinEnergy K u 0 / ν) =
        η * c ^ 2 * galerkinEnergy K u 0 / ν ^ 2 := by ring
    linarith
  have hexp_le :
      galerkinEnstrophy K u 0 * Real.exp (∫ s in (0 : ℝ)..T, g s) ≤
        galerkinEnstrophy K u 0 * Real.exp (η * c ^ 2 * galerkinEnergy K u 0 / ν ^ 2) :=
    mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hI_le) (hΩ_nn 0)
  exact ⟨le_trans hres.1 hexp_le, le_trans hres.2 hexp_le⟩

/-- **Theorem 8 — Directional-Share `η³` Cubic Wall Compression & Parallel-Vortex `P_dir = 0` Decay**:
(A) When directional palinstrophy satisfies `P_dir ≤ η P`, the cubic enstrophy threshold compresses by
factor `η³` via exact 4-variable AM-GM (`Ω' + ν P ≤ (27/(16ν³)) η³ C₀⁴ Ω³`);
(B) For parallel vortex lines (`P_dir = 0` on `[0, T]` with `0 ∉ K`), stretching vanishes
identically, `Ω(T) + 2ν ∫₀ᵀ P = Ω(0)`, and `Ω(T) ≤ Ω(0) exp(-8π² ν T)` for ALL large data. -/
theorem step36_directional_share_cubic_compression_and_parallel_vortex_decay
    (K : Finset (Fin 3 → ℤ)) (ν : ℝ) (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hsol : IsGalerkinNSSolution K ν u) (hν : 0 < ν) :
    (∀ (t C0 η : ℝ), 0 ≤ C0 → 0 ≤ η →
      (∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x)
          ∂torus3Haar) ^ 4 ≤
        C0 ^ 4 * (galerkinEnstrophy K u t) ^ 3 * (physPalinstrophyDir K (u t)) ^ 3 →
      physPalinstrophyDir K (u t) ≤ η * galerkinPalinstrophy K u t →
      (-2 * ν * galerkinPalinstrophy K u t +
          2 * ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x)
            ∂torus3Haar) +
        ν * galerkinPalinstrophy K u t ≤
          (27 / (16 * ν ^ 3)) * η ^ 3 * C0 ^ 4 * (galerkinEnstrophy K u t) ^ 3) ∧
      (∀ (T : ℝ), (0 : Fin 3 → ℤ) ∉ K → 0 ≤ T →
        (∀ t ∈ Set.Icc 0 T, physPalinstrophyDir K (u t) = 0) →
        (∀ t ∈ Set.Icc 0 T, ∃ C_CF : ℝ, 0 ≤ C_CF ∧
          |∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x)
              ∂torus3Haar| ≤
            C_CF * Real.sqrt (galerkinEnstrophy K u t) *
              Real.sqrt (physPalinstrophyDir K (u t))) →
        (∀ t ∈ Set.Icc 0 T,
          ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x)
            ∂torus3Haar = 0) ∧
        galerkinEnstrophy K u T + 2 * ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t =
          galerkinEnstrophy K u 0 ∧
        galerkinEnstrophy K u T ≤
          galerkinEnstrophy K u 0 * Real.exp (-8 * Real.pi ^ 2 * ν * T)) := by
  constructor
  · intro t C0 η hC0 hη h4 hshare
    set S : ℝ :=
      ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar
    set Ω : ℝ := galerkinEnstrophy K u t
    set P : ℝ := galerkinPalinstrophy K u t
    have hΩ_nn : 0 ≤ Ω := by
      unfold Ω galerkinEnstrophy
      exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hP_nn : 0 ≤ P := by
      unfold P galerkinPalinstrophy
      exact Finset.sum_nonneg fun _ _ =>
        mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    have hdir_nn : 0 ≤ physPalinstrophyDir K (u t) :=
      (step36_phys_palinstrophy_eq_galerkin_and_pythagorean_split
        K hsol.symK (u t) (hsol.realField t) (hsol.divFree t)).2.2.1
    have h4_P : S ^ 4 ≤ C0 ^ 4 * Ω ^ 3 * (η * P) ^ 3 := by
      refine le_trans h4 (mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ hdir_nn hshare 3) (mul_nonneg (pow_nonneg hC0 4) (pow_nonneg hΩ_nn 3)))
    have h2S_le : 2 * S ≤ ν * P + (27 / (16 * ν ^ 3)) * η ^ 3 * C0 ^ 4 * Ω ^ 3 := by
      let a : ℝ := ν * P
      let b : ℝ := (27 / (16 * ν ^ 3)) * η ^ 3 * C0 ^ 4 * Ω ^ 3
      have ha_nn : 0 ≤ a := mul_nonneg hν.le hP_nn
      have hb_nn : 0 ≤ b := by
        dsimp only [b]
        exact mul_nonneg (mul_nonneg (mul_nonneg (div_nonneg (by norm_num) (by positivity))
          (pow_nonneg hη 3)) (pow_nonneg hC0 4)) (pow_nonneg hΩ_nn 3)
      have h16_4 : (2 * S) ^ 4 ≤ (a + b) ^ 4 := by
        let u0 : ℝ := a / 3
        have hu0 : 0 ≤ u0 := by positivity
        have hpoly : (3 * u0 + b) ^ 4 - 256 * u0 ^ 3 * b =
            (u0 - b) ^ 2 * (81 * u0 ^ 2 + 14 * u0 * b + b ^ 2) := by ring
        have hfact_nn : 0 ≤ 81 * u0 ^ 2 + 14 * u0 * b + b ^ 2 := by
          have h1 : 0 ≤ 81 * u0 ^ 2 := by positivity
          have h2 : 0 ≤ 14 * u0 * b := mul_nonneg (mul_nonneg (by norm_num) hu0) hb_nn
          have h3 : 0 ≤ b ^ 2 := sq_nonneg b
          linarith
        have h256 : 256 * u0 ^ 3 * b ≤ (a + b) ^ 4 := by
          have h3u : 3 * u0 = a := by dsimp only [u0]; ring
          have hprod_nn : 0 ≤ (u0 - b) ^ 2 * (81 * u0 ^ 2 + 14 * u0 * b + b ^ 2) :=
            mul_nonneg (sq_nonneg _) hfact_nn
          rw [h3u] at hpoly
          linarith
        have hmatch : (2 * S) ^ 4 ≤ 256 * u0 ^ 3 * b := by
          have hrhs : 256 * u0 ^ 3 * b = 16 * (C0 ^ 4 * Ω ^ 3 * (η * P) ^ 3) := by
            dsimp only [u0, a, b]
            field_simp [hν.ne']
            ring
          rw [hrhs]
          calc
            (2 * S) ^ 4 = 16 * S ^ 4 := by ring
            _ ≤ 16 * (C0 ^ 4 * Ω ^ 3 * (η * P) ^ 3) :=
              mul_le_mul_of_nonneg_left h4_P (by norm_num)
        exact le_trans hmatch h256
      have hsum_nn : 0 ≤ a + b := add_nonneg ha_nn hb_nn
      by_contra hlt
      push Not at hlt
      have hpow4 : (a + b) ^ 4 < (2 * S) ^ 4 := pow_lt_pow_left₀ hlt hsum_nn (by norm_num)
      linarith
    linarith
  · intro T h0 hT hPdir0 hbound
    have hS0 : ∀ t ∈ Set.Icc 0 T,
        ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x)
          ∂torus3Haar = 0 := by
      intro t ht
      rcases hbound t ht with ⟨C_CF, _, hle⟩
      rw [hPdir0 t ht, Real.sqrt_zero, mul_zero] at hle
      exact abs_nonpos_iff.mp hle
    have hderiv0 : ∀ t ∈ Set.Icc 0 T,
        HasDerivAt (galerkinEnstrophy K u) (-2 * ν * galerkinPalinstrophy K u t) t := by
      intro t ht
      have hd := (step32_galerkin_enstrophy_exact_phys_betchov_ode K ν u hsol t).1
      rw [hS0 t ht, mul_zero, add_zero] at hd
      exact hd
    have hP_cont : Continuous (galerkinPalinstrophy K u) :=
      galerkin_palinstrophy_continuous36 K ν u hsol
    have hint_neg :
        IntervalIntegrable (fun t => -2 * ν * galerkinPalinstrophy K u t)
          MeasureTheory.volume 0 T :=
      (continuous_const.mul hP_cont).intervalIntegrable 0 T
    have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun t ht => hderiv0 t (by rwa [Set.uIcc_of_le hT] at ht)) hint_neg
    rw [intervalIntegral.integral_const_mul (-2 * ν) (galerkinPalinstrophy K u)] at hftc
    have hdiss :
        galerkinEnstrophy K u T + 2 * ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t =
          galerkinEnstrophy K u 0 := by linarith
    have hgron :
        galerkinEnstrophy K u T ≤ galerkinEnstrophy K u 0 * Real.exp (-8 * Real.pi ^ 2 * ν * T) := by
      let rate : ℝ := -8 * Real.pi ^ 2 * ν
      refine step29_gronwall_antideriv hT (galerkinEnstrophy K u)
        (fun t => -2 * ν * galerkinPalinstrophy K u t)
        (fun t => rate * t) (fun _ => rate) hderiv0
        (fun t _ => by
          have hid := (hasDerivAt_id t).const_mul rate
          simpa using hid)
        (by simp) ?_
      intro t _
      have hpoin := step30_poincare_palinstrophy_ge K h0 u t (hsol.divFree t)
      have hmul := mul_le_mul_of_nonneg_left hpoin (mul_nonneg zero_le_two hν.le)
      have hrate : rate * galerkinEnstrophy K u t =
          -2 * ν * (4 * Real.pi ^ 2 * galerkinEnstrophy K u t) := by
        dsimp only [rate]; ring
      linarith
    exact ⟨hS0, hdiss, hgron⟩

/-! ### Pillar D: Coupled `#2 ↔ #1` Bridge & Explicit 3D Tao Separation (Theorems 9–10) -/

/-- **Theorem 9 — Coupled `#2 ↔ #1` Coherence + Riesz Pressure-Hessian Bridge**:
unites Step 36 (`P = P_mag + P_dir`) with Step 34's continuum Pressure-Poisson & Calderón–Zygmund
laws (`Π_ωω = Π^{dev}_ωω + (1/3)((1/2)|ω|² - ‖S‖_F²)|ω|²`), proving the convex pressure brake
and coupled global regularity under EITHER Mechanism `#2` (directional coherence) OR Mechanism `#1`
(non-sheet `∫ det S ≥ 0`). -/
theorem step36_coupled_coherence_pressure_hessian_tao_barrier_bridge
    (K : Finset (Fin 3 → ℤ)) (hK : IsSymmetricCutoff K) :
    (∀ (u : (Fin 3 → ℤ) → Fin 3 → ℂ),
      IsRealFourierField K u → IsDivFreeOn K u →
      (∀ x : Torus3,
        quadForm3R (physPressureHessR K u x) (physVortVecR K u x) =
          quadForm3R (physPressureHessDevR K u x) (physVortVecR K u x) +
            (1 / 3 : ℝ) * ((1 / 2 : ℝ) * normSq3R (physVortVecR K u x) -
              frobSq3R (physStrainMatR K u x)) * normSq3R (physVortVecR K u x)) ∧
      (∀ x : Torus3,
        |quadForm3R (physPressureHessDevR K u x) (physVortVecR K u x)| ≤
          (1 / 3 : ℝ) * ((1 / 2 : ℝ) * normSq3R (physVortVecR K u x) -
            frobSq3R (physStrainMatR K u x)) * normSq3R (physVortVecR K u x) →
        0 ≤ quadForm3R (physPressureHessR K u x) (physVortVecR K u x)) ∧
      galerkinPalinstrophy K (fun _ => u) 0 =
        physPalinstrophyMag K u + physPalinstrophyDir K u ∧
      ∫ x : Torus3, frobSq3R (physPressureHessDevR K u x) ∂torus3Haar =
        (2 / 3 : ℝ) * ∫ x : Torus3,
          (frobSq3R (physStrainMatR K u x) - (1 / 2 : ℝ) * normSq3R (physVortVecR K u x)) ^ 2
          ∂torus3Haar) ∧
      (∀ (ν T c : ℝ) (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ),
        IsGalerkinNSSolution K ν u → 0 < ν → 0 ≤ T → 0 ≤ c →
        ((∀ t ∈ Set.Icc 0 T,
            |∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x)
                ∂torus3Haar| ≤
              c * galerkinEnstrophy K u t * Real.sqrt (physPalinstrophyDir K (u t))) ∨
          (∀ t ∈ Set.Icc 0 T,
            0 ≤ ∫ x : Torus3, Matrix.det (physStrainMatR K (u t) x) ∂torus3Haar)) →
        galerkinEnstrophy K u T ≤
            galerkinEnstrophy K u 0 * Real.exp (c ^ 2 * galerkinEnergy K u 0 / ν ^ 2) ∧
          galerkinEnstrophy K u T + ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t ≤
            galerkinEnstrophy K u 0 * Real.exp (c ^ 2 * galerkinEnergy K u 0 / ν ^ 2)) := by
  constructor
  · intro u hreal hdiv
    obtain ⟨htr, _, _⟩ := step34_phys_pressure_poisson_and_advection_helmholtz K hK u hreal hdiv
    obtain ⟨_, _, hcz_dev, _⟩ :=
      step34_phys_calderon_zygmund_pressure_hessian_isometry K hK u hreal hdiv
    obtain ⟨_, _, _, hsplit⟩ :=
      step36_phys_palinstrophy_eq_galerkin_and_pythagorean_split K hK u hreal hdiv
    have hq_id : ∀ x : Torus3,
        quadForm3R (physPressureHessR K u x) (physVortVecR K u x) =
          quadForm3R (physPressureHessDevR K u x) (physVortVecR K u x) +
            (1 / 3 : ℝ) * ((1 / 2 : ℝ) * normSq3R (physVortVecR K u x) -
              frobSq3R (physStrainMatR K u x)) * normSq3R (physVortVecR K u x) := by
      intro x
      have htr_x :
          Matrix.trace (physPressureHessR K u x) =
            (1 / 2 : ℝ) * normSq3R (physVortVecR K u x) - frobSq3R (physStrainMatR K u x) := by
        linarith [htr x]
      unfold quadForm3R physPressureHessDevR
      have hnorm : normSq3R (physVortVecR K u x) =
          physVortVecR K u x 0 ^ 2 + physVortVecR K u x 1 ^ 2 + physVortVecR K u x 2 ^ 2 := by
        unfold normSq3R dot3R; rw [Fin.sum_univ_three]; ring
      simp only [Matrix.of_apply, Fin.sum_univ_three, ↓reduceIte]
      rw [htr_x, hnorm]
      have h01 : ((0 : Fin 3) = 1) = False := by decide
      have h02 : ((0 : Fin 3) = 2) = False := by decide
      have h10 : ((1 : Fin 3) = 0) = False := by decide
      have h12 : ((1 : Fin 3) = 2) = False := by decide
      have h20 : ((2 : Fin 3) = 0) = False := by decide
      have h21 : ((2 : Fin 3) = 1) = False := by decide
      simp only [h01, h02, h10, h12, h20, h21, ↓reduceIte, sub_zero]
      ring
    have hbrake : ∀ x : Torus3,
        |quadForm3R (physPressureHessDevR K u x) (physVortVecR K u x)| ≤
          (1 / 3 : ℝ) * ((1 / 2 : ℝ) * normSq3R (physVortVecR K u x) -
            frobSq3R (physStrainMatR K u x)) * normSq3R (physVortVecR K u x) →
        0 ≤ quadForm3R (physPressureHessR K u x) (physVortVecR K u x) := by
      intro x hdom
      rw [hq_id x]
      have habs := (abs_le.mp hdom).1
      linarith
    exact ⟨hq_id, hbrake, hsplit, hcz_dev⟩
  · intro ν T c u hsol hν hT hc hcases
    rcases hcases with hCF | hdet
    · have hres := step36_scale_critical_CF_leray_hopf_time_independent_regularity K ν T c 1
        hν hT hc zero_le_one le_rfl u hsol hCF
        (fun t _ => by
          have hsp := (step36_phys_palinstrophy_eq_galerkin_and_pythagorean_split
            K hsol.symK (u t) (hsol.realField t) (hsol.divFree t)).2.2.2
          have hm := (step36_phys_palinstrophy_eq_galerkin_and_pythagorean_split
            K hsol.symK (u t) (hsol.realField t) (hsol.divFree t)).2.1
          change galerkinPalinstrophy K u t =
            physPalinstrophyMag K (u t) + physPalinstrophyDir K (u t) at hsp
          change 0 ≤ physPalinstrophyMag K (u t) at hm
          linarith)
      simpa only [one_mul] using hres
    · have hΩ_nn : 0 ≤ galerkinEnstrophy K u 0 := by
        unfold galerkinEnstrophy
        exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
      have hE_nn : 0 ≤ galerkinEnergy K u 0 := by
        unfold galerkinEnergy
        exact mul_nonneg (by positivity)
          (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
      have harg_nn : 0 ≤ c ^ 2 * galerkinEnergy K u 0 / ν ^ 2 :=
        div_nonneg (mul_nonneg (sq_nonneg c) hE_nn) (sq_nonneg ν)
      have hexp_ge1 : (1 : ℝ) ≤ Real.exp (c ^ 2 * galerkinEnergy K u 0 / ν ^ 2) :=
        Real.one_le_exp harg_nn
      have hΩ_le_exp :
          galerkinEnstrophy K u 0 ≤
            galerkinEnstrophy K u 0 * Real.exp (c ^ 2 * galerkinEnergy K u 0 / ν ^ 2) :=
        le_mul_of_one_le_right hΩ_nn hexp_ge1
      have hderiv : ∀ t ∈ Set.Icc 0 T,
          HasDerivAt (galerkinEnstrophy K u)
            (-2 * ν * galerkinPalinstrophy K u t -
              8 * ∫ x : Torus3, Matrix.det (physStrainMatR K (u t) x) ∂torus3Haar) t :=
        fun t _ => (step32_galerkin_enstrophy_exact_phys_betchov_ode K ν u hsol t).2
      have hS_cont : Continuous (fun t => ∫ x : Torus3,
          quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar) :=
        galerkin_stretching_continuous36 K ν u hsol
      have hdet_cont : Continuous (fun t =>
          -8 * ∫ x : Torus3, Matrix.det (physStrainMatR K (u t) x) ∂torus3Haar) := by
        have hfun : (fun t => -8 * ∫ x : Torus3, Matrix.det (physStrainMatR K (u t) x) ∂torus3Haar) =
            fun t => 2 * ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x)
              ∂torus3Haar := by
          funext t
          have h12 := step32_galerkin_stretching_eq_phys_vortex_stretching_and_betchov
            K hsol.symK u t (hsol.realField t) (hsol.divFree t)
          linarith [h12.1, h12.2.1]
        rw [hfun]
        exact continuous_const.mul hS_cont
      have hP_cont : Continuous (galerkinPalinstrophy K u) :=
        galerkin_palinstrophy_continuous36 K ν u hsol
      have hdet_cont_pos : Continuous (fun t =>
          8 * ∫ x : Torus3, Matrix.det (physStrainMatR K (u t) x) ∂torus3Haar) := by
        have hfun :
            (fun t => 8 * ∫ x : Torus3, Matrix.det (physStrainMatR K (u t) x) ∂torus3Haar) =
              fun t => -(-8 * ∫ x : Torus3, Matrix.det (physStrainMatR K (u t) x) ∂torus3Haar) :=
          funext fun t => by ring
        rw [hfun]
        exact hdet_cont.neg
      have hint_rhs :
          IntervalIntegrable (fun t =>
            -2 * ν * galerkinPalinstrophy K u t -
              8 * ∫ x : Torus3, Matrix.det (physStrainMatR K (u t) x) ∂torus3Haar)
            MeasureTheory.volume 0 T :=
        ((continuous_const.mul hP_cont).sub hdet_cont_pos).intervalIntegrable 0 T
      have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
        (fun t ht => hderiv t (by rwa [Set.uIcc_of_le hT] at ht)) hint_rhs
      have hint_2νP :
          IntervalIntegrable (fun t => -2 * ν * galerkinPalinstrophy K u t)
            MeasureTheory.volume 0 T :=
        (continuous_const.mul hP_cont).intervalIntegrable 0 T
      have hint_8det :
          IntervalIntegrable (fun t =>
            8 * ∫ x : Torus3, Matrix.det (physStrainMatR K (u t) x) ∂torus3Haar)
            MeasureTheory.volume 0 T :=
        hdet_cont_pos.intervalIntegrable 0 T
      have hsub_int :
          ∫ t in (0 : ℝ)..T,
              (-2 * ν * galerkinPalinstrophy K u t -
                8 * ∫ x : Torus3, Matrix.det (physStrainMatR K (u t) x) ∂torus3Haar) =
            (∫ t in (0 : ℝ)..T, (fun s => -2 * ν * galerkinPalinstrophy K u s) t) -
              ∫ t in (0 : ℝ)..T, (fun s => 8 * ∫ x : Torus3, Matrix.det (physStrainMatR K (u s) x)
                ∂torus3Haar) t :=
        intervalIntegral.integral_sub hint_2νP hint_8det
      have hdet_int_nn :
          0 ≤ ∫ t in (0 : ℝ)..T, (fun s =>
            8 * ∫ x : Torus3, Matrix.det (physStrainMatR K (u s) x) ∂torus3Haar) t :=
        intervalIntegral.integral_nonneg hT fun t ht => mul_nonneg (by norm_num) (hdet t ht)
      have hmul_2ν :
          ∫ t in (0 : ℝ)..T, (fun s => -2 * ν * galerkinPalinstrophy K u s) t =
            (-2 * ν) * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t :=
        intervalIntegral.integral_const_mul (-2 * ν) (galerkinPalinstrophy K u)
      have hP_int_nn : 0 ≤ ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t :=
        intervalIntegral.integral_nonneg hT fun t _ => by
          unfold galerkinPalinstrophy
          exact Finset.sum_nonneg fun _ _ =>
            mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
      rw [hsub_int, hmul_2ν] at hftc
      have hΩ_mono : galerkinEnstrophy K u T ≤ galerkinEnstrophy K u 0 := by
        have h2νP_nn : 0 ≤ 2 * ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t :=
          mul_nonneg (mul_nonneg zero_le_two hν.le) hP_int_nn
        linarith
      have hsum_le :
          galerkinEnstrophy K u T + ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t ≤
            galerkinEnstrophy K u 0 := by
        have hνP_nn : 0 ≤ ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t :=
          mul_nonneg hν.le hP_int_nn
        linarith
      exact ⟨le_trans hΩ_mono hΩ_le_exp, le_trans hsum_le hΩ_le_exp⟩

/-- **Theorem 10 — Explicit Genuinely 3D Large-Critical Witness Separating Pythagorean Palinstrophy
from Tao's Scalar Shell Model**:
for EVERY threshold `B : ℝ` and viscosity `ν > 0`, there exist `K_sep` (`0 ∉ K_sep`) and TWO real,
divergence-free 3D fields `u_mag`, `u_dir` with IDENTICAL mode-by-mode amplitudes `‖u_mag(k)‖ = ‖u_dir(k)‖`,
IDENTICAL `E`, `Ω`, `P > 0`, and `‖·‖_{χ⁻¹} > max B ν`, yet maximal opposite Pythagorean splits:
`(P_mag, P_dir) = (P, 0)` for `u_mag` and `(0, P)` for `u_dir`. -/
theorem step36_explicit_3D_pythagorean_tao_separation_witness (B ν : ℝ) (_hν : 0 < ν) :
    ∃ (K_sep : Finset (Fin 3 → ℤ)) (u_mag u_dir : (Fin 3 → ℤ) → Fin 3 → ℂ),
      IsSymmetricCutoff K_sep ∧
      (0 : Fin 3 → ℤ) ∉ K_sep ∧
      IsRealFourierField K_sep u_mag ∧
      IsDivFreeOn K_sep u_mag ∧
      IsRealFourierField K_sep u_dir ∧
      IsDivFreeOn K_sep u_dir ∧
      (∀ k : Fin 3 → ℤ, vecNorm3C (u_mag k) = vecNorm3C (u_dir k)) ∧
      galerkinEnergy K_sep (fun _ => u_mag) 0 = galerkinEnergy K_sep (fun _ => u_dir) 0 ∧
      galerkinEnstrophy K_sep (fun _ => u_mag) 0 = galerkinEnstrophy K_sep (fun _ => u_dir) 0 ∧
      galerkinPalinstrophy K_sep (fun _ => u_mag) 0 =
        galerkinPalinstrophy K_sep (fun _ => u_dir) 0 ∧
      0 < galerkinPalinstrophy K_sep (fun _ => u_mag) 0 ∧
      max B ν < galerkinChiMinusOne K_sep (fun _ => u_mag) 0 ∧
      galerkinChiMinusOne K_sep (fun _ => u_mag) 0 =
        galerkinChiMinusOne K_sep (fun _ => u_dir) 0 ∧
      (physPalinstrophyMag K_sep u_mag = galerkinPalinstrophy K_sep (fun _ => u_mag) 0 ∧
        physPalinstrophyDir K_sep u_mag = 0) ∧
      (physPalinstrophyMag K_sep u_dir = 0 ∧
        physPalinstrophyDir K_sep u_dir = galerkinPalinstrophy K_sep (fun _ => u_dir) 0) := by
  let k₁ : Fin 3 → ℤ := ![0, 0, 1]
  have hk1_ne_neg : k₁ ≠ -k₁ := by
    intro h
    have h2 := congr_fun h 2
    simp [k₁] at h2
  have hk1_ne0 : k₁ ≠ 0 := by
    intro h
    have h2 := congr_fun h 2
    simp [k₁] at h2
  have hneg_k1_ne0 : -k₁ ≠ 0 := neg_ne_zero.mpr hk1_ne0
  let K_sep : Finset (Fin 3 → ℤ) := {k₁, -k₁}
  let A : ℝ := max (max B ν) 1 * (4 * Real.pi)
  have hM_ge1 : 1 ≤ max (max B ν) 1 := le_max_right _ _
  have hA_pos : 0 < A := mul_pos (lt_of_lt_of_le zero_lt_one hM_ge1) (by positivity)
  let u_mag : (Fin 3 → ℤ) → Fin 3 → ℂ := fun k =>
    if k = k₁ ∨ k = -k₁ then ![((Real.sqrt 2 * A : ℝ) : ℂ), 0, 0] else 0
  let u_dir : (Fin 3 → ℤ) → Fin 3 → ℂ := fun k =>
    if k = k₁ then ![(A : ℂ), Complex.I * (A : ℂ), 0]
    else if k = -k₁ then ![(A : ℂ), -Complex.I * (A : ℂ), 0]
    else 0
  have hK_sym : IsSymmetricCutoff K_sep := by
    intro k hk
    simp only [K_sep, Finset.mem_insert, Finset.mem_singleton] at hk ⊢
    rcases hk with rfl | rfl
    · right; rfl
    · left; rw [neg_neg]
  have h0_not_mem : (0 : Fin 3 → ℤ) ∉ K_sep := by
    simp only [K_sep, Finset.mem_insert, Finset.mem_singleton]
    rintro (h | h)
    · exact hk1_ne0 h.symm
    · exact hneg_k1_ne0 h.symm
  have hmag_real : IsRealFourierField K_sep u_mag := by
    intro k hk r
    simp only [K_sep, Finset.mem_insert, Finset.mem_singleton] at hk
    rcases hk with rfl | rfl
    · simp only [u_mag, or_true, true_or, ↓reduceIte]
      fin_cases r <;> simp
    · rw [neg_neg]
      simp only [u_mag, true_or, or_true, ↓reduceIte]
      fin_cases r <;> simp
  have hmag_div : IsDivFreeOn K_sep u_mag := by
    intro k hk
    simp only [K_sep, Finset.mem_insert, Finset.mem_singleton] at hk
    rcases hk with rfl | rfl <;> simp [k₁, u_mag, Fin.sum_univ_three]
  have hdir_real : IsRealFourierField K_sep u_dir := by
    intro k hk r
    simp only [K_sep, Finset.mem_insert, Finset.mem_singleton] at hk
    rcases hk with rfl | rfl
    · simp only [u_dir, hk1_ne_neg.symm, ↓reduceIte]
      fin_cases r <;> simp
    · rw [neg_neg]
      simp only [u_dir, hk1_ne_neg.symm, ↓reduceIte]
      fin_cases r <;> simp
  have hdir_div : IsDivFreeOn K_sep u_dir := by
    intro k hk
    simp only [K_sep, Finset.mem_insert, Finset.mem_singleton] at hk
    rcases hk with rfl | rfl <;> simp [k₁, u_dir, Fin.sum_univ_three]
  have hvecNorm_eq : ∀ k : Fin 3 → ℤ, vecNorm3C (u_mag k) = vecNorm3C (u_dir k) := by
    intro k
    have hnn_mag : 0 ≤ Real.sqrt 2 * A := mul_nonneg (Real.sqrt_nonneg 2) hA_pos.le
    by_cases hk1 : k = k₁
    · subst hk1
      unfold vecNorm3C
      simp only [u_mag, u_dir, true_or, ↓reduceIte, Fin.sum_univ_three, Matrix.cons_val_zero,
        Matrix.cons_val_one, Matrix.cons_val, Complex.norm_real, Real.norm_of_nonneg hnn_mag,
        Real.norm_of_nonneg hA_pos.le, norm_mul, Complex.norm_I, one_mul, norm_zero, ne_eq,
        OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, add_zero, mul_pow, Real.sq_sqrt zero_le_two]
      congr 1; ring
    · by_cases hk2 : k = -k₁
      · subst hk2
        unfold vecNorm3C
        simp only [u_mag, u_dir, hk1, or_true, ↓reduceIte, Fin.sum_univ_three, Matrix.cons_val_zero,
          Matrix.cons_val_one, Matrix.cons_val, Complex.norm_real, Real.norm_of_nonneg hnn_mag,
          Real.norm_of_nonneg hA_pos.le, norm_mul, norm_neg, Complex.norm_I, one_mul, norm_zero,
          ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, add_zero, mul_pow,
          Real.sq_sqrt zero_le_two]
        congr 1; ring
      · simp [u_mag, u_dir, hk1, hk2]
  have hsq_eq : ∀ k : Fin 3 → ℤ,
      (∑ r : Fin 3, ‖u_mag k r‖ ^ 2) = ∑ r : Fin 3, ‖u_dir k r‖ ^ 2 := by
    intro k
    have hvn := congrArg (· ^ 2) (hvecNorm_eq k)
    unfold vecNorm3C at hvn
    rwa [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _),
      Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hvn
  have hk1_sq : normSq3R (kVec k₁) = 1 := by
    unfold normSq3R dot3R kVec k₁
    simp [Fin.sum_univ_three]
  have hneg_k1_sq : normSq3R (kVec (-k₁)) = 1 := by
    unfold normSq3R dot3R kVec k₁
    simp [Fin.sum_univ_three]
  refine ⟨K_sep, u_mag, u_dir, hK_sym, h0_not_mem, hmag_real, hmag_div, hdir_real, hdir_div,
    hvecNorm_eq, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold galerkinEnergy
    exact congrArg ((1 / 2 : ℝ) * ·) (Finset.sum_congr rfl fun k _ => hsq_eq k)
  · unfold galerkinEnstrophy
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [← (step28_mode_enstrophy_eq_two_strain_eq_grad k (u_mag k) (hmag_div k hk)).1,
      ← (step28_mode_enstrophy_eq_two_strain_eq_grad k (u_dir k) (hdir_div k hk)).1]
    have hvisc : ∀ w : Fin 3 → ℂ,
        ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierGrad3 k w i j‖ ^ 2 =
          4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖w r‖ ^ 2 := fun w => by
      simp only [Complex.sq_norm, Complex.normSq_apply, fourierGrad3, Fin.sum_univ_three,
        normSq3R, dot3R, kVec, Complex.mul_re, Complex.mul_im, Complex.ofReal_re,
        Complex.ofReal_im, Complex.intCast_re, Complex.intCast_im, Complex.I_re, Complex.I_im,
        zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
      ring
    rw [hvisc (u_mag k), hvisc (u_dir k), hsq_eq k]
  · unfold galerkinPalinstrophy
    exact Finset.sum_congr rfl fun k _ => congrArg _ (hsq_eq k)
  · unfold galerkinPalinstrophy
    rw [Finset.sum_pair hk1_ne_neg, hk1_sq, hneg_k1_sq]
    have hnn_mag : 0 ≤ Real.sqrt 2 * A := mul_nonneg (Real.sqrt_nonneg 2) hA_pos.le
    have hpos_k1 : 0 < ∑ r : Fin 3, ‖u_mag k₁ r‖ ^ 2 := by
      simp only [u_mag, true_or, ↓reduceIte, Fin.sum_univ_three, Matrix.cons_val_zero,
        Matrix.cons_val_one, Matrix.cons_val, Complex.norm_real, Real.norm_of_nonneg hnn_mag,
        norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, add_zero]
      positivity
    have hnn_nk1 : 0 ≤ ∑ r : Fin 3, ‖u_mag (-k₁) r‖ ^ 2 :=
      Finset.sum_nonneg fun _ _ => sq_nonneg _
    positivity
  · unfold galerkinChiMinusOne
    rw [Finset.sum_pair hk1_ne_neg, hk1_sq, hneg_k1_sq, Real.sqrt_one, mul_one]
    have hnn_mag : 0 ≤ Real.sqrt 2 * A := mul_nonneg (Real.sqrt_nonneg 2) hA_pos.le
    have hv1 : vecNorm3C (u_mag k₁) = Real.sqrt 2 * A := by
      unfold vecNorm3C
      simp only [u_mag, true_or, ↓reduceIte, Fin.sum_univ_three, Matrix.cons_val_zero,
        Matrix.cons_val_one, Matrix.cons_val, Complex.norm_real, Real.norm_of_nonneg hnn_mag,
        norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, add_zero]
      exact Real.sqrt_sq hnn_mag
    have hv2 : vecNorm3C (u_mag (-k₁)) = Real.sqrt 2 * A := by
      unfold vecNorm3C
      simp only [u_mag, or_true, ↓reduceIte, Fin.sum_univ_three, Matrix.cons_val_zero,
        Matrix.cons_val_one, Matrix.cons_val, Complex.norm_real, Real.norm_of_nonneg hnn_mag,
        norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, add_zero]
      exact Real.sqrt_sq hnn_mag
    rw [hv1, hv2]
    have hchi_eq :
        Real.sqrt 2 * A / (2 * Real.pi) + Real.sqrt 2 * A / (2 * Real.pi) =
          4 * Real.sqrt 2 * max (max B ν) 1 := by
      dsimp only [A]
      field_simp [Real.pi_ne_zero]
      ring
    rw [hchi_eq]
    have h1lt : 1 < 4 * Real.sqrt 2 := by
      have hs : (1 : ℝ) < Real.sqrt 2 := by
        rw [Real.lt_sqrt (by norm_num)]
        norm_num
      linarith
    have hM_nn : 0 < max (max B ν) 1 := lt_of_lt_of_le zero_lt_one hM_ge1
    calc
      max B ν ≤ max (max B ν) 1 := le_max_left _ _
      _ = 1 * max (max B ν) 1 := (one_mul _).symm
      _ < (4 * Real.sqrt 2) * max (max B ν) 1 := mul_lt_mul_of_pos_right h1lt hM_nn
      _ = 4 * Real.sqrt 2 * max (max B ν) 1 := rfl
  · unfold galerkinChiMinusOne
    exact Finset.sum_congr rfl fun k _ => congrArg (· / _) (hvecNorm_eq k)
  · have hsplit_mag := (step36_phys_palinstrophy_eq_galerkin_and_pythagorean_split
      K_sep hK_sym u_mag hmag_real hmag_div).2.2.2
    have hdir0 : physPalinstrophyDir K_sep u_mag = 0 := by
      unfold physPalinstrophyDir
      refine MeasureTheory.integral_eq_zero_of_ae (Filter.Eventually.of_forall fun x => ?_)
      have hv0 : physVortVecR K_sep u_mag x 0 = 0 := by
        unfold physVortVecR
        rw [Finset.sum_pair hk1_ne_neg]
        simp [fourierVort3, cross3C, u_mag, k₁]
      have hv2 : physVortVecR K_sep u_mag x 2 = 0 := by
        unfold physVortVecR
        rw [Finset.sum_pair hk1_ne_neg]
        simp [fourierVort3, cross3C, u_mag, k₁]
      have hG0 : ∀ j : Fin 3, physVortGradMatR K_sep u_mag x 0 j = 0 := fun j => by
        unfold physVortGradMatR trigPoly fourierVortGrad3
        simp only [Matrix.of_apply]
        rw [Finset.sum_pair hk1_ne_neg]
        simp [fourierVort3, cross3C, u_mag, k₁]
      have hG2 : ∀ j : Fin 3, physVortGradMatR K_sep u_mag x 2 j = 0 := fun j => by
        unfold physVortGradMatR trigPoly fourierVortGrad3
        simp only [Matrix.of_apply]
        rw [Finset.sum_pair hk1_ne_neg]
        simp [fourierVort3, cross3C, u_mag, k₁]
      have hcross0 : ∀ j : Fin 3,
          normSq3R (cross3R (physVortVecR K_sep u_mag x)
            (fun i => physVortGradMatR K_sep u_mag x i j)) = 0 := fun j => by
        unfold normSq3R dot3R cross3R
        simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val,
          hv0, hv2, hG0 j, hG2 j]
        ring
      unfold vortDirGradSqDens
      by_cases h0 : normSq3R (physVortVecR K_sep u_mag x) = 0
      · simp [h0]
      · simp [h0, hcross0]
    rw [hdir0, add_zero] at hsplit_mag
    exact ⟨hsplit_mag.symm, hdir0⟩
  · have hsplit_dir := (step36_phys_palinstrophy_eq_galerkin_and_pythagorean_split
      K_sep hK_sym u_dir hdir_real hdir_div).2.2.2
    have hmag0 : physPalinstrophyMag K_sep u_dir = 0 := by
      unfold physPalinstrophyMag
      refine MeasureTheory.integral_eq_zero_of_ae (Filter.Eventually.of_forall fun x => ?_)
      let z : ℂ := fourierChar3 k₁ x
      have hz_norm : z.re ^ 2 + z.im ^ 2 = 1 := by
        have hn := step27_fourierChar3_norm k₁ x
        have hsq : ‖z‖ ^ 2 = 1 := by change ‖fourierChar3 k₁ x‖ ^ 2 = 1; rw [hn]; norm_num
        rw [Complex.sq_norm, Complex.normSq_apply] at hsq
        linarith
      have hstar_z : fourierChar3 (-k₁) x = star z := (step27_fourierChar3_star k₁ x).symm
      have hvort0 : physVortVecR K_sep u_dir x 0 = 4 * Real.pi * A * z.re := by
        unfold physVortVecR
        rw [Finset.sum_pair hk1_ne_neg, hstar_z]
        simp only [u_dir, hk1_ne_neg.symm, ↓reduceIte, fourierVort3, cross3C, k₁,
          Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, Pi.neg_apply,
          Int.cast_zero, Int.cast_one, Int.cast_neg]
        simp only [Complex.add_re, Complex.mul_re, Complex.mul_im,
          Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im, Complex.star_def,
          Complex.conj_re, Complex.conj_im, Complex.one_re,
          Complex.one_im, Complex.neg_re, Complex.neg_im, zero_mul, mul_zero, mul_one,
          sub_zero, zero_sub, add_zero, zero_add]
        ring
      have hvort1 : physVortVecR K_sep u_dir x 1 = -4 * Real.pi * A * z.im := by
        unfold physVortVecR
        rw [Finset.sum_pair hk1_ne_neg, hstar_z]
        simp only [u_dir, hk1_ne_neg.symm, ↓reduceIte, fourierVort3, cross3C, k₁,
          Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, Pi.neg_apply,
          Int.cast_zero, Int.cast_one, Int.cast_neg, Complex.add_re, Complex.mul_re,
          Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im,
          Complex.I_re, Complex.I_im, Complex.star_def, Complex.conj_re, Complex.conj_im,
          Complex.one_re, Complex.one_im, Complex.neg_re,
          Complex.neg_im, zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
        ring
      have hvort2 : physVortVecR K_sep u_dir x 2 = 0 := by
        unfold physVortVecR
        rw [Finset.sum_pair hk1_ne_neg]
        simp [fourierVort3, cross3C, u_dir, k₁]
      have hnorm_pos : normSq3R (physVortVecR K_sep u_dir x) ≠ 0 := by
        unfold normSq3R dot3R
        rw [Fin.sum_univ_three, hvort0, hvort1, hvort2]
        have heq :
            (4 * Real.pi * A * z.re) * (4 * Real.pi * A * z.re) +
                (-4 * Real.pi * A * z.im) * (-4 * Real.pi * A * z.im) + 0 * 0 =
              16 * Real.pi ^ 2 * A ^ 2 * (z.re ^ 2 + z.im ^ 2) := by ring
        rw [heq, hz_norm, mul_one]
        positivity
      have hG_0j : ∀ j : Fin 3, j ≠ 2 → physVortGradMatR K_sep u_dir x 0 j = 0 := by
        intro j hj
        unfold physVortGradMatR trigPoly fourierVortGrad3
        simp only [Matrix.of_apply]
        rw [Finset.sum_pair hk1_ne_neg]
        fin_cases j
        · simp [k₁]
        · simp [k₁]
        · exact absurd rfl hj
      have hG_1j : ∀ j : Fin 3, j ≠ 2 → physVortGradMatR K_sep u_dir x 1 j = 0 := by
        intro j hj
        unfold physVortGradMatR trigPoly fourierVortGrad3
        simp only [Matrix.of_apply]
        rw [Finset.sum_pair hk1_ne_neg]
        fin_cases j
        · simp [k₁]
        · simp [k₁]
        · exact absurd rfl hj
      have hG02 : physVortGradMatR K_sep u_dir x 0 2 = -8 * Real.pi ^ 2 * A * z.im := by
        unfold physVortGradMatR trigPoly fourierVortGrad3
        simp only [Matrix.of_apply]
        rw [Finset.sum_pair hk1_ne_neg, hstar_z]
        simp only [u_dir, hk1_ne_neg.symm, ↓reduceIte, fourierVort3, cross3C, k₁,
          Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, Pi.neg_apply,
          Int.cast_zero, Int.cast_one, Int.cast_neg, Complex.add_re, Complex.mul_re,
          Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im,
          Complex.I_re, Complex.I_im, Complex.star_def, Complex.conj_re, Complex.conj_im,
          Complex.one_re, Complex.one_im, Complex.neg_re,
          Complex.neg_im, zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
        ring
      have hG12 : physVortGradMatR K_sep u_dir x 1 2 = -8 * Real.pi ^ 2 * A * z.re := by
        unfold physVortGradMatR trigPoly fourierVortGrad3
        simp only [Matrix.of_apply]
        rw [Finset.sum_pair hk1_ne_neg, hstar_z]
        simp only [u_dir, hk1_ne_neg.symm, ↓reduceIte, fourierVort3, cross3C, k₁,
          Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, Pi.neg_apply,
          Int.cast_zero, Int.cast_one, Int.cast_neg, Complex.add_re, Complex.mul_re,
          Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im,
          Complex.I_re, Complex.I_im, Complex.star_def, Complex.conj_re, Complex.conj_im,
          Complex.one_re, Complex.one_im, Complex.neg_re,
          Complex.neg_im, zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
        ring
      have hdot_col : ∀ j : Fin 3,
          (∑ i : Fin 3, physVortVecR K_sep u_dir x i * physVortGradMatR K_sep u_dir x i j) = 0 := by
        intro j
        rw [Fin.sum_univ_three, hvort2, zero_mul, add_zero]
        fin_cases j
        · simp [hG_0j 0 (by decide), hG_1j 0 (by decide)]
        · simp [hG_0j 1 (by decide), hG_1j 1 (by decide)]
        · change physVortVecR K_sep u_dir x 0 * physVortGradMatR K_sep u_dir x 0 2 +
              physVortVecR K_sep u_dir x 1 * physVortGradMatR K_sep u_dir x 1 2 = 0
          rw [hvort0, hvort1, hG02, hG12]
          ring
      unfold vortMagGradSqDens
      simp [hnorm_pos, hdot_col]
    rw [hmag0, zero_add] at hsplit_dir
    exact ⟨hmag0, hsplit_dir.symm⟩

end NavierStokesContinuum
