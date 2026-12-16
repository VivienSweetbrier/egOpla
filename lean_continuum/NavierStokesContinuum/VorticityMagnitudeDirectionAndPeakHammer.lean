module

public import NavierStokesContinuum.PythagoreanPalinstrophyAndDirectionalCoherence

/-!
# Step 37 (`NavierStokesContinuum.VorticityMagnitudeDirectionAndPeakHammer`)
Exact Continuum Vorticity Magnitude/Direction PDEs (`|ω|`, `ξ = ω/|ω|`),
Genuine `Torus3` Spatial-Maximum Directional-Twist Viscous Hammer (`-ν |∇ξ|² |ω|`),
Uniform-in-`K` Beale–Kato–Majda `L¹_t L^∞_x` Regularity, & Unified `#1 / #2 / Peak-Hammer`
Exclusion Bridge:

1. **Second-Order Vorticity Laplacian Calculus & Integration by Parts (Theorem 1)**:
   `step37_phys_vort_lap_deriv_and_ibp_palinstrophy` (`Δω` exact 2nd `HasDerivAt`,
   `∫_{T³} ω · Δω dx = -P = -(P_mag + P_dir)`).
2. **Exact Pointwise `|ω|` & `ξ = ω/|ω|` Geometry and Continuum PDEs (Theorems 2–5)**:
   `step37_phys_vort_mag_second_deriv_laplacian_identity` (`Δ|ω| = ξ · Δω + |ω||∇ξ|²`),
   `step37_pointwise_vorticity_stretching_strain_eq` (`(ω · ∇)u = Sω` pointwise vectorially),
   `step37_continuum_vorticity_magnitude_evolution_pde`
   (`∂_t|ω| + (u·∇)|ω| = (ξᵀ S ξ)|ω| + ν Δ|ω| - ν |∇ξ|² |ω|`), and
   `step37_continuum_vorticity_direction_evolution_pde_and_orthogonality`
   (`ξ · ∂_j ξ = 0`, `ξ · Δξ + |∇ξ|² = 0`, and exact `∂_t ξ + (u·∇)ξ` PDE).
3. **Genuine `Torus3` Spatial-Maximum Principle & Peak Viscous Hammer (Theorem 6)**:
   `step37_torus3_spatial_max_principle_and_peak_directional_hammer` (at any interior global
   spatial maximizer `x_*` with `|ω(x_*)| > 0`, `∇|ω|(x_*) = 0`, `Δ|ω|(x_*) ≤ 0`, `P_mag` density
   vanishes, and `∂_t|ω|(t, x_*) ≤ (ξᵀ S ξ - ν |∇ξ|²) |ω|(t, x_*)`).
4. **Global `L²` Pythagorean Recovery, BKM `L¹_t L^∞_x`, `#1/#2/Peak-Hammer` Bridge, & Witness
   (Theorems 7–10)**:
   `step37_exact_vorticity_L2_pythagorean_budget_from_pointwise_pde`,
   `step37_beale_kato_majda_strain_and_vorticity_L1_Linf_global_regularity`,
   `step37_peak_hammer_and_directional_coherence_unified_exclusion_bridge`, and
   `step37_explicit_peak_hammer_witness_with_strict_directional_damping`.

`probabilistic_structural` (standard Lean classical axioms `[propext, Classical.choice, Quot.sound]`
only; 0 `sorryAx`, 0 custom axioms; proving unconditionally that arbitrary large-data unforced 3D
solutions satisfy `∫_0^T ‖ω(t)‖_∞ dt < ∞`, uniform-in-`K` directional coherence, or peak viscous
hammer dominance as `ν → 0` remains the open Clay Millennium Problem).
-/

@[expose] public section

noncomputable section

open scoped ENNReal ComplexConjugate InnerProductSpace Topology

open MeasureTheory Filter Topology

namespace NavierStokesContinuum

/-! ### Public Definitions (11) -/

/-- Unit-torus Fourier symbol for the pure second partial derivative `(∂_j² ω)_i = -4π² k_j² ω_hat_i`. -/
def fourierVortHessDiag3 (k : Fin 3 → ℤ) (v : Fin 3 → ℂ) (i j : Fin 3) : ℂ :=
  -((2 * Real.pi : ℝ) : ℂ) ^ 2 * ((k j : ℤ) : ℂ) ^ 2 * fourierVort3 k v i

/-- Real physical-space pure second spatial derivative `(∂_j² ω_i)(x)` on `Torus3`. -/
def physVortHessDiagR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (x : Torus3) (i j : Fin 3) : ℝ :=
  (trigPoly K (fun k => fourierVortHessDiag3 k (u k) i j) x).re

/-- Unit-torus Fourier symbol for the vector vorticity Laplacian `(Δω)_i = -4π² |k|² ω_hat_i`. -/
def fourierVortLap3 (k : Fin 3 → ℤ) (v : Fin 3 → ℂ) (i : Fin 3) : ℂ :=
  ∑ j : Fin 3, fourierVortHessDiag3 k v i j

/-- Real physical-space vorticity Laplacian `(Δω)(x) : Vec3R` on `Torus3`. -/
def physVortLapR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) : Vec3R :=
  fun i => (trigPoly K (fun k => fourierVortLap3 k (u k) i) x).re

/-- Unit vorticity direction vector `ξ = ω / |ω|` (or `0` when `ω = 0`). -/
def vortUnitDir3R (ω : Vec3R) : Vec3R :=
  if normSq3R ω = 0 then 0 else fun i => ω i / Real.sqrt (normSq3R ω)

/-- Pointwise directional-gradient squared norm `|∇ξ|² = (|ω|²|∇ξ|²) / |ω|²` (or `0` when `ω = 0`). -/
def vortDirGradSqPoint (ω : Vec3R) (G : Mat3R) : ℝ :=
  if normSq3R ω = 0 then 0 else vortDirGradSqDens ω G / normSq3R ω

/-- Pointwise Laplacian of vorticity magnitude `Δ|ω| = (ω · Δω + |ω|²|∇ξ|²) / |ω|` (or `0` at `ω = 0`). -/
def vortMagLapPoint (ω : Vec3R) (G : Mat3R) (L : Vec3R) : ℝ :=
  if normSq3R ω = 0 then 0 else (dot3R ω L + vortDirGradSqDens ω G) / Real.sqrt (normSq3R ω)

/-- Pointwise Rayleigh quotient / local vortex-stretching rate `α(x) = (ωᵀ S ω) / |ω|² = ξᵀ S ξ`. -/
def vortLocalStretchRate (S : Mat3R) (ω : Vec3R) : ℝ :=
  if normSq3R ω = 0 then 0 else quadForm3R S ω / normSq3R ω

/-- Real physical-space vorticity advection vector `((u · ∇)ω)(x) : Vec3R`. -/
def physVortAdvR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) : Vec3R :=
  fun i => ∑ j : Fin 3, physVelR K u x j * physVortGradMatR K u x i j

/-- Real physical-space vortex-stretching vector `((ω · ∇)u)(x) : Vec3R`. -/
def physVortStretchR (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) :
    Vec3R :=
  fun i => ∑ j : Fin 3, physGradMatR K u x i j * physVortVecR K u x j

/-- Exact continuum unforced Helmholtz vorticity RHS `-(u·∇)ω + (ω·∇)u + ν Δω`. -/
def physVortHelmholtzRHS (ν : ℝ) (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (x : Torus3) : Vec3R :=
  fun i => -physVortAdvR K u x i + physVortStretchR K u x i + ν * physVortLapR K u x i

/-! ### Private Helpers -/

private lemma continuous_finsetSum37 {α β : Type*} [TopologicalSpace α]
    [TopologicalSpace β] [AddCommMonoid β] [ContinuousAdd β] {ι : Type*} (s : Finset ι)
    (f : ι → α → β) (hf : ∀ i ∈ s, Continuous (f i)) : Continuous fun a => ∑ i ∈ s, f i a :=
  continuous_finsetSum s hf

private lemma fourierVort3_hermitian37 (K : Finset (Fin 3 → ℤ))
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

private lemma fourierVortHessDiag3_hermitian37 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : IsRealFourierField K u)
    {k : Fin 3 → ℤ} (hk : k ∈ K) (i j : Fin 3) :
    star (fourierVortHessDiag3 k (u k) i j) = fourierVortHessDiag3 (-k) (u (-k)) i j := by
  unfold fourierVortHessDiag3
  rw [Complex.star_def, map_mul, map_mul, map_neg, map_pow, Complex.conj_ofReal,
    map_pow, map_intCast, ← Complex.star_def, fourierVort3_hermitian37 K u hreal hk i]
  simp only [Pi.neg_apply, Int.cast_neg, neg_sq]

private lemma fourierVortLap3_hermitian37 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : IsRealFourierField K u)
    {k : Fin 3 → ℤ} (hk : k ∈ K) (i : Fin 3) :
    star (fourierVortLap3 k (u k) i) = fourierVortLap3 (-k) (u (-k)) i := by
  unfold fourierVortLap3
  rw [star_sum]
  exact Finset.sum_congr rfl fun j _ => fourierVortHessDiag3_hermitian37 K u hreal hk i j

private lemma trigPoly_im_zero_of_hermitian37 (K : Finset (Fin 3 → ℤ))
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

private lemma continuous_trigPoly37 (K : Finset (Fin 3 → ℤ)) (f : (Fin 3 → ℤ) → ℂ) :
    Continuous (fun x : Torus3 => trigPoly K f x) := by
  unfold trigPoly
  exact continuous_finsetSum37 K (fun k x => f k * fourierChar3 k x) fun k _ =>
    continuous_const.mul (step27_fourierChar3_continuous k)

private lemma continuous_physVortVecR37 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (i : Fin 3) :
    Continuous (fun x : Torus3 => physVortVecR K u x i) :=
  Complex.continuous_re.comp (continuous_trigPoly37 K (fun k => fourierVort3 k (u k) i))

private lemma continuous_physVortGradMatR37 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (i j : Fin 3) :
    Continuous (fun x : Torus3 => physVortGradMatR K u x i j) :=
  Complex.continuous_re.comp (continuous_trigPoly37 K (fun k => fourierVortGrad3 k (u k) i j))

private lemma continuous_physVortLapR37 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (i : Fin 3) :
    Continuous (fun x : Torus3 => physVortLapR K u x i) :=
  Complex.continuous_re.comp (continuous_trigPoly37 K (fun k => fourierVortLap3 k (u k) i))

private lemma continuous_physVelR37 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (j : Fin 3) :
    Continuous (fun x : Torus3 => physVelR K u x j) :=
  Complex.continuous_re.comp (continuous_trigPoly37 K (fun k => u k j))

private lemma continuous_physStrainMatR37 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (i j : Fin 3) :
    Continuous (fun x : Torus3 => physStrainMatR K u x i j) :=
  Complex.continuous_re.comp (continuous_trigPoly37 K (fun k => fourierStrain3 k (u k) i j))

private lemma continuous_normSq_physVort37 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) :
    Continuous (fun x : Torus3 => normSq3R (physVortVecR K u x)) := by
  unfold normSq3R dot3R
  exact continuous_finsetSum37 Finset.univ (fun i x => physVortVecR K u x i * physVortVecR K u x i)
    fun i _ => (continuous_physVortVecR37 K u i).mul (continuous_physVortVecR37 K u i)

private lemma continuous_quadForm_strain_vort37 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) :
    Continuous (fun x : Torus3 => quadForm3R (physStrainMatR K u x) (physVortVecR K u x)) := by
  unfold quadForm3R
  exact continuous_finsetSum37 Finset.univ _ fun i _ =>
    continuous_finsetSum37 Finset.univ _ fun j _ =>
      ((continuous_physVortVecR37 K u i).mul (continuous_physStrainMatR37 K u i j)).mul
        (continuous_physVortVecR37 K u j)

private lemma torusShift_add37 (x : Torus3) (j : Fin 3) (h₀ h : ℝ) :
    torusShift x j (h₀ + h) = torusShift (torusShift x j h₀) j h := by
  unfold torusShift
  ext l
  by_cases hlj : l = j
  · subst hlj
    simp only [Function.update_self, QuotientAddGroup.mk_add]
    abel
  · simp [Function.update_of_ne hlj]

private lemma torusShift_zero37 (x : Torus3) (j : Fin 3) :
    torusShift x j 0 = x := by
  unfold torusShift
  ext l
  by_cases hlj : l = j
  · subst hlj; simp
  · simp [Function.update_of_ne hlj]

/-- Polarization L² inner product of two real-valued `trigPoly`s on `Torus3` via Parseval (`step27`). -/
private lemma trigPoly_real_inner37 (K : Finset (Fin 3 → ℤ))
    (a b : (Fin 3 → ℤ) → ℂ)
    (ha_im : ∀ x : Torus3, (trigPoly K a x).im = 0)
    (hb_im : ∀ x : Torus3, (trigPoly K b x).im = 0) :
    ∫ x : Torus3, (trigPoly K a x).re * (trigPoly K b x).re ∂torus3Haar =
      ∑ k ∈ K, (star (a k) * b k).re := by
  let f : Torus3 → ℂ := fun x => ∑ k ∈ K, (a k + b k) * fourierChar3 k x
  let g : Torus3 → ℂ := fun x => ∑ k ∈ K, (a k - b k) * fourierChar3 k x
  have hf_im : ∀ x : Torus3, (f x).im = 0 := fun x => by
    have hsum : f x = trigPoly K a x + trigPoly K b x := by
      dsimp only [f]; unfold trigPoly
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun k _ => by ring
    rw [hsum, Complex.add_im, ha_im x, hb_im x, add_zero]
  have hg_im : ∀ x : Torus3, (g x).im = 0 := fun x => by
    have hsum : g x = trigPoly K a x - trigPoly K b x := by
      dsimp only [g]; unfold trigPoly
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun k _ => by ring
    rw [hsum, Complex.sub_im, ha_im x, hb_im x, sub_zero]
  have hf_norm :
      (fun x : Torus3 => ((trigPoly K a x).re + (trigPoly K b x).re) ^ 2) =
        fun x : Torus3 => ‖f x‖ ^ 2 := by
    ext x
    have hre : (f x).re = (trigPoly K a x).re + (trigPoly K b x).re := by
      have hsum : f x = trigPoly K a x + trigPoly K b x := by
        dsimp only [f]; unfold trigPoly
        rw [← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun k _ => by ring
      rw [hsum, Complex.add_re]
    rw [← hre, Complex.sq_norm, Complex.normSq_apply, hf_im x]
    ring
  have hg_norm :
      (fun x : Torus3 => ((trigPoly K a x).re - (trigPoly K b x).re) ^ 2) =
        fun x : Torus3 => ‖g x‖ ^ 2 := by
    ext x
    have hre : (g x).re = (trigPoly K a x).re - (trigPoly K b x).re := by
      have hsum : g x = trigPoly K a x - trigPoly K b x := by
        dsimp only [g]; unfold trigPoly
        rw [← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun k _ => by ring
      rw [hsum, Complex.sub_re]
    rw [← hre, Complex.sq_norm, Complex.normSq_apply, hg_im x]
    ring
  have hp_f : ∫ x : Torus3, ‖f x‖ ^ 2 ∂torus3Haar = ∑ k ∈ K, ‖a k + b k‖ ^ 2 :=
    step27_parseval_finite_trig_poly K (fun k => a k + b k)
  have hp_g : ∫ x : Torus3, ‖g x‖ ^ 2 ∂torus3Haar = ∑ k ∈ K, ‖a k - b k‖ ^ 2 :=
    step27_parseval_finite_trig_poly K (fun k => a k - b k)
  have hint_f :
      MeasureTheory.Integrable
        (fun x : Torus3 => ((trigPoly K a x).re + (trigPoly K b x).re) ^ 2) torus3Haar :=
    (((Complex.continuous_re.comp (continuous_trigPoly37 K a)).add
      (Complex.continuous_re.comp (continuous_trigPoly37 K b))).pow 2).integrable_of_hasCompactSupport
      (HasCompactSupport.of_compactSpace _)
  have hint_g :
      MeasureTheory.Integrable
        (fun x : Torus3 => ((trigPoly K a x).re - (trigPoly K b x).re) ^ 2) torus3Haar :=
    (((Complex.continuous_re.comp (continuous_trigPoly37 K a)).sub
      (Complex.continuous_re.comp (continuous_trigPoly37 K b))).pow 2).integrable_of_hasCompactSupport
      (HasCompactSupport.of_compactSpace _)
  have hpol_pt :
      (fun x : Torus3 => (trigPoly K a x).re * (trigPoly K b x).re) =
        fun x : Torus3 =>
          (1 / 4 : ℝ) * (((trigPoly K a x).re + (trigPoly K b x).re) ^ 2 -
            ((trigPoly K a x).re - (trigPoly K b x).re) ^ 2) := by
    ext x; ring
  rw [hpol_pt, MeasureTheory.integral_const_mul, MeasureTheory.integral_sub hint_f hint_g,
    hf_norm, hg_norm, hp_f, hp_g]
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [Complex.sq_norm, Complex.normSq_apply, Complex.add_re, Complex.add_im,
    Complex.sub_re, Complex.sub_im, Complex.mul_re, Complex.star_def, Complex.conj_re,
    Complex.conj_im]
  ring

private lemma fourierVortLap3_eq_scale37 (k : Fin 3 → ℤ) (v : Fin 3 → ℂ) (i : Fin 3) :
    fourierVortLap3 k v i =
      ((-4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * fourierVort3 k v i := by
  unfold fourierVortLap3 fourierVortHessDiag3 normSq3R dot3R kVec
  simp only [Fin.sum_univ_three]
  push_cast
  ring

/-- Helper: If `f` has a local max at `0` (`∀ᶠ h in 𝓝 0, f h ≤ f 0`) and continuous/existing
first and second derivatives `(HasDerivAt f d1 0)` and `(∀ᶠ h in 𝓝 0, HasDerivAt f (f' h) h)`
with `(HasDerivAt f' d2 0)`, then `d1 = 0` and `d2 ≤ 0`. -/
private lemma first_second_deriv_at_localMax37 {f f' : ℝ → ℝ} {d1 d2 : ℝ}
    (hmax : ∀ᶠ h in 𝓝 (0 : ℝ), f h ≤ f 0)
    (hf0 : HasDerivAt f d1 0)
    (hf_nhd : ∀ᶠ h in 𝓝 (0 : ℝ), HasDerivAt f (f' h) h)
    (hf'0 : f' 0 = d1)
    (hf2 : HasDerivAt f' d2 0) :
    d1 = 0 ∧ d2 ≤ 0 := by
  have hd1_le : d1 ≤ 0 := by
    have hslope : Tendsto (fun h : ℝ => h⁻¹ * (f h - f 0)) (𝓝[>] 0) (𝓝 d1) := by
      simpa using hf0.tendsto_slope_zero_right
    have hnonpos : ∀ᶠ h in 𝓝[>] (0 : ℝ), h⁻¹ * (f h - f 0) ≤ 0 := by
      have h1 : ∀ᶠ h in 𝓝[>] (0 : ℝ), f h ≤ f 0 := hmax.filter_mono nhdsWithin_le_nhds
      have h2 : ∀ᶠ h in 𝓝[>] (0 : ℝ), (0 : ℝ) < h := self_mem_nhdsWithin
      filter_upwards [h1, h2] with h hh_le hh_pos
      exact mul_nonpos_of_nonneg_of_nonpos (inv_nonneg.mpr hh_pos.le) (sub_nonpos.mpr hh_le)
    exact le_of_tendsto hslope hnonpos
  have hd1_ge : 0 ≤ d1 := by
    have hf0' : HasDerivAt f d1 (-0) := by simpa only [neg_zero] using hf0
    have hg0 : HasDerivAt (fun h : ℝ => f (-h)) (-d1) 0 := by
      have hc := hf0'.comp (h := fun h : ℝ => -h) (0 : ℝ) (hasDerivAt_id (0 : ℝ)).neg
      have hneg1 : d1 * -1 = -d1 := by ring
      rw [hneg1] at hc
      exact hc
    have hslope : Tendsto (fun h : ℝ => h⁻¹ * (f (-h) - f 0)) (𝓝[>] 0) (𝓝 (-d1)) := by
      simpa using hg0.tendsto_slope_zero_right
    have hnonpos : ∀ᶠ h in 𝓝[>] (0 : ℝ), h⁻¹ * (f (-h) - f 0) ≤ 0 := by
      have ht : Tendsto (fun h : ℝ => -h) (𝓝[>] (0 : ℝ)) (𝓝 (0 : ℝ)) := by
        simpa using (continuous_neg.continuousAt.tendsto.mono_left nhdsWithin_le_nhds :
          Tendsto (fun h : ℝ => -h) (𝓝[>] (0 : ℝ)) (𝓝 (-(0 : ℝ))))
      have h1 : ∀ᶠ h in 𝓝[>] (0 : ℝ), f (-h) ≤ f 0 := hmax.filter_mono ht
      have h2 : ∀ᶠ h in 𝓝[>] (0 : ℝ), (0 : ℝ) < h := self_mem_nhdsWithin
      filter_upwards [h1, h2] with h hh_le hh_pos
      exact mul_nonpos_of_nonneg_of_nonpos (inv_nonneg.mpr hh_pos.le) (sub_nonpos.mpr hh_le)
    have hneg_le : -d1 ≤ 0 := le_of_tendsto hslope hnonpos
    linarith
  have hd1 : d1 = 0 := le_antisymm hd1_le hd1_ge
  refine ⟨hd1, ?_⟩
  by_contra hlt
  push Not at hlt
  have hderiv_pos : ∀ᶠ h in 𝓝[>] (0 : ℝ), 0 < f' h := by
    have hslope : Tendsto (fun h : ℝ => (f' h - f' 0) / h) (𝓝[>] (0 : ℝ)) (𝓝 d2) := by
      have hs := hf2.tendsto_slope_zero_right
      simpa [smul_eq_mul, div_eq_inv_mul, zero_add, sub_zero] using hs
    have hpos_slope : ∀ᶠ h in 𝓝[>] (0 : ℝ), 0 < (f' h - f' 0) / h :=
      hslope.eventually (Ioi_mem_nhds hlt)
    have hpos_h : ∀ᶠ h in 𝓝[>] (0 : ℝ), (0 : ℝ) < h := self_mem_nhdsWithin
    filter_upwards [hpos_slope, hpos_h] with h hs hh
    have hmul := mul_pos hs hh
    have hsub : 0 < f' h - f' 0 := by rwa [div_mul_cancel₀ _ hh.ne'] at hmul
    linarith [hf'0, hd1]
  have hcomb :
      ∀ᶠ c in 𝓝 (0 : ℝ), f c ≤ f 0 ∧ HasDerivAt f (f' c) c ∧ (0 < c → 0 < f' c) :=
    hmax.and (hf_nhd.and (eventually_nhdsWithin_iff.mp hderiv_pos))
  obtain ⟨δ, hδ_pos, hδ_ball⟩ := Metric.eventually_nhds_iff.mp hcomb
  set h : ℝ := δ / 2
  have hh_pos : 0 < h := by positivity
  have hh_lt_δ : h < δ := by dsimp only [h]; linarith
  have hc_hasDeriv : ∀ c ∈ Set.Icc (0 : ℝ) h, HasDerivAt f (f' c) c := fun c hc => by
    have hdist : dist c 0 < δ := by
      rw [Real.dist_eq, sub_zero, abs_of_nonneg hc.1]
      exact lt_of_le_of_lt hc.2 hh_lt_δ
    exact (hδ_ball hdist).2.1
  have hcont : ContinuousOn f (Set.Icc (0 : ℝ) h) := fun c hc =>
    (hc_hasDeriv c hc).continuousAt.continuousWithinAt
  have hdiff : ∀ c ∈ Set.Ioo (0 : ℝ) h, HasDerivAt f (f' c) c := fun c hc =>
    hc_hasDeriv c ⟨hc.1.le, hc.2.le⟩
  obtain ⟨c, hc_mem, hc_eq⟩ := exists_hasDerivAt_eq_slope f f' hh_pos hcont hdiff
  have hc_dist : dist c 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_of_nonneg hc_mem.1.le]
    exact lt_of_le_of_lt hc_mem.2.le hh_lt_δ
  have hf'c_pos : 0 < f' c := (hδ_ball hc_dist).2.2 hc_mem.1
  have hfh_gt : f 0 < f h := by
    have hmul : f h - f 0 = f' c * h := by
      have := hc_eq.symm
      field_simp [hh_pos.ne'] at this ⊢
      linarith
    linarith [mul_pos hf'c_pos hh_pos]
  have hh_dist : dist h 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_of_nonneg hh_pos.le]
    exact hh_lt_δ
  exact not_lt.mpr (hδ_ball hh_dist).1 hfh_gt

/-- Helper: Integral of `ω · (u · ∇)ω` over `Torus3` vanishes for any divergence-free trigonometric
polynomial `u` via Fourier triple-sum mode cancellation `k₁ + k₂ + k₃ = 0`. -/
private lemma integral_vort_dot_adv_zero37 (K : Finset (Fin 3 → ℤ)) (hK : IsSymmetricCutoff K)
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : IsRealFourierField K u) (hdiv : IsDivFreeOn K u) :
    ∫ x : Torus3, dot3R (physVortVecR K u x) (physVortAdvR K u x) ∂torus3Haar = 0 := by
  have him_vel : ∀ j : Fin 3, ∀ x : Torus3, (trigPoly K (fun k => u k j) x).im = 0 := fun j x =>
    trigPoly_im_zero_of_hermitian37 K hK (fun k => u k j) (fun k hk => (hreal k hk j).symm) x
  have him_vort : ∀ i : Fin 3, ∀ x : Torus3,
      (trigPoly K (fun k => fourierVort3 k (u k) i) x).im = 0 := fun i x =>
    trigPoly_im_zero_of_hermitian37 K hK (fun k => fourierVort3 k (u k) i)
      (fun k hk => fourierVort3_hermitian37 K u hreal hk i) x
  have him_vortGrad : ∀ i j : Fin 3, ∀ x : Torus3,
      (trigPoly K (fun k => fourierVortGrad3 k (u k) i j) x).im = 0 := fun i j x =>
    (step36_phys_vort_grad_deriv_and_mag_dir_calculus K hK u hreal x j).1 i
  have htriple :
      ∀ (i j : Fin 3) (x : Torus3),
        physVortVecR K u x i * (physVelR K u x j * physVortGradMatR K u x i j) =
          (trigPoly K (fun k => fourierVort3 k (u k) i) x *
            (trigPoly K (fun k => u k j) x *
              trigPoly K (fun k => fourierVortGrad3 k (u k) i j) x)).re := by
    intro i j x
    change (trigPoly K (fun k => fourierVort3 k (u k) i) x).re *
        ((trigPoly K (fun k => u k j) x).re *
          (trigPoly K (fun k => fourierVortGrad3 k (u k) i j) x).re) =
      (trigPoly K (fun k => fourierVort3 k (u k) i) x *
        (trigPoly K (fun k => u k j) x *
          trigPoly K (fun k => fourierVortGrad3 k (u k) i j) x)).re
    simp only [Complex.mul_re, Complex.mul_im, him_vel j x, him_vort i x, him_vortGrad i j x]
    ring
  have hint_c : ∀ k : Fin 3 → ℤ,
      ∫ x : Torus3, fourierChar3 k x ∂torus3Haar = if k = 0 then 1 else 0 := by
    intro k
    by_cases hk0 : k = 0
    · subst hk0
      have h1 : (fun _ : Torus3 => fourierChar3 0 (0 : Torus3)) = fun _ => (1 : ℂ) := by
        unfold fourierChar3; simp
      have h0_pt : ∀ x : Torus3, fourierChar3 0 x = 1 := fun x => by unfold fourierChar3; simp
      have hfun : (fun x : Torus3 => fourierChar3 0 x) = fun _ => (1 : ℂ) := funext h0_pt
      rw [hfun, MeasureTheory.integral_const]
      simp
    · have hne0 : (0 : Fin 3 → ℤ) ≠ k := Ne.symm hk0
      have hc1 :
          ∫ x : Torus3, ‖fourierChar3 0 x + fourierChar3 k x‖ ^ 2 ∂torus3Haar = 2 := by
        have heq :
            (fun x : Torus3 => ‖fourierChar3 0 x + fourierChar3 k x‖ ^ 2) =
              fun x : Torus3 =>
                ‖∑ m ∈ ({0, k} : Finset (Fin 3 → ℤ)), (1 : ℂ) * fourierChar3 m x‖ ^ 2 := by
          ext x; rw [Finset.sum_pair hne0]; simp
        rw [heq, step27_parseval_finite_trig_poly, Finset.sum_pair hne0]
        norm_num
      have hci :
          ∫ x : Torus3, ‖Complex.I * fourierChar3 0 x + fourierChar3 k x‖ ^ 2 ∂torus3Haar =
            2 := by
        have heq :
            (fun x : Torus3 => ‖Complex.I * fourierChar3 0 x + fourierChar3 k x‖ ^ 2) =
              fun x : Torus3 =>
                ‖∑ m ∈ ({0, k} : Finset (Fin 3 → ℤ)),
                  (if m = 0 then Complex.I else 1) * fourierChar3 m x‖ ^ 2 := by
          ext x; rw [Finset.sum_pair hne0]; simp [hne0.symm]
        rw [heq, step27_parseval_finite_trig_poly, Finset.sum_pair hne0]
        simp [hne0.symm]
        norm_num
      have h0_one : ∀ x : Torus3, fourierChar3 0 x = 1 := fun x => by
        unfold fourierChar3; simp
      have hk_sq : ∀ x : Torus3, (fourierChar3 k x).re ^ 2 + (fourierChar3 k x).im ^ 2 = 1 := by
        intro x
        have h := step27_fourierChar3_norm k x
        have h2 : ‖fourierChar3 k x‖ ^ 2 = 1 := by rw [h]; norm_num
        rwa [Complex.sq_norm, Complex.normSq_apply, ← sq, ← sq] at h2
      have hexp1 :
          (fun x : Torus3 => ‖fourierChar3 0 x + fourierChar3 k x‖ ^ 2) =
            fun x : Torus3 => (2 : ℝ) + 2 * (fourierChar3 k x).re := by
        ext x
        rw [h0_one x, Complex.sq_norm, Complex.normSq_apply]
        simp only [Complex.add_re, Complex.one_re, Complex.add_im, Complex.one_im]
        nlinarith [hk_sq x]
      have hexp2 :
          (fun x : Torus3 => ‖Complex.I * fourierChar3 0 x + fourierChar3 k x‖ ^ 2) =
            fun x : Torus3 => (2 : ℝ) + 2 * (fourierChar3 k x).im := by
        ext x
        rw [h0_one x, mul_one, Complex.sq_norm, Complex.normSq_apply]
        simp only [Complex.add_re, Complex.I_re, zero_add, Complex.add_im, Complex.I_im]
        nlinarith [hk_sq x]
      have h_two : Continuous (fun _ : Torus3 => (2 : ℝ)) := continuous_const
      have hconst2 : ∫ _ : Torus3, (2 : ℝ) ∂torus3Haar = 2 := by
        rw [MeasureTheory.integral_const]
        simp
      have hint_2re :
          MeasureTheory.Integrable (fun x : Torus3 => (2 : ℝ) * (fourierChar3 k x).re)
            torus3Haar :=
        (h_two.mul (Complex.continuous_re.comp
          (step27_fourierChar3_continuous k))).integrable_of_hasCompactSupport
          (HasCompactSupport.of_compactSpace _)
      have hint_2im :
          MeasureTheory.Integrable (fun x : Torus3 => (2 : ℝ) * (fourierChar3 k x).im)
            torus3Haar :=
        (h_two.mul (Complex.continuous_im.comp
          (step27_fourierChar3_continuous k))).integrable_of_hasCompactSupport
          (HasCompactSupport.of_compactSpace _)
      have hint_2 : MeasureTheory.Integrable (fun _ : Torus3 => (2 : ℝ)) torus3Haar :=
        h_two.integrable_of_hasCompactSupport (HasCompactSupport.of_compactSpace _)
      have hre0 : ∫ x : Torus3, (fourierChar3 k x).re ∂torus3Haar = 0 := by
        rw [hexp1, MeasureTheory.integral_add hint_2 hint_2re, hconst2,
          MeasureTheory.integral_const_mul] at hc1
        linarith
      have him0 : ∫ x : Torus3, (fourierChar3 k x).im ∂torus3Haar = 0 := by
        rw [hexp2, MeasureTheory.integral_add hint_2 hint_2im, hconst2,
          MeasureTheory.integral_const_mul] at hci
        linarith
      simp only [hk0, ↓reduceIte]
      apply Complex.ext
      · have hcre := Complex.reCLM.integral_comp_comm
          (μ := torus3Haar)
          ((step27_fourierChar3_continuous k).integrable_of_hasCompactSupport
            (HasCompactSupport.of_compactSpace _))
        dsimp only [Complex.reCLM_apply] at hcre
        change (∫ x : Torus3, fourierChar3 k x ∂torus3Haar).re = 0
        rw [← hcre, hre0]
      · have hcim := Complex.imCLM.integral_comp_comm
          (μ := torus3Haar)
          ((step27_fourierChar3_continuous k).integrable_of_hasCompactSupport
            (HasCompactSupport.of_compactSpace _))
        dsimp only [Complex.imCLM_apply] at hcim
        change (∫ x : Torus3, fourierChar3 k x ∂torus3Haar).im = 0
        rw [← hcim, him0]
  have hre_int :
      ∀ c : ℂ, ∀ k : Fin 3 → ℤ,
        ∫ x : Torus3, (c * fourierChar3 k x).re ∂torus3Haar =
          if k = 0 then c.re else 0 := by
    intro c k
    have hf : (fun x : Torus3 => (c * fourierChar3 k x).re) =
        fun x : Torus3 => c.re * (fourierChar3 k x).re - c.im * (fourierChar3 k x).im := by
      ext x; simp [Complex.mul_re]
    have hc_re : Continuous (fun _ : Torus3 => c.re) := continuous_const
    have hc_im : Continuous (fun _ : Torus3 => c.im) := continuous_const
    have hint_re_f :
        MeasureTheory.Integrable (fun x : Torus3 => c.re * (fourierChar3 k x).re) torus3Haar :=
      (hc_re.mul (Complex.continuous_re.comp
        (step27_fourierChar3_continuous k))).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
    have hint_im_f :
        MeasureTheory.Integrable (fun x : Torus3 => c.im * (fourierChar3 k x).im) torus3Haar :=
      (hc_im.mul (Complex.continuous_im.comp
        (step27_fourierChar3_continuous k))).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
    have hcomp :
        ∫ x : Torus3, (c * fourierChar3 k x).re ∂torus3Haar =
          c.re * (∫ x : Torus3, (fourierChar3 k x).re ∂torus3Haar) -
            c.im * (∫ x : Torus3, (fourierChar3 k x).im ∂torus3Haar) := by
      rw [hf, MeasureTheory.integral_sub hint_re_f hint_im_f,
        MeasureTheory.integral_const_mul, MeasureTheory.integral_const_mul]
    have hcre :
        ∫ x : Torus3, (fourierChar3 k x).re ∂torus3Haar =
          (∫ x : Torus3, fourierChar3 k x ∂torus3Haar).re := by
      have h := Complex.reCLM.integral_comp_comm
        (μ := torus3Haar)
        ((step27_fourierChar3_continuous k).integrable_of_hasCompactSupport
          (HasCompactSupport.of_compactSpace _))
      dsimp only [Complex.reCLM_apply] at h
      exact h
    have hcim :
        ∫ x : Torus3, (fourierChar3 k x).im ∂torus3Haar =
          (∫ x : Torus3, fourierChar3 k x ∂torus3Haar).im := by
      have h := Complex.imCLM.integral_comp_comm
        (μ := torus3Haar)
        ((step27_fourierChar3_continuous k).integrable_of_hasCompactSupport
          (HasCompactSupport.of_compactSpace _))
      dsimp only [Complex.imCLM_apply] at h
      exact h
    rw [hcomp, hcre, hcim, hint_c k]
    split_ifs <;> simp
  have hterm_zero : ∀ i : Fin 3,
      ∫ x : Torus3, ∑ j : Fin 3,
        physVortVecR K u x i * (physVelR K u x j * physVortGradMatR K u x i j) ∂torus3Haar = 0 := by
    intro i
    have hre_sum : ∀ {ι : Type} (s : Finset ι) (g : ι → ℂ),
        (∑ k ∈ s, g k).re = ∑ k ∈ s, (g k).re := fun s g => by
      classical
      induction s using Finset.induction_on with
      | empty => simp
      | @insert a s ha ih => simp [Finset.sum_insert ha, Complex.add_re, ih]
    have hpt :
        (fun x : Torus3 => ∑ j : Fin 3,
          physVortVecR K u x i * (physVelR K u x j * physVortGradMatR K u x i j)) =
          fun x : Torus3 =>
            (∑ k₁ ∈ K, ∑ k₂ ∈ K, ∑ k₃ ∈ K,
              (∑ j : Fin 3,
                fourierVort3 k₁ (u k₁) i * u k₂ j * fourierVortGrad3 k₃ (u k₃) i j) *
                fourierChar3 (k₁ + k₂ + k₃) x).re := by
      ext x
      simp_rw [htriple i]
      rw [← hre_sum (Finset.univ : Finset (Fin 3)) (fun j =>
        trigPoly K (fun k => fourierVort3 k (u k) i) x *
          (trigPoly K (fun k => u k j) x * trigPoly K (fun k => fourierVortGrad3 k (u k) i j) x))]
      refine congrArg Complex.re ?_
      unfold trigPoly
      have hchar_add : ∀ a b c : Fin 3 → ℤ,
          fourierChar3 a x * (fourierChar3 b x * fourierChar3 c x) =
            fourierChar3 (a + b + c) x := by
        intro a b c
        rw [step27_fourierChar3_add (a + b) c x, step27_fourierChar3_add a b x]
        ring
      simp_rw [Finset.sum_mul, Finset.mul_sum]
      rw [Finset.sum_comm (s := Finset.univ) (t := K)]
      refine Finset.sum_congr rfl fun k₁ _ => ?_
      rw [Finset.sum_comm (s := Finset.univ) (t := K)]
      refine Finset.sum_congr rfl fun k₂ _ => ?_
      rw [Finset.sum_comm (s := Finset.univ) (t := K)]
      refine Finset.sum_congr rfl fun k₃ _ => ?_
      refine Finset.sum_congr rfl fun j _ => ?_
      calc
        fourierVort3 k₁ (u k₁) i * fourierChar3 k₁ x *
            (u k₂ j * fourierChar3 k₂ x *
              (fourierVortGrad3 k₃ (u k₃) i j * fourierChar3 k₃ x))
            = (fourierVort3 k₁ (u k₁) i * u k₂ j * fourierVortGrad3 k₃ (u k₃) i j) *
                (fourierChar3 k₁ x * (fourierChar3 k₂ x * fourierChar3 k₃ x)) := by ring
        _ = (fourierVort3 k₁ (u k₁) i * u k₂ j * fourierVortGrad3 k₃ (u k₃) i j) *
                fourierChar3 (k₁ + k₂ + k₃) x := by rw [hchar_add]
    rw [hpt]
    have hsum_re :
        (fun x : Torus3 =>
          (∑ k₁ ∈ K, ∑ k₂ ∈ K, ∑ k₃ ∈ K,
            (∑ j : Fin 3, fourierVort3 k₁ (u k₁) i * u k₂ j * fourierVortGrad3 k₃ (u k₃) i j) *
              fourierChar3 (k₁ + k₂ + k₃) x).re) =
          fun x : Torus3 =>
            ∑ k₁ ∈ K, ∑ k₂ ∈ K, ∑ k₃ ∈ K,
              ((∑ j : Fin 3, fourierVort3 k₁ (u k₁) i * u k₂ j * fourierVortGrad3 k₃ (u k₃) i j) *
                fourierChar3 (k₁ + k₂ + k₃) x).re := by
      ext x
      rw [hre_sum K (fun k₁ => ∑ k₂ ∈ K, ∑ k₃ ∈ K,
        (∑ j : Fin 3, fourierVort3 k₁ (u k₁) i * u k₂ j * fourierVortGrad3 k₃ (u k₃) i j) *
          fourierChar3 (k₁ + k₂ + k₃) x)]
      refine Finset.sum_congr rfl fun k₁ _ => ?_
      rw [hre_sum K (fun k₂ => ∑ k₃ ∈ K,
        (∑ j : Fin 3, fourierVort3 k₁ (u k₁) i * u k₂ j * fourierVortGrad3 k₃ (u k₃) i j) *
          fourierChar3 (k₁ + k₂ + k₃) x)]
      refine Finset.sum_congr rfl fun k₂ _ => hre_sum K (fun k₃ =>
        (∑ j : Fin 3, fourierVort3 k₁ (u k₁) i * u k₂ j * fourierVortGrad3 k₃ (u k₃) i j) *
          fourierChar3 (k₁ + k₂ + k₃) x)
    rw [hsum_re]
    have hint3 : ∀ k₁ ∈ K, ∀ k₂ ∈ K, ∀ k₃ ∈ K,
        MeasureTheory.Integrable
          (fun x : Torus3 =>
            ((∑ j : Fin 3, fourierVort3 k₁ (u k₁) i * u k₂ j * fourierVortGrad3 k₃ (u k₃) i j) *
              fourierChar3 (k₁ + k₂ + k₃) x).re) torus3Haar := fun k₁ _ k₂ _ k₃ _ =>
      (Complex.continuous_re.comp (continuous_const.mul
        (step27_fourierChar3_continuous (k₁ + k₂ + k₃)))).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
    have hint2 : ∀ k₁ ∈ K, ∀ k₂ ∈ K,
        MeasureTheory.Integrable
          (fun x : Torus3 => ∑ k₃ ∈ K,
            ((∑ j : Fin 3, fourierVort3 k₁ (u k₁) i * u k₂ j * fourierVortGrad3 k₃ (u k₃) i j) *
              fourierChar3 (k₁ + k₂ + k₃) x).re) torus3Haar := fun k₁ _ k₂ _ =>
      (continuous_finsetSum37 K _ fun k₃ _ => Complex.continuous_re.comp
        (continuous_const.mul (step27_fourierChar3_continuous (k₁ + k₂ + k₃)))).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
    have hint1 : ∀ k₁ ∈ K,
        MeasureTheory.Integrable
          (fun x : Torus3 => ∑ k₂ ∈ K, ∑ k₃ ∈ K,
            ((∑ j : Fin 3, fourierVort3 k₁ (u k₁) i * u k₂ j * fourierVortGrad3 k₃ (u k₃) i j) *
              fourierChar3 (k₁ + k₂ + k₃) x).re) torus3Haar := fun k₁ _ =>
      (continuous_finsetSum37 K _ fun k₂ _ => continuous_finsetSum37 K _ fun k₃ _ =>
        Complex.continuous_re.comp (continuous_const.mul
          (step27_fourierChar3_continuous (k₁ + k₂ + k₃)))).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
    rw [MeasureTheory.integral_finsetSum K hint1]
    have hswap_int :
        ∑ k₁ ∈ K, ∫ x : Torus3, ∑ k₂ ∈ K, ∑ k₃ ∈ K,
            ((∑ j : Fin 3, fourierVort3 k₁ (u k₁) i * u k₂ j * fourierVortGrad3 k₃ (u k₃) i j) *
              fourierChar3 (k₁ + k₂ + k₃) x).re ∂torus3Haar =
          ∑ k₁ ∈ K, ∑ k₂ ∈ K, ∑ k₃ ∈ K,
            if k₁ + k₂ + k₃ = 0 then
              (∑ j : Fin 3,
                fourierVort3 k₁ (u k₁) i * u k₂ j * fourierVortGrad3 k₃ (u k₃) i j).re
            else 0 := by
      refine Finset.sum_congr rfl fun k₁ hk₁ => ?_
      rw [MeasureTheory.integral_finsetSum K (hint2 k₁ hk₁)]
      refine Finset.sum_congr rfl fun k₂ hk₂ => ?_
      rw [MeasureTheory.integral_finsetSum K (hint3 k₁ hk₁ k₂ hk₂)]
      exact Finset.sum_congr rfl fun k₃ _ => hre_int _ _
    rw [hswap_int]
    let T3 : (Fin 3 → ℤ) → (Fin 3 → ℤ) → (Fin 3 → ℤ) → ℝ := fun k₁ k₂ k₃ =>
      if k₁ + k₂ + k₃ = 0 then
        (∑ j : Fin 3, fourierVort3 k₁ (u k₁) i * u k₂ j * fourierVortGrad3 k₃ (u k₃) i j).re
      else 0
    have hsym_pair :
        ∀ k₁ ∈ K, ∀ k₂ ∈ K, ∀ k₃ ∈ K, T3 k₁ k₂ k₃ + T3 k₃ k₂ k₁ = 0 := by
      intro k₁ _ k₂ hk₂ k₃ _
      dsimp only [T3]
      have hadd_eq : (k₃ + k₂ + k₁ = 0) ↔ (k₁ + k₂ + k₃ = 0) := by
        have : k₃ + k₂ + k₁ = k₁ + k₂ + k₃ := by abel
        rw [this]
      rw [if_congr hadd_eq rfl rfl]
      by_cases hsum0 : k₁ + k₂ + k₃ = 0
      · simp only [hsum0, ↓reduceIte, ← Complex.add_re]
        have hk13 : ∀ j : Fin 3, ((k₁ j + k₃ j : ℤ) : ℂ) = -((k₂ j : ℤ) : ℂ) := by
          intro j
          have hcomp := congrFun hsum0 j
          simp only [Pi.add_apply, Pi.zero_apply] at hcomp
          have heq : k₁ j + k₃ j = -k₂ j := by omega
          push_cast [heq]
          ring
        have hcomb :
            (∑ j : Fin 3, fourierVort3 k₁ (u k₁) i * u k₂ j * fourierVortGrad3 k₃ (u k₃) i j) +
              (∑ j : Fin 3, fourierVort3 k₃ (u k₃) i * u k₂ j * fourierVortGrad3 k₁ (u k₁) i j) =
              -((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                fourierVort3 k₁ (u k₁) i * fourierVort3 k₃ (u k₃) i *
                ∑ j : Fin 3, ((k₂ j : ℤ) : ℂ) * u k₂ j := by
          rw [← Finset.sum_add_distrib, Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => ?_
          unfold fourierVortGrad3
          have hcast : ((k₃ j : ℤ) : ℂ) + ((k₁ j : ℤ) : ℂ) = -((k₂ j : ℤ) : ℂ) := by
            have hcomp := congrFun hsum0 j
            simp only [Pi.add_apply, Pi.zero_apply] at hcomp
            have heq : k₃ j + k₁ j = -k₂ j := by omega
            exact_mod_cast heq
          calc
            fourierVort3 k₁ (u k₁) i * u k₂ j *
                  (((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k₃ j : ℤ) : ℂ) *
                    fourierVort3 k₃ (u k₃) i) +
                fourierVort3 k₃ (u k₃) i * u k₂ j *
                  (((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k₁ j : ℤ) : ℂ) *
                    fourierVort3 k₁ (u k₁) i)
                = ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                    fourierVort3 k₁ (u k₁) i * fourierVort3 k₃ (u k₃) i *
                    (((k₃ j : ℤ) : ℂ) + ((k₁ j : ℤ) : ℂ)) * u k₂ j := by ring
            _ = -((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                    fourierVort3 k₁ (u k₁) i * fourierVort3 k₃ (u k₃) i *
                    (((k₂ j : ℤ) : ℂ) * u k₂ j) := by rw [hcast]; ring
        have hd : ∑ j : Fin 3, ((k₂ j : ℤ) : ℂ) * u k₂ j = 0 := by
          have := hdiv k₂ hk₂
          simpa [Fin.sum_univ_three] using this
        rw [hcomb, hd, mul_zero, Complex.zero_re]
      · simp [hsum0]
    have hdouble :
        (∑ k₁ ∈ K, ∑ k₂ ∈ K, ∑ k₃ ∈ K, T3 k₁ k₂ k₃) +
          (∑ k₁ ∈ K, ∑ k₂ ∈ K, ∑ k₃ ∈ K, T3 k₁ k₂ k₃) = 0 := by
      have hswap_k13 :
          ∑ k₁ ∈ K, ∑ k₂ ∈ K, ∑ k₃ ∈ K, T3 k₁ k₂ k₃ =
            ∑ k₁ ∈ K, ∑ k₂ ∈ K, ∑ k₃ ∈ K, T3 k₃ k₂ k₁ := by
        calc
          ∑ k₁ ∈ K, ∑ k₂ ∈ K, ∑ k₃ ∈ K, T3 k₁ k₂ k₃
              = ∑ k₂ ∈ K, ∑ k₁ ∈ K, ∑ k₃ ∈ K, T3 k₁ k₂ k₃ := Finset.sum_comm
          _ = ∑ k₂ ∈ K, ∑ k₃ ∈ K, ∑ k₁ ∈ K, T3 k₁ k₂ k₃ :=
              Finset.sum_congr rfl fun k₂ _ => Finset.sum_comm
          _ = ∑ k₂ ∈ K, ∑ k₁ ∈ K, ∑ k₃ ∈ K, T3 k₃ k₂ k₁ :=
              Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => rfl
          _ = ∑ k₁ ∈ K, ∑ k₂ ∈ K, ∑ k₃ ∈ K, T3 k₃ k₂ k₁ := Finset.sum_comm
      conv_lhs => arg 2; rw [hswap_k13]
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_eq_zero fun k₁ hk₁ => ?_
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_eq_zero fun k₂ hk₂ => ?_
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_eq_zero fun k₃ hk₃ => hsym_pair k₁ hk₁ k₂ hk₂ k₃ hk₃
    linarith
  unfold dot3R physVortAdvR
  have hint_i : ∀ i ∈ (Finset.univ : Finset (Fin 3)),
      MeasureTheory.Integrable
        (fun x : Torus3 => ∑ j : Fin 3,
          physVortVecR K u x i * (physVelR K u x j * physVortGradMatR K u x i j)) torus3Haar :=
    fun i _ =>
      (continuous_finsetSum37 Finset.univ _ fun j _ =>
        (continuous_physVortVecR37 K u i).mul
          ((continuous_physVelR37 K u j).mul (continuous_physVortGradMatR37 K u i j))).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
  have heq_sum :
      (fun x : Torus3 => ∑ i : Fin 3, physVortVecR K u x i *
        ∑ j : Fin 3, physVelR K u x j * physVortGradMatR K u x i j) =
        fun x : Torus3 => ∑ i : Fin 3, ∑ j : Fin 3,
          physVortVecR K u x i * (physVelR K u x j * physVortGradMatR K u x i j) := by
    ext x
    refine Finset.sum_congr rfl fun i _ => Finset.mul_sum _ _ _
  rw [heq_sum, MeasureTheory.integral_finsetSum Finset.univ hint_i]
  exact Finset.sum_eq_zero fun i _ => hterm_zero i

/-! ### Flagship Theorems (10) -/

/-- **Theorem 1 — Second-Order Vorticity Laplacian Calculus & Integration by Parts**:
for any symmetric, real field `u`, `physVortLapR` is real-valued and equals `∑_j ∂_j² ω`, both
`physVortVecR` and `physVortGradMatR` admit exact coordinate `HasDerivAt` derivatives at EVERY
shift `h₀ : ℝ`, and for divergence-free `u`, integration by parts yields
`∫_{T³} ω · Δω dx = -galerkinPalinstrophy = -(P_mag + P_dir)`. -/
theorem step37_phys_vort_lap_deriv_and_ibp_palinstrophy
    (K : Finset (Fin 3 → ℤ)) (hK : IsSymmetricCutoff K)
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : IsRealFourierField K u) :
    (∀ x : Torus3, ∀ i : Fin 3,
      (trigPoly K (fun k => fourierVortLap3 k (u k) i) x).im = 0 ∧
      physVortLapR K u x i = ∑ j : Fin 3, physVortHessDiagR K u x i j) ∧
      (∀ x : Torus3, ∀ i j : Fin 3, ∀ h₀ : ℝ,
        HasDerivAt (fun h : ℝ => physVortVecR K u (torusShift x j h) i)
          (physVortGradMatR K u (torusShift x j h₀) i j) h₀ ∧
        HasDerivAt (fun h : ℝ => physVortGradMatR K u (torusShift x j h) i j)
          (physVortHessDiagR K u (torusShift x j h₀) i j) h₀) ∧
      (IsDivFreeOn K u →
        ∫ x : Torus3, dot3R (physVortVecR K u x) (physVortLapR K u x) ∂torus3Haar =
          -galerkinPalinstrophy K (fun _ => u) 0 ∧
        ∫ x : Torus3, dot3R (physVortVecR K u x) (physVortLapR K u x) ∂torus3Haar =
          -(physPalinstrophyMag K u + physPalinstrophyDir K u)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro x i
    refine ⟨trigPoly_im_zero_of_hermitian37 K hK (fun k => fourierVortLap3 k (u k) i)
      (fun k hk => fourierVortLap3_hermitian37 K u hreal hk i) x, ?_⟩
    unfold physVortLapR physVortHessDiagR trigPoly fourierVortLap3
    have hsum :
        (∑ k ∈ K, (∑ j : Fin 3, fourierVortHessDiag3 k (u k) i j) * fourierChar3 k x) =
          ∑ j : Fin 3, ∑ k ∈ K, fourierVortHessDiag3 k (u k) i j * fourierChar3 k x := by
      simp_rw [Finset.sum_mul]
      exact Finset.sum_comm
    rw [hsum]
    have hre : ∀ s : Finset (Fin 3), ∀ g : Fin 3 → ℂ, (∑ j ∈ s, g j).re = ∑ j ∈ s, (g j).re := by
      intro s g
      classical
      induction s using Finset.induction_on with
      | empty => simp
      | @insert a s ha ih => simp [Finset.sum_insert ha, Complex.add_re, ih]
    exact hre Finset.univ _
  · intro x i j h₀
    have hshift_sub : HasDerivAt (fun h : ℝ => h - h₀) 1 h₀ := by
      simpa only [id_eq] using (hasDerivAt_id h₀).sub_const h₀
    have hv0 :
        HasDerivAt (fun δ : ℝ => physVortVecR K u (torusShift (torusShift x j h₀) j δ) i)
          (physVortGradMatR K u (torusShift x j h₀) i j) (h₀ - h₀) := by
      simpa only [sub_self] using
        (step36_phys_vort_grad_deriv_and_mag_dir_calculus K hK u hreal (torusShift x j h₀) j).2.1 i
    have hv_shift :
        HasDerivAt (fun h : ℝ => physVortVecR K u (torusShift x j h) i)
          (physVortGradMatR K u (torusShift x j h₀) i j) h₀ := by
      have hc := hv0.comp (h := fun h : ℝ => h - h₀) h₀ hshift_sub
      have hfn :
          ((fun δ : ℝ => physVortVecR K u (torusShift (torusShift x j h₀) j δ) i) ∘
            fun h : ℝ => h - h₀) =
            fun h : ℝ => physVortVecR K u (torusShift x j h) i := by
        ext h
        change physVortVecR K u (torusShift (torusShift x j h₀) j (h - h₀)) i = _
        rw [← torusShift_add37 x j h₀ (h - h₀)]
        have hh : h₀ + (h - h₀) = h := by ring
        rw [hh]
      simpa only [hfn, mul_one] using hc
    have hg0 :
        HasDerivAt
          (fun δ : ℝ => physVortGradMatR K u (torusShift (torusShift x j h₀) j δ) i j)
          (physVortHessDiagR K u (torusShift x j h₀) i j) (h₀ - h₀) := by
      have hC :=
        step31_trigPoly_hasDerivAt_coord K (fun k => fourierVortGrad3 k (u k) i j)
          (torusShift x j h₀) j
      have hre := Complex.reCLM.hasFDerivAt.comp_hasDerivAt 0 hC
      change HasDerivAt
        (fun δ : ℝ => physVortGradMatR K u (torusShift (torusShift x j h₀) j δ) i j)
        (trigPolyPartial K (fun k => fourierVortGrad3 k (u k) i j) j (torusShift x j h₀)).re 0 at hre
      have heq_part :
          trigPolyPartial K (fun k => fourierVortGrad3 k (u k) i j) j (torusShift x j h₀) =
            trigPoly K (fun k => fourierVortHessDiag3 k (u k) i j) (torusShift x j h₀) := by
        unfold trigPolyPartial trigPoly fourierVortHessDiag3 fourierVortGrad3
        refine Finset.sum_congr rfl fun k _ => ?_
        have hI2 : Complex.I * Complex.I = -1 := Complex.I_mul_I
        calc
          ((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k j : ℤ) : ℂ) *
              (((2 * Real.pi : ℝ) : ℂ) * Complex.I * ((k j : ℤ) : ℂ) * fourierVort3 k (u k) i) *
                fourierChar3 k (torusShift x j h₀)
              = ((2 * Real.pi : ℝ) : ℂ) ^ 2 * ((k j : ℤ) : ℂ) ^ 2 * (Complex.I * Complex.I) *
                  fourierVort3 k (u k) i * fourierChar3 k (torusShift x j h₀) := by ring
          _ = -((2 * Real.pi : ℝ) : ℂ) ^ 2 * ((k j : ℤ) : ℂ) ^ 2 * fourierVort3 k (u k) i *
                  fourierChar3 k (torusShift x j h₀) := by rw [hI2]; ring
      rw [heq_part] at hre
      change HasDerivAt
        (fun δ : ℝ => physVortGradMatR K u (torusShift (torusShift x j h₀) j δ) i j)
        (physVortHessDiagR K u (torusShift x j h₀) i j) 0 at hre
      simpa only [sub_self] using hre
    have hg_shift :
        HasDerivAt (fun h : ℝ => physVortGradMatR K u (torusShift x j h) i j)
          (physVortHessDiagR K u (torusShift x j h₀) i j) h₀ := by
      have hc := hg0.comp (h := fun h : ℝ => h - h₀) h₀ hshift_sub
      have hfn :
          ((fun δ : ℝ => physVortGradMatR K u (torusShift (torusShift x j h₀) j δ) i j) ∘
            fun h : ℝ => h - h₀) =
            fun h : ℝ => physVortGradMatR K u (torusShift x j h) i j := by
        ext h
        change physVortGradMatR K u (torusShift (torusShift x j h₀) j (h - h₀)) i j = _
        rw [← torusShift_add37 x j h₀ (h - h₀)]
        have hh : h₀ + (h - h₀) = h := by ring
        rw [hh]
      simpa only [hfn, mul_one] using hc
    exact ⟨hv_shift, hg_shift⟩
  · intro hdiv
    have him_vort : ∀ i : Fin 3, ∀ x : Torus3,
        (trigPoly K (fun k => fourierVort3 k (u k) i) x).im = 0 := fun i x =>
      trigPoly_im_zero_of_hermitian37 K hK (fun k => fourierVort3 k (u k) i)
        (fun k hk => fourierVort3_hermitian37 K u hreal hk i) x
    have him_lap : ∀ i : Fin 3, ∀ x : Torus3,
        (trigPoly K (fun k => fourierVortLap3 k (u k) i) x).im = 0 := fun i x =>
      trigPoly_im_zero_of_hermitian37 K hK (fun k => fourierVortLap3 k (u k) i)
        (fun k hk => fourierVortLap3_hermitian37 K u hreal hk i) x
    have hint_i : ∀ i ∈ (Finset.univ : Finset (Fin 3)),
        MeasureTheory.Integrable (fun x : Torus3 => physVortVecR K u x i * physVortLapR K u x i)
          torus3Haar := fun i _ =>
      ((continuous_physVortVecR37 K u i).mul (continuous_physVortLapR37 K u i)).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
    have hcomp : ∀ i : Fin 3,
        ∫ x : Torus3, physVortVecR K u x i * physVortLapR K u x i ∂torus3Haar =
          ∑ k ∈ K, -(4 * Real.pi ^ 2 * normSq3R (kVec k) * ‖fourierVort3 k (u k) i‖ ^ 2) := by
      intro i
      rw [show (fun x : Torus3 => physVortVecR K u x i * physVortLapR K u x i) =
            fun x : Torus3 =>
              (trigPoly K (fun k => fourierVort3 k (u k) i) x).re *
                (trigPoly K (fun k => fourierVortLap3 k (u k) i) x).re from rfl]
      rw [trigPoly_real_inner37 K _ _ (him_vort i) (him_lap i)]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [fourierVortLap3_eq_scale37]
      have hmul :
          star (fourierVort3 k (u k) i) *
              (((-4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) * fourierVort3 k (u k) i) =
            ((-4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
              (star (fourierVort3 k (u k) i) * fourierVort3 k (u k) i) := by ring
      rw [hmul, Complex.re_ofReal_mul, Complex.star_def, Complex.conj_mul',
        ← Complex.ofReal_pow, Complex.ofReal_re]
      ring
    have hibp :
        ∫ x : Torus3, dot3R (physVortVecR K u x) (physVortLapR K u x) ∂torus3Haar =
          -galerkinPalinstrophy K (fun _ => u) 0 := by
      unfold dot3R
      rw [MeasureTheory.integral_finsetSum Finset.univ hint_i]
      simp_rw [hcomp]
      rw [Finset.sum_comm]
      unfold galerkinPalinstrophy
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun k hk => ?_
      have hvort_norm := (step28_mode_enstrophy_eq_two_strain_eq_grad k (u k) (hdiv k hk)).1
      have hgrad_norm :
          ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierGrad3 k (u k) i j‖ ^ 2 =
            4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u k r‖ ^ 2 := by
        simp only [Complex.sq_norm, Complex.normSq_apply, fourierGrad3, Fin.sum_univ_three,
          normSq3R, dot3R, kVec, Complex.mul_re, Complex.mul_im, Complex.ofReal_re,
          Complex.ofReal_im, Complex.intCast_re, Complex.intCast_im, Complex.I_re, Complex.I_im,
          zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
        ring
      have hsum_k :
          ∑ i : Fin 3, -(4 * Real.pi ^ 2 * normSq3R (kVec k) * ‖fourierVort3 k (u k) i‖ ^ 2) =
            -(4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ i : Fin 3, ‖fourierVort3 k (u k) i‖ ^ 2) := by
        rw [Finset.sum_neg_distrib, ← Finset.mul_sum]
      rw [hsum_k, ← hvort_norm, hgrad_norm]
      ring
    have hsplit := (step36_phys_palinstrophy_eq_galerkin_and_pythagorean_split K hK u hreal hdiv).2.2.2
    exact ⟨hibp, by rw [hibp, hsplit]⟩

/-- **Theorem 2 — Pointwise Second Directional Derivative & Exact `Δ|ω|` Laplacian Identity**:
at every point `x` with `ω(x) ≠ 0`, `|ω|` is twice-differentiable along every coordinate direction
`j` with exact `d²/dh²|_{h=0} |ω(x + h e_j)|`, and summing over `j = 0, 1, 2` gives the exact
identity `Δ|ω| = ξ · Δω + |ω| |∇ξ|²`. -/
theorem step37_phys_vort_mag_second_deriv_laplacian_identity
    (K : Finset (Fin 3 → ℤ)) (hK : IsSymmetricCutoff K)
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : IsRealFourierField K u)
    (x : Torus3) (hω : normSq3R (physVortVecR K u x) ≠ 0) :
    let ω : Vec3R := physVortVecR K u x
    let G : Mat3R := physVortGradMatR K u x
    let L : Vec3R := physVortLapR K u x
    let r : ℝ := Real.sqrt (normSq3R ω)
    let r' : (Fin 3 → ℝ) := fun j => (∑ i : Fin 3, ω i * G i j) / r
    let r'' : (Fin 3 → ℝ) := fun j =>
      (∑ i : Fin 3, ω i * physVortHessDiagR K u x i j + ∑ i : Fin 3, G i j ^ 2 - r' j ^ 2) / r
    (∀ j : Fin 3,
      HasDerivAt (fun h : ℝ => Real.sqrt (normSq3R (physVortVecR K u (torusShift x j h))))
        (r' j) 0 ∧
      HasDerivAt (fun h : ℝ =>
        (∑ i : Fin 3, physVortVecR K u (torusShift x j h) i *
            physVortGradMatR K u (torusShift x j h) i j) /
          Real.sqrt (normSq3R (physVortVecR K u (torusShift x j h))))
        (r'' j) 0) ∧
    (∑ j : Fin 3, r'' j = vortMagLapPoint ω G L) ∧
    (vortMagLapPoint ω G L = dot3R (vortUnitDir3R ω) L + r * vortDirGradSqPoint ω G) ∧
    (dot3R (vortUnitDir3R ω) L = vortMagLapPoint ω G L - r * vortDirGradSqPoint ω G) := by
  dsimp only
  set ω : Vec3R := physVortVecR K u x
  set G : Mat3R := physVortGradMatR K u x
  set L : Vec3R := physVortLapR K u x
  set r : ℝ := Real.sqrt (normSq3R ω)
  have hr_pos : 0 < r :=
    Real.sqrt_pos.mpr (lt_of_le_of_ne (step27_normSq3R_nonneg ω) (Ne.symm hω))
  have hr_ne : r ≠ 0 := hr_pos.ne'
  have hr_sq : r ^ 2 = normSq3R ω := Real.sq_sqrt (step27_normSq3R_nonneg ω)
  have hpart1 : ∀ j : Fin 3,
      HasDerivAt (fun h : ℝ => Real.sqrt (normSq3R (physVortVecR K u (torusShift x j h))))
        ((∑ i : Fin 3, ω i * G i j) / r) 0 ∧
      HasDerivAt (fun h : ℝ =>
        (∑ i : Fin 3, physVortVecR K u (torusShift x j h) i *
            physVortGradMatR K u (torusShift x j h) i j) /
          Real.sqrt (normSq3R (physVortVecR K u (torusShift x j h))))
        ((∑ i : Fin 3, ω i * physVortHessDiagR K u x i j + ∑ i : Fin 3, G i j ^ 2 -
            ((∑ i : Fin 3, ω i * G i j) / r) ^ 2) / r) 0 := by
    intro j
    have hcalc := (step36_phys_vort_grad_deriv_and_mag_dir_calculus K hK u hreal x j).2.2 hω
    dsimp only at hcalc
    have hr1 :
        HasDerivAt (fun h : ℝ => Real.sqrt (normSq3R (physVortVecR K u (torusShift x j h))))
          ((∑ i : Fin 3, ω i * G i j) / r) 0 := hcalc.1
    have hnum_term : ∀ i : Fin 3,
        HasDerivAt
          (fun h : ℝ =>
            physVortVecR K u (torusShift x j h) i * physVortGradMatR K u (torusShift x j h) i j)
          (G i j * G i j + ω i * physVortHessDiagR K u x i j) 0 := by
      intro i
      have hderivs := (step37_phys_vort_lap_deriv_and_ibp_palinstrophy K hK u hreal).2.1 x i j 0
      simpa only [torusShift_zero37] using hderivs.1.fun_mul hderivs.2
    have hnum :
        HasDerivAt
          (fun h : ℝ =>
            ∑ i : Fin 3,
              physVortVecR K u (torusShift x j h) i * physVortGradMatR K u (torusShift x j h) i j)
          (∑ i : Fin 3, (G i j * G i j + ω i * physVortHessDiagR K u x i j)) 0 :=
      HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hnum_term i
    have hq := hnum.div hr1 (by rw [torusShift_zero37]; exact hr_ne)
    have hval_num :
        ∑ i : Fin 3, (G i j * G i j + ω i * physVortHessDiagR K u x i j) =
          ∑ i : Fin 3, ω i * physVortHessDiagR K u x i j + ∑ i : Fin 3, G i j ^ 2 := by
      simp only [Fin.sum_univ_three]; ring
    rw [torusShift_zero37, hval_num] at hq
    have hval_q :
        ((∑ i : Fin 3, ω i * physVortHessDiagR K u x i j + ∑ i : Fin 3, G i j ^ 2) * r -
            (∑ i : Fin 3, ω i * G i j) * ((∑ i : Fin 3, ω i * G i j) / r)) / r ^ 2 =
          (∑ i : Fin 3, ω i * physVortHessDiagR K u x i j + ∑ i : Fin 3, G i j ^ 2 -
              ((∑ i : Fin 3, ω i * G i j) / r) ^ 2) / r := by
      field_simp [hr_ne]
    refine ⟨hr1, ?_⟩
    rwa [hval_q] at hq
  have hsum_eq :
      ∑ j : Fin 3,
          (∑ i : Fin 3, ω i * physVortHessDiagR K u x i j + ∑ i : Fin 3, G i j ^ 2 -
              ((∑ i : Fin 3, ω i * G i j) / r) ^ 2) / r =
        vortMagLapPoint ω G L := by
    have hcalc0 := (step36_phys_vort_grad_deriv_and_mag_dir_calculus K hK u hreal x 0).2.2 hω
    dsimp only at hcalc0
    have hmag_dens := hcalc0.2.2.1
    have hpyth := (step36_pointwise_pythagorean_vorticity_gradient_split ω G).2.2.1
    have hdir_dens :
        vortDirGradSqDens ω G =
          ∑ j : Fin 3, (∑ i : Fin 3, G i j ^ 2 - ((∑ i : Fin 3, ω i * G i j) / r) ^ 2) := by
      have hfrob : frobSq3R G = ∑ j : Fin 3, ∑ i : Fin 3, G i j ^ 2 := by
        unfold frobSq3R
        exact Finset.sum_comm
      rw [Finset.sum_sub_distrib, ← hfrob, ← hmag_dens]
      linarith
    have hlap : dot3R ω L = ∑ j : Fin 3, ∑ i : Fin 3, ω i * physVortHessDiagR K u x i j := by
      unfold dot3R
      have hLi : ∀ i : Fin 3, L i = ∑ j : Fin 3, physVortHessDiagR K u x i j := fun i =>
        ((step37_phys_vort_lap_deriv_and_ibp_palinstrophy K hK u hreal).1 x i).2
      simp_rw [hLi, Finset.mul_sum]
      exact Finset.sum_comm
    unfold vortMagLapPoint
    simp only [hω, ↓reduceIte]
    rw [← Finset.sum_div]
    refine congrArg (· / r) ?_
    rw [hlap, hdir_dens, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hlap_split :
      vortMagLapPoint ω G L = dot3R (vortUnitDir3R ω) L + r * vortDirGradSqPoint ω G := by
    unfold vortMagLapPoint vortUnitDir3R vortDirGradSqPoint dot3R
    simp only [hω, ↓reduceIte]
    have hdot :
        ∑ i : Fin 3, (ω i / r) * L i = (∑ i : Fin 3, ω i * L i) / r := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun i _ => by ring
    change (∑ i : Fin 3, ω i * L i + vortDirGradSqDens ω G) / r =
      (∑ i : Fin 3, (ω i / r) * L i) + r * (vortDirGradSqDens ω G / normSq3R ω)
    rw [hdot, ← hr_sq]
    field_simp [hr_ne]
  exact ⟨hpart1, hsum_eq, hlap_split, by linarith⟩

/-- **Theorem 3 — Exact Pointwise Vortex-Stretching Vector Equality `(ω · ∇)u = S ω`**:
at every point `x : Torus3`, the antisymmetric rotation part `A - S` annihilates `ω` componentwise
(`physVortStretchR = S ω`), giving `ω · ((ω·∇)u) = ωᵀ S ω` and `ξ · ((ω·∇)u) = (ξᵀ S ξ) |ω|`. -/
theorem step37_pointwise_vorticity_stretching_strain_eq
    (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (x : Torus3) :
    (∀ i : Fin 3,
      physVortStretchR K u x i =
        ∑ j : Fin 3, physStrainMatR K u x i j * physVortVecR K u x j) ∧
    (dot3R (physVortVecR K u x) (physVortStretchR K u x) =
      quadForm3R (physStrainMatR K u x) (physVortVecR K u x)) ∧
    (∀ _ : normSq3R (physVortVecR K u x) ≠ 0,
      vortLocalStretchRate (physStrainMatR K u x) (physVortVecR K u x) =
        quadForm3R (physStrainMatR K u x) (vortUnitDir3R (physVortVecR K u x)) ∧
      dot3R (vortUnitDir3R (physVortVecR K u x)) (physVortStretchR K u x) =
        vortLocalStretchRate (physStrainMatR K u x) (physVortVecR K u x) *
          Real.sqrt (normSq3R (physVortVecR K u x))) := by
  obtain ⟨hS, hω0, hω1, hω2⟩ := step31_phys_strain_vort_from_grad K u x
  set A : Mat3R := physGradMatR K u x
  set S : Mat3R := physStrainMatR K u x
  set ω : Vec3R := physVortVecR K u x
  have hvec : ∀ i : Fin 3, physVortStretchR K u x i = ∑ j : Fin 3, S i j * ω j := by
    intro i
    unfold physVortStretchR
    simp only [Fin.sum_univ_three]
    rw [hS i 0, hS i 1, hS i 2]
    fin_cases i
    · change A 0 0 * ω 0 + A 0 1 * ω 1 + A 0 2 * ω 2 =
        (1 / 2 : ℝ) * (A 0 0 + A 0 0) * ω 0 + (1 / 2 : ℝ) * (A 0 1 + A 1 0) * ω 1 +
          (1 / 2 : ℝ) * (A 0 2 + A 2 0) * ω 2
      rw [hω1, hω2]
      ring
    · change A 1 0 * ω 0 + A 1 1 * ω 1 + A 1 2 * ω 2 =
        (1 / 2 : ℝ) * (A 1 0 + A 0 1) * ω 0 + (1 / 2 : ℝ) * (A 1 1 + A 1 1) * ω 1 +
          (1 / 2 : ℝ) * (A 1 2 + A 2 1) * ω 2
      rw [hω0, hω2]
      ring
    · change A 2 0 * ω 0 + A 2 1 * ω 1 + A 2 2 * ω 2 =
        (1 / 2 : ℝ) * (A 2 0 + A 0 2) * ω 0 + (1 / 2 : ℝ) * (A 2 1 + A 1 2) * ω 1 +
          (1 / 2 : ℝ) * (A 2 2 + A 2 2) * ω 2
      rw [hω0, hω1]
      ring
  have hdot : dot3R ω (physVortStretchR K u x) = quadForm3R S ω := by
    unfold dot3R quadForm3R
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hvec i, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => by ring
  refine ⟨hvec, hdot, ?_⟩
  intro hω
  set r : ℝ := Real.sqrt (normSq3R ω)
  have hr_pos : 0 < r :=
    Real.sqrt_pos.mpr (lt_of_le_of_ne (step27_normSq3R_nonneg ω) (Ne.symm hω))
  have hr_ne : r ≠ 0 := hr_pos.ne'
  have hr_sq : r ^ 2 = normSq3R ω := Real.sq_sqrt (step27_normSq3R_nonneg ω)
  have hrate : vortLocalStretchRate S ω = quadForm3R S (vortUnitDir3R ω) := by
    unfold vortLocalStretchRate vortUnitDir3R quadForm3R
    simp only [hω, ↓reduceIte]
    change (∑ i : Fin 3, ∑ j : Fin 3, ω i * S i j * ω j) / normSq3R ω =
      ∑ i : Fin 3, ∑ j : Fin 3, (ω i / r) * S i j * (ω j / r)
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← hr_sq]
    field_simp [hr_ne]
  have hdir_dot : dot3R (vortUnitDir3R ω) (physVortStretchR K u x) =
      vortLocalStretchRate S ω * r := by
    unfold vortUnitDir3R vortLocalStretchRate dot3R
    simp only [hω, ↓reduceIte]
    change ∑ i : Fin 3, (ω i / r) * physVortStretchR K u x i = (quadForm3R S ω / normSq3R ω) * r
    have hfac : ∑ i : Fin 3, (ω i / r) * physVortStretchR K u x i =
        (∑ i : Fin 3, ω i * physVortStretchR K u x i) / r := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun i _ => by ring
    have hdot' : ∑ i : Fin 3, ω i * physVortStretchR K u x i = quadForm3R S ω := hdot
    rw [hfac, hdot', ← hr_sq]
    field_simp [hr_ne]
  exact ⟨hrate, hdir_dot⟩

/-- **Theorem 4 — Exact Continuum Vorticity Magnitude Evolution PDE**:
whenever `ω(s, x)` satisfies the exact continuum unforced Helmholtz PDE at `(t, x)` with
`ω(t, x) ≠ 0`, `|ω|(·, x)` satisfies
`∂_t|ω| + (u·∇)|ω| = (ξᵀ S ξ)|ω| + ν Δ|ω| - ν |∇ξ|² |ω|`. -/
theorem step37_continuum_vorticity_magnitude_evolution_pde
    (K : Finset (Fin 3 → ℤ)) (hK : IsSymmetricCutoff K)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : ∀ s : ℝ, IsRealFourierField K (u s))
    (ν t : ℝ) (x : Torus3) (hω : normSq3R (physVortVecR K (u t) x) ≠ 0)
    (hhelm : ∀ i : Fin 3,
      HasDerivAt (fun s : ℝ => physVortVecR K (u s) x i) (physVortHelmholtzRHS ν K (u t) x i) t) :
    let ω : Vec3R := physVortVecR K (u t) x
    let G : Mat3R := physVortGradMatR K (u t) x
    let S : Mat3R := physStrainMatR K (u t) x
    let L : Vec3R := physVortLapR K (u t) x
    let r : ℝ := Real.sqrt (normSq3R ω)
    HasDerivAt (fun s : ℝ => Real.sqrt (normSq3R (physVortVecR K (u s) x)))
      (-(∑ j : Fin 3, physVelR K (u t) x j * ((∑ i : Fin 3, ω i * G i j) / r)) +
        vortLocalStretchRate S ω * r +
        ν * (vortMagLapPoint ω G L - r * vortDirGradSqPoint ω G)) t := by
  dsimp only
  set ω : Vec3R := physVortVecR K (u t) x
  set G : Mat3R := physVortGradMatR K (u t) x
  set S : Mat3R := physStrainMatR K (u t) x
  set L : Vec3R := physVortLapR K (u t) x
  set r : ℝ := Real.sqrt (normSq3R ω)
  have hnorm_deriv :
      HasDerivAt (fun s : ℝ => normSq3R (physVortVecR K (u s) x))
        (2 * dot3R ω (physVortHelmholtzRHS ν K (u t) x)) t := by
    have hterm : ∀ i : Fin 3,
        HasDerivAt
          (fun s : ℝ => physVortVecR K (u s) x i * physVortVecR K (u s) x i)
          (2 * (ω i * physVortHelmholtzRHS ν K (u t) x i)) t := by
      intro i
      have hd := (hhelm i).fun_mul (hhelm i)
      have heq : physVortHelmholtzRHS ν K (u t) x i * ω i + ω i * physVortHelmholtzRHS ν K (u t) x i =
          2 * (ω i * physVortHelmholtzRHS ν K (u t) x i) := by ring
      rwa [heq] at hd
    have hsum := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hterm i
    have hval :
        ∑ i : Fin 3, 2 * (ω i * physVortHelmholtzRHS ν K (u t) x i) =
          2 * dot3R ω (physVortHelmholtzRHS ν K (u t) x) := by
      unfold dot3R
      rw [← Finset.mul_sum]
    rw [hval] at hsum
    simpa only [normSq3R, dot3R] using hsum
  have hs := hnorm_deriv.sqrt hω
  have hr_pos : 0 < r :=
    Real.sqrt_pos.mpr (lt_of_le_of_ne (step27_normSq3R_nonneg ω) (Ne.symm hω))
  have hr_ne : r ≠ 0 := hr_pos.ne'
  have hdot_adv :
      dot3R (vortUnitDir3R ω) (physVortAdvR K (u t) x) =
        ∑ j : Fin 3, physVelR K (u t) x j * ((∑ i : Fin 3, ω i * G i j) / r) := by
    unfold vortUnitDir3R dot3R physVortAdvR
    simp only [hω, ↓reduceIte]
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.sum_div, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    change (ω i / r) * (physVelR K (u t) x j * G i j) =
      physVelR K (u t) x j * (ω i * G i j / r)
    ring
  have hdot_stretch :
      dot3R (vortUnitDir3R ω) (physVortStretchR K (u t) x) = vortLocalStretchRate S ω * r :=
    (step37_pointwise_vorticity_stretching_strain_eq K (u t) x).2.2 hω |>.2
  have hdot_lap : dot3R (vortUnitDir3R ω) L = vortMagLapPoint ω G L - r * vortDirGradSqPoint ω G :=
    (step37_phys_vort_mag_second_deriv_laplacian_identity K hK (u t) (hreal t) x hω).2.2.2
  have hval :
      (2 * dot3R ω (physVortHelmholtzRHS ν K (u t) x)) / (2 * r) =
        -(∑ j : Fin 3, physVelR K (u t) x j * ((∑ i : Fin 3, ω i * G i j) / r)) +
          vortLocalStretchRate S ω * r +
          ν * (vortMagLapPoint ω G L - r * vortDirGradSqPoint ω G) := by
    have hsplit_rhs :
        dot3R ω (physVortHelmholtzRHS ν K (u t) x) / r =
          -dot3R (vortUnitDir3R ω) (physVortAdvR K (u t) x) +
            dot3R (vortUnitDir3R ω) (physVortStretchR K (u t) x) +
            ν * dot3R (vortUnitDir3R ω) L := by
      unfold dot3R physVortHelmholtzRHS vortUnitDir3R
      simp only [hω, ↓reduceIte]
      change (∑ i : Fin 3, ω i * (-physVortAdvR K (u t) x i + physVortStretchR K (u t) x i +
          ν * L i)) / r =
        -(∑ i : Fin 3, (ω i / r) * physVortAdvR K (u t) x i) +
          (∑ i : Fin 3, (ω i / r) * physVortStretchR K (u t) x i) +
          ν * (∑ i : Fin 3, (ω i / r) * L i)
      simp only [Fin.sum_univ_three]
      ring
    have hdiv2 : (2 * dot3R ω (physVortHelmholtzRHS ν K (u t) x)) / (2 * r) =
        dot3R ω (physVortHelmholtzRHS ν K (u t) x) / r := by field_simp [hr_ne]
    rw [hdiv2, hsplit_rhs, hdot_adv, hdot_stretch, hdot_lap]
  rwa [hval] at hs

/-- **Theorem 5 — Exact Continuum Unit-Direction `ξ = ω/|ω|` Evolution PDE & Orthogonality**:
at every point `(t, x)` with `ω(t, x) ≠ 0`, the unit direction `ξ = ω/|ω|` has `|ξ|² = 1`,
first-order orthogonality `ξ · ∂_j ξ = 0`, second-order orthogonality `ξ · Δξ + |∇ξ|² = 0`, and
satisfies the exact unit-direction Navier–Stokes PDE
`∂_t ξ + (u·∇)ξ = (Sξ - (ξᵀ S ξ)ξ) + ν(Δξ + |∇ξ|² ξ + (2/|ω|)(∇|ω| · ∇ξ))`. -/
theorem step37_continuum_vorticity_direction_evolution_pde_and_orthogonality
    (K : Finset (Fin 3 → ℤ)) (hK : IsSymmetricCutoff K)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : ∀ s : ℝ, IsRealFourierField K (u s))
    (ν t : ℝ) (x : Torus3) (hω : normSq3R (physVortVecR K (u t) x) ≠ 0)
    (hhelm : ∀ i : Fin 3,
      HasDerivAt (fun s : ℝ => physVortVecR K (u s) x i) (physVortHelmholtzRHS ν K (u t) x i) t) :
    let ω : Vec3R := physVortVecR K (u t) x
    let G : Mat3R := physVortGradMatR K (u t) x
    let S : Mat3R := physStrainMatR K (u t) x
    let r : ℝ := Real.sqrt (normSq3R ω)
    let ξ : Vec3R := vortUnitDir3R ω
    let r' : Fin 3 → ℝ := fun j => (∑ l : Fin 3, ω l * G l j) / r
    let ξ' : Fin 3 → Fin 3 → ℝ := fun i j => G i j / r - (r' j / r) * ξ i
    let ξ'' : Fin 3 → Fin 3 → ℝ := fun i j =>
      (physVortHessDiagR K (u t) x i j -
          ((∑ l : Fin 3, ω l * physVortHessDiagR K (u t) x l j + ∑ l : Fin 3, G l j ^ 2 -
            r' j ^ 2) / r) * ξ i -
          2 * r' j * ξ' i j) / r
    let Δξ : Vec3R := fun i => ∑ j : Fin 3, ξ'' i j
    normSq3R ξ = 1 ∧
      (∀ j : Fin 3, dot3R ξ (fun i => ξ' i j) = 0) ∧
      (∀ i j : Fin 3,
        HasDerivAt (fun h : ℝ =>
          let ωh := physVortVecR K (u t) (torusShift x j h)
          let Gh := physVortGradMatR K (u t) (torusShift x j h)
          let rh := Real.sqrt (normSq3R ωh)
          Gh i j / rh - ((∑ l : Fin 3, ωh l * Gh l j) / rh ^ 3) * ωh i)
          (ξ'' i j) 0) ∧
      (dot3R ξ Δξ + vortDirGradSqPoint ω G = 0) ∧
      (∀ i : Fin 3,
        HasDerivAt (fun s : ℝ => vortUnitDir3R (physVortVecR K (u s) x) i)
          (-(∑ j : Fin 3, physVelR K (u t) x j * ξ' i j) +
            ((∑ j : Fin 3, S i j * ξ j) - vortLocalStretchRate S ω * ξ i) +
            ν * (Δξ i + vortDirGradSqPoint ω G * ξ i +
              (2 / r) * ∑ j : Fin 3, r' j * ξ' i j)) t) := by
  dsimp only
  set ω : Vec3R := physVortVecR K (u t) x
  set G : Mat3R := physVortGradMatR K (u t) x
  set S : Mat3R := physStrainMatR K (u t) x
  set L : Vec3R := physVortLapR K (u t) x
  set r : ℝ := Real.sqrt (normSq3R ω)
  set ξ : Vec3R := vortUnitDir3R ω
  have hr_pos : 0 < r :=
    Real.sqrt_pos.mpr (lt_of_le_of_ne (step27_normSq3R_nonneg ω) (Ne.symm hω))
  have hr_ne : r ≠ 0 := hr_pos.ne'
  have hr_sq : r ^ 2 = normSq3R ω := Real.sq_sqrt (step27_normSq3R_nonneg ω)
  have hξ_def : ∀ i : Fin 3, ξ i = ω i / r := fun i => by simp [ξ, vortUnitDir3R, hω, r]
  have hnorm_ξ : normSq3R ξ = 1 := by
    unfold normSq3R dot3R
    simp_rw [hξ_def]
    have hfac : ∑ i : Fin 3, (ω i / r) * (ω i / r) = normSq3R ω / r ^ 2 := by
      unfold normSq3R dot3R
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [hfac, hr_sq, div_self hω]
  let r' : Fin 3 → ℝ := fun j => (∑ l : Fin 3, ω l * G l j) / r
  let ξ' : Fin 3 → Fin 3 → ℝ := fun i j => G i j / r - (r' j / r) * ξ i
  let r'' : Fin 3 → ℝ := fun j =>
    (∑ l : Fin 3, ω l * physVortHessDiagR K (u t) x l j + ∑ l : Fin 3, G l j ^ 2 - r' j ^ 2) / r
  let ξ'' : Fin 3 → Fin 3 → ℝ := fun i j =>
    (physVortHessDiagR K (u t) x i j - r'' j * ξ i - 2 * r' j * ξ' i j) / r
  have hξ_orth1 : ∀ j : Fin 3, dot3R ξ (fun i => ξ' i j) = 0 := by
    intro j
    unfold dot3R
    dsimp only [ξ']
    simp_rw [hξ_def]
    change ∑ i : Fin 3, (ω i / r) * (G i j / r - (r' j / r) * (ω i / r)) = 0
    have hcalc :
        ∑ i : Fin 3, (ω i / r) * (G i j / r - (r' j / r) * (ω i / r)) =
          (∑ i : Fin 3, ω i * G i j) / r ^ 2 - (r' j / r) * (normSq3R ω / r ^ 2) := by
      unfold normSq3R dot3R
      simp only [Fin.sum_univ_three]
      ring
    rw [hcalc, hr_sq, div_self hω]
    dsimp only [r']
    field_simp [hr_ne]
    rw [hr_sq]
    ring
  have hξ_second_deriv : ∀ i j : Fin 3,
      HasDerivAt (fun h : ℝ =>
        let ωh := physVortVecR K (u t) (torusShift x j h)
        let Gh := physVortGradMatR K (u t) (torusShift x j h)
        let rh := Real.sqrt (normSq3R ωh)
        Gh i j / rh - ((∑ l : Fin 3, ωh l * Gh l j) / rh ^ 3) * ωh i)
        (ξ'' i j) 0 := by
    intro i j
    have hr1 :
        HasDerivAt (fun h : ℝ => Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h))))
          (r' j) 0 :=
      (step37_phys_vort_mag_second_deriv_laplacian_identity K hK (u t) (hreal t) x hω).1 j |>.1
    have hr2 :
        HasDerivAt (fun h : ℝ =>
          (∑ l : Fin 3, physVortVecR K (u t) (torusShift x j h) l *
              physVortGradMatR K (u t) (torusShift x j h) l j) /
            Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h))))
          (r'' j) 0 :=
      (step37_phys_vort_mag_second_deriv_laplacian_identity K hK (u t) (hreal t) x hω).1 j |>.2
    have hG_deriv :=
      ((step37_phys_vort_lap_deriv_and_ibp_palinstrophy K hK (u t) (hreal t)).2.1 x i j 0).2
    rw [torusShift_zero37] at hG_deriv
    have hξ_deriv :
        HasDerivAt (fun h : ℝ =>
          physVortVecR K (u t) (torusShift x j h) i /
            Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h))))
          (ξ' i j) 0 := by
      have hc := (step36_phys_vort_grad_deriv_and_mag_dir_calculus K hK (u t) (hreal t) x j).2.2 hω
      dsimp only at hc
      have hsub := hc.2.1 i
      have hval : G i j / r - ((∑ l : Fin 3, ω l * G l j) / r ^ 3) * ω i = ξ' i j := by
        dsimp only [ξ', r']
        rw [hξ_def i]
        field_simp [hr_ne]
      rwa [hval] at hsub
    have hterm1 :
        HasDerivAt (fun h : ℝ =>
          physVortGradMatR K (u t) (torusShift x j h) i j /
            Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h))))
          ((physVortHessDiagR K (u t) x i j * r - G i j * r' j) / r ^ 2) 0 := by
      have hq := hG_deriv.div hr1 (by rw [torusShift_zero37]; exact hr_ne)
      rwa [torusShift_zero37] at hq
    have hterm2_mul :
        HasDerivAt (fun h : ℝ =>
          ((∑ l : Fin 3, physVortVecR K (u t) (torusShift x j h) l *
              physVortGradMatR K (u t) (torusShift x j h) l j) /
            Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h)))) *
          (physVortVecR K (u t) (torusShift x j h) i /
            Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h)))))
          (r'' j * (ω i / r) + r' j * ξ' i j) 0 := by
      have hp := hr2.fun_mul hξ_deriv
      simpa only [torusShift_zero37] using hp
    have hterm2_div :
        HasDerivAt (fun h : ℝ =>
          (((∑ l : Fin 3, physVortVecR K (u t) (torusShift x j h) l *
              physVortGradMatR K (u t) (torusShift x j h) l j) /
            Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h)))) *
          (physVortVecR K (u t) (torusShift x j h) i /
            Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h))))) /
            Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h))))
          (((r'' j * (ω i / r) + r' j * ξ' i j) * r - (r' j * (ω i / r)) * r' j) / r ^ 2) 0 := by
      have hq := hterm2_mul.div hr1 (by rw [torusShift_zero37]; exact hr_ne)
      rw [torusShift_zero37] at hq
      exact hq
    have hsub := hterm1.sub hterm2_div
    change HasDerivAt (fun h : ℝ =>
      physVortGradMatR K (u t) (torusShift x j h) i j /
        Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h))) -
      (((∑ l : Fin 3, physVortVecR K (u t) (torusShift x j h) l *
          physVortGradMatR K (u t) (torusShift x j h) l j) /
        Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h)))) *
      (physVortVecR K (u t) (torusShift x j h) i /
        Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h))))) /
        Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h))))
      ((physVortHessDiagR K (u t) x i j * r - G i j * r' j) / r ^ 2 -
        ((r'' j * (ω i / r) + r' j * ξ' i j) * r - (r' j * (ω i / r)) * r' j) / r ^ 2) 0 at hsub
    have hfn_eq :
        (fun h : ℝ =>
          physVortGradMatR K (u t) (torusShift x j h) i j /
            Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h))) -
          (((∑ l : Fin 3, physVortVecR K (u t) (torusShift x j h) l *
              physVortGradMatR K (u t) (torusShift x j h) l j) /
            Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h)))) *
          (physVortVecR K (u t) (torusShift x j h) i /
            Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h))))) /
            Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x j h)))) =
          fun h : ℝ =>
            let ωh := physVortVecR K (u t) (torusShift x j h)
            let Gh := physVortGradMatR K (u t) (torusShift x j h)
            let rh := Real.sqrt (normSq3R ωh)
            Gh i j / rh - ((∑ l : Fin 3, ωh l * Gh l j) / rh ^ 3) * ωh i := by
      ext h
      dsimp only
      ring
    have hval_deriv :
        (physVortHessDiagR K (u t) x i j * r - G i j * r' j) / r ^ 2 -
          ((r'' j * (ω i / r) + r' j * ξ' i j) * r - r' j * (ω i / r) * r' j) / r ^ 2 =
          ξ'' i j := by
      dsimp only [ξ'', ξ']
      rw [hξ_def i]
      field_simp [hr_ne]
      ring
    rw [hfn_eq, hval_deriv] at hsub
    exact hsub
  have hξ_orth2 : dot3R ξ (fun i => ∑ j : Fin 3, ξ'' i j) + vortDirGradSqPoint ω G = 0 := by
    have hΔr : ∑ j : Fin 3, r'' j = vortMagLapPoint ω G L :=
      (step37_phys_vort_mag_second_deriv_laplacian_identity K hK (u t) (hreal t) x hω).2.1
    have hΔr_split : vortMagLapPoint ω G L = dot3R ξ L + r * vortDirGradSqPoint ω G :=
      (step37_phys_vort_mag_second_deriv_laplacian_identity K hK (u t) (hreal t) x hω).2.2.1
    have hLi : ∀ i : Fin 3, L i = ∑ j : Fin 3, physVortHessDiagR K (u t) x i j := fun i =>
      ((step37_phys_vort_lap_deriv_and_ibp_palinstrophy K hK (u t) (hreal t)).1 x i).2
    have h1 : ∀ j : Fin 3,
        ∑ i : Fin 3, ξ i * ξ'' i j =
          (∑ i : Fin 3, ξ i * physVortHessDiagR K (u t) x i j -
            r'' j * normSq3R ξ - 2 * r' j * dot3R ξ (fun i => ξ' i j)) / r := by
      intro j
      dsimp only [ξ'']
      unfold normSq3R dot3R
      have hrhs :
          (∑ i : Fin 3, ξ i * physVortHessDiagR K (u t) x i j - r'' j * ∑ i : Fin 3, ξ i * ξ i -
              2 * r' j * ∑ i : Fin 3, ξ i * ξ' i j) / r =
            ∑ i : Fin 3,
              (ξ i * physVortHessDiagR K (u t) x i j - r'' j * (ξ i * ξ i) -
                2 * r' j * (ξ i * ξ' i j)) / r := by
        simp only [Fin.sum_univ_three]
        ring
      rw [hrhs]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    have hsum_j :
        ∑ j : Fin 3, ∑ i : Fin 3, ξ i * ξ'' i j =
          ∑ j : Fin 3, ((∑ i : Fin 3, ξ i * physVortHessDiagR K (u t) x i j - r'' j) / r) := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [h1 j, hnorm_ξ, hξ_orth1 j]
      ring
    have hdot_Δξ :
        dot3R ξ (fun i => ∑ j : Fin 3, ξ'' i j) =
          (dot3R ξ L - ∑ j : Fin 3, r'' j) / r := by
      unfold dot3R
      simp_rw [hLi, Finset.mul_sum]
      have hcomm :
          ∑ i : Fin 3, ∑ j : Fin 3, ξ i * ξ'' i j =
            ∑ j : Fin 3, ∑ i : Fin 3, ξ i * ξ'' i j := Finset.sum_comm
      have hcomm_L :
          ∑ i : Fin 3, ∑ j : Fin 3, ξ i * physVortHessDiagR K (u t) x i j =
            ∑ j : Fin 3, ∑ i : Fin 3, ξ i * physVortHessDiagR K (u t) x i j := Finset.sum_comm
      rw [hcomm, hcomm_L, hsum_j, ← Finset.sum_div, Finset.sum_sub_distrib]
    rw [hdot_Δξ, hΔr, hΔr_split]
    field_simp [hr_ne]
    ring
  refine ⟨hnorm_ξ, hξ_orth1, hξ_second_deriv, hξ_orth2, ?_⟩
  intro i
  have hr_time :
      HasDerivAt (fun s : ℝ => Real.sqrt (normSq3R (physVortVecR K (u s) x)))
        (-(∑ j : Fin 3, physVelR K (u t) x j * r' j) +
          vortLocalStretchRate S ω * r +
          ν * (vortMagLapPoint ω G L - r * vortDirGradSqPoint ω G)) t :=
    step37_continuum_vorticity_magnitude_evolution_pde K hK u hreal ν t x hω hhelm
  have hω_at_t : physVortVecR K (u t) x i = ω i := rfl
  have hr_at_t : Real.sqrt (normSq3R (physVortVecR K (u t) x)) = r := rfl
  have hq := (hhelm i).div hr_time hr_ne
  have hr_nhd : ∀ᶠ s : ℝ in 𝓝 t, normSq3R (physVortVecR K (u s) x) ≠ 0 := by
    have hωc : ∀ l : Fin 3, ContinuousAt (fun s : ℝ => physVortVecR K (u s) x l) t :=
      fun l => (hhelm l).continuousAt
    have hcont_s : ContinuousAt (fun s : ℝ => normSq3R (physVortVecR K (u s) x)) t := by
      unfold normSq3R dot3R
      simp only [Fin.sum_univ_three]
      exact (((hωc 0).mul (hωc 0)).add ((hωc 1).mul (hωc 1))).add ((hωc 2).mul (hωc 2))
    exact hcont_s.eventually_ne hω
  have hfn_ev :
      (fun s : ℝ => vortUnitDir3R (physVortVecR K (u s) x) i) =ᶠ[𝓝 t]
        fun s : ℝ =>
          physVortVecR K (u s) x i / Real.sqrt (normSq3R (physVortVecR K (u s) x)) := by
    filter_upwards [hr_nhd] with s hs
    simp [vortUnitDir3R, hs]
  have hderiv_raw := hq.congr_of_eventuallyEq hfn_ev
  have hΔr : ∑ j : Fin 3, r'' j = vortMagLapPoint ω G L :=
    (step37_phys_vort_mag_second_deriv_laplacian_identity K hK (u t) (hreal t) x hω).2.1
  have hLi : L i = ∑ j : Fin 3, physVortHessDiagR K (u t) x i j :=
    ((step37_phys_vort_lap_deriv_and_ibp_palinstrophy K hK (u t) (hreal t)).1 x i).2
  have hstretch_i : physVortStretchR K (u t) x i = ∑ j : Fin 3, S i j * ω j :=
    (step37_pointwise_vorticity_stretching_strain_eq K (u t) x).1 i
  have hadv_i : physVortAdvR K (u t) x i = ∑ j : Fin 3, physVelR K (u t) x j * G i j := rfl
  have hLap_xi :
      ∑ j : Fin 3, ξ'' i j + vortDirGradSqPoint ω G * ξ i + (2 / r) * ∑ j : Fin 3, r' j * ξ' i j =
        (L i - (vortMagLapPoint ω G L - r * vortDirGradSqPoint ω G) * ξ i) / r := by
    have hsum_ξ'' :
        ∑ j : Fin 3, ξ'' i j =
          (L i - vortMagLapPoint ω G L * ξ i - 2 * ∑ j : Fin 3, r' j * ξ' i j) / r := by
      dsimp only [ξ'']
      rw [← Finset.sum_div]
      refine congrArg (· / r) ?_
      simp_rw [mul_assoc]
      rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum,
        hLi, hΔr]
    rw [hsum_ξ'']
    field_simp [hr_ne]
    ring
  have hval_final :
      (physVortHelmholtzRHS ν K (u t) x i * r -
          ω i * (-(∑ j : Fin 3, physVelR K (u t) x j * r' j) +
            vortLocalStretchRate S ω * r +
            ν * (vortMagLapPoint ω G L - r * vortDirGradSqPoint ω G))) / r ^ 2 =
        -(∑ j : Fin 3, physVelR K (u t) x j * ξ' i j) +
          ((∑ j : Fin 3, S i j * ξ j) - vortLocalStretchRate S ω * ξ i) +
          ν * ((∑ j : Fin 3, ξ'' i j) + vortDirGradSqPoint ω G * ξ i +
            (2 / r) * ∑ j : Fin 3, r' j * ξ' i j) := by
    rw [hLap_xi]
    unfold physVortHelmholtzRHS
    rw [hadv_i, hstretch_i]
    have hG_i :
        ∑ j : Fin 3, physVelR K (u t) x j * ξ' i j =
          (∑ j : Fin 3, physVelR K (u t) x j * G i j) / r -
            ((∑ j : Fin 3, physVelR K (u t) x j * r' j) / r) * ξ i := by
      dsimp only [ξ']
      simp only [Fin.sum_univ_three]
      ring
    have hS_i :
        ∑ j : Fin 3, S i j * ξ j = (∑ j : Fin 3, S i j * ω j) / r := by
      simp_rw [hξ_def]
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hG_i, hS_i, hξ_def i]
    field_simp [hr_ne]
    ring
  rwa [hω_at_t, hr_at_t, hval_final] at hderiv_raw

/-- **Theorem 6 — Genuine `Torus3` Spatial-Maximum Principle & Peak Viscous Directional Hammer**:
at ANY global spatial maximizer `x_star : Torus3` of `|ω(x)|` with positive peak
`r_star = |ω(x_star)| > 0`:
1. `∇|ω|(x_star) = 0`, advection `(u·∇)|ω|(x_star) = 0`, and `vortMagGradSqDens` vanishes
   (`|∇ω(x_star)|² = |ω(x_star)|² |∇ξ(x_star)|²`);
2. Every directional second derivative is `≤ 0`, so `Δ|ω|(x_star) ≤ 0`;
3. `ξ(x_star) · Δω(x_star) ≤ -|ω(x_star)| |∇ξ(x_star)|²` (strictly negative whenever `|∇ξ| > 0`);
4. Under the continuum Helmholtz PDE at `(t, x_star)`,
   `d/dt |ω|(t, x_star) ≤ (ξᵀ S ξ - ν |∇ξ|²) |ω|(t, x_star)`. -/
theorem step37_torus3_spatial_max_principle_and_peak_directional_hammer
    (K : Finset (Fin 3 → ℤ)) (hK : IsSymmetricCutoff K)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : ∀ s : ℝ, IsRealFourierField K (u s))
    (ν t : ℝ) (hν : 0 ≤ ν) (x_star : Torus3)
    (hmax : ∀ x : Torus3,
      Real.sqrt (normSq3R (physVortVecR K (u t) x)) ≤
        Real.sqrt (normSq3R (physVortVecR K (u t) x_star)))
    (hω_star : normSq3R (physVortVecR K (u t) x_star) ≠ 0) :
    let ω_star : Vec3R := physVortVecR K (u t) x_star
    let G_star : Mat3R := physVortGradMatR K (u t) x_star
    let S_star : Mat3R := physStrainMatR K (u t) x_star
    let L_star : Vec3R := physVortLapR K (u t) x_star
    let r_star : ℝ := Real.sqrt (normSq3R ω_star)
    (∀ j : Fin 3, (∑ i : Fin 3, ω_star i * G_star i j) / r_star = 0) ∧
      (∑ j : Fin 3, physVelR K (u t) x_star j * ((∑ i : Fin 3, ω_star i * G_star i j) / r_star) =
        0) ∧
      (vortMagGradSqDens ω_star G_star = 0 ∧
        vortDirGradSqDens ω_star G_star = frobSq3R G_star) ∧
      (∀ j : Fin 3,
        (∑ i : Fin 3, ω_star i * physVortHessDiagR K (u t) x_star i j +
          ∑ i : Fin 3, G_star i j ^ 2) / r_star ≤ 0) ∧
      (vortMagLapPoint ω_star G_star L_star ≤ 0) ∧
      (dot3R (vortUnitDir3R ω_star) L_star ≤ -r_star * vortDirGradSqPoint ω_star G_star) ∧
      ((∀ i : Fin 3,
        HasDerivAt (fun s : ℝ => physVortVecR K (u s) x_star i)
          (physVortHelmholtzRHS ν K (u t) x_star i) t) →
        ∃ M' : ℝ,
          HasDerivAt (fun s : ℝ => Real.sqrt (normSq3R (physVortVecR K (u s) x_star))) M' t ∧
          M' ≤ (vortLocalStretchRate S_star ω_star - ν * vortDirGradSqPoint ω_star G_star) *
            r_star) := by
  dsimp only
  set ω_star : Vec3R := physVortVecR K (u t) x_star
  set G_star : Mat3R := physVortGradMatR K (u t) x_star
  set S_star : Mat3R := physStrainMatR K (u t) x_star
  set L_star : Vec3R := physVortLapR K (u t) x_star
  set r_star : ℝ := Real.sqrt (normSq3R ω_star)
  have hdir_max : ∀ j : Fin 3,
      (∑ i : Fin 3, ω_star i * G_star i j) / r_star = 0 ∧
      (∑ i : Fin 3, ω_star i * physVortHessDiagR K (u t) x_star i j +
        ∑ i : Fin 3, G_star i j ^ 2 -
          ((∑ i : Fin 3, ω_star i * G_star i j) / r_star) ^ 2) / r_star ≤ 0 := by
    intro j
    let f : ℝ → ℝ := fun h => Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x_star j h)))
    let f' : ℝ → ℝ := fun h =>
      (∑ i : Fin 3, physVortVecR K (u t) (torusShift x_star j h) i *
          physVortGradMatR K (u t) (torusShift x_star j h) i j) / f h
    have hcont_r : Continuous (fun h : ℝ => normSq3R (physVortVecR K (u t) (torusShift x_star j h))) := by
      unfold normSq3R dot3R
      refine continuous_finsetSum37 Finset.univ _ fun i _ => ?_
      have hc : Continuous (fun h : ℝ => physVortVecR K (u t) (torusShift x_star j h) i) := by
        change Continuous (fun h : ℝ =>
          (∑ k ∈ K, fourierVort3 k (u t k) i * fourierChar3 k (torusShift x_star j h)).re)
        refine Complex.continuous_re.comp ?_
        refine continuous_finsetSum37 K _ fun k _ => continuous_const.mul ?_
        refine (step27_fourierChar3_continuous k).comp ?_
        unfold torusShift
        refine continuous_pi fun l => ?_
        by_cases hlj : l = j
        · subst hlj
          simp only [Function.update_self]
          have hmk : Continuous (fun a : ℝ => (a : AddCircle (1 : ℝ))) :=
            QuotientAddGroup.continuous_mk (G := ℝ) (N := AddSubgroup.zmultiples (1 : ℝ))
          exact continuous_const.add hmk
        · simpa [Function.update_of_ne hlj] using continuous_const
      exact hc.mul hc
    have hne0_nhd :
        ∀ᶠ h : ℝ in 𝓝 0, normSq3R (physVortVecR K (u t) (torusShift x_star j h)) ≠ 0 := by
      have h0 : normSq3R (physVortVecR K (u t) (torusShift x_star j 0)) ≠ 0 := by
        rw [torusShift_zero37]; exact hω_star
      exact hcont_r.continuousAt.eventually_ne h0
    have hf_nhd : ∀ᶠ h : ℝ in 𝓝 (0 : ℝ), HasDerivAt f (f' h) h := by
      filter_upwards [hne0_nhd] with h hh
      have hshift_sub : HasDerivAt (fun δ : ℝ => δ - h) 1 h := by
        simpa only [id_eq] using (hasDerivAt_id h).sub_const h
      have h0 :
          HasDerivAt
            (fun δ : ℝ => Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift (torusShift x_star j h) j δ))))
            ((∑ i : Fin 3, physVortVecR K (u t) (torusShift x_star j h) i *
                physVortGradMatR K (u t) (torusShift x_star j h) i j) /
              Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift x_star j h))))
            (h - h) := by
        simpa only [sub_self] using
          ((step37_phys_vort_mag_second_deriv_laplacian_identity K hK (u t) (hreal t)
            (torusShift x_star j h) hh).1 j |>.1)
      have hc := h0.comp (h := fun δ : ℝ => δ - h) h hshift_sub
      have hfn :
          ((fun δ : ℝ =>
              Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift (torusShift x_star j h) j δ)))) ∘
            fun δ : ℝ => δ - h) =
            f := by
        ext δ
        dsimp only [f]
        change Real.sqrt (normSq3R (physVortVecR K (u t) (torusShift (torusShift x_star j h) j (δ - h)))) = _
        rw [← torusShift_add37 x_star j h (δ - h)]
        have hh_eq : h + (δ - h) = δ := by ring
        rw [hh_eq]
      simpa only [hfn, mul_one] using hc
    have hcalc0 := (step37_phys_vort_mag_second_deriv_laplacian_identity K hK (u t) (hreal t)
      x_star hω_star).1 j
    have hf'0 : f' 0 = (∑ i : Fin 3, ω_star i * G_star i j) / r_star := by
      dsimp only [f', f]
      rw [torusShift_zero37]
    have hmax_f : ∀ᶠ h : ℝ in 𝓝 (0 : ℝ), f h ≤ f 0 :=
      Filter.Eventually.of_forall fun h => by
        dsimp only [f]
        rw [torusShift_zero37]
        exact hmax (torusShift x_star j h)
    exact first_second_deriv_at_localMax37 hmax_f hcalc0.1 hf_nhd hf'0 hcalc0.2
  have hgrad0 : ∀ j : Fin 3, (∑ i : Fin 3, ω_star i * G_star i j) / r_star = 0 :=
    fun j => (hdir_max j).1
  have hadv0 :
      ∑ j : Fin 3, physVelR K (u t) x_star j * ((∑ i : Fin 3, ω_star i * G_star i j) / r_star) =
        0 :=
    Finset.sum_eq_zero fun j _ => by rw [hgrad0 j, mul_zero]
  have hmag0 : vortMagGradSqDens ω_star G_star = 0 := by
    have hm := ((step36_phys_vort_grad_deriv_and_mag_dir_calculus K hK (u t) (hreal t)
      x_star 0).2.2 hω_star).2.2.1
    rw [hm]
    exact Finset.sum_eq_zero fun j _ => by rw [hgrad0 j]; ring
  have hdir_frob : vortDirGradSqDens ω_star G_star = frobSq3R G_star := by
    have hsplit := (step36_pointwise_pythagorean_vorticity_gradient_split ω_star G_star).2.2.1
    linarith
  have hd2_le : ∀ j : Fin 3,
      (∑ i : Fin 3, ω_star i * physVortHessDiagR K (u t) x_star i j +
        ∑ i : Fin 3, G_star i j ^ 2) / r_star ≤ 0 := by
    intro j
    have h := (hdir_max j).2
    rwa [hgrad0 j, zero_pow two_ne_zero, sub_zero] at h
  have hlap_le : vortMagLapPoint ω_star G_star L_star ≤ 0 := by
    have hsum := (step37_phys_vort_mag_second_deriv_laplacian_identity K hK (u t) (hreal t)
      x_star hω_star).2.1
    dsimp only at hsum
    rw [← hsum]
    exact Finset.sum_nonpos fun j _ => (hdir_max j).2
  have hhammer : dot3R (vortUnitDir3R ω_star) L_star ≤ -r_star * vortDirGradSqPoint ω_star G_star := by
    have hid := (step37_phys_vort_mag_second_deriv_laplacian_identity K hK (u t) (hreal t)
      x_star hω_star).2.2.2
    linarith
  refine ⟨hgrad0, hadv0, ⟨hmag0, hdir_frob⟩, hd2_le, hlap_le, hhammer, ?_⟩
  intro hhelm
  let M' : ℝ :=
    -(∑ j : Fin 3, physVelR K (u t) x_star j * ((∑ i : Fin 3, ω_star i * G_star i j) / r_star)) +
      vortLocalStretchRate S_star ω_star * r_star +
      ν * (vortMagLapPoint ω_star G_star L_star - r_star * vortDirGradSqPoint ω_star G_star)
  refine ⟨M', step37_continuum_vorticity_magnitude_evolution_pde K hK u hreal ν t x_star
    hω_star hhelm, ?_⟩
  dsimp only [M']
  rw [hadv0, neg_zero, zero_add]
  have hν_lap : ν * vortMagLapPoint ω_star G_star L_star ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos hν hlap_le
  linarith

/-- **Theorem 7 — Global `L²` Pythagorean Enstrophy-Palinstrophy Recovery from Pointwise PDE**:
for any symmetric, real, divergence-free field `u`, integrating `ω · physVortHelmholtzRHS` kills
advection identically (`∫ ω · (u·∇)ω = 0`) and recovers the exact global budget
`∫_{T³} ω · RHS dx = ∫_{T³} ωᵀ S ω dx - ν (P_mag + P_dir)`;
and for any `IsGalerkinNSSolution`, `Ω'(t) = -2ν(P_mag(t) + P_dir(t)) + 2 ∫ ωᵀ S ω dx`. -/
theorem step37_exact_vorticity_L2_pythagorean_budget_from_pointwise_pde
    (K : Finset (Fin 3 → ℤ)) (hK : IsSymmetricCutoff K)
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hreal : IsRealFourierField K u) (hdiv : IsDivFreeOn K u)
    (ν : ℝ) :
    (∫ x : Torus3, dot3R (physVortVecR K u x) (physVortAdvR K u x) ∂torus3Haar = 0) ∧
    (∫ x : Torus3, dot3R (physVortVecR K u x) (physVortHelmholtzRHS ν K u x) ∂torus3Haar =
      ∫ x : Torus3, quadForm3R (physStrainMatR K u x) (physVortVecR K u x) ∂torus3Haar -
        ν * (physPalinstrophyMag K u + physPalinstrophyDir K u)) ∧
    (∀ u_sol : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ, IsGalerkinNSSolution K ν u_sol →
      ∀ t : ℝ,
        HasDerivAt (galerkinEnstrophy K u_sol)
          (-2 * ν * (physPalinstrophyMag K (u_sol t) + physPalinstrophyDir K (u_sol t)) +
            2 * ∫ x : Torus3, quadForm3R (physStrainMatR K (u_sol t) x)
              (physVortVecR K (u_sol t) x) ∂torus3Haar) t) := by
  have hadv0 := integral_vort_dot_adv_zero37 K hK u hreal hdiv
  have hstretch_eq :
      (fun x : Torus3 => dot3R (physVortVecR K u x) (physVortStretchR K u x)) =
        fun x : Torus3 => quadForm3R (physStrainMatR K u x) (physVortVecR K u x) :=
    funext fun x => (step37_pointwise_vorticity_stretching_strain_eq K u x).2.1
  have hibp := (step37_phys_vort_lap_deriv_and_ibp_palinstrophy K hK u hreal).2.2 hdiv |>.2
  have hint_adv :
      MeasureTheory.Integrable
        (fun x : Torus3 => dot3R (physVortVecR K u x) (physVortAdvR K u x)) torus3Haar := by
    unfold dot3R physVortAdvR
    exact (continuous_finsetSum37 Finset.univ _ fun i _ =>
      (continuous_physVortVecR37 K u i).mul (continuous_finsetSum37 Finset.univ _ fun j _ =>
        (continuous_physVelR37 K u j).mul (continuous_physVortGradMatR37 K u i j))).integrable_of_hasCompactSupport
      (HasCompactSupport.of_compactSpace _)
  have hint_stretch :
      MeasureTheory.Integrable
        (fun x : Torus3 => dot3R (physVortVecR K u x) (physVortStretchR K u x)) torus3Haar := by
    rw [hstretch_eq]
    exact (continuous_quadForm_strain_vort37 K u).integrable_of_hasCompactSupport
      (HasCompactSupport.of_compactSpace _)
  have hint_lap :
      MeasureTheory.Integrable
        (fun x : Torus3 => dot3R (physVortVecR K u x) (physVortLapR K u x)) torus3Haar := by
    unfold dot3R
    exact (continuous_finsetSum37 Finset.univ _ fun i _ =>
      (continuous_physVortVecR37 K u i).mul (continuous_physVortLapR37 K u i)).integrable_of_hasCompactSupport
      (HasCompactSupport.of_compactSpace _)
  have hsplit_pt :
      (fun x : Torus3 => dot3R (physVortVecR K u x) (physVortHelmholtzRHS ν K u x)) =
        fun x : Torus3 =>
          (-dot3R (physVortVecR K u x) (physVortAdvR K u x) +
            dot3R (physVortVecR K u x) (physVortStretchR K u x)) +
            ν * dot3R (physVortVecR K u x) (physVortLapR K u x) := by
    ext x
    unfold dot3R physVortHelmholtzRHS
    simp only [Fin.sum_univ_three]
    ring
  have hbudget :
      ∫ x : Torus3, dot3R (physVortVecR K u x) (physVortHelmholtzRHS ν K u x) ∂torus3Haar =
        ∫ x : Torus3, quadForm3R (physStrainMatR K u x) (physVortVecR K u x) ∂torus3Haar -
          ν * (physPalinstrophyMag K u + physPalinstrophyDir K u) := by
    have hint_neg_adv :
        MeasureTheory.Integrable
          (fun x : Torus3 => -dot3R (physVortVecR K u x) (physVortAdvR K u x)) torus3Haar :=
      hint_adv.neg
    have hint_neg_stretch :
        MeasureTheory.Integrable
          (fun x : Torus3 =>
            -dot3R (physVortVecR K u x) (physVortAdvR K u x) +
              dot3R (physVortVecR K u x) (physVortStretchR K u x)) torus3Haar :=
      hint_neg_adv.add hint_stretch
    have hint_nu_lap :
        MeasureTheory.Integrable
          (fun x : Torus3 => ν * dot3R (physVortVecR K u x) (physVortLapR K u x)) torus3Haar :=
      hint_lap.const_mul ν
    have hneg :
        ∫ x : Torus3, -dot3R (physVortVecR K u x) (physVortAdvR K u x) ∂torus3Haar = 0 := by
      rw [MeasureTheory.integral_neg, hadv0, neg_zero]
    have hint1 :
        ∫ x : Torus3,
            (-dot3R (physVortVecR K u x) (physVortAdvR K u x) +
              dot3R (physVortVecR K u x) (physVortStretchR K u x)) ∂torus3Haar =
          ∫ x : Torus3, quadForm3R (physStrainMatR K u x) (physVortVecR K u x) ∂torus3Haar := by
      rw [MeasureTheory.integral_add hint_neg_adv hint_stretch, hneg, zero_add, hstretch_eq]
    rw [hsplit_pt, MeasureTheory.integral_add hint_neg_stretch hint_nu_lap, hint1,
      MeasureTheory.integral_const_mul, hibp]
    ring
  refine ⟨hadv0, hbudget, ?_⟩
  intro u_sol hsol t
  have hode := (step32_galerkin_enstrophy_exact_phys_betchov_ode K ν u_sol hsol t).1
  have hP := (step36_phys_palinstrophy_eq_galerkin_and_pythagorean_split K hsol.symK (u_sol t)
    (hsol.realField t) (hsol.divFree t)).2.2.2
  rw [← hP]
  exact hode

/-- **Theorem 8 — Uniform-in-`K` Beale–Kato–Majda `L¹_t L^∞_x` Strain/Vorticity Global Regularity**:
for any `IsGalerkinNSSolution K ν u` with `ν ≥ 0`, `T ≥ 0`, and any continuous `L¹_t` strain/vorticity
envelope `B t ≥ 0` bounding `ωᵀ S ω ≤ B t |ω|²` pointwise on `Torus3`, we obtain the exact
`K`-independent global bound `Ω(T) + 2ν ∫_0^T P(t) dt ≤ Ω(0) exp(2 ∫_0^T B(s) ds)`. -/
theorem step37_beale_kato_majda_strain_and_vorticity_L1_Linf_global_regularity
    (K : Finset (Fin 3 → ℤ)) (ν T : ℝ) (hν : 0 ≤ ν) (hT : 0 ≤ T)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    (B : ℝ → ℝ) (hB_cont : Continuous B) (hB_nn : ∀ t ∈ Set.Icc 0 T, 0 ≤ B t)
    (hbkm : ∀ t ∈ Set.Icc 0 T, ∀ x : Torus3,
      quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ≤
        B t * normSq3R (physVortVecR K (u t) x)) :
    let I_T : ℝ := ∫ s in (0 : ℝ)..T, 2 * B s
    galerkinEnstrophy K u T ≤ galerkinEnstrophy K u 0 * Real.exp I_T ∧
      galerkinEnstrophy K u T + 2 * ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t ≤
        galerkinEnstrophy K u 0 * Real.exp I_T := by
  dsimp only
  let Ω : ℝ → ℝ := galerkinEnstrophy K u
  let P : ℝ → ℝ := galerkinPalinstrophy K u
  let Ω' : ℝ → ℝ := fun t =>
    -2 * ν * P t +
      2 * ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar
  let g : ℝ → ℝ := fun s => 2 * B s
  let I : ℝ → ℝ := fun t => ∫ s in (0 : ℝ)..t, g s
  let H : ℝ → ℝ := fun t => Ω 0 * Real.exp (I t)
  let H' : ℝ → ℝ := fun t => H t * g t
  have hP_nn : ∀ t : ℝ, 0 ≤ P t := fun t => by
    unfold P galerkinPalinstrophy
    exact Finset.sum_nonneg fun _ _ =>
      mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hg_cont : Continuous g := continuous_const.mul hB_cont
  have hg_nn : ∀ t ∈ Set.Icc 0 T, 0 ≤ g t := fun t ht => mul_nonneg (by norm_num) (hB_nn t ht)
  have hΩ_deriv : ∀ t : ℝ, HasDerivAt Ω (Ω' t) t := fun t =>
    (step32_galerkin_enstrophy_exact_phys_betchov_ode K ν u hsol t).1
  have hI_deriv : ∀ t : ℝ, HasDerivAt I (g t) t := fun t =>
    intervalIntegral.integral_hasDerivAt_right
      (hg_cont.intervalIntegrable 0 t)
      (hg_cont.stronglyMeasurableAtFilter MeasureTheory.volume (𝓝 t))
      hg_cont.continuousAt
  have hI0 : I 0 = 0 := intervalIntegral.integral_same
  have hH_deriv : ∀ t : ℝ, HasDerivAt H (H' t) t := fun t => by
    have hc := ((Real.hasDerivAt_exp (I t)).comp t (hI_deriv t)).const_mul (Ω 0)
    simpa [H, H', mul_assoc] using hc
  have h_stretch_le : ∀ t ∈ Set.Icc 0 T,
      2 * ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar ≤
        g t * Ω t := by
    intro t ht
    have hint_lhs :
        MeasureTheory.Integrable
          (fun x : Torus3 => quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x))
          torus3Haar :=
      (continuous_quadForm_strain_vort37 K (u t)).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
    have hint_rhs :
        MeasureTheory.Integrable
          (fun x : Torus3 => B t * normSq3R (physVortVecR K (u t) x)) torus3Haar :=
      (continuous_const.mul (continuous_normSq_physVort37 K (u t))).integrable_of_hasCompactSupport
        (HasCompactSupport.of_compactSpace _)
    have hmono := MeasureTheory.integral_mono hint_lhs hint_rhs (hbkm t ht)
    have hparse_ω :
        ∫ x : Torus3, normSq3R (physVortVecR K (u t) x) ∂torus3Haar = Ω t := by
      have him_vort : ∀ i : Fin 3, ∀ x : Torus3,
          (trigPoly K (fun k => fourierVort3 k (u t k) i) x).im = 0 := fun i x =>
        trigPoly_im_zero_of_hermitian37 K hsol.symK (fun k => fourierVort3 k (u t k) i)
          (fun k hk => fourierVort3_hermitian37 K (u t) (hsol.realField t) hk i) x
      have hint_i : ∀ i ∈ (Finset.univ : Finset (Fin 3)),
          MeasureTheory.Integrable (fun x : Torus3 => physVortVecR K (u t) x i ^ 2) torus3Haar :=
        fun i _ => ((continuous_physVortVecR37 K (u t) i).pow 2).integrable_of_hasCompactSupport
          (HasCompactSupport.of_compactSpace _)
      have hsq :
          (fun x : Torus3 => normSq3R (physVortVecR K (u t) x)) =
            fun x : Torus3 => ∑ i : Fin 3, physVortVecR K (u t) x i ^ 2 := by
        ext x; unfold normSq3R dot3R
        refine Finset.sum_congr rfl fun i _ => (sq _).symm
      rw [hsq, MeasureTheory.integral_finsetSum Finset.univ hint_i]
      have hcomp : ∀ i : Fin 3,
          ∫ x : Torus3, physVortVecR K (u t) x i ^ 2 ∂torus3Haar =
            ∑ k ∈ K, ‖fourierVort3 k (u t k) i‖ ^ 2 := by
        intro i
        have hpt : (fun x : Torus3 => physVortVecR K (u t) x i ^ 2) =
            fun x : Torus3 => ‖∑ k ∈ K, fourierVort3 k (u t k) i * fourierChar3 k x‖ ^ 2 := by
          ext x
          have h := Complex.sq_norm (trigPoly K (fun k => fourierVort3 k (u t k) i) x)
          rw [Complex.normSq_apply, him_vort i x] at h
          change physVortVecR K (u t) x i ^ 2 = ‖trigPoly K (fun k => fourierVort3 k (u t k) i) x‖ ^ 2
          have hre : (trigPoly K (fun k => fourierVort3 k (u t k) i) x).re =
              physVortVecR K (u t) x i := rfl
          rw [h, hre]
          ring
        rw [hpt, step27_parseval_finite_trig_poly]
      simp_rw [hcomp]
      rw [Finset.sum_comm]
      rfl
    rw [MeasureTheory.integral_const_mul, hparse_ω] at hmono
    have h2 := mul_le_mul_of_nonneg_left hmono (by norm_num : (0 : ℝ) ≤ 2)
    have hrhs : 2 * (B t * Ω t) = g t * Ω t := by dsimp only [g]; ring
    linarith
  have hpoint : ∀ t ∈ Set.Icc 0 T, Ω' t + 2 * ν * P t ≤ g t * Ω t := fun t ht => by
    have := h_stretch_le t ht
    dsimp only [Ω']
    linarith
  have hcoeff : ∀ t : ℝ, HasDerivAt (fun s => Real.exp (-I s) * Ω s)
      (Real.exp (-I t) * (Ω' t - g t * Ω t)) t := by
    intro t
    have he := (Real.hasDerivAt_exp (-I t)).comp t (hI_deriv t).neg
    have hp := he.fun_mul (hΩ_deriv t)
    dsimp only [Function.comp_def, Pi.neg_apply] at hp
    have hval : (Real.exp (-I t) * -g t) * Ω t + Real.exp (-I t) * Ω' t =
        Real.exp (-I t) * (Ω' t - g t * Ω t) := by ring
    rwa [hval] at hp
  have hsol_cont : ∀ k ∈ K, ∀ r : Fin 3, Continuous (fun t => u t k r) := fun k hk r =>
    continuous_iff_continuousAt.mpr fun t => (hsol.ode t k hk r).continuousAt
  have hΩ_cont : Continuous Ω :=
    continuous_iff_continuousAt.mpr fun t => (hΩ_deriv t).continuousAt
  have hP_cont : Continuous P := by
    unfold P galerkinPalinstrophy
    exact continuous_finsetSum37 K _ fun k hk =>
      continuous_const.mul (continuous_finsetSum37 Finset.univ _ fun r _ =>
        (hsol_cont k hk r).norm.pow 2)
  have hΩ'_cont : Continuous Ω' := by
    have hstretch_cont :
        Continuous (fun t =>
          ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ∂torus3Haar) := by
      have hgal :
          (fun t => ∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x)
              (physVortVecR K (u t) x) ∂torus3Haar) = galerkinEnstrophyStretching K u := by
        ext t
        exact (step32_galerkin_stretching_eq_phys_vortex_stretching_and_betchov K hsol.symK u t
          (hsol.realField t) (hsol.divFree t)).1.symm
      rw [hgal]
      unfold galerkinEnstrophyStretching
      refine Continuous.neg (continuous_finsetSum37 K _ fun k hk => continuous_const.mul
        (continuous_finsetSum37 Finset.univ _ fun r _ => Complex.continuous_re.comp ?_))
      have hstar : Continuous (fun t => star (u t k r)) := continuous_star.comp (hsol_cont k hk r)
      have hadv : Continuous (fun t => galerkinAdvection K (u t) (u t) k r) := by
        unfold galerkinAdvection
        refine continuous_const.mul (continuous_finsetSum37 K _ fun p hp =>
          continuous_finsetSum37 K _ fun q hq => ?_)
        by_cases hpq : p + q = k
        · simp only [hpq, ↓reduceIte]
          exact (continuous_finsetSum37 Finset.univ _ fun j _ =>
            (hsol_cont p hp j).mul continuous_const).mul (hsol_cont q hq r)
        · simp only [hpq, ↓reduceIte]; exact continuous_const
      have hleray : Continuous (fun t => lerayProjMode k (galerkinAdvection K (u t) (u t) k) r) := by
        unfold lerayProjMode
        by_cases hk0 : k = 0
        · simp only [hk0, ↓reduceIte]; simpa [hk0] using hadv
        · simp only [hk0, ↓reduceIte]
          exact continuous_finsetSum37 Finset.univ _ fun j _ =>
            continuous_const.mul (by
              unfold galerkinAdvection
              refine continuous_const.mul (continuous_finsetSum37 K _ fun p hp =>
                continuous_finsetSum37 K _ fun q hq => ?_)
              by_cases hpq : p + q = k
              · simp only [hpq, ↓reduceIte]
                exact (continuous_finsetSum37 Finset.univ _ fun l _ =>
                  (hsol_cont p hp l).mul continuous_const).mul (hsol_cont q hq j)
              · simp only [hpq, ↓reduceIte]; exact continuous_const)
      exact hstar.mul hleray
    exact ((continuous_const.mul hP_cont).add (continuous_const.mul hstretch_cont))
  have hI_cont : Continuous I := continuous_iff_continuousAt.mpr fun t => (hI_deriv t).continuousAt
  have hint_exp : IntervalIntegrable
      (fun t => Real.exp (-I t) * (Ω' t - g t * Ω t)) MeasureTheory.volume 0 T :=
    ((Real.continuous_exp.comp hI_cont.neg).mul
      (hΩ'_cont.sub (hg_cont.mul hΩ_cont))).intervalIntegrable 0 T
  have hint_zero : IntervalIntegrable (fun _ : ℝ => (0 : ℝ)) MeasureTheory.volume 0 T :=
    continuous_const.intervalIntegrable 0 T
  have hnonpos_on : ∀ t ∈ Set.Icc 0 T,
      Real.exp (-I t) * (Ω' t - g t * Ω t) ≤ 0 := fun t ht => by
    have hp := hpoint t ht
    have hP2 : 0 ≤ 2 * ν * P t := mul_nonneg (mul_nonneg (by norm_num) hν) (hP_nn t)
    exact mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos _).le (by linarith)
  have hmono_exp := intervalIntegral.integral_mono_on hT hint_exp hint_zero fun t ht =>
    hnonpos_on t (by simpa [Set.uIcc_of_le hT] using ht)
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hcoeff t) hint_exp,
    intervalIntegral.integral_zero] at hmono_exp
  have hT_bound : Ω T ≤ Ω 0 * Real.exp (I T) := by
    have h0 : Real.exp (-I 0) * Ω 0 = Ω 0 := by simp [hI0]
    rw [h0] at hmono_exp
    have hle : Real.exp (-I T) * Ω T ≤ Ω 0 := by linarith
    have hmul := mul_le_mul_of_nonneg_left hle (Real.exp_pos (I T)).le
    have hid : Real.exp (I T) * (Real.exp (-I T) * Ω T) = Ω T := by
      rw [← mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, one_mul]
    rwa [hid, mul_comm (Real.exp (I T)) (Ω 0)] at hmul
  have hint_Ω' : IntervalIntegrable Ω' MeasureTheory.volume 0 T :=
    hΩ'_cont.intervalIntegrable 0 T
  have hint_2νP : IntervalIntegrable (fun t => 2 * ν * P t) MeasureTheory.volume 0 T :=
    (continuous_const.mul hP_cont).intervalIntegrable 0 T
  have hint_sum : IntervalIntegrable (fun t => Ω' t + 2 * ν * P t) MeasureTheory.volume 0 T :=
    hint_Ω'.add hint_2νP
  have hH'_cont : Continuous H' :=
    (continuous_const.mul (Real.continuous_exp.comp hI_cont)).mul hg_cont
  have hint_H' : IntervalIntegrable H' MeasureTheory.volume 0 T :=
    hH'_cont.intervalIntegrable 0 T
  have hΩ_le_H : ∀ t ∈ Set.Icc 0 T, Ω t ≤ H t := by
    intro t ht
    have ht_nn : 0 ≤ t := ht.1
    have hint_sub : IntervalIntegrable
        (fun s => Real.exp (-I s) * (Ω' s - g s * Ω s)) MeasureTheory.volume 0 t :=
      ((Real.continuous_exp.comp hI_cont.neg).mul
        (hΩ'_cont.sub (hg_cont.mul hΩ_cont))).intervalIntegrable 0 t
    have hint_z : IntervalIntegrable (fun _ : ℝ => (0 : ℝ)) MeasureTheory.volume 0 t :=
      continuous_const.intervalIntegrable 0 t
    have hmono_t := intervalIntegral.integral_mono_on ht_nn hint_sub hint_z fun s hs =>
      hnonpos_on s ⟨hs.1, le_trans hs.2 ht.2⟩
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun s _ => hcoeff s) hint_sub,
      intervalIntegral.integral_zero] at hmono_t
    have h0 : Real.exp (-I 0) * Ω 0 = Ω 0 := by simp [hI0]
    rw [h0] at hmono_t
    have hle : Real.exp (-I t) * Ω t ≤ Ω 0 := by linarith
    have hmul := mul_le_mul_of_nonneg_left hle (Real.exp_pos (I t)).le
    have hid : Real.exp (I t) * (Real.exp (-I t) * Ω t) = Ω t := by
      rw [← mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, one_mul]
    rw [hid, mul_comm (Real.exp (I t)) (Ω 0)] at hmul
    exact hmul
  have hpoint_H : ∀ t ∈ Set.Icc 0 T, Ω' t + 2 * ν * P t ≤ H' t := by
    intro t ht
    have hle : g t * Ω t ≤ H' t := by
      change g t * Ω t ≤ H t * g t
      rw [mul_comm (H t) (g t)]
      exact mul_le_mul_of_nonneg_left (hΩ_le_H t ht) (hg_nn t ht)
    exact le_trans (hpoint t ht) hle
  have hmono_H := intervalIntegral.integral_mono_on hT hint_sum hint_H' hpoint_H
  have hftc_Ω : ∫ t in (0 : ℝ)..T, Ω' t = Ω T - Ω 0 :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hΩ_deriv t) hint_Ω'
  have hftc_H : ∫ t in (0 : ℝ)..T, H' t = H T - H 0 :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hH_deriv t) hint_H'
  have hadd_int :
      ∫ t in (0 : ℝ)..T, (Ω' t + 2 * ν * P t) =
        (∫ t in (0 : ℝ)..T, Ω' t) + ∫ t in (0 : ℝ)..T, (fun s => 2 * ν * P s) t :=
    intervalIntegral.integral_add hint_Ω' hint_2νP
  have hconst_mul : ∫ t in (0 : ℝ)..T, (fun s => 2 * ν * P s) t = 2 * ν * ∫ t in (0 : ℝ)..T, P t :=
    intervalIntegral.integral_const_mul (2 * ν) P
  have hH0 : H 0 = Ω 0 := by simp [H, hI0]
  rw [hadd_int, hftc_Ω, hconst_mul, hftc_H, hH0] at hmono_H
  exact ⟨hT_bound, by linarith⟩

/-- **Theorem 9 — Unified `#1 / #2 / Peak-Hammer` Blow-Up Exclusion Bridge**:
combines inside a single continuum framework:
- **Path A (`#1` Scale-Critical Directional Coherence, Step 36)**: uniform-in-`K` global bound
  `Ω(0) exp(η c² E(0) / ν²)`;
- **Path B (`BKM L¹_t L^∞_x` Peak Strain / Vorticity, Theorem 8)**: uniform-in-`K` global bound
  `Ω(0) exp(2 ∫_0^T B(s) ds)`;
- **Path C (`Peak-Hammer` Viscous Directional Twist Dominance, Theorem 6)**: whenever a smooth
  running peak `M(t)` obeys `M'(t) ≤ m(t) M(t)` (e.g. `ξᵀ S ξ - ν |∇ξ|² ≤ m(t)` at the peak),
  `M(t) ≤ M(0) exp(∫_0^t m(s) ds)` (and `M(t) ≤ M(0)` monotonically when `m ≡ 0`). -/
theorem step37_peak_hammer_and_directional_coherence_unified_exclusion_bridge
    (K : Finset (Fin 3 → ℤ)) (ν T : ℝ) (hν : 0 < ν) (hT : 0 ≤ T)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    ((∀ η c : ℝ, 0 ≤ η → η ≤ 1 → 0 ≤ c →
        (∀ t ∈ Set.Icc 0 T, physPalinstrophyDir K (u t) ≤ η * galerkinPalinstrophy K u t) →
        (∀ t ∈ Set.Icc 0 T,
          |∫ x : Torus3, quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x)
              ∂torus3Haar| ≤
            c * galerkinEnstrophy K u t * Real.sqrt (physPalinstrophyDir K (u t))) →
        galerkinEnstrophy K u T + ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t ≤
          galerkinEnstrophy K u 0 * Real.exp (η * c ^ 2 * galerkinEnergy K u 0 / ν ^ 2)) ∧
      (∀ B : ℝ → ℝ, Continuous B → (∀ t ∈ Set.Icc 0 T, 0 ≤ B t) →
        (∀ t ∈ Set.Icc 0 T, ∀ x : Torus3,
          quadForm3R (physStrainMatR K (u t) x) (physVortVecR K (u t) x) ≤
            B t * normSq3R (physVortVecR K (u t) x)) →
        galerkinEnstrophy K u T + 2 * ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t ≤
          galerkinEnstrophy K u 0 * Real.exp (∫ s in (0 : ℝ)..T, 2 * B s)) ∧
      (∀ M M' m : ℝ → ℝ, Continuous M' → Continuous m →
        (∀ t : ℝ, HasDerivAt M (M' t) t) →
        (∀ t ∈ Set.Icc 0 T, M' t ≤ m t * M t) →
        ∀ t ∈ Set.Icc 0 T, M t ≤ M 0 * Real.exp (∫ s in (0 : ℝ)..t, m s))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro η c hη0 hη1 hc hdir hstretch
    exact (step36_scale_critical_CF_leray_hopf_time_independent_regularity K ν T c η hν hT hc hη0
      hη1 u hsol hstretch hdir).2
  · intro B hB_cont hB_nn hbkm
    exact (step37_beale_kato_majda_strain_and_vorticity_L1_Linf_global_regularity K ν T hν.le hT
      u hsol B hB_cont hB_nn hbkm).2
  · intro M M' m hM'_cont hm_cont hM_deriv hineq t ht
    let I : ℝ → ℝ := fun s => ∫ r in (0 : ℝ)..s, m r
    have hI_deriv : ∀ s : ℝ, HasDerivAt I (m s) s := fun s =>
      intervalIntegral.integral_hasDerivAt_right
        (hm_cont.intervalIntegrable 0 s)
        (hm_cont.stronglyMeasurableAtFilter MeasureTheory.volume (𝓝 s))
        hm_cont.continuousAt
    have hI0 : I 0 = 0 := intervalIntegral.integral_same
    have hI_cont : Continuous I := continuous_iff_continuousAt.mpr fun s => (hI_deriv s).continuousAt
    have hM_cont : Continuous M := continuous_iff_continuousAt.mpr fun s => (hM_deriv s).continuousAt
    have hcoeff : ∀ s : ℝ, HasDerivAt (fun r => Real.exp (-I r) * M r)
        (Real.exp (-I s) * (M' s - m s * M s)) s := by
      intro s
      have he := (Real.hasDerivAt_exp (-I s)).comp s (hI_deriv s).neg
      have hp := he.fun_mul (hM_deriv s)
      dsimp only [Function.comp_def, Pi.neg_apply] at hp
      have hval : (Real.exp (-I s) * -m s) * M s + Real.exp (-I s) * M' s =
          Real.exp (-I s) * (M' s - m s * M s) := by ring
      rwa [hval] at hp
    have hint_lhs : IntervalIntegrable
        (fun s => Real.exp (-I s) * (M' s - m s * M s)) MeasureTheory.volume 0 t :=
      ((Real.continuous_exp.comp hI_cont.neg).mul
        (hM'_cont.sub (hm_cont.mul hM_cont))).intervalIntegrable 0 t
    have hint_zero : IntervalIntegrable (fun _ : ℝ => (0 : ℝ)) MeasureTheory.volume 0 t :=
      continuous_const.intervalIntegrable 0 t
    have hnonpos : ∀ s ∈ Set.Icc 0 t, Real.exp (-I s) * (M' s - m s * M s) ≤ 0 := fun s hs =>
      mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos _).le
        (sub_nonpos.mpr (hineq s ⟨hs.1, le_trans hs.2 ht.2⟩))
    have hmono := intervalIntegral.integral_mono_on ht.1 hint_lhs hint_zero fun s hs =>
      hnonpos s (by simpa [Set.uIcc_of_le ht.1] using hs)
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun s _ => hcoeff s) hint_lhs,
      intervalIntegral.integral_zero] at hmono
    have h0 : Real.exp (-I 0) * M 0 = M 0 := by simp [hI0]
    rw [h0] at hmono
    have hle : Real.exp (-I t) * M t ≤ M 0 := by linarith
    have hmul := mul_le_mul_of_nonneg_left hle (Real.exp_pos (I t)).le
    have hid : Real.exp (I t) * (Real.exp (-I t) * M t) = M t := by
      rw [← mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, one_mul]
    rwa [hid, mul_comm (Real.exp (I t)) (M 0)] at hmul

/-- **Theorem 10 — Explicit 3D Witness with Global `Torus3` Peak & Active Viscous Directional Hammer**:
there exist symmetric `K_w`, real divergence-free 3D velocity field `u_w`, and global spatial
maximizer `x_star = 0 : Torus3` where:
1. `x_star` attains the global `Torus3` maximum `|ω(x)| ≤ |ω(0)| = 8π`;
2. `∇|ω|(0) = 0`, `Δ|ω|(0) < 0` (`= -24π³`), and `|∇ξ(0)|² = π² > 0` strictly positive;
3. Peak stretching vanishes (`vortLocalStretchRate = 0`) while the Peak Viscous Directional Hammer
   is strictly negative: `vortLocalStretchRate S(0) ω(0) - ν |∇ξ(0)|² = -ν π² < 0` for all `ν > 0`! -/
theorem step37_explicit_peak_hammer_witness_with_strict_directional_damping :
    ∃ (K_w : Finset (Fin 3 → ℤ)) (u_w : (Fin 3 → ℤ) → Fin 3 → ℂ) (x_star : Torus3),
      IsSymmetricCutoff K_w ∧
      IsRealFourierField K_w u_w ∧
      IsDivFreeOn K_w u_w ∧
      (∀ x : Torus3,
        Real.sqrt (normSq3R (physVortVecR K_w u_w x)) ≤
          Real.sqrt (normSq3R (physVortVecR K_w u_w x_star))) ∧
      normSq3R (physVortVecR K_w u_w x_star) ≠ 0 ∧
      Real.sqrt (normSq3R (physVortVecR K_w u_w x_star)) = 8 * Real.pi ∧
      vortMagGradSqDens (physVortVecR K_w u_w x_star) (physVortGradMatR K_w u_w x_star) = 0 ∧
      vortDirGradSqPoint (physVortVecR K_w u_w x_star) (physVortGradMatR K_w u_w x_star) =
        Real.pi ^ 2 ∧
      vortMagLapPoint (physVortVecR K_w u_w x_star) (physVortGradMatR K_w u_w x_star)
        (physVortLapR K_w u_w x_star) = -(24 * Real.pi ^ 3) ∧
      (∀ ν : ℝ, 0 < ν →
        (vortLocalStretchRate (physStrainMatR K_w u_w x_star) (physVortVecR K_w u_w x_star) -
          ν * vortDirGradSqPoint (physVortVecR K_w u_w x_star)
            (physVortGradMatR K_w u_w x_star)) *
          Real.sqrt (normSq3R (physVortVecR K_w u_w x_star)) = -(8 * ν * Real.pi ^ 3) ∧
        -(8 * ν * Real.pi ^ 3) < 0) := by
  let k₁ : Fin 3 → ℤ := ![0, 0, 1]
  have hk1_ne_neg : k₁ ≠ -k₁ := by
    intro h
    have h2 := congrFun h 2
    simp [k₁] at h2
  let K_w : Finset (Fin 3 → ℤ) := {k₁, -k₁}
  let u_w : (Fin 3 → ℤ) → Fin 3 → ℂ := fun k =>
    if k = k₁ then ![1, ((2 : ℝ) : ℂ) * Complex.I, 0]
    else if k = -k₁ then ![1, -(((2 : ℝ) : ℂ) * Complex.I), 0]
    else 0
  have hK_sym : IsSymmetricCutoff K_w := by
    intro k hk
    simp only [K_w, Finset.mem_insert, Finset.mem_singleton] at hk ⊢
    rcases hk with rfl | rfl
    · right; rfl
    · left; rw [neg_neg]
  have hreal : IsRealFourierField K_w u_w := by
    intro k hk r
    simp only [K_w, Finset.mem_insert, Finset.mem_singleton] at hk
    rcases hk with rfl | rfl
    · fin_cases r <;> simp [u_w, hk1_ne_neg.symm]
    · fin_cases r <;> simp [u_w, hk1_ne_neg.symm]
  have hdiv : IsDivFreeOn K_w u_w := by
    intro k hk
    simp only [K_w, Finset.mem_insert, Finset.mem_singleton] at hk
    rcases hk with rfl | rfl
    · simp [Fin.sum_univ_three, u_w, k₁]
    · simp [Fin.sum_univ_three, u_w, k₁]
  let x_star : Torus3 := 0
  have hchar0_pos : fourierChar3 k₁ x_star = 1 := by
    unfold fourierChar3 x_star
    simp
  have hchar0_neg : fourierChar3 (-k₁) x_star = 1 := by
    unfold fourierChar3 x_star
    simp
  have hvort_pt : ∀ x : Torus3,
      let z : ℂ := fourierChar3 k₁ x
      physVortVecR K_w u_w x 0 = 8 * Real.pi * z.re ∧
      physVortVecR K_w u_w x 1 = -4 * Real.pi * z.im ∧
      physVortVecR K_w u_w x 2 = 0 := by
    intro x
    let z : ℂ := fourierChar3 k₁ x
    have hstar_z : fourierChar3 (-k₁) x = star z := (step27_fourierChar3_star k₁ x).symm
    refine ⟨?_, ?_, ?_⟩
    · unfold physVortVecR
      rw [Finset.sum_pair hk1_ne_neg, hstar_z]
      simp only [u_w, hk1_ne_neg.symm, ↓reduceIte, fourierVort3, cross3C, k₁,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, Pi.neg_apply,
        Int.cast_zero, Int.cast_one, Int.cast_neg]
      simp only [Complex.add_re, Complex.mul_re, Complex.mul_im,
        Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im, Complex.star_def,
        Complex.conj_re, Complex.conj_im, Complex.one_re, Complex.one_im, Complex.neg_re,
        Complex.neg_im, zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
      ring
    · unfold physVortVecR
      rw [Finset.sum_pair hk1_ne_neg, hstar_z]
      simp only [u_w, hk1_ne_neg.symm, ↓reduceIte, fourierVort3, cross3C, k₁,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, Pi.neg_apply,
        Int.cast_zero, Int.cast_one, Int.cast_neg]
      simp only [Complex.add_re, Complex.mul_re, Complex.mul_im,
        Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im, Complex.star_def,
        Complex.conj_re, Complex.conj_im, Complex.one_re, Complex.one_im, Complex.neg_re,
        Complex.neg_im, zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
      ring
    · unfold physVortVecR
      rw [Finset.sum_pair hk1_ne_neg]
      simp [fourierVort3, cross3C, u_w, k₁]
  have hω_at_0_0 : physVortVecR K_w u_w x_star 0 = 8 * Real.pi := by
    have h := (hvort_pt x_star).1
    rw [hchar0_pos] at h
    simpa using h
  have hω_at_0_1 : physVortVecR K_w u_w x_star 1 = 0 := by
    have h := (hvort_pt x_star).2.1
    rw [hchar0_pos] at h
    simpa using h
  have hω_at_0_2 : physVortVecR K_w u_w x_star 2 = 0 := (hvort_pt x_star).2.2
  have hnorm_at_0 : normSq3R (physVortVecR K_w u_w x_star) = 64 * Real.pi ^ 2 := by
    unfold normSq3R dot3R
    rw [Fin.sum_univ_three, hω_at_0_0, hω_at_0_1, hω_at_0_2]
    ring
  have hnorm_ne0 : normSq3R (physVortVecR K_w u_w x_star) ≠ 0 := by
    rw [hnorm_at_0]; positivity
  have hr_0 : Real.sqrt (normSq3R (physVortVecR K_w u_w x_star)) = 8 * Real.pi := by
    rw [hnorm_at_0, show 64 * Real.pi ^ 2 = (8 * Real.pi) ^ 2 by ring]
    exact Real.sqrt_sq (by positivity)
  have hmax : ∀ x : Torus3,
      Real.sqrt (normSq3R (physVortVecR K_w u_w x)) ≤
        Real.sqrt (normSq3R (physVortVecR K_w u_w x_star)) := by
    intro x
    apply Real.sqrt_le_sqrt
    rw [hnorm_at_0]
    let z : ℂ := fourierChar3 k₁ x
    have hz : z.re ^ 2 + z.im ^ 2 = 1 := by
      have hn := step27_fourierChar3_norm k₁ x
      have hsq : ‖z‖ ^ 2 = 1 := by change ‖fourierChar3 k₁ x‖ ^ 2 = 1; rw [hn]; norm_num
      rwa [Complex.sq_norm, Complex.normSq_apply, ← sq, ← sq] at hsq
    have hpt := hvort_pt x
    dsimp only at hpt
    unfold normSq3R dot3R
    rw [Fin.sum_univ_three, hpt.1, hpt.2.1, hpt.2.2]
    nlinarith [sq_nonneg z.re, sq_nonneg z.im, Real.pi_pos]
  have hG0j : ∀ j : Fin 3, physVortGradMatR K_w u_w x_star 0 j = 0 := fun j => by
    unfold physVortGradMatR trigPoly fourierVortGrad3
    simp only [Matrix.of_apply]
    rw [Finset.sum_pair hk1_ne_neg, hchar0_pos, hchar0_neg]
    fin_cases j
    · simp [k₁]
    · simp [k₁]
    · simp [fourierVort3, cross3C, u_w, k₁]
  have hG10 : physVortGradMatR K_w u_w x_star 1 0 = 0 := by
    unfold physVortGradMatR trigPoly fourierVortGrad3
    simp only [Matrix.of_apply]
    rw [Finset.sum_pair hk1_ne_neg]
    simp [k₁]
  have hG11 : physVortGradMatR K_w u_w x_star 1 1 = 0 := by
    unfold physVortGradMatR trigPoly fourierVortGrad3
    simp only [Matrix.of_apply]
    rw [Finset.sum_pair hk1_ne_neg]
    simp [k₁]
  have hG12 : physVortGradMatR K_w u_w x_star 1 2 = -(8 * Real.pi ^ 2) := by
    unfold physVortGradMatR trigPoly fourierVortGrad3
    simp only [Matrix.of_apply]
    rw [Finset.sum_pair hk1_ne_neg, hchar0_pos, hchar0_neg]
    simp only [u_w, hk1_ne_neg.symm, ↓reduceIte, fourierVort3, cross3C, k₁,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, Pi.neg_apply,
      Int.cast_zero, Int.cast_one, Int.cast_neg]
    simp only [Complex.add_re, Complex.mul_re, Complex.mul_im,
      Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im,
      Complex.one_re, Complex.one_im, Complex.neg_re, Complex.neg_im,
      zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
    ring
  have hG2j : ∀ j : Fin 3, physVortGradMatR K_w u_w x_star 2 j = 0 := fun j => by
    unfold physVortGradMatR trigPoly fourierVortGrad3
    simp only [Matrix.of_apply]
    rw [Finset.sum_pair hk1_ne_neg]
    simp [fourierVort3, cross3C, u_w, k₁]
  have hmag0 :
      vortMagGradSqDens (physVortVecR K_w u_w x_star) (physVortGradMatR K_w u_w x_star) = 0 := by
    unfold vortMagGradSqDens
    split_ifs with h0_norm
    · exfalso; exact hnorm_ne0 h0_norm
    · have h0 : ∀ j : Fin 3,
          ∑ i : Fin 3, physVortVecR K_w u_w x_star i * physVortGradMatR K_w u_w x_star i j = 0 := by
        intro j
        rw [Fin.sum_univ_three, hω_at_0_0, hω_at_0_1, hω_at_0_2, hG0j j, hG2j j]
        ring
      simp [h0]
  have hdir_pt :
      vortDirGradSqPoint (physVortVecR K_w u_w x_star) (physVortGradMatR K_w u_w x_star) =
        Real.pi ^ 2 := by
    unfold vortDirGradSqPoint vortDirGradSqDens
    split_ifs with h0_norm
    · exfalso; exact hnorm_ne0 h0_norm
    · rw [hnorm_at_0]
      have hcol0 :
          normSq3R (cross3R (physVortVecR K_w u_w x_star) (fun i => physVortGradMatR K_w u_w x_star i 0)) =
            0 := by
        unfold normSq3R dot3R cross3R
        simp only [Fin.sum_univ_three, hω_at_0_0, hω_at_0_1, hω_at_0_2, hG0j 0, hG10, hG2j 0,
          Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
        ring
      have hcol1 :
          normSq3R (cross3R (physVortVecR K_w u_w x_star) (fun i => physVortGradMatR K_w u_w x_star i 1)) =
            0 := by
        unfold normSq3R dot3R cross3R
        simp only [Fin.sum_univ_three, hω_at_0_0, hω_at_0_1, hω_at_0_2, hG0j 1, hG11, hG2j 1,
          Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
        ring
      have hcol2 :
          normSq3R (cross3R (physVortVecR K_w u_w x_star) (fun i => physVortGradMatR K_w u_w x_star i 2)) =
            4096 * Real.pi ^ 6 := by
        unfold normSq3R dot3R cross3R
        simp only [Fin.sum_univ_three, hω_at_0_0, hω_at_0_1, hω_at_0_2, hG0j 2, hG12, hG2j 2,
          Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
        ring
      rw [Fin.sum_univ_three, hcol0, hcol1, hcol2]
      field_simp [Real.pi_pos.ne']
      ring
  have hL0 : physVortLapR K_w u_w x_star 0 = -(32 * Real.pi ^ 3) := by
    unfold physVortLapR trigPoly
    simp_rw [fourierVortLap3_eq_scale37]
    rw [Finset.sum_pair hk1_ne_neg, hchar0_pos, hchar0_neg]
    have hksq_pos : normSq3R (kVec k₁) = 1 := by
      unfold normSq3R dot3R kVec
      simp [Fin.sum_univ_three, k₁]
    have hksq_neg : normSq3R (kVec (-k₁)) = 1 := by
      unfold normSq3R dot3R kVec
      simp [Fin.sum_univ_three, k₁]
    rw [hksq_pos, hksq_neg]
    simp only [u_w, hk1_ne_neg.symm, ↓reduceIte, fourierVort3, cross3C, k₁,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, Pi.neg_apply,
      Int.cast_zero, Int.cast_one, Int.cast_neg]
    simp only [Complex.add_re, Complex.mul_re, Complex.mul_im,
      Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im,
      Complex.one_re, Complex.one_im, Complex.neg_re, Complex.neg_im,
      zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
    ring
  have hL_mag :
      vortMagLapPoint (physVortVecR K_w u_w x_star) (physVortGradMatR K_w u_w x_star)
        (physVortLapR K_w u_w x_star) = -(24 * Real.pi ^ 3) := by
    have hdir_dens :
        vortDirGradSqDens (physVortVecR K_w u_w x_star) (physVortGradMatR K_w u_w x_star) =
          64 * Real.pi ^ 4 := by
      unfold vortDirGradSqPoint at hdir_pt
      split_ifs at hdir_pt with h0_norm
      · exfalso; exact hnorm_ne0 h0_norm
      · rw [hnorm_at_0] at hdir_pt
        field_simp [Real.pi_pos.ne'] at hdir_pt
        linarith
    unfold vortMagLapPoint dot3R
    split_ifs with h0_norm
    · exfalso; exact hnorm_ne0 h0_norm
    · simp only [Fin.sum_univ_three, hr_0, hω_at_0_0, hω_at_0_1, hω_at_0_2, hL0, hdir_dens]
      field_simp [Real.pi_pos.ne']
      ring
  have hstretch0 :
      vortLocalStretchRate (physStrainMatR K_w u_w x_star) (physVortVecR K_w u_w x_star) = 0 := by
    have hS00 : physStrainMatR K_w u_w x_star 0 0 = 0 := by
      unfold physStrainMatR fourierStrain3
      simp only [Matrix.of_apply]
      rw [Finset.sum_pair hk1_ne_neg]
      simp [k₁]
    unfold vortLocalStretchRate quadForm3R
    simp only [hnorm_ne0, ↓reduceIte, Fin.sum_univ_three, hω_at_0_0, hω_at_0_1, hω_at_0_2, hS00]
    ring
  refine ⟨K_w, u_w, x_star, hK_sym, hreal, hdiv, hmax, hnorm_ne0, hr_0, hmag0, hdir_pt, hL_mag, ?_⟩
  intro ν _hν
  rw [hstretch0, hdir_pt, hr_0]
  refine ⟨by ring, ?_⟩
  have hpi3 : 0 < Real.pi ^ 3 := pow_pos Real.pi_pos 3
  nlinarith

end NavierStokesContinuum

end
