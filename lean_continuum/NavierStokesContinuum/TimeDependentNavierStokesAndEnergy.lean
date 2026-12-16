module

public import NavierStokesContinuum.InfiniteRieszSobolevBiotSavart
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Step 29 (`NavierStokesContinuum.TimeDependentNavierStokesAndEnergy`)
Genuine time-dependent continuum PDE calculus (`t : ℝ`, `HasDerivAt`, `intervalIntegral`,
Mean Value Theorem, Fundamental Theorem of Calculus, smooth differential Gronwall) for
unforced (`f ≡ 0`) 3D incompressible Galerkin Navier–Stokes on `Torus3`:

1. `IsGalerkinNSSolution` — symmetric cutoff `K`, reality, divergence-free condition, and
   exact viscous + Leray-projected advection Fourier ODE.
2. Exact Galerkin advection skew-symmetry & Leray energy cancellation
   (`step29_galerkin_advection_skew_symmetry`, `step29_projected_advection_energy_cancellation`).
3. Exact time-derivative energy dissipation laws:
   `dE/dt = -ν Ω(t) = -2ν ||S||_{L^2}^2` (`step29_galerkin_ns_exact_energy_deriv`,
   `step29_galerkin_ns_energy_deriv_strain`).
4. Leray–Hopf global energy equality & uniform dissipation bound (`step29_leray_hopf_energy_equality_and_bound`)
   and Poincaré exponential energy decay (`step29_poincare_exponential_energy_decay`).
5. Smooth differential Gronwall (`step29_gronwall_antideriv`, `step29_smooth_gronwall_bound`),
   Neustupa–Penel / Evan Miller `λ₂⁺` global enstrophy bound
   (`step29_neustupa_penel_miller_global_enstrophy_bound`),
   subcritical small-data global enstrophy trapping & decay on `[0, ∞)`
   (`step29_small_data_global_enstrophy_trapping_and_decay`), and the blow-up contrapositive bridge
   (`step29_blowup_requires_unbounded_stretching`).

`probabilistic_structural` (standard Lean classical axioms; 0 `sorryAx`, 0 custom axioms;
global smooth/weak regularity for arbitrary large data remains open).
-/

@[expose] public section

noncomputable section

open scoped ENNReal ComplexConjugate InnerProductSpace Topology

open MeasureTheory Filter

namespace NavierStokesContinuum

/-- Symmetric Fourier truncation cutoff `k ∈ K → -k ∈ K`. -/
def IsSymmetricCutoff (K : Finset (Fin 3 → ℤ)) : Prop :=
  ∀ k ∈ K, -k ∈ K

/-- Reality condition on Fourier coefficients (`u(-k) = conj(u(k))`). -/
def IsRealFourierField (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) : Prop :=
  ∀ k ∈ K, ∀ r : Fin 3, u (-k) r = star (u k r)

/-- Solenoidal (incompressibility) condition on a cutoff `K`. -/
def IsDivFreeOn (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) : Prop :=
  ∀ k ∈ K, ∑ r : Fin 3, ((k r : ℤ) : ℂ) * u k r = 0

/-- Galerkin bilinear advection Fourier mode `(u · ∇ v)_hat(k)`. -/
def galerkinAdvection (K : Finset (Fin 3 → ℤ))
    (u v : (Fin 3 → ℤ) → Fin 3 → ℂ) (k : Fin 3 → ℤ) (r : Fin 3) : ℂ :=
  ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
    ∑ p ∈ K, ∑ q ∈ K, if p + q = k then (∑ j : Fin 3, u p j * ((q j : ℤ) : ℂ)) * v q r else 0

/-- Mode-by-mode 3D Leray–Helmholtz projection `P(k) v`. -/
def lerayProjMode (k : Fin 3 → ℤ) (v : Fin 3 → ℂ) (r : Fin 3) : ℂ :=
  if k = 0 then v r else ∑ j : Fin 3, ((leraySymbol3R (kVec k) r j : ℝ) : ℂ) * v j

/-- Total kinetic energy `E(t) = (1/2) ∑_{k ∈ K} |u_k(t)|^2`. -/
def galerkinEnergy (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ k ∈ K, ∑ r : Fin 3, ‖u t k r‖ ^ 2

/-- Total enstrophy `Ω(t) = ∑_{k ∈ K} |ω_k(t)|^2`. -/
def galerkinEnstrophy (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  ∑ k ∈ K, ∑ r : Fin 3, ‖fourierVort3 k (u t k) r‖ ^ 2

/-- Total symmetric strain energy `∑_{k ∈ K} |S_k(t)|_F^2`. -/
def galerkinStrainEnergy (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  ∑ k ∈ K, ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierStrain3 k (u t k) i j‖ ^ 2

/-- Smooth solution of the unforced (`f ≡ 0`) 3D incompressible Galerkin
Navier–Stokes Fourier ODE system on `Torus3`. -/
structure IsGalerkinNSSolution (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) : Prop where
  symK : IsSymmetricCutoff K
  realField : ∀ t, IsRealFourierField K (u t)
  divFree : ∀ t, IsDivFreeOn K (u t)
  ode : ∀ t, ∀ k ∈ K, ∀ r : Fin 3,
    HasDerivAt (fun s => u s k r)
      (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * u t k r -
        lerayProjMode k (galerkinAdvection K (u t) (u t) k) r) t

/-- Mode Leray projection fixes divergence-free vectors: `k · u = 0 → P(k) u = u`. -/
theorem step29_lerayProjMode_fix_div_free (k : Fin 3 → ℤ) (u : Fin 3 → ℂ)
    (hdiv : ∑ j : Fin 3, ((k j : ℤ) : ℂ) * u j = 0) :
    ∀ r : Fin 3, lerayProjMode k u r = u r := by
  intro r
  by_cases hk : k = 0
  · simp [lerayProjMode, hk]
  · have hdiv' : ((k 0 : ℤ) : ℂ) * u 0 + ((k 1 : ℤ) : ℂ) * u 1 + ((k 2 : ℤ) : ℂ) * u 2 = 0 := by
      rwa [Fin.sum_univ_three] at hdiv
    simp only [lerayProjMode, hk, ↓reduceIte, leraySymbol3R, Matrix.of_apply, Fin.sum_univ_three]
    have hmul : ∀ a b : Fin 3,
        (((if a = b then (1 : ℝ) else 0) - kVec k a * kVec k b / normSq3R (kVec k) : ℝ) : ℂ) * u b =
          (if a = b then u b else 0) -
            ((k a : ℤ) : ℂ) * (((k b : ℤ) : ℂ) * u b) / ((normSq3R (kVec k) : ℝ) : ℂ) := by
      intro a b
      by_cases hab : a = b <;>
        · simp only [hab, ↓reduceIte, kVec]
          push_cast
          ring
    rw [hmul r 0, hmul r 1, hmul r 2]
    have hcomb :
        ((if r = 0 then u 0 else 0) -
              ((k r : ℤ) : ℂ) * (((k 0 : ℤ) : ℂ) * u 0) / ((normSq3R (kVec k) : ℝ) : ℂ)) +
            ((if r = 1 then u 1 else 0) -
              ((k r : ℤ) : ℂ) * (((k 1 : ℤ) : ℂ) * u 1) / ((normSq3R (kVec k) : ℝ) : ℂ)) +
            ((if r = 2 then u 2 else 0) -
              ((k r : ℤ) : ℂ) * (((k 2 : ℤ) : ℂ) * u 2) / ((normSq3R (kVec k) : ℝ) : ℂ)) =
          ((if r = 0 then u 0 else 0) + (if r = 1 then u 1 else 0) + (if r = 2 then u 2 else 0)) -
            ((k r : ℤ) : ℂ) *
              (((k 0 : ℤ) : ℂ) * u 0 + ((k 1 : ℤ) : ℂ) * u 1 + ((k 2 : ℤ) : ℂ) * u 2) /
              ((normSq3R (kVec k) : ℝ) : ℂ) := by ring
    have hdiag :
        (if r = 0 then u 0 else 0) + (if r = 1 then u 1 else 0) + (if r = 2 then u 2 else 0) = u r := by
      fin_cases r <;> simp
    rw [hcomb, hdiag, hdiv', mul_zero, zero_div, sub_zero]

/-- Mode Leray projection is self-adjoint (Hermitian) on `ℂ^3`. -/
theorem step29_lerayProjMode_hermitian (k : Fin 3 → ℤ) (u v : Fin 3 → ℂ) :
    ∑ r : Fin 3, star (u r) * lerayProjMode k v r =
      ∑ r : Fin 3, star (lerayProjMode k u r) * v r := by
  by_cases hk : k = 0
  · simp [lerayProjMode, hk]
  · simp only [lerayProjMode, hk, ↓reduceIte]
    have hk_ne : kVec k ≠ 0 := by
      intro hz; apply hk; funext i; exact Int.cast_eq_zero.mp (congr_fun hz i)
    have hsym := (step28_leraySymbol3R_sym_idempotent_divfree hk_ne).1
    simp_rw [Finset.mul_sum, star_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun r _ => ?_
    have hsym_rj : leraySymbol3R (kVec k) r j = leraySymbol3R (kVec k) j r := by
      have := congr_fun (congr_fun hsym j) r
      simpa [Matrix.transpose_apply] using this
    rw [star_mul', hsym_rj, Complex.star_def, Complex.conj_ofReal]
    ring

/-- **Exact Galerkin Advection Skew-Symmetry**:
for any symmetric cutoff `K`, real Fourier field `u`, and divergence-free `u`,
`∑_{k ∈ K} ⟪u(k), (u · ∇ u)(k)⟫ = 0`. -/
theorem step29_galerkin_advection_skew_symmetry (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hK : IsSymmetricCutoff K)
    (hreal : IsRealFourierField K u) (hdiv : IsDivFreeOn K u) :
    ∑ k ∈ K, ∑ r : Fin 3, star (u k r) * galerkinAdvection K u u k r = 0 := by
  unfold galerkinAdvection
  have hfactor :
      ∑ k ∈ K, ∑ r : Fin 3, star (u k r) *
          (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
            ∑ p ∈ K, ∑ q ∈ K,
              if p + q = k then (∑ j : Fin 3, u p j * ((q j : ℤ) : ℂ)) * u q r else 0) =
        ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
          ∑ p ∈ K, ∑ q ∈ K, ∑ s ∈ K,
            if p + q + s = 0 then
              (∑ j : Fin 3, u p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, u s r * u q r)
            else 0 := by
    have hstep1 :
        ∑ k ∈ K, ∑ r : Fin 3, star (u k r) *
            (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
              ∑ p ∈ K, ∑ q ∈ K,
                if p + q = k then (∑ j : Fin 3, u p j * ((q j : ℤ) : ℂ)) * u q r else 0) =
          ∑ k ∈ K, ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
            ∑ p ∈ K, ∑ q ∈ K,
              if p + q = k then
                (∑ j : Fin 3, u p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, star (u k r) * u q r)
              else 0 := by
      refine Finset.sum_congr rfl fun k _ => ?_
      have hr : ∀ r : Fin 3,
          star (u k r) *
              (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                ∑ p ∈ K, ∑ q ∈ K,
                  if p + q = k then (∑ j : Fin 3, u p j * ((q j : ℤ) : ℂ)) * u q r else 0) =
            ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
              ∑ p ∈ K, ∑ q ∈ K,
                if p + q = k then
                  (∑ j : Fin 3, u p j * ((q j : ℤ) : ℂ)) * (star (u k r) * u q r)
                else 0 := by
        intro r
        have hcomm :
            star (u k r) *
                (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                  ∑ p ∈ K, ∑ q ∈ K,
                    if p + q = k then (∑ j : Fin 3, u p j * ((q j : ℤ) : ℂ)) * u q r else 0) =
              ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                (star (u k r) * ∑ p ∈ K, ∑ q ∈ K,
                  if p + q = k then (∑ j : Fin 3, u p j * ((q j : ℤ) : ℂ)) * u q r else 0) := by
          ring
        rw [hcomm, Finset.mul_sum]
        refine congrArg (((2 * Real.pi : ℝ) : ℂ) * Complex.I * ·)
          (Finset.sum_congr rfl fun p _ => ?_)
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun q _ => ?_
        split_ifs <;> ring
      rw [Finset.sum_congr rfl fun r _ => hr r, ← Finset.mul_sum]
      refine congrArg (((2 * Real.pi : ℝ) : ℂ) * Complex.I * ·) ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun q _ => ?_
      split_ifs
      · simp_rw [← Finset.mul_sum]
      · simp
    rw [hstep1, ← Finset.mul_sum]
    refine congrArg (((2 * Real.pi : ℝ) : ℂ) * Complex.I * ·) ?_
    have hbij :
        ∑ k ∈ K, ∑ p ∈ K, ∑ q ∈ K,
            (if p + q = k then
              (∑ j : Fin 3, u p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, star (u k r) * u q r)
            else 0) =
          ∑ s ∈ K, ∑ p ∈ K, ∑ q ∈ K,
            (if p + q + s = 0 then
              (∑ j : Fin 3, u p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, u s r * u q r)
            else 0) := by
      refine Finset.sum_bij (fun k _ => -k) (fun k hk => hK k hk)
        (fun _ _ _ _ h => neg_inj.mp h) (fun s hs => ⟨-s, hK s hs, neg_neg s⟩) ?_
      intro k hk
      refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
      have htri : (p + q = k) ↔ (p + q + (-k) = 0) := by
        rw [← sub_eq_add_neg, sub_eq_zero]
      by_cases hpq : p + q = k
      · have hpq' : p + q + (-k) = 0 := htri.mp hpq
        simp only [hpq, ↓reduceIte, add_neg_cancel]
        refine congrArg ((∑ j : Fin 3, u p j * ((q j : ℤ) : ℂ)) * ·)
          (Finset.sum_congr rfl fun r _ => ?_)
        rw [hreal k hk r]
      · have hpq' : ¬(p + q + (-k) = 0) := fun h => hpq (htri.mpr h)
        simp only [hpq, hpq', ↓reduceIte]
    rw [hbij, Finset.sum_comm]
    refine Finset.sum_congr rfl fun p _ => Finset.sum_comm
  rw [hfactor]
  set S : ℂ :=
    ∑ p ∈ K, ∑ q ∈ K, ∑ s ∈ K,
      if p + q + s = 0 then
        (∑ j : Fin 3, u p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, u s r * u q r)
      else 0
  have hS_swap :
      S = ∑ p ∈ K, ∑ q ∈ K, ∑ s ∈ K,
        if p + q + s = 0 then
          (∑ j : Fin 3, u p j * ((s j : ℤ) : ℂ)) * (∑ r : Fin 3, u s r * u q r)
        else 0 := by
    dsimp only [S]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun s _ => ?_
    have hcomm_sum : p + s + q = p + q + s := add_right_comm p s q
    have hmul_eq : (∑ r : Fin 3, u q r * u s r) = ∑ r : Fin 3, u s r * u q r :=
      Finset.sum_congr rfl fun r _ => mul_comm _ _
    rw [hcomm_sum, hmul_eq]
  have htwoS : S + S = 0 := by
    conv_lhs =>
      lhs
      dsimp only [S]
    conv_lhs =>
      rhs
      rw [hS_swap]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_eq_zero fun p hp => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_eq_zero fun q _ => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_eq_zero fun s _ => ?_
    by_cases htri : p + q + s = 0
    · simp only [htri, ↓reduceIte]
      have hvec : ∀ j : Fin 3, ((q j : ℤ) : ℂ) + ((s j : ℤ) : ℂ) = -((p j : ℤ) : ℂ) := by
        intro j
        have hj : p j + q j + s j = 0 := congr_fun htri j
        have hqs : q j + s j = -p j := by omega
        rw [← Int.cast_add, hqs, Int.cast_neg]
      have hcomb :
          (∑ j : Fin 3, u p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, u s r * u q r) +
            (∑ j : Fin 3, u p j * ((s j : ℤ) : ℂ)) * (∑ r : Fin 3, u s r * u q r) =
          -(∑ j : Fin 3, ((p j : ℤ) : ℂ) * u p j) * (∑ r : Fin 3, u s r * u q r) := by
        rw [← add_mul, ← Finset.sum_add_distrib]
        congr 1
        rw [← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [← mul_add, hvec j]
        ring
      rw [hcomb, hdiv p hp, neg_zero, zero_mul]
    · simp only [htri, ↓reduceIte, add_zero]
  have hS0 : S = 0 := by
    have h2 : (2 : ℂ) * S = 0 := by rw [two_mul, htwoS]
    exact (mul_eq_zero.mp h2).resolve_left two_ne_zero
  rw [hS0, mul_zero]

/-- **Leray-Projected Advection Energy Cancellation**:
`∑_{k ∈ K} ⟪u(k), P(k) (u · ∇ u)(k)⟫ = 0`. -/
theorem step29_projected_advection_energy_cancellation (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hK : IsSymmetricCutoff K)
    (hreal : IsRealFourierField K u) (hdiv : IsDivFreeOn K u) :
    ∑ k ∈ K, ∑ r : Fin 3, star (u k r) * lerayProjMode k (galerkinAdvection K u u k) r = 0 := by
  have h1 :
      ∑ k ∈ K, ∑ r : Fin 3, star (u k r) * lerayProjMode k (galerkinAdvection K u u k) r =
        ∑ k ∈ K, ∑ r : Fin 3, star (lerayProjMode k (u k) r) * galerkinAdvection K u u k r :=
    Finset.sum_congr rfl fun k _ =>
      step29_lerayProjMode_hermitian k (u k) (galerkinAdvection K u u k)
  have h2 :
      ∑ k ∈ K, ∑ r : Fin 3, star (lerayProjMode k (u k) r) * galerkinAdvection K u u k r =
        ∑ k ∈ K, ∑ r : Fin 3, star (u k r) * galerkinAdvection K u u k r := by
    refine Finset.sum_congr rfl fun k hk => Finset.sum_congr rfl fun r _ => ?_
    rw [step29_lerayProjMode_fix_div_free k (u k) (hdiv k hk) r]
  rw [h1, h2]
  exact step29_galerkin_advection_skew_symmetry K u hK hreal hdiv

private lemma re_finset_sum {ι : Type*} (s : Finset ι) (f : ι → ℂ) :
    (∑ i ∈ s, f i).re = ∑ i ∈ s, (f i).re := by
  classical
  induction s using Finset.induction with
  | empty => simp
  | insert a s ha ih => simp [ha, ih]

private lemma hasDerivAt_norm_sq_complex {f : ℝ → ℂ} {df : ℂ} {t : ℝ}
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

/-- **Exact 3D Navier–Stokes Energy Dissipation Law**:
`d/dt E(t) = -ν Ω(t)` for any smooth Galerkin Navier–Stokes solution. -/
theorem step29_galerkin_ns_exact_energy_deriv (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) (t : ℝ) :
    HasDerivAt (galerkinEnergy K u) (-ν * galerkinEnstrophy K u t) t := by
  have hmode : ∀ k ∈ K,
      HasDerivAt (fun s => ∑ r : Fin 3, ‖u s k r‖ ^ 2)
        (∑ r : Fin 3, 2 * (star (u t k r) *
          (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * u t k r -
            lerayProjMode k (galerkinAdvection K (u t) (u t) k) r)).re) t := by
    intro k hk
    exact HasDerivAt.fun_sum fun r _ => hasDerivAt_norm_sq_complex (hsol.ode t k hk r)
  have hsum := (HasDerivAt.fun_sum hmode).const_mul (1 / 2 : ℝ)
  have heq :
      (fun s => (1 / 2 : ℝ) * ∑ k ∈ K, ∑ r : Fin 3, ‖u s k r‖ ^ 2) = galerkinEnergy K u := rfl
  rw [heq] at hsum
  have hadv_re :
      (∑ k ∈ K, ∑ r : Fin 3,
        (star (u t k r) * lerayProjMode k (galerkinAdvection K (u t) (u t) k) r).re) = 0 := by
    have h0 := step29_projected_advection_energy_cancellation K (u t)
      hsol.symK (hsol.realField t) (hsol.divFree t)
    have hre := congrArg Complex.re h0
    simp only [Complex.zero_re] at hre
    rw [← hre, re_finset_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [re_finset_sum]
  have hvisc : ∀ k : Fin 3 → ℤ,
      4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2 =
        ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierGrad3 k (u t k) i j‖ ^ 2 := by
    intro k
    simp only [Complex.sq_norm, Complex.normSq_apply, fourierGrad3, Fin.sum_univ_three,
      normSq3R, dot3R, kVec, Complex.mul_re, Complex.mul_im, Complex.ofReal_re,
      Complex.ofReal_im, Complex.intCast_re, Complex.intCast_im, Complex.I_re, Complex.I_im,
      zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
    ring
  have henst :
      ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2 =
        galerkinEnstrophy K u t := by
    unfold galerkinEnstrophy
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [hvisc k, (step28_mode_enstrophy_eq_two_strain_eq_grad k (u t k) (hsol.divFree t k hk)).1]
  have hderiv :
      (1 / 2 : ℝ) * ∑ k ∈ K, ∑ r : Fin 3,
          2 * (star (u t k r) *
            (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * u t k r -
              lerayProjMode k (galerkinAdvection K (u t) (u t) k) r)).re =
        -ν * galerkinEnstrophy K u t := by
    have hre_split :
        ∑ k ∈ K, ∑ r : Fin 3,
            2 * (star (u t k r) *
              (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * u t k r -
                lerayProjMode k (galerkinAdvection K (u t) (u t) k) r)).re =
          -2 * ν * (∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2) -
            2 * (∑ k ∈ K, ∑ r : Fin 3,
              (star (u t k r) * lerayProjMode k (galerkinAdvection K (u t) (u t) k) r).re) := by
      have hterm : ∀ k ∈ K, ∀ r : Fin 3,
          2 * (star (u t k r) *
            (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * u t k r -
              lerayProjMode k (galerkinAdvection K (u t) (u t) k) r)).re =
            (-2 * ν * (4 * Real.pi ^ 2 * normSq3R (kVec k)) * ‖u t k r‖ ^ 2) -
              2 * (star (u t k r) * lerayProjMode k (galerkinAdvection K (u t) (u t) k) r).re := by
        intro k _ r
        have hre1 :
            (star (u t k r) * (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * u t k r -
                lerayProjMode k (galerkinAdvection K (u t) (u t) k) r)).re =
              (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) *
                  (star (u t k r) * u t k r)).re -
                (star (u t k r) * lerayProjMode k (galerkinAdvection K (u t) (u t) k) r).re := by
          have hsub :
              star (u t k r) * (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * u t k r -
                  lerayProjMode k (galerkinAdvection K (u t) (u t) k) r) =
                -((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * (star (u t k r) * u t k r) -
                  star (u t k r) * lerayProjMode k (galerkinAdvection K (u t) (u t) k) r := by
            ring
          rw [hsub, Complex.sub_re]
        have hconj :
            (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) *
                (star (u t k r) * u t k r)).re =
              -(4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ‖u t k r‖ ^ 2 := by
          rw [neg_mul, Complex.neg_re, Complex.star_def, Complex.conj_mul',
            ← Complex.ofReal_pow, ← Complex.ofReal_mul, Complex.ofReal_re]
          ring
        rw [hre1, hconj]
        ring
      simp_rw [Finset.sum_congr rfl fun k hk => Finset.sum_congr rfl fun r hr => hterm k hk r]
      simp_rw [Finset.sum_sub_distrib]
      simp only [← Finset.mul_sum]
      congr 1
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      ring
    rw [hre_split, hadv_re, henst]
    ring
  rw [hderiv] at hsum
  exact hsum

/-- **Exact Strain-Form Energy Dissipation Law**: `d/dt E(t) = -2 ν ‖S(t)‖_{L^2}^2`. -/
theorem step29_galerkin_ns_energy_deriv_strain (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) (t : ℝ) :
    HasDerivAt (galerkinEnergy K u) (-2 * ν * galerkinStrainEnergy K u t) t := by
  have henst : galerkinEnstrophy K u t = 2 * galerkinStrainEnergy K u t := by
    unfold galerkinEnstrophy galerkinStrainEnergy
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k hk => ?_
    exact (step28_mode_enstrophy_eq_two_strain_eq_grad k (u t k) (hsol.divFree t k hk)).2
  have h := step29_galerkin_ns_exact_energy_deriv K ν u hsol t
  rw [henst] at h
  convert h using 1
  ring

/-- **Leray–Hopf Global Energy Equality & Uniform Dissipation Bound**:
for `ν ≥ 0` and `T ≥ 0`, `E(T) + ν ∫_0^T Ω(t) dt = E(0)`, `E(T) ≤ E(0)`, and `ν ∫_0^T Ω ≤ E(0)`. -/
theorem step29_leray_hopf_energy_equality_and_bound (K : Finset (Fin 3 → ℤ)) (ν T : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    (hν : 0 ≤ ν) (hT : 0 ≤ T) :
    (galerkinEnergy K u T + ν * ∫ t in (0 : ℝ)..T, galerkinEnstrophy K u t =
        galerkinEnergy K u 0) ∧
      (galerkinEnergy K u T ≤ galerkinEnergy K u 0) ∧
      (ν * ∫ t in (0 : ℝ)..T, galerkinEnstrophy K u t ≤ galerkinEnergy K u 0) := by
  have hu_cont : ∀ k ∈ K, ∀ r : Fin 3, Continuous (fun t => u t k r) := fun k hk r =>
    continuous_iff_continuousAt.mpr fun t => (hsol.ode t k hk r).continuousAt
  have henst_cont : Continuous (galerkinEnstrophy K u) := by
    unfold galerkinEnstrophy fourierVort3 cross3C
    refine continuous_finsetSum K fun k hk => continuous_finsetSum Finset.univ fun r _ => ?_
    refine Continuous.pow ?_ 2
    refine Continuous.norm ?_
    exact Continuous.const_mul
      (by
        fin_cases r <;> dsimp <;>
          first
          | exact ((continuous_const.mul (hu_cont k hk 2)).sub (continuous_const.mul (hu_cont k hk 1)))
          | exact ((continuous_const.mul (hu_cont k hk 0)).sub (continuous_const.mul (hu_cont k hk 2)))
          | exact ((continuous_const.mul (hu_cont k hk 1)).sub (continuous_const.mul (hu_cont k hk 0))))
      _
  have hint : IntervalIntegrable (fun t => -ν * galerkinEnstrophy K u t) volume 0 T :=
    (continuous_const.mul henst_cont).intervalIntegrable 0 T
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun t _ => step29_galerkin_ns_exact_energy_deriv K ν u hsol t) hint
  rw [intervalIntegral.integral_const_mul] at hftc
  have heq : galerkinEnergy K u T + ν * ∫ t in (0 : ℝ)..T, galerkinEnstrophy K u t =
      galerkinEnergy K u 0 := by linarith
  have hET_nonneg : 0 ≤ galerkinEnergy K u T := by
    unfold galerkinEnergy
    positivity
  have hΩ_int_nonneg : 0 ≤ ∫ t in (0 : ℝ)..T, galerkinEnstrophy K u t := by
    refine intervalIntegral.integral_nonneg hT fun t _ => ?_
    unfold galerkinEnstrophy
    exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hdiss_nonneg : 0 ≤ ν * ∫ t in (0 : ℝ)..T, galerkinEnstrophy K u t :=
    mul_nonneg hν hΩ_int_nonneg
  exact ⟨heq, by linarith, by linarith⟩

/-- **Differential Gronwall Lemma (Antiderivative Integrating Factor)**:
if `y' t ≤ g t * y t` on `[0, T]` and `G' = g` with `G 0 = 0`, then `y T ≤ y 0 * exp(G T)`. -/
theorem step29_gronwall_antideriv {T : ℝ} (hT : 0 ≤ T) (y y' G g : ℝ → ℝ)
    (hy : ∀ t ∈ Set.Icc 0 T, HasDerivAt y (y' t) t)
    (hG : ∀ t ∈ Set.Icc 0 T, HasDerivAt G (g t) t)
    (hG0 : G 0 = 0)
    (hineq : ∀ t ∈ Set.Icc 0 T, y' t ≤ g t * y t) :
    y T ≤ y 0 * Real.exp (G T) := by
  let h : ℝ → ℝ := fun t => Real.exp (-G t) * y t
  have hh_deriv : ∀ t ∈ Set.Icc 0 T,
      HasDerivAt h (Real.exp (-G t) * (y' t - g t * y t)) t := by
    intro t ht
    have hexp : HasDerivAt (fun s => Real.exp (-G s)) (Real.exp (-G t) * (-g t)) t :=
      (hG t ht).neg.exp
    have hmul := hexp.mul (hy t ht)
    convert hmul using 1
    ring
  have hh_cont : ContinuousOn h (Set.Icc 0 T) :=
    fun t ht => (hh_deriv t ht).continuousAt.continuousWithinAt
  have hh_diff : DifferentiableOn ℝ h (interior (Set.Icc 0 T)) :=
    fun t ht => (hh_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt
  have hh_nonpos : ∀ t ∈ interior (Set.Icc 0 T), deriv h t ≤ 0 := by
    intro t ht
    have ht' := interior_subset ht
    rw [(hh_deriv t ht').deriv]
    have hy' : y' t - g t * y t ≤ 0 := sub_nonpos.mpr (hineq t ht')
    exact mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos _).le hy'
  have hanti : AntitoneOn h (Set.Icc 0 T) :=
    antitoneOn_of_deriv_nonpos (convex_Icc 0 T) hh_cont hh_diff hh_nonpos
  have hT_le : h T ≤ h 0 :=
    hanti ⟨le_rfl, hT⟩ ⟨hT, le_rfl⟩ hT
  have h0_eq : h 0 = y 0 := by simp [h, hG0]
  rw [h0_eq] at hT_le
  have hpos : 0 < Real.exp (G T) := Real.exp_pos (G T)
  have hmul := mul_le_mul_of_nonneg_right hT_le hpos.le
  dsimp only [h] at hmul
  calc
    y T = Real.exp (-G T) * y T * Real.exp (G T) := by
      rw [mul_right_comm, ← Real.exp_add, neg_add_cancel, Real.exp_zero, one_mul]
    _ ≤ y 0 * Real.exp (G T) := hmul

/-- **Poincaré Exponential Energy Decay** for mean-zero (`0 ∉ K`) Galerkin 3D Navier–Stokes:
`E(T) ≤ exp(-8 π² ν T) E(0)`. -/
theorem step29_poincare_exponential_energy_decay (K : Finset (Fin 3 → ℤ)) (ν T : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    (h0 : (0 : Fin 3 → ℤ) ∉ K) (hν : 0 ≤ ν) (hT : 0 ≤ T) :
    galerkinEnergy K u T ≤ Real.exp (-8 * Real.pi ^ 2 * ν * T) * galerkinEnergy K u 0 := by
  have hk_ge_one : ∀ k : Fin 3 → ℤ, k ≠ 0 → (1 : ℝ) ≤ normSq3R (kVec k) := by
    intro k hk
    have hex : ∃ i : Fin 3, k i ≠ 0 := by
      by_contra hall
      push Not at hall
      exact hk (funext hall)
    rcases hex with ⟨i, hi⟩
    have hi_sq : (1 : ℝ) ≤ (kVec k i) ^ 2 := by
      have hz : (1 : ℤ) ≤ (k i) ^ 2 := by
        rcases Int.lt_trichotomy (k i) 0 with hneg | hz | hpos
        · nlinarith
        · exact (hi hz).elim
        · nlinarith
      have hr : ((1 : ℤ) : ℝ) ≤ (((k i) ^ 2 : ℤ) : ℝ) := Int.cast_le.mpr hz
      simpa [kVec] using hr
    have hle : (kVec k i) ^ 2 ≤ normSq3R (kVec k) := by
      have heq_sq : normSq3R (kVec k) = ∑ j : Fin 3, (kVec k j) ^ 2 := by
        unfold normSq3R dot3R
        simp only [sq]
      rw [heq_sq]
      exact Finset.single_le_sum (fun j _ => sq_nonneg (kVec k j)) (Finset.mem_univ i)
    exact le_trans hi_sq hle
  have hpoincare : ∀ t : ℝ, 8 * Real.pi ^ 2 * galerkinEnergy K u t ≤ galerkinEnstrophy K u t := by
    intro t
    have hvisc : ∀ k : Fin 3 → ℤ,
        4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2 =
          ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierGrad3 k (u t k) i j‖ ^ 2 := by
      intro k
      simp only [Complex.sq_norm, Complex.normSq_apply, fourierGrad3, Fin.sum_univ_three,
        normSq3R, dot3R, kVec, Complex.mul_re, Complex.mul_im, Complex.ofReal_re,
        Complex.ofReal_im, Complex.intCast_re, Complex.intCast_im, Complex.I_re, Complex.I_im,
        zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
      ring
    have h1 : ∀ k ∈ K,
        4 * Real.pi ^ 2 * ∑ r : Fin 3, ‖u t k r‖ ^ 2 ≤
          ∑ r : Fin 3, ‖fourierVort3 k (u t k) r‖ ^ 2 := by
      intro k hk
      have hk0 : k ≠ 0 := fun hz => h0 (hz ▸ hk)
      have hge := hk_ge_one k hk0
      have hnn_u : 0 ≤ ∑ r : Fin 3, ‖u t k r‖ ^ 2 :=
        Finset.sum_nonneg fun _ _ => sq_nonneg _
      have hgrad_le :
          4 * Real.pi ^ 2 * ∑ r : Fin 3, ‖u t k r‖ ^ 2 ≤
            4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2 := by
        have h1' : 4 * Real.pi ^ 2 ≤ 4 * Real.pi ^ 2 * normSq3R (kVec k) :=
          le_mul_of_one_le_right (by positivity) hge
        exact mul_le_mul_of_nonneg_right h1' hnn_u
      rw [hvisc k, (step28_mode_enstrophy_eq_two_strain_eq_grad k (u t k) (hsol.divFree t k hk)).1] at hgrad_le
      exact hgrad_le
    unfold galerkinEnergy galerkinEnstrophy
    have hsum := Finset.sum_le_sum h1
    rw [← Finset.mul_sum] at hsum
    linarith
  have hgron := step29_gronwall_antideriv hT (galerkinEnergy K u)
    (fun t => -ν * galerkinEnstrophy K u t)
    (fun t => (-8 * Real.pi ^ 2 * ν) * t)
    (fun _ => -8 * Real.pi ^ 2 * ν)
    (fun t _ => step29_galerkin_ns_exact_energy_deriv K ν u hsol t)
    (fun t _ => by
      have hid := (hasDerivAt_id t).const_mul (-8 * Real.pi ^ 2 * ν)
      simpa using hid)
    (by simp)
    (fun t _ => by nlinarith [hpoincare t])
  rw [mul_comm (galerkinEnergy K u 0)] at hgron
  exact hgron

/-- **Smooth Integral Differential Gronwall**:
for continuous `g` on `[0, T]` and `y' t ≤ g t * y t`, `y T ≤ y 0 * exp(∫_0^T g)`. -/
theorem step29_smooth_gronwall_bound {T : ℝ} (hT : 0 ≤ T) (y y' g : ℝ → ℝ)
    (hg : Continuous g)
    (hy : ∀ t ∈ Set.Icc 0 T, HasDerivAt y (y' t) t)
    (hineq : ∀ t ∈ Set.Icc 0 T, y' t ≤ g t * y t) :
    y T ≤ y 0 * Real.exp (∫ s in (0 : ℝ)..T, g s) := by
  refine step29_gronwall_antideriv hT y y' (fun t => ∫ s in (0 : ℝ)..t, g s) g hy ?_
    intervalIntegral.integral_same hineq
  intro t _
  exact intervalIntegral.integral_hasDerivAt_right
    (hg.intervalIntegrable 0 t)
    (hg.stronglyMeasurableAtFilter volume (𝓝 t))
    hg.continuousAt

/-- **Neustupa–Penel / Evan Miller Global Enstrophy Criterion**:
whenever `Ω'(t) ≤ 2 Λ(t) Ω(t) - 2 ν P(t)` with `P(t) ≥ 0`, `ν ≥ 0`, and continuous `Λ`,
`Ω(T) ≤ Ω(0) * exp(2 ∫_0^T Λ(s) ds)`. -/
theorem step29_neustupa_penel_miller_global_enstrophy_bound {T ν : ℝ} (hT : 0 ≤ T) (hν : 0 ≤ ν)
    (Ω Ω' Λ P : ℝ → ℝ) (hΛ : Continuous Λ)
    (hΩ : ∀ t ∈ Set.Icc 0 T, HasDerivAt Ω (Ω' t) t)
    (hP : ∀ t ∈ Set.Icc 0 T, 0 ≤ P t)
    (hode : ∀ t ∈ Set.Icc 0 T, Ω' t ≤ 2 * Λ t * Ω t - 2 * ν * P t) :
    Ω T ≤ Ω 0 * Real.exp (2 * ∫ s in (0 : ℝ)..T, Λ s) := by
  have hineq : ∀ t ∈ Set.Icc 0 T, Ω' t ≤ (2 * Λ t) * Ω t := by
    intro t ht
    have hnn : 0 ≤ 2 * ν * P t := mul_nonneg (mul_nonneg zero_le_two hν) (hP t ht)
    linarith [hode t ht]
  have hgron := step29_smooth_gronwall_bound hT Ω Ω' (fun s => 2 * Λ s)
    (continuous_const.mul hΛ) hΩ hineq
  rw [intervalIntegral.integral_const_mul] at hgron
  exact hgron

/-- **Subcritical Small-Data Global Enstrophy Trapping & Exponential Decay**:
for `C, γ > 0`, if `Ω'(t) ≤ Ω(t) (C Ω(t) - γ)`, `Ω(t) ≥ 0`, and `C Ω(0) < γ`,
then for ALL `t ≥ 0`: `Ω(t) ≤ Ω(0)` and `Ω(t) ≤ Ω(0) exp(-(γ - C Ω(0)) t)`. -/
theorem step29_small_data_global_enstrophy_trapping_and_decay {C γ : ℝ}
    (hC : 0 < C) (_hγ : 0 < γ) (Ω Ω' : ℝ → ℝ)
    (hΩ : ∀ t ≥ 0, HasDerivAt Ω (Ω' t) t)
    (hnn : ∀ t ≥ 0, 0 ≤ Ω t)
    (hode : ∀ t ≥ 0, Ω' t ≤ Ω t * (C * Ω t - γ))
    (hsmall : C * Ω 0 < γ) :
    (∀ t ≥ 0, Ω t ≤ Ω 0) ∧
      (∀ t ≥ 0, Ω t ≤ Ω 0 * Real.exp (-(γ - C * Ω 0) * t)) := by
  have htrap : ∀ t ≥ 0, Ω t ≤ Ω 0 := by
    by_contra hnot
    push Not at hnot
    rcases hnot with ⟨t₁, ht₁_ge, hgt⟩
    let S : Set ℝ := Set.Icc 0 t₁ ∩ Ω ⁻¹' Set.Iic (Ω 0)
    have hS_ne : S.Nonempty := ⟨0, ⟨⟨le_rfl, ht₁_ge⟩, le_rfl⟩⟩
    have hS_bdd : BddAbove S := ⟨t₁, fun _ hx => hx.1.2⟩
    have hΩ_cont : ContinuousOn Ω (Set.Icc 0 t₁) := fun t ht =>
      (hΩ t ht.1).continuousAt.continuousWithinAt
    have hS_closed : IsClosed S :=
      hΩ_cont.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Iic
    let t₀ := sSup S
    have ht₀_mem : t₀ ∈ S := hS_closed.csSup_mem hS_ne hS_bdd
    have ht₀_ge : 0 ≤ t₀ := ht₀_mem.1.1
    have ht₀_le : t₀ ≤ t₁ := ht₀_mem.1.2
    have hΩt₀_le : Ω t₀ ≤ Ω 0 := ht₀_mem.2
    have ht₀_lt : t₀ < t₁ := by
      refine lt_of_le_of_ne ht₀_le fun heq => ?_
      rw [heq] at hΩt₀_le
      linarith
    have hgt_after : ∀ t ∈ Set.Ioc t₀ t₁, Ω 0 < Ω t := by
      intro t ht
      by_contra hle
      have hle' : Ω t ≤ Ω 0 := le_of_not_gt hle
      have ht_mem : t ∈ S := ⟨⟨le_trans ht₀_ge ht.1.le, ht.2⟩, hle'⟩
      have := le_csSup hS_bdd ht_mem
      linarith [ht.1]
    have hstrict₀ : C * Ω t₀ < γ := by
      have : C * Ω t₀ ≤ C * Ω 0 := mul_le_mul_of_nonneg_left hΩt₀_le hC.le
      linarith
    have hcont_t₀ : ContinuousAt (fun t => C * Ω t) t₀ :=
      continuousAt_const.mul (hΩ t₀ ht₀_ge).continuousAt
    rw [Metric.continuousAt_iff] at hcont_t₀
    rcases hcont_t₀ ((γ - C * Ω t₀) / 2) (by linarith) with ⟨δ, hδ_pos, hδ⟩
    let t₂ := min t₁ (t₀ + δ / 2)
    have ht₀_lt_t₂ : t₀ < t₂ := lt_min ht₀_lt (by linarith)
    have ht₂_le_t₁ : t₂ ≤ t₁ := min_le_left _ _
    have hΩt₂_gt : Ω t₀ < Ω t₂ :=
      lt_of_le_of_lt hΩt₀_le (hgt_after t₂ ⟨ht₀_lt_t₂, ht₂_le_t₁⟩)
    have hmvt := exists_hasDerivAt_eq_slope Ω Ω' ht₀_lt_t₂
      (fun t ht => (hΩ t (le_trans ht₀_ge ht.1)).continuousAt.continuousWithinAt)
      (fun t ht => hΩ t (le_trans ht₀_ge ht.1.le))
    rcases hmvt with ⟨c, hc_mem, hc_slope⟩
    have hc_ge : 0 ≤ c := le_trans ht₀_ge hc_mem.1.le
    have hc_dist : dist c t₀ < δ := by
      rw [Real.dist_eq, abs_of_pos (sub_pos.mpr hc_mem.1)]
      have hc_lt : c < t₀ + δ / 2 := lt_of_lt_of_le hc_mem.2 (min_le_right _ _)
      linarith
    have hc_bd : dist (C * Ω c) (C * Ω t₀) < (γ - C * Ω t₀) / 2 := hδ hc_dist
    rw [Real.dist_eq] at hc_bd
    have hCΩc_lt : C * Ω c < γ := by linarith [(abs_lt.mp hc_bd).2]
    have hΩ'c_nonpos : Ω' c ≤ 0 := by
      have h1 : 0 ≤ Ω c := hnn c hc_ge
      have h2 : C * Ω c - γ ≤ 0 := sub_nonpos.mpr hCΩc_lt.le
      have h3 := hode c hc_ge
      nlinarith
    have hslope_pos : 0 < (Ω t₂ - Ω t₀) / (t₂ - t₀) :=
      div_pos (sub_pos.mpr hΩt₂_gt) (sub_pos.mpr ht₀_lt_t₂)
    linarith
  refine ⟨htrap, fun t ht => ?_⟩
  refine step29_gronwall_antideriv ht Ω Ω'
    (fun s => -(γ - C * Ω 0) * s) (fun _ => -(γ - C * Ω 0))
    (fun s hs => hΩ s hs.1)
    (fun s _ => by
      have hid := (hasDerivAt_id s).const_mul (-(γ - C * Ω 0))
      simpa using hid)
    (by simp)
    (fun s hs => ?_)
  have h1 : C * Ω s - γ ≤ -(γ - C * Ω 0) := by
    have : C * Ω s ≤ C * Ω 0 := mul_le_mul_of_nonneg_left (htrap s hs.1) hC.le
    linarith
  have h2 := mul_le_mul_of_nonneg_left h1 (hnn s hs.1)
  have h3 := hode s hs.1
  linarith

/-- **Finite-Time Blow-Up Contrapositive Bridge**:
if the directional stretching rate `Λ(t)` stays bounded above by `M` on `[0, T]`
while `Ω'(t) ≤ 2 Λ(t) Ω(t) - 2 ν P(t)` (`P ≥ 0`, `ν ≥ 0`, `Ω(0) ≥ 0`), then no blow-up can occur
on `[0, T]`: `Ω(t) ≤ Ω(0) exp(2 max M 0 T)`. -/
theorem step29_blowup_requires_unbounded_stretching {T ν M : ℝ} (_hT : 0 ≤ T) (hν : 0 ≤ ν)
    (Ω Ω' Λ P : ℝ → ℝ) (hΛ : Continuous Λ)
    (hΩ0 : 0 ≤ Ω 0)
    (hΩ : ∀ t ∈ Set.Icc 0 T, HasDerivAt Ω (Ω' t) t)
    (hP : ∀ t ∈ Set.Icc 0 T, 0 ≤ P t)
    (hode : ∀ t ∈ Set.Icc 0 T, Ω' t ≤ 2 * Λ t * Ω t - 2 * ν * P t)
    (hbound : ∀ t ∈ Set.Icc 0 T, Λ t ≤ M) :
    ∀ t ∈ Set.Icc 0 T, Ω t ≤ Ω 0 * Real.exp (2 * max M 0 * T) := by
  intro t ht
  have hneust := step29_neustupa_penel_miller_global_enstrophy_bound ht.1 hν Ω Ω' Λ P hΛ
    (fun s hs => hΩ s ⟨hs.1, le_trans hs.2 ht.2⟩)
    (fun s hs => hP s ⟨hs.1, le_trans hs.2 ht.2⟩)
    (fun s hs => hode s ⟨hs.1, le_trans hs.2 ht.2⟩)
  have hint_le : ∫ s in (0 : ℝ)..t, Λ s ≤ max M 0 * t := by
    have hmono := intervalIntegral.integral_mono_on (μ := volume) ht.1
      (hΛ.intervalIntegrable 0 t)
      (continuous_const.intervalIntegrable 0 t)
      (fun s hs => le_trans (hbound s ⟨hs.1, le_trans hs.2 ht.2⟩) (le_max_left M 0))
    simpa [intervalIntegral.integral_const, smul_eq_mul, mul_comm] using hmono
  have hexp : Real.exp (2 * ∫ s in (0 : ℝ)..t, Λ s) ≤ Real.exp (2 * max M 0 * T) := by
    refine Real.exp_le_exp.mpr ?_
    have hmax_nn : 0 ≤ max M 0 := le_max_right M 0
    have hmt : max M 0 * t ≤ max M 0 * T := mul_le_mul_of_nonneg_left ht.2 hmax_nn
    linarith
  exact le_trans hneust (mul_le_mul_of_nonneg_left hexp hΩ0)

end NavierStokesContinuum
