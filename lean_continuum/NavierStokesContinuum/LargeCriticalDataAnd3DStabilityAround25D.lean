module

public import NavierStokesContinuum.LeiLinCriticalSpaceAndContinuumPressurePoisson

/-!
# Step 35 (`NavierStokesContinuum.LargeCriticalDataAnd3DStabilityAround25D`)
Unconditional 3D Large Critical-Norm Data (`‖u(0)‖_{χ⁻¹} ≥ ν`) & Full 3D Global
Stability Around Arbitrarily Large 2.5D Manifolds on `Torus3` (`f ≡ 0`):

1. **Constant-1 3D Agmon–Wiener Inequality & Bilinear Enstrophy Stretching (Theorems 1–2)**:
   `step35_agmon_wiener_3d_sharp_bound` (`‖w‖_A² ≤ √(Ω_w P_w)` via 3D lattice shell
   resolvent estimate `∑_{k ≠ 0} 1/(|k|²(μ+|k|²)) ≤ 78/√μ`), and
   `step35_bilinear_enstrophy_stretching_wiener_bound` (generalized advection stretching
   + pure-integer-square Young absorption `2|B(a,b,a)| ≤ (ν/3) P_a + (54/ν³) Ω_b² Ω_a`).
2. **Exact 2.5D Subspace Invariance, Triad Conservation & Active Vertical Regularity (Theorems 3–6)**:
   `step35_galerkin_advection_bilinear_skew_and_25D_invariance` (dynamic 2.5D invariance
   `E_⊥(t) = 0`), `step35_25D_exact_horizontal_enstrophy_conservation_identity` (triad-by-triad
   `S_3` 2D cancellation + `Ω_h(T) + 2ν ∫_0^T P_h = Ω_h(0)`),
   `step35_25D_vertical_component_global_H1_L2H2` (active `U_3` controlled uniformly), and
   `step35_25D_arbitrarily_large_data_full_global_regularity_and_stability_budget` (`I_U`).
3. **Full 3D Perturbation Stability Around Large 2.5D & Genuinely 3D Large-Critical Witness (Theorems 7–10)**:
   `step35_3D_perturbation_enstrophy_differential_inequality`,
   `step35_3D_perturbation_global_stability_around_large_25D` (continuity bootstrap
   `Ω_w(0) e^{I_U} < π⁴ ν² / 144`),
   `step35_3D_perturbation_exponential_decay_and_L2_convergence` (unconditional weak–strong
   `L²` decay `(4/(π⁴ν)) Pint - 4π² ν T` and uniqueness), and
   `step35_genuinely_3D_large_critical_norm_witness_global_regularity` (explicit genuinely 3D
   witness breaking `‖u(0)‖_{χ⁻¹} > max(B, ν)` and all Step 30–34 thresholds simultaneously).

`probabilistic_structural` (standard Lean classical axioms only; 0 `sorryAx`, 0 custom axioms;
global regularity for arbitrary large data `Ω_w(0) e^{I_U} ≥ π⁴ ν² / 144` far from both small
critical norms and globally regular base flows remains the open Clay Millennium frontier).
-/

@[expose] public section

noncomputable section

open scoped ENNReal ComplexConjugate InnerProductSpace Topology
open Filter Topology

namespace NavierStokesContinuum

/-! ### Public Definitions -/

/-- Exact 2.5D (`k_2 = 0`, invariant under 3D Navier–Stokes with active `U_3`) subspace
predicate: all modes with nonzero vertical wavenumber vanish identically. -/
def Is25DFourierField (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) : Prop :=
  ∀ k ∈ K, k 2 ≠ 0 → ∀ r : Fin 3, u k r = 0

/-- Horizontal enstrophy proxy `Ω_h(t) = ∑_{k ∈ K} 4π² |k|² (|u_{k,0}(t)|² + |u_{k,1}(t)|²)`. -/
def galerkinHorizEnstrophy (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) * (‖u t k 0‖ ^ 2 + ‖u t k 1‖ ^ 2)

/-- Vertical-component enstrophy proxy `Ω_3(t) = ∑_{k ∈ K} 4π² |k|² |u_{k,2}(t)|²`. -/
def galerkinVertEnstrophy (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) * ‖u t k 2‖ ^ 2

/-- Horizontal palinstrophy `P_h(t) = ∑_{k ∈ K} 16π⁴ |k|⁴ (|u_{k,0}(t)|² + |u_{k,1}(t)|²)`. -/
def galerkinHorizPalinstrophy (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  ∑ k ∈ K, 16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2 * (‖u t k 0‖ ^ 2 + ‖u t k 1‖ ^ 2)

/-- Vertical-component palinstrophy `P_3(t) = ∑_{k ∈ K} 16π⁴ |k|⁴ |u_{k,2}(t)|²`. -/
def galerkinVertPalinstrophy (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  ∑ k ∈ K, 16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2 * ‖u t k 2‖ ^ 2

/-- Trilinear advection enstrophy pairing `B(a, b, c) = ∑_{k ∈ K} 4π² |k|² Re ⟪c_k, (a·∇b)_k⟫`. -/
def bilinearEnstrophyPairing (K : Finset (Fin 3 → ℤ))
    (a b c : (Fin 3 → ℤ) → Fin 3 → ℂ) : ℝ :=
  ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) *
    ∑ r : Fin 3, (star (c k r) * galerkinAdvection K a b k r).re

/-- Total 3D Fourier helicity `H(u) = ∑_{k ∈ K} Re ⟪u_k, ω_k⟫`. -/
def galerkinHelicity (K : Finset (Fin 3 → ℤ)) (u : (Fin 3 → ℤ) → Fin 3 → ℂ) : ℝ :=
  ∑ k ∈ K, ∑ r : Fin 3, (star (u k r) * fourierVort3 k (u k) r).re

/-- Explicit 3D perturbation Gronwall amplification budget `I_U` around a 2.5D base flow. -/
def galerkinPerturbAmpFactor (ν E0 Ωh0 Ω30 : ℝ) : ℝ :=
  let Bh : ℝ := 2 / (Real.pi ^ 4 * ν ^ 2) * Ωh0
  let Ωmax : ℝ := Ωh0 + Ω30 * Real.exp Bh
  let Pint : ℝ := Ωh0 / (2 * ν) + (Ω30 / ν) * (1 + Bh * Real.exp Bh)
  (12 / (Real.pi ^ 4 * ν)) * Pint + (54 / ν ^ 4) * Ωmax * E0

/-! ### Private Arithmetic, Lattice, & Calculus Helpers -/

private lemma vecNorm3C_nonneg35 (v : Fin 3 → ℂ) : 0 ≤ vecNorm3C v :=
  Real.sqrt_nonneg _

private lemma normSq3R_kVec_ge_one35 {k : Fin 3 → ℤ} (hk : k ≠ 0) :
    (1 : ℝ) ≤ normSq3R (kVec k) := by
  have hex : ∃ r : Fin 3, k r ≠ 0 := by
    by_contra hall
    push Not at hall
    exact hk (funext hall)
  rcases hex with ⟨r, hr⟩
  have hr2 : (1 : ℝ) ≤ (kVec k r) ^ 2 := by
    unfold kVec
    have h1 : (1 : ℤ) ≤ (k r) ^ 2 := by
      have hpos : 0 < (k r) ^ 2 := sq_pos_of_ne_zero hr
      omega
    exact_mod_cast h1
  have hsum : normSq3R (kVec k) = ∑ j : Fin 3, (kVec k j) ^ 2 := by
    unfold normSq3R dot3R; simp only [sq]
  rw [hsum]
  exact le_trans hr2 (Finset.single_le_sum (fun j _ => sq_nonneg (kVec k j)) (Finset.mem_univ r))

private lemma galerkinEnstrophy_nonneg35 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : 0 ≤ galerkinEnstrophy K u t := by
  unfold galerkinEnstrophy
  exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

private lemma galerkinPalinstrophy_nonneg35 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : 0 ≤ galerkinPalinstrophy K u t := by
  unfold galerkinPalinstrophy
  exact Finset.sum_nonneg fun _ _ =>
    mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)

private lemma galerkinWienerNorm_nonneg35 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : 0 ≤ galerkinWienerNorm K u t := by
  unfold galerkinWienerNorm
  exact Finset.sum_nonneg fun _ _ => vecNorm3C_nonneg35 _

private lemma galerkinEnergy_nonneg35 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : 0 ≤ galerkinEnergy K u t := by
  unfold galerkinEnergy
  exact mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ =>
    Finset.sum_nonneg fun _ _ => sq_nonneg _)

private lemma galerkinHorizEnstrophy_nonneg35 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : 0 ≤ galerkinHorizEnstrophy K u t := by
  unfold galerkinHorizEnstrophy
  exact Finset.sum_nonneg fun _ _ =>
    mul_nonneg (mul_nonneg (by positivity) (step27_normSq3R_nonneg _)) (by positivity)

private lemma galerkinVertEnstrophy_nonneg35 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : 0 ≤ galerkinVertEnstrophy K u t := by
  unfold galerkinVertEnstrophy
  exact Finset.sum_nonneg fun _ _ =>
    mul_nonneg (mul_nonneg (by positivity) (step27_normSq3R_nonneg _)) (sq_nonneg _)

private lemma galerkinHorizPalinstrophy_nonneg35 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : 0 ≤ galerkinHorizPalinstrophy K u t := by
  unfold galerkinHorizPalinstrophy
  exact Finset.sum_nonneg fun _ _ => mul_nonneg (by positivity) (by positivity)

private lemma galerkinVertPalinstrophy_nonneg35 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : 0 ≤ galerkinVertPalinstrophy K u t := by
  unfold galerkinVertPalinstrophy
  exact Finset.sum_nonneg fun _ _ => mul_nonneg (by positivity) (sq_nonneg _)

private lemma continuous_mode35 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    {k : Fin 3 → ℤ} (hk : k ∈ K) (r : Fin 3) :
    Continuous (fun t => u t k r) :=
  continuous_iff_continuousAt.mpr fun t => (hsol.ode t k hk r).continuousAt

private lemma continuous_wiener35 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (galerkinWienerNorm K u) := by
  unfold galerkinWienerNorm vecNorm3C
  exact continuous_finsetSum K fun k hk =>
    (continuous_finsetSum Finset.univ fun r _ =>
      (continuous_mode35 K ν u hsol hk r).norm.pow 2).sqrt

private lemma continuous_enstrophy35 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (galerkinEnstrophy K u) := by
  unfold galerkinEnstrophy fourierVort3 cross3C
  refine continuous_finsetSum K fun k hk => continuous_finsetSum Finset.univ fun r _ => ?_
  refine (Continuous.norm (Continuous.const_mul ?_ _)).pow 2
  fin_cases r <;> dsimp <;>
    first
    | exact (continuous_const.mul (continuous_mode35 K ν u hsol hk 2)).sub
        (continuous_const.mul (continuous_mode35 K ν u hsol hk 1))
    | exact (continuous_const.mul (continuous_mode35 K ν u hsol hk 0)).sub
        (continuous_const.mul (continuous_mode35 K ν u hsol hk 2))
    | exact (continuous_const.mul (continuous_mode35 K ν u hsol hk 1)).sub
        (continuous_const.mul (continuous_mode35 K ν u hsol hk 0))

private lemma continuous_palinstrophy35 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (galerkinPalinstrophy K u) := by
  unfold galerkinPalinstrophy
  exact continuous_finsetSum K fun k hk =>
    continuous_const.mul (continuous_finsetSum Finset.univ fun r _ =>
      (continuous_mode35 K ν u hsol hk r).norm.pow 2)

private lemma continuous_horizPalinstrophy35 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (galerkinHorizPalinstrophy K u) := by
  unfold galerkinHorizPalinstrophy
  exact continuous_finsetSum K fun k hk =>
    continuous_const.mul (((continuous_mode35 K ν u hsol hk 0).norm.pow 2).add
      ((continuous_mode35 K ν u hsol hk 1).norm.pow 2))

private lemma continuous_vertPalinstrophy35 (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) :
    Continuous (galerkinVertPalinstrophy K u) := by
  unfold galerkinVertPalinstrophy
  exact continuous_finsetSum K fun k hk =>
    continuous_const.mul ((continuous_mode35 K ν u hsol hk 2).norm.pow 2)

private lemma hasDerivAt_norm_sq_complex35 {f : ℝ → ℂ} {df : ℂ} {t : ℝ}
    (hf : HasDerivAt f df t) :
    HasDerivAt (fun s => ‖f s‖ ^ 2) (2 * (star (f t) * df).re) t := by
  have hre : HasDerivAt (fun s => (f s).re) df.re t :=
    Complex.reCLM.hasFDerivAt.comp_hasDerivAt t hf
  have him : HasDerivAt (fun s => (f s).im) df.im t :=
    Complex.imCLM.hasFDerivAt.comp_hasDerivAt t hf
  have hsum := (hre.fun_mul hre).fun_add (him.fun_mul him)
  have heq : (fun s => (f s).re * (f s).re + (f s).im * (f s).im) = (fun s => ‖f s‖ ^ 2) := by
    funext s; rw [Complex.sq_norm, Complex.normSq_apply]
  have hderiv :
      (df.re * (f t).re + (f t).re * df.re) + (df.im * (f t).im + (f t).im * df.im) =
        2 * (star (f t) * df).re := by
    rw [Complex.star_def, Complex.mul_re, Complex.conj_re, Complex.conj_im]; ring
  rw [heq, hderiv] at hsum
  exact hsum

private lemma re_finset_sum35 {ι : Type*} (s : Finset ι) (f : ι → ℂ) :
    (∑ i ∈ s, f i).re = ∑ i ∈ s, (f i).re := by
  classical
  induction s using Finset.induction with
  | empty => simp
  | insert a s ha ih => simp [ha, ih]

private lemma ite_sq_zero35 (P : Prop) [Decidable P] (x : ℝ) :
    (if P then x else 0) ^ 2 = if P then x ^ 2 else 0 := by
  split_ifs <;> simp

private lemma galerkinEnstrophy_time_eq_weighted_sum35 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) (hdiv : IsDivFreeOn K (u t)) :
    galerkinEnstrophy K u t =
      ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2 := by
  unfold galerkinEnstrophy
  refine Finset.sum_congr rfl fun k hk => ?_
  have hgrad := (step28_mode_enstrophy_eq_two_strain_eq_grad k (u t k) (hdiv k hk)).1
  have hv :
      ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierGrad3 k (u t k) i j‖ ^ 2 =
        4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2 := by
    simp only [Complex.sq_norm, Complex.normSq_apply, fourierGrad3, Fin.sum_univ_three,
      normSq3R, dot3R, kVec, Complex.mul_re, Complex.mul_im, Complex.ofReal_re,
      Complex.ofReal_im, Complex.intCast_re, Complex.intCast_im, Complex.I_re, Complex.I_im,
      zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
    ring
  rw [← hgrad, hv]

private lemma galerkinEnstrophy_eq_weighted_sum35 (K : Finset (Fin 3 → ℤ))
    (u : (Fin 3 → ℤ) → Fin 3 → ℂ) (hdiv : IsDivFreeOn K u) :
    galerkinEnstrophy K (fun _ => u) 0 =
      ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u k r‖ ^ 2 :=
  galerkinEnstrophy_time_eq_weighted_sum35 K (fun _ => u) 0 hdiv

private lemma galerkinEnstrophy_add_vert_horiz35 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) (hdiv : IsDivFreeOn K (u t)) :
    galerkinEnstrophy K u t =
      galerkinHorizEnstrophy K u t + galerkinVertEnstrophy K u t := by
  rw [galerkinEnstrophy_time_eq_weighted_sum35 K u t hdiv]
  unfold galerkinHorizEnstrophy galerkinVertEnstrophy
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Fin.sum_univ_three]
  ring

private lemma galerkinPalinstrophy_add_vert_horiz35 (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) :
    galerkinPalinstrophy K u t =
      galerkinHorizPalinstrophy K u t + galerkinVertPalinstrophy K u t := by
  unfold galerkinPalinstrophy galerkinHorizPalinstrophy galerkinVertPalinstrophy
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Fin.sum_univ_three]
  ring

private lemma vecNorm3C_add_sq_le35 (a b : Fin 3 → ℂ) :
    ∑ r : Fin 3, ‖a r + b r‖ ^ 2 ≤
      2 * (∑ r : Fin 3, ‖a r‖ ^ 2) + 2 * (∑ r : Fin 3, ‖b r‖ ^ 2) := by
  have hpt : ∀ r : Fin 3, ‖a r + b r‖ ^ 2 ≤ 2 * ‖a r‖ ^ 2 + 2 * ‖b r‖ ^ 2 := fun r => by
    have htri := norm_add_le (a r) (b r)
    have hsq : ‖a r + b r‖ ^ 2 ≤ (‖a r‖ + ‖b r‖) ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) htri 2
    have h2ab : (‖a r‖ + ‖b r‖) ^ 2 ≤ 2 * ‖a r‖ ^ 2 + 2 * ‖b r‖ ^ 2 := by
      nlinarith [sq_nonneg (‖a r‖ - ‖b r‖)]
    exact le_trans hsq h2ab
  calc
    ∑ r : Fin 3, ‖a r + b r‖ ^ 2 ≤ ∑ r : Fin 3, (2 * ‖a r‖ ^ 2 + 2 * ‖b r‖ ^ 2) :=
      Finset.sum_le_sum fun r _ => hpt r
    _ = 2 * (∑ r : Fin 3, ‖a r‖ ^ 2) + 2 * (∑ r : Fin 3, ‖b r‖ ^ 2) := by
      simp_rw [Finset.sum_add_distrib, ← Finset.mul_sum]

private lemma galerkinPerturbAmpFactor_nonneg35 {ν E0 Ωh0 Ω30 : ℝ}
    (hν : 0 < ν) (hE0 : 0 ≤ E0) (hΩh0 : 0 ≤ Ωh0) (hΩ30 : 0 ≤ Ω30) :
    0 ≤ galerkinPerturbAmpFactor ν E0 Ωh0 Ω30 := by
  unfold galerkinPerturbAmpFactor
  dsimp only
  positivity

private def box1_35 (m : ℕ) : Finset ℤ := Finset.Icc (-(m : ℤ)) (m : ℤ)

private lemma mem_box1_iff35 (m : ℕ) (z : ℤ) : z ∈ box1_35 m ↔ z.natAbs ≤ m := by
  unfold box1_35; rw [Finset.mem_Icc]; omega

private lemma card_box1_35 (m : ℕ) : (box1_35 m).card = 2 * m + 1 := by
  unfold box1_35; rw [Int.card_Icc]; omega

private def triadEmb35 : ℤ × ℤ × ℤ ↪ Fin 3 → ℤ where
  toFun p := ![p.1, p.2.1, p.2.2]
  inj' p q h := by
    have h0 := congr_fun h 0
    have h1 := congr_fun h 1
    have h2 := congr_fun h 2
    exact Prod.ext h0 (Prod.ext h1 h2)

private def cube3_35 (m : ℕ) : Finset (Fin 3 → ℤ) :=
  (box1_35 m ×ˢ (box1_35 m ×ˢ box1_35 m)).map triadEmb35

private lemma mem_cube3_iff35 (m : ℕ) (k : Fin 3 → ℤ) :
    k ∈ cube3_35 m ↔ shellRadius k ≤ m := by
  unfold cube3_35
  rw [Finset.mem_map]
  constructor
  · rintro ⟨⟨a, b, c⟩, habc, rfl⟩
    simp only [Finset.mem_product, mem_box1_iff35] at habc
    change max a.natAbs (max b.natAbs c.natAbs) ≤ m
    exact max_le habc.1 (max_le habc.2.1 habc.2.2)
  · intro hk
    refine ⟨(k 0, k 1, k 2), ?_, ?_⟩
    · simp only [Finset.mem_product, mem_box1_iff35]
      unfold shellRadius at hk
      exact ⟨le_trans (le_max_left _ _) hk,
        le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hk,
        le_trans (le_trans (le_max_right _ _) (le_max_right _ _)) hk⟩
    · ext i; fin_cases i <;> rfl

private lemma card_cube3_35 (m : ℕ) : (cube3_35 m).card = (2 * m + 1) ^ 3 := by
  unfold cube3_35
  rw [Finset.card_map, Finset.card_product, Finset.card_product, card_box1_35]
  ring

private def shell3_35 (m : ℕ) : Finset (Fin 3 → ℤ) :=
  cube3_35 m \ cube3_35 (m - 1)

private lemma mem_shell3_iff35 {m : ℕ} (hm : 1 ≤ m) (k : Fin 3 → ℤ) :
    k ∈ shell3_35 m ↔ shellRadius k = m := by
  unfold shell3_35
  rw [Finset.mem_sdiff, mem_cube3_iff35, mem_cube3_iff35]
  omega

private lemma card_shell3_le35 {m : ℕ} (hm : 1 ≤ m) : (shell3_35 m).card ≤ 26 * m ^ 2 := by
  have hsub : cube3_35 (m - 1) ⊆ cube3_35 m := by
    intro k hk; rw [mem_cube3_iff35] at hk ⊢; omega
  have hsdiff : (shell3_35 m).card + (cube3_35 (m - 1)).card = (cube3_35 m).card :=
    Finset.card_sdiff_add_card_eq_card hsub
  rw [card_cube3_35, card_cube3_35] at hsdiff
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : m ≠ 0)
  simp only [Nat.succ_sub_succ_eq_sub, Nat.sub_zero] at hsdiff
  nlinarith

private lemma shellRadius_eq_zero_iff35 (k : Fin 3 → ℤ) : shellRadius k = 0 ↔ k = 0 := by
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
  · intro hk; subst hk; simp

private lemma shellRadius_sq_le_normSq35 (k : Fin 3 → ℤ) :
    ((shellRadius k : ℝ) ^ 2) ≤ normSq3R (kVec k) := by
  have hi_le : ∀ i : Fin 3, ((k i).natAbs : ℝ) ^ 2 ≤ normSq3R (kVec k) := fun i => by
    have hsq_eq : ((k i).natAbs : ℝ) ^ 2 = (kVec k i) ^ 2 := by unfold kVec; simp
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

private lemma telescoping_inv_sq_one35 (N : ℕ) (hN : 1 ≤ N) :
    ∑ m ∈ Finset.Icc 1 N, (1 : ℝ) / ((m : ℝ) ^ 2) ≤ 2 := by
  have hle : ∑ m ∈ Finset.Icc 1 N, (1 : ℝ) / ((m : ℝ) ^ 2) ≤ 2 - 1 / (N : ℝ) := by
    induction N, hN using Nat.le_induction with
    | base => norm_num
    | succ n hn ih =>
      have hsplit : Finset.Icc 1 (n + 1) = insert (n + 1) (Finset.Icc 1 n) := by
        ext m; simp only [Finset.mem_Icc, Finset.mem_insert]; omega
      have hnot : n + 1 ∉ Finset.Icc 1 n := by simp only [Finset.mem_Icc]; omega
      rw [hsplit, Finset.sum_insert hnot]
      have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (by omega)
      have hstep : (1 : ℝ) / (((n + 1 : ℕ) : ℝ) ^ 2) ≤
          1 / (n : ℝ) - 1 / ((n + 1 : ℕ) : ℝ) := by
        push_cast
        rw [div_sub_div _ _ hn_pos.ne' (by positivity),
          div_le_div_iff₀ (by positivity) (mul_pos hn_pos (by positivity))]
        nlinarith
      linarith
  have hnn : (0 : ℝ) ≤ 1 / (N : ℝ) := by positivity
  linarith

private lemma telescoping_tail35 (M N : ℕ) (hM : 1 ≤ M) :
    ∑ m ∈ Finset.Icc (M + 1) N, (1 : ℝ) / ((m : ℝ) ^ 2) ≤ 1 / (M : ℝ) := by
  by_cases hN : N ≤ M
  · have hmt : Finset.Icc (M + 1) N = ∅ := by
      ext m; simp only [Finset.mem_Icc, Finset.notMem_empty, iff_false]; omega
    rw [hmt, Finset.sum_empty]
    positivity
  · have hM_lt : M + 1 ≤ N := by omega
    have hdiff : ∃ k : ℕ, N = (M + 1) + k := ⟨N - (M + 1), by omega⟩
    rcases hdiff with ⟨k, rfl⟩
    have hbound :
        ∑ m ∈ Finset.Icc (M + 1) ((M + 1) + k), (1 : ℝ) / ((m : ℝ) ^ 2) ≤
          1 / (M : ℝ) - 1 / (((M + 1 + k : ℕ) : ℝ)) := by
      induction k with
      | zero =>
        have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (by omega)
        simp only [Nat.add_zero, Finset.Icc_self, Finset.sum_singleton]
        push_cast
        rw [div_sub_div _ _ hM_pos.ne' (by positivity),
          div_le_div_iff₀ (by positivity) (mul_pos hM_pos (by positivity))]
        nlinarith
      | succ k ih =>
        have hsplit : Finset.Icc (M + 1) (M + 1 + (k + 1)) =
            insert (M + 1 + k + 1) (Finset.Icc (M + 1) (M + 1 + k)) := by
          ext m; simp only [Finset.mem_Icc, Finset.mem_insert]; omega
        have hnot : M + 1 + k + 1 ∉ Finset.Icc (M + 1) (M + 1 + k) := by
          simp only [Finset.mem_Icc]; omega
        rw [hsplit, Finset.sum_insert hnot]
        have hm_pos : (0 : ℝ) < (M : ℝ) + 1 + (k : ℝ) := by positivity
        have hstep : (1 : ℝ) / (((M + 1 + k + 1 : ℕ) : ℝ) ^ 2) ≤
            1 / ((M : ℝ) + 1 + (k : ℝ)) - 1 / ((M : ℝ) + 1 + ((k : ℝ) + 1)) := by
          push_cast
          rw [div_sub_div _ _ hm_pos.ne' (by positivity),
            div_le_div_iff₀ (by positivity) (mul_pos hm_pos (by positivity))]
          nlinarith
        have hih := ih (by omega) (by omega)
        push_cast at hstep hih ⊢
        linarith [hih, hstep]
    have hnn : (0 : ℝ) ≤ 1 / (((M + 1 + k : ℕ) : ℝ)) := by positivity
    linarith

private lemma sum_inv_mu_add_sq35 (μ : ℝ) (hμ : 0 < μ) (N : ℕ) :
    ∑ m ∈ Finset.Icc 1 N, (1 : ℝ) / (μ + (m : ℝ) ^ 2) ≤ 3 / Real.sqrt μ := by
  have hrt_pos : 0 < Real.sqrt μ := Real.sqrt_pos.mpr hμ
  by_cases hN0 : N = 0
  · subst hN0; simp; positivity
  · have hN1 : 1 ≤ N := Nat.one_le_iff_ne_zero.mpr hN0
    by_cases hsmall : Real.sqrt μ < 1
    · have hterm : ∀ m ∈ Finset.Icc 1 N,
          (1 : ℝ) / (μ + (m : ℝ) ^ 2) ≤ 1 / ((m : ℝ) ^ 2) := fun m hm => by
        have hm_pos : (0 : ℝ) < (m : ℝ) ^ 2 := by
          have : 1 ≤ m := (Finset.mem_Icc.mp hm).1
          positivity
        exact one_div_le_one_div_of_le hm_pos (by linarith [hμ.le])
      have hle2 : ∑ m ∈ Finset.Icc 1 N, (1 : ℝ) / (μ + (m : ℝ) ^ 2) ≤ 2 :=
        le_trans (Finset.sum_le_sum hterm) (telescoping_inv_sq_one35 N hN1)
      have hle3 : (2 : ℝ) ≤ 3 / Real.sqrt μ := by
        rw [le_div_iff₀ hrt_pos]
        nlinarith
      exact le_trans hle2 hle3
    · have hge1 : 1 ≤ Real.sqrt μ := le_of_not_gt hsmall
      let M : ℕ := Nat.floor (Real.sqrt μ)
      have hM1 : 1 ≤ M := Nat.floor_pos.mpr hge1
      have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (by omega)
      have hM_le : (M : ℝ) ≤ Real.sqrt μ := Nat.floor_le (Real.sqrt_nonneg _)
      have hlt_M1 : Real.sqrt μ < (M : ℝ) + 1 := Nat.lt_floor_add_one _
      have hsplit := Finset.sum_filter_add_sum_filter_not (Finset.Icc 1 N) (fun m => m ≤ M)
        (fun m => (1 : ℝ) / (μ + (m : ℝ) ^ 2))
      have hlow :
          ∑ m ∈ (Finset.Icc 1 N).filter (· ≤ M), (1 : ℝ) / (μ + (m : ℝ) ^ 2) ≤
            1 / Real.sqrt μ := by
        have hsub : (Finset.Icc 1 N).filter (· ≤ M) ⊆ Finset.Icc 1 M := fun m hm => by
          simp only [Finset.mem_filter, Finset.mem_Icc] at hm ⊢
          exact ⟨hm.1.1, hm.2⟩
        have hterm : ∀ m ∈ (Finset.Icc 1 N).filter (· ≤ M),
            (1 : ℝ) / (μ + (m : ℝ) ^ 2) ≤ 1 / μ := fun m _ =>
          one_div_le_one_div_of_le hμ (le_add_of_nonneg_right (sq_nonneg _))
        calc
          ∑ m ∈ (Finset.Icc 1 N).filter (· ≤ M), (1 : ℝ) / (μ + (m : ℝ) ^ 2)
              ≤ ∑ _m ∈ (Finset.Icc 1 N).filter (· ≤ M), (1 : ℝ) / μ := Finset.sum_le_sum hterm
          _ ≤ ∑ _m ∈ Finset.Icc 1 M, (1 : ℝ) / μ :=
              Finset.sum_le_sum_of_subset_of_nonneg hsub fun _ _ _ => by positivity
          _ = (M : ℝ) * (1 / μ) := by simp [Nat.card_Icc]
          _ ≤ Real.sqrt μ * (1 / μ) := mul_le_mul_of_nonneg_right hM_le (by positivity)
          _ = 1 / Real.sqrt μ := by
              have hsq : Real.sqrt μ * Real.sqrt μ = μ := Real.mul_self_sqrt hμ.le
              field_simp [hrt_pos.ne']
              rw [Real.sq_sqrt hμ.le]
      have hhigh :
          ∑ m ∈ (Finset.Icc 1 N).filter (fun m => ¬ m ≤ M), (1 : ℝ) / (μ + (m : ℝ) ^ 2) ≤
            2 / Real.sqrt μ := by
        have hsub : (Finset.Icc 1 N).filter (fun m => ¬ m ≤ M) ⊆ Finset.Icc (M + 1) N :=
          fun m hm => by
            simp only [Finset.mem_filter, Finset.mem_Icc] at hm ⊢
            omega
        have hterm : ∀ m ∈ (Finset.Icc 1 N).filter (fun m => ¬ m ≤ M),
            (1 : ℝ) / (μ + (m : ℝ) ^ 2) ≤ 1 / ((m : ℝ) ^ 2) := fun m hm => by
          have hm1 : M + 1 ≤ m := by simp only [Finset.mem_filter] at hm; omega
          have hm0 : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (by omega)
          have hm_pos : (0 : ℝ) < (m : ℝ) ^ 2 := by positivity
          exact one_div_le_one_div_of_le hm_pos (le_add_of_nonneg_left hμ.le)
        have h1M : 1 / (M : ℝ) ≤ 2 / Real.sqrt μ := by
          rw [div_le_div_iff₀ hM_pos hrt_pos]
          have hM_ge1 : (1 : ℝ) ≤ (M : ℝ) := by exact_mod_cast hM1
          linarith
        calc
          ∑ m ∈ (Finset.Icc 1 N).filter (fun m => ¬ m ≤ M), (1 : ℝ) / (μ + (m : ℝ) ^ 2)
              ≤ ∑ m ∈ (Finset.Icc 1 N).filter (fun m => ¬ m ≤ M), (1 : ℝ) / ((m : ℝ) ^ 2) :=
                Finset.sum_le_sum hterm
          _ ≤ ∑ m ∈ Finset.Icc (M + 1) N, (1 : ℝ) / ((m : ℝ) ^ 2) :=
              Finset.sum_le_sum_of_subset_of_nonneg hsub fun _ _ _ => by positivity
          _ ≤ 1 / (M : ℝ) := telescoping_tail35 M N hM1
          _ ≤ 2 / Real.sqrt μ := h1M
      calc
        ∑ m ∈ Finset.Icc 1 N, (1 : ℝ) / (μ + (m : ℝ) ^ 2)
            = ∑ m ∈ (Finset.Icc 1 N).filter (· ≤ M), (1 : ℝ) / (μ + (m : ℝ) ^ 2) +
                ∑ m ∈ (Finset.Icc 1 N).filter (fun m => ¬ m ≤ M), (1 : ℝ) / (μ + (m : ℝ) ^ 2) :=
              hsplit.symm
        _ ≤ 1 / Real.sqrt μ + 2 / Real.sqrt μ := add_le_add hlow hhigh
        _ = 3 / Real.sqrt μ := by ring

/-! ### Part I: 3D Agmon–Wiener Inequality & Bilinear Enstrophy Stretching (Theorems 1–2) -/

/-- **Constant-1 Sharp 3D Agmon–Wiener Inequality on `Torus3`**:
for any mean-zero (`0 ∉ K`) divergence-free field `u(t)`,
1. `(‖u(t)‖_A)^2 ≤ (39 / (2π³)) √(Ω(t) P(t))`,
2. `(‖u(t)‖_A)^2 ≤ √(Ω(t) P(t))`,
3. `(‖u(t)‖_A)^4 ≤ Ω(t) P(t)`. -/
theorem step35_agmon_wiener_3d_sharp_bound (K : Finset (Fin 3 → ℤ))
    (h0 : (0 : Fin 3 → ℤ) ∉ K) (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ)
    (t : ℝ) (hdiv : IsDivFreeOn K (u t)) :
    (galerkinWienerNorm K u t) ^ 2 ≤
        (39 / (2 * Real.pi ^ 3)) * Real.sqrt (galerkinEnstrophy K u t * galerkinPalinstrophy K u t) ∧
      (galerkinWienerNorm K u t) ^ 2 ≤
        Real.sqrt (galerkinEnstrophy K u t * galerkinPalinstrophy K u t) ∧
      (galerkinWienerNorm K u t) ^ 4 ≤
        galerkinEnstrophy K u t * galerkinPalinstrophy K u t := by
  have hpi3 : 0 < 2 * Real.pi ^ 3 := by positivity
  have hcoeff_le : 39 / (2 * Real.pi ^ 3) ≤ 1 := by
    rw [div_le_one hpi3]
    have hpi_gt : 3 < Real.pi := Real.pi_gt_three
    have hpi2 : (9 : ℝ) ≤ Real.pi ^ 2 := by nlinarith
    have hcube : (27 : ℝ) ≤ Real.pi ^ 3 := by nlinarith
    linarith
  have hΩ_nn : 0 ≤ galerkinEnstrophy K u t := galerkinEnstrophy_nonneg35 K u t
  have hP_nn : 0 ≤ galerkinPalinstrophy K u t := galerkinPalinstrophy_nonneg35 K u t
  have hp1 :
      (galerkinWienerNorm K u t) ^ 2 ≤
        (39 / (2 * Real.pi ^ 3)) * Real.sqrt (galerkinEnstrophy K u t * galerkinPalinstrophy K u t) := by
    by_cases hΩ0 : galerkinEnstrophy K u t = 0
    · have hω : galerkinEnstrophy K u t =
          ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2 :=
        galerkinEnstrophy_time_eq_weighted_sum35 K u t hdiv
      rw [hΩ0] at hω
      have hzero : ∀ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2 = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg fun _ _ =>
          mul_nonneg (mul_nonneg (by positivity) (step27_normSq3R_nonneg _))
            (Finset.sum_nonneg fun _ _ => sq_nonneg _)).mp hω.symm
      have hW0 : galerkinWienerNorm K u t = 0 := by
        unfold galerkinWienerNorm
        refine Finset.sum_eq_zero fun k hk => ?_
        have hk0 : k ≠ 0 := fun hz => h0 (hz ▸ hk)
        have hpos : 0 < 4 * Real.pi ^ 2 * normSq3R (kVec k) := by
          have := normSq3R_kVec_ge_one35 hk0
          positivity
        have hsum0 : ∑ r : Fin 3, ‖u t k r‖ ^ 2 = 0 :=
          (mul_eq_zero.mp (hzero k hk)).resolve_left hpos.ne'
        unfold vecNorm3C
        rw [hsum0, Real.sqrt_zero]
      rw [hW0, hΩ0]
      simp
    · have hΩ_pos : 0 < galerkinEnstrophy K u t := lt_of_le_of_ne hΩ_nn (Ne.symm hΩ0)
      have hpoinc := step30_poincare_palinstrophy_ge K h0 u t hdiv
      have hP_pos : 0 < galerkinPalinstrophy K u t := by
        have : 0 < 4 * Real.pi ^ 2 * galerkinEnstrophy K u t := by positivity
        linarith
      let Ω := galerkinEnstrophy K u t
      let P := galerkinPalinstrophy K u t
      let lam : ℝ := P / Ω
      have hlam_pos : 0 < lam := div_pos hP_pos hΩ_pos
      let μ : ℝ := lam / (4 * Real.pi ^ 2)
      have hμ_pos : 0 < μ := by dsimp only [μ]; positivity
      let a : (Fin 3 → ℤ) → ℝ := fun k =>
        1 / (2 * Real.pi * Real.sqrt (normSq3R (kVec k)) *
          Real.sqrt (lam + 4 * Real.pi ^ 2 * normSq3R (kVec k)))
      let b : (Fin 3 → ℤ) → ℝ := fun k =>
        2 * Real.pi * Real.sqrt (normSq3R (kVec k)) *
          Real.sqrt (lam + 4 * Real.pi ^ 2 * normSq3R (kVec k)) * vecNorm3C (u t k)
      have hab : ∀ k ∈ K, a k * b k = vecNorm3C (u t k) := fun k hk => by
        have hk0 : k ≠ 0 := fun hz => h0 (hz ▸ hk)
        have hns1 : 1 ≤ normSq3R (kVec k) := normSq3R_kVec_ge_one35 hk0
        have hden : 2 * Real.pi * Real.sqrt (normSq3R (kVec k)) *
            Real.sqrt (lam + 4 * Real.pi ^ 2 * normSq3R (kVec k)) ≠ 0 := by
          have h1 : 0 < Real.sqrt (normSq3R (kVec k)) := Real.sqrt_pos.mpr (by linarith)
          have h2 : 0 < Real.sqrt (lam + 4 * Real.pi ^ 2 * normSq3R (kVec k)) :=
            Real.sqrt_pos.mpr (by positivity)
          positivity
        dsimp only [a, b]
        rw [← mul_assoc, one_div_mul_cancel hden, one_mul]
      have hW_eq : galerkinWienerNorm K u t = ∑ k ∈ K, a k * b k := by
        unfold galerkinWienerNorm
        exact Finset.sum_congr rfl fun k hk => (hab k hk).symm
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq K a b
      rw [← hW_eq] at hcs
      have ha2_eq : ∀ k ∈ K,
          a k ^ 2 = (1 / (16 * Real.pi ^ 4)) *
            (1 / (normSq3R (kVec k) * (μ + normSq3R (kVec k)))) := fun k hk => by
        have hk0 : k ≠ 0 := fun hz => h0 (hz ▸ hk)
        have hns1 : 1 ≤ normSq3R (kVec k) := normSq3R_kVec_ge_one35 hk0
        dsimp only [a, μ]
        rw [div_pow, one_pow, mul_pow, mul_pow, mul_pow,
          Real.sq_sqrt (by linarith), Real.sq_sqrt (by positivity)]
        field_simp [Real.pi_ne_zero]
        ring
      have hlat :
          ∑ k ∈ K, 1 / (normSq3R (kVec k) * (μ + normSq3R (kVec k))) ≤
            78 / Real.sqrt μ := by
        let N : ℕ := K.sup shellRadius
        have hfib :
            ∑ k ∈ K, 1 / (normSq3R (kVec k) * (μ + normSq3R (kVec k))) =
              ∑ m ∈ Finset.Icc 1 N, ∑ k ∈ K with shellRadius k = m,
                1 / (normSq3R (kVec k) * (μ + normSq3R (kVec k))) := by
          have hmaps : ∀ k ∈ K, shellRadius k ∈ Finset.Icc 1 N := fun k hk => by
            rw [Finset.mem_Icc]
            have hle : shellRadius k ≤ N := Finset.le_sup hk
            have hk0 : k ≠ 0 := fun hz => h0 (hz ▸ hk)
            have hpos : 0 < shellRadius k :=
              Nat.pos_of_ne_zero (mt (shellRadius_eq_zero_iff35 k).mp hk0)
            exact ⟨hpos, hle⟩
          rw [Finset.sum_fiberwise_of_maps_to hmaps]
        rw [hfib]
        have hshell_bound : ∀ m ∈ Finset.Icc 1 N,
            (∑ k ∈ K with shellRadius k = m,
              1 / (normSq3R (kVec k) * (μ + normSq3R (kVec k)))) ≤
              26 / (μ + (m : ℝ) ^ 2) := fun m hm => by
          have hm1 : 1 ≤ m := (Finset.mem_Icc.mp hm).1
          have hm_pos : (0 : ℝ) < (m : ℝ) ^ 2 := by positivity
          have hsub : K.filter (fun k => shellRadius k = m) ⊆ shell3_35 m := fun k hk => by
            rw [Finset.mem_filter] at hk
            exact (mem_shell3_iff35 hm1 k).mpr hk.2
          have hterm : ∀ k ∈ K.filter (fun k => shellRadius k = m),
              1 / (normSq3R (kVec k) * (μ + normSq3R (kVec k))) ≤
                1 / ((m : ℝ) ^ 2 * (μ + (m : ℝ) ^ 2)) := fun k hk => by
            rw [Finset.mem_filter] at hk
            have hns : (m : ℝ) ^ 2 ≤ normSq3R (kVec k) := by
              simpa [hk.2] using shellRadius_sq_le_normSq35 k
            exact one_div_le_one_div_of_le (mul_pos hm_pos (by linarith [hμ_pos]))
              (mul_le_mul hns (by linarith) (by positivity) (step27_normSq3R_nonneg _))
          have hcard : ((K.filter (fun k => shellRadius k = m)).card : ℝ) ≤ 26 * (m : ℝ) ^ 2 := by
            exact_mod_cast le_trans (Finset.card_le_card hsub) (card_shell3_le35 hm1)
          calc
            ∑ k ∈ K with shellRadius k = m,
                1 / (normSq3R (kVec k) * (μ + normSq3R (kVec k)))
                ≤ ∑ k ∈ K with shellRadius k = m,
                    1 / ((m : ℝ) ^ 2 * (μ + (m : ℝ) ^ 2)) := Finset.sum_le_sum hterm
            _ = ((K.filter (fun k => shellRadius k = m)).card : ℝ) *
                  (1 / ((m : ℝ) ^ 2 * (μ + (m : ℝ) ^ 2))) := by
                rw [Finset.sum_const, nsmul_eq_mul]
            _ ≤ (26 * (m : ℝ) ^ 2) * (1 / ((m : ℝ) ^ 2 * (μ + (m : ℝ) ^ 2))) :=
                mul_le_mul_of_nonneg_right hcard (by positivity)
            _ = 26 / (μ + (m : ℝ) ^ 2) := by
                field_simp [hm_pos.ne']
        calc
          ∑ m ∈ Finset.Icc 1 N, ∑ k ∈ K with shellRadius k = m,
              1 / (normSq3R (kVec k) * (μ + normSq3R (kVec k)))
              ≤ ∑ m ∈ Finset.Icc 1 N, 26 / (μ + (m : ℝ) ^ 2) :=
                Finset.sum_le_sum hshell_bound
          _ = 26 * ∑ m ∈ Finset.Icc 1 N, (1 : ℝ) / (μ + (m : ℝ) ^ 2) := by
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun m _ => by ring
          _ ≤ 26 * (3 / Real.sqrt μ) :=
              mul_le_mul_of_nonneg_left (sum_inv_mu_add_sq35 μ hμ_pos N) (by positivity)
          _ = 78 / Real.sqrt μ := by ring
      have ha2_sum : ∑ k ∈ K, a k ^ 2 ≤ (39 / (4 * Real.pi ^ 3)) / Real.sqrt lam := by
        have hsqrt_mu : Real.sqrt μ = Real.sqrt lam / (2 * Real.pi) := by
          dsimp only [μ]
          rw [Real.sqrt_div hlam_pos.le,
            show 4 * Real.pi ^ 2 = (2 * Real.pi) ^ 2 by ring,
            Real.sqrt_sq (by positivity)]
        calc
          ∑ k ∈ K, a k ^ 2
              = ∑ k ∈ K, (1 / (16 * Real.pi ^ 4)) *
                  (1 / (normSq3R (kVec k) * (μ + normSq3R (kVec k)))) :=
                Finset.sum_congr rfl ha2_eq
          _ = (1 / (16 * Real.pi ^ 4)) *
                ∑ k ∈ K, 1 / (normSq3R (kVec k) * (μ + normSq3R (kVec k))) := by
              rw [← Finset.mul_sum]
          _ ≤ (1 / (16 * Real.pi ^ 4)) * (78 / Real.sqrt μ) :=
              mul_le_mul_of_nonneg_left hlat (by positivity)
          _ = (39 / (4 * Real.pi ^ 3)) / Real.sqrt lam := by
              rw [hsqrt_mu]
              field_simp [Real.pi_ne_zero, (Real.sqrt_pos.mpr hlam_pos).ne']
              ring
      have hb2_sum : ∑ k ∈ K, b k ^ 2 = 2 * P := by
        have hω : Ω = ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2 :=
          galerkinEnstrophy_time_eq_weighted_sum35 K u t hdiv
        have hsum_b : ∑ k ∈ K, b k ^ 2 = lam * Ω + P := by
          have hb2 : ∀ k ∈ K, b k ^ 2 =
              lam * (4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2) +
                (16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2 * ∑ r : Fin 3, ‖u t k r‖ ^ 2) :=
            fun k _ => by
              dsimp only [b]
              rw [mul_pow, mul_pow, mul_pow, mul_pow,
                Real.sq_sqrt (step27_normSq3R_nonneg _),
                Real.sq_sqrt (add_nonneg hlam_pos.le (mul_nonneg (by positivity) (step27_normSq3R_nonneg _)))]
              unfold vecNorm3C
              rw [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
              ring
          calc
            ∑ k ∈ K, b k ^ 2
                = ∑ k ∈ K, (lam * (4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2) +
                    (16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2 * ∑ r : Fin 3, ‖u t k r‖ ^ 2)) :=
                  Finset.sum_congr rfl hb2
            _ = lam * Ω + P := by
                rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← hω]
                rfl
        rw [hsum_b]
        dsimp only [lam]
        rw [div_mul_cancel₀ P hΩ_pos.ne']
        ring
      have hrhs_eq :
          ((39 / (4 * Real.pi ^ 3)) / Real.sqrt lam) * (2 * P) =
            (39 / (2 * Real.pi ^ 3)) * Real.sqrt (Ω * P) := by
        dsimp only [lam]
        rw [Real.sqrt_div hP_nn, Real.sqrt_mul hΩ_nn]
        have h1 : (2 * P) / Real.sqrt P = 2 * Real.sqrt P := by
          rw [div_eq_iff (Real.sqrt_pos.mpr hP_pos).ne', mul_assoc, Real.mul_self_sqrt hP_nn]
        calc
          ((39 / (4 * Real.pi ^ 3)) / (Real.sqrt P / Real.sqrt Ω)) * (2 * P)
              = (39 / (4 * Real.pi ^ 3)) * Real.sqrt Ω * ((2 * P) / Real.sqrt P) := by
                rw [div_div_eq_mul_div]; ring
          _ = (39 / (4 * Real.pi ^ 3)) * Real.sqrt Ω * (2 * Real.sqrt P) := by rw [h1]
          _ = (39 / (2 * Real.pi ^ 3)) * (Real.sqrt Ω * Real.sqrt P) := by ring
      have hprod_le : (∑ k ∈ K, a k ^ 2) * ∑ k ∈ K, b k ^ 2 ≤
          (39 / (2 * Real.pi ^ 3)) * Real.sqrt (Ω * P) := by
        rw [hb2_sum, ← hrhs_eq]
        exact mul_le_mul_of_nonneg_right ha2_sum (by positivity)
      exact le_trans hcs hprod_le
  have hp2 :
      (galerkinWienerNorm K u t) ^ 2 ≤
        Real.sqrt (galerkinEnstrophy K u t * galerkinPalinstrophy K u t) := by
    have hm := mul_le_mul_of_nonneg_right hcoeff_le
      (Real.sqrt_nonneg (galerkinEnstrophy K u t * galerkinPalinstrophy K u t))
    linarith
  have hp3 :
      (galerkinWienerNorm K u t) ^ 4 ≤
        galerkinEnstrophy K u t * galerkinPalinstrophy K u t := by
    have hsq := pow_le_pow_left₀ (sq_nonneg _) hp2 2
    have h4 : ((galerkinWienerNorm K u t) ^ 2) ^ 2 = (galerkinWienerNorm K u t) ^ 4 := by ring
    rwa [h4, Real.sq_sqrt (mul_nonneg hΩ_nn hP_nn)] at hsq
  exact ⟨hp1, hp2, hp3⟩

/-- **Generalized Bilinear Enstrophy Stretching & Integer-Square Young Absorption**:
for any mean-zero cutoff `K` (`0 ∉ K`), `ν > 0`, and divergence-free `b`,
1. `|B(a, b, c)| ≤ ‖a‖_A √(Ω_b) √(P_c)`,
2. `2 |B(a, b, c)| ≤ (ν/3) P_c + (3/ν) ‖a‖_A² Ω_b`,
3. `(IsDivFreeOn K a) → 2 |B(a, b, a)| ≤ (ν/3) P_a + (54/ν³) Ω_b² Ω_a`,
4. `(IsDivFreeOn K a) → Ω_a ≤ π⁴ ν² / 144 → 2 |B(a, a, a)| ≤ (ν/3) P_a`. -/
theorem step35_bilinear_enstrophy_stretching_wiener_bound (K : Finset (Fin 3 → ℤ))
    (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (a b c : (Fin 3 → ℤ) → Fin 3 → ℂ) (hdiv_b : IsDivFreeOn K b) :
    (|bilinearEnstrophyPairing K a b c| ≤
        (∑ p ∈ K, vecNorm3C (a p)) *
          Real.sqrt (galerkinEnstrophy K (fun _ => b) 0) *
          Real.sqrt (galerkinPalinstrophy K (fun _ => c) 0)) ∧
      (2 * |bilinearEnstrophyPairing K a b c| ≤
        (ν / 3) * galerkinPalinstrophy K (fun _ => c) 0 +
          (3 / ν) * (∑ p ∈ K, vecNorm3C (a p)) ^ 2 * galerkinEnstrophy K (fun _ => b) 0) ∧
      (IsDivFreeOn K a →
        2 * |bilinearEnstrophyPairing K a b a| ≤
          (ν / 3) * galerkinPalinstrophy K (fun _ => a) 0 +
            (54 / ν ^ 3) * (galerkinEnstrophy K (fun _ => b) 0) ^ 2 *
              galerkinEnstrophy K (fun _ => a) 0) ∧
      (IsDivFreeOn K a →
        galerkinEnstrophy K (fun _ => a) 0 ≤ Real.pi ^ 4 * ν ^ 2 / 144 →
        2 * |bilinearEnstrophyPairing K a a a| ≤
          (ν / 3) * galerkinPalinstrophy K (fun _ => a) 0) := by
  have hp1_gen : ∀ (x y z : (Fin 3 → ℤ) → Fin 3 → ℂ), IsDivFreeOn K y →
      |bilinearEnstrophyPairing K x y z| ≤
        (∑ p ∈ K, vecNorm3C (x p)) *
          Real.sqrt (galerkinEnstrophy K (fun _ => y) 0) *
          Real.sqrt (galerkinPalinstrophy K (fun _ => z) 0) := by
    intro x y z hdiv_y
    let Φ : (Fin 3 → ℤ) → ℝ := fun k => 4 * Real.pi ^ 2 * normSq3R (kVec k) * vecNorm3C (z k)
    let Ψ : (Fin 3 → ℤ) → ℝ := fun q => 2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (y q)
    have hcs_j : ∀ p q : Fin 3 → ℤ,
        ‖∑ j : Fin 3, x p j * ((q j : ℤ) : ℂ)‖ ≤
          vecNorm3C (x p) * Real.sqrt (normSq3R (kVec q)) := fun p q => by
      have htri : ‖∑ j : Fin 3, x p j * ((q j : ℤ) : ℂ)‖ ≤
          ∑ j : Fin 3, ‖x p j‖ * ‖((q j : ℤ) : ℂ)‖ :=
        le_trans (norm_sum_le _ _) (Finset.sum_le_sum fun j _ => by rw [norm_mul])
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
        (fun j => ‖x p j‖) (fun j => ‖((q j : ℤ) : ℂ)‖)
      have hq2 : ∑ j : Fin 3, ‖((q j : ℤ) : ℂ)‖ ^ 2 = normSq3R (kVec q) := by
        unfold normSq3R dot3R kVec
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Complex.norm_intCast, sq_abs, sq]
      rw [hq2] at hcs
      have hsqrt := Real.le_sqrt_of_sq_le hcs
      rw [Real.sqrt_mul (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hsqrt
      exact le_trans htri hsqrt
    have hcs_r : ∀ k q : Fin 3 → ℤ,
        ‖∑ r : Fin 3, star (z k r) * y q r‖ ≤ vecNorm3C (z k) * vecNorm3C (y q) := fun k q => by
      have htri : ‖∑ r : Fin 3, star (z k r) * y q r‖ ≤ ∑ r : Fin 3, ‖z k r‖ * ‖y q r‖ :=
        le_trans (norm_sum_le _ _) (Finset.sum_le_sum fun r _ => by rw [norm_mul, norm_star])
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
        (fun r => ‖z k r‖) (fun r => ‖y q r‖)
      have hsqrt := Real.le_sqrt_of_sq_le hcs
      rw [Real.sqrt_mul (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hsqrt
      exact le_trans htri hsqrt
    have hmode_le : ∀ k ∈ K,
        |4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, (star (z k r) * galerkinAdvection K x y k r).re| ≤
          Φ k * ∑ p ∈ K, ∑ q ∈ K, if p + q = k then vecNorm3C (x p) * Ψ q else 0 := fun k _ => by
      have hk_nn : 0 ≤ 4 * Real.pi ^ 2 * normSq3R (kVec k) :=
        mul_nonneg (by positivity) (step27_normSq3R_nonneg _)
      rw [abs_mul, abs_of_nonneg hk_nn]
      have hre_le :
          |∑ r : Fin 3, (star (z k r) * galerkinAdvection K x y k r).re| ≤
            ‖∑ r : Fin 3, star (z k r) * galerkinAdvection K x y k r‖ := by
        rw [← re_finset_sum35]
        exact Complex.abs_re_le_norm _
      have hrewrite :
          ∑ r : Fin 3, star (z k r) * galerkinAdvection K x y k r =
            ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
              ∑ p ∈ K, ∑ q ∈ K,
                if p + q = k then
                  (∑ j : Fin 3, x p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, star (z k r) * y q r)
                else 0 := by
        unfold galerkinAdvection
        have hstep : ∀ r : Fin 3,
            star (z k r) *
                (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                  ∑ p ∈ K, ∑ q ∈ K,
                    if p + q = k then (∑ j : Fin 3, x p j * ((q j : ℤ) : ℂ)) * y q r else 0) =
              ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                ∑ p ∈ K, ∑ q ∈ K,
                  if p + q = k then (∑ j : Fin 3, x p j * ((q j : ℤ) : ℂ)) * (star (z k r) * y q r)
                  else 0 := fun r => by
          rw [mul_left_comm]
          congr 1
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun p _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun q _ => ?_
          split_ifs <;> [ring; simp]
        simp_rw [hstep, ← Finset.mul_sum]
        congr 1
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun q _ => ?_
        by_cases hpq : p + q = k
        · simp only [hpq, ↓reduceIte, ← Finset.mul_sum]
        · simp [hpq]
      rw [hrewrite, norm_mul, norm_mul, Complex.norm_real, Real.norm_of_nonneg (by positivity),
        Complex.norm_I, mul_one] at hre_le
      have htri :
          ‖∑ p ∈ K, ∑ q ∈ K,
              if p + q = k then
                (∑ j : Fin 3, x p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, star (z k r) * y q r)
              else 0‖ ≤
            ∑ p ∈ K, ∑ q ∈ K,
              if p + q = k then
                (vecNorm3C (x p) * Real.sqrt (normSq3R (kVec q))) * (vecNorm3C (z k) * vecNorm3C (y q))
              else 0 := by
        refine le_trans (norm_sum_le _ _) (Finset.sum_le_sum fun p _ =>
          le_trans (norm_sum_le _ _) (Finset.sum_le_sum fun q _ => ?_))
        split_ifs
        · rw [norm_mul]
          exact mul_le_mul (hcs_j p q) (hcs_r k q) (norm_nonneg _)
            (mul_nonneg (vecNorm3C_nonneg35 _) (Real.sqrt_nonneg _))
        · simp
      have hprod :
          (2 * Real.pi) * ∑ p ∈ K, ∑ q ∈ K,
              (if p + q = k then
                (vecNorm3C (x p) * Real.sqrt (normSq3R (kVec q))) * (vecNorm3C (z k) * vecNorm3C (y q))
              else 0) =
            vecNorm3C (z k) * ∑ p ∈ K, ∑ q ∈ K, if p + q = k then vecNorm3C (x p) * Ψ q else 0 := by
        rw [Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun q _ => ?_
        split_ifs
        · dsimp only [Ψ]; ring
        · simp
      have hcombined := le_trans hre_le (mul_le_mul_of_nonneg_left htri (by positivity))
      rw [hprod] at hcombined
      calc
        4 * Real.pi ^ 2 * normSq3R (kVec k) *
            |∑ r : Fin 3, (star (z k r) * galerkinAdvection K x y k r).re|
            ≤ 4 * Real.pi ^ 2 * normSq3R (kVec k) *
                (vecNorm3C (z k) * ∑ p ∈ K, ∑ q ∈ K,
                  if p + q = k then vecNorm3C (x p) * Ψ q else 0) :=
              mul_le_mul_of_nonneg_left hcombined hk_nn
        _ = Φ k * ∑ p ∈ K, ∑ q ∈ K, if p + q = k then vecNorm3C (x p) * Ψ q else 0 := by
            dsimp only [Φ]; ring
    have hsum_abs :
        |bilinearEnstrophyPairing K x y z| ≤
          ∑ k ∈ K, Φ k * ∑ p ∈ K, ∑ q ∈ K, if p + q = k then vecNorm3C (x p) * Ψ q else 0 :=
      le_trans (Finset.abs_sum_le_sum_abs _ _) (Finset.sum_le_sum hmode_le)
    have hrearrange :
        (∑ k ∈ K, Φ k * ∑ p ∈ K, ∑ q ∈ K, if p + q = k then vecNorm3C (x p) * Ψ q else 0) =
          ∑ p ∈ K, vecNorm3C (x p) * ∑ q ∈ K, Ψ q * (if p + q ∈ K then Φ (p + q) else 0) := by
      have h1 : ∀ k ∈ K,
          Φ k * ∑ p ∈ K, ∑ q ∈ K, (if p + q = k then vecNorm3C (x p) * Ψ q else 0) =
            ∑ p ∈ K, ∑ q ∈ K, if p + q = k then vecNorm3C (x p) * Ψ q * Φ k else 0 := fun k _ => by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun q _ => ?_
        split_ifs <;> [ring; simp]
      rw [Finset.sum_congr rfl h1, Finset.sum_comm]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [Finset.sum_comm, Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => ?_
      have hs : (∑ k ∈ K, if p + q = k then vecNorm3C (x p) * Ψ q * Φ k else 0) =
          vecNorm3C (x p) * (Ψ q * if p + q ∈ K then Φ (p + q) else 0) := by
        by_cases hmem : p + q ∈ K
        · simp only [hmem, ↓reduceIte]
          rw [Finset.sum_eq_single (p + q)]
          · simp; ring
          · intro k _ hne; simp [Ne.symm hne]
          · intro hnm; exact absurd hmem hnm
        · simp only [hmem, ↓reduceIte, mul_zero]
          refine Finset.sum_eq_zero fun k hk => ?_
          have hne : p + q ≠ k := fun heq => hmem (heq ▸ hk)
          simp [hne]
      exact hs
    have hinner_cs : ∀ p ∈ K,
        ∑ q ∈ K, Ψ q * (if p + q ∈ K then Φ (p + q) else 0) ≤
          Real.sqrt (galerkinEnstrophy K (fun _ => y) 0) *
            Real.sqrt (galerkinPalinstrophy K (fun _ => z) 0) := fun p _ => by
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq K Ψ (fun q => if p + q ∈ K then Φ (p + q) else 0)
      have hΨ2 : ∑ q ∈ K, Ψ q ^ 2 = galerkinEnstrophy K (fun _ => y) 0 := by
        rw [galerkinEnstrophy_eq_weighted_sum35 K y hdiv_y]
        refine Finset.sum_congr rfl fun q _ => ?_
        dsimp only [Ψ]
        rw [mul_pow, mul_pow, mul_pow, Real.sq_sqrt (step27_normSq3R_nonneg _)]
        unfold vecNorm3C
        rw [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
        ring
      have hΦ2 : ∑ q ∈ K, (if p + q ∈ K then Φ (p + q) else 0) ^ 2 ≤
          galerkinPalinstrophy K (fun _ => z) 0 := by
        have hP_eq : galerkinPalinstrophy K (fun _ => z) 0 = ∑ k ∈ K, Φ k ^ 2 := by
          unfold galerkinPalinstrophy
          refine Finset.sum_congr rfl fun k _ => ?_
          dsimp only [Φ]
          rw [mul_pow]
          unfold vecNorm3C
          rw [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
          ring
        rw [hP_eq]
        have hrew : ∑ q ∈ K, (if p + q ∈ K then Φ (p + q) else 0) ^ 2 =
            ∑ q ∈ K with p + q ∈ K, Φ (p + q) ^ 2 := by
          simp_rw [ite_sq_zero35]
          rw [← Finset.sum_filter]
        rw [hrew]
        have himg : ((K.filter (fun q => p + q ∈ K)).image (p + ·)) ⊆ K := fun m hm => by
          rw [Finset.mem_image] at hm
          rcases hm with ⟨q, hq, rfl⟩
          exact (Finset.mem_filter.mp hq).2
        have hsum_img : ∑ q ∈ K with p + q ∈ K, Φ (p + q) ^ 2 =
            ∑ m ∈ (K.filter (fun q => p + q ∈ K)).image (p + ·), Φ m ^ 2 :=
          (Finset.sum_image (f := fun m => Φ m ^ 2) fun u _ v _ huv => add_left_cancel huv).symm
        rw [hsum_img]
        exact Finset.sum_le_sum_of_subset_of_nonneg himg fun _ _ _ => sq_nonneg _
      have hprod_le : (∑ q ∈ K, Ψ q ^ 2) * ∑ q ∈ K, (if p + q ∈ K then Φ (p + q) else 0) ^ 2 ≤
          galerkinEnstrophy K (fun _ => y) 0 * galerkinPalinstrophy K (fun _ => z) 0 := by
        rw [← hΨ2]
        exact mul_le_mul_of_nonneg_left hΦ2 (Finset.sum_nonneg fun _ _ => sq_nonneg _)
      have hsqrt := Real.le_sqrt_of_sq_le (le_trans hcs hprod_le)
      rwa [Real.sqrt_mul (galerkinEnstrophy_nonneg35 _ _ _)] at hsqrt
    have houter :
        ∑ p ∈ K, vecNorm3C (x p) * ∑ q ∈ K, Ψ q * (if p + q ∈ K then Φ (p + q) else 0) ≤
          (∑ p ∈ K, vecNorm3C (x p)) *
            (Real.sqrt (galerkinEnstrophy K (fun _ => y) 0) *
              Real.sqrt (galerkinPalinstrophy K (fun _ => z) 0)) := by
      rw [Finset.sum_mul]
      exact Finset.sum_le_sum fun p hp => mul_le_mul_of_nonneg_left (hinner_cs p hp) (vecNorm3C_nonneg35 _)
    linarith [hsum_abs, hrearrange, houter]
  have hp1 := hp1_gen a b c hdiv_b
  have hp2 :
      2 * |bilinearEnstrophyPairing K a b c| ≤
        (ν / 3) * galerkinPalinstrophy K (fun _ => c) 0 +
          (3 / ν) * (∑ p ∈ K, vecNorm3C (a p)) ^ 2 * galerkinEnstrophy K (fun _ => b) 0 := by
    let Wa := ∑ p ∈ K, vecNorm3C (a p)
    let Ωb := galerkinEnstrophy K (fun _ => b) 0
    let Pc := galerkinPalinstrophy K (fun _ => c) 0
    have hΩb_nn : 0 ≤ Ωb := galerkinEnstrophy_nonneg35 _ _ _
    have hPc_nn : 0 ≤ Pc := galerkinPalinstrophy_nonneg35 _ _ _
    have hsq : 0 ≤ (ν * Real.sqrt Pc - 3 * Wa * Real.sqrt Ωb) ^ 2 := sq_nonneg _
    have hexp :
        6 * ν * Wa * Real.sqrt Ωb * Real.sqrt Pc ≤ ν ^ 2 * Pc + 9 * Wa ^ 2 * Ωb := by
      nlinarith [Real.sq_sqrt hPc_nn, Real.sq_sqrt hΩb_nn]
    have hdiv :
        2 * Wa * Real.sqrt Ωb * Real.sqrt Pc ≤ (ν / 3) * Pc + (3 / ν) * Wa ^ 2 * Ωb := by
      have hm := mul_le_mul_of_nonneg_left hexp (by positivity : (0 : ℝ) ≤ 1 / (3 * ν))
      have hl : (1 / (3 * ν)) * (6 * ν * Wa * Real.sqrt Ωb * Real.sqrt Pc) =
          2 * Wa * Real.sqrt Ωb * Real.sqrt Pc := by
        field_simp [hν.ne']
        ring
      have hr : (1 / (3 * ν)) * (ν ^ 2 * Pc + 9 * Wa ^ 2 * Ωb) =
          (ν / 3) * Pc + (3 / ν) * Wa ^ 2 * Ωb := by
        field_simp [hν.ne']
        ring
      linarith
    linarith [hp1]
  refine ⟨hp1, hp2, ?_, ?_⟩
  · intro hdiv_a
    have hB := hp1_gen a b a hdiv_b
    let Wa := ∑ p ∈ K, vecNorm3C (a p)
    let Ωa := galerkinEnstrophy K (fun _ => a) 0
    let Ωb := galerkinEnstrophy K (fun _ => b) 0
    let Pa := galerkinPalinstrophy K (fun _ => a) 0
    have hΩa_nn : 0 ≤ Ωa := galerkinEnstrophy_nonneg35 _ _ _
    have hΩb_nn : 0 ≤ Ωb := galerkinEnstrophy_nonneg35 _ _ _
    have hPa_nn : 0 ≤ Pa := galerkinPalinstrophy_nonneg35 _ _ _
    have hWa_le : Wa ^ 2 ≤ Real.sqrt Ωa * Real.sqrt Pa := by
      have hag := (step35_agmon_wiener_3d_sharp_bound K h0 (fun _ => a) 0 hdiv_a).2.1
      change Wa ^ 2 ≤ Real.sqrt (Ωa * Pa) at hag
      rwa [Real.sqrt_mul hΩa_nn] at hag
    have hsq1 : 0 ≤ (ν * Real.sqrt Pa - 6 * Real.sqrt Ωb * Wa) ^ 2 := sq_nonneg _
    have hexp1 : 12 * ν * Wa * Real.sqrt Ωb * Real.sqrt Pa ≤ ν ^ 2 * Pa + 36 * Ωb * Wa ^ 2 := by
      nlinarith [Real.sq_sqrt hPa_nn, Real.sq_sqrt hΩb_nn]
    have hdiv1 :
        2 * Wa * Real.sqrt Ωb * Real.sqrt Pa ≤ (ν / 6) * Pa + (6 / ν) * Ωb * Wa ^ 2 := by
      have hm := mul_le_mul_of_nonneg_left hexp1 (by positivity : (0 : ℝ) ≤ 1 / (6 * ν))
      have hl : (1 / (6 * ν)) * (12 * ν * Wa * Real.sqrt Ωb * Real.sqrt Pa) =
          2 * Wa * Real.sqrt Ωb * Real.sqrt Pa := by
        field_simp [hν.ne']
        ring
      have hr : (1 / (6 * ν)) * (ν ^ 2 * Pa + 36 * Ωb * Wa ^ 2) =
          (ν / 6) * Pa + (6 / ν) * Ωb * Wa ^ 2 := by
        field_simp [hν.ne']
        ring
      linarith
    have hsub1 : (6 / ν) * Ωb * Wa ^ 2 ≤ (6 / ν) * Ωb * (Real.sqrt Ωa * Real.sqrt Pa) :=
      mul_le_mul_of_nonneg_left hWa_le (by positivity)
    have hsq2 : 0 ≤ (ν ^ 2 * Real.sqrt Pa - 18 * Ωb * Real.sqrt Ωa) ^ 2 := sq_nonneg _
    have hexp2 :
        36 * ν ^ 2 * Ωb * (Real.sqrt Ωa * Real.sqrt Pa) ≤ ν ^ 4 * Pa + 324 * Ωb ^ 2 * Ωa := by
      have h1 : 2 * (ν ^ 2 * Real.sqrt Pa) * (18 * Ωb * Real.sqrt Ωa) ≤
          (ν ^ 2 * Real.sqrt Pa) ^ 2 + (18 * Ωb * Real.sqrt Ωa) ^ 2 := two_mul_le_add_sq _ _
      rw [mul_pow, mul_pow, mul_pow, Real.sq_sqrt hPa_nn, Real.sq_sqrt hΩa_nn] at h1
      have hnu4 : (ν ^ 2) ^ 2 = ν ^ 4 := by ring
      rw [hnu4] at h1
      linarith [show 2 * (ν ^ 2 * Real.sqrt Pa) * (18 * Ωb * Real.sqrt Ωa) =
          36 * ν ^ 2 * Ωb * (Real.sqrt Ωa * Real.sqrt Pa) by ring,
        show ν ^ 4 * Pa + 18 ^ 2 * Ωb ^ 2 * Ωa = ν ^ 4 * Pa + 324 * Ωb ^ 2 * Ωa by ring]
    have hdiv2 :
        (6 / ν) * Ωb * (Real.sqrt Ωa * Real.sqrt Pa) ≤
          (ν / 6) * Pa + (54 / ν ^ 3) * Ωb ^ 2 * Ωa := by
      have hm := mul_le_mul_of_nonneg_left hexp2 (by positivity : (0 : ℝ) ≤ 1 / (6 * ν ^ 3))
      have hl : (1 / (6 * ν ^ 3)) * (36 * ν ^ 2 * Ωb * (Real.sqrt Ωa * Real.sqrt Pa)) =
          (6 / ν) * Ωb * (Real.sqrt Ωa * Real.sqrt Pa) := by
        field_simp [hν.ne']
        ring
      have hr : (1 / (6 * ν ^ 3)) * (ν ^ 4 * Pa + 324 * Ωb ^ 2 * Ωa) =
          (ν / 6) * Pa + (54 / ν ^ 3) * Ωb ^ 2 * Ωa := by
        field_simp [hν.ne']
        ring
      linarith
    linarith
  · intro hdiv_a hΩa_small
    have hB := hp1_gen a a a hdiv_a
    let Wa := ∑ p ∈ K, vecNorm3C (a p)
    let Ωa := galerkinEnstrophy K (fun _ => a) 0
    let Pa := galerkinPalinstrophy K (fun _ => a) 0
    have hWa_le : Wa ≤ (2 / Real.pi ^ 2) * Real.sqrt Pa := by
      simpa [Wa, Pa] using step30_galerkin_wiener_le_palinstrophy K h0 (fun _ => a) 0
    have hrtΩ : Real.sqrt Ωa ≤ Real.pi ^ 2 * ν / 12 := by
      have hsq : Ωa ≤ (Real.pi ^ 2 * ν / 12) ^ 2 := by
        calc
          Ωa ≤ Real.pi ^ 4 * ν ^ 2 / 144 := hΩa_small
          _ = (Real.pi ^ 2 * ν / 12) ^ 2 := by ring
      calc
        Real.sqrt Ωa ≤ Real.sqrt ((Real.pi ^ 2 * ν / 12) ^ 2) := Real.sqrt_le_sqrt hsq
        _ = Real.pi ^ 2 * ν / 12 := Real.sqrt_sq (by positivity)
    have hprod : Wa * Real.sqrt Ωa ≤ ((2 / Real.pi ^ 2) * Real.sqrt Pa) * (Real.pi ^ 2 * ν / 12) :=
      mul_le_mul hWa_le hrtΩ (Real.sqrt_nonneg _) (by positivity)
    have hprod2 : 2 * (Wa * Real.sqrt Ωa) * Real.sqrt Pa ≤
        2 * (((2 / Real.pi ^ 2) * Real.sqrt Pa) * (Real.pi ^ 2 * ν / 12)) * Real.sqrt Pa := by
      have hm := mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left hprod (by norm_num : (0 : ℝ) ≤ 2))
        (Real.sqrt_nonneg Pa)
      linarith
    have hsimp :
        2 * (((2 / Real.pi ^ 2) * Real.sqrt Pa) * (Real.pi ^ 2 * ν / 12)) * Real.sqrt Pa =
          (ν / 3) * Pa := by
      field_simp [Real.pi_ne_zero]
      rw [Real.sq_sqrt (galerkinPalinstrophy_nonneg35 _ _ _)]
      ring
    linarith

/-! ### Part II: 2.5D Subspace Invariance, Triad Conservation & Active `U_3` Regularity (Theorems 3–6) -/

private lemma galerkin_skew_sym35 {K : Finset (Fin 3 → ℤ)}
    (hK : IsSymmetricCutoff K) (a b c : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hreal_a : IsRealFourierField K a) (hreal_c : IsRealFourierField K c)
    (hdiv_b : IsDivFreeOn K b) :
    (∑ k ∈ K, ∑ r : Fin 3, star (a k r) * galerkinAdvection K b c k r) +
        (∑ k ∈ K, ∑ r : Fin 3, star (c k r) * galerkinAdvection K b a k r) = 0 ∧
      ∑ k ∈ K, ∑ r : Fin 3, star (a k r) * galerkinAdvection K b a k r = 0 := by
    have hfactor : ∀ (x z : (Fin 3 → ℤ) → Fin 3 → ℂ), IsRealFourierField K x →
        ∑ k ∈ K, ∑ r : Fin 3, star (x k r) * galerkinAdvection K b z k r =
          ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
            ∑ p ∈ K, ∑ q ∈ K, ∑ s ∈ K,
              if p + q + s = 0 then
                (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, x s r * z q r)
              else 0 := by
      intro x z hreal_x
      unfold galerkinAdvection
      have hstep1 :
          ∑ k ∈ K, ∑ r : Fin 3, star (x k r) *
              (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                ∑ p ∈ K, ∑ q ∈ K,
                  if p + q = k then (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) * z q r else 0) =
            ∑ k ∈ K, ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
              ∑ p ∈ K, ∑ q ∈ K,
                if p + q = k then
                  (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, star (x k r) * z q r)
                else 0 := by
        refine Finset.sum_congr rfl fun k _ => ?_
        have hr : ∀ r : Fin 3,
            star (x k r) *
                (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                  ∑ p ∈ K, ∑ q ∈ K,
                    if p + q = k then (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) * z q r else 0) =
              ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                ∑ p ∈ K, ∑ q ∈ K,
                  if p + q = k then
                    (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) * (star (x k r) * z q r)
                  else 0 := fun r => by
          rw [mul_left_comm]
          congr 1
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun p _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun q _ => ?_
          split_ifs <;> [ring; simp]
        simp_rw [hr, ← Finset.mul_sum]
        congr 1
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun q _ => ?_
        by_cases hpq : p + q = k
        · simp only [hpq, ↓reduceIte, ← Finset.mul_sum]
        · simp [hpq]
      rw [hstep1, ← Finset.mul_sum]
      congr 1
      have hneg_bij :
          (∑ k ∈ K, ∑ p ∈ K, ∑ q ∈ K,
              if p + q = k then
                (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, star (x k r) * z q r)
              else 0) =
            ∑ s ∈ K, ∑ p ∈ K, ∑ q ∈ K,
              if p + q + s = 0 then
                (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, x s r * z q r)
              else 0 := by
        refine Finset.sum_bij (fun k _ => -k) (fun k hk => hK k hk)
          (fun _ _ _ _ h => neg_inj.mp h)
          (fun s hs => ⟨-s, hK s hs, neg_neg s⟩) ?_
        intro k hk
        refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
        have heq_cond : (p + q = k) ↔ (p + q + (-k) = 0) := by
          constructor <;> intro h
          · rw [h, add_neg_cancel]
          · exact eq_of_sub_eq_zero (by simpa [sub_eq_add_neg] using h)
        by_cases hcond : p + q = k
        · simp only [hcond, add_neg_cancel, ↓reduceIte]
          refine congrArg ((∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) * ·)
            (Finset.sum_congr rfl fun r _ => ?_)
          rw [hreal_x k hk r]
        · have hcond' : ¬ (p + q + (-k) = 0) := fun hc => hcond (heq_cond.mpr hc)
          simp [hcond, hcond']
      rw [hneg_bij, Finset.sum_comm]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [Finset.sum_comm]
    have hflip :
        (∑ p ∈ K, ∑ q ∈ K, ∑ s ∈ K,
            if p + q + s = 0 then
              (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, c s r * a q r)
            else 0) =
          -(∑ p ∈ K, ∑ q ∈ K, ∑ s ∈ K,
              if p + q + s = 0 then
                (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, a s r * c q r)
              else 0) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun p hp => ?_
      rw [← Finset.sum_neg_distrib, Finset.sum_comm]
      refine Finset.sum_congr rfl fun s _ => ?_
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun q _ => ?_
      have hcomm_cond : (p + q + s = 0) ↔ (p + s + q = 0) := by rw [add_right_comm]
      by_cases hcond : p + s + q = 0
      · have hcond' : p + q + s = 0 := hcomm_cond.mpr hcond
        simp only [hcond, hcond', ↓reduceIte]
        have hsum_dot :
            (∑ j : Fin 3, b p j * ((s j : ℤ) : ℂ)) + (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) = 0 := by
          have hdivp : ∑ j : Fin 3, b p j * ((p j : ℤ) : ℂ) = 0 := by
            simpa only [mul_comm] using hdiv_b p hp
          have hzero :
              ∑ j : Fin 3, b p j * (((p j + q j + s j : ℤ) : ℂ)) = 0 := by
            refine Finset.sum_eq_zero fun j _ => ?_
            have hj : p j + q j + s j = 0 := by simpa using congr_fun hcond' j
            simp [hj]
          have hsplit :
              (∑ j : Fin 3, b p j * ((p j : ℤ) : ℂ)) +
                  (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) +
                  (∑ j : Fin 3, b p j * ((s j : ℤ) : ℂ)) =
                ∑ j : Fin 3, b p j * (((p j + q j + s j : ℤ) : ℂ)) := by
            rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun j _ => ?_
            push_cast
            ring
          rw [hzero, hdivp, zero_add, add_comm] at hsplit
          exact hsplit
        have hdot_neg :
            ∑ j : Fin 3, b p j * ((s j : ℤ) : ℂ) = -∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ) :=
          eq_neg_of_add_eq_zero_left hsum_dot
        have hdot_r : (∑ r : Fin 3, c s r * a q r) = ∑ r : Fin 3, a q r * c s r :=
          Finset.sum_congr rfl fun r _ => mul_comm _ _
        rw [hdot_neg, hdot_r]
        ring
      · have hcond' : ¬ (p + q + s = 0) := fun hc => hcond (hcomm_cond.mp hc)
        simp [hcond, hcond']
    have hsum0 :
        (∑ k ∈ K, ∑ r : Fin 3, star (a k r) * galerkinAdvection K b c k r) +
          (∑ k ∈ K, ∑ r : Fin 3, star (c k r) * galerkinAdvection K b a k r) = 0 := by
      rw [hfactor a c hreal_a, hfactor c a hreal_c, hflip]
      ring
    refine ⟨hsum0, ?_⟩
    rw [hfactor a a hreal_a]
    have hself_sum :
        (∑ p ∈ K, ∑ q ∈ K, ∑ s ∈ K,
            if p + q + s = 0 then
              (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, a s r * a q r)
            else 0) = 0 := by
      have hsame :
          (∑ p ∈ K, ∑ q ∈ K, ∑ s ∈ K,
              if p + q + s = 0 then
                (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, a s r * a q r)
              else 0) =
            -(∑ p ∈ K, ∑ q ∈ K, ∑ s ∈ K,
                if p + q + s = 0 then
                  (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, a s r * a q r)
                else 0) := by
        rw [← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun p hp => ?_
        rw [← Finset.sum_neg_distrib, Finset.sum_comm]
        refine Finset.sum_congr rfl fun s _ => ?_
        rw [← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun q _ => ?_
        have hcomm_cond : (p + q + s = 0) ↔ (p + s + q = 0) := by rw [add_right_comm]
        by_cases hcond : p + s + q = 0
        · have hcond' : p + q + s = 0 := hcomm_cond.mpr hcond
          simp only [hcond, hcond', ↓reduceIte]
          have hsum_dot :
              (∑ j : Fin 3, b p j * ((s j : ℤ) : ℂ)) + (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) = 0 := by
            have hdivp : ∑ j : Fin 3, b p j * ((p j : ℤ) : ℂ) = 0 := by
              simpa only [mul_comm] using hdiv_b p hp
            have hzero :
                ∑ j : Fin 3, b p j * (((p j + q j + s j : ℤ) : ℂ)) = 0 := by
              refine Finset.sum_eq_zero fun j _ => ?_
              have hj : p j + q j + s j = 0 := by simpa using congr_fun hcond' j
              simp [hj]
            have hsplit :
                (∑ j : Fin 3, b p j * ((p j : ℤ) : ℂ)) +
                    (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) +
                    (∑ j : Fin 3, b p j * ((s j : ℤ) : ℂ)) =
                  ∑ j : Fin 3, b p j * (((p j + q j + s j : ℤ) : ℂ)) := by
              rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl fun j _ => ?_
              push_cast; ring
            rw [hzero, hdivp, zero_add, add_comm] at hsplit
            exact hsplit
          have hdot_neg :
              ∑ j : Fin 3, b p j * ((s j : ℤ) : ℂ) = -∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ) :=
            eq_neg_of_add_eq_zero_left hsum_dot
          have hdot_r : (∑ r : Fin 3, a s r * a q r) = ∑ r : Fin 3, a q r * a s r :=
            Finset.sum_congr rfl fun r _ => mul_comm _ _
          rw [hdot_neg, hdot_r]
          ring
        · have hcond' : ¬ (p + q + s = 0) := fun hc => hcond (hcomm_cond.mp hc)
          simp [hcond, hcond']
      have h2 : (2 : ℂ) *
          (∑ p ∈ K, ∑ q ∈ K, ∑ s ∈ K,
              if p + q + s = 0 then
                (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, a s r * a q r)
              else 0) = 0 := by
        have hadd := congrArg (· + (∑ p ∈ K, ∑ q ∈ K, ∑ s ∈ K,
            if p + q + s = 0 then
              (∑ j : Fin 3, b p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, a s r * a q r)
            else 0)) hsame
        simpa [two_mul] using hadd
      exact (mul_eq_zero.mp h2).resolve_left two_ne_zero
    rw [hself_sum, mul_zero]

private lemma is25D_invariance_nonneg35 (K : Finset (Fin 3 → ℤ)) (ν : ℝ) (hν : 0 ≤ ν)
    (U : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν U)
    (h25 : Is25DFourierField K (U 0)) :
    ∀ t ≥ 0, Is25DFourierField K (U t) := by
  intro T hT
  let Ubar : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ := fun t k r => if k 2 = 0 then U t k r else 0
  let Uperp : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ := fun t k r => if k 2 ≠ 0 then U t k r else 0
  let Eperp : ℝ → ℝ := fun t => (1 / 2 : ℝ) * ∑ k ∈ K, ∑ r : Fin 3, ‖Uperp t k r‖ ^ 2
  have hreal_bar : ∀ t : ℝ, IsRealFourierField K (Ubar t) := fun t k hk r => by
    dsimp only [Ubar]
    by_cases hk2 : k 2 = 0
    · simp [hk2, hsol.realField t k hk r]
    · simp [hk2]
  have hreal_perp : ∀ t : ℝ, IsRealFourierField K (Uperp t) := fun t k hk r => by
    dsimp only [Uperp]
    by_cases hk2 : k 2 ≠ 0
    · simp [hk2, hsol.realField t k hk r]
    · simp [hk2]
  have hdiv_bar : ∀ t : ℝ, IsDivFreeOn K (Ubar t) := fun t k hk => by
    dsimp only [Ubar]
    by_cases hk2 : k 2 = 0
    · simpa [hk2] using hsol.divFree t k hk
    · simp [hk2]
  have hdiv_perp : ∀ t : ℝ, IsDivFreeOn K (Uperp t) := fun t k hk => by
    dsimp only [Uperp]
    by_cases hk2 : k 2 ≠ 0
    · simpa [hk2] using hsol.divFree t k hk
    · simp [hk2]
  have hsplit_U : ∀ t k r, U t k r = Ubar t k r + Uperp t k r := fun t k r => by
    dsimp only [Ubar, Uperp]; by_cases hk2 : k 2 = 0 <;> simp [hk2]
  let Eperp' : ℝ → ℝ := fun t =>
    -∑ k ∈ K, 4 * Real.pi ^ 2 * ν * normSq3R (kVec k) * ∑ r : Fin 3, ‖Uperp t k r‖ ^ 2 -
      ∑ k ∈ K, ∑ r : Fin 3, (star (Uperp t k r) * galerkinAdvection K (U t) (U t) k r).re
  have hderiv : ∀ t : ℝ, HasDerivAt Eperp (Eperp' t) t := fun t => by
    have hterm : ∀ k ∈ K,
        HasDerivAt (fun s => ∑ r : Fin 3, ‖Uperp s k r‖ ^ 2)
          (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ∑ r : Fin 3, ‖Uperp t k r‖ ^ 2 -
            2 * (∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (U t) (U t) k r).re) t := by
      intro k hk
      by_cases hk2 : k 2 = 0
      · have hfun0 : (fun s => ∑ r : Fin 3, ‖Uperp s k r‖ ^ 2) = fun _ => 0 := by
          funext s; simp [Uperp, hk2]
        have hrhs0 :
            -2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ∑ r : Fin 3, ‖Uperp t k r‖ ^ 2 -
                2 * (∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (U t) (U t) k r).re = 0 := by
          simp [Uperp, hk2]
        rw [hfun0, hrhs0]
        exact hasDerivAt_const t 0
      · have hfun_eq : (fun s => ∑ r : Fin 3, ‖Uperp s k r‖ ^ 2) = fun s => ∑ r : Fin 3, ‖U s k r‖ ^ 2 := by
          funext s; simp [Uperp, hk2]
        have hode := HasDerivAt.fun_sum (u := Finset.univ)
          fun r (_ : r ∈ (Finset.univ : Finset (Fin 3))) => hasDerivAt_norm_sq_complex35 (hsol.ode t k hk r)
        have hleray :
            ∑ r : Fin 3, (star (U t k r) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) r).re =
              (∑ r : Fin 3, star (U t k r) * galerkinAdvection K (U t) (U t) k r).re := by
          have h1 := step29_lerayProjMode_hermitian k (U t k) (galerkinAdvection K (U t) (U t) k)
          have h2 :
              ∑ r : Fin 3, star (lerayProjMode k (U t k) r) * galerkinAdvection K (U t) (U t) k r =
                ∑ r : Fin 3, star (U t k r) * galerkinAdvection K (U t) (U t) k r := by
            refine Finset.sum_congr rfl fun r _ => ?_
            rw [step29_lerayProjMode_fix_div_free k (U t k) (hsol.divFree t k hk) r]
          have h3 := congrArg Complex.re (h1.trans h2)
          rwa [re_finset_sum35] at h3
        have hd_eq :
            (∑ r : Fin 3, 2 * (star (U t k r) *
                (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * U t k r -
                  lerayProjMode k (galerkinAdvection K (U t) (U t) k) r)).re) =
              -2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ∑ r : Fin 3, ‖Uperp t k r‖ ^ 2 -
                2 * (∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (U t) (U t) k r).re := by
          have hsub_r : ∀ r : Fin 3,
              2 * (star (U t k r) *
                  (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * U t k r -
                    lerayProjMode k (galerkinAdvection K (U t) (U t) k) r)).re =
                -2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ‖U t k r‖ ^ 2 -
                  2 * (star (U t k r) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) r).re := by
            intro r
            have hconj : star (U t k r) * U t k r = ((‖U t k r‖ ^ 2 : ℝ) : ℂ) := by
              rw [mul_comm, Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq, Complex.ofReal_pow]
            have halg :
                star (U t k r) *
                    (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * U t k r -
                      lerayProjMode k (galerkinAdvection K (U t) (U t) k) r) =
                  -((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * ((‖U t k r‖ ^ 2 : ℝ) : ℂ) -
                    star (U t k r) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) r := by
              calc
                star (U t k r) *
                    (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * U t k r -
                      lerayProjMode k (galerkinAdvection K (U t) (U t) k) r)
                    = -((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * (star (U t k r) * U t k r) -
                        star (U t k r) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) r := by ring
                _ = _ := by rw [hconj]
            rw [halg, Complex.sub_re, neg_mul, ← Complex.ofReal_mul, Complex.neg_re, Complex.ofReal_re]
            ring
          simp_rw [hsub_r, Finset.sum_sub_distrib, ← Finset.mul_sum, hleray]
          simp [Uperp, hk2]
        rw [hfun_eq]
        exact hd_eq ▸ hode
    have hsum := (HasDerivAt.fun_sum hterm).const_mul (1 / 2 : ℝ)
    have hd_total :
        (1 / 2 : ℝ) * ∑ k ∈ K,
            (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ∑ r : Fin 3, ‖Uperp t k r‖ ^ 2 -
              2 * (∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (U t) (U t) k r).re) =
          Eperp' t := by
      dsimp only [Eperp']
      rw [Finset.sum_sub_distrib, mul_sub, Finset.mul_sum, Finset.mul_sum]
      congr 1
      · rw [← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun k _ => ?_
        ring
      · refine Finset.sum_congr rfl fun k _ => ?_
        rw [re_finset_sum35]
        ring
    exact hd_total ▸ hsum
  let g : ℝ → ℝ := fun t =>
    2 * ∑ q ∈ K, 2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (Ubar t q)
  have hmode_cont : ∀ {k}, k ∈ K → ∀ r, Continuous (fun t => U t k r) :=
    fun hk r => continuous_mode35 K ν U hsol hk r
  have hg_cont : Continuous g := by
    dsimp only [g]
    refine continuous_const.mul (continuous_finsetSum K fun q hq => ?_)
    refine continuous_const.mul ?_
    unfold vecNorm3C Ubar
    by_cases hq2 : q 2 = 0
    · simp only [hq2, ↓reduceIte]
      exact (continuous_finsetSum Finset.univ fun r _ => (hmode_cont hq r).norm.pow 2).sqrt
    · simp only [hq2, ↓reduceIte]
      exact continuous_const
  have hineq : ∀ t : ℝ, Eperp' t ≤ g t * Eperp t := fun t => by
    have hadv_split :
        ∀ k ∈ K, ∀ r : Fin 3,
          galerkinAdvection K (U t) (U t) k r =
            galerkinAdvection K (Ubar t) (Ubar t) k r +
            galerkinAdvection K (Ubar t) (Uperp t) k r +
            galerkinAdvection K (Uperp t) (Ubar t) k r +
            galerkinAdvection K (Uperp t) (Uperp t) k r := fun k _ r => by
      unfold galerkinAdvection
      have hterm : ∀ p q : Fin 3 → ℤ,
          (if p + q = k then (∑ j : Fin 3, U t p j * ((q j : ℤ) : ℂ)) * U t q r else 0) =
            (if p + q = k then (∑ j : Fin 3, Ubar t p j * ((q j : ℤ) : ℂ)) * Ubar t q r else 0) +
            (if p + q = k then (∑ j : Fin 3, Ubar t p j * ((q j : ℤ) : ℂ)) * Uperp t q r else 0) +
            (if p + q = k then (∑ j : Fin 3, Uperp t p j * ((q j : ℤ) : ℂ)) * Ubar t q r else 0) +
            (if p + q = k then (∑ j : Fin 3, Uperp t p j * ((q j : ℤ) : ℂ)) * Uperp t q r else 0) := by
        intro p q
        by_cases hpq : p + q = k
        · simp only [hpq, ↓reduceIte]
          have hdot :
              ∑ j : Fin 3, U t p j * ((q j : ℤ) : ℂ) =
                (∑ j : Fin 3, Ubar t p j * ((q j : ℤ) : ℂ)) +
                  (∑ j : Fin 3, Uperp t p j * ((q j : ℤ) : ℂ)) := by
            rw [← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [hsplit_U t p j]
            ring
          rw [hdot, hsplit_U t q r]
          ring
        · simp [hpq]
      simp_rw [hterm, Finset.sum_add_distrib]
      ring
    have hpair_split :
        (∑ k ∈ K, ∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (U t) (U t) k r) =
          (∑ k ∈ K, ∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (Ubar t) (Ubar t) k r) +
          (∑ k ∈ K, ∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (Ubar t) (Uperp t) k r) +
          (∑ k ∈ K, ∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (Uperp t) (Ubar t) k r) +
          (∑ k ∈ K, ∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (Uperp t) (Uperp t) k r) := by
      have h1 : ∀ k ∈ K,
          ∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (U t) (U t) k r =
            (∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (Ubar t) (Ubar t) k r) +
            (∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (Ubar t) (Uperp t) k r) +
            (∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (Uperp t) (Ubar t) k r) +
            (∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (Uperp t) (Uperp t) k r) := fun k hk => by
        have hr : ∀ r : Fin 3,
            star (Uperp t k r) * galerkinAdvection K (U t) (U t) k r =
              star (Uperp t k r) * galerkinAdvection K (Ubar t) (Ubar t) k r +
              star (Uperp t k r) * galerkinAdvection K (Ubar t) (Uperp t) k r +
              star (Uperp t k r) * galerkinAdvection K (Uperp t) (Ubar t) k r +
              star (Uperp t k r) * galerkinAdvection K (Uperp t) (Uperp t) k r := fun r => by
          rw [hadv_split k hk r]; ring
        simp_rw [hr, Finset.sum_add_distrib]
      rw [Finset.sum_congr rfl h1]
      simp_rw [Finset.sum_add_distrib]
    have hzero1 :
        ∑ k ∈ K, ∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (Ubar t) (Ubar t) k r = 0 := by
      refine Finset.sum_eq_zero fun k _ => Finset.sum_eq_zero fun r _ => ?_
      by_cases hk2 : k 2 = 0
      · simp [Uperp, hk2]
      · have hadv0 : galerkinAdvection K (Ubar t) (Ubar t) k r = 0 := by
          unfold galerkinAdvection Ubar
          have h0_sum :
              ∑ p ∈ K, ∑ q ∈ K,
                (if p + q = k then
                  (∑ j : Fin 3, (if p 2 = 0 then U t p j else 0) * ((q j : ℤ) : ℂ)) *
                    (if q 2 = 0 then U t q r else 0) else 0) = 0 := by
            refine Finset.sum_eq_zero fun p _ => Finset.sum_eq_zero fun q _ => ?_
            by_cases hpq : p + q = k
            · by_cases hp2 : p 2 = 0
              · by_cases hq2 : q 2 = 0
                · have hk_zero : k 2 = 0 := by
                    have h := congr_fun hpq 2
                    change p 2 + q 2 = k 2 at h
                    omega
                  exact absurd hk_zero hk2
                · simp [hpq, hp2, hq2]
              · simp [hpq, hp2]
            · simp [hpq]
          rw [h0_sum, mul_zero]
        rw [hadv0, mul_zero]
    have hzero2 :
        ∑ k ∈ K, ∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (Ubar t) (Uperp t) k r = 0 :=
      (galerkin_skew_sym35 hsol.symK (Uperp t) (Ubar t) (Uperp t) (hreal_perp t) (hreal_perp t) (hdiv_bar t)).2
    have hzero4 :
        ∑ k ∈ K, ∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (Uperp t) (Uperp t) k r = 0 :=
      (galerkin_skew_sym35 hsol.symK (Uperp t) (Uperp t) (Uperp t) (hreal_perp t) (hreal_perp t) (hdiv_perp t)).2
    have hE_re :
        (∑ k ∈ K, ∑ r : Fin 3, (star (Uperp t k r) * galerkinAdvection K (U t) (U t) k r).re) =
          (∑ k ∈ K, ∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (Uperp t) (Ubar t) k r).re := by
      have hre1 :
          (∑ k ∈ K, ∑ r : Fin 3, (star (Uperp t k r) * galerkinAdvection K (U t) (U t) k r).re) =
            (∑ k ∈ K, ∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (U t) (U t) k r).re := by
        rw [re_finset_sum35]
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [re_finset_sum35]
      rw [hre1, hpair_split, hzero1, hzero2, hzero4]
      simp
    have hbound :
        ‖∑ k ∈ K, ∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (Uperp t) (Ubar t) k r‖ ≤
          g t * Eperp t := by
      have hrewrite :
          ∑ k ∈ K, ∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (Uperp t) (Ubar t) k r =
            ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
              ∑ q ∈ K, ∑ p ∈ K,
                if p + q ∈ K then
                  (∑ j : Fin 3, Uperp t p j * ((q j : ℤ) : ℂ)) *
                    (∑ r : Fin 3, star (Uperp t (p + q) r) * Ubar t q r)
                else 0 := by
        unfold galerkinAdvection
        have hstep1 :
            ∑ k ∈ K, ∑ r : Fin 3, star (Uperp t k r) *
                (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                  ∑ p ∈ K, ∑ q ∈ K,
                    if p + q = k then (∑ j : Fin 3, Uperp t p j * ((q j : ℤ) : ℂ)) * Ubar t q r
                    else 0) =
              ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                ∑ k ∈ K, ∑ p ∈ K, ∑ q ∈ K,
                  if p + q = k then
                    (∑ j : Fin 3, Uperp t p j * ((q j : ℤ) : ℂ)) *
                      (∑ r : Fin 3, star (Uperp t k r) * Ubar t q r)
                  else 0 := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun k _ => ?_
          have hr : ∀ r : Fin 3,
              star (Uperp t k r) *
                  (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                    ∑ p ∈ K, ∑ q ∈ K,
                      if p + q = k then (∑ j : Fin 3, Uperp t p j * ((q j : ℤ) : ℂ)) * Ubar t q r
                      else 0) =
                ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                  ∑ p ∈ K, ∑ q ∈ K,
                    if p + q = k then
                      (∑ j : Fin 3, Uperp t p j * ((q j : ℤ) : ℂ)) * (star (Uperp t k r) * Ubar t q r)
                    else 0 := fun r => by
            rw [mul_left_comm]
            congr 1
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun p _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun q _ => ?_
            split_ifs <;> [ring; simp]
          simp_rw [hr, ← Finset.mul_sum]
          congr 1
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun p _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun q _ => ?_
          by_cases hpq : p + q = k
          · simp only [hpq, ↓reduceIte, ← Finset.mul_sum]
          · simp [hpq]
        rw [hstep1]
        congr 1
        rw [Finset.sum_comm]
        have hswap :
            (∑ p ∈ K, ∑ k ∈ K, ∑ q ∈ K,
                if p + q = k then
                  (∑ j : Fin 3, Uperp t p j * ((q j : ℤ) : ℂ)) *
                    (∑ r : Fin 3, star (Uperp t k r) * Ubar t q r)
                else 0) =
              ∑ p ∈ K, ∑ q ∈ K,
                if p + q ∈ K then
                  (∑ j : Fin 3, Uperp t p j * ((q j : ℤ) : ℂ)) *
                    (∑ r : Fin 3, star (Uperp t (p + q) r) * Ubar t q r)
                else 0 := by
          refine Finset.sum_congr rfl fun p _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun q _ => ?_
          by_cases hmem : p + q ∈ K
          · simp only [hmem, ↓reduceIte]
            rw [Finset.sum_eq_single (p + q)]
            · simp
            · intro k _ hne; simp [Ne.symm hne]
            · intro hnm; exact absurd hmem hnm
          · simp only [hmem, ↓reduceIte]
            refine Finset.sum_eq_zero fun k hk => ?_
            have hne : p + q ≠ k := fun heq => hmem (heq ▸ hk)
            simp [hne]
        rw [hswap, Finset.sum_comm]
      rw [hrewrite, norm_mul, norm_mul, Complex.norm_real, Real.norm_of_nonneg (by positivity),
        Complex.norm_I, mul_one]
      have hcs_j : ∀ p q : Fin 3 → ℤ,
          ‖∑ j : Fin 3, Uperp t p j * ((q j : ℤ) : ℂ)‖ ≤
            vecNorm3C (Uperp t p) * Real.sqrt (normSq3R (kVec q)) := fun p q => by
        have htri : ‖∑ j : Fin 3, Uperp t p j * ((q j : ℤ) : ℂ)‖ ≤
            ∑ j : Fin 3, ‖Uperp t p j‖ * ‖((q j : ℤ) : ℂ)‖ :=
          le_trans (norm_sum_le _ _) (Finset.sum_le_sum fun j _ => by rw [norm_mul])
        have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
          (fun j => ‖Uperp t p j‖) (fun j => ‖((q j : ℤ) : ℂ)‖)
        have hq2 : ∑ j : Fin 3, ‖((q j : ℤ) : ℂ)‖ ^ 2 = normSq3R (kVec q) := by
          unfold normSq3R dot3R kVec
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [Complex.norm_intCast, sq_abs, sq]
        rw [hq2] at hcs
        have hsqrt := Real.le_sqrt_of_sq_le hcs
        rw [Real.sqrt_mul (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hsqrt
        exact le_trans htri hsqrt
      have hcs_r : ∀ k q : Fin 3 → ℤ,
          ‖∑ r : Fin 3, star (Uperp t k r) * Ubar t q r‖ ≤ vecNorm3C (Uperp t k) * vecNorm3C (Ubar t q) :=
        fun k q => by
        have htri : ‖∑ r : Fin 3, star (Uperp t k r) * Ubar t q r‖ ≤
            ∑ r : Fin 3, ‖Uperp t k r‖ * ‖Ubar t q r‖ :=
          le_trans (norm_sum_le _ _) (Finset.sum_le_sum fun r _ => by rw [norm_mul, norm_star])
        have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
          (fun r => ‖Uperp t k r‖) (fun r => ‖Ubar t q r‖)
        have hsqrt := Real.le_sqrt_of_sq_le hcs
        rw [Real.sqrt_mul (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hsqrt
        exact le_trans htri hsqrt
      have hinner_q : ∀ q ∈ K,
          ‖∑ p ∈ K, if p + q ∈ K then
              (∑ j : Fin 3, Uperp t p j * ((q j : ℤ) : ℂ)) *
                (∑ r : Fin 3, star (Uperp t (p + q) r) * Ubar t q r)
            else 0‖ ≤
            Real.sqrt (normSq3R (kVec q)) * vecNorm3C (Ubar t q) * (2 * Eperp t) := fun q _ => by
        have htri :
            ‖∑ p ∈ K, if p + q ∈ K then
                (∑ j : Fin 3, Uperp t p j * ((q j : ℤ) : ℂ)) *
                  (∑ r : Fin 3, star (Uperp t (p + q) r) * Ubar t q r)
              else 0‖ ≤
              ∑ p ∈ K,
                if p + q ∈ K then
                  Real.sqrt (normSq3R (kVec q)) * vecNorm3C (Ubar t q) *
                    (vecNorm3C (Uperp t p) * vecNorm3C (Uperp t (p + q)))
                else 0 := by
          refine le_trans (norm_sum_le _ _) (Finset.sum_le_sum fun p _ => ?_)
          split_ifs
          · rw [norm_mul]
            have hm := mul_le_mul (hcs_j p q) (hcs_r (p + q) q) (norm_nonneg _)
              (mul_nonneg (vecNorm3C_nonneg35 _) (Real.sqrt_nonneg _))
            exact le_trans hm (le_of_eq (by ring))
          · simp
        have hpull :
            (∑ p ∈ K,
                if p + q ∈ K then
                  Real.sqrt (normSq3R (kVec q)) * vecNorm3C (Ubar t q) *
                    (vecNorm3C (Uperp t p) * vecNorm3C (Uperp t (p + q)))
                else 0) =
              Real.sqrt (normSq3R (kVec q)) * vecNorm3C (Ubar t q) *
                ∑ p ∈ K, vecNorm3C (Uperp t p) * (if p + q ∈ K then vecNorm3C (Uperp t (p + q)) else 0) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun p _ => ?_
          split_ifs <;> [ring; simp]
        have hcs_p := Finset.sum_mul_sq_le_sq_mul_sq K
          (fun p => vecNorm3C (Uperp t p))
          (fun p => if p + q ∈ K then vecNorm3C (Uperp t (p + q)) else 0)
        have hL2 : ∑ p ∈ K, vecNorm3C (Uperp t p) ^ 2 = 2 * Eperp t := by
          dsimp only [Eperp]
          have h1 : ∀ p ∈ K, vecNorm3C (Uperp t p) ^ 2 = ∑ r : Fin 3, ‖Uperp t p r‖ ^ 2 := fun p _ => by
            unfold vecNorm3C
            exact Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
          rw [Finset.sum_congr rfl h1]
          ring
        have hshift :
            ∑ p ∈ K, (if p + q ∈ K then vecNorm3C (Uperp t (p + q)) else 0) ^ 2 ≤ 2 * Eperp t := by
          rw [← hL2]
          have hrew : ∑ p ∈ K, (if p + q ∈ K then vecNorm3C (Uperp t (p + q)) else 0) ^ 2 =
              ∑ p ∈ K with p + q ∈ K, vecNorm3C (Uperp t (p + q)) ^ 2 := by
            simp_rw [ite_sq_zero35]
            rw [← Finset.sum_filter]
          rw [hrew]
          have himg : ((K.filter (fun p => p + q ∈ K)).image (· + q)) ⊆ K := fun m hm => by
            rw [Finset.mem_image] at hm
            rcases hm with ⟨p, hp, rfl⟩
            exact (Finset.mem_filter.mp hp).2
          have hsum_img : ∑ p ∈ K with p + q ∈ K, vecNorm3C (Uperp t (p + q)) ^ 2 =
              ∑ m ∈ (K.filter (fun p => p + q ∈ K)).image (· + q), vecNorm3C (Uperp t m) ^ 2 :=
            (Finset.sum_image (f := fun m => vecNorm3C (Uperp t m) ^ 2)
              fun u _ v _ huv => add_right_cancel huv).symm
          rw [hsum_img]
          exact Finset.sum_le_sum_of_subset_of_nonneg himg fun _ _ _ => sq_nonneg _
        have hprod_le :
            (∑ p ∈ K, vecNorm3C (Uperp t p) ^ 2) *
                ∑ p ∈ K, (if p + q ∈ K then vecNorm3C (Uperp t (p + q)) else 0) ^ 2 ≤
              (2 * Eperp t) ^ 2 := by
          rw [hL2, sq]
          exact mul_le_mul_of_nonneg_left hshift (by positivity)
        have hsum_nn : 0 ≤ ∑ p ∈ K, vecNorm3C (Uperp t p) *
            (if p + q ∈ K then vecNorm3C (Uperp t (p + q)) else 0) :=
          Finset.sum_nonneg fun _ _ => mul_nonneg (vecNorm3C_nonneg35 _) (by split_ifs <;> [exact vecNorm3C_nonneg35 _; exact le_rfl])
        have hle_2E :
            ∑ p ∈ K, vecNorm3C (Uperp t p) * (if p + q ∈ K then vecNorm3C (Uperp t (p + q)) else 0) ≤
              2 * Eperp t := by
          have hsq := le_trans hcs_p hprod_le
          have hs := Real.le_sqrt_of_sq_le hsq
          rwa [Real.sqrt_sq (by dsimp only [Eperp]; positivity)] at hs
        have hfin := mul_le_mul_of_nonneg_left hle_2E
          (mul_nonneg (Real.sqrt_nonneg (normSq3R (kVec q))) (vecNorm3C_nonneg35 (Ubar t q)))
        exact le_trans htri (le_trans (le_of_eq hpull) hfin)
      have htot := le_trans (norm_sum_le _ _) (Finset.sum_le_sum hinner_q)
      have hm := mul_le_mul_of_nonneg_left htot (by positivity : (0 : ℝ) ≤ 2 * Real.pi)
      have hgt :
          (2 * Real.pi) * ∑ q ∈ K, Real.sqrt (normSq3R (kVec q)) * vecNorm3C (Ubar t q) * (2 * Eperp t) =
            g t * Eperp t := by
        dsimp only [g]
        rw [Finset.mul_sum, mul_assoc, Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl fun q _ => ?_
        ring
      linarith
    have hvisc_nn : 0 ≤ ∑ k ∈ K, 4 * Real.pi ^ 2 * ν * normSq3R (kVec k) * ∑ r : Fin 3, ‖Uperp t k r‖ ^ 2 :=
      Finset.sum_nonneg fun _ _ =>
        mul_nonneg (mul_nonneg (by positivity) (step27_normSq3R_nonneg _))
          (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    have hneg_le := le_trans (neg_le_abs _) (Complex.abs_re_le_norm
      (∑ k ∈ K, ∑ r : Fin 3, star (Uperp t k r) * galerkinAdvection K (Uperp t) (Ubar t) k r))
    dsimp only [Eperp']
    rw [hE_re]
    linarith [hbound, hvisc_nn, hneg_le]
  have hE0 : Eperp 0 = 0 := by
    dsimp only [Eperp]
    refine mul_eq_zero_of_right _ (Finset.sum_eq_zero fun k hk => Finset.sum_eq_zero fun r _ => ?_)
    dsimp only [Uperp]
    by_cases hk2 : k 2 ≠ 0
    · simp [hk2, h25 k hk hk2 r]
    · simp [hk2]
  have hgron := step29_smooth_gronwall_bound hT Eperp Eperp' g hg_cont
    (fun t _ => hderiv t) (fun t _ => hineq t)
  rw [hE0, zero_mul] at hgron
  have hE_nn : 0 ≤ Eperp T := by
    dsimp only [Eperp]
    exact mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ =>
      Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hE_eq0 : Eperp T = 0 := le_antisymm hgron hE_nn
  intro k hk hk2 r
  dsimp only [Eperp] at hE_eq0
  have hsum0 : ∑ k ∈ K, ∑ r : Fin 3, ‖Uperp T k r‖ ^ 2 = 0 :=
    (mul_eq_zero.mp hE_eq0).resolve_left (by norm_num)
  have hk_zero : ∑ r : Fin 3, ‖Uperp T k r‖ ^ 2 = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _).mp
      hsum0 k hk
  have hr_zero : ‖Uperp T k r‖ ^ 2 = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp hk_zero r (Finset.mem_univ r)
  have hperp0 : Uperp T k r = 0 := norm_eq_zero.mp (sq_eq_zero_iff.mp hr_zero)
  simpa [Uperp, hk2] using hperp0

/-- **Generalized Bilinear Advection Skew-Symmetry & Exact Dynamic 2.5D Invariance**:
1. For any symmetric cutoff `K`, real fields `a, c`, and divergence-free `b`,
   `∑_k ⟪a_k, (b·∇c)_k⟫ + ∑_k ⟪c_k, (b·∇a)_k⟫ = 0` and `∑_k ⟪a_k, (b·∇a)_k⟫ = 0`.
2. For any symmetric `K`, `ν > 0`, and `IsGalerkinNSSolution K ν U`, if `Is25DFourierField K (U 0)`,
   then `∀ t ≥ 0, Is25DFourierField K (U t)`. -/
theorem step35_galerkin_advection_bilinear_skew_and_25D_invariance :
    (∀ (K : Finset (Fin 3 → ℤ)) (_hK : IsSymmetricCutoff K)
        (a b c : (Fin 3 → ℤ) → Fin 3 → ℂ)
        (_hreal_a : IsRealFourierField K a) (_hreal_c : IsRealFourierField K c)
        (_hdiv_b : IsDivFreeOn K b),
      (∑ k ∈ K, ∑ r : Fin 3, star (a k r) * galerkinAdvection K b c k r) +
          (∑ k ∈ K, ∑ r : Fin 3, star (c k r) * galerkinAdvection K b a k r) = 0 ∧
        ∑ k ∈ K, ∑ r : Fin 3, star (a k r) * galerkinAdvection K b a k r = 0) ∧
    (∀ (K : Finset (Fin 3 → ℤ)) (ν : ℝ) (_hν : 0 < ν)
        (U : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (_hsol : IsGalerkinNSSolution K ν U),
      Is25DFourierField K (U 0) → ∀ t ≥ 0, Is25DFourierField K (U t)) :=
  ⟨fun _ hK a b c ha hc hb => galerkin_skew_sym35 hK a b c ha hc hb,
    fun K ν hν U hsol h25 => is25D_invariance_nonneg35 K ν hν.le U hsol h25⟩

/-- **Exact 2.5D Horizontal Enstrophy Conservation Identity**:
1. Triad-by-triad `S_3` 2D cancellation: for symmetric `K` (`0 ∉ K`), real divergence-free 2.5D `U`,
   `∑_{k ∈ K} 4π² |k|² ∑_{r ∈ {0,1}} Re (star (U k r) * P(k)(adv(U, U))_k r) = 0`.
2. For any `IsGalerkinNSSolution K ν U` with `Is25DFourierField K (U 0)` and any `T ≥ 0`,
   `Ω_h(T) + 2ν ∫_0^T P_h(t) dt = Ω_h(0)`, `Ω_h(T) ≤ Ω_h(0)`, and `2ν ∫_0^T P_h(t) dt ≤ Ω_h(0)`. -/
theorem step35_25D_exact_horizontal_enstrophy_conservation_identity :
    (∀ (K : Finset (Fin 3 → ℤ)) (_hK : IsSymmetricCutoff K) (_h0 : (0 : Fin 3 → ℤ) ∉ K)
        (U : (Fin 3 → ℤ) → Fin 3 → ℂ)
        (_hreal : IsRealFourierField K U) (_hdiv : IsDivFreeOn K U) (_h25 : Is25DFourierField K U),
      ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) *
        ((star (U k 0) * lerayProjMode k (galerkinAdvection K U U k) 0).re +
          (star (U k 1) * lerayProjMode k (galerkinAdvection K U U k) 1).re) = 0) ∧
    (∀ (K : Finset (Fin 3 → ℤ)) (_h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (_hν : 0 ≤ ν)
        (U : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (_hsol : IsGalerkinNSSolution K ν U)
        (_h25 : Is25DFourierField K (U 0)) {T : ℝ} (_hT : 0 ≤ T),
      (galerkinHorizEnstrophy K U T + 2 * ν * ∫ t in (0 : ℝ)..T, galerkinHorizPalinstrophy K U t =
          galerkinHorizEnstrophy K U 0) ∧
        (galerkinHorizEnstrophy K U T ≤ galerkinHorizEnstrophy K U 0) ∧
        (2 * ν * ∫ t in (0 : ℝ)..T, galerkinHorizPalinstrophy K U t ≤ galerkinHorizEnstrophy K U 0)) := by
  have htriad :
      ∀ (K : Finset (Fin 3 → ℤ)) (_hK : IsSymmetricCutoff K) (_h0 : (0 : Fin 3 → ℤ) ∉ K)
        (U : (Fin 3 → ℤ) → Fin 3 → ℂ)
        (_hreal : IsRealFourierField K U) (_hdiv : IsDivFreeOn K U) (_h25 : Is25DFourierField K U),
      ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) *
        ((star (U k 0) * lerayProjMode k (galerkinAdvection K U U k) 0).re +
          (star (U k 1) * lerayProjMode k (galerkinAdvection K U U k) 1).re) = 0 := by
    intro K hK h0 U hreal hdiv h25
    let Uh : (Fin 3 → ℤ) → Fin 3 → ℂ := fun k r => if r = 2 then 0 else U k r
    have hdiv_h : IsDivFreeOn K Uh := fun k hk => by
      dsimp only [Uh]
      rw [Fin.sum_univ_three]
      simp only [Fin.isValue, Fin.reduceEq, ↓reduceIte, mul_zero, add_zero]
      by_cases hk2 : k 2 = 0
      · have hd := hdiv k hk
        rw [Fin.sum_univ_three] at hd
        simpa [hk2] using hd
      · simp [h25 k hk hk2 0, h25 k hk hk2 1]
    have hleray_drop : ∀ k ∈ K,
        (star (U k 0) * lerayProjMode k (galerkinAdvection K U U k) 0).re +
          (star (U k 1) * lerayProjMode k (galerkinAdvection K U U k) 1).re =
          (star (Uh k 0) * galerkinAdvection K U U k 0 +
            star (Uh k 1) * galerkinAdvection K U U k 1).re := fun k hk => by
      have hsum_h :
          (star (U k 0) * lerayProjMode k (galerkinAdvection K U U k) 0 +
            star (U k 1) * lerayProjMode k (galerkinAdvection K U U k) 1) =
            ∑ r : Fin 3, star (Uh k r) * lerayProjMode k (galerkinAdvection K U U k) r := by
        rw [Fin.sum_univ_three]
        simp [Uh]
      have h1 := step29_lerayProjMode_hermitian k (Uh k) (galerkinAdvection K U U k)
      have h2 :
          ∑ r : Fin 3, star (lerayProjMode k (Uh k) r) * galerkinAdvection K U U k r =
            ∑ r : Fin 3, star (Uh k r) * galerkinAdvection K U U k r := by
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [step29_lerayProjMode_fix_div_free k (Uh k) (hdiv_h k hk) r]
      have h3 := congrArg Complex.re (hsum_h.trans (h1.trans h2))
      rw [Complex.add_re] at h3
      rw [h3]
      congr 1
      rw [Fin.sum_univ_three]
      simp [Uh]
    let K2d : Finset (Fin 3 → ℤ) := K.filter (fun k => k 2 = 0)
    have hK2d_sym : IsSymmetricCutoff K2d := fun k hk => by
      simp only [K2d, Finset.mem_filter] at hk ⊢
      exact ⟨hK k hk.1, by simp [hk.2]⟩
    have hK2d_0 : (0 : Fin 3 → ℤ) ∉ K2d := fun hm => h0 (Finset.mem_filter.mp hm).1
    let ψ : (Fin 3 → ℤ) → ℂ := fun k =>
      (((k 0 : ℤ) : ℂ) * U k 1 - ((k 1 : ℤ) : ℂ) * U k 0) / ((normSq3R (kVec k) : ℝ) : ℂ)
    have hU_psi : ∀ k ∈ K2d,
        U k 0 = -((k 1 : ℤ) : ℂ) * ψ k ∧ U k 1 = ((k 0 : ℤ) : ℂ) * ψ k := fun k hk => by
      have hkK : k ∈ K := (Finset.mem_filter.mp hk).1
      have hk2 : k 2 = 0 := (Finset.mem_filter.mp hk).2
      have hk0 : k ≠ 0 := fun hz => h0 (hz ▸ hkK)
      have hnorm_ne : ((normSq3R (kVec k) : ℝ) : ℂ) ≠ 0 :=
        Complex.ofReal_ne_zero.mpr (lt_of_lt_of_le zero_lt_one (normSq3R_kVec_ge_one35 hk0)).ne'
      have hnorm_eq : ((normSq3R (kVec k) : ℝ) : ℂ) =
          ((k 0 : ℤ) : ℂ) ^ 2 + ((k 1 : ℤ) : ℂ) ^ 2 := by
        unfold normSq3R dot3R kVec
        rw [Fin.sum_univ_three]
        simp [hk2, sq]
      have hdiv2 : ((k 0 : ℤ) : ℂ) * U k 0 + ((k 1 : ℤ) : ℂ) * U k 1 = 0 := by
        have hd := hdiv k hkK
        rw [Fin.sum_univ_three] at hd
        simpa [hk2] using hd
      constructor
      · dsimp only [ψ]
        rw [← mul_div_assoc, eq_div_iff hnorm_ne, hnorm_eq]
        have hk01 : ((k 1 : ℤ) : ℂ) * U k 1 = -(((k 0 : ℤ) : ℂ) * U k 0) :=
          eq_neg_of_add_eq_zero_right hdiv2
        calc
          U k 0 * (((k 0 : ℤ) : ℂ) ^ 2 + ((k 1 : ℤ) : ℂ) ^ 2)
              = ((k 0 : ℤ) : ℂ) * (((k 0 : ℤ) : ℂ) * U k 0) + ((k 1 : ℤ) : ℂ) ^ 2 * U k 0 := by ring
          _ = ((k 0 : ℤ) : ℂ) * (-(((k 1 : ℤ) : ℂ) * U k 1)) + ((k 1 : ℤ) : ℂ) ^ 2 * U k 0 := by
              rw [hk01]; ring
          _ = -((k 1 : ℤ) : ℂ) * (((k 0 : ℤ) : ℂ) * U k 1 - ((k 1 : ℤ) : ℂ) * U k 0) := by ring
      · dsimp only [ψ]
        rw [← mul_div_assoc, eq_div_iff hnorm_ne, hnorm_eq]
        have hk00 : ((k 0 : ℤ) : ℂ) * U k 0 = -(((k 1 : ℤ) : ℂ) * U k 1) :=
          eq_neg_of_add_eq_zero_left hdiv2
        calc
          U k 1 * (((k 0 : ℤ) : ℂ) ^ 2 + ((k 1 : ℤ) : ℂ) ^ 2)
              = ((k 0 : ℤ) : ℂ) ^ 2 * U k 1 + ((k 1 : ℤ) : ℂ) * (((k 1 : ℤ) : ℂ) * U k 1) := by ring
          _ = ((k 0 : ℤ) : ℂ) ^ 2 * U k 1 + ((k 1 : ℤ) : ℂ) * (-(((k 0 : ℤ) : ℂ) * U k 0)) := by
              rw [hk00]; ring
          _ = ((k 0 : ℤ) : ℂ) * (((k 0 : ℤ) : ℂ) * U k 1 - ((k 1 : ℤ) : ℂ) * U k 0) := by ring
    let F : (Fin 3 → ℤ) → (Fin 3 → ℤ) → (Fin 3 → ℤ) → ℂ := fun p q m =>
      if p + q + m = 0 then
        ((normSq3R (kVec m) : ℝ) : ℂ) *
          (((p 0 : ℤ) : ℂ) * ((q 1 : ℤ) : ℂ) - ((p 1 : ℤ) : ℂ) * ((q 0 : ℤ) : ℂ)) *
          (((m 0 : ℤ) : ℂ) * ((q 0 : ℤ) : ℂ) + ((m 1 : ℤ) : ℂ) * ((q 1 : ℤ) : ℂ)) *
          (ψ p * ψ q * ψ m)
      else 0
    have htriple_C :
        (∑ k ∈ K, ((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
            (star (Uh k 0) * galerkinAdvection K U U k 0 +
              star (Uh k 1) * galerkinAdvection K U U k 1)) =
          ((8 * Real.pi ^ 3 : ℝ) : ℂ) * Complex.I *
            ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p q m := by
      have hk_filter :
          (∑ k ∈ K, ((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
              (star (Uh k 0) * galerkinAdvection K U U k 0 +
                star (Uh k 1) * galerkinAdvection K U U k 1)) =
            ∑ k ∈ K2d, ((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
              (star (U k 0) * galerkinAdvection K U U k 0 +
                star (U k 1) * galerkinAdvection K U U k 1) := by
        rw [← Finset.sum_filter_add_sum_filter_not K (fun k => k 2 = 0)]
        have hnot0 :
            ∑ k ∈ K.filter (fun k => ¬ k 2 = 0),
                ((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
                  (star (Uh k 0) * galerkinAdvection K U U k 0 +
                    star (Uh k 1) * galerkinAdvection K U U k 1) = 0 := by
          refine Finset.sum_eq_zero fun k hk => ?_
          rw [Finset.mem_filter] at hk
          simp [Uh, h25 k hk.1 hk.2 0, h25 k hk.1 hk.2 1]
        rw [hnot0, add_zero]
        refine Finset.sum_congr rfl fun k hk => ?_
        simp [Uh]
      rw [hk_filter]
      have hneg_bij :
          (∑ k ∈ K2d, ((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
              (star (U k 0) * galerkinAdvection K U U k 0 +
                star (U k 1) * galerkinAdvection K U U k 1)) =
            ∑ m ∈ K2d, ((4 * Real.pi ^ 2 * normSq3R (kVec m) : ℝ) : ℂ) *
              (U m 0 * galerkinAdvection K U U (-m) 0 +
                U m 1 * galerkinAdvection K U U (-m) 1) := by
        refine Finset.sum_bij (fun k _ => -k) (fun k hk => hK2d_sym k hk)
          (fun _ _ _ _ h => neg_inj.mp h) (fun m hm => ⟨-m, hK2d_sym m hm, neg_neg m⟩) ?_
        intro k hk
        have hkK : k ∈ K := (Finset.mem_filter.mp hk).1
        have hnk : normSq3R (kVec (-k)) = normSq3R (kVec k) := by
          unfold normSq3R dot3R kVec; simp [Fin.sum_univ_three]
        rw [hnk, hreal k hkK 0, hreal k hkK 1, neg_neg]
      rw [hneg_bij]
      have hterm_m : ∀ m ∈ K2d,
          ((4 * Real.pi ^ 2 * normSq3R (kVec m) : ℝ) : ℂ) *
              (U m 0 * galerkinAdvection K U U (-m) 0 +
                U m 1 * galerkinAdvection K U U (-m) 1) =
            ((8 * Real.pi ^ 3 : ℝ) : ℂ) * Complex.I * ∑ p ∈ K2d, ∑ q ∈ K2d, F p q m := by
        intro m hm
        unfold galerkinAdvection
        have hadv_m : ∀ r : Fin 3,
            (∑ p ∈ K, ∑ q ∈ K, if p + q = -m then (∑ j : Fin 3, U p j * ((q j : ℤ) : ℂ)) * U q r else 0) =
              ∑ p ∈ K2d, ∑ q ∈ K2d,
                if p + q + m = 0 then
                  (U p 0 * ((q 0 : ℤ) : ℂ) + U p 1 * ((q 1 : ℤ) : ℂ)) * U q r
                else 0 := fun r => by
          have hsub_p :
              (∑ p ∈ K, ∑ q ∈ K, if p + q = -m then (∑ j : Fin 3, U p j * ((q j : ℤ) : ℂ)) * U q r else 0) =
                ∑ p ∈ K2d, ∑ q ∈ K,
                  if p + q = -m then (∑ j : Fin 3, U p j * ((q j : ℤ) : ℂ)) * U q r else 0 := by
            rw [← Finset.sum_filter_add_sum_filter_not K (fun p => p 2 = 0)]
            have h0p :
                (∑ p ∈ K.filter (fun p => ¬ p 2 = 0), ∑ q ∈ K,
                    if p + q = -m then (∑ j : Fin 3, U p j * ((q j : ℤ) : ℂ)) * U q r else 0) = 0 :=
              Finset.sum_eq_zero fun p hp => Finset.sum_eq_zero fun q _ => by
                have hpK := (Finset.mem_filter.mp hp).1
                have hp2 := (Finset.mem_filter.mp hp).2
                split_ifs
                · rw [Fin.sum_univ_three]
                  simp [h25 p hpK hp2 0, h25 p hpK hp2 1, h25 p hpK hp2 2]
                · rfl
            rw [h0p, add_zero]
          rw [hsub_p]
          refine Finset.sum_congr rfl fun p _ => ?_
          rw [← Finset.sum_filter_add_sum_filter_not K (fun q => q 2 = 0)]
          have h0q :
              (∑ q ∈ K.filter (fun q => ¬ q 2 = 0),
                  if p + q = -m then (∑ j : Fin 3, U p j * ((q j : ℤ) : ℂ)) * U q r else 0) = 0 :=
            Finset.sum_eq_zero fun q hq => by
              have hqK := (Finset.mem_filter.mp hq).1
              have hq2 := (Finset.mem_filter.mp hq).2
              split_ifs
              · simp [h25 q hqK hq2 r]
              · rfl
          rw [h0q, add_zero]
          refine Finset.sum_congr rfl fun q hq => ?_
          have hq2 : q 2 = 0 := (Finset.mem_filter.mp hq).2
          have hcond : (p + q = -m) ↔ (p + q + m = 0) := by
            constructor <;> intro h
            · rw [h, neg_add_cancel]
            · exact eq_neg_of_add_eq_zero_left h
          by_cases hc : p + q = -m
          · simp only [hc, ↓reduceIte]
            rw [Fin.sum_univ_three]
            simp [hq2]
          · have hc' : ¬ (p + q + m = 0) := fun h => hc (hcond.mpr h)
            simp [hc, hc']
        rw [hadv_m 0, hadv_m 1]
        have hstep1 :
            ((4 * Real.pi ^ 2 * normSq3R (kVec m) : ℝ) : ℂ) *
                (U m 0 * (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                    ∑ p ∈ K2d, ∑ q ∈ K2d,
                      if p + q + m = 0 then (U p 0 * ((q 0 : ℤ) : ℂ) + U p 1 * ((q 1 : ℤ) : ℂ)) * U q 0
                      else 0) +
                  U m 1 * (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                    ∑ p ∈ K2d, ∑ q ∈ K2d,
                      if p + q + m = 0 then (U p 0 * ((q 0 : ℤ) : ℂ) + U p 1 * ((q 1 : ℤ) : ℂ)) * U q 1
                      else 0)) =
              ((8 * Real.pi ^ 3 : ℝ) : ℂ) * Complex.I *
                ∑ p ∈ K2d, ∑ q ∈ K2d,
                  if p + q + m = 0 then
                    ((normSq3R (kVec m) : ℝ) : ℂ) *
                      (U p 0 * ((q 0 : ℤ) : ℂ) + U p 1 * ((q 1 : ℤ) : ℂ)) *
                      (U m 0 * U q 0 + U m 1 * U q 1)
                  else 0 := by
          have hl : ∀ p q : Fin 3 → ℤ,
              (if p + q + m = 0 then (U p 0 * ((q 0 : ℤ) : ℂ) + U p 1 * ((q 1 : ℤ) : ℂ)) * U q 0 else 0) *
                  U m 0 +
                (if p + q + m = 0 then (U p 0 * ((q 0 : ℤ) : ℂ) + U p 1 * ((q 1 : ℤ) : ℂ)) * U q 1 else 0) *
                  U m 1 =
                if p + q + m = 0 then
                  (U p 0 * ((q 0 : ℤ) : ℂ) + U p 1 * ((q 1 : ℤ) : ℂ)) * (U m 0 * U q 0 + U m 1 * U q 1)
                else 0 := fun p q => by split_ifs <;> [ring; simp]
          rw [mul_left_comm (U m 0), mul_left_comm (U m 1), ← mul_add]
          rw [show ((4 * Real.pi ^ 2 * normSq3R (kVec m) : ℝ) : ℂ) *
              (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                (U m 0 * ∑ p ∈ K2d, ∑ q ∈ K2d,
                    (if p + q + m = 0 then (U p 0 * ((q 0 : ℤ) : ℂ) + U p 1 * ((q 1 : ℤ) : ℂ)) * U q 0 else 0) +
                  U m 1 * ∑ p ∈ K2d, ∑ q ∈ K2d,
                    (if p + q + m = 0 then (U p 0 * ((q 0 : ℤ) : ℂ) + U p 1 * ((q 1 : ℤ) : ℂ)) * U q 1 else 0))) =
              ((8 * Real.pi ^ 3 : ℝ) : ℂ) * Complex.I *
                (((normSq3R (kVec m) : ℝ) : ℂ) *
                  (U m 0 * ∑ p ∈ K2d, ∑ q ∈ K2d,
                      (if p + q + m = 0 then (U p 0 * ((q 0 : ℤ) : ℂ) + U p 1 * ((q 1 : ℤ) : ℂ)) * U q 0 else 0) +
                    U m 1 * ∑ p ∈ K2d, ∑ q ∈ K2d,
                      (if p + q + m = 0 then (U p 0 * ((q 0 : ℤ) : ℂ) + U p 1 * ((q 1 : ℤ) : ℂ)) * U q 1 else 0))) by
            push_cast; ring]
          congr 1
          rw [mul_add, ← mul_assoc, ← mul_assoc, Finset.mul_sum, Finset.mul_sum,
            ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun p _ => ?_
          rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun q _ => ?_
          split_ifs <;> [ring; simp]
        rw [hstep1]
        congr 1
        refine Finset.sum_congr rfl fun p hp => Finset.sum_congr rfl fun q hq => ?_
        dsimp only [F]
        split_ifs
        · rcases hU_psi p hp with ⟨hp0, hp1⟩
          rcases hU_psi q hq with ⟨hq0, hq1⟩
          rcases hU_psi m hm with ⟨hm0, hm1⟩
          rw [hp0, hp1, hq0, hq1, hm0, hm1]
          ring
        · rfl
      rw [Finset.sum_congr rfl hterm_m, ← Finset.mul_sum]
      congr 1
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [Finset.sum_comm]
    have h6_zero :
        (6 : ℂ) * ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p q m = 0 := by
      have hS1 :
          (∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p q m) =
            ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F q p m := by
        rw [Finset.sum_comm]
      have hS2 :
          (∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p q m) =
            ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F q m p := by
        calc
          ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p q m
              = ∑ p ∈ K2d, ∑ m ∈ K2d, ∑ q ∈ K2d, F p q m :=
                Finset.sum_congr rfl fun _ _ => Finset.sum_comm
          _ = ∑ m ∈ K2d, ∑ p ∈ K2d, ∑ q ∈ K2d, F p q m := Finset.sum_comm
      have hS3 :
          (∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p q m) =
            ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p m q := by
        refine Finset.sum_congr rfl fun p _ => Finset.sum_comm
      have hS4 :
          (∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p q m) =
            ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F m p q := by
        calc
          ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p q m
              = ∑ q ∈ K2d, ∑ p ∈ K2d, ∑ m ∈ K2d, F p q m := Finset.sum_comm
          _ = ∑ q ∈ K2d, ∑ m ∈ K2d, ∑ p ∈ K2d, F p q m :=
                Finset.sum_congr rfl fun _ _ => Finset.sum_comm
      have hS5 :
          (∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p q m) =
            ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F m q p := by
        calc
          ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p q m
              = ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F q p m := hS1
          _ = ∑ p ∈ K2d, ∑ m ∈ K2d, ∑ q ∈ K2d, F q p m :=
              Finset.sum_congr rfl fun p _ => Finset.sum_comm
          _ = ∑ m ∈ K2d, ∑ p ∈ K2d, ∑ q ∈ K2d, F q p m := Finset.sum_comm
          _ = ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F m q p := rfl
      have hpoint_6 : ∀ p ∈ K2d, ∀ q ∈ K2d, ∀ m ∈ K2d,
          F p q m + F q p m + F q m p + F p m q + F m p q + F m q p = 0 := by
        intro p hp q hq m hm
        dsimp only [F]
        have hc_pqm : (p + q + m = 0) ↔ (q + p + m = 0) := by rw [add_comm p q]
        have hc_qmp : (p + q + m = 0) ↔ (q + m + p = 0) := by
          rw [add_assoc, add_comm p (q + m)]
        have hc_pmq : (p + q + m = 0) ↔ (p + m + q = 0) := by rw [add_right_comm]
        have hc_mpq : (p + q + m = 0) ↔ (m + p + q = 0) := by
          rw [add_comm (p + q) m, add_assoc]
        have hc_mqp : (p + q + m = 0) ↔ (m + q + p = 0) := by
          rw [add_comm p q, add_comm (q + p) m, add_assoc]
        by_cases hc : p + q + m = 0
        · simp only [hc, hc_pqm.mp hc, hc_qmp.mp hc, hc_pmq.mp hc, hc_mpq.mp hc, hc_mqp.mp hc,
            ↓reduceIte]
          have hp2 : p 2 = 0 := (Finset.mem_filter.mp hp).2
          have hq2 : q 2 = 0 := (Finset.mem_filter.mp hq).2
          have hm2 : m 2 = 0 := (Finset.mem_filter.mp hm).2
          have hnp : ((normSq3R (kVec p) : ℝ) : ℂ) = ((p 0 : ℤ) : ℂ) ^ 2 + ((p 1 : ℤ) : ℂ) ^ 2 := by
            unfold normSq3R dot3R kVec; rw [Fin.sum_univ_three]; simp [hp2, sq]
          have hnq : ((normSq3R (kVec q) : ℝ) : ℂ) = ((q 0 : ℤ) : ℂ) ^ 2 + ((q 1 : ℤ) : ℂ) ^ 2 := by
            unfold normSq3R dot3R kVec; rw [Fin.sum_univ_three]; simp [hq2, sq]
          have hnm : ((normSq3R (kVec m) : ℝ) : ℂ) = ((m 0 : ℤ) : ℂ) ^ 2 + ((m 1 : ℤ) : ℂ) ^ 2 := by
            unfold normSq3R dot3R kVec; rw [Fin.sum_univ_three]; simp [hm2, sq]
          have hm0 : ((m 0 : ℤ) : ℂ) = -((p 0 : ℤ) : ℂ) - ((q 0 : ℤ) : ℂ) := by
            have h0z : m 0 = -(p 0) - q 0 := by
              have h := congr_fun hc 0
              change p 0 + q 0 + m 0 = 0 at h
              omega
            rw [h0z]; push_cast; ring
          have hm1 : ((m 1 : ℤ) : ℂ) = -((p 1 : ℤ) : ℂ) - ((q 1 : ℤ) : ℂ) := by
            have h1z : m 1 = -(p 1) - q 1 := by
              have h := congr_fun hc 1
              change p 1 + q 1 + m 1 = 0 at h
              omega
            rw [h1z]; push_cast; ring
          rw [hnp, hnq, hnm, hm0, hm1]
          ring
        · simp [hc, mt hc_pqm.mpr hc, mt hc_qmp.mpr hc, mt hc_pmq.mpr hc,
            mt hc_mpq.mpr hc, mt hc_mqp.mpr hc]
      have hsum6 :
          (6 : ℂ) * ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p q m =
            ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d,
              (F p q m + F q p m + F q m p + F p m q + F m p q + F m q p) := by
        calc
          (6 : ℂ) * ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p q m
              = (∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p q m) +
                (∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F q p m) +
                (∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F q m p) +
                (∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p m q) +
                (∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F m p q) +
                (∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F m q p) := by
                  rw [← hS1, ← hS2, ← hS3, ← hS4, ← hS5]; ring
          _ = ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d,
                (F p q m + F q p m + F q m p + F p m q + F m p q + F m q p) := by
                simp_rw [Finset.sum_add_distrib]
      rw [hsum6]
      refine Finset.sum_eq_zero fun p hp => Finset.sum_eq_zero fun q hq =>
        Finset.sum_eq_zero fun m hm => hpoint_6 p hp q hq m hm
    have htriple0 : ∑ p ∈ K2d, ∑ q ∈ K2d, ∑ m ∈ K2d, F p q m = 0 :=
      (mul_eq_zero.mp h6_zero).resolve_left (by norm_num)
    rw [htriple0, mul_zero] at htriple_C
    have hre_C :
        (∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) *
            ((star (U k 0) * lerayProjMode k (galerkinAdvection K U U k) 0).re +
              (star (U k 1) * lerayProjMode k (galerkinAdvection K U U k) 1).re)) =
          (∑ k ∈ K, ((4 * Real.pi ^ 2 * normSq3R (kVec k) : ℝ) : ℂ) *
              (star (Uh k 0) * galerkinAdvection K U U k 0 +
                star (Uh k 1) * galerkinAdvection K U U k 1)).re := by
      rw [re_finset_sum35]
      refine Finset.sum_congr rfl fun k hk => ?_
      rw [hleray_drop k hk, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, zero_mul, sub_zero]
    rw [hre_C, htriple_C, Complex.zero_re]
  refine ⟨htriad, ?_⟩
  intro K h0 ν hν U hsol h25 T hT
  have h25_all : ∀ t ≥ 0, Is25DFourierField K (U t) :=
    is25D_invariance_nonneg35 K ν hν U hsol h25
  have hderiv : ∀ t ≥ 0,
      HasDerivAt (galerkinHorizEnstrophy K U) (-2 * ν * galerkinHorizPalinstrophy K U t) t := by
    intro t ht
    have hmode : ∀ k ∈ K,
        HasDerivAt (fun s => 4 * Real.pi ^ 2 * normSq3R (kVec k) * (‖U s k 0‖ ^ 2 + ‖U s k 1‖ ^ 2))
          (4 * Real.pi ^ 2 * normSq3R (kVec k) *
            (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (‖U t k 0‖ ^ 2 + ‖U t k 1‖ ^ 2) -
              2 * ((star (U t k 0) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) 0).re +
                (star (U t k 1) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) 1).re))) t := by
      intro k hk
      have hd0 := hasDerivAt_norm_sq_complex35 (hsol.ode t k hk 0)
      have hd1 := hasDerivAt_norm_sq_complex35 (hsol.ode t k hk 1)
      have hd_sum := (hd0.add hd1).const_mul (4 * Real.pi ^ 2 * normSq3R (kVec k))
      have hsub_r : ∀ r : Fin 3,
          2 * (star (U t k r) *
              (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * U t k r -
                lerayProjMode k (galerkinAdvection K (U t) (U t) k) r)).re =
            -2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ‖U t k r‖ ^ 2 -
              2 * (star (U t k r) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) r).re := by
        intro r
        have hconj : star (U t k r) * U t k r = ((‖U t k r‖ ^ 2 : ℝ) : ℂ) := by
          rw [mul_comm, Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq, Complex.ofReal_pow]
        have halg :
            star (U t k r) *
                (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * U t k r -
                  lerayProjMode k (galerkinAdvection K (U t) (U t) k) r) =
              -((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * ((‖U t k r‖ ^ 2 : ℝ) : ℂ) -
                star (U t k r) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) r := by
          calc
            star (U t k r) *
                (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * U t k r -
                  lerayProjMode k (galerkinAdvection K (U t) (U t) k) r)
                = -((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * (star (U t k r) * U t k r) -
                    star (U t k r) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) r := by ring
            _ = _ := by rw [hconj]
        rw [halg, Complex.sub_re, neg_mul, ← Complex.ofReal_mul, Complex.neg_re, Complex.ofReal_re]
        ring
      convert hd_sum using 1
      rw [hsub_r 0, hsub_r 1]
      ring
    have hsum := HasDerivAt.fun_sum hmode
    have hcancel := htriad K hsol.symK h0 (U t) (hsol.realField t) (hsol.divFree t) (h25_all t ht)
    have heq_deriv :
        ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) *
            (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (‖U t k 0‖ ^ 2 + ‖U t k 1‖ ^ 2) -
              2 * ((star (U t k 0) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) 0).re +
                (star (U t k 1) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) 1).re)) =
          -2 * ν * galerkinHorizPalinstrophy K U t := by
      have hsplit : ∀ k ∈ K,
          4 * Real.pi ^ 2 * normSq3R (kVec k) *
              (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * (‖U t k 0‖ ^ 2 + ‖U t k 1‖ ^ 2) -
                2 * ((star (U t k 0) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) 0).re +
                  (star (U t k 1) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) 1).re)) =
            (-2 * ν) * (16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2 * (‖U t k 0‖ ^ 2 + ‖U t k 1‖ ^ 2)) -
              2 * (4 * Real.pi ^ 2 * normSq3R (kVec k) *
                ((star (U t k 0) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) 0).re +
                  (star (U t k 1) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) 1).re)) := fun k _ => by
        ring
      rw [Finset.sum_congr rfl hsplit, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hcancel,
        mul_zero, sub_zero]
      rfl
    exact heq_deriv ▸ hsum
  have hPh_cont := continuous_horizPalinstrophy35 K ν U hsol
  have hint : IntervalIntegrable (fun t => -2 * ν * galerkinHorizPalinstrophy K U t) MeasureTheory.volume 0 T :=
    (continuous_const.mul hPh_cont).intervalIntegrable 0 T
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun t ht => hderiv t (Set.uIcc_of_le hT ▸ ht).1) hint
  rw [intervalIntegral.integral_const_mul] at hftc
  have heq : galerkinHorizEnstrophy K U T + 2 * ν * ∫ t in (0 : ℝ)..T, galerkinHorizPalinstrophy K U t =
      galerkinHorizEnstrophy K U 0 := by linarith
  have hdis_nn : 0 ≤ 2 * ν * ∫ t in (0 : ℝ)..T, galerkinHorizPalinstrophy K U t :=
    mul_nonneg (by positivity) (intervalIntegral.integral_nonneg hT fun t _ =>
      galerkinHorizPalinstrophy_nonneg35 K U t)
  exact ⟨heq, by linarith, by linarith [galerkinHorizEnstrophy_nonneg35 K U T]⟩

/-- **Active Vertical Component `U_3` Global `H^1 ∩ L^2_t H^2_x` Regularity (Arbitrarily Large 2.5D Data)**:
for any mean-zero `K` (`0 ∉ K`), `ν > 0`, and `IsGalerkinNSSolution K ν U` with `Is25DFourierField K (U 0)`:
letting `Bh := (2 / (π⁴ ν²)) * Ω_h(0)`, for ALL `T ≥ 0`,
1. `Ω_3(T) ≤ Ω_3(0) * exp Bh`,
2. `Ω_3(T) + ν ∫_0^T P_3(t) dt ≤ Ω_3(0) * (1 + Bh * exp Bh)`. -/
theorem step35_25D_vertical_component_global_H1_L2H2 (K : Finset (Fin 3 → ℤ))
    (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (U : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν U)
    (h25 : Is25DFourierField K (U 0)) :
    let Bh : ℝ := 2 / (Real.pi ^ 4 * ν ^ 2) * galerkinHorizEnstrophy K U 0
    ∀ T ≥ 0,
      galerkinVertEnstrophy K U T ≤ galerkinVertEnstrophy K U 0 * Real.exp Bh ∧
        galerkinVertEnstrophy K U T + ν * ∫ t in (0 : ℝ)..T, galerkinVertPalinstrophy K U t ≤
          galerkinVertEnstrophy K U 0 * (1 + Bh * Real.exp Bh) := by
  dsimp only
  set Bh : ℝ := 2 / (Real.pi ^ 4 * ν ^ 2) * galerkinHorizEnstrophy K U 0
  have h25_all : ∀ t ≥ 0, Is25DFourierField K (U t) :=
    step35_galerkin_advection_bilinear_skew_and_25D_invariance.2 K ν hν U hsol h25
  let Uh : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ := fun t k r => if r = 2 then 0 else U t k r
  let Uv : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ := fun t k r => if r = 2 then U t k r else 0
  have hdiv_h : ∀ t ≥ 0, IsDivFreeOn K (Uh t) := fun t ht k hk => by
    dsimp only [Uh]
    rw [Fin.sum_univ_three]
    simp only [Fin.isValue, Fin.reduceEq, ↓reduceIte, mul_zero, add_zero]
    by_cases hk2 : k 2 = 0
    · have hd := hsol.divFree t k hk; rw [Fin.sum_univ_three] at hd; simpa [hk2] using hd
    · simp [h25_all t ht k hk hk2 0, h25_all t ht k hk hk2 1]
  have hdiv_v : ∀ t ≥ 0, IsDivFreeOn K (Uv t) := fun t ht k hk => by
    dsimp only [Uv]
    rw [Fin.sum_univ_three]
    simp only [Fin.isValue, Fin.reduceEq, ↓reduceIte, mul_zero, zero_add]
    by_cases hk2 : k 2 = 0
    · simp [hk2]
    · simp [h25_all t ht k hk hk2 2]
  have hΩ3_eq : ∀ t ≥ 0, galerkinVertEnstrophy K U t = galerkinEnstrophy K (fun _ => Uv t) 0 := by
    intro t ht
    rw [galerkinEnstrophy_eq_weighted_sum35 K (Uv t) (hdiv_v t ht)]
    unfold galerkinVertEnstrophy
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Fin.sum_univ_three]
    simp [Uv]
  have hP3_eq : ∀ t : ℝ, galerkinVertPalinstrophy K U t = galerkinPalinstrophy K (fun _ => Uv t) 0 := by
    intro t
    unfold galerkinVertPalinstrophy galerkinPalinstrophy
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Fin.sum_univ_three]
    simp [Uv]
  have hadv2_eq : ∀ t ≥ 0, ∀ k ∈ K,
      (star (U t k 2) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) 2).re =
        (∑ r : Fin 3, star (Uv t k r) * galerkinAdvection K (Uh t) (Uv t) k r).re := by
    intro t ht k hk
    by_cases hk2 : k 2 = 0
    · have hleray2 : lerayProjMode k (galerkinAdvection K (U t) (U t) k) 2 =
          galerkinAdvection K (U t) (U t) k 2 := by
        have hk0 : k ≠ 0 := fun hz => h0 (hz ▸ hk)
        simp only [lerayProjMode, hk0, ↓reduceIte, leraySymbol3R, Matrix.of_apply, Fin.sum_univ_three]
        have hkvec2 : kVec k 2 = 0 := by unfold kVec; simp [hk2]
        simp [hkvec2]
      have hadv_eq : galerkinAdvection K (U t) (U t) k 2 = galerkinAdvection K (Uh t) (Uv t) k 2 := by
        unfold galerkinAdvection Uh Uv
        congr 1
        refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q hq => ?_
        by_cases hpq : p + q = k
        · simp only [hpq, ↓reduceIte]
          by_cases hq2 : q 2 = 0
          · have hdot :
                ∑ j : Fin 3, U t p j * ((q j : ℤ) : ℂ) =
                  ∑ j : Fin 3, (if j = 2 then 0 else U t p j) * ((q j : ℤ) : ℂ) := by
              rw [Fin.sum_univ_three, Fin.sum_univ_three]
              simp [hq2]
            rw [hdot]
          · simp [h25_all t ht q hq hq2 2]
        · simp [hpq]
      rw [hleray2, hadv_eq]
      congr 1
      rw [Fin.sum_univ_three]
      simp [Uv]
    · rw [Fin.sum_univ_three]
      simp [Uv, h25_all t ht k hk hk2 2]
  let Ω3' : ℝ → ℝ := fun t =>
    -2 * ν * galerkinVertPalinstrophy K U t -
      2 * bilinearEnstrophyPairing K (Uh t) (Uv t) (Uv t)
  have hderiv : ∀ t ≥ 0, HasDerivAt (galerkinVertEnstrophy K U) (Ω3' t) t := by
    intro t ht
    have hmode : ∀ k ∈ K,
        HasDerivAt (fun s => 4 * Real.pi ^ 2 * normSq3R (kVec k) * ‖U s k 2‖ ^ 2)
          (4 * Real.pi ^ 2 * normSq3R (kVec k) *
            (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ‖U t k 2‖ ^ 2 -
              2 * (star (U t k 2) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) 2).re)) t := by
      intro k hk
      have hd2 := (hasDerivAt_norm_sq_complex35 (hsol.ode t k hk 2)).const_mul
        (4 * Real.pi ^ 2 * normSq3R (kVec k))
      have hsub_2 :
          2 * (star (U t k 2) *
              (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * U t k 2 -
                lerayProjMode k (galerkinAdvection K (U t) (U t) k) 2)).re =
            -2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ‖U t k 2‖ ^ 2 -
              2 * (star (U t k 2) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) 2).re := by
        have hconj : star (U t k 2) * U t k 2 = ((‖U t k 2‖ ^ 2 : ℝ) : ℂ) := by
          rw [mul_comm, Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq, Complex.ofReal_pow]
        have halg :
            star (U t k 2) *
                (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * U t k 2 -
                  lerayProjMode k (galerkinAdvection K (U t) (U t) k) 2) =
              -((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * ((‖U t k 2‖ ^ 2 : ℝ) : ℂ) -
                star (U t k 2) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) 2 := by
          calc
            star (U t k 2) *
                (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * U t k 2 -
                  lerayProjMode k (galerkinAdvection K (U t) (U t) k) 2)
                = -((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * (star (U t k 2) * U t k 2) -
                    star (U t k 2) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) 2 := by ring
            _ = _ := by rw [hconj]
        rw [halg, Complex.sub_re, neg_mul, ← Complex.ofReal_mul, Complex.neg_re, Complex.ofReal_re]
        ring
      convert hd2 using 1
      rw [hsub_2]
    have hsum := HasDerivAt.fun_sum hmode
    have heq_deriv :
        ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) *
            (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ‖U t k 2‖ ^ 2 -
              2 * (star (U t k 2) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) 2).re) =
          Ω3' t := by
      dsimp only [Ω3', bilinearEnstrophyPairing, galerkinVertPalinstrophy]
      have hterm : ∀ k ∈ K,
          4 * Real.pi ^ 2 * normSq3R (kVec k) *
              (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ‖U t k 2‖ ^ 2 -
                2 * (star (U t k 2) * lerayProjMode k (galerkinAdvection K (U t) (U t) k) 2).re) =
            (-2 * ν) * (16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2 * ‖U t k 2‖ ^ 2) -
              2 * (4 * Real.pi ^ 2 * normSq3R (kVec k) *
                ∑ r : Fin 3, (star (Uv t k r) * galerkinAdvection K (Uh t) (Uv t) k r).re) := by
        intro k hk
        have he := hadv2_eq t ht k hk
        rw [re_finset_sum35] at he
        rw [← he]
        ring
      rw [Finset.sum_congr rfl hterm, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    exact heq_deriv ▸ hsum
  let Wh : ℝ → ℝ := fun t => ∑ k ∈ K, vecNorm3C (Uh t k)
  let gv : ℝ → ℝ := fun t => (1 / ν) * (Wh t) ^ 2
  have hmode_cont : ∀ {k}, k ∈ K → ∀ r, Continuous (fun t => U t k r) :=
    fun hk r => continuous_mode35 K ν U hsol hk r
  have hWh_cont : Continuous Wh := by
    dsimp only [Wh]
    refine continuous_finsetSum K fun k hk => ?_
    unfold vecNorm3C Uh
    exact (continuous_finsetSum Finset.univ fun r _ => by
      by_cases hr : r = 2
      · simp [hr]; exact continuous_const
      · simp [hr]; exact (hmode_cont hk r).norm.pow 2).sqrt
  have hgv_cont : Continuous gv := continuous_const.mul (hWh_cont.pow 2)
  have hWh_le_Ph : ∀ t : ℝ, (Wh t) ^ 2 ≤ (4 / Real.pi ^ 4) * galerkinHorizPalinstrophy K U t := by
    intro t
    have hW := step30_galerkin_wiener_le_palinstrophy K h0 (fun _ => Uh t) 0
    have hP_eq : galerkinPalinstrophy K (fun _ => Uh t) 0 = galerkinHorizPalinstrophy K U t := by
      unfold galerkinPalinstrophy galerkinHorizPalinstrophy
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [Fin.sum_univ_three]
      simp [Uh]
    change Wh t ≤ (2 / Real.pi ^ 2) * Real.sqrt (galerkinPalinstrophy K (fun _ => Uh t) 0) at hW
    rw [hP_eq] at hW
    have hWh_nn : 0 ≤ Wh t := Finset.sum_nonneg fun _ _ => vecNorm3C_nonneg35 _
    have hsq := pow_le_pow_left₀ hWh_nn hW 2
    rw [mul_pow, Real.sq_sqrt (galerkinHorizPalinstrophy_nonneg35 K U t)] at hsq
    calc
      (Wh t) ^ 2 ≤ (2 / Real.pi ^ 2) ^ 2 * galerkinHorizPalinstrophy K U t := hsq
      _ = (4 / Real.pi ^ 4) * galerkinHorizPalinstrophy K U t := by ring
  have hineq : ∀ t ≥ 0,
      Ω3' t + ν * galerkinVertPalinstrophy K U t ≤ gv t * galerkinVertEnstrophy K U t := by
    intro t ht
    have hb := (step35_bilinear_enstrophy_stretching_wiener_bound K h0 ν hν (Uh t) (Uv t) (Uv t)
      (hdiv_v t ht)).1
    rw [← hΩ3_eq t ht, ← hP3_eq t] at hb
    change |bilinearEnstrophyPairing K (Uh t) (Uv t) (Uv t)| ≤
      Wh t * Real.sqrt (galerkinVertEnstrophy K U t) * Real.sqrt (galerkinVertPalinstrophy K U t) at hb
    have hP3_nn := galerkinVertPalinstrophy_nonneg35 K U t
    have hΩ3_nn := galerkinVertEnstrophy_nonneg35 K U t
    have hsq : 0 ≤ (Real.sqrt (ν * galerkinVertPalinstrophy K U t) -
        (Wh t / Real.sqrt ν) * Real.sqrt (galerkinVertEnstrophy K U t)) ^ 2 := sq_nonneg _
    have hrt_nu : Real.sqrt ν * Real.sqrt ν = ν := Real.mul_self_sqrt hν.le
    have h2ab :
        2 * (Wh t * Real.sqrt (galerkinVertEnstrophy K U t) * Real.sqrt (galerkinVertPalinstrophy K U t)) ≤
          ν * galerkinVertPalinstrophy K U t + gv t * galerkinVertEnstrophy K U t := by
      have h1 :
          2 * Real.sqrt (ν * galerkinVertPalinstrophy K U t) *
              ((Wh t / Real.sqrt ν) * Real.sqrt (galerkinVertEnstrophy K U t)) ≤
            ν * galerkinVertPalinstrophy K U t +
              (Wh t / Real.sqrt ν) ^ 2 * galerkinVertEnstrophy K U t := by
        nlinarith [Real.sq_sqrt (mul_nonneg hν.le hP3_nn), Real.sq_sqrt hΩ3_nn]
      have hl :
          2 * Real.sqrt (ν * galerkinVertPalinstrophy K U t) *
              ((Wh t / Real.sqrt ν) * Real.sqrt (galerkinVertEnstrophy K U t)) =
            2 * (Wh t * Real.sqrt (galerkinVertEnstrophy K U t) * Real.sqrt (galerkinVertPalinstrophy K U t)) := by
        rw [Real.sqrt_mul hν.le]
        field_simp [(Real.sqrt_pos.mpr hν).ne']
      have hr : (Wh t / Real.sqrt ν) ^ 2 * galerkinVertEnstrophy K U t =
          gv t * galerkinVertEnstrophy K U t := by
        dsimp only [gv]
        rw [div_pow, Real.sq_sqrt hν.le]
        ring
      linarith
    have hneg : -bilinearEnstrophyPairing K (Uh t) (Uv t) (Uv t) ≤
        |bilinearEnstrophyPairing K (Uh t) (Uv t) (Uv t)| := neg_le_abs _
    dsimp only [Ω3']
    linarith
  intro T hT
  have hcons := (step35_25D_exact_horizontal_enstrophy_conservation_identity.2 K h0 ν hν.le U hsol h25 hT).2.2
  have hgv_int : ∫ t in (0 : ℝ)..T, gv t ≤ Bh := by
    have hpt : ∀ t ∈ Set.Icc (0 : ℝ) T,
        gv t ≤ (4 / (Real.pi ^ 4 * ν)) * galerkinHorizPalinstrophy K U t := fun t _ => by
      dsimp only [gv]
      have hm := mul_le_mul_of_nonneg_left (hWh_le_Ph t) (by positivity : (0 : ℝ) ≤ 1 / ν)
      linarith [show (1 / ν) * ((4 / Real.pi ^ 4) * galerkinHorizPalinstrophy K U t) =
        (4 / (Real.pi ^ 4 * ν)) * galerkinHorizPalinstrophy K U t by ring]
    have hPh_cont := continuous_horizPalinstrophy35 K ν U hsol
    have hint_Ph_scaled :
        IntervalIntegrable (fun t => (4 / (Real.pi ^ 4 * ν)) * galerkinHorizPalinstrophy K U t)
          MeasureTheory.volume 0 T :=
      (continuous_const.mul hPh_cont).intervalIntegrable 0 T
    have hmono := intervalIntegral.integral_mono_on (μ := MeasureTheory.volume) hT
      (hgv_cont.intervalIntegrable 0 T) hint_Ph_scaled hpt
    rw [intervalIntegral.integral_const_mul (4 / (Real.pi ^ 4 * ν))] at hmono
    have hPh_le : ∫ t in (0 : ℝ)..T, galerkinHorizPalinstrophy K U t ≤
        galerkinHorizEnstrophy K U 0 / (2 * ν) :=
      (le_div_iff₀ (by positivity : 0 < 2 * ν)).mpr (by rw [mul_comm]; exact hcons)
    have hmul := mul_le_mul_of_nonneg_left hPh_le (by positivity : (0 : ℝ) ≤ 4 / (Real.pi ^ 4 * ν))
    have hBh : (4 / (Real.pi ^ 4 * ν)) * (galerkinHorizEnstrophy K U 0 / (2 * ν)) = Bh := by
      dsimp only [Bh]
      field_simp [Real.pi_ne_zero, hν.ne']
      ring
    linarith
  have hgron : galerkinVertEnstrophy K U T ≤ galerkinVertEnstrophy K U 0 * Real.exp (∫ t in (0 : ℝ)..T, gv t) :=
    step29_smooth_gronwall_bound hT (galerkinVertEnstrophy K U) Ω3' gv hgv_cont
      (fun t ht => hderiv t ht.1)
      (fun t ht => by linarith [hineq t ht.1, mul_nonneg hν.le (galerkinVertPalinstrophy_nonneg35 K U t)])
  have hexp_le : Real.exp (∫ t in (0 : ℝ)..T, gv t) ≤ Real.exp Bh :=
    Real.exp_le_exp.mpr hgv_int
  have hp1 : galerkinVertEnstrophy K U T ≤ galerkinVertEnstrophy K U 0 * Real.exp Bh :=
    le_trans hgron (mul_le_mul_of_nonneg_left hexp_le (galerkinVertEnstrophy_nonneg35 K U 0))
  have hΩ3'_cont : Continuous Ω3' := by
    dsimp only [Ω3', bilinearEnstrophyPairing]
    refine (continuous_const.mul (continuous_vertPalinstrophy35 K ν U hsol)).sub
      (continuous_const.mul (continuous_finsetSum K fun k hk => continuous_const.mul
        (continuous_finsetSum Finset.univ fun r _ => Complex.continuous_re.comp ?_)))
    have hUv_cont : ∀ {k}, k ∈ K → ∀ j, Continuous (fun t => Uv t k j) := fun hk j => by
      dsimp only [Uv]; by_cases hj : j = 2
      · simp [hj]; exact hmode_cont hk 2
      · simp [hj]; exact continuous_const
    have hUh_cont : ∀ {k}, k ∈ K → ∀ j, Continuous (fun t => Uh t k j) := fun hk j => by
      dsimp only [Uh]; by_cases hj : j = 2
      · simp [hj]; exact continuous_const
      · simp [hj]; exact hmode_cont hk j
    refine (hUv_cont hk r).star.mul ?_
    unfold galerkinAdvection
    refine continuous_const.mul (continuous_finsetSum K fun p hp => continuous_finsetSum K fun q hq => ?_)
    by_cases hpq : p + q = k
    · simp only [hpq, ↓reduceIte]
      exact (continuous_finsetSum Finset.univ fun j _ =>
        (hUh_cont hp j).mul continuous_const).mul (hUv_cont hq r)
    · simp only [hpq, ↓reduceIte]; exact continuous_const
  have hbound_int :
      ∀ t ∈ Set.Icc (0 : ℝ) T,
        Ω3' t + ν * galerkinVertPalinstrophy K U t ≤
          gv t * (galerkinVertEnstrophy K U 0 * Real.exp Bh) := by
    intro t ht
    have hgt : galerkinVertEnstrophy K U t ≤ galerkinVertEnstrophy K U 0 * Real.exp Bh := by
      have hgt_int : ∫ s in (0 : ℝ)..t, gv s ≤ Bh := by
        have hsub : ∫ s in (0 : ℝ)..t, gv s ≤ ∫ s in (0 : ℝ)..T, gv s :=
          intervalIntegral.integral_mono_interval le_rfl ht.1 ht.2
            (Filter.Eventually.of_forall fun s => by dsimp only [gv]; positivity)
            (hgv_cont.intervalIntegrable 0 T)
        exact le_trans hsub hgv_int
      have hgron_t := step29_smooth_gronwall_bound ht.1 (galerkinVertEnstrophy K U) Ω3' gv hgv_cont
        (fun s hs => hderiv s hs.1)
        (fun s hs => by linarith [hineq s hs.1, mul_nonneg hν.le (galerkinVertPalinstrophy_nonneg35 K U s)])
      exact le_trans hgron_t
        (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hgt_int) (galerkinVertEnstrophy_nonneg35 K U 0))
    have hgv_nn : 0 ≤ gv t := by dsimp only [gv]; positivity
    exact le_trans (hineq t ht.1) (mul_le_mul_of_nonneg_left hgt hgv_nn)
  have hP3_cont := continuous_vertPalinstrophy35 K ν U hsol
  have hint_l : IntervalIntegrable (fun t => Ω3' t + ν * galerkinVertPalinstrophy K U t) MeasureTheory.volume 0 T :=
    (hΩ3'_cont.add (continuous_const.mul hP3_cont)).intervalIntegrable 0 T
  have hint_r : IntervalIntegrable (fun t => gv t * (galerkinVertEnstrophy K U 0 * Real.exp Bh)) MeasureTheory.volume 0 T :=
    (hgv_cont.mul continuous_const).intervalIntegrable 0 T
  have hmono := intervalIntegral.integral_mono_on (μ := MeasureTheory.volume) hT hint_l hint_r hbound_int
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun t ht => hderiv t (Set.uIcc_of_le hT ▸ ht).1) (hΩ3'_cont.intervalIntegrable 0 T)
  have hint_nuP3 : IntervalIntegrable (fun t => ν * galerkinVertPalinstrophy K U t) MeasureTheory.volume 0 T :=
    (continuous_const.mul hP3_cont).intervalIntegrable 0 T
  rw [intervalIntegral.integral_add (hΩ3'_cont.intervalIntegrable 0 T) hint_nuP3,
    intervalIntegral.integral_const_mul, intervalIntegral.integral_mul_const, hftc] at hmono
  have hm := mul_le_mul_of_nonneg_right hgv_int (mul_nonneg (galerkinVertEnstrophy_nonneg35 K U 0) (Real.exp_pos Bh).le)
  have hp2 :
      galerkinVertEnstrophy K U T + ν * ∫ t in (0 : ℝ)..T, galerkinVertPalinstrophy K U t ≤
        galerkinVertEnstrophy K U 0 * (1 + Bh * Real.exp Bh) := by
    linarith
  exact ⟨hp1, hp2⟩

/-- **Full Global Regularity & Stability Budget for Arbitrarily Large 2.5D Data**:
unifies Theorems 4–5 and the Leray–Hopf energy budget to establish uniform-in-`K` global bounds
on `Ω_U(T)`, `∫_0^T P_U`, `∫_0^T ‖U‖_A²`, and the exact perturbation amplification budget `I_U`. -/
theorem step35_25D_arbitrarily_large_data_full_global_regularity_and_stability_budget
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (U : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν U)
    (h25 : Is25DFourierField K (U 0)) :
    let Bh : ℝ := 2 / (Real.pi ^ 4 * ν ^ 2) * galerkinHorizEnstrophy K U 0
    let Ωmax : ℝ := galerkinHorizEnstrophy K U 0 + galerkinVertEnstrophy K U 0 * Real.exp Bh
    let Pint : ℝ := galerkinHorizEnstrophy K U 0 / (2 * ν) +
      (galerkinVertEnstrophy K U 0 / ν) * (1 + Bh * Real.exp Bh)
    let I_U : ℝ := galerkinPerturbAmpFactor ν (galerkinEnergy K U 0)
      (galerkinHorizEnstrophy K U 0) (galerkinVertEnstrophy K U 0)
    ∀ T ≥ 0,
      galerkinEnstrophy K U T ≤ Ωmax ∧
        ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K U t ≤ Pint ∧
        ∫ t in (0 : ℝ)..T, (galerkinWienerNorm K U t) ^ 2 ≤ (4 / Real.pi ^ 4) * Pint ∧
        ∫ t in (0 : ℝ)..T,
            ((3 / ν) * (galerkinWienerNorm K U t) ^ 2 +
              (54 / ν ^ 3) * (galerkinEnstrophy K U t) ^ 2) ≤ I_U := by
  dsimp only
  set Bh : ℝ := 2 / (Real.pi ^ 4 * ν ^ 2) * galerkinHorizEnstrophy K U 0
  set Ωmax : ℝ := galerkinHorizEnstrophy K U 0 + galerkinVertEnstrophy K U 0 * Real.exp Bh
  set Pint : ℝ := galerkinHorizEnstrophy K U 0 / (2 * ν) +
    (galerkinVertEnstrophy K U 0 / ν) * (1 + Bh * Real.exp Bh)
  set I_U : ℝ := galerkinPerturbAmpFactor ν (galerkinEnergy K U 0)
    (galerkinHorizEnstrophy K U 0) (galerkinVertEnstrophy K U 0)
  have h4 : ∀ t ≥ 0,
      (galerkinHorizEnstrophy K U t + 2 * ν * ∫ s in (0 : ℝ)..t, galerkinHorizPalinstrophy K U s =
          galerkinHorizEnstrophy K U 0) ∧
        (galerkinHorizEnstrophy K U t ≤ galerkinHorizEnstrophy K U 0) ∧
        (2 * ν * ∫ s in (0 : ℝ)..t, galerkinHorizPalinstrophy K U s ≤ galerkinHorizEnstrophy K U 0) :=
    fun _ ht => step35_25D_exact_horizontal_enstrophy_conservation_identity.2 K h0 ν hν.le U hsol h25 ht
  have h5 := step35_25D_vertical_component_global_H1_L2H2 K h0 ν hν U hsol h25
  intro T hT
  have hΩ_bound : ∀ t ≥ 0, galerkinEnstrophy K U t ≤ Ωmax := fun t ht => by
    rw [galerkinEnstrophy_add_vert_horiz35 K U t (hsol.divFree t)]
    exact add_le_add (h4 t ht).2.1 (h5 t ht).1
  have hp1 := hΩ_bound T hT
  have hPh_le : ∫ t in (0 : ℝ)..T, galerkinHorizPalinstrophy K U t ≤
      galerkinHorizEnstrophy K U 0 / (2 * ν) :=
    (le_div_iff₀ (by positivity : 0 < 2 * ν)).mpr (by rw [mul_comm]; exact (h4 T hT).2.2)
  have hP3_le : ∫ t in (0 : ℝ)..T, galerkinVertPalinstrophy K U t ≤
      (galerkinVertEnstrophy K U 0 / ν) * (1 + Bh * Real.exp Bh) := by
    have hv_le : ν * ∫ t in (0 : ℝ)..T, galerkinVertPalinstrophy K U t ≤
        galerkinVertEnstrophy K U 0 * (1 + Bh * Real.exp Bh) := by
      linarith [(h5 T hT).2, galerkinVertEnstrophy_nonneg35 K U T]
    have hdiv : ∫ t in (0 : ℝ)..T, galerkinVertPalinstrophy K U t ≤
        (galerkinVertEnstrophy K U 0 * (1 + Bh * Real.exp Bh)) / ν :=
      (le_div_iff₀ hν).mpr (by rw [mul_comm]; exact hv_le)
    rwa [div_mul_eq_mul_div]
  have hPh_cont := continuous_horizPalinstrophy35 K ν U hsol
  have hP3_cont := continuous_vertPalinstrophy35 K ν U hsol
  have hP_split :
      ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K U t =
        (∫ t in (0 : ℝ)..T, galerkinHorizPalinstrophy K U t) +
          ∫ t in (0 : ℝ)..T, galerkinVertPalinstrophy K U t := by
    have heq : galerkinPalinstrophy K U =
        fun t => galerkinHorizPalinstrophy K U t + galerkinVertPalinstrophy K U t :=
      funext (galerkinPalinstrophy_add_vert_horiz35 K U)
    rw [heq]
    exact intervalIntegral.integral_add (hPh_cont.intervalIntegrable 0 T) (hP3_cont.intervalIntegrable 0 T)
  have hp2 : ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K U t ≤ Pint := by
    rw [hP_split]
    exact add_le_add hPh_le hP3_le
  have hW_cont := continuous_wiener35 K ν U hsol
  have hP_cont := continuous_palinstrophy35 K ν U hsol
  have hW_pt : ∀ t : ℝ, (galerkinWienerNorm K U t) ^ 2 ≤ (4 / Real.pi ^ 4) * galerkinPalinstrophy K U t := by
    intro t
    have hW := step30_galerkin_wiener_le_palinstrophy K h0 U t
    have hsq := pow_le_pow_left₀ (galerkinWienerNorm_nonneg35 K U t) hW 2
    rw [mul_pow, Real.sq_sqrt (galerkinPalinstrophy_nonneg35 K U t)] at hsq
    calc
      (galerkinWienerNorm K U t) ^ 2 ≤ (2 / Real.pi ^ 2) ^ 2 * galerkinPalinstrophy K U t := hsq
      _ = (4 / Real.pi ^ 4) * galerkinPalinstrophy K U t := by ring
  have hint_W2 : IntervalIntegrable (fun t => (galerkinWienerNorm K U t) ^ 2) MeasureTheory.volume 0 T :=
    (hW_cont.pow 2).intervalIntegrable 0 T
  have hint_P_scaled :
      IntervalIntegrable (fun t => (4 / Real.pi ^ 4) * galerkinPalinstrophy K U t) MeasureTheory.volume 0 T :=
    (continuous_const.mul hP_cont).intervalIntegrable 0 T
  have hmono_W := intervalIntegral.integral_mono_on (μ := MeasureTheory.volume) hT
    hint_W2 hint_P_scaled (fun t _ => hW_pt t)
  rw [intervalIntegral.integral_const_mul] at hmono_W
  have hp3 : ∫ t in (0 : ℝ)..T, (galerkinWienerNorm K U t) ^ 2 ≤ (4 / Real.pi ^ 4) * Pint :=
    le_trans hmono_W (mul_le_mul_of_nonneg_left hp2 (by positivity))
  have hΩ_cont := continuous_enstrophy35 K ν U hsol
  have hE_leray := (step29_leray_hopf_energy_equality_and_bound K ν T U hsol hν.le hT).2.2
  have hΩ_int_le : ∫ t in (0 : ℝ)..T, galerkinEnstrophy K U t ≤ galerkinEnergy K U 0 / ν :=
    (le_div_iff₀ hν).mpr (by rw [mul_comm]; exact hE_leray)
  have hΩ2_pt : ∀ t ∈ Set.Icc (0 : ℝ) T, (galerkinEnstrophy K U t) ^ 2 ≤ Ωmax * galerkinEnstrophy K U t :=
    fun t ht => by
      rw [sq]
      exact mul_le_mul_of_nonneg_right (hΩ_bound t ht.1) (galerkinEnstrophy_nonneg35 K U t)
  have hint_Ω2 : IntervalIntegrable (fun t => (galerkinEnstrophy K U t) ^ 2) MeasureTheory.volume 0 T :=
    (hΩ_cont.pow 2).intervalIntegrable 0 T
  have hint_Ω_scaled : IntervalIntegrable (fun t => Ωmax * galerkinEnstrophy K U t) MeasureTheory.volume 0 T :=
    (continuous_const.mul hΩ_cont).intervalIntegrable 0 T
  have hmono_Ω2 := intervalIntegral.integral_mono_on (μ := MeasureTheory.volume) hT
    hint_Ω2 hint_Ω_scaled hΩ2_pt
  rw [intervalIntegral.integral_const_mul Ωmax] at hmono_Ω2
  have hΩmax_nn : 0 ≤ Ωmax := add_nonneg (galerkinHorizEnstrophy_nonneg35 K U 0)
    (mul_nonneg (galerkinVertEnstrophy_nonneg35 K U 0) (Real.exp_pos _).le)
  have hΩ2_le : ∫ t in (0 : ℝ)..T, (galerkinEnstrophy K U t) ^ 2 ≤ Ωmax * (galerkinEnergy K U 0 / ν) :=
    le_trans hmono_Ω2 (mul_le_mul_of_nonneg_left hΩ_int_le hΩmax_nn)
  have hp4 :
      ∫ t in (0 : ℝ)..T,
          ((3 / ν) * (galerkinWienerNorm K U t) ^ 2 +
            (54 / ν ^ 3) * (galerkinEnstrophy K U t) ^ 2) ≤ I_U := by
    have hsplit :
        ∫ t in (0 : ℝ)..T,
            ((3 / ν) * (galerkinWienerNorm K U t) ^ 2 +
              (54 / ν ^ 3) * (galerkinEnstrophy K U t) ^ 2) =
          (3 / ν) * (∫ t in (0 : ℝ)..T, (galerkinWienerNorm K U t) ^ 2) +
            (54 / ν ^ 3) * (∫ t in (0 : ℝ)..T, (galerkinEnstrophy K U t) ^ 2) := by
      have hint_W_s : IntervalIntegrable (fun t => (3 / ν) * (galerkinWienerNorm K U t) ^ 2) MeasureTheory.volume 0 T :=
        (continuous_const.mul (hW_cont.pow 2)).intervalIntegrable 0 T
      have hint_Ω_s : IntervalIntegrable (fun t => (54 / ν ^ 3) * (galerkinEnstrophy K U t) ^ 2) MeasureTheory.volume 0 T :=
        (continuous_const.mul (hΩ_cont.pow 2)).intervalIntegrable 0 T
      rw [intervalIntegral.integral_add hint_W_s hint_Ω_s,
        intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul]
    rw [hsplit]
    have h1 := mul_le_mul_of_nonneg_left hp3 (by positivity : (0 : ℝ) ≤ 3 / ν)
    have h2 := mul_le_mul_of_nonneg_left hΩ2_le (by positivity : (0 : ℝ) ≤ 54 / ν ^ 3)
    have heq_IU : (3 / ν) * ((4 / Real.pi ^ 4) * Pint) + (54 / ν ^ 3) * (Ωmax * (galerkinEnergy K U 0 / ν)) = I_U := by
      dsimp only [I_U, galerkinPerturbAmpFactor, Pint, Ωmax, Bh]
      field_simp [Real.pi_ne_zero, hν.ne']
      ring
    linarith
  exact ⟨hp1, hp2, hp3, hp4⟩

/-! ### Part III: Full 3D Perturbation Stability Around Large 2.5D & Large-Critical Witness (Theorems 7–10) -/

/-- **Full 3D Perturbation Enstrophy Differential Inequality**:
for any two Galerkin Navier–Stokes solutions `u, U` on `K` (`0 ∉ K`, `ν > 0`) and `w := u - U`,
1. `HasDerivAt (galerkinEnstrophy K w) (Ωw' t) t`,
2. `Ωw'(t) + 2ν P_w(t) ≤ (2ν/3) P_w(t) + ((3/ν) ‖U(t)‖_A² + (54/ν³) Ω_U(t)²) Ω_w(t) + (4/π²) √(Ω_w(t)) P_w(t)`,
3. Under the small-enstrophy stability gate `Ω_w(t) ≤ π⁴ ν² / 144`, the nonlinear self-stretching
   absorbs completely into dissipation:
   `Ωw'(t) + ν P_w(t) ≤ ((3/ν) ‖U(t)‖_A² + (54/ν³) Ω_U(t)²) Ω_w(t)`. -/
theorem step35_3D_perturbation_enstrophy_differential_inequality
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u U : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hsol_u : IsGalerkinNSSolution K ν u) (hsol_U : IsGalerkinNSSolution K ν U) :
    let w : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ := fun t k r => u t k r - U t k r
    let Ωw' : ℝ → ℝ := fun t =>
      -2 * ν * galerkinPalinstrophy K w t -
        2 * (bilinearEnstrophyPairing K (U t) (w t) (w t) +
          bilinearEnstrophyPairing K (w t) (U t) (w t) +
          bilinearEnstrophyPairing K (w t) (w t) (w t))
    (∀ t : ℝ, HasDerivAt (galerkinEnstrophy K w) (Ωw' t) t) ∧
      (∀ t : ℝ,
        Ωw' t + 2 * ν * galerkinPalinstrophy K w t ≤
          (2 * ν / 3) * galerkinPalinstrophy K w t +
            ((3 / ν) * (galerkinWienerNorm K U t) ^ 2 +
              (54 / ν ^ 3) * (galerkinEnstrophy K U t) ^ 2) * galerkinEnstrophy K w t +
            (4 / Real.pi ^ 2) * Real.sqrt (galerkinEnstrophy K w t) * galerkinPalinstrophy K w t) ∧
      (∀ t : ℝ, galerkinEnstrophy K w t ≤ Real.pi ^ 4 * ν ^ 2 / 144 →
        Ωw' t + ν * galerkinPalinstrophy K w t ≤
          ((3 / ν) * (galerkinWienerNorm K U t) ^ 2 +
            (54 / ν ^ 3) * (galerkinEnstrophy K U t) ^ 2) * galerkinEnstrophy K w t) := by
  dsimp only
  set w : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ := fun t k r => u t k r - U t k r
  set Ωw' : ℝ → ℝ := fun t =>
    -2 * ν * galerkinPalinstrophy K w t -
      2 * (bilinearEnstrophyPairing K (U t) (w t) (w t) +
        bilinearEnstrophyPairing K (w t) (U t) (w t) +
        bilinearEnstrophyPairing K (w t) (w t) (w t))
  have hdiv_w : ∀ t : ℝ, IsDivFreeOn K (w t) := fun t k hk => by
    dsimp only [w]
    have hsplit : ∑ r : Fin 3, ((k r : ℤ) : ℂ) * (u t k r - U t k r) =
        (∑ r : Fin 3, ((k r : ℤ) : ℂ) * u t k r) - ∑ r : Fin 3, ((k r : ℤ) : ℂ) * U t k r := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun r _ => by ring
    rw [hsplit, hsol_u.divFree t k hk, hsol_U.divFree t k hk, sub_zero]
  have hp1 : ∀ t : ℝ, HasDerivAt (galerkinEnstrophy K w) (Ωw' t) t := by
    intro t
    have hfun : galerkinEnstrophy K w =
        fun s => ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖w s k r‖ ^ 2 := by
      funext s; exact galerkinEnstrophy_time_eq_weighted_sum35 K w s (hdiv_w s)
    have hadv_diff : ∀ k ∈ K, ∀ r : Fin 3,
        galerkinAdvection K (u t) (u t) k r - galerkinAdvection K (U t) (U t) k r =
          galerkinAdvection K (U t) (w t) k r +
          galerkinAdvection K (w t) (U t) k r +
          galerkinAdvection K (w t) (w t) k r := fun k _ r => by
      unfold galerkinAdvection
      have hterm : ∀ p q : Fin 3 → ℤ,
          (if p + q = k then (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r else 0) -
              (if p + q = k then (∑ j : Fin 3, U t p j * ((q j : ℤ) : ℂ)) * U t q r else 0) =
            (if p + q = k then (∑ j : Fin 3, U t p j * ((q j : ℤ) : ℂ)) * w t q r else 0) +
            (if p + q = k then (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) * U t q r else 0) +
            (if p + q = k then (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) * w t q r else 0) := fun p q => by
        by_cases hpq : p + q = k
        · simp only [hpq, ↓reduceIte]
          have hdot :
              ∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ) =
                (∑ j : Fin 3, U t p j * ((q j : ℤ) : ℂ)) +
                  (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) := by
            rw [← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun j _ => ?_
            dsimp only [w]; ring
          have hu_split : u t q r = U t q r + w t q r := by dsimp only [w]; ring
          rw [hdot, hu_split]; ring
        · simp [hpq]
      rw [← mul_sub, ← Finset.sum_sub_distrib]
      have hs :
          (∑ p ∈ K, ((∑ q ∈ K, if p + q = k then (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r else 0) -
              ∑ q ∈ K, if p + q = k then (∑ j : Fin 3, U t p j * ((q j : ℤ) : ℂ)) * U t q r else 0)) =
            (∑ p ∈ K, ∑ q ∈ K, if p + q = k then (∑ j : Fin 3, U t p j * ((q j : ℤ) : ℂ)) * w t q r else 0) +
            (∑ p ∈ K, ∑ q ∈ K, if p + q = k then (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) * U t q r else 0) +
            (∑ p ∈ K, ∑ q ∈ K, if p + q = k then (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) * w t q r else 0) := by
          simp_rw [← Finset.sum_sub_distrib, hterm, Finset.sum_add_distrib]
      rw [hs]; ring
    have hmode : ∀ k ∈ K,
        HasDerivAt (fun s => 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖w s k r‖ ^ 2)
          (4 * Real.pi ^ 2 * normSq3R (kVec k) *
            (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ∑ r : Fin 3, ‖w t k r‖ ^ 2 -
              2 * ((∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (U t) (w t) k r).re) +
                (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (U t) k r).re) +
                (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (w t) k r).re)))) t := by
      intro k hk
      have hw_ode : ∀ r : Fin 3,
          HasDerivAt (fun s => w s k r)
            (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * w t k r -
              (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                lerayProjMode k (galerkinAdvection K (U t) (U t) k) r)) t := fun r => by
        have hd := (hsol_u.ode t k hk r).sub (hsol_U.ode t k hk r)
        convert hd using 1
        dsimp only [w]
        ring
      have hode_sum_0 :
          HasDerivAt (fun s => ∑ r : Fin 3, ‖w s k r‖ ^ 2)
            (∑ r : Fin 3, 2 * (star (w t k r) *
              (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * w t k r -
                (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                  lerayProjMode k (galerkinAdvection K (U t) (U t) k) r))).re) t :=
        HasDerivAt.fun_sum fun r _ => hasDerivAt_norm_sq_complex35 (hw_ode r)
      have hode_sum := hode_sum_0.const_mul (4 * Real.pi ^ 2 * normSq3R (kVec k))
      have hleray_diff :
          (∑ r : Fin 3, (star (w t k r) *
              (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                lerayProjMode k (galerkinAdvection K (U t) (U t) k) r)).re) =
            (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (U t) (w t) k r).re) +
              (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (U t) k r).re) +
              (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (w t) k r).re) := by
        have hdrop : ∀ v : Fin 3 → ℂ,
            ∑ r : Fin 3, star (w t k r) * lerayProjMode k v r =
              ∑ r : Fin 3, star (w t k r) * v r := fun v => by
          rw [step29_lerayProjMode_hermitian]
          refine Finset.sum_congr rfl fun r _ => ?_
          rw [step29_lerayProjMode_fix_div_free k (w t k) (hdiv_w t k hk) r]
        have hsum_C :
            (∑ r : Fin 3, star (w t k r) *
                (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                  lerayProjMode k (galerkinAdvection K (U t) (U t) k) r)) =
              (∑ r : Fin 3, star (w t k r) * galerkinAdvection K (U t) (w t) k r) +
                (∑ r : Fin 3, star (w t k r) * galerkinAdvection K (w t) (U t) k r) +
                (∑ r : Fin 3, star (w t k r) * galerkinAdvection K (w t) (w t) k r) := by
          simp_rw [mul_sub, Finset.sum_sub_distrib, hdrop, ← Finset.sum_sub_distrib, ← mul_sub]
          have heq_r : ∀ r : Fin 3,
              star (w t k r) * (galerkinAdvection K (u t) (u t) k r - galerkinAdvection K (U t) (U t) k r) =
                star (w t k r) * galerkinAdvection K (U t) (w t) k r +
                star (w t k r) * galerkinAdvection K (w t) (U t) k r +
                star (w t k r) * galerkinAdvection K (w t) (w t) k r := fun r => by
            rw [hadv_diff k hk r]; ring
          simp_rw [heq_r, Finset.sum_add_distrib]
        have hre := congrArg Complex.re hsum_C
        simpa [re_finset_sum35] using hre
      have hsub_r : ∀ r : Fin 3,
          2 * (star (w t k r) *
              (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * w t k r -
                (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                  lerayProjMode k (galerkinAdvection K (U t) (U t) k) r))).re =
            -2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ‖w t k r‖ ^ 2 -
              2 * (star (w t k r) *
                (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                  lerayProjMode k (galerkinAdvection K (U t) (U t) k) r)).re := by
        intro r
        have hconj : star (w t k r) * w t k r = ((‖w t k r‖ ^ 2 : ℝ) : ℂ) := by
          rw [mul_comm, Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq, Complex.ofReal_pow]
        have halg :
            star (w t k r) *
                (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * w t k r -
                  (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                    lerayProjMode k (galerkinAdvection K (U t) (U t) k) r)) =
              -((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * ((‖w t k r‖ ^ 2 : ℝ) : ℂ) -
                star (w t k r) *
                  (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                    lerayProjMode k (galerkinAdvection K (U t) (U t) k) r) := by
          calc
            star (w t k r) *
                (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * w t k r -
                  (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                    lerayProjMode k (galerkinAdvection K (U t) (U t) k) r))
                = -((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * (star (w t k r) * w t k r) -
                    star (w t k r) *
                      (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                        lerayProjMode k (galerkinAdvection K (U t) (U t) k) r) := by ring
            _ = _ := by rw [hconj]
        rw [halg, Complex.sub_re, neg_mul, ← Complex.ofReal_mul, Complex.neg_re, Complex.ofReal_re]
        ring
      convert hode_sum using 1
      simp_rw [hsub_r, Finset.sum_sub_distrib, ← Finset.mul_sum, hleray_diff]
    have hsum := HasDerivAt.fun_sum hmode
    have heq_deriv :
        (∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) *
            (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ∑ r : Fin 3, ‖w t k r‖ ^ 2 -
              2 * ((∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (U t) (w t) k r).re) +
                (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (U t) k r).re) +
                (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (w t) k r).re)))) =
          Ωw' t := by
      dsimp only [Ωw', bilinearEnstrophyPairing, galerkinPalinstrophy]
      have hsplit : ∀ k ∈ K,
          4 * Real.pi ^ 2 * normSq3R (kVec k) *
              (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ∑ r : Fin 3, ‖w t k r‖ ^ 2 -
                2 * ((∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (U t) (w t) k r).re) +
                  (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (U t) k r).re) +
                  (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (w t) k r).re))) =
            (-2 * ν) * (16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2 * ∑ r : Fin 3, ‖w t k r‖ ^ 2) -
              2 * (4 * Real.pi ^ 2 * normSq3R (kVec k) *
                  (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (U t) (w t) k r).re) +
                4 * Real.pi ^ 2 * normSq3R (kVec k) *
                  (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (U t) k r).re) +
                4 * Real.pi ^ 2 * normSq3R (kVec k) *
                  (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (w t) k r).re)) := fun k _ => by
        ring
      rw [Finset.sum_congr rfl hsplit, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
        Finset.sum_add_distrib, Finset.sum_add_distrib]
    rw [hfun]
    exact heq_deriv ▸ hsum
  have hp2 : ∀ t : ℝ,
      Ωw' t + 2 * ν * galerkinPalinstrophy K w t ≤
        (2 * ν / 3) * galerkinPalinstrophy K w t +
          ((3 / ν) * (galerkinWienerNorm K U t) ^ 2 +
            (54 / ν ^ 3) * (galerkinEnstrophy K U t) ^ 2) * galerkinEnstrophy K w t +
          (4 / Real.pi ^ 2) * Real.sqrt (galerkinEnstrophy K w t) * galerkinPalinstrophy K w t := by
    intro t
    have hb1 := (step35_bilinear_enstrophy_stretching_wiener_bound K h0 ν hν (U t) (w t) (w t)
      (hdiv_w t)).2.1
    have hb2 := (step35_bilinear_enstrophy_stretching_wiener_bound K h0 ν hν (w t) (U t) (w t)
      (hsol_U.divFree t)).2.2.1 (hdiv_w t)
    have hb3 := (step35_bilinear_enstrophy_stretching_wiener_bound K h0 ν hν (w t) (w t) (w t)
      (hdiv_w t)).1
    have hWw := step30_galerkin_wiener_le_palinstrophy K h0 w t
    have hprod3 : 2 * |bilinearEnstrophyPairing K (w t) (w t) (w t)| ≤
        (4 / Real.pi ^ 2) * Real.sqrt (galerkinEnstrophy K w t) * galerkinPalinstrophy K w t := by
      have hm := mul_le_mul_of_nonneg_right hWw
        (mul_nonneg (Real.sqrt_nonneg (galerkinEnstrophy K w t))
          (Real.sqrt_nonneg (galerkinPalinstrophy K w t)))
      have hsqP : Real.sqrt (galerkinPalinstrophy K w t) * Real.sqrt (galerkinPalinstrophy K w t) =
          galerkinPalinstrophy K w t := Real.mul_self_sqrt (galerkinPalinstrophy_nonneg35 K w t)
      have heq2 :
          2 * (((2 / Real.pi ^ 2) * Real.sqrt (galerkinPalinstrophy K w t)) *
              (Real.sqrt (galerkinEnstrophy K w t) * Real.sqrt (galerkinPalinstrophy K w t))) =
            (4 / Real.pi ^ 2) * Real.sqrt (galerkinEnstrophy K w t) * galerkinPalinstrophy K w t := by
        rw [mul_assoc (2 / Real.pi ^ 2), mul_left_comm (Real.sqrt (galerkinPalinstrophy K w t)), hsqP]
        ring
      change |bilinearEnstrophyPairing K (w t) (w t) (w t)| ≤
        (∑ p ∈ K, vecNorm3C (w t p)) *
          Real.sqrt (galerkinEnstrophy K w t) * Real.sqrt (galerkinPalinstrophy K w t) at hb3
      change (∑ p ∈ K, vecNorm3C (w t p)) *
          (Real.sqrt (galerkinEnstrophy K w t) * Real.sqrt (galerkinPalinstrophy K w t)) ≤
        ((2 / Real.pi ^ 2) * Real.sqrt (galerkinPalinstrophy K w t)) *
          (Real.sqrt (galerkinEnstrophy K w t) * Real.sqrt (galerkinPalinstrophy K w t)) at hm
      rw [mul_assoc] at hb3
      linarith [hb3, hm, heq2]
    change 2 * |bilinearEnstrophyPairing K (U t) (w t) (w t)| ≤
      (ν / 3) * galerkinPalinstrophy K w t +
        (3 / ν) * (galerkinWienerNorm K U t) ^ 2 * galerkinEnstrophy K w t at hb1
    change 2 * |bilinearEnstrophyPairing K (w t) (U t) (w t)| ≤
      (ν / 3) * galerkinPalinstrophy K w t +
        (54 / ν ^ 3) * (galerkinEnstrophy K U t) ^ 2 * galerkinEnstrophy K w t at hb2
    have hneg_tot :
        -(bilinearEnstrophyPairing K (U t) (w t) (w t) +
            bilinearEnstrophyPairing K (w t) (U t) (w t) +
            bilinearEnstrophyPairing K (w t) (w t) (w t)) ≤
          |bilinearEnstrophyPairing K (U t) (w t) (w t)| +
            |bilinearEnstrophyPairing K (w t) (U t) (w t)| +
            |bilinearEnstrophyPairing K (w t) (w t) (w t)| := by
      linarith [neg_le_abs (bilinearEnstrophyPairing K (U t) (w t) (w t)),
        neg_le_abs (bilinearEnstrophyPairing K (w t) (U t) (w t)),
        neg_le_abs (bilinearEnstrophyPairing K (w t) (w t) (w t))]
    dsimp only [Ωw']
    linarith
  have hp3 : ∀ t : ℝ, galerkinEnstrophy K w t ≤ Real.pi ^ 4 * ν ^ 2 / 144 →
      Ωw' t + ν * galerkinPalinstrophy K w t ≤
        ((3 / ν) * (galerkinWienerNorm K U t) ^ 2 +
          (54 / ν ^ 3) * (galerkinEnstrophy K U t) ^ 2) * galerkinEnstrophy K w t := by
    intro t hsmall
    have hsq : galerkinEnstrophy K w t ≤ (Real.pi ^ 2 * ν / 12) ^ 2 := by
      linarith [show (Real.pi ^ 2 * ν / 12) ^ 2 = Real.pi ^ 4 * ν ^ 2 / 144 by ring]
    have hrt : Real.sqrt (galerkinEnstrophy K w t) ≤ Real.pi ^ 2 * ν / 12 := by
      calc
        Real.sqrt (galerkinEnstrophy K w t) ≤ Real.sqrt ((Real.pi ^ 2 * ν / 12) ^ 2) :=
          Real.sqrt_le_sqrt hsq
        _ = Real.pi ^ 2 * ν / 12 := Real.sqrt_sq (by positivity)
    have hm := mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left hrt (by positivity : (0 : ℝ) ≤ 4 / Real.pi ^ 2))
      (galerkinPalinstrophy_nonneg35 K w t)
    have hsimp : (4 / Real.pi ^ 2) * (Real.pi ^ 2 * ν / 12) * galerkinPalinstrophy K w t =
        (ν / 3) * galerkinPalinstrophy K w t := by
      field_simp [Real.pi_ne_zero]; ring
    linarith [hp2 t]
  exact ⟨hp1, hp2, hp3⟩

/-- **Full 3D Global Stability & Uniform Regularity Around Large 2.5D Manifolds**:
for any symmetric `K` (`0 ∉ K`), `ν > 0`, large 2.5D solution `U`, and full 3D solution `u` (`w := u - U`),
whenever the weighted perturbation threshold holds:
`Ω_w(0) * exp(I_U) < π⁴ ν² / 144`,
for ALL `T ≥ 0` uniformly in `K`:
1. `Ω_w(T) < π⁴ ν² / 144`,
2. `Ω_w(T) ≤ Ω_w(0) * exp(I_U)`,
3. `Ω_w(T) + ν ∫_0^T P_w(t) dt ≤ Ω_w(0) * (1 + I_U * exp(I_U))`,
4. `Ω_u(T) ≤ 2 Ωmax + 2 Ω_w(0) * exp(I_U)`,
5. `∫_0^T P_u(t) dt ≤ 2 Pint + (2 / ν) Ω_w(0) * (1 + I_U * exp(I_U))`. -/
theorem step35_3D_perturbation_global_stability_around_large_25D
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u U : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hsol_u : IsGalerkinNSSolution K ν u) (hsol_U : IsGalerkinNSSolution K ν U)
    (h25 : Is25DFourierField K (U 0)) :
    let w : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ := fun t k r => u t k r - U t k r
    let Bh : ℝ := 2 / (Real.pi ^ 4 * ν ^ 2) * galerkinHorizEnstrophy K U 0
    let Ωmax : ℝ := galerkinHorizEnstrophy K U 0 + galerkinVertEnstrophy K U 0 * Real.exp Bh
    let Pint : ℝ := galerkinHorizEnstrophy K U 0 / (2 * ν) +
      (galerkinVertEnstrophy K U 0 / ν) * (1 + Bh * Real.exp Bh)
    let I_U : ℝ := galerkinPerturbAmpFactor ν (galerkinEnergy K U 0)
      (galerkinHorizEnstrophy K U 0) (galerkinVertEnstrophy K U 0)
    galerkinEnstrophy K w 0 * Real.exp I_U < Real.pi ^ 4 * ν ^ 2 / 144 →
      ∀ T ≥ 0,
        galerkinEnstrophy K w T < Real.pi ^ 4 * ν ^ 2 / 144 ∧
          galerkinEnstrophy K w T ≤ galerkinEnstrophy K w 0 * Real.exp I_U ∧
          galerkinEnstrophy K w T + ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K w t ≤
            galerkinEnstrophy K w 0 * (1 + I_U * Real.exp I_U) ∧
          galerkinEnstrophy K u T ≤ 2 * Ωmax + 2 * galerkinEnstrophy K w 0 * Real.exp I_U ∧
          ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t ≤
            2 * Pint + (2 / ν) * galerkinEnstrophy K w 0 * (1 + I_U * Real.exp I_U) := by
  dsimp only
  set w : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ := fun t k r => u t k r - U t k r
  set Bh : ℝ := 2 / (Real.pi ^ 4 * ν ^ 2) * galerkinHorizEnstrophy K U 0
  set Ωmax : ℝ := galerkinHorizEnstrophy K U 0 + galerkinVertEnstrophy K U 0 * Real.exp Bh
  set Pint : ℝ := galerkinHorizEnstrophy K U 0 / (2 * ν) +
    (galerkinVertEnstrophy K U 0 / ν) * (1 + Bh * Real.exp Bh)
  set I_U : ℝ := galerkinPerturbAmpFactor ν (galerkinEnergy K U 0)
    (galerkinHorizEnstrophy K U 0) (galerkinVertEnstrophy K U 0)
  intro hsmall
  have hI_nn : 0 ≤ I_U := galerkinPerturbAmpFactor_nonneg35 hν (galerkinEnergy_nonneg35 K U 0)
    (galerkinHorizEnstrophy_nonneg35 K U 0) (galerkinVertEnstrophy_nonneg35 K U 0)
  have hM0 : galerkinEnstrophy K w 0 < Real.pi ^ 4 * ν ^ 2 / 144 := by
    have h1 : 1 ≤ Real.exp I_U := Real.one_le_exp hI_nn
    have hle : galerkinEnstrophy K w 0 ≤ galerkinEnstrophy K w 0 * Real.exp I_U :=
      le_mul_of_one_le_right (galerkinEnstrophy_nonneg35 K w 0) h1
    exact lt_of_le_of_lt hle hsmall
  have hmode_u : ∀ {k}, k ∈ K → ∀ r, Continuous (fun t => u t k r) :=
    fun hk r => continuous_mode35 K ν u hsol_u hk r
  have hmode_U : ∀ {k}, k ∈ K → ∀ r, Continuous (fun t => U t k r) :=
    fun hk r => continuous_mode35 K ν U hsol_U hk r
  have hmode_w : ∀ {k}, k ∈ K → ∀ r, Continuous (fun t => w t k r) :=
    fun hk r => (hmode_u hk r).sub (hmode_U hk r)
  have hdiv_w : ∀ t : ℝ, IsDivFreeOn K (w t) := fun t k hk => by
    dsimp only [w]
    have hsplit : ∑ r : Fin 3, ((k r : ℤ) : ℂ) * (u t k r - U t k r) =
        (∑ r : Fin 3, ((k r : ℤ) : ℂ) * u t k r) - ∑ r : Fin 3, ((k r : ℤ) : ℂ) * U t k r := by
      rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun r _ => by ring
    rw [hsplit, hsol_u.divFree t k hk, hsol_U.divFree t k hk, sub_zero]
  have hΩw_cont : Continuous (galerkinEnstrophy K w) := by
    unfold galerkinEnstrophy fourierVort3 cross3C
    refine continuous_finsetSum K fun k hk => continuous_finsetSum Finset.univ fun r _ => ?_
    refine (Continuous.norm (Continuous.const_mul ?_ _)).pow 2
    fin_cases r <;> dsimp <;>
      first
      | exact (continuous_const.mul (hmode_w hk 2)).sub (continuous_const.mul (hmode_w hk 1))
      | exact (continuous_const.mul (hmode_w hk 0)).sub (continuous_const.mul (hmode_w hk 2))
      | exact (continuous_const.mul (hmode_w hk 1)).sub (continuous_const.mul (hmode_w hk 0))
  have hPw_cont : Continuous (galerkinPalinstrophy K w) := by
    unfold galerkinPalinstrophy
    exact continuous_finsetSum K fun k hk =>
      continuous_const.mul (continuous_finsetSum Finset.univ fun r _ => (hmode_w hk r).norm.pow 2)
  have hW_cont := continuous_wiener35 K ν U hsol_U
  have hΩU_cont := continuous_enstrophy35 K ν U hsol_U
  let g : ℝ → ℝ := fun t =>
    (3 / ν) * (galerkinWienerNorm K U t) ^ 2 + (54 / ν ^ 3) * (galerkinEnstrophy K U t) ^ 2
  have hg_cont : Continuous g :=
    (continuous_const.mul (hW_cont.pow 2)).add (continuous_const.mul (hΩU_cont.pow 2))
  have h6 := step35_25D_arbitrarily_large_data_full_global_regularity_and_stability_budget
    K h0 ν hν U hsol_U h25
  have h7 := step35_3D_perturbation_enstrophy_differential_inequality K h0 ν hν u U hsol_u hsol_U
  let Ωw' : ℝ → ℝ := fun t =>
    -2 * ν * galerkinPalinstrophy K w t -
      2 * (bilinearEnstrophyPairing K (U t) (w t) (w t) +
        bilinearEnstrophyPairing K (w t) (U t) (w t) +
        bilinearEnstrophyPairing K (w t) (w t) (w t))
  let M : ℝ := Real.pi ^ 4 * ν ^ 2 / 144
  have htrap : ∀ t ≥ 0, galerkinEnstrophy K w t < M := by
    by_contra hnot
    push Not at hnot
    rcases hnot with ⟨t₁, ht₁, hge⟩
    let S : Set ℝ := Set.Icc (-t₁) 0 ∩ (fun s => galerkinEnstrophy K w (-s)) ⁻¹' Set.Ici M
    have hS_ne : S.Nonempty := ⟨-t₁, ⟨⟨le_rfl, neg_nonpos.mpr ht₁⟩, by simpa using hge⟩⟩
    have hS_bdd : BddAbove S := ⟨0, fun _ hx => hx.1.2⟩
    have hS_closed : IsClosed S :=
      (hΩw_cont.comp continuous_neg).continuousOn.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici
    let s₀ := sSup S
    have hs₀_mem : s₀ ∈ S := hS_closed.csSup_mem hS_ne hS_bdd
    let t₀ := -s₀
    have ht₀_ge : 0 ≤ t₀ := neg_nonneg.mpr hs₀_mem.1.2
    have ht₀_M : M ≤ galerkinEnstrophy K w t₀ := by simpa [t₀] using hs₀_mem.2
    have ht₀_pos : 0 < t₀ := lt_of_le_of_ne ht₀_ge fun heq => by
      rw [← heq] at ht₀_M
      dsimp only [M] at ht₀_M
      linarith [ht₀_M, hM0]
    have hlt_before : ∀ t ∈ Set.Ico 0 t₀, galerkinEnstrophy K w t < M := by
      intro t ht
      by_contra hnot_lt
      have hge_t : M ≤ galerkinEnstrophy K w t := le_of_not_gt hnot_lt
      have ht_le_t1 : t ≤ t₁ := le_trans ht.2.le (neg_le.mp hs₀_mem.1.1)
      have hmem : -t ∈ S := ⟨⟨neg_le_neg ht_le_t1, neg_nonpos.mpr ht.1⟩, by simpa using hge_t⟩
      have hs := le_csSup hS_bdd hmem
      linarith [ht.2]
    have ht₀_le_M : galerkinEnstrophy K w t₀ ≤ M := by
      let seq : ℕ → ℝ := fun n => t₀ * (1 - 1 / ((n : ℝ) + 2))
      have hseq_lt : ∀ n : ℕ, galerkinEnstrophy K w (seq n) ≤ M := fun n => by
        have hpos_d : (0 : ℝ) < (n : ℝ) + 2 := by positivity
        have h1d : 1 / ((n : ℝ) + 2) < 1 := (div_lt_one hpos_d).mpr (by linarith)
        have hge0 : 0 ≤ 1 - 1 / ((n : ℝ) + 2) := by linarith
        have hlt1 : 1 - 1 / ((n : ℝ) + 2) < 1 := by
          have : 0 < 1 / ((n : ℝ) + 2) := by positivity
          linarith
        have hm0 : 0 ≤ seq n := mul_nonneg ht₀_ge hge0
        have hm1 : seq n < t₀ := mul_lt_of_lt_one_right ht₀_pos hlt1
        exact (hlt_before (seq n) ⟨hm0, hm1⟩).le
      have hseq_tend : Tendsto seq atTop (𝓝 t₀) := by
        have htend0 : Tendsto (fun n : ℕ => (1 : ℝ) / (((n + 1 : ℕ) : ℝ) + 1)) atTop (𝓝 0) :=
          tendsto_one_div_add_atTop_nhds_zero_nat.comp (tendsto_add_atTop_nat 1)
        have htend1 : Tendsto (fun n : ℕ => 1 - (1 : ℝ) / ((n : ℝ) + 2)) atTop (𝓝 (1 - 0)) := by
          have heq : (fun n : ℕ => (1 : ℝ) / (((n + 1 : ℕ) : ℝ) + 1)) =
              fun n : ℕ => (1 : ℝ) / ((n : ℝ) + 2) := by
            ext n; push_cast; ring
          rw [heq] at htend0
          exact tendsto_const_nhds.sub htend0
        simpa [seq] using tendsto_const_nhds.mul htend1
      exact le_of_tendsto (hΩw_cont.continuousAt.tendsto.comp hseq_tend) (Eventually.of_forall hseq_lt)
    have hinterval : ∀ t ∈ Set.Icc 0 t₀, galerkinEnstrophy K w t ≤ M := fun t ht => by
      by_cases heq : t = t₀
      · subst heq; exact ht₀_le_M
      · exact (hlt_before t ⟨ht.1, lt_of_le_of_ne ht.2 heq⟩).le
    have hineq_t0 : ∀ t ∈ Set.Icc 0 t₀, Ωw' t ≤ g t * galerkinEnstrophy K w t := fun t ht => by
      have hsub := h7.2.2 t (hinterval t ht)
      linarith [mul_nonneg hν.le (galerkinPalinstrophy_nonneg35 K w t)]
    have hgron_t0 := step29_smooth_gronwall_bound ht₀_ge (galerkinEnstrophy K w) Ωw' g hg_cont
      (fun t _ => h7.1 t) hineq_t0
    have hg_int := (h6 t₀ ht₀_ge).2.2.2
    have hgron_lt : galerkinEnstrophy K w t₀ < M := by
      have hm := le_trans hgron_t0
        (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hg_int) (galerkinEnstrophy_nonneg35 K w 0))
      exact lt_of_le_of_lt hm hsmall
    linarith
  intro T hT
  have hp1 := htrap T hT
  have hineq_T : ∀ t ∈ Set.Icc 0 T, Ωw' t ≤ g t * galerkinEnstrophy K w t := fun t ht => by
    have hsub := h7.2.2 t (htrap t ht.1).le
    linarith [mul_nonneg hν.le (galerkinPalinstrophy_nonneg35 K w t)]
  have hgron_T := step29_smooth_gronwall_bound hT (galerkinEnstrophy K w) Ωw' g hg_cont
    (fun t _ => h7.1 t) hineq_T
  have hg_int_T := (h6 T hT).2.2.2
  have hp2 : galerkinEnstrophy K w T ≤ galerkinEnstrophy K w 0 * Real.exp I_U :=
    le_trans hgron_T (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hg_int_T)
      (galerkinEnstrophy_nonneg35 K w 0))
  have hΩw'_cont : Continuous Ωw' := by
    dsimp only [Ωw', bilinearEnstrophyPairing]
    refine (continuous_const.mul hPw_cont).sub
      (continuous_const.mul (((continuous_finsetSum K fun k hk => continuous_const.mul
        (continuous_finsetSum Finset.univ fun r _ => Complex.continuous_re.comp ?_)).add
        (continuous_finsetSum K fun k hk => continuous_const.mul
          (continuous_finsetSum Finset.univ fun r _ => Complex.continuous_re.comp ?_))).add
        (continuous_finsetSum K fun k hk => continuous_const.mul
          (continuous_finsetSum Finset.univ fun r _ => Complex.continuous_re.comp ?_))))
    · refine (hmode_w hk r).star.mul ?_
      unfold galerkinAdvection
      refine continuous_const.mul (continuous_finsetSum K fun p hp => continuous_finsetSum K fun q hq => ?_)
      by_cases hpq : p + q = k
      · simp only [hpq, ↓reduceIte]
        exact (continuous_finsetSum Finset.univ fun j _ => (hmode_U hp j).mul continuous_const).mul (hmode_w hq r)
      · simp only [hpq, ↓reduceIte]; exact continuous_const
    · refine (hmode_w hk r).star.mul ?_
      unfold galerkinAdvection
      refine continuous_const.mul (continuous_finsetSum K fun p hp => continuous_finsetSum K fun q hq => ?_)
      by_cases hpq : p + q = k
      · simp only [hpq, ↓reduceIte]
        exact (continuous_finsetSum Finset.univ fun j _ => (hmode_w hp j).mul continuous_const).mul (hmode_U hq r)
      · simp only [hpq, ↓reduceIte]; exact continuous_const
    · refine (hmode_w hk r).star.mul ?_
      unfold galerkinAdvection
      refine continuous_const.mul (continuous_finsetSum K fun p hp => continuous_finsetSum K fun q hq => ?_)
      by_cases hpq : p + q = k
      · simp only [hpq, ↓reduceIte]
        exact (continuous_finsetSum Finset.univ fun j _ => (hmode_w hp j).mul continuous_const).mul (hmode_w hq r)
      · simp only [hpq, ↓reduceIte]; exact continuous_const
  have hbound_int : ∀ t ∈ Set.Icc (0 : ℝ) T,
      Ωw' t + ν * galerkinPalinstrophy K w t ≤ g t * (galerkinEnstrophy K w 0 * Real.exp I_U) := by
    intro t ht
    have hgt_T := step29_smooth_gronwall_bound ht.1 (galerkinEnstrophy K w) Ωw' g hg_cont
      (fun s _ => h7.1 s) (fun s hs => by
        have hs0 : 0 ≤ s := hs.1
        linarith [h7.2.2 s (htrap s hs0).le, mul_nonneg hν.le (galerkinPalinstrophy_nonneg35 K w s)])
    have hgt : galerkinEnstrophy K w t ≤ galerkinEnstrophy K w 0 * Real.exp I_U :=
      le_trans hgt_T (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (h6 t ht.1).2.2.2)
        (galerkinEnstrophy_nonneg35 K w 0))
    have hg_nn : 0 ≤ g t := by dsimp only [g]; positivity
    exact le_trans (h7.2.2 t (htrap t ht.1).le) (mul_le_mul_of_nonneg_left hgt hg_nn)
  have hint_l : IntervalIntegrable (fun t => Ωw' t + ν * galerkinPalinstrophy K w t) MeasureTheory.volume 0 T :=
    (hΩw'_cont.add (continuous_const.mul hPw_cont)).intervalIntegrable 0 T
  have hint_r : IntervalIntegrable (fun t => g t * (galerkinEnstrophy K w 0 * Real.exp I_U)) MeasureTheory.volume 0 T :=
    (hg_cont.mul continuous_const).intervalIntegrable 0 T
  have hmono := intervalIntegral.integral_mono_on (μ := MeasureTheory.volume) hT hint_l hint_r hbound_int
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun t _ => h7.1 t) (hΩw'_cont.intervalIntegrable 0 T)
  have hint_nuPw : IntervalIntegrable (fun t => ν * galerkinPalinstrophy K w t) MeasureTheory.volume 0 T :=
    (continuous_const.mul hPw_cont).intervalIntegrable 0 T
  rw [intervalIntegral.integral_add (hΩw'_cont.intervalIntegrable 0 T) hint_nuPw,
    intervalIntegral.integral_const_mul, intervalIntegral.integral_mul_const, hftc] at hmono
  have hm := mul_le_mul_of_nonneg_right hg_int_T
    (mul_nonneg (galerkinEnstrophy_nonneg35 K w 0) (Real.exp_pos I_U).le)
  have hp3 : galerkinEnstrophy K w T + ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K w t ≤
      galerkinEnstrophy K w 0 * (1 + I_U * Real.exp I_U) := by
    linarith
  have hΩ_tri : ∀ t : ℝ, galerkinEnstrophy K u t ≤ 2 * galerkinEnstrophy K U t + 2 * galerkinEnstrophy K w t := by
    intro t
    rw [galerkinEnstrophy_time_eq_weighted_sum35 K u t (hsol_u.divFree t),
      galerkinEnstrophy_time_eq_weighted_sum35 K U t (hsol_U.divFree t),
      galerkinEnstrophy_time_eq_weighted_sum35 K w t (hdiv_w t)]
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun k _ => ?_
    have hsplit_u : ∀ r : Fin 3, u t k r = U t k r + w t k r := fun r => by dsimp only [w]; ring
    have heq_u : ∑ r : Fin 3, ‖u t k r‖ ^ 2 = ∑ r : Fin 3, ‖U t k r + w t k r‖ ^ 2 :=
      Finset.sum_congr rfl fun r _ => by rw [hsplit_u r]
    rw [heq_u]
    have hsq := mul_le_mul_of_nonneg_left (vecNorm3C_add_sq_le35 (U t k) (w t k))
      (mul_nonneg (by positivity : (0 : ℝ) ≤ 4 * Real.pi ^ 2) (step27_normSq3R_nonneg (kVec k)))
    linarith
  have hp4 : galerkinEnstrophy K u T ≤ 2 * Ωmax + 2 * galerkinEnstrophy K w 0 * Real.exp I_U := by
    have h1 := hΩ_tri T
    have h2 := (h6 T hT).1
    linarith
  have hP_tri : ∀ t : ℝ, galerkinPalinstrophy K u t ≤ 2 * galerkinPalinstrophy K U t + 2 * galerkinPalinstrophy K w t := by
    intro t
    unfold galerkinPalinstrophy
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun k _ => ?_
    have hsplit_u : ∀ r : Fin 3, u t k r = U t k r + w t k r := fun r => by dsimp only [w]; ring
    have heq_u : ∑ r : Fin 3, ‖u t k r‖ ^ 2 = ∑ r : Fin 3, ‖U t k r + w t k r‖ ^ 2 :=
      Finset.sum_congr rfl fun r _ => by rw [hsplit_u r]
    rw [heq_u]
    have hsq := mul_le_mul_of_nonneg_left (vecNorm3C_add_sq_le35 (U t k) (w t k))
      (by positivity : (0 : ℝ) ≤ 16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2)
    linarith
  have hPu_cont := continuous_palinstrophy35 K ν u hsol_u
  have hPU_cont := continuous_palinstrophy35 K ν U hsol_U
  have hint_PU2 : IntervalIntegrable (fun t => 2 * galerkinPalinstrophy K U t) MeasureTheory.volume 0 T :=
    (continuous_const.mul hPU_cont).intervalIntegrable 0 T
  have hint_Pw2 : IntervalIntegrable (fun t => 2 * galerkinPalinstrophy K w t) MeasureTheory.volume 0 T :=
    (continuous_const.mul hPw_cont).intervalIntegrable 0 T
  have hmono_P := intervalIntegral.integral_mono_on (μ := MeasureTheory.volume) hT
    (hPu_cont.intervalIntegrable 0 T) (hint_PU2.add hint_Pw2) (fun t _ => hP_tri t)
  rw [intervalIntegral.integral_add hint_PU2 hint_Pw2,
    intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul] at hmono_P
  have hPw_int : ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K w t ≤
      (galerkinEnstrophy K w 0 * (1 + I_U * Real.exp I_U)) / ν := by
    have hv : (∫ t in (0 : ℝ)..T, galerkinPalinstrophy K w t) * ν ≤
        galerkinEnstrophy K w 0 * (1 + I_U * Real.exp I_U) := by
      have h1 : ν * ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K w t ≤
          galerkinEnstrophy K w 0 * (1 + I_U * Real.exp I_U) := by
        linarith [hp3, galerkinEnstrophy_nonneg35 K w T]
      rwa [mul_comm] at h1
    exact (le_div_iff₀ hν).mpr hv
  have hp5 : ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t ≤
      2 * Pint + (2 / ν) * galerkinEnstrophy K w 0 * (1 + I_U * Real.exp I_U) := by
    have hmul2 : 2 * ((galerkinEnstrophy K w 0 * (1 + I_U * Real.exp I_U)) / ν) =
        (2 / ν) * galerkinEnstrophy K w 0 * (1 + I_U * Real.exp I_U) := by ring
    linarith [(h6 T hT).2.1, hmono_P, hPw_int, hmul2]
  exact ⟨hp1, hp2, hp3, hp4, hp5⟩

/-- **Unconditional Weak–Strong `L^2` Exponential Attraction & Global Uniqueness Around Large 2.5D**:
WITHOUT ANY smallness assumption on `w := u - U`, for all `T ≥ 0`,
1. `E_w(T) ≤ E_w(0) * exp((4 / (π⁴ ν)) * Pint - 4π² ν T)`,
2. If `u 0 = U 0`, then `u t k r = U t k r` for ALL `t ≥ 0, k ∈ K, r : Fin 3`. -/
theorem step35_3D_perturbation_exponential_decay_and_L2_convergence
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u U : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hsol_u : IsGalerkinNSSolution K ν u) (hsol_U : IsGalerkinNSSolution K ν U)
    (h25 : Is25DFourierField K (U 0)) :
    let w : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ := fun t k r => u t k r - U t k r
    let Bh : ℝ := 2 / (Real.pi ^ 4 * ν ^ 2) * galerkinHorizEnstrophy K U 0
    let Pint : ℝ := galerkinHorizEnstrophy K U 0 / (2 * ν) +
      (galerkinVertEnstrophy K U 0 / ν) * (1 + Bh * Real.exp Bh)
    (∀ T ≥ 0, galerkinEnergy K w T ≤
      galerkinEnergy K w 0 * Real.exp ((4 / (Real.pi ^ 4 * ν)) * Pint - 4 * Real.pi ^ 2 * ν * T)) ∧
    (u 0 = U 0 → ∀ t ≥ 0, ∀ k ∈ K, ∀ r : Fin 3, u t k r = U t k r) := by
  dsimp only
  set w : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ := fun t k r => u t k r - U t k r
  set Bh : ℝ := 2 / (Real.pi ^ 4 * ν ^ 2) * galerkinHorizEnstrophy K U 0
  set Pint : ℝ := galerkinHorizEnstrophy K U 0 / (2 * ν) +
    (galerkinVertEnstrophy K U 0 / ν) * (1 + Bh * Real.exp Bh)
  have hreal_w : ∀ t : ℝ, IsRealFourierField K (w t) := fun t k hk r => by
    dsimp only [w]
    rw [hsol_u.realField t k hk r, hsol_U.realField t k hk r, star_sub]
  have hdiv_w : ∀ t : ℝ, IsDivFreeOn K (w t) := fun t k hk => by
    dsimp only [w]
    have hsplit : ∑ r : Fin 3, ((k r : ℤ) : ℂ) * (u t k r - U t k r) =
        (∑ r : Fin 3, ((k r : ℤ) : ℂ) * u t k r) - ∑ r : Fin 3, ((k r : ℤ) : ℂ) * U t k r := by
      rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun r _ => by ring
    rw [hsplit, hsol_u.divFree t k hk, hsol_U.divFree t k hk, sub_zero]
  let Ew' : ℝ → ℝ := fun t =>
    -ν * galerkinEnstrophy K w t -
      ∑ k ∈ K, ∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (U t) k r).re
  have hderiv : ∀ t : ℝ, HasDerivAt (galerkinEnergy K w) (Ew' t) t := by
    intro t
    have hterm : ∀ k ∈ K,
        HasDerivAt (fun s => ∑ r : Fin 3, ‖w s k r‖ ^ 2)
          (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ∑ r : Fin 3, ‖w t k r‖ ^ 2 -
            2 * ((∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (U t) (w t) k r).re) +
              (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (U t) k r).re) +
              (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (w t) k r).re))) t := by
      intro k hk
      have hw_ode : ∀ r : Fin 3,
          HasDerivAt (fun s => w s k r)
            (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * w t k r -
              (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                lerayProjMode k (galerkinAdvection K (U t) (U t) k) r)) t := fun r => by
        have hd := (hsol_u.ode t k hk r).sub (hsol_U.ode t k hk r)
        convert hd using 1; dsimp only [w]; ring
      have hode_sum :
          HasDerivAt (fun s => ∑ r : Fin 3, ‖w s k r‖ ^ 2)
            (∑ r : Fin 3, 2 * (star (w t k r) *
              (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * w t k r -
                (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                  lerayProjMode k (galerkinAdvection K (U t) (U t) k) r))).re) t :=
        HasDerivAt.fun_sum fun r _ => hasDerivAt_norm_sq_complex35 (hw_ode r)
      have hadv_diff : ∀ r : Fin 3,
          galerkinAdvection K (u t) (u t) k r - galerkinAdvection K (U t) (U t) k r =
            galerkinAdvection K (U t) (w t) k r +
            galerkinAdvection K (w t) (U t) k r +
            galerkinAdvection K (w t) (w t) k r := fun r => by
        unfold galerkinAdvection
        have hterm2 : ∀ p q : Fin 3 → ℤ,
            (if p + q = k then (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r else 0) -
                (if p + q = k then (∑ j : Fin 3, U t p j * ((q j : ℤ) : ℂ)) * U t q r else 0) =
              (if p + q = k then (∑ j : Fin 3, U t p j * ((q j : ℤ) : ℂ)) * w t q r else 0) +
              (if p + q = k then (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) * U t q r else 0) +
              (if p + q = k then (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) * w t q r else 0) := fun p q => by
          by_cases hpq : p + q = k
          · simp only [hpq, ↓reduceIte]
            have hdot :
                ∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ) =
                  (∑ j : Fin 3, U t p j * ((q j : ℤ) : ℂ)) +
                    (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) := by
              rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl fun j _ => ?_; dsimp only [w]; ring
            have hu_split : u t q r = U t q r + w t q r := by dsimp only [w]; ring
            rw [hdot, hu_split]; ring
          · simp [hpq]
        rw [← mul_sub, ← Finset.sum_sub_distrib]
        have hs :
            (∑ p ∈ K, ((∑ q ∈ K, if p + q = k then (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * u t q r else 0) -
                ∑ q ∈ K, if p + q = k then (∑ j : Fin 3, U t p j * ((q j : ℤ) : ℂ)) * U t q r else 0)) =
              (∑ p ∈ K, ∑ q ∈ K, if p + q = k then (∑ j : Fin 3, U t p j * ((q j : ℤ) : ℂ)) * w t q r else 0) +
              (∑ p ∈ K, ∑ q ∈ K, if p + q = k then (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) * U t q r else 0) +
              (∑ p ∈ K, ∑ q ∈ K, if p + q = k then (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) * w t q r else 0) := by
          simp_rw [← Finset.sum_sub_distrib, hterm2, Finset.sum_add_distrib]
        rw [hs]; ring
      have hleray_diff :
          (∑ r : Fin 3, (star (w t k r) *
              (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                lerayProjMode k (galerkinAdvection K (U t) (U t) k) r)).re) =
            (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (U t) (w t) k r).re) +
              (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (U t) k r).re) +
              (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (w t) k r).re) := by
        have hdrop : ∀ v : Fin 3 → ℂ,
            ∑ r : Fin 3, star (w t k r) * lerayProjMode k v r = ∑ r : Fin 3, star (w t k r) * v r := fun v => by
          rw [step29_lerayProjMode_hermitian]
          refine Finset.sum_congr rfl fun r _ => ?_
          rw [step29_lerayProjMode_fix_div_free k (w t k) (hdiv_w t k hk) r]
        have hsum_C :
            (∑ r : Fin 3, star (w t k r) *
                (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                  lerayProjMode k (galerkinAdvection K (U t) (U t) k) r)) =
              (∑ r : Fin 3, star (w t k r) * galerkinAdvection K (U t) (w t) k r) +
                (∑ r : Fin 3, star (w t k r) * galerkinAdvection K (w t) (U t) k r) +
                (∑ r : Fin 3, star (w t k r) * galerkinAdvection K (w t) (w t) k r) := by
          simp_rw [mul_sub, Finset.sum_sub_distrib, hdrop, ← Finset.sum_sub_distrib, ← mul_sub]
          have heq_r : ∀ r : Fin 3,
              star (w t k r) * (galerkinAdvection K (u t) (u t) k r - galerkinAdvection K (U t) (U t) k r) =
                star (w t k r) * galerkinAdvection K (U t) (w t) k r +
                star (w t k r) * galerkinAdvection K (w t) (U t) k r +
                star (w t k r) * galerkinAdvection K (w t) (w t) k r := fun r => by rw [hadv_diff r]; ring
          simp_rw [heq_r, Finset.sum_add_distrib]
        simpa [re_finset_sum35] using congrArg Complex.re hsum_C
      have hsub_r : ∀ r : Fin 3,
          2 * (star (w t k r) *
              (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * w t k r -
                (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                  lerayProjMode k (galerkinAdvection K (U t) (U t) k) r))).re =
            -2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ‖w t k r‖ ^ 2 -
              2 * (star (w t k r) *
                (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                  lerayProjMode k (galerkinAdvection K (U t) (U t) k) r)).re := by
        intro r
        have hconj : star (w t k r) * w t k r = ((‖w t k r‖ ^ 2 : ℝ) : ℂ) := by
          rw [mul_comm, Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq, Complex.ofReal_pow]
        have halg :
            star (w t k r) *
                (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * w t k r -
                  (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                    lerayProjMode k (galerkinAdvection K (U t) (U t) k) r)) =
              -((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * ((‖w t k r‖ ^ 2 : ℝ) : ℂ) -
                star (w t k r) *
                  (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                    lerayProjMode k (galerkinAdvection K (U t) (U t) k) r) := by
          calc
            star (w t k r) *
                (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * w t k r -
                  (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                    lerayProjMode k (galerkinAdvection K (U t) (U t) k) r))
                = -((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * (star (w t k r) * w t k r) -
                    star (w t k r) *
                      (lerayProjMode k (galerkinAdvection K (u t) (u t) k) r -
                        lerayProjMode k (galerkinAdvection K (U t) (U t) k) r) := by ring
            _ = _ := by rw [hconj]
        rw [halg, Complex.sub_re, neg_mul, ← Complex.ofReal_mul, Complex.neg_re, Complex.ofReal_re]
        ring
      convert hode_sum using 1
      simp_rw [hsub_r, Finset.sum_sub_distrib, ← Finset.mul_sum, hleray_diff]
    have hsum := (HasDerivAt.fun_sum hterm).const_mul (1 / 2 : ℝ)
    have hc1 := (step35_galerkin_advection_bilinear_skew_and_25D_invariance.1 K hsol_u.symK
      (w t) (U t) (w t) (hreal_w t) (hreal_w t) (hsol_U.divFree t)).2
    have hc2 := (step35_galerkin_advection_bilinear_skew_and_25D_invariance.1 K hsol_u.symK
      (w t) (w t) (w t) (hreal_w t) (hreal_w t) (hdiv_w t)).2
    have hre1 : ∑ k ∈ K, ∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (U t) (w t) k r).re = 0 := by
      have h := congrArg Complex.re hc1
      simpa [re_finset_sum35] using h
    have hre2 : ∑ k ∈ K, ∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (w t) k r).re = 0 := by
      have h := congrArg Complex.re hc2
      simpa [re_finset_sum35] using h
    have hΩw_sum := galerkinEnstrophy_time_eq_weighted_sum35 K w t (hdiv_w t)
    have heq_deriv :
        (1 / 2 : ℝ) * ∑ k ∈ K,
            (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ∑ r : Fin 3, ‖w t k r‖ ^ 2 -
              2 * ((∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (U t) (w t) k r).re) +
                (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (U t) k r).re) +
                (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (w t) k r).re))) =
          Ew' t := by
      have h1 : ∀ k ∈ K,
          (1 / 2 : ℝ) * (-2 * (4 * Real.pi ^ 2 * ν * normSq3R (kVec k)) * ∑ r : Fin 3, ‖w t k r‖ ^ 2 -
              2 * ((∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (U t) (w t) k r).re) +
                (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (U t) k r).re) +
                (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (w t) k r).re))) =
            -ν * (4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖w t k r‖ ^ 2) -
              ((∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (U t) (w t) k r).re) +
                (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (U t) k r).re) +
                (∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (w t) k r).re)) := fun k _ => by
        ring
      rw [Finset.mul_sum, Finset.sum_congr rfl h1, Finset.sum_sub_distrib, ← Finset.mul_sum,
        Finset.sum_add_distrib, Finset.sum_add_distrib, hre1, hre2, zero_add, add_zero]
      dsimp only [Ew']
      rw [← hΩw_sum]
    exact heq_deriv ▸ hsum
  have hW_cont := continuous_wiener35 K ν U hsol_U
  let g : ℝ → ℝ := fun t => (1 / ν) * (galerkinWienerNorm K U t) ^ 2 - 4 * Real.pi ^ 2 * ν
  have hg_cont : Continuous g := (continuous_const.mul (hW_cont.pow 2)).sub continuous_const
  have hineq : ∀ t : ℝ, Ew' t ≤ g t * galerkinEnergy K w t := fun t => by
    have hflip := (step35_galerkin_advection_bilinear_skew_and_25D_invariance.1 K hsol_u.symK
      (w t) (w t) (U t) (hreal_w t) (hsol_U.realField t) (hdiv_w t)).1
    have hflip_re :
        -(∑ k ∈ K, ∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (U t) k r).re) =
          (∑ k ∈ K, ∑ r : Fin 3, (star (U t k r) * galerkinAdvection K (w t) (w t) k r).re) := by
      have hre := congrArg Complex.re hflip
      rw [Complex.add_re, re_finset_sum35, re_finset_sum35] at hre
      have hre' :
          (∑ k ∈ K, ∑ r : Fin 3, (star (w t k r) * galerkinAdvection K (w t) (U t) k r).re) +
            ∑ k ∈ K, ∑ r : Fin 3, (star (U t k r) * galerkinAdvection K (w t) (w t) k r).re = 0 := by
        simpa [re_finset_sum35] using hre
      exact eq_comm.mp (eq_neg_of_add_eq_zero_right hre')
    have hbound_Uw :
        (∑ k ∈ K, ∑ r : Fin 3, (star (U t k r) * galerkinAdvection K (w t) (w t) k r).re) ≤
          galerkinWienerNorm K U t * Real.sqrt (2 * galerkinEnergy K w t) *
            Real.sqrt (galerkinEnstrophy K w t) := by
      have hle_norm :
          (∑ k ∈ K, ∑ r : Fin 3, (star (U t k r) * galerkinAdvection K (w t) (w t) k r).re) ≤
            ‖∑ k ∈ K, ∑ r : Fin 3, star (U t k r) * galerkinAdvection K (w t) (w t) k r‖ := by
        have h := Complex.abs_re_le_norm (∑ k ∈ K, ∑ r : Fin 3, star (U t k r) * galerkinAdvection K (w t) (w t) k r)
        rw [re_finset_sum35] at h
        refine le_trans (le_abs_self _) ?_
        simpa [re_finset_sum35] using h
      have hrewrite :
          ∑ k ∈ K, ∑ r : Fin 3, star (U t k r) * galerkinAdvection K (w t) (w t) k r =
            ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
              ∑ p ∈ K, ∑ q ∈ K,
                if p + q ∈ K then
                  (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) *
                    (∑ r : Fin 3, star (U t (p + q) r) * w t q r)
                else 0 := by
        unfold galerkinAdvection
        have h1 :
            ∑ k ∈ K, ∑ r : Fin 3, star (U t k r) *
                (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                  ∑ p ∈ K, ∑ q ∈ K, if p + q = k then (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) * w t q r else 0) =
              ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                ∑ k ∈ K, ∑ p ∈ K, ∑ q ∈ K,
                  if p + q = k then (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, star (U t k r) * w t q r)
                  else 0 := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun k _ => ?_
          have hr : ∀ r : Fin 3,
              star (U t k r) *
                  (((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                    ∑ p ∈ K, ∑ q ∈ K, if p + q = k then (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) * w t q r else 0) =
                ((2 * Real.pi : ℝ) : ℂ) * Complex.I *
                  ∑ p ∈ K, ∑ q ∈ K,
                    if p + q = k then (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) * (star (U t k r) * w t q r) else 0 := fun r => by
            rw [mul_left_comm]; congr 1; rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun p _ => ?_; rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun q _ => ?_; split_ifs <;> [ring; simp]
          simp_rw [hr, ← Finset.mul_sum]; congr 1
          rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun p _ => ?_
          rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun q _ => ?_
          by_cases hpq : p + q = k
          · simp only [hpq, ↓reduceIte, ← Finset.mul_sum]
          · simp [hpq]
        rw [h1]; congr 1
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun p _ => ?_
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun q _ => ?_
        by_cases hmem : p + q ∈ K
        · simp only [hmem, ↓reduceIte]
          rw [Finset.sum_eq_single (p + q)]
          · simp
          · intro k _ hne; simp [Ne.symm hne]
          · intro hnm; exact absurd hmem hnm
        · simp only [hmem, ↓reduceIte]
          refine Finset.sum_eq_zero fun k hk => ?_
          simp [show p + q ≠ k from fun heq => hmem (heq ▸ hk)]
      have hcs_j : ∀ p q : Fin 3 → ℤ,
          ‖∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)‖ ≤
            vecNorm3C (w t p) * Real.sqrt (normSq3R (kVec q)) := fun p q => by
        have htri : ‖∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)‖ ≤
            ∑ j : Fin 3, ‖w t p j‖ * ‖((q j : ℤ) : ℂ)‖ :=
          le_trans (norm_sum_le _ _) (Finset.sum_le_sum fun j _ => by rw [norm_mul])
        have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
          (fun j => ‖w t p j‖) (fun j => ‖((q j : ℤ) : ℂ)‖)
        have hq2 : ∑ j : Fin 3, ‖((q j : ℤ) : ℂ)‖ ^ 2 = normSq3R (kVec q) := by
          unfold normSq3R dot3R kVec; refine Finset.sum_congr rfl fun j _ => ?_; rw [Complex.norm_intCast, sq_abs, sq]
        rw [hq2] at hcs
        have hsqrt := Real.le_sqrt_of_sq_le hcs
        rw [Real.sqrt_mul (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hsqrt
        exact le_trans htri hsqrt
      have hcs_r : ∀ k q : Fin 3 → ℤ,
          ‖∑ r : Fin 3, star (U t k r) * w t q r‖ ≤ vecNorm3C (U t k) * vecNorm3C (w t q) := fun k q => by
        have htri : ‖∑ r : Fin 3, star (U t k r) * w t q r‖ ≤ ∑ r : Fin 3, ‖U t k r‖ * ‖w t q r‖ :=
          le_trans (norm_sum_le _ _) (Finset.sum_le_sum fun r _ => by rw [norm_mul, norm_star])
        have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
          (fun r => ‖U t k r‖) (fun r => ‖w t q r‖)
        have hsqrt := Real.le_sqrt_of_sq_le hcs
        rw [Real.sqrt_mul (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hsqrt
        exact le_trans htri hsqrt
      have hnorm_sum :
          ‖∑ k ∈ K, ∑ r : Fin 3, star (U t k r) * galerkinAdvection K (w t) (w t) k r‖ ≤
            ∑ k ∈ K, vecNorm3C (U t k) *
              ∑ p ∈ K, ∑ q ∈ K,
                if p + q = k then vecNorm3C (w t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (w t q))
                else 0 := by
        rw [hrewrite, norm_mul, norm_mul, Complex.norm_real, Real.norm_of_nonneg (by positivity),
          Complex.norm_I, mul_one]
        have htri1 :
            ‖∑ p ∈ K, ∑ q ∈ K, if p + q ∈ K then
                (∑ j : Fin 3, w t p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, star (U t (p + q) r) * w t q r) else 0‖ ≤
              ∑ p ∈ K, ∑ q ∈ K, if p + q ∈ K then
                (vecNorm3C (w t p) * Real.sqrt (normSq3R (kVec q))) * (vecNorm3C (U t (p + q)) * vecNorm3C (w t q))
              else 0 := by
          refine le_trans (norm_sum_le _ _) (Finset.sum_le_sum fun p _ =>
            le_trans (norm_sum_le _ _) (Finset.sum_le_sum fun q _ => ?_))
          split_ifs
          · rw [norm_mul]
            exact mul_le_mul (hcs_j p q) (hcs_r (p + q) q) (norm_nonneg _)
              (mul_nonneg (vecNorm3C_nonneg35 _) (Real.sqrt_nonneg _))
          · simp
        have hm := mul_le_mul_of_nonneg_left htri1 (by positivity : (0 : ℝ) ≤ 2 * Real.pi)
        have hrew2 :
            (2 * Real.pi) * ∑ p ∈ K, ∑ q ∈ K, (if p + q ∈ K then
                (vecNorm3C (w t p) * Real.sqrt (normSq3R (kVec q))) * (vecNorm3C (U t (p + q)) * vecNorm3C (w t q))
                else 0) =
              ∑ k ∈ K, vecNorm3C (U t k) * ∑ p ∈ K, ∑ q ∈ K,
                if p + q = k then vecNorm3C (w t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (w t q))
                else 0 := by
          have hright : ∀ k ∈ K,
              vecNorm3C (U t k) * ∑ p ∈ K, ∑ q ∈ K,
                  (if p + q = k then vecNorm3C (w t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (w t q)) else 0) =
                ∑ p ∈ K, ∑ q ∈ K,
                  if p + q = k then vecNorm3C (U t k) * (vecNorm3C (w t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (w t q))) else 0 := fun k _ => by
            rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun p _ => ?_
            rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun q _ => ?_; split_ifs <;> [ring; simp]
          calc
            (2 * Real.pi) * ∑ p ∈ K, ∑ q ∈ K, (if p + q ∈ K then
                  (vecNorm3C (w t p) * Real.sqrt (normSq3R (kVec q))) * (vecNorm3C (U t (p + q)) * vecNorm3C (w t q))
                  else 0)
                = ∑ p ∈ K, ∑ q ∈ K, (if p + q ∈ K then
                    (2 * Real.pi) * ((vecNorm3C (w t p) * Real.sqrt (normSq3R (kVec q))) *
                      (vecNorm3C (U t (p + q)) * vecNorm3C (w t q))) else 0) := by
                  rw [Finset.mul_sum]
                  refine Finset.sum_congr rfl fun p _ => ?_
                  rw [Finset.mul_sum]
                  refine Finset.sum_congr rfl fun q _ => ?_
                  split_ifs <;> [ring; simp]
            _ = ∑ p ∈ K, ∑ q ∈ K, ∑ k ∈ K,
                  if p + q = k then vecNorm3C (U t k) * (vecNorm3C (w t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (w t q))) else 0 := by
                  refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
                  by_cases hmem : p + q ∈ K
                  · simp only [hmem, ↓reduceIte]
                    symm
                    rw [Finset.sum_eq_single (p + q)]
                    · simp; ring
                    · intro k _ hne; simp [Ne.symm hne]
                    · intro hnm; exact absurd hmem hnm
                  · simp only [hmem, ↓reduceIte]
                    symm
                    refine Finset.sum_eq_zero fun k hk => ?_
                    simp [show p + q ≠ k from fun heq => hmem (heq ▸ hk)]
            _ = ∑ p ∈ K, ∑ k ∈ K, ∑ q ∈ K,
                  if p + q = k then vecNorm3C (U t k) * (vecNorm3C (w t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (w t q))) else 0 :=
                  Finset.sum_congr rfl fun _ _ => Finset.sum_comm
            _ = ∑ k ∈ K, ∑ p ∈ K, ∑ q ∈ K,
                  if p + q = k then vecNorm3C (U t k) * (vecNorm3C (w t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (w t q))) else 0 :=
                  Finset.sum_comm
            _ = ∑ k ∈ K, vecNorm3C (U t k) * ∑ p ∈ K, ∑ q ∈ K,
                  if p + q = k then vecNorm3C (w t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (w t q))
                  else 0 := (Finset.sum_congr rfl hright).symm
        linarith
      have hcs_k : ∀ k ∈ K,
          ∑ p ∈ K, ∑ q ∈ K,
              (if p + q = k then vecNorm3C (w t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (w t q)) else 0) ≤
            Real.sqrt (2 * galerkinEnergy K w t) * Real.sqrt (galerkinEnstrophy K w t) := fun k _ => by
        have hrew :
            (∑ p ∈ K, ∑ q ∈ K,
                if p + q = k then vecNorm3C (w t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (w t q)) else 0) =
              ∑ p ∈ K, vecNorm3C (w t p) *
                (if k - p ∈ K then 2 * Real.pi * Real.sqrt (normSq3R (kVec (k - p))) * vecNorm3C (w t (k - p)) else 0) := by
          refine Finset.sum_congr rfl fun p _ => ?_
          by_cases hmem : k - p ∈ K
          · simp only [hmem, ↓reduceIte]
            rw [Finset.sum_eq_single (k - p)]
            · have heq : p + (k - p) = k := add_sub_cancel p k
              simp [heq]
            · intro q _ hne
              have hne' : p + q ≠ k := fun heq => hne (eq_sub_of_add_eq' heq)
              simp [hne']
            · intro hnm; exact absurd hmem hnm
          · simp only [hmem, ↓reduceIte, mul_zero]
            refine Finset.sum_eq_zero fun q hq => ?_
            have hne : p + q ≠ k := fun heq => hmem (by rw [← heq, add_sub_cancel_left]; exact hq)
            simp [hne]
        rw [hrew]
        have hcs := Finset.sum_mul_sq_le_sq_mul_sq K
          (fun p => vecNorm3C (w t p))
          (fun p => if k - p ∈ K then 2 * Real.pi * Real.sqrt (normSq3R (kVec (k - p))) * vecNorm3C (w t (k - p)) else 0)
        have h2E : ∑ p ∈ K, vecNorm3C (w t p) ^ 2 = 2 * galerkinEnergy K w t := by
          unfold galerkinEnergy vecNorm3C
          have h1 : ∀ p ∈ K, (Real.sqrt (∑ r : Fin 3, ‖w t p r‖ ^ 2)) ^ 2 = ∑ r : Fin 3, ‖w t p r‖ ^ 2 := fun p _ =>
            Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
          rw [Finset.sum_congr rfl h1]; ring
        have hΩw_sum := galerkinEnstrophy_time_eq_weighted_sum35 K w t (hdiv_w t)
        have hΩ_sub :
            ∑ p ∈ K, (if k - p ∈ K then 2 * Real.pi * Real.sqrt (normSq3R (kVec (k - p))) * vecNorm3C (w t (k - p)) else 0) ^ 2 ≤
              galerkinEnstrophy K w t := by
          rw [hΩw_sum]
          have hrew2 :
              ∑ p ∈ K, (if k - p ∈ K then 2 * Real.pi * Real.sqrt (normSq3R (kVec (k - p))) * vecNorm3C (w t (k - p)) else 0) ^ 2 =
                ∑ p ∈ K with k - p ∈ K, (4 * Real.pi ^ 2 * normSq3R (kVec (k - p)) * ∑ r : Fin 3, ‖w t (k - p) r‖ ^ 2) := by
            simp_rw [ite_sq_zero35]
            rw [← Finset.sum_filter]
            refine Finset.sum_congr rfl fun p _ => ?_
            rw [mul_pow, mul_pow, mul_pow, Real.sq_sqrt (step27_normSq3R_nonneg _)]
            unfold vecNorm3C
            rw [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
            ring
          rw [hrew2]
          have himg : ((K.filter (fun p => k - p ∈ K)).image (k - ·)) ⊆ K := fun m hm => by
            rw [Finset.mem_image] at hm; rcases hm with ⟨p, hp, rfl⟩; exact (Finset.mem_filter.mp hp).2
          have hsum_img :
              ∑ p ∈ K with k - p ∈ K, (4 * Real.pi ^ 2 * normSq3R (kVec (k - p)) * ∑ r : Fin 3, ‖w t (k - p) r‖ ^ 2) =
                ∑ m ∈ (K.filter (fun p => k - p ∈ K)).image (k - ·),
                  4 * Real.pi ^ 2 * normSq3R (kVec m) * ∑ r : Fin 3, ‖w t m r‖ ^ 2 :=
            (Finset.sum_image (f := fun m => 4 * Real.pi ^ 2 * normSq3R (kVec m) * ∑ r : Fin 3, ‖w t m r‖ ^ 2)
              fun a _ b _ hab => sub_right_injective hab).symm
          rw [hsum_img]
          exact Finset.sum_le_sum_of_subset_of_nonneg himg fun _ _ _ =>
            mul_nonneg (mul_nonneg (by positivity) (step27_normSq3R_nonneg _)) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
        have hprod :
            (∑ p ∈ K, vecNorm3C (w t p) ^ 2) *
              ∑ p ∈ K, (if k - p ∈ K then 2 * Real.pi * Real.sqrt (normSq3R (kVec (k - p))) * vecNorm3C (w t (k - p)) else 0) ^ 2 ≤
            (2 * galerkinEnergy K w t) * galerkinEnstrophy K w t := by
          rw [h2E]
          exact mul_le_mul_of_nonneg_left hΩ_sub (mul_nonneg (by norm_num) (galerkinEnergy_nonneg35 K w t))
        have hsqrt := Real.le_sqrt_of_sq_le (le_trans hcs hprod)
        rwa [Real.sqrt_mul (mul_nonneg (by norm_num) (galerkinEnergy_nonneg35 K w t))] at hsqrt
      have htot := le_trans hnorm_sum (Finset.sum_le_sum fun k hk =>
        mul_le_mul_of_nonneg_left (hcs_k k hk) (vecNorm3C_nonneg35 _))
      rw [← Finset.sum_mul] at htot
      exact le_trans hle_norm (by simpa [galerkinWienerNorm, mul_assoc] using htot)
    have hE_nn := galerkinEnergy_nonneg35 K w t
    have hΩ_nn := galerkinEnstrophy_nonneg35 K w t
    have hsq_y : 0 ≤ (Real.sqrt ((ν / 2) * galerkinEnstrophy K w t) -
        (galerkinWienerNorm K U t / Real.sqrt ν) * Real.sqrt (galerkinEnergy K w t)) ^ 2 := sq_nonneg _
    have hyoung :
        galerkinWienerNorm K U t * Real.sqrt (2 * galerkinEnergy K w t) * Real.sqrt (galerkinEnstrophy K w t) ≤
          (ν / 2) * galerkinEnstrophy K w t + (1 / ν) * (galerkinWienerNorm K U t) ^ 2 * galerkinEnergy K w t := by
      have h1 :
          2 * Real.sqrt ((ν / 2) * galerkinEnstrophy K w t) *
              ((galerkinWienerNorm K U t / Real.sqrt ν) * Real.sqrt (galerkinEnergy K w t)) ≤
            (ν / 2) * galerkinEnstrophy K w t +
              (galerkinWienerNorm K U t / Real.sqrt ν) ^ 2 * galerkinEnergy K w t := by
        nlinarith [Real.sq_sqrt (mul_nonneg (by positivity : 0 ≤ ν / 2) hΩ_nn), Real.sq_sqrt hE_nn]
      have hl :
          2 * Real.sqrt ((ν / 2) * galerkinEnstrophy K w t) *
              ((galerkinWienerNorm K U t / Real.sqrt ν) * Real.sqrt (galerkinEnergy K w t)) =
            galerkinWienerNorm K U t * Real.sqrt (2 * galerkinEnergy K w t) * Real.sqrt (galerkinEnstrophy K w t) := by
        rw [Real.sqrt_mul (by positivity : 0 ≤ ν / 2), Real.sqrt_mul (by norm_num),
          Real.sqrt_div hν.le]
        field_simp [(Real.sqrt_pos.mpr hν).ne', (Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 2)).ne']
        rw [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
      have hr : (galerkinWienerNorm K U t / Real.sqrt ν) ^ 2 * galerkinEnergy K w t =
          (1 / ν) * (galerkinWienerNorm K U t) ^ 2 * galerkinEnergy K w t := by
        rw [div_pow, Real.sq_sqrt hν.le]; ring
      linarith
    have hpoinc_E : 8 * Real.pi ^ 2 * galerkinEnergy K w t ≤ galerkinEnstrophy K w t := by
      rw [galerkinEnstrophy_time_eq_weighted_sum35 K w t (hdiv_w t)]
      unfold galerkinEnergy
      rw [← mul_assoc, Finset.mul_sum]
      refine Finset.sum_le_sum fun k hk => ?_
      have hk0 : k ≠ 0 := fun hz => h0 (hz ▸ hk)
      have hge1 := normSq3R_kVec_ge_one35 hk0
      have hnn : 0 ≤ ∑ r : Fin 3, ‖w t k r‖ ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
      have hm := mul_le_mul_of_nonneg_right hge1 hnn
      have hm2 := mul_le_mul_of_nonneg_left hm (by positivity : (0 : ℝ) ≤ 4 * Real.pi ^ 2)
      linarith [hm2,
        show 8 * Real.pi ^ 2 * (1 / 2) * ∑ r : Fin 3, ‖w t k r‖ ^ 2 =
            4 * Real.pi ^ 2 * (1 * ∑ r : Fin 3, ‖w t k r‖ ^ 2) by ring,
        show 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖w t k r‖ ^ 2 =
            4 * Real.pi ^ 2 * (normSq3R (kVec k) * ∑ r : Fin 3, ‖w t k r‖ ^ 2) by ring]
    have hnu2 : -(ν / 2) * galerkinEnstrophy K w t ≤ -4 * Real.pi ^ 2 * ν * galerkinEnergy K w t := by
      have hm := mul_le_mul_of_nonneg_left hpoinc_E (by positivity : 0 ≤ ν / 2)
      linarith
    dsimp only [Ew', g]
    rw [sub_eq_add_neg, hflip_re]
    linarith [hbound_Uw, hyoung, hnu2]
  have h6 := step35_25D_arbitrarily_large_data_full_global_regularity_and_stability_budget
    K h0 ν hν U hsol_U h25
  refine ⟨?_, ?_⟩
  · intro T hT
    have hgron := step29_smooth_gronwall_bound hT (galerkinEnergy K w) Ew' g hg_cont
      (fun t _ => hderiv t) (fun t _ => hineq t)
    have hg_int : ∫ t in (0 : ℝ)..T, g t ≤ (4 / (Real.pi ^ 4 * ν)) * Pint - 4 * Real.pi ^ 2 * ν * T := by
      dsimp only [g]
      have hint_W : IntervalIntegrable (fun t => (1 / ν) * (galerkinWienerNorm K U t) ^ 2) MeasureTheory.volume 0 T :=
        (continuous_const.mul (hW_cont.pow 2)).intervalIntegrable 0 T
      rw [intervalIntegral.integral_sub hint_W (continuous_const.intervalIntegrable 0 T),
        intervalIntegral.integral_const_mul, intervalIntegral.integral_const, smul_eq_mul]
      have hW_int := (h6 T hT).2.2.1
      have hm := mul_le_mul_of_nonneg_left hW_int (by positivity : (0 : ℝ) ≤ 1 / ν)
      have heq : (1 / ν) * ((4 / Real.pi ^ 4) * Pint) = (4 / (Real.pi ^ 4 * ν)) * Pint := by ring
      linarith
    exact le_trans hgron (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hg_int)
      (galerkinEnergy_nonneg35 K w 0))
  · intro hu0 t ht k hk r
    have hE0 : galerkinEnergy K w 0 = 0 := by
      unfold galerkinEnergy w
      simp [hu0]
    have hgron := step29_smooth_gronwall_bound ht (galerkinEnergy K w) Ew' g hg_cont
      (fun s _ => hderiv s) (fun s _ => hineq s)
    rw [hE0, zero_mul] at hgron
    have hEt0 : galerkinEnergy K w t = 0 := le_antisymm hgron (galerkinEnergy_nonneg35 K w t)
    unfold galerkinEnergy at hEt0
    have hsum0 : ∑ k ∈ K, ∑ r : Fin 3, ‖w t k r‖ ^ 2 = 0 :=
      (mul_eq_zero.mp hEt0).resolve_left (by norm_num)
    have hk0 : ∑ r : Fin 3, ‖w t k r‖ ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _).mp hsum0 k hk
    have hr0 : ‖w t k r‖ ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp hk0 r (Finset.mem_univ r)
    exact sub_eq_zero.mp (norm_eq_zero.mp (sq_eq_zero_iff.mp hr0))

/-- **Explicit Genuinely-3D Large-Critical-Norm Witness Outside the Lei–Lin Basin**:
for ANY `ν > 0` and ANY barrier `B : ℝ`, constructs a finite cutoff `K₀` (`|K₀| = 6`, symmetric, `0 ∉ K₀`),
a large helical 2.5D base field `U₀` (`‖U₀‖_{χ⁻¹} > max(B, ν)`), and a genuinely 3D perturbation
`w₀` (`k_3 = ±e_3`) with `u₀ = U₀ + w₀` such that:
- `u₀` is real, divergence-free, strictly non-2.5D (`¬ Is25DFourierField K₀ u₀`),
- `U₀` has positive 3D helicity `0 < H(U₀)` (`= 8π A²`),
- `u₀` exhibits nonzero 3D vertical-mode nonlinear advection `galerkinAdvection K₀ u₀ u₀ (k₁ + k₃) 0 ≠ 0`,
- ALL five supercritical thresholds break simultaneously: `‖u₀‖_{χ⁻¹} > B`, `‖u₀‖_{χ⁻¹} > ν`
  (escaping Step 34's small-critical-norm basin), `E(0) > B`, `Ω(0) > B`, `E(0)Ω(0) > B`, `E(0)Ω(0)² > B`,
- Yet for EVERY finite symmetric superset cutoff `K ⊇ K₀` (`0 ∉ K`) and ANY Galerkin solutions `U, u`
  starting from zero-extended `U₀, u₀`, `u` stays globally smooth with uniform-in-`K, uniform-in-`T`
  `H^1` enstrophy, `L^2_t H^2_x` palinstrophy, and exponential `L^2` attraction to `U(t)`. -/
theorem step35_genuinely_3D_large_critical_norm_witness_global_regularity
    (ν : ℝ) (hν : 0 < ν) (B : ℝ) :
    ∃ (K₀ : Finset (Fin 3 → ℤ)) (U₀ u₀ : (Fin 3 → ℤ) → Fin 3 → ℂ) (M_Ω M_P C_E : ℝ),
      IsSymmetricCutoff K₀ ∧
      (0 : Fin 3 → ℤ) ∉ K₀ ∧
      IsRealFourierField K₀ U₀ ∧
      IsDivFreeOn K₀ U₀ ∧
      Is25DFourierField K₀ U₀ ∧
      IsRealFourierField K₀ u₀ ∧
      IsDivFreeOn K₀ u₀ ∧
      ¬ Is25DFourierField K₀ u₀ ∧
      0 < galerkinHelicity K₀ U₀ ∧
      (∃ m : Fin 3 → ℤ, ∃ r : Fin 3, m 2 ≠ 0 ∧ galerkinAdvection K₀ u₀ u₀ m r ≠ 0) ∧
      B < galerkinChiMinusOne K₀ (fun _ => u₀) 0 ∧
      ν < galerkinChiMinusOne K₀ (fun _ => u₀) 0 ∧
      B < galerkinEnergy K₀ (fun _ => u₀) 0 ∧
      B < galerkinEnstrophy K₀ (fun _ => u₀) 0 ∧
      B < galerkinEnergy K₀ (fun _ => u₀) 0 * galerkinEnstrophy K₀ (fun _ => u₀) 0 ∧
      B < galerkinEnergy K₀ (fun _ => u₀) 0 * (galerkinEnstrophy K₀ (fun _ => u₀) 0) ^ 2 ∧
      (∀ (K : Finset (Fin 3 → ℤ)), K₀ ⊆ K → (0 : Fin 3 → ℤ) ∉ K →
        (∀ k ∈ K, k ∉ K₀ → ∀ r : Fin 3, U₀ k r = 0 ∧ u₀ k r = 0) →
        ∀ (U u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ),
          IsGalerkinNSSolution K ν U → U 0 = U₀ →
          IsGalerkinNSSolution K ν u → u 0 = u₀ →
          ∀ T ≥ 0,
            galerkinEnstrophy K u T ≤ M_Ω ∧
              ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t ≤ M_P ∧
              galerkinEnergy K (fun t k r => u t k r - U t k r) T ≤
                C_E * Real.exp (-4 * Real.pi ^ 2 * ν * T)) := by
  let k₁ : Fin 3 → ℤ := ![1, 0, 0]
  let k₂ : Fin 3 → ℤ := ![0, 1, 0]
  let k₃ : Fin 3 → ℤ := ![0, 0, 1]
  let K₀ : Finset (Fin 3 → ℤ) := {k₁, -k₁, k₂, -k₂, k₃, -k₃}
  let Bpos : ℝ := max (max B 1) ν
  let A : ℝ := Real.pi * (Bpos + 1)
  have hA_pos : 0 < A := by dsimp only [A, Bpos]; positivity
  have hA_ge_2pi : 2 * Real.pi ≤ A := by
    have h1 : 1 ≤ Bpos := le_trans (le_max_right B 1) (le_max_left _ ν)
    dsimp only [A]
    nlinarith [Real.pi_pos]
  let U₀ : (Fin 3 → ℤ) → Fin 3 → ℂ := fun k r =>
    if k = k₁ then (if r = 1 then (A : ℂ) else if r = 2 then Complex.I * (A : ℂ) else 0)
    else if k = -k₁ then (if r = 1 then (A : ℂ) else if r = 2 then -Complex.I * (A : ℂ) else 0)
    else if k = k₂ ∨ k = -k₂ then (if r = 0 then (A : ℂ) else if r = 2 then (A : ℂ) else 0)
    else 0
  let I_U0 : ℝ := galerkinPerturbAmpFactor ν (4 * A ^ 2) (16 * Real.pi ^ 2 * A ^ 2) (16 * Real.pi ^ 2 * A ^ 2)
  let ε : ℝ := (Real.pi * ν / 40) * Real.exp (-I_U0 / 2)
  have hε_pos : 0 < ε := by dsimp only [ε]; positivity
  let w₀ : (Fin 3 → ℤ) → Fin 3 → ℂ := fun k r =>
    if k = k₃ ∨ k = -k₃ then (if r = 0 then (ε : ℂ) else 0) else 0
  let u₀ : (Fin 3 → ℤ) → Fin 3 → ℂ := fun k r => U₀ k r + w₀ k r
  have hne1_n1 : k₁ ≠ -k₁ := by intro h; have := congr_fun h 0; simp [k₁] at this
  have hne1_2 : k₁ ≠ k₂ := by intro h; have := congr_fun h 0; simp [k₁, k₂] at this
  have hne1_n2 : k₁ ≠ -k₂ := by intro h; have := congr_fun h 0; simp [k₁, k₂] at this
  have hne1_3 : k₁ ≠ k₃ := by intro h; have := congr_fun h 0; simp [k₁, k₃] at this
  have hne1_n3 : k₁ ≠ -k₃ := by intro h; have := congr_fun h 0; simp [k₁, k₃] at this
  have hnen1_2 : -k₁ ≠ k₂ := by intro h; have := congr_fun h 0; simp [k₁, k₂] at this
  have hnen1_n2 : -k₁ ≠ -k₂ := by intro h; have := congr_fun h 0; simp [k₁, k₂] at this
  have hnen1_3 : -k₁ ≠ k₃ := by intro h; have := congr_fun h 0; simp [k₁, k₃] at this
  have hnen1_n3 : -k₁ ≠ -k₃ := by intro h; have := congr_fun h 0; simp [k₁, k₃] at this
  have hne2_n2 : k₂ ≠ -k₂ := by intro h; have := congr_fun h 1; simp [k₂] at this
  have hne2_3 : k₂ ≠ k₃ := by intro h; have := congr_fun h 1; simp [k₂, k₃] at this
  have hne2_n3 : k₂ ≠ -k₃ := by intro h; have := congr_fun h 1; simp [k₂, k₃] at this
  have hnen2_3 : -k₂ ≠ k₃ := by intro h; have := congr_fun h 1; simp [k₂, k₃] at this
  have hnen2_n3 : -k₂ ≠ -k₃ := by intro h; have := congr_fun h 1; simp [k₂, k₃] at this
  have hne3_n3 : k₃ ≠ -k₃ := by intro h; have := congr_fun h 2; simp [k₃] at this
  have hU0_k1 : ∀ r, U₀ k₁ r = if r = 1 then (A : ℂ) else if r = 2 then Complex.I * (A : ℂ) else 0 :=
    fun r => by simp [U₀]
  have hU0_nk1 : ∀ r, U₀ (-k₁) r = if r = 1 then (A : ℂ) else if r = 2 then -Complex.I * (A : ℂ) else 0 :=
    fun r => by simp [U₀, hne1_n1.symm]
  have hU0_k2 : ∀ r, U₀ k₂ r = if r = 0 then (A : ℂ) else if r = 2 then (A : ℂ) else 0 :=
    fun r => by simp [U₀, hne1_2.symm, hnen1_2.symm]
  have hU0_nk2 : ∀ r, U₀ (-k₂) r = if r = 0 then (A : ℂ) else if r = 2 then (A : ℂ) else 0 :=
    fun r => by simp [U₀, hne1_n2.symm, hnen1_n2.symm]
  have hU0_k3 : ∀ r, U₀ k₃ r = 0 :=
    fun r => by simp [U₀, hne1_3.symm, hnen1_3.symm, hne2_3.symm, hnen2_3.symm]
  have hU0_nk3 : ∀ r, U₀ (-k₃) r = 0 :=
    fun r => by simp [U₀, hne1_n3.symm, hnen1_n3.symm, hne2_n3.symm, hnen2_n3.symm]
  have hw0_k1 : ∀ r, w₀ k₁ r = 0 := fun r => by simp [w₀, hne1_3, hne1_n3]
  have hw0_nk1 : ∀ r, w₀ (-k₁) r = 0 := fun r => by simp [w₀, hnen1_3, hnen1_n3]
  have hw0_k2 : ∀ r, w₀ k₂ r = 0 := fun r => by simp [w₀, hne2_3, hne2_n3]
  have hw0_nk2 : ∀ r, w₀ (-k₂) r = 0 := fun r => by simp [w₀, hnen2_3, hnen2_n3]
  have hw0_k3 : ∀ r, w₀ k₃ r = if r = 0 then (ε : ℂ) else 0 := fun r => by simp [w₀]
  have hw0_nk3 : ∀ r, w₀ (-k₃) r = if r = 0 then (ε : ℂ) else 0 := fun r => by simp [w₀]
  have hsymK0 : IsSymmetricCutoff K₀ := fun k hk => by
    simp only [K₀, Finset.mem_insert, Finset.mem_singleton] at hk ⊢
    rcases hk with rfl | rfl | rfl | rfl | rfl | rfl <;> simp
  have h0K0 : (0 : Fin 3 → ℤ) ∉ K₀ := by
    simp only [K₀, Finset.mem_insert, Finset.mem_singleton]
    rintro (h | h | h | h | h | h)
    · have := congr_fun h 0; simp [k₁] at this
    · have := congr_fun h 0; simp [k₁] at this
    · have := congr_fun h 1; simp [k₂] at this
    · have := congr_fun h 1; simp [k₂] at this
    · have := congr_fun h 2; simp [k₃] at this
    · have := congr_fun h 2; simp [k₃] at this
  have hreal_U0 : IsRealFourierField K₀ U₀ := fun k hk r => by
    simp only [K₀, Finset.mem_insert, Finset.mem_singleton] at hk
    rcases hk with rfl | rfl | rfl | rfl | rfl | rfl
    · simp [hU0_k1, hU0_nk1]; split_ifs <;> simp
    · simp [hU0_k1, hU0_nk1]; split_ifs <;> simp
    · simp [hU0_k2, hU0_nk2]; split_ifs <;> simp
    · simp [hU0_k2, hU0_nk2]; split_ifs <;> simp
    · simp [hU0_k3, hU0_nk3]
    · simp [hU0_k3, hU0_nk3]
  have hdiv_U0 : IsDivFreeOn K₀ U₀ := fun k hk => by
    simp only [K₀, Finset.mem_insert, Finset.mem_singleton] at hk
    rcases hk with rfl | rfl | rfl | rfl | rfl | rfl
    · rw [Fin.sum_univ_three]; simp only [hU0_k1]; dsimp only [k₁]; simp
    · rw [Fin.sum_univ_three]; simp only [hU0_nk1, Pi.neg_apply]; dsimp only [k₁]; simp
    · rw [Fin.sum_univ_three]; simp only [hU0_k2]; dsimp only [k₂]; simp
    · rw [Fin.sum_univ_three]; simp only [hU0_nk2, Pi.neg_apply]; dsimp only [k₂]; simp
    · rw [Fin.sum_univ_three]; simp [hU0_k3]
    · rw [Fin.sum_univ_three]; simp [hU0_nk3]
  have h25_U0 : Is25DFourierField K₀ U₀ := fun k hk hk2 r => by
    simp only [K₀, Finset.mem_insert, Finset.mem_singleton] at hk
    rcases hk with rfl | rfl | rfl | rfl | rfl | rfl
    · exfalso; exact hk2 (by simp [k₁])
    · exfalso; exact hk2 (by simp [k₁])
    · exfalso; exact hk2 (by simp [k₂])
    · exfalso; exact hk2 (by simp [k₂])
    · exact hU0_k3 r
    · exact hU0_nk3 r
  have hreal_w0 : IsRealFourierField K₀ w₀ := fun k hk r => by
    simp only [K₀, Finset.mem_insert, Finset.mem_singleton] at hk
    rcases hk with rfl | rfl | rfl | rfl | rfl | rfl
    · simp [hw0_k1, hw0_nk1]
    · simp [hw0_k1, hw0_nk1]
    · simp [hw0_k2, hw0_nk2]
    · simp [hw0_k2, hw0_nk2]
    · simp [hw0_k3, hw0_nk3]; split_ifs <;> simp
    · simp [hw0_k3, hw0_nk3]; split_ifs <;> simp
  have hdiv_w0 : IsDivFreeOn K₀ w₀ := fun k hk => by
    simp only [K₀, Finset.mem_insert, Finset.mem_singleton] at hk
    rcases hk with rfl | rfl | rfl | rfl | rfl | rfl
    · rw [Fin.sum_univ_three]; simp [hw0_k1]
    · rw [Fin.sum_univ_three]; simp [hw0_nk1]
    · rw [Fin.sum_univ_three]; simp [hw0_k2]
    · rw [Fin.sum_univ_three]; simp [hw0_nk2]
    · rw [Fin.sum_univ_three]; simp only [hw0_k3]; dsimp only [k₃]; simp
    · rw [Fin.sum_univ_three]; simp only [hw0_nk3, Pi.neg_apply]; dsimp only [k₃]; simp
  have hreal_u0 : IsRealFourierField K₀ u₀ := fun k hk r => by
    dsimp only [u₀]
    rw [hreal_U0 k hk r, hreal_w0 k hk r, star_add]
  have hdiv_u0 : IsDivFreeOn K₀ u₀ := fun k hk => by
    dsimp only [u₀]
    have hs : ∑ r : Fin 3, ((k r : ℤ) : ℂ) * (U₀ k r + w₀ k r) =
        (∑ r : Fin 3, ((k r : ℤ) : ℂ) * U₀ k r) + ∑ r : Fin 3, ((k r : ℤ) : ℂ) * w₀ k r := by
      rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl fun r _ => by ring
    rw [hs, hdiv_U0 k hk, hdiv_w0 k hk, add_zero]
  have hnot25_u0 : ¬ Is25DFourierField K₀ u₀ := by
    intro h25
    have hk3_mem : k₃ ∈ K₀ := by simp [K₀]
    have hk3_2 : k₃ 2 ≠ 0 := by simp [k₃]
    have hz := h25 k₃ hk3_mem hk3_2 0
    have hval : u₀ k₃ 0 = (ε : ℂ) := by simp [u₀, hU0_k3, hw0_k3]
    rw [hval] at hz
    exact hε_pos.ne' (Complex.ofReal_eq_zero.mp hz)
  have hhel_U0 : 0 < galerkinHelicity K₀ U₀ := by
    have hm1 : k₁ ∉ ({-k₁, k₂, -k₂, k₃, -k₃} : Finset (Fin 3 → ℤ)) := by
      simp [hne1_n1, hne1_2, hne1_n2, hne1_3, hne1_n3]
    have hm2 : -k₁ ∉ ({k₂, -k₂, k₃, -k₃} : Finset (Fin 3 → ℤ)) := by
      simp [hnen1_2, hnen1_n2, hnen1_3, hnen1_n3]
    have hm3 : k₂ ∉ ({-k₂, k₃, -k₃} : Finset (Fin 3 → ℤ)) := by
      simp [hne2_n2, hne2_3, hne2_n3]
    have hm4 : -k₂ ∉ ({k₃, -k₃} : Finset (Fin 3 → ℤ)) := by
      simp [hnen2_3, hnen2_n3]
    have hm5 : k₃ ∉ ({-k₃} : Finset (Fin 3 → ℤ)) := by simp [hne3_n3]
    unfold galerkinHelicity
    dsimp only [K₀]
    rw [Finset.sum_insert hm1, Finset.sum_insert hm2, Finset.sum_insert hm3,
      Finset.sum_insert hm4, Finset.sum_insert hm5, Finset.sum_singleton]
    have hk1_hel : ∑ r : Fin 3, (star (U₀ k₁ r) * fourierVort3 k₁ (U₀ k₁) r).re = 4 * Real.pi * A ^ 2 := by
      rw [Fin.sum_univ_three]
      simp only [fourierVort3, cross3C, hU0_k1]
      dsimp only [k₁]
      simp [Complex.mul_re, Complex.mul_im,
        Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im, Complex.neg_re]
      ring
    have hnk1_hel : ∑ r : Fin 3, (star (U₀ (-k₁) r) * fourierVort3 (-k₁) (U₀ (-k₁)) r).re = 4 * Real.pi * A ^ 2 := by
      rw [Fin.sum_univ_three]
      simp only [fourierVort3, cross3C, hU0_nk1]
      dsimp only [k₁]
      simp [Pi.neg_apply, Complex.mul_re, Complex.mul_im,
        Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im, Complex.neg_re]
      ring
    have hk2_hel : ∑ r : Fin 3, (star (U₀ k₂ r) * fourierVort3 k₂ (U₀ k₂) r).re = 0 := by
      rw [Fin.sum_univ_three]
      simp only [fourierVort3, cross3C, hU0_k2]
      dsimp only [k₂]
      simp [Complex.mul_re, Complex.mul_im,
        Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im, Complex.neg_re]
    have hnk2_hel : ∑ r : Fin 3, (star (U₀ (-k₂) r) * fourierVort3 (-k₂) (U₀ (-k₂)) r).re = 0 := by
      rw [Fin.sum_univ_three]
      simp only [fourierVort3, cross3C, hU0_nk2]
      dsimp only [k₂]
      simp [Pi.neg_apply, Complex.mul_re, Complex.mul_im,
        Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im, Complex.neg_re]
    have hk3_hel : ∑ r : Fin 3, (star (U₀ k₃ r) * fourierVort3 k₃ (U₀ k₃) r).re = 0 := by
      rw [Fin.sum_univ_three]; simp [fourierVort3, cross3C, hU0_k3]
    have hnk3_hel : ∑ r : Fin 3, (star (U₀ (-k₃) r) * fourierVort3 (-k₃) (U₀ (-k₃)) r).re = 0 := by
      rw [Fin.sum_univ_three]; simp [fourierVort3, cross3C, hU0_nk3]
    rw [hk1_hel, hnk1_hel, hk2_hel, hnk2_hel, hk3_hel, hnk3_hel]
    positivity
  have hadv_3D : ∃ m : Fin 3 → ℤ, ∃ r : Fin 3, m 2 ≠ 0 ∧ galerkinAdvection K₀ u₀ u₀ m r ≠ 0 := by
    refine ⟨k₁ + k₃, 0, by simp [k₁, k₃], ?_⟩
    unfold galerkinAdvection
    have hsum_eq :
        (∑ p ∈ K₀, ∑ q ∈ K₀,
            if p + q = k₁ + k₃ then (∑ j : Fin 3, u₀ p j * ((q j : ℤ) : ℂ)) * u₀ q 0 else 0) =
          Complex.I * (A : ℂ) * (ε : ℂ) := by
      have hk1_term :
          (∑ q ∈ K₀, if k₁ + q = k₁ + k₃ then (∑ j : Fin 3, u₀ k₁ j * ((q j : ℤ) : ℂ)) * u₀ q 0 else 0) =
            Complex.I * (A : ℂ) * (ε : ℂ) := by
        rw [Finset.sum_eq_single k₃]
        · simp only [↓reduceIte]
          rw [Fin.sum_univ_three]
          simp [u₀, hU0_k1, hw0_k1, hU0_k3, hw0_k3, k₃]
        · intro q _ hq
          have hne : k₁ + q ≠ k₁ + k₃ := fun h => hq (add_left_cancel h)
          simp [hne]
        · intro hk3; exact absurd (by simp [K₀]) hk3
      have hother : ∀ p ∈ K₀, p ≠ k₁ →
          (∑ q ∈ K₀, if p + q = k₁ + k₃ then (∑ j : Fin 3, u₀ p j * ((q j : ℤ) : ℂ)) * u₀ q 0 else 0) = 0 := by
        intro p hp hp1
        refine Finset.sum_eq_zero fun q hq => ?_
        by_cases hpq : p + q = k₁ + k₃
        · by_cases hqk3 : q = k₃
          · subst hqk3; exact absurd (add_right_cancel hpq) hp1
          · by_cases hqk1 : q = k₁
            · subst hqk1; simp [hpq, u₀, hU0_k1, hw0_k1]
            · exfalso
              have hq2_le0 : q 2 ≤ 0 := by
                simp only [K₀, Finset.mem_insert, Finset.mem_singleton] at hq
                rcases hq with rfl | rfl | rfl | rfl | rfl | rfl <;>
                  simp_all [k₁, k₂, k₃]
              have hp2_ge1 : 1 ≤ p 2 := by
                have h2 := congr_fun hpq 2
                change p 2 + q 2 = k₁ 2 + k₃ 2 at h2
                have hk12 : k₁ 2 = 0 := by simp [k₁]
                have hk32 : k₃ 2 = 1 := by simp [k₃]
                omega
              have hpk3 : p = k₃ := by
                simp only [K₀, Finset.mem_insert, Finset.mem_singleton] at hp
                rcases hp with rfl | rfl | rfl | rfl | rfl | rfl
                · exfalso; simp [k₁] at hp2_ge1
                · exfalso; simp [k₁] at hp2_ge1
                · exfalso; simp [k₂] at hp2_ge1
                · exfalso; simp [k₂] at hp2_ge1
                · rfl
                · exfalso; simp [k₃] at hp2_ge1
              subst hpk3
              exact hqk1 (add_left_cancel (hpq.trans (add_comm k₁ k₃)))
        · simp [hpq]
      rw [Finset.sum_eq_single k₁ (fun p hp hp1 => hother p hp hp1) (fun hk1 => absurd (by simp [K₀]) hk1)]
      exact hk1_term
    rw [hsum_eq]
    refine mul_ne_zero (mul_ne_zero (Complex.ofReal_ne_zero.mpr (by positivity)) Complex.I_ne_zero) ?_
    exact mul_ne_zero (mul_ne_zero Complex.I_ne_zero (Complex.ofReal_ne_zero.mpr hA_pos.ne'))
      (Complex.ofReal_ne_zero.mpr hε_pos.ne')
  have hm1 : k₁ ∉ ({-k₁, k₂, -k₂, k₃, -k₃} : Finset (Fin 3 → ℤ)) := by
    simp [hne1_n1, hne1_2, hne1_n2, hne1_3, hne1_n3]
  have hm2 : -k₁ ∉ ({k₂, -k₂, k₃, -k₃} : Finset (Fin 3 → ℤ)) := by
    simp [hnen1_2, hnen1_n2, hnen1_3, hnen1_n3]
  have hm3 : k₂ ∉ ({-k₂, k₃, -k₃} : Finset (Fin 3 → ℤ)) := by
    simp [hne2_n2, hne2_3, hne2_n3]
  have hm4 : -k₂ ∉ ({k₃, -k₃} : Finset (Fin 3 → ℤ)) := by
    simp [hnen2_3, hnen2_n3]
  have hm5 : k₃ ∉ ({-k₃} : Finset (Fin 3 → ℤ)) := by simp [hne3_n3]
  have hnorm_k : ∀ k ∈ K₀, normSq3R (kVec k) = 1 ∧ Real.sqrt (normSq3R (kVec k)) = 1 := fun k hk => by
    simp only [K₀, Finset.mem_insert, Finset.mem_singleton] at hk
    have h1 : normSq3R (kVec k) = 1 := by
      rcases hk with rfl | rfl | rfl | rfl | rfl | rfl <;>
        · unfold normSq3R dot3R kVec; simp [k₁, k₂, k₃, Fin.sum_univ_three]
    exact ⟨h1, by rw [h1, Real.sqrt_one]⟩
  have hu0_sq :
      (∑ r : Fin 3, ‖u₀ k₁ r‖ ^ 2 = 2 * A ^ 2) ∧
      (∑ r : Fin 3, ‖u₀ (-k₁) r‖ ^ 2 = 2 * A ^ 2) ∧
      (∑ r : Fin 3, ‖u₀ k₂ r‖ ^ 2 = 2 * A ^ 2) ∧
      (∑ r : Fin 3, ‖u₀ (-k₂) r‖ ^ 2 = 2 * A ^ 2) ∧
      (∑ r : Fin 3, ‖u₀ k₃ r‖ ^ 2 = ε ^ 2) ∧
      (∑ r : Fin 3, ‖u₀ (-k₃) r‖ ^ 2 = ε ^ 2) := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [Fin.sum_univ_three]; simp [u₀, hU0_k1, hw0_k1, Real.norm_of_nonneg hA_pos.le]; ring
    · rw [Fin.sum_univ_three]; simp [u₀, hU0_nk1, hw0_nk1, Real.norm_of_nonneg hA_pos.le]; ring
    · rw [Fin.sum_univ_three]; simp [u₀, hU0_k2, hw0_k2, Real.norm_of_nonneg hA_pos.le]; ring
    · rw [Fin.sum_univ_three]; simp [u₀, hU0_nk2, hw0_nk2, Real.norm_of_nonneg hA_pos.le]; ring
    · rw [Fin.sum_univ_three]; simp [u₀, hU0_k3, hw0_k3, Real.norm_of_nonneg hε_pos.le]
    · rw [Fin.sum_univ_three]; simp [u₀, hU0_nk3, hw0_nk3, Real.norm_of_nonneg hε_pos.le]
  have hchi_gt : Bpos + 1 < galerkinChiMinusOne K₀ (fun _ => u₀) 0 := by
    unfold galerkinChiMinusOne vecNorm3C
    dsimp only [K₀]
    rw [Finset.sum_insert hm1, Finset.sum_insert hm2, Finset.sum_insert hm3,
      Finset.sum_insert hm4, Finset.sum_insert hm5, Finset.sum_singleton]
    have hn1 : normSq3R (kVec k₁) = 1 := (hnorm_k k₁ (by simp [K₀])).1
    have hn_n1 : normSq3R (kVec (-k₁)) = 1 := (hnorm_k (-k₁) (by simp [K₀])).1
    have hn2 : normSq3R (kVec k₂) = 1 := (hnorm_k k₂ (by simp [K₀])).1
    have hn_n2 : normSq3R (kVec (-k₂)) = 1 := (hnorm_k (-k₂) (by simp [K₀])).1
    have hn3 : normSq3R (kVec k₃) = 1 := (hnorm_k k₃ (by simp [K₀])).1
    have hn_n3 : normSq3R (kVec (-k₃)) = 1 := (hnorm_k (-k₃) (by simp [K₀])).1
    rw [hn1, hn_n1, hn2, hn_n2, hn3, hn_n3, Real.sqrt_one, mul_one,
      hu0_sq.1, hu0_sq.2.1, hu0_sq.2.2.1, hu0_sq.2.2.2.1, hu0_sq.2.2.2.2.1, hu0_sq.2.2.2.2.2]
    have hrt_ge : A ≤ Real.sqrt (2 * A ^ 2) := by
      have hsq : A ^ 2 ≤ 2 * A ^ 2 := by nlinarith [sq_nonneg A]
      calc
        A = Real.sqrt (A ^ 2) := (Real.sqrt_sq hA_pos.le).symm
        _ ≤ Real.sqrt (2 * A ^ 2) := Real.sqrt_le_sqrt hsq
    have hterm_ge : (Bpos + 1) / 2 ≤ Real.sqrt (2 * A ^ 2) / (2 * Real.pi) := by
      have hdiv := div_le_div_of_nonneg_right hrt_ge (by positivity : 0 ≤ 2 * Real.pi)
      have heq : A / (2 * Real.pi) = (Bpos + 1) / 2 := by
        dsimp only [A]; field_simp [Real.pi_ne_zero]
      linarith
    have hε_pos_term : 0 < Real.sqrt (ε ^ 2) / (2 * Real.pi) := by
      rw [Real.sqrt_sq hε_pos.le]; positivity
    have hBpos_ge1 : 1 ≤ Bpos := le_trans (le_max_right B 1) (le_max_left _ ν)
    linarith
  have hchi_B : B < galerkinChiMinusOne K₀ (fun _ => u₀) 0 := by
    have hB_le : B ≤ Bpos := le_trans (le_max_left B 1) (le_max_left _ ν)
    linarith
  have hchi_nu : ν < galerkinChiMinusOne K₀ (fun _ => u₀) 0 := by
    have hnu_le : ν ≤ Bpos := le_max_right _ ν
    linarith
  have hE_val : galerkinEnergy K₀ (fun _ => u₀) 0 = 4 * A ^ 2 + ε ^ 2 := by
    unfold galerkinEnergy
    dsimp only [K₀]
    rw [Finset.sum_insert hm1, Finset.sum_insert hm2, Finset.sum_insert hm3,
      Finset.sum_insert hm4, Finset.sum_insert hm5, Finset.sum_singleton]
    rw [hu0_sq.1, hu0_sq.2.1, hu0_sq.2.2.1, hu0_sq.2.2.2.1, hu0_sq.2.2.2.2.1, hu0_sq.2.2.2.2.2]
    ring
  have hΩ_val : galerkinEnstrophy K₀ (fun _ => u₀) 0 = 32 * Real.pi ^ 2 * A ^ 2 + 8 * Real.pi ^ 2 * ε ^ 2 := by
    rw [galerkinEnstrophy_eq_weighted_sum35 K₀ u₀ hdiv_u0]
    dsimp only [K₀]
    rw [Finset.sum_insert hm1, Finset.sum_insert hm2, Finset.sum_insert hm3,
      Finset.sum_insert hm4, Finset.sum_insert hm5, Finset.sum_singleton]
    have hn1 : normSq3R (kVec k₁) = 1 := (hnorm_k k₁ (by simp [K₀])).1
    have hn_n1 : normSq3R (kVec (-k₁)) = 1 := (hnorm_k (-k₁) (by simp [K₀])).1
    have hn2 : normSq3R (kVec k₂) = 1 := (hnorm_k k₂ (by simp [K₀])).1
    have hn_n2 : normSq3R (kVec (-k₂)) = 1 := (hnorm_k (-k₂) (by simp [K₀])).1
    have hn3 : normSq3R (kVec k₃) = 1 := (hnorm_k k₃ (by simp [K₀])).1
    have hn_n3 : normSq3R (kVec (-k₃)) = 1 := (hnorm_k (-k₃) (by simp [K₀])).1
    rw [hn1, hn_n1, hn2, hn_n2, hn3, hn_n3,
      hu0_sq.1, hu0_sq.2.1, hu0_sq.2.2.1, hu0_sq.2.2.2.1, hu0_sq.2.2.2.2.1, hu0_sq.2.2.2.2.2]
    ring
  have hB_le_pos : B ≤ Bpos := le_trans (le_max_left B 1) (le_max_left _ ν)
  have hBpos_ge1 : 1 ≤ Bpos := le_trans (le_max_right B 1) (le_max_left _ ν)
  have hpi_gt : 3 < Real.pi := Real.pi_gt_three
  have hA_gt_B : Bpos < A := by
    have h1 : 3 * (Bpos + 1) < Real.pi * (Bpos + 1) :=
      mul_lt_mul_of_pos_right hpi_gt (by linarith only [hBpos_ge1])
    dsimp only [A]
    linarith only [h1, hBpos_ge1]
  have hA_sq : A ≤ A ^ 2 := by
    have hA_ge1 : 1 ≤ A := by linarith only [hA_gt_B, hBpos_ge1]
    rw [sq]
    simpa using mul_le_mul_of_nonneg_right hA_ge1 (by linarith only [hA_ge1])
  have hE_gt_Bpos : Bpos < galerkinEnergy K₀ (fun _ => u₀) 0 := by
    rw [hE_val]
    linarith [sq_nonneg ε, hA_gt_B, hA_sq]
  have hΩ_gt_Bpos : Bpos < galerkinEnstrophy K₀ (fun _ => u₀) 0 := by
    rw [hΩ_val]
    have hpi2 : (9 : ℝ) ≤ Real.pi ^ 2 := by
      have h := mul_lt_mul hpi_gt hpi_gt.le (by norm_num : (0 : ℝ) < 3) (by linarith only [hpi_gt])
      rw [sq]
      linarith only [h]
    have hterm1 : Bpos < 32 * Real.pi ^ 2 * A ^ 2 := by
      have h1 : A ^ 2 ≤ Real.pi ^ 2 * A ^ 2 := by
        simpa using mul_le_mul_of_nonneg_right (by linarith only [hpi2] : (1 : ℝ) ≤ Real.pi ^ 2) (sq_nonneg A)
      linarith [sq_nonneg A, hA_gt_B, hA_sq, h1]
    have hε2 : 0 ≤ 8 * Real.pi ^ 2 * ε ^ 2 := by positivity
    linarith [hε2, hterm1]
  have hE_gt_B : B < galerkinEnergy K₀ (fun _ => u₀) 0 := by linarith
  have hΩ_gt_B : B < galerkinEnstrophy K₀ (fun _ => u₀) 0 := by linarith
  have hEO_gt_B : B < galerkinEnergy K₀ (fun _ => u₀) 0 * galerkinEnstrophy K₀ (fun _ => u₀) 0 := by
    have h1 : 1 < galerkinEnstrophy K₀ (fun _ => u₀) 0 := by linarith
    have hm := mul_lt_mul hE_gt_Bpos h1.le (by norm_num : (0 : ℝ) < 1)
      (galerkinEnergy_nonneg35 K₀ (fun _ => u₀) 0)
    linarith
  have hEO2_gt_B : B < galerkinEnergy K₀ (fun _ => u₀) 0 * (galerkinEnstrophy K₀ (fun _ => u₀) 0) ^ 2 := by
    have h1 : 1 ≤ galerkinEnstrophy K₀ (fun _ => u₀) 0 := by linarith
    have h2 : galerkinEnstrophy K₀ (fun _ => u₀) 0 ≤ (galerkinEnstrophy K₀ (fun _ => u₀) 0) ^ 2 := by
      rw [sq]
      simpa using mul_le_mul_of_nonneg_right h1 (by linarith only [h1])
    have hm := mul_le_mul_of_nonneg_left h2 (galerkinEnergy_nonneg35 K₀ (fun _ => u₀) 0)
    linarith
  let Bh0 : ℝ := 2 / (Real.pi ^ 4 * ν ^ 2) * (16 * Real.pi ^ 2 * A ^ 2)
  let Ωmax0 : ℝ := 16 * Real.pi ^ 2 * A ^ 2 + (16 * Real.pi ^ 2 * A ^ 2) * Real.exp Bh0
  let Pint0 : ℝ := (16 * Real.pi ^ 2 * A ^ 2) / (2 * ν) +
    ((16 * Real.pi ^ 2 * A ^ 2) / ν) * (1 + Bh0 * Real.exp Bh0)
  let M_Ω : ℝ := 2 * Ωmax0 + 2 * (8 * Real.pi ^ 2 * ε ^ 2) * Real.exp I_U0
  let M_P : ℝ := 2 * Pint0 + (2 / ν) * (8 * Real.pi ^ 2 * ε ^ 2) * (1 + I_U0 * Real.exp I_U0)
  let C_E : ℝ := ε ^ 2 * Real.exp ((4 / (Real.pi ^ 4 * ν)) * Pint0)
  refine ⟨K₀, U₀, u₀, M_Ω, M_P, C_E, hsymK0, h0K0, hreal_U0, hdiv_U0, h25_U0, hreal_u0, hdiv_u0,
    hnot25_u0, hhel_U0, hadv_3D, hchi_B, hchi_nu, hE_gt_B, hΩ_gt_B, hEO_gt_B, hEO2_gt_B, ?_⟩
  intro K hsub h0K hzero U u hsol_U hU0 hsol_u hu0 T hT
  have hU0_ext : ∀ k ∈ K, k ∉ K₀ → ∀ r : Fin 3, U 0 k r = 0 := fun k hk hnk r => by
    rw [hU0]; exact (hzero k hk hnk r).1
  have hu0_ext : ∀ k ∈ K, k ∉ K₀ → ∀ r : Fin 3, u 0 k r = 0 := fun k hk hnk r => by
    rw [hu0]; exact (hzero k hk hnk r).2
  have h25_K : Is25DFourierField K (U 0) := fun k hk hk2 r => by
    by_cases hk0 : k ∈ K₀
    · rw [hU0]; exact h25_U0 k hk0 hk2 r
    · exact hU0_ext k hk hk0 r
  have hU0_sq :
      (∑ r : Fin 3, ‖U 0 k₁ r‖ ^ 2 = 2 * A ^ 2) ∧
      (∑ r : Fin 3, ‖U 0 (-k₁) r‖ ^ 2 = 2 * A ^ 2) ∧
      (∑ r : Fin 3, ‖U 0 k₂ r‖ ^ 2 = 2 * A ^ 2) ∧
      (∑ r : Fin 3, ‖U 0 (-k₂) r‖ ^ 2 = 2 * A ^ 2) ∧
      (∑ r : Fin 3, ‖U 0 k₃ r‖ ^ 2 = 0) ∧
      (∑ r : Fin 3, ‖U 0 (-k₃) r‖ ^ 2 = 0) := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [hU0, Fin.sum_univ_three]; simp [hU0_k1, Real.norm_of_nonneg hA_pos.le]; ring
    · rw [hU0, Fin.sum_univ_three]; simp [hU0_nk1, Real.norm_of_nonneg hA_pos.le]; ring
    · rw [hU0, Fin.sum_univ_three]; simp [hU0_k2, Real.norm_of_nonneg hA_pos.le]; ring
    · rw [hU0, Fin.sum_univ_three]; simp [hU0_nk2, Real.norm_of_nonneg hA_pos.le]; ring
    · rw [hU0, Fin.sum_univ_three]; simp [hU0_k3]
    · rw [hU0, Fin.sum_univ_three]; simp [hU0_nk3]
  have hEU_eq : galerkinEnergy K U 0 = 4 * A ^ 2 := by
    unfold galerkinEnergy
    rw [← Finset.sum_subset hsub (fun k hk hnk => by
      simp [hU0_ext k hk hnk])]
    dsimp only [K₀]
    rw [Finset.sum_insert hm1, Finset.sum_insert hm2, Finset.sum_insert hm3,
      Finset.sum_insert hm4, Finset.sum_insert hm5, Finset.sum_singleton]
    rw [hU0_sq.1, hU0_sq.2.1, hU0_sq.2.2.1, hU0_sq.2.2.2.1, hU0_sq.2.2.2.2.1, hU0_sq.2.2.2.2.2]
    ring
  have hΩh_eq : galerkinHorizEnstrophy K U 0 = 16 * Real.pi ^ 2 * A ^ 2 := by
    unfold galerkinHorizEnstrophy
    rw [← Finset.sum_subset hsub (fun k hk hnk => by
      simp [hU0_ext k hk hnk])]
    dsimp only [K₀]
    rw [Finset.sum_insert hm1, Finset.sum_insert hm2, Finset.sum_insert hm3,
      Finset.sum_insert hm4, Finset.sum_insert hm5, Finset.sum_singleton]
    have hn1 : normSq3R (kVec k₁) = 1 := (hnorm_k k₁ (by simp [K₀])).1
    have hn_n1 : normSq3R (kVec (-k₁)) = 1 := (hnorm_k (-k₁) (by simp [K₀])).1
    have hn2 : normSq3R (kVec k₂) = 1 := (hnorm_k k₂ (by simp [K₀])).1
    have hn_n2 : normSq3R (kVec (-k₂)) = 1 := (hnorm_k (-k₂) (by simp [K₀])).1
    have hn3 : normSq3R (kVec k₃) = 1 := (hnorm_k k₃ (by simp [K₀])).1
    have hn_n3 : normSq3R (kVec (-k₃)) = 1 := (hnorm_k (-k₃) (by simp [K₀])).1
    rw [hn1, hn_n1, hn2, hn_n2, hn3, hn_n3, hU0]
    simp [hU0_k1, hU0_nk1, hU0_k2, hU0_nk2, hU0_k3, hU0_nk3, Real.norm_of_nonneg hA_pos.le]
    ring
  have hΩ3_eq : galerkinVertEnstrophy K U 0 = 16 * Real.pi ^ 2 * A ^ 2 := by
    unfold galerkinVertEnstrophy
    rw [← Finset.sum_subset hsub (fun k hk hnk => by
      simp [hU0_ext k hk hnk])]
    dsimp only [K₀]
    rw [Finset.sum_insert hm1, Finset.sum_insert hm2, Finset.sum_insert hm3,
      Finset.sum_insert hm4, Finset.sum_insert hm5, Finset.sum_singleton]
    have hn1 : normSq3R (kVec k₁) = 1 := (hnorm_k k₁ (by simp [K₀])).1
    have hn_n1 : normSq3R (kVec (-k₁)) = 1 := (hnorm_k (-k₁) (by simp [K₀])).1
    have hn2 : normSq3R (kVec k₂) = 1 := (hnorm_k k₂ (by simp [K₀])).1
    have hn_n2 : normSq3R (kVec (-k₂)) = 1 := (hnorm_k (-k₂) (by simp [K₀])).1
    have hn3 : normSq3R (kVec k₃) = 1 := (hnorm_k k₃ (by simp [K₀])).1
    have hn_n3 : normSq3R (kVec (-k₃)) = 1 := (hnorm_k (-k₃) (by simp [K₀])).1
    rw [hn1, hn_n1, hn2, hn_n2, hn3, hn_n3, hU0]
    simp [hU0_k1, hU0_nk1, hU0_k2, hU0_nk2, hU0_k3, hU0_nk3, Real.norm_of_nonneg hA_pos.le]
    ring
  let w : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ := fun t k r => u t k r - U t k r
  have hw_ext : ∀ k ∈ K, k ∉ K₀ → ∀ r : Fin 3, w 0 k r = 0 := fun k hk hnk r => by
    dsimp only [w]; rw [hu0_ext k hk hnk r, hU0_ext k hk hnk r, sub_zero]
  have hdiv_w0_K : IsDivFreeOn K (w 0) := fun k hk => by
    dsimp only [w]
    have hsplit : ∑ r : Fin 3, ((k r : ℤ) : ℂ) * (u 0 k r - U 0 k r) =
        (∑ r : Fin 3, ((k r : ℤ) : ℂ) * u 0 k r) - ∑ r : Fin 3, ((k r : ℤ) : ℂ) * U 0 k r := by
      rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun r _ => by ring
    rw [hsplit, hsol_u.divFree 0 k hk, hsol_U.divFree 0 k hk, sub_zero]
  have hEw0_eq : galerkinEnergy K w 0 = ε ^ 2 := by
    unfold galerkinEnergy
    rw [← Finset.sum_subset hsub (fun k hk hnk => by
      simp [hw_ext k hk hnk])]
    dsimp only [K₀]
    rw [Finset.sum_insert hm1, Finset.sum_insert hm2, Finset.sum_insert hm3,
      Finset.sum_insert hm4, Finset.sum_insert hm5, Finset.sum_singleton]
    have hw_k : ∀ k ∈ K₀, ∑ r : Fin 3, ‖w 0 k r‖ ^ 2 = ∑ r : Fin 3, ‖w₀ k r‖ ^ 2 := fun k _ => by
      refine Finset.sum_congr rfl fun r _ => ?_
      dsimp only [w]; rw [hu0, hU0]; dsimp only [u₀]; simp
    rw [hw_k k₁ (by simp [K₀]), hw_k (-k₁) (by simp [K₀]), hw_k k₂ (by simp [K₀]),
      hw_k (-k₂) (by simp [K₀]), hw_k k₃ (by simp [K₀]), hw_k (-k₃) (by simp [K₀])]
    rw [Fin.sum_univ_three, Fin.sum_univ_three, Fin.sum_univ_three,
      Fin.sum_univ_three, Fin.sum_univ_three, Fin.sum_univ_three]
    simp [hw0_k1, hw0_nk1, hw0_k2, hw0_nk2, hw0_k3, hw0_nk3, Real.norm_of_nonneg hε_pos.le]
    ring
  have hΩw0_eq : galerkinEnstrophy K w 0 = 8 * Real.pi ^ 2 * ε ^ 2 := by
    rw [galerkinEnstrophy_time_eq_weighted_sum35 K w 0 hdiv_w0_K]
    rw [← Finset.sum_subset hsub (fun k hk hnk => by
      simp [hw_ext k hk hnk])]
    dsimp only [K₀]
    rw [Finset.sum_insert hm1, Finset.sum_insert hm2, Finset.sum_insert hm3,
      Finset.sum_insert hm4, Finset.sum_insert hm5, Finset.sum_singleton]
    have hw_k : ∀ k ∈ K₀, ∑ r : Fin 3, ‖w 0 k r‖ ^ 2 = ∑ r : Fin 3, ‖w₀ k r‖ ^ 2 := fun k _ => by
      refine Finset.sum_congr rfl fun r _ => ?_
      dsimp only [w]; rw [hu0, hU0]; dsimp only [u₀]; simp
    have hn1 : normSq3R (kVec k₁) = 1 := (hnorm_k k₁ (by simp [K₀])).1
    have hn_n1 : normSq3R (kVec (-k₁)) = 1 := (hnorm_k (-k₁) (by simp [K₀])).1
    have hn2 : normSq3R (kVec k₂) = 1 := (hnorm_k k₂ (by simp [K₀])).1
    have hn_n2 : normSq3R (kVec (-k₂)) = 1 := (hnorm_k (-k₂) (by simp [K₀])).1
    have hn3 : normSq3R (kVec k₃) = 1 := (hnorm_k k₃ (by simp [K₀])).1
    have hn_n3 : normSq3R (kVec (-k₃)) = 1 := (hnorm_k (-k₃) (by simp [K₀])).1
    rw [hn1, hn_n1, hn2, hn_n2, hn3, hn_n3,
      hw_k k₁ (by simp [K₀]), hw_k (-k₁) (by simp [K₀]), hw_k k₂ (by simp [K₀]),
      hw_k (-k₂) (by simp [K₀]), hw_k k₃ (by simp [K₀]), hw_k (-k₃) (by simp [K₀])]
    rw [Fin.sum_univ_three, Fin.sum_univ_three, Fin.sum_univ_three,
      Fin.sum_univ_three, Fin.sum_univ_three, Fin.sum_univ_three]
    simp [hw0_k1, hw0_nk1, hw0_k2, hw0_nk2, hw0_k3, hw0_nk3, Real.norm_of_nonneg hε_pos.le]
    ring
  have hsmall_K : galerkinEnstrophy K w 0 * Real.exp I_U0 < Real.pi ^ 4 * ν ^ 2 / 144 := by
    rw [hΩw0_eq]
    have heq : 8 * Real.pi ^ 2 * ε ^ 2 * Real.exp I_U0 = Real.pi ^ 4 * ν ^ 2 / 200 := by
      dsimp only [ε]
      rw [mul_pow, ← Real.exp_nat_mul]
      have he : Real.exp (↑2 * (-I_U0 / 2)) * Real.exp I_U0 = 1 := by
        rw [← Real.exp_add]
        simp [show (2 : ℝ) * (-I_U0 / 2) + I_U0 = 0 by ring]
      calc
        8 * Real.pi ^ 2 * ((Real.pi * ν / 40) ^ 2 * Real.exp (↑2 * (-I_U0 / 2))) * Real.exp I_U0
            = (8 * Real.pi ^ 2 * (Real.pi * ν / 40) ^ 2) * (Real.exp (↑2 * (-I_U0 / 2)) * Real.exp I_U0) := by ring
        _ = 8 * Real.pi ^ 2 * (Real.pi * ν / 40) ^ 2 * 1 := by rw [he]
        _ = Real.pi ^ 4 * ν ^ 2 / 200 := by ring
    rw [heq]
    have hpos : 0 < Real.pi ^ 4 * ν ^ 2 := by positivity
    linarith
  have hstab := step35_3D_perturbation_global_stability_around_large_25D K h0K ν hν u U hsol_u hsol_U h25_K
  have hdec := (step35_3D_perturbation_exponential_decay_and_L2_convergence K h0K ν hν u U hsol_u hsol_U h25_K).1 T hT
  rw [hEU_eq, hΩh_eq, hΩ3_eq] at hstab
  rw [hΩh_eq, hΩ3_eq] at hdec
  have hsmall_exact :
      galerkinEnstrophy K (fun t k r => u t k r - U t k r) 0 * Real.exp I_U0 <
        Real.pi ^ 4 * ν ^ 2 / 144 := hsmall_K
  obtain ⟨_, _, _, hp4, hp5⟩ := hstab hsmall_exact T hT
  have hΩw0_exact : galerkinEnstrophy K (fun t k r => u t k r - U t k r) 0 = 8 * Real.pi ^ 2 * ε ^ 2 := hΩw0_eq
  rw [hΩw0_exact] at hp4 hp5
  have hp4_M : galerkinEnstrophy K u T ≤ M_Ω := by
    dsimp only [M_Ω, Ωmax0, Bh0]
    exact hp4
  have hp5_M : ∫ t in (0 : ℝ)..T, galerkinPalinstrophy K u t ≤ M_P := by
    dsimp only [M_P, Pint0, Bh0]
    exact hp5
  have hE_dec :
      galerkinEnergy K (fun t k r => u t k r - U t k r) T ≤
        C_E * Real.exp (-4 * Real.pi ^ 2 * ν * T) := by
    rw [hEw0_eq] at hdec
    have heq_CE :
        ε ^ 2 *
            Real.exp
              (4 / (Real.pi ^ 4 * ν) *
                  (16 * Real.pi ^ 2 * A ^ 2 / (2 * ν) +
                    16 * Real.pi ^ 2 * A ^ 2 / ν *
                      (1 +
                        2 / (Real.pi ^ 4 * ν ^ 2) * (16 * Real.pi ^ 2 * A ^ 2) *
                          Real.exp (2 / (Real.pi ^ 4 * ν ^ 2) * (16 * Real.pi ^ 2 * A ^ 2)))) -
                4 * Real.pi ^ 2 * ν * T) =
          C_E * Real.exp (-4 * Real.pi ^ 2 * ν * T) := by
      dsimp only [C_E, Pint0, Bh0]
      rw [sub_eq_add_neg, show -(4 * Real.pi ^ 2 * ν * T) = -4 * Real.pi ^ 2 * ν * T by ring,
        Real.exp_add]
      ring
    rwa [heq_CE] at hdec
  exact ⟨hp4_M, hp5_M, hE_dec⟩

end NavierStokesContinuum

