module

public import NavierStokesContinuum.TimeDependentNavierStokesAndEnergy
public import Mathlib.Topology.Algebra.InfiniteSum.Real

/-!
# Step 30 (`NavierStokesContinuum.GalerkinEnstrophyAndSobolevEmbedding`)
3D Torus Lattice `H^2 hookrightarrow ℓ¹(ℤ³)` Wiener-Algebra Sobolev Embedding,
Exact Galerkin Enstrophy–Palinstrophy ODE, & Concrete Uniform-in-`K` Small-Data Global
`H¹ ∩ L²_t H²` Regularity on `Torus3`:

1. **Explicit 3D Inverse-Quartic Lattice Convergence (`≤ 52`)**:
   `step30_torus3_lattice_finite_inv_quartic_le` and `step30_torus3_lattice_inv_quartic_summable`
   via concentric cube shells `shell3 m = cube3 m \ cube3 (m - 1)` (`#(shell3 m) ≤ 26 m²`) and
   telescoping `∑ m ∈ Icc 1 N, 1/m² ≤ 2 - 1/N`.
2. **Infinite `H²(T³) hookrightarrow ℓ¹(ℤ³)` Wiener Embedding & `T³` Interpolations**:
   `step30_infinite_H2_wiener_embedding`, `step30_galerkin_wiener_le_palinstrophy`,
   `step30_interpolation_enstrophy_sq_le_two_energy_palinstrophy`, `step30_poincare_palinstrophy_ge`.
3. **Exact Galerkin Enstrophy–Palinstrophy ODE & Constant-1 Stretching Estimate**:
   `step30_enstrophy_stretching_leray_drop`, `step30_galerkin_enstrophy_exact_deriv`
   (`Ω'(t) = -2ν P(t) + 2 Stretching(t)`), `step30_galerkin_enstrophy_stretching_wiener_bound`
   (`|Stretching| ≤ (∑ ‖u_p‖) √(Ω P)`), `step30_galerkin_enstrophy_deriv_explicit_upper_bound`
   (`Ω'(t) ≤ ((4/π²) √(Ω(t)) - 2ν) P(t)`).
4. **Concrete Uniform-in-`K` Small-Data Global `H¹ ∩ L²_t H²` Regularity & Millennium Contrast**:
   `step30_uniform_small_data_global_H1_regularity_and_decay`
   (`Ω(0) < (π⁴/4) ν² → ∀ t ≥ 0, Ω(t) ≤ Ω(0) ∧ Ω(t) ≤ Ω(0) exp(-4π² δ₀ t) ∧ δ₀ ∫₀ᵀ P ≤ Ω(0)`),
   and `step30_fixed_cutoff_no_blowup_vs_millennium_wall`.

`probabilistic_structural` (standard Lean classical axioms; 0 `sorryAx`, 0 custom axioms;
uniform-in-`K` large-data `H¹` control remains the open Clay Millennium frontier).
-/

@[expose] public section

noncomputable section

open scoped ENNReal ComplexConjugate InnerProductSpace Topology

open MeasureTheory Filter

namespace NavierStokesContinuum

/-- Infinity-norm lattice shell radius `max(|k₀|, |k₁|, |k₂|)`. -/
def shellRadius (k : Fin 3 → ℤ) : ℕ :=
  max (k 0).natAbs (max (k 1).natAbs (k 2).natAbs)

/-- Inverse-quartic 3D lattice weight `1 / |k|⁴` (`0` at `k = 0`). -/
def invQuartic3 (k : Fin 3 → ℤ) : ℝ :=
  if k = 0 then 0 else 1 / (normSq3R (kVec k)) ^ 2

/-- Euclidean 3-vector norm `‖v‖₂ = √(∑ r, |v_r|²)`. -/
def vecNorm3C (v : Fin 3 → ℂ) : ℝ :=
  Real.sqrt (∑ r : Fin 3, ‖v r‖ ^ 2)

/-- Total Galerkin palinstrophy `P(t) = ‖Δ u(t)‖_{L²}² = ∑_{k ∈ K} 16π⁴ |k|⁴ |u_k(t)|²`. -/
def galerkinPalinstrophy (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  ∑ k ∈ K, 16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2 * ∑ r : Fin 3, ‖u t k r‖ ^ 2

/-- Total Galerkin enstrophy stretching `(1/2) (d/dt Ω + 2ν P)`. -/
def galerkinEnstrophyStretching (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) : ℝ :=
  -∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) *
    ∑ r : Fin 3, (star (u t k r) * lerayProjMode k (galerkinAdvection K (u t) (u t) k) r).re

private lemma shellRadius_eq_zero_iff (k : Fin 3 → ℤ) : shellRadius k = 0 ↔ k = 0 := by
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

private lemma shellRadius_sq_le_normSq (k : Fin 3 → ℤ) :
    ((shellRadius k : ℝ) ^ 2) ≤ normSq3R (kVec k) := by
  have hi_le : ∀ i : Fin 3, ((k i).natAbs : ℝ) ^ 2 ≤ normSq3R (kVec k) := by
    intro i
    have hsq_eq : ((k i).natAbs : ℝ) ^ 2 = (kVec k i) ^ 2 := by
      unfold kVec
      simp
    rw [hsq_eq]
    have hsum : normSq3R (kVec k) = ∑ j : Fin 3, (kVec k j) ^ 2 := by
      unfold normSq3R dot3R
      simp only [sq]
    rw [hsum]
    exact Finset.single_le_sum (fun j _ => sq_nonneg (kVec k j)) (Finset.mem_univ i)
  unfold shellRadius
  rcases le_total (k 1).natAbs (k 2).natAbs with h12 | h12 <;>
    rcases le_total (k 0).natAbs (max (k 1).natAbs (k 2).natAbs) with h0 | h0
  · rw [max_eq_right h0, max_eq_right h12]; exact hi_le 2
  · rw [max_eq_left h0]; exact hi_le 0
  · rw [max_eq_right h0, max_eq_left h12]; exact hi_le 1
  · rw [max_eq_left h0]; exact hi_le 0

private lemma normSq_le_three_shellRadius_sq (k : Fin 3 → ℤ) :
    normSq3R (kVec k) ≤ 3 * ((shellRadius k : ℝ) ^ 2) := by
  have hi_le : ∀ i : Fin 3, (kVec k i) ^ 2 ≤ (shellRadius k : ℝ) ^ 2 := by
    intro i
    have hle_nat : (k i).natAbs ≤ shellRadius k := by
      unfold shellRadius
      fin_cases i
      · exact le_max_left _ _
      · exact le_trans (le_max_left _ _) (le_max_right _ _)
      · exact le_trans (le_max_right _ _) (le_max_right _ _)
    have hle_r : ((k i).natAbs : ℝ) ≤ (shellRadius k : ℝ) := Nat.cast_le.mpr hle_nat
    have hsq_eq : (kVec k i) ^ 2 = ((k i).natAbs : ℝ) ^ 2 := by
      unfold kVec
      simp
    rw [hsq_eq]
    exact pow_le_pow_left₀ (Nat.cast_nonneg _) hle_r 2
  unfold normSq3R dot3R
  rw [Fin.sum_univ_three]
  have h0 := hi_le 0
  have h1 := hi_le 1
  have h2 := hi_le 2
  simp only [← sq]
  linarith

private def box1 (m : ℕ) : Finset ℤ :=
  Finset.Icc (-(m : ℤ)) (m : ℤ)

private lemma mem_box1_iff (m : ℕ) (z : ℤ) : z ∈ box1 m ↔ z.natAbs ≤ m := by
  unfold box1
  rw [Finset.mem_Icc]
  omega

private lemma card_box1 (m : ℕ) : (box1 m).card = 2 * m + 1 := by
  unfold box1
  rw [Int.card_Icc]
  omega

private def triadEmb : ℤ × ℤ × ℤ ↪ Fin 3 → ℤ where
  toFun p := ![p.1, p.2.1, p.2.2]
  inj' p q h := by
    have h0 := congr_fun h 0
    have h1 := congr_fun h 1
    have h2 := congr_fun h 2
    change p.1 = q.1 at h0
    change p.2.1 = q.2.1 at h1
    change p.2.2 = q.2.2 at h2
    exact Prod.ext h0 (Prod.ext h1 h2)

private def cube3 (m : ℕ) : Finset (Fin 3 → ℤ) :=
  (box1 m ×ˢ (box1 m ×ˢ box1 m)).map triadEmb

private lemma mem_cube3_iff (m : ℕ) (k : Fin 3 → ℤ) : k ∈ cube3 m ↔ shellRadius k ≤ m := by
  unfold cube3
  rw [Finset.mem_map]
  constructor
  · rintro ⟨⟨a, b, c⟩, habc, rfl⟩
    simp only [Finset.mem_product, mem_box1_iff] at habc
    change max a.natAbs (max b.natAbs c.natAbs) ≤ m
    exact max_le habc.1 (max_le habc.2.1 habc.2.2)
  · intro hk
    refine ⟨(k 0, k 1, k 2), ?_, ?_⟩
    · simp only [Finset.mem_product, mem_box1_iff]
      unfold shellRadius at hk
      exact ⟨le_trans (le_max_left _ _) hk,
        le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hk,
        le_trans (le_trans (le_max_right _ _) (le_max_right _ _)) hk⟩
    · ext i
      fin_cases i <;> rfl

private lemma card_cube3 (m : ℕ) : (cube3 m).card = (2 * m + 1) ^ 3 := by
  unfold cube3
  rw [Finset.card_map, Finset.card_product, Finset.card_product, card_box1]
  ring

private def shell3 (m : ℕ) : Finset (Fin 3 → ℤ) :=
  cube3 m \ cube3 (m - 1)

private lemma mem_shell3_iff {m : ℕ} (hm : 1 ≤ m) (k : Fin 3 → ℤ) :
    k ∈ shell3 m ↔ shellRadius k = m := by
  unfold shell3
  rw [Finset.mem_sdiff, mem_cube3_iff, mem_cube3_iff]
  omega

private lemma card_shell3_le {m : ℕ} (hm : 1 ≤ m) : (shell3 m).card ≤ 26 * m ^ 2 := by
  have hsub : cube3 (m - 1) ⊆ cube3 m := by
    intro k hk
    rw [mem_cube3_iff] at hk ⊢
    omega
  have hsdiff : (shell3 m).card + (cube3 (m - 1)).card = (cube3 m).card :=
    Finset.card_sdiff_add_card_eq_card hsub
  rw [card_cube3, card_cube3] at hsdiff
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : m ≠ 0)
  simp only [Nat.succ_sub_succ_eq_sub, Nat.sub_zero] at hsdiff
  nlinarith

private lemma telescoping_inv_sq (N : ℕ) (hN : 1 ≤ N) :
    ∑ m ∈ Finset.Icc 1 N, (1 : ℝ) / ((m : ℝ) ^ 2) ≤ 2 - 1 / (N : ℝ) := by
  induction N, hN using Nat.le_induction with
  | base => norm_num
  | succ n hn ih =>
    have hsplit : Finset.Icc 1 (n + 1) = insert (n + 1) (Finset.Icc 1 n) := by
      ext m
      simp only [Finset.mem_Icc, Finset.mem_insert]
      omega
    have hnot : n + 1 ∉ Finset.Icc 1 n := by
      simp only [Finset.mem_Icc]
      omega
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

private lemma invQuartic3_nonneg (k : Fin 3 → ℤ) : 0 ≤ invQuartic3 k := by
  unfold invQuartic3
  split_ifs
  · exact le_rfl
  · positivity

/-- **Explicit 3D Lattice Inverse-Quartic Bound**:
for any finite set `K : Finset (Fin 3 → ℤ)`, `∑ k ∈ K, invQuartic3 k ≤ 52`. -/
theorem step30_torus3_lattice_finite_inv_quartic_le (K : Finset (Fin 3 → ℤ)) :
    ∑ k ∈ K, invQuartic3 k ≤ 52 := by
  let N := K.sup shellRadius
  by_cases hN : N = 0
  · have hzero : ∀ k ∈ K, invQuartic3 k = 0 := by
      intro k hk
      have hle : shellRadius k ≤ N := Finset.le_sup hk
      rw [hN] at hle
      have hk0 : k = 0 := (shellRadius_eq_zero_iff k).mp (Nat.eq_zero_of_le_zero hle)
      simp [invQuartic3, hk0]
    rw [Finset.sum_eq_zero hzero]
    norm_num
  · have hN_ge : 1 ≤ N := Nat.one_le_iff_ne_zero.mpr hN
    let K' := K.filter (· ≠ 0)
    have hsum_eq : ∑ k ∈ K, invQuartic3 k = ∑ k ∈ K', invQuartic3 k := by
      rw [← Finset.sum_filter_add_sum_filter_not K (· ≠ 0)]
      have h0 : ∑ k ∈ K.filter (fun x => ¬x ≠ 0), invQuartic3 k = 0 := by
        refine Finset.sum_eq_zero fun k hk => ?_
        simp only [Finset.mem_filter, not_not] at hk
        simp [invQuartic3, hk.2]
      rw [h0, add_zero]
    have hsub : K' ⊆ (Finset.Icc 1 N).biUnion shell3 := by
      intro k hk
      simp only [K', Finset.mem_filter] at hk
      rw [Finset.mem_biUnion]
      refine ⟨shellRadius k, Finset.mem_Icc.mpr ⟨?_, Finset.le_sup hk.1⟩, ?_⟩
      · by_contra hlt
        have hz : shellRadius k = 0 := by omega
        exact hk.2 ((shellRadius_eq_zero_iff k).mp hz)
      · rw [mem_shell3_iff]
        by_contra hlt
        have hz : shellRadius k = 0 := by omega
        exact hk.2 ((shellRadius_eq_zero_iff k).mp hz)
    have hbound1 : ∑ k ∈ K', invQuartic3 k ≤
        ∑ m ∈ Finset.Icc 1 N, ∑ k ∈ shell3 m, invQuartic3 k := by
      refine le_trans (Finset.sum_le_sum_of_subset_of_nonneg hsub fun _ _ _ => invQuartic3_nonneg _) ?_
      have hdisj : (Finset.Icc 1 N : Set ℕ).PairwiseDisjoint shell3 := by
        intro m₁ hm₁ m₂ hm₂ hne
        refine Finset.disjoint_left.mpr fun k hk₁ hk₂ => hne ?_
        rw [← (mem_shell3_iff (Finset.mem_Icc.mp hm₁).1 k).mp hk₁,
          (mem_shell3_iff (Finset.mem_Icc.mp hm₂).1 k).mp hk₂]
      rw [Finset.sum_biUnion hdisj]
    have hshell : ∀ m ∈ Finset.Icc 1 N,
        ∑ k ∈ shell3 m, invQuartic3 k ≤ 26 * (1 / ((m : ℝ) ^ 2)) := by
      intro m hm
      rw [Finset.mem_Icc] at hm
      have hterm : ∀ k ∈ shell3 m, invQuartic3 k ≤ 1 / ((m : ℝ) ^ 4) := by
        intro k hk
        have hrad : shellRadius k = m := (mem_shell3_iff hm.1 k).mp hk
        have hk0 : k ≠ 0 := fun hz => by
          have := (shellRadius_eq_zero_iff k).mpr hz
          omega
        simp only [invQuartic3, hk0, ↓reduceIte]
        have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (by omega)
        have hsq := shellRadius_sq_le_normSq k
        rw [hrad] at hsq
        have hpow : (m : ℝ) ^ 4 ≤ (normSq3R (kVec k)) ^ 2 := by
          have : ((m : ℝ) ^ 2) ^ 2 ≤ (normSq3R (kVec k)) ^ 2 :=
            pow_le_pow_left₀ (by positivity) hsq 2
          linarith
        exact one_div_le_one_div_of_le (by positivity) hpow
      have hsum_s := Finset.sum_le_sum hterm
      rw [Finset.sum_const, nsmul_eq_mul] at hsum_s
      have hcard : ((shell3 m).card : ℝ) ≤ 26 * (m : ℝ) ^ 2 := by
        exact_mod_cast card_shell3_le hm.1
      have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (by omega)
      calc
        ∑ k ∈ shell3 m, invQuartic3 k ≤ ((shell3 m).card : ℝ) * (1 / (m : ℝ) ^ 4) := hsum_s
        _ ≤ (26 * (m : ℝ) ^ 2) * (1 / (m : ℝ) ^ 4) :=
          mul_le_mul_of_nonneg_right hcard (by positivity)
        _ = 26 * (1 / (m : ℝ) ^ 2) := by
          field_simp [hm_pos.ne']
    have htele := telescoping_inv_sq N hN_ge
    have hN_nonneg : (0 : ℝ) ≤ 1 / (N : ℝ) := by positivity
    calc
      ∑ k ∈ K, invQuartic3 k = ∑ k ∈ K', invQuartic3 k := hsum_eq
      _ ≤ ∑ m ∈ Finset.Icc 1 N, ∑ k ∈ shell3 m, invQuartic3 k := hbound1
      _ ≤ ∑ m ∈ Finset.Icc 1 N, 26 * (1 / ((m : ℝ) ^ 2)) := Finset.sum_le_sum hshell
      _ = 26 * ∑ m ∈ Finset.Icc 1 N, (1 : ℝ) / ((m : ℝ) ^ 2) := (Finset.mul_sum _ _ _).symm
      _ ≤ 26 * (2 - 1 / (N : ℝ)) := by nlinarith
      _ ≤ 52 := by linarith

/-- **Infinite 3D Inverse-Quartic Lattice Convergence**:
`∑' k : Fin 3 → ℤ, invQuartic3 k` is summable and bounded by `52`. -/
theorem step30_torus3_lattice_inv_quartic_summable :
    Summable invQuartic3 ∧ (∑' k : Fin 3 → ℤ, invQuartic3 k) ≤ 52 := by
  have hs : Summable invQuartic3 :=
    summable_of_sum_le invQuartic3_nonneg step30_torus3_lattice_finite_inv_quartic_le
  exact ⟨hs, hs.tsum_le_of_sum_le step30_torus3_lattice_finite_inv_quartic_le⟩

/-- **Infinite-Dimensional `H²(T³) ↪ ℓ¹(ℤ³)` Wiener-Algebra Sobolev Embedding**:
every mean-zero `u ∈ H²(T³)` has absolutely summable Fourier coefficients (`∑' ‖u_hat k‖ < ∞`),
with `(∑' ‖u_hat k‖)² ≤ 52 ∑' |k|⁴ ‖u_hat k‖²`. -/
theorem step30_infinite_H2_wiener_embedding (u_hat : (Fin 3 → ℤ) → Fin 3 → ℂ)
    (h0 : u_hat 0 = 0)
    (hH2 : Summable (fun k : Fin 3 → ℤ =>
      (normSq3R (kVec k)) ^ 2 * ∑ r : Fin 3, ‖u_hat k r‖ ^ 2)) :
    Summable (fun k : Fin 3 → ℤ => vecNorm3C (u_hat k)) ∧
      (∑' k : Fin 3 → ℤ, vecNorm3C (u_hat k)) ^ 2 ≤
        52 * ∑' k : Fin 3 → ℤ, (normSq3R (kVec k)) ^ 2 * ∑ r : Fin 3, ‖u_hat k r‖ ^ 2 := by
  set H2 := ∑' k : Fin 3 → ℤ, (normSq3R (kVec k)) ^ 2 * ∑ r : Fin 3, ‖u_hat k r‖ ^ 2
  have hH2_nn : 0 ≤ H2 := tsum_nonneg fun k =>
    mul_nonneg (sq_nonneg _) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hfin : ∀ K : Finset (Fin 3 → ℤ),
      (∑ k ∈ K, vecNorm3C (u_hat k)) ^ 2 ≤ 52 * H2 := by
    intro K
    let a : (Fin 3 → ℤ) → ℝ := fun k => Real.sqrt (invQuartic3 k)
    let b : (Fin 3 → ℤ) → ℝ := fun k => normSq3R (kVec k) * vecNorm3C (u_hat k)
    have hab : ∀ k : Fin 3 → ℤ, a k * b k = vecNorm3C (u_hat k) := by
      intro k
      by_cases hk : k = 0
      · subst hk
        simp [a, b, vecNorm3C, h0]
      · have hk_pos : 0 < normSq3R (kVec k) :=
          step27_normSq3R_pos_of_ne_zero fun hz => hk (funext fun i => Int.cast_eq_zero.mp (congr_fun hz i))
        have hsq : Real.sqrt (invQuartic3 k) = 1 / normSq3R (kVec k) := by
          simp only [invQuartic3, hk, ↓reduceIte, one_div]
          rw [Real.sqrt_inv, Real.sqrt_sq hk_pos.le]
        dsimp only [a, b]
        rw [hsq, ← mul_assoc, one_div_mul_cancel hk_pos.ne', one_mul]
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq K a b
    simp_rw [hab] at hcs
    have ha2 : ∑ k ∈ K, a k ^ 2 ≤ 52 := by
      have heq : ∑ k ∈ K, a k ^ 2 = ∑ k ∈ K, invQuartic3 k :=
        Finset.sum_congr rfl fun k _ => Real.sq_sqrt (invQuartic3_nonneg k)
      rw [heq]
      exact step30_torus3_lattice_finite_inv_quartic_le K
    have hb2 : ∑ k ∈ K, b k ^ 2 ≤ H2 := by
      have heq : ∑ k ∈ K, b k ^ 2 =
          ∑ k ∈ K, (normSq3R (kVec k)) ^ 2 * ∑ r : Fin 3, ‖u_hat k r‖ ^ 2 := by
        refine Finset.sum_congr rfl fun k _ => ?_
        dsimp only [b, vecNorm3C]
        rw [mul_pow, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
      rw [heq]
      exact hH2.sum_le_tsum K (fun k _ => mul_nonneg (sq_nonneg _)
        (Finset.sum_nonneg fun _ _ => sq_nonneg _))
    have ha2_nn : 0 ≤ ∑ k ∈ K, a k ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hb2_nn : 0 ≤ ∑ k ∈ K, b k ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    exact le_trans hcs (mul_le_mul ha2 hb2 hb2_nn (by norm_num))
  have hfin_sqrt : ∀ K : Finset (Fin 3 → ℤ),
      ∑ k ∈ K, vecNorm3C (u_hat k) ≤ Real.sqrt (52 * H2) := fun K =>
    Real.le_sqrt_of_sq_le (hfin K)
  have hsumm : Summable (fun k : Fin 3 → ℤ => vecNorm3C (u_hat k)) :=
    summable_of_sum_le (fun _ => Real.sqrt_nonneg _) hfin_sqrt
  have htsum_le := hsumm.tsum_le_of_sum_le hfin_sqrt
  have htsum_nn : 0 ≤ ∑' k : Fin 3 → ℤ, vecNorm3C (u_hat k) :=
    tsum_nonneg fun _ => Real.sqrt_nonneg _
  refine ⟨hsumm, ?_⟩
  calc
    (∑' k : Fin 3 → ℤ, vecNorm3C (u_hat k)) ^ 2 ≤ (Real.sqrt (52 * H2)) ^ 2 :=
      pow_le_pow_left₀ htsum_nn htsum_le 2
    _ = 52 * H2 := Real.sq_sqrt (mul_nonneg (by norm_num) hH2_nn)

/-- **Galerkin Wiener-to-Palinstrophy Bound**:
for any mean-zero cutoff `K` (`0 ∉ K`), `∑ p ∈ K, ‖u_p(t)‖ ≤ (2 / π²) √(P(t))`. -/
theorem step30_galerkin_wiener_le_palinstrophy (K : Finset (Fin 3 → ℤ))
    (h0 : (0 : Fin 3 → ℤ) ∉ K) (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) :
    ∑ p ∈ K, vecNorm3C (u t p) ≤ (2 / Real.pi ^ 2) * Real.sqrt (galerkinPalinstrophy K u t) := by
  let a : (Fin 3 → ℤ) → ℝ := fun p => 1 / (4 * Real.pi ^ 2 * normSq3R (kVec p))
  let b : (Fin 3 → ℤ) → ℝ := fun p => 4 * Real.pi ^ 2 * normSq3R (kVec p) * vecNorm3C (u t p)
  have hab : ∀ p ∈ K, a p * b p = vecNorm3C (u t p) := by
    intro p hp
    have hp0 : p ≠ 0 := fun hz => h0 (hz ▸ hp)
    have hpos : 0 < normSq3R (kVec p) :=
      step27_normSq3R_pos_of_ne_zero fun hz => hp0 (funext fun i => Int.cast_eq_zero.mp (congr_fun hz i))
    have hpi_ne : 4 * Real.pi ^ 2 * normSq3R (kVec p) ≠ 0 := by
      exact mul_ne_zero (mul_ne_zero (by norm_num) (pow_ne_zero 2 Real.pi_ne_zero)) hpos.ne'
    dsimp only [a, b]
    rw [← mul_assoc, one_div_mul_cancel hpi_ne, one_mul]
  have heq_ab : ∑ p ∈ K, vecNorm3C (u t p) = ∑ p ∈ K, a p * b p :=
    Finset.sum_congr rfl fun p hp => (hab p hp).symm
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq K a b
  rw [← heq_ab] at hcs
  have ha2 : ∑ p ∈ K, a p ^ 2 ≤ 4 / Real.pi ^ 4 := by
    have hinv : ∑ p ∈ K, a p ^ 2 = (1 / (16 * Real.pi ^ 4)) * ∑ p ∈ K, invQuartic3 p := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun p hp => ?_
      have hp0 : p ≠ 0 := fun hz => h0 (hz ▸ hp)
      simp only [a, invQuartic3, hp0, ↓reduceIte]
      ring
    rw [hinv]
    have h52 := step30_torus3_lattice_finite_inv_quartic_le K
    have hpi4 : 0 < Real.pi ^ 4 := pow_pos Real.pi_pos 4
    calc
      (1 / (16 * Real.pi ^ 4)) * ∑ p ∈ K, invQuartic3 p
          ≤ (1 / (16 * Real.pi ^ 4)) * 52 := mul_le_mul_of_nonneg_left h52 (by positivity)
      _ ≤ 4 / Real.pi ^ 4 := by
          rw [show (1 / (16 * Real.pi ^ 4)) * 52 = 52 / (16 * Real.pi ^ 4) by ring]
          rw [div_le_div_iff₀ (by positivity) hpi4]
          nlinarith
  have hb2 : ∑ p ∈ K, b p ^ 2 = galerkinPalinstrophy K u t := by
    unfold galerkinPalinstrophy
    refine Finset.sum_congr rfl fun p _ => ?_
    dsimp only [b, vecNorm3C]
    rw [mul_pow, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
    ring
  have hP_nn : 0 ≤ galerkinPalinstrophy K u t := by
    rw [← hb2]
    exact Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hsq_le : (∑ p ∈ K, vecNorm3C (u t p)) ^ 2 ≤
      ((2 / Real.pi ^ 2) * Real.sqrt (galerkinPalinstrophy K u t)) ^ 2 := by
    rw [hb2] at hcs
    calc
      (∑ p ∈ K, vecNorm3C (u t p)) ^ 2 ≤ (∑ p ∈ K, a p ^ 2) * galerkinPalinstrophy K u t := hcs
      _ ≤ (4 / Real.pi ^ 4) * galerkinPalinstrophy K u t :=
        mul_le_mul_of_nonneg_right ha2 hP_nn
      _ = ((2 / Real.pi ^ 2) * Real.sqrt (galerkinPalinstrophy K u t)) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt hP_nn]
        ring
  have hle_sqrt := Real.le_sqrt_of_sq_le hsq_le
  rwa [Real.sqrt_sq (mul_nonneg (by positivity) (Real.sqrt_nonneg _))] at hle_sqrt

private lemma galerkinEnstrophy_eq_weighted_sum (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) (hdiv : IsDivFreeOn K (u t)) :
    galerkinEnstrophy K u t =
      ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2 := by
  unfold galerkinEnstrophy
  refine Finset.sum_congr rfl fun k hk => ?_
  have hvisc :
      4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2 =
        ∑ i : Fin 3, ∑ j : Fin 3, ‖fourierGrad3 k (u t k) i j‖ ^ 2 := by
    simp only [Complex.sq_norm, Complex.normSq_apply, fourierGrad3, Fin.sum_univ_three,
      normSq3R, dot3R, kVec, Complex.mul_re, Complex.mul_im, Complex.ofReal_re,
      Complex.ofReal_im, Complex.intCast_re, Complex.intCast_im, Complex.I_re, Complex.I_im,
      zero_mul, mul_zero, mul_one, sub_zero, zero_sub, add_zero, zero_add]
    ring
  rw [← (step28_mode_enstrophy_eq_two_strain_eq_grad k (u t k) (hdiv k hk)).1, ← hvisc]

/-- **3D Sobolev Interpolation**: `Ω(t)² ≤ 2 E(t) P(t)` for divergence-free flows. -/
theorem step30_interpolation_enstrophy_sq_le_two_energy_palinstrophy
    (K : Finset (Fin 3 → ℤ)) (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ)
    (hdiv : IsDivFreeOn K (u t)) :
    (galerkinEnstrophy K u t) ^ 2 ≤ 2 * galerkinEnergy K u t * galerkinPalinstrophy K u t := by
  let a : (Fin 3 → ℤ) → ℝ := fun k => vecNorm3C (u t k)
  let b : (Fin 3 → ℤ) → ℝ := fun k => 4 * Real.pi ^ 2 * normSq3R (kVec k) * vecNorm3C (u t k)
  have heq : galerkinEnstrophy K u t = ∑ k ∈ K, a k * b k := by
    rw [galerkinEnstrophy_eq_weighted_sum K u t hdiv]
    refine Finset.sum_congr rfl fun k _ => ?_
    dsimp only [a, b, vecNorm3C]
    have hnn := Finset.sum_nonneg fun r (_ : r ∈ (Finset.univ : Finset (Fin 3))) => sq_nonneg ‖u t k r‖
    calc
      4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2
          = 4 * Real.pi ^ 2 * normSq3R (kVec k) *
              (Real.sqrt (∑ r : Fin 3, ‖u t k r‖ ^ 2) * Real.sqrt (∑ r : Fin 3, ‖u t k r‖ ^ 2)) := by
            rw [Real.mul_self_sqrt hnn]
      _ = Real.sqrt (∑ r : Fin 3, ‖u t k r‖ ^ 2) *
            (4 * Real.pi ^ 2 * normSq3R (kVec k) * Real.sqrt (∑ r : Fin 3, ‖u t k r‖ ^ 2)) := by ring
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq K a b
  have ha2 : ∑ k ∈ K, a k ^ 2 = 2 * galerkinEnergy K u t := by
    unfold galerkinEnergy
    rw [show 2 * ((1 / 2 : ℝ) * ∑ k ∈ K, ∑ r : Fin 3, ‖u t k r‖ ^ 2) =
      ∑ k ∈ K, ∑ r : Fin 3, ‖u t k r‖ ^ 2 by ring]
    refine Finset.sum_congr rfl fun k _ => ?_
    exact Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hb2 : ∑ k ∈ K, b k ^ 2 = galerkinPalinstrophy K u t := by
    unfold galerkinPalinstrophy
    refine Finset.sum_congr rfl fun k _ => ?_
    dsimp only [b, vecNorm3C]
    rw [mul_pow, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
    ring
  rw [heq]
  rw [ha2, hb2] at hcs
  exact hcs

private lemma normSq_ge_one_of_ne_zero {k : Fin 3 → ℤ} (hk : k ≠ 0) :
    (1 : ℝ) ≤ normSq3R (kVec k) := by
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

/-- **Poincaré Inequality for Enstrophy and Palinstrophy**:
for mean-zero (`0 ∉ K`) divergence-free flows, `4π² Ω(t) ≤ P(t)`. -/
theorem step30_poincare_palinstrophy_ge (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) (hdiv : IsDivFreeOn K (u t)) :
    4 * Real.pi ^ 2 * galerkinEnstrophy K u t ≤ galerkinPalinstrophy K u t := by
  rw [galerkinEnstrophy_eq_weighted_sum K u t hdiv, Finset.mul_sum]
  unfold galerkinPalinstrophy
  refine Finset.sum_le_sum fun k hk => ?_
  have hk0 : k ≠ 0 := fun hz => h0 (hz ▸ hk)
  have hge := normSq_ge_one_of_ne_zero hk0
  have hnn_u : 0 ≤ ∑ r : Fin 3, ‖u t k r‖ ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hnn_k : 0 ≤ normSq3R (kVec k) := step27_normSq3R_nonneg (kVec k)
  have hstep : normSq3R (kVec k) ≤ (normSq3R (kVec k)) ^ 2 := by nlinarith
  have hstep2 :
      4 * Real.pi ^ 2 * (4 * Real.pi ^ 2 * normSq3R (kVec k)) ≤
        16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2 := by
    have heq_l : 4 * Real.pi ^ 2 * (4 * Real.pi ^ 2 * normSq3R (kVec k)) =
        (16 * Real.pi ^ 4) * normSq3R (kVec k) := by ring
    rw [heq_l]
    exact mul_le_mul_of_nonneg_left hstep (by positivity)
  have hstep3 := mul_le_mul_of_nonneg_right hstep2 hnn_u
  linarith

private lemma re_finset_sum_loc {ι : Type*} (s : Finset ι) (f : ι → ℂ) :
    (∑ i ∈ s, f i).re = ∑ i ∈ s, (f i).re := by
  classical
  induction s using Finset.induction with
  | empty => simp
  | insert a s ha ih => simp [ha, ih]

/-- **Leray Drop-Out in Enstrophy Stretching**:
because `u_k(t)` is divergence-free and `P(k)` is Hermitian, the Leray projector drops
out of `galerkinEnstrophyStretching` cleanly mode-by-mode. -/
theorem step30_enstrophy_stretching_leray_drop (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) (hdiv : IsDivFreeOn K (u t)) :
    galerkinEnstrophyStretching K u t =
      -∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) *
        ∑ r : Fin 3, (star (u t k r) * galerkinAdvection K (u t) (u t) k r).re := by
  unfold galerkinEnstrophyStretching
  congr 1
  refine Finset.sum_congr rfl fun k hk => ?_
  congr 1
  have h1 := step29_lerayProjMode_hermitian k (u t k) (galerkinAdvection K (u t) (u t) k)
  have h2 :
      ∑ r : Fin 3, star (lerayProjMode k (u t k) r) * galerkinAdvection K (u t) (u t) k r =
        ∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r := by
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [step29_lerayProjMode_fix_div_free k (u t k) (hdiv k hk) r]
  have h3 := congrArg Complex.re (h1.trans h2)
  rwa [re_finset_sum_loc, re_finset_sum_loc] at h3

private lemma hasDerivAt_norm_sq_complex_loc {f : ℝ → ℂ} {df : ℂ} {t : ℝ}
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

/-- **Exact 3D Galerkin Enstrophy–Palinstrophy ODE**:
`d/dt Ω(t) = -2 ν P(t) + 2 Stretching_K(t)`. -/
theorem step30_galerkin_enstrophy_exact_deriv (K : Finset (Fin 3 → ℤ)) (ν : ℝ)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u) (t : ℝ) :
    HasDerivAt (galerkinEnstrophy K u)
      (-2 * ν * galerkinPalinstrophy K u t + 2 * galerkinEnstrophyStretching K u t) t := by
  have hfun : galerkinEnstrophy K u =
      fun s => ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u s k r‖ ^ 2 := by
    funext s
    exact galerkinEnstrophy_eq_weighted_sum K u s (hsol.divFree s)
  have hmode : ∀ k ∈ K,
      HasDerivAt (fun s => 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u s k r‖ ^ 2)
        (4 * Real.pi ^ 2 * normSq3R (kVec k) *
          ∑ r : Fin 3, 2 * (star (u t k r) *
            (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * u t k r -
              lerayProjMode k (galerkinAdvection K (u t) (u t) k) r)).re) t := by
    intro k hk
    exact (HasDerivAt.fun_sum fun r _ => hasDerivAt_norm_sq_complex_loc (hsol.ode t k hk r)).const_mul _
  have hsum := HasDerivAt.fun_sum hmode
  rw [← hfun] at hsum
  have hderiv :
      ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) *
          ∑ r : Fin 3, 2 * (star (u t k r) *
            (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * u t k r -
              lerayProjMode k (galerkinAdvection K (u t) (u t) k) r)).re =
        -2 * ν * galerkinPalinstrophy K u t + 2 * galerkinEnstrophyStretching K u t := by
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
                star (u t k r) * lerayProjMode k (galerkinAdvection K (u t) (u t) k) r := by ring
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
    have hcongr :
        ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) *
            ∑ r : Fin 3, 2 * (star (u t k r) *
              (-((4 * Real.pi ^ 2 * ν * normSq3R (kVec k) : ℝ) : ℂ) * u t k r -
                lerayProjMode k (galerkinAdvection K (u t) (u t) k) r)).re =
          ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) *
            ∑ r : Fin 3, (-2 * ν * (4 * Real.pi ^ 2 * normSq3R (kVec k)) * ‖u t k r‖ ^ 2 -
              2 * (star (u t k r) * lerayProjMode k (galerkinAdvection K (u t) (u t) k) r).re) :=
      Finset.sum_congr rfl fun k hk =>
        congrArg _ (Finset.sum_congr rfl fun r _ => hterm k hk r)
    rw [hcongr]
    simp_rw [Finset.sum_sub_distrib, mul_sub, Finset.sum_sub_distrib]
    unfold galerkinPalinstrophy galerkinEnstrophyStretching
    have h1 :
        ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) *
            ∑ r : Fin 3, -2 * ν * (4 * Real.pi ^ 2 * normSq3R (kVec k)) * ‖u t k r‖ ^ 2 =
          -2 * ν * ∑ k ∈ K, 16 * Real.pi ^ 4 * (normSq3R (kVec k)) ^ 2 *
            ∑ r : Fin 3, ‖u t k r‖ ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [← Finset.mul_sum]
      ring
    have h2 :
        ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) *
            ∑ r : Fin 3, 2 * (star (u t k r) *
              lerayProjMode k (galerkinAdvection K (u t) (u t) k) r).re =
          2 * ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) *
            ∑ r : Fin 3, (star (u t k r) *
              lerayProjMode k (galerkinAdvection K (u t) (u t) k) r).re := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [← Finset.mul_sum]
      ring
    rw [h1, h2]
    ring
  rw [hderiv] at hsum
  exact hsum

/-- **Constant-1 Wiener–Cauchy–Schwarz Enstrophy Stretching Bound**:
for any divergence-free `u(t)`,
`|Stretching_K(t)| ≤ (∑ p ∈ K, ‖u_p(t)‖) · √(Ω(t)) · √(P(t))`. -/
theorem step30_galerkin_enstrophy_stretching_wiener_bound (K : Finset (Fin 3 → ℤ))
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (t : ℝ) (hdiv : IsDivFreeOn K (u t)) :
    |galerkinEnstrophyStretching K u t| ≤
      (∑ p ∈ K, vecNorm3C (u t p)) *
        Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (galerkinPalinstrophy K u t) := by
  rw [step30_enstrophy_stretching_leray_drop K u t hdiv, abs_neg]
  let A : (Fin 3 → ℤ) → ℝ := fun k => 4 * Real.pi ^ 2 * normSq3R (kVec k)
  let Φ : (Fin 3 → ℤ) → ℝ := fun k => A k * vecNorm3C (u t k)
  have hA_nn : ∀ k, 0 ≤ A k := fun k => mul_nonneg (by positivity) (step27_normSq3R_nonneg _)
  have hΦ_nn : ∀ k, 0 ≤ Φ k := fun k => mul_nonneg (hA_nn k) (Real.sqrt_nonneg _)
  have hcs_j : ∀ p q : Fin 3 → ℤ,
      ‖∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)‖ ≤
        vecNorm3C (u t p) * Real.sqrt (normSq3R (kVec q)) := by
    intro p q
    have htri : ‖∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)‖ ≤
        ∑ j : Fin 3, ‖u t p j‖ * ‖((q j : ℤ) : ℂ)‖ := by
      refine le_trans (norm_sum_le _ _) ?_
      exact Finset.sum_le_sum fun j _ => by rw [norm_mul]
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
      (fun j => ‖u t p j‖) (fun j => ‖((q j : ℤ) : ℂ)‖)
    have hq2 : ∑ j : Fin 3, ‖((q j : ℤ) : ℂ)‖ ^ 2 = normSq3R (kVec q) := by
      unfold normSq3R dot3R kVec
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Complex.norm_intCast, sq_abs, sq]
    rw [hq2] at hcs
    have hsqrt := Real.le_sqrt_of_sq_le hcs
    rw [Real.sqrt_mul (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hsqrt
    exact le_trans htri hsqrt
  have hcs_r : ∀ k q : Fin 3 → ℤ,
      ‖∑ r : Fin 3, star (u t k r) * u t q r‖ ≤ vecNorm3C (u t k) * vecNorm3C (u t q) := by
    intro k q
    have htri : ‖∑ r : Fin 3, star (u t k r) * u t q r‖ ≤
        ∑ r : Fin 3, ‖u t k r‖ * ‖u t q r‖ := by
      refine le_trans (norm_sum_le _ _) ?_
      exact Finset.sum_le_sum fun r _ => by rw [norm_mul, norm_star]
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
      (fun r => ‖u t k r‖) (fun r => ‖u t q r‖)
    have hsqrt := Real.le_sqrt_of_sq_le hcs
    rw [Real.sqrt_mul (Finset.sum_nonneg fun _ _ => sq_nonneg _)] at hsqrt
    exact le_trans htri hsqrt
  have hmode : ∀ k ∈ K,
      |A k * ∑ r : Fin 3, (star (u t k r) * galerkinAdvection K (u t) (u t) k r).re| ≤
        ∑ p ∈ K, ∑ q ∈ K, if p + q = k then
          vecNorm3C (u t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (u t q)) * Φ k
        else 0 := by
    intro k _
    rw [abs_mul, abs_of_nonneg (hA_nn k), ← re_finset_sum_loc]
    refine le_trans (mul_le_mul_of_nonneg_left (Complex.abs_re_le_norm _) (hA_nn k)) ?_
    have hexpand :
        ∑ r : Fin 3, star (u t k r) * galerkinAdvection K (u t) (u t) k r =
          ((2 * Real.pi : ℝ) : ℂ) * Complex.I * ∑ p ∈ K, ∑ q ∈ K,
            if p + q = k then
              (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, star (u t k r) * u t q r)
            else 0 := by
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
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun q _ => ?_
      split_ifs
      · simp_rw [← Finset.mul_sum]
      · simp
    rw [hexpand, norm_mul, norm_mul, Complex.norm_real, Complex.norm_I, mul_one,
      Real.norm_of_nonneg (mul_nonneg zero_le_two Real.pi_pos.le)]
    have hnorm_sum :
        ‖∑ p ∈ K, ∑ q ∈ K,
            if p + q = k then
              (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, star (u t k r) * u t q r)
            else 0‖ ≤
          ∑ p ∈ K, ∑ q ∈ K,
            if p + q = k then
              (vecNorm3C (u t p) * Real.sqrt (normSq3R (kVec q))) * (vecNorm3C (u t k) * vecNorm3C (u t q))
            else 0 := by
      refine le_trans (norm_sum_le _ _) (Finset.sum_le_sum fun p _ => ?_)
      refine le_trans (norm_sum_le _ _) (Finset.sum_le_sum fun q _ => ?_)
      split_ifs
      · rw [norm_mul]
        exact mul_le_mul (hcs_j p q) (hcs_r k q) (norm_nonneg _) (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
      · simp
    calc
      A k * (2 * Real.pi *
          ‖∑ p ∈ K, ∑ q ∈ K, if p + q = k then
              (∑ j : Fin 3, u t p j * ((q j : ℤ) : ℂ)) * (∑ r : Fin 3, star (u t k r) * u t q r)
            else 0‖)
          ≤ A k * (2 * Real.pi * ∑ p ∈ K, ∑ q ∈ K, if p + q = k then
              (vecNorm3C (u t p) * Real.sqrt (normSq3R (kVec q))) * (vecNorm3C (u t k) * vecNorm3C (u t q))
            else 0) :=
            mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hnorm_sum (by positivity)) (hA_nn k)
      _ = ∑ p ∈ K, ∑ q ∈ K, if p + q = k then
            vecNorm3C (u t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (u t q)) * Φ k
          else 0 := by
          rw [Finset.mul_sum, Finset.mul_sum]
          refine Finset.sum_congr rfl fun p _ => ?_
          rw [Finset.mul_sum, Finset.mul_sum]
          refine Finset.sum_congr rfl fun q _ => ?_
          split_ifs
          · dsimp only [Φ]
            ring
          · simp
  have htriple := le_trans (Finset.abs_sum_le_sum_abs _ K) (Finset.sum_le_sum hmode)
  have hswap :
      ∑ k ∈ K, ∑ p ∈ K, ∑ q ∈ K,
          (if p + q = k then
            vecNorm3C (u t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (u t q)) * Φ k
          else 0) =
        ∑ p ∈ K, vecNorm3C (u t p) * ∑ q ∈ K,
          (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (u t q)) *
            (if p + q ∈ K then Φ (p + q) else 0) := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [Finset.sum_comm]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun q _ => ?_
    have hite :
        ∑ k ∈ K, (if p + q = k then
            vecNorm3C (u t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (u t q)) * Φ k
          else 0) =
          if p + q ∈ K then
            vecNorm3C (u t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (u t q)) * Φ (p + q)
          else 0 := by
      have heq_ite : ∀ k ∈ K,
          (if p + q = k then
              vecNorm3C (u t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (u t q)) * Φ k
            else 0) =
            if k = p + q then
              vecNorm3C (u t p) * (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (u t q)) * Φ k
            else 0 := by
        intro k _
        by_cases h1 : p + q = k
        · simp [h1]
        · simp [h1, Ne.symm h1]
      rw [Finset.sum_congr rfl heq_ite, Finset.sum_ite_eq']
    rw [hite]
    split_ifs <;> ring
  have hq_cs : ∀ p : Fin 3 → ℤ,
      ∑ q ∈ K, (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (u t q)) *
          (if p + q ∈ K then Φ (p + q) else 0) ≤
        Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (galerkinPalinstrophy K u t) := by
    intro p
    let c : (Fin 3 → ℤ) → ℝ := fun q => 2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (u t q)
    let d : (Fin 3 → ℤ) → ℝ := fun q => if p + q ∈ K then Φ (p + q) else 0
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq K c d
    have hc2 : ∑ q ∈ K, c q ^ 2 = galerkinEnstrophy K u t := by
      rw [galerkinEnstrophy_eq_weighted_sum K u t hdiv]
      refine Finset.sum_congr rfl fun q _ => ?_
      dsimp only [c, vecNorm3C]
      rw [mul_pow, mul_pow, Real.sq_sqrt (step27_normSq3R_nonneg _),
        Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
      ring
    have hd2 : ∑ q ∈ K, d q ^ 2 ≤ galerkinPalinstrophy K u t := by
      let K_hit := K.filter fun q => p + q ∈ K
      have h1 : ∑ q ∈ K, d q ^ 2 = ∑ q ∈ K_hit, Φ (p + q) ^ 2 := by
        rw [← Finset.sum_filter_add_sum_filter_not K (fun q => p + q ∈ K)]
        have hpos_f : ∑ q ∈ K_hit, d q ^ 2 = ∑ q ∈ K_hit, Φ (p + q) ^ 2 := by
          refine Finset.sum_congr rfl fun q hq => ?_
          simp only [K_hit, Finset.mem_filter] at hq
          simp [d, hq.2]
        have hzero_f : ∑ q ∈ K.filter (fun q => ¬p + q ∈ K), d q ^ 2 = 0 := by
          refine Finset.sum_eq_zero fun q hq => ?_
          simp only [Finset.mem_filter] at hq
          simp [d, hq.2]
        rw [hpos_f, hzero_f, add_zero]
      have h2 : ∑ q ∈ K_hit, Φ (p + q) ^ 2 =
          ∑ m ∈ K_hit.image (fun q => p + q), Φ m ^ 2 := by
        symm
        refine Finset.sum_image fun x _ y _ hxy => add_left_cancel hxy
      have hsub_img : K_hit.image (fun q => p + q) ⊆ K := by
        intro m hm
        rw [Finset.mem_image] at hm
        rcases hm with ⟨q, hq, rfl⟩
        exact (Finset.mem_filter.mp hq).2
      have hpal : ∑ m ∈ K, Φ m ^ 2 = galerkinPalinstrophy K u t := by
        unfold galerkinPalinstrophy
        refine Finset.sum_congr rfl fun m _ => ?_
        dsimp only [Φ, A, vecNorm3C]
        rw [mul_pow, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
        ring
      rw [h1, h2, ← hpal]
      exact Finset.sum_le_sum_of_subset_of_nonneg hsub_img fun _ _ _ => sq_nonneg _
    rw [hc2] at hcs
    have hΩ_nn : 0 ≤ galerkinEnstrophy K u t := by
      unfold galerkinEnstrophy
      exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hP_nn : 0 ≤ galerkinPalinstrophy K u t := by
      unfold galerkinPalinstrophy
      exact Finset.sum_nonneg fun _ _ => mul_nonneg (by positivity)
        (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    have hle : (∑ q ∈ K, c q * d q) ^ 2 ≤
        (Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (galerkinPalinstrophy K u t)) ^ 2 := by
      calc
        (∑ q ∈ K, c q * d q) ^ 2 ≤ galerkinEnstrophy K u t * ∑ q ∈ K, d q ^ 2 := hcs
        _ ≤ galerkinEnstrophy K u t * galerkinPalinstrophy K u t :=
          mul_le_mul_of_nonneg_left hd2 hΩ_nn
        _ = (Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (galerkinPalinstrophy K u t)) ^ 2 := by
          rw [mul_pow, Real.sq_sqrt hΩ_nn, Real.sq_sqrt hP_nn]
    have hrt := Real.le_sqrt_of_sq_le hle
    rwa [Real.sqrt_sq (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))] at hrt
  have hfinal :
      ∑ p ∈ K, vecNorm3C (u t p) * ∑ q ∈ K,
          (2 * Real.pi * Real.sqrt (normSq3R (kVec q)) * vecNorm3C (u t q)) *
            (if p + q ∈ K then Φ (p + q) else 0) ≤
        (∑ p ∈ K, vecNorm3C (u t p)) *
          (Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (galerkinPalinstrophy K u t)) := by
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun p _ =>
      mul_le_mul_of_nonneg_left (hq_cs p) (Real.sqrt_nonneg _)
  rw [hswap] at htriple
  exact le_trans htriple (by simpa only [mul_assoc] using hfinal)

/-- **Explicit Enstrophy-Derivative Upper Bound**:
for any mean-zero (`0 ∉ K`) `IsGalerkinNSSolution`,
`-2ν P(t) + 2 Stretching(t) ≤ ((4/π²) √(Ω(t)) - 2ν) P(t)`. -/
theorem step30_galerkin_enstrophy_deriv_explicit_upper_bound (K : Finset (Fin 3 → ℤ))
    (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hsol : IsGalerkinNSSolution K ν u) (t : ℝ) :
    -2 * ν * galerkinPalinstrophy K u t + 2 * galerkinEnstrophyStretching K u t ≤
      ((4 / Real.pi ^ 2) * Real.sqrt (galerkinEnstrophy K u t) - 2 * ν) *
        galerkinPalinstrophy K u t := by
  have hS := step30_galerkin_enstrophy_stretching_wiener_bound K u t (hsol.divFree t)
  have hW := step30_galerkin_wiener_le_palinstrophy K h0 u t
  have hΩ_nn : 0 ≤ Real.sqrt (galerkinEnstrophy K u t) := Real.sqrt_nonneg _
  have hP_nn : 0 ≤ galerkinPalinstrophy K u t := by
    unfold galerkinPalinstrophy
    exact Finset.sum_nonneg fun _ _ => mul_nonneg (by positivity)
      (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hS_le : galerkinEnstrophyStretching K u t ≤
      ((2 / Real.pi ^ 2) * Real.sqrt (galerkinEnstrophy K u t)) * galerkinPalinstrophy K u t := by
    calc
      galerkinEnstrophyStretching K u t ≤ |galerkinEnstrophyStretching K u t| := le_abs_self _
      _ ≤ (∑ p ∈ K, vecNorm3C (u t p)) *
            Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (galerkinPalinstrophy K u t) := hS
      _ ≤ ((2 / Real.pi ^ 2) * Real.sqrt (galerkinPalinstrophy K u t)) *
            Real.sqrt (galerkinEnstrophy K u t) * Real.sqrt (galerkinPalinstrophy K u t) := by
          refine mul_le_mul_of_nonneg_right ?_ (Real.sqrt_nonneg _)
          exact mul_le_mul_of_nonneg_right hW hΩ_nn
      _ = ((2 / Real.pi ^ 2) * Real.sqrt (galerkinEnstrophy K u t)) *
            (Real.sqrt (galerkinPalinstrophy K u t) * Real.sqrt (galerkinPalinstrophy K u t)) := by ring
      _ = ((2 / Real.pi ^ 2) * Real.sqrt (galerkinEnstrophy K u t)) *
            galerkinPalinstrophy K u t := by rw [Real.mul_self_sqrt hP_nn]
  calc
    -2 * ν * galerkinPalinstrophy K u t + 2 * galerkinEnstrophyStretching K u t
        ≤ -2 * ν * galerkinPalinstrophy K u t +
            2 * (((2 / Real.pi ^ 2) * Real.sqrt (galerkinEnstrophy K u t)) *
              galerkinPalinstrophy K u t) := by linarith
    _ = ((4 / Real.pi ^ 2) * Real.sqrt (galerkinEnstrophy K u t) - 2 * ν) *
          galerkinPalinstrophy K u t := by ring

/-- **Concrete Uniform-in-`K` Small-Data Global `H¹ ∩ L²_t H²` Regularity on `T³`**:
for ANY mean-zero Galerkin 3D Navier–Stokes solution (`0 ∉ K`, `ν > 0`) satisfying the explicit
dimensionless threshold `Ω(0) < (π⁴ / 4) ν²`:
1. `δ₀ := 2ν - (4/π²) √(Ω(0)) > 0` (independent of cutoff `K`),
2. `Ω(t) ≤ Ω(0)` for all `t ≥ 0`,
3. `Ω(t) ≤ Ω(0) exp(-4π² δ₀ t)` for all `t ≥ 0`, and
4. `δ₀ ∫₀ᵀ P(t) dt ≤ Ω(0)` for all `T ≥ 0`. -/
theorem step30_uniform_small_data_global_H1_regularity_and_decay
    (K : Finset (Fin 3 → ℤ)) (h0 : (0 : Fin 3 → ℤ) ∉ K) (ν : ℝ) (hν : 0 < ν)
    (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ) (hsol : IsGalerkinNSSolution K ν u)
    (hsmall : galerkinEnstrophy K u 0 < (Real.pi ^ 4 / 4) * ν ^ 2) :
    let Ω := galerkinEnstrophy K u
    let P := galerkinPalinstrophy K u
    let δ₀ := 2 * ν - (4 / Real.pi ^ 2) * Real.sqrt (Ω 0)
    0 < δ₀ ∧
      (∀ t ≥ 0, Ω t ≤ Ω 0) ∧
      (∀ t ≥ 0, Ω t ≤ Ω 0 * Real.exp (-4 * Real.pi ^ 2 * δ₀ * t)) ∧
      (∀ T ≥ 0, δ₀ * ∫ t in (0 : ℝ)..T, P t ≤ Ω 0) := by
  dsimp only
  set Ω := galerkinEnstrophy K u
  set P := galerkinPalinstrophy K u
  set δ₀ := 2 * ν - (4 / Real.pi ^ 2) * Real.sqrt (Ω 0)
  have hΩ_nn : ∀ t : ℝ, 0 ≤ Ω t := fun t => by
    unfold Ω galerkinEnstrophy
    exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hP_nn : ∀ t : ℝ, 0 ≤ P t := fun t => by
    unfold P galerkinPalinstrophy
    exact Finset.sum_nonneg fun _ _ => mul_nonneg (by positivity)
      (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hδ₀_pos : 0 < δ₀ := by
    have hlt_sq : Real.sqrt (Ω 0) < (Real.pi ^ 2 / 2) * ν := by
      have hsq : Ω 0 < ((Real.pi ^ 2 / 2) * ν) ^ 2 := by
        calc
          Ω 0 < (Real.pi ^ 4 / 4) * ν ^ 2 := hsmall
          _ = ((Real.pi ^ 2 / 2) * ν) ^ 2 := by ring
      have hr := Real.sqrt_lt_sqrt (hΩ_nn 0) hsq
      rwa [Real.sqrt_sq (by positivity)] at hr
    have h4 : (4 / Real.pi ^ 2) * Real.sqrt (Ω 0) < 2 * ν := by
      calc
        (4 / Real.pi ^ 2) * Real.sqrt (Ω 0) < (4 / Real.pi ^ 2) * ((Real.pi ^ 2 / 2) * ν) :=
          mul_lt_mul_of_pos_left hlt_sq (by positivity)
        _ = 2 * ν := by
          field_simp [pow_ne_zero 2 Real.pi_ne_zero]
          ring
    dsimp only [δ₀]
    linarith
  have hderiv : ∀ t : ℝ,
      HasDerivAt Ω (-2 * ν * P t + 2 * galerkinEnstrophyStretching K u t) t :=
    fun t => step30_galerkin_enstrophy_exact_deriv K ν u hsol t
  have htrap : ∀ t ≥ 0, Ω t ≤ Ω 0 := by
    by_contra hnot
    push Not at hnot
    rcases hnot with ⟨t₁, ht₁_ge, hgt⟩
    let S : Set ℝ := Set.Icc 0 t₁ ∩ Ω ⁻¹' Set.Iic (Ω 0)
    have hS_ne : S.Nonempty := ⟨0, ⟨⟨le_rfl, ht₁_ge⟩, le_rfl⟩⟩
    have hS_bdd : BddAbove S := ⟨t₁, fun _ hx => hx.1.2⟩
    have hΩ_cont : ContinuousOn Ω (Set.Icc 0 t₁) := fun t _ =>
      (hderiv t).continuousAt.continuousWithinAt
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
    let g : ℝ → ℝ := fun t => (4 / Real.pi ^ 2) * Real.sqrt (Ω t)
    have hg_strict₀ : g t₀ < 2 * ν := by
      have hsq_le : Real.sqrt (Ω t₀) ≤ Real.sqrt (Ω 0) := Real.sqrt_le_sqrt hΩt₀_le
      have hg_le : g t₀ ≤ (4 / Real.pi ^ 2) * Real.sqrt (Ω 0) :=
        mul_le_mul_of_nonneg_left hsq_le (by positivity)
      dsimp only [δ₀] at hδ₀_pos
      linarith
    have hcont_t₀ : ContinuousAt g t₀ :=
      continuousAt_const.mul ((Real.continuous_sqrt.continuousAt).comp (hderiv t₀).continuousAt)
    rw [Metric.continuousAt_iff] at hcont_t₀
    rcases hcont_t₀ ((2 * ν - g t₀) / 2) (by linarith) with ⟨δ, hδ_pos, hδ⟩
    let t₂ := min t₁ (t₀ + δ / 2)
    have ht₀_lt_t₂ : t₀ < t₂ := lt_min ht₀_lt (by linarith)
    have ht₂_le_t₁ : t₂ ≤ t₁ := min_le_left _ _
    have hΩt₂_gt : Ω t₀ < Ω t₂ :=
      lt_of_le_of_lt hΩt₀_le (hgt_after t₂ ⟨ht₀_lt_t₂, ht₂_le_t₁⟩)
    have hmvt := exists_hasDerivAt_eq_slope Ω
      (fun t => -2 * ν * P t + 2 * galerkinEnstrophyStretching K u t) ht₀_lt_t₂
      (fun t _ => (hderiv t).continuousAt.continuousWithinAt)
      (fun t _ => hderiv t)
    rcases hmvt with ⟨c, hc_mem, hc_slope⟩
    have hc_dist : dist c t₀ < δ := by
      rw [Real.dist_eq, abs_of_pos (sub_pos.mpr hc_mem.1)]
      have hc_lt : c < t₀ + δ / 2 := lt_of_lt_of_le hc_mem.2 (min_le_right _ _)
      linarith
    have hc_bd : dist (g c) (g t₀) < (2 * ν - g t₀) / 2 := hδ hc_dist
    rw [Real.dist_eq] at hc_bd
    have hgc_lt : g c < 2 * ν := by linarith [(abs_lt.mp hc_bd).2]
    have hΩ'c_nonpos : -2 * ν * P c + 2 * galerkinEnstrophyStretching K u c ≤ 0 := by
      have hub := step30_galerkin_enstrophy_deriv_explicit_upper_bound K h0 ν u hsol c
      have hneg : g c - 2 * ν ≤ 0 := sub_nonpos.mpr hgc_lt.le
      exact le_trans hub (mul_nonpos_of_nonpos_of_nonneg hneg (hP_nn c))
    have hslope_pos : 0 < (Ω t₂ - Ω t₀) / (t₂ - t₀) :=
      div_pos (sub_pos.mpr hΩt₂_gt) (sub_pos.mpr ht₀_lt_t₂)
    linarith
  have hode_diss : ∀ s ≥ 0,
      -2 * ν * P s + 2 * galerkinEnstrophyStretching K u s ≤ -δ₀ * P s := by
    intro s hs
    have hub := step30_galerkin_enstrophy_deriv_explicit_upper_bound K h0 ν u hsol s
    have hsqrt_le : Real.sqrt (Ω s) ≤ Real.sqrt (Ω 0) := Real.sqrt_le_sqrt (htrap s hs)
    have hcoef : (4 / Real.pi ^ 2) * Real.sqrt (Ω s) - 2 * ν ≤ -δ₀ := by
      have hm := mul_le_mul_of_nonneg_left hsqrt_le (by positivity : 0 ≤ (4 / Real.pi ^ 2))
      dsimp only [δ₀]
      linarith
    exact le_trans hub (mul_le_mul_of_nonneg_right hcoef (hP_nn s))
  refine ⟨hδ₀_pos, htrap, ?_, ?_⟩
  · intro t ht
    refine step29_gronwall_antideriv ht Ω
      (fun s => -2 * ν * P s + 2 * galerkinEnstrophyStretching K u s)
      (fun s => -4 * Real.pi ^ 2 * δ₀ * s)
      (fun _ => -4 * Real.pi ^ 2 * δ₀)
      (fun s _ => hderiv s)
      (fun s _ => by
        have hid := (hasDerivAt_id s).const_mul (-4 * Real.pi ^ 2 * δ₀)
        simpa using hid)
      (by simp)
      (fun s hs => ?_)
    have hpoinc := step30_poincare_palinstrophy_ge K h0 u s (hsol.divFree s)
    have h1 := hode_diss s hs.1
    have h2 : -δ₀ * P s ≤ -4 * Real.pi ^ 2 * δ₀ * Ω s := by
      have hm := mul_le_mul_of_nonneg_left hpoinc hδ₀_pos.le
      linarith
    exact le_trans h1 h2
  · intro T hT
    have hu_cont : ∀ k ∈ K, ∀ r : Fin 3, Continuous (fun t => u t k r) := fun k hk r =>
      continuous_iff_continuousAt.mpr fun t => (hsol.ode t k hk r).continuousAt
    have hP_cont : Continuous P := by
      unfold P galerkinPalinstrophy
      exact continuous_finsetSum K fun k hk =>
        continuous_const.mul (continuous_finsetSum Finset.univ fun r _ =>
          (hu_cont k hk r).norm.pow 2)
    have hS_cont : Continuous (fun t => galerkinEnstrophyStretching K u t) := by
      unfold galerkinEnstrophyStretching
      refine (continuous_finsetSum K fun k hk => continuous_const.mul
        (continuous_finsetSum Finset.univ fun r _ => ?_)).neg
      refine Complex.continuous_re.comp ((hu_cont k hk r).star.mul ?_)
      have hadv_cont : ∀ j : Fin 3, Continuous (fun t => galerkinAdvection K (u t) (u t) k j) := by
        intro j
        unfold galerkinAdvection
        refine continuous_const.mul (continuous_finsetSum K fun p hp =>
          continuous_finsetSum K fun q hq => ?_)
        by_cases hpq : p + q = k
        · simp only [hpq, ↓reduceIte]
          exact (continuous_finsetSum Finset.univ fun i _ =>
            (hu_cont p hp i).mul continuous_const).mul (hu_cont q hq j)
        · simp only [hpq, ↓reduceIte]
          exact continuous_const
      by_cases hk0 : k = 0
      · subst hk0
        simpa [lerayProjMode] using hadv_cont r
      · simp only [lerayProjMode, hk0, ↓reduceIte]
        exact continuous_finsetSum Finset.univ fun j _ => continuous_const.mul (hadv_cont j)
    have hRHS_cont : Continuous (fun t => -2 * ν * P t + 2 * galerkinEnstrophyStretching K u t) :=
      (continuous_const.mul hP_cont).add (continuous_const.mul hS_cont)
    have hP_scaled_int : IntervalIntegrable (fun s => -δ₀ * P s) volume 0 T :=
      (continuous_const.mul hP_cont : Continuous (fun s => -δ₀ * P s)).intervalIntegrable 0 T
    have hmono := intervalIntegral.integral_mono_on (μ := volume) hT
      (hRHS_cont.intervalIntegrable 0 T) hP_scaled_int
      (fun s hs => hode_diss s hs.1)
    have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun t _ => hderiv t) (hRHS_cont.intervalIntegrable 0 T)
    rw [intervalIntegral.integral_const_mul] at hmono
    have hΩT_nn := hΩ_nn T
    linarith

/-- **Fixed-Cutoff vs. Millennium Wall**:
at any finite Fourier cutoff `K`, total enstrophy stays bounded forever in terms of initial
kinetic energy (`Ω(t) ≤ 24 π² (K.sup shellRadius)² E(0)`), illustrating why large-data
uniform-in-`K` `H¹` control—not fixed-cutoff blow-up—is the Millennium frontier. -/
theorem step30_fixed_cutoff_no_blowup_vs_millennium_wall
    (K : Finset (Fin 3 → ℤ)) (ν t : ℝ) (u : ℝ → (Fin 3 → ℤ) → Fin 3 → ℂ)
    (hsol : IsGalerkinNSSolution K ν u) (hν : 0 ≤ ν) (ht : 0 ≤ t) :
    galerkinEnstrophy K u t ≤
      24 * Real.pi ^ 2 * ((K.sup shellRadius : ℕ) : ℝ) ^ 2 * galerkinEnergy K u 0 := by
  rw [galerkinEnstrophy_eq_weighted_sum K u t (hsol.divFree t)]
  let R := K.sup shellRadius
  have h1 :
      ∑ k ∈ K, 4 * Real.pi ^ 2 * normSq3R (kVec k) * ∑ r : Fin 3, ‖u t k r‖ ^ 2 ≤
        24 * Real.pi ^ 2 * (R : ℝ) ^ 2 * galerkinEnergy K u t := by
    have heq_E :
        24 * Real.pi ^ 2 * (R : ℝ) ^ 2 * galerkinEnergy K u t =
          ∑ k ∈ K, 12 * Real.pi ^ 2 * (R : ℝ) ^ 2 * ∑ r : Fin 3, ‖u t k r‖ ^ 2 := by
      unfold galerkinEnergy
      rw [← Finset.mul_sum]
      ring
    rw [heq_E]
    refine Finset.sum_le_sum fun k hk => ?_
    have hk_le : normSq3R (kVec k) ≤ 3 * (R : ℝ) ^ 2 := by
      have h3 := normSq_le_three_shellRadius_sq k
      have hsup : (shellRadius k : ℝ) ≤ (R : ℝ) := Nat.cast_le.mpr (Finset.le_sup hk)
      have hsq : (shellRadius k : ℝ) ^ 2 ≤ (R : ℝ) ^ 2 :=
        pow_le_pow_left₀ (Nat.cast_nonneg _) hsup 2
      linarith
    have hnn_u : 0 ≤ ∑ r : Fin 3, ‖u t k r‖ ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hmul : 4 * Real.pi ^ 2 * normSq3R (kVec k) ≤ 12 * Real.pi ^ 2 * (R : ℝ) ^ 2 := by
      have hm := mul_le_mul_of_nonneg_left hk_le (by positivity : 0 ≤ 4 * Real.pi ^ 2)
      linarith
    exact mul_le_mul_of_nonneg_right hmul hnn_u
  have hE := (step29_leray_hopf_energy_equality_and_bound K ν t u hsol hν ht).2.1
  have h2 := mul_le_mul_of_nonneg_left hE (by positivity : 0 ≤ 24 * Real.pi ^ 2 * (R : ℝ) ^ 2)
  exact le_trans h1 h2

end NavierStokesContinuum
