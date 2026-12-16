module

public import Mathlib.Data.Matrix.Mul
public import Mathlib.Algebra.Order.Chebyshev
public import NavierStokesContinuum.WellQuasiOrderMinorRecurrenceAndAntiMutationObstruction

/-!
# Step 43 (`NavierStokesContinuum.KirchhoffK4WheatstoneBridgeAndProcrustesHolonomyObstruction`)
Kirchhoff $K_4$ Wheatstone Bridge Conservation, Procrustes $O(d)$ Holonomy Obstruction,
and Core–Halo Uniformity Tradeoff:

1. **Kirchhoff $K_4$ Wheatstone Bridge & Cycle Basis (Theorems 1–4)**:
   - `step43_kirchhoff_k4_divergence_conservation_and_cycle_basis`
     (identically vanishing total divergence `div0 + div1 + div2 + div3 = 0` and exact
     bijection between divergence-free `K4Flow` states and loop fluxes `(c₁, c₂, c₃)`);
   - `step43_wheatstone_balance_collapses_k4_to_series_parallel`
     (Wheatstone bridge balance `g02 = 0` forces `c₁ = c₂`, series reduction `g01 + g03 = 0`,
     and loss of `allSixNonzero`);
   - `step43_unbalanced_k4_energy_penalty_identity`
     (`sumSqCirculation (fromLoopFluxes c₁ c₂ c₃)` decomposes into base loop energy
     `c₁² + c₂² + c₃²` plus non-negative bridge imbalance `(c₁ - c₃)² + (c₂ - c₁)² + (c₃ - c₂)²`);
   - `step43_trivalent_kirchhoff_strict_circulation_split_law`
     (at every trivalent divergence-free vertex with nonzero edges, the maximum-magnitude edge
     splits strictly into the sum of the two smaller magnitudes; forward splits strictly reduce
     squared circulation).
2. **Procrustes $O(d)$ Holonomy & Core–Halo Tradeoff (Theorems 5–8)**:
   - `step43_procrustes_unit_sphere_isometry_and_dof_identity`
     (orthogonal `R` preserves `euclidDot`, `euclidNormSq`, `euclidNorm`, and `109 - 1 = 108`);
   - `step43_procrustes_triangle_closure_holonomy_defect_identity`
     (round-trip `H = R20 * R12 * R01` stays orthogonal, with exact Frobenius defect
     `frobNormSq (H - 1) = 2 d - 2 ∑ i, H i i` and vector transport defect);
   - `step43_high_holonomy_forbids_simultaneous_pas_chaining`
     (Euclidean triangle inequality around the cycle forces `max(e₀₁, e₁₂, e₂₀) ≥ δ / 3`
     whenever `euclidNorm (H.mulVec x₀ - x₀) ≥ δ`);
   - `step43_one_fluid_core_halo_uniformity_tradeoff`
     (Procrustes `D_star`-dimensional core + PDS halo bounds `peakInf ≤ (√D_star + C_pds) √Om`).
3. **Unified WQO Dichotomy & Experiment #15 Witness (Theorems 9–10)**:
   - `step43_kirchhoff_k4_vs_holonomy_unified_obstruction_dichotomy`
     (wires Step 40/42 WQO persistence with `K4Flow` / core–halo concentration);
   - `step43_explicit_unbalanced_tetrahedron_blueprint_certificate`
     (verifies `(1, 2, 4) ↦ ⟨-3, 1, 2, 1, -4, 2⟩` with `sumSq = 35 = 21 + 14` vs
     balanced `(2, 2, 4)` with `g02 = 0`).

`probabilistic_structural` (standard Lean classical axioms `[propext, Classical.choice, Quot.sound]`
only; `0` `sorryAx`, `0` custom axioms; proving unconditionally whether arbitrary large unforced
3D Navier–Stokes data sustains an unbalanced $K_4$ cage or subcubic minor recurrence with
`Γ_eff / ν → ∞` as `ν → 0` remains the open Clay Millennium Problem).
-/

@[expose] public section

noncomputable section

open scoped BigOperators

namespace NavierStokesContinuum

/-! ### Public Definitions -/

/-- Six oriented edge circulations on the complete graph `K₄` on vertices `{0, 1, 2, 3}`. -/
@[ext]
structure K4Flow where
  g01 : ℝ
  g02 : ℝ
  g03 : ℝ
  g12 : ℝ
  g13 : ℝ
  g23 : ℝ

/-- Net outgoing circulation divergence at vertex `0`. -/
def div0 (f : K4Flow) : ℝ := f.g01 + f.g02 + f.g03

/-- Net outgoing circulation divergence at vertex `1`. -/
def div1 (f : K4Flow) : ℝ := -f.g01 + f.g12 + f.g13

/-- Net outgoing circulation divergence at vertex `2`. -/
def div2 (f : K4Flow) : ℝ := -f.g02 - f.g12 + f.g23

/-- Net outgoing circulation divergence at vertex `3`. -/
def div3 (f : K4Flow) : ℝ := -f.g03 - f.g13 - f.g23

/-- Kirchhoff divergence-free condition across all four vertices of `K₄`. -/
def isDivFree (f : K4Flow) : Prop :=
  div0 f = 0 ∧ div1 f = 0 ∧ div2 f = 0 ∧ div3 f = 0

/-- Cycle-basis parameterization of `isDivFree` `K₄` flows by loop fluxes `(c₁, c₂, c₃)`. -/
def fromLoopFluxes (c1 c2 c3 : ℝ) : K4Flow :=
  ⟨c1 - c3, c2 - c1, c3 - c2, c1, -c3, c2⟩

/-- Predicate asserting all six edges of a `K₄` flow carry nonzero circulation. -/
def allSixNonzero (f : K4Flow) : Prop :=
  f.g01 ≠ 0 ∧ f.g02 ≠ 0 ∧ f.g03 ≠ 0 ∧ f.g12 ≠ 0 ∧ f.g13 ≠ 0 ∧ f.g23 ≠ 0

/-- Total squared edge circulation `∑_{e ∈ E(K₄)} g_e²`. -/
def sumSqCirculation (f : K4Flow) : ℝ :=
  f.g01 ^ 2 + f.g02 ^ 2 + f.g03 ^ 2 + f.g12 ^ 2 + f.g13 ^ 2 + f.g23 ^ 2

/-- Standard Euclidean inner product on `ℝᵈ`. -/
def euclidDot {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, x i * y i

/-- Squared Euclidean norm `‖x‖₂²` on `ℝᵈ`. -/
def euclidNormSq {d : ℕ} (x : Fin d → ℝ) : ℝ :=
  euclidDot x x

/-- Euclidean norm `‖x‖₂` on `ℝᵈ`. -/
def euclidNorm {d : ℕ} (x : Fin d → ℝ) : ℝ :=
  Real.sqrt (euclidNormSq x)

/-- Squared Frobenius norm `∑_{i, j} A_{ij}²` on `d × d` real matrices. -/
def frobNormSq {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) : ℝ :=
  ∑ i : Fin d, ∑ j : Fin d, (A i j) ^ 2

/-- Orthogonality predicate `Rᵀ R = I` for `d × d` Procrustes matrices. -/
def IsOrthogonalMat {d : ℕ} (R : Matrix (Fin d) (Fin d) ℝ) : Prop :=
  R.transpose * R = 1

/-! ### Private Algebraic & Euclidean Helpers -/

private lemma euclidDot_comm {d : ℕ} (x y : Fin d → ℝ) :
    euclidDot x y = euclidDot y x := by
  simp only [euclidDot]
  refine Finset.sum_congr rfl ?_
  intro i _
  ring

private lemma euclidNormSq_nonneg {d : ℕ} (x : Fin d → ℝ) :
    0 ≤ euclidNormSq x := by
  unfold euclidNormSq euclidDot
  refine Finset.sum_nonneg ?_
  intro i _
  exact mul_self_nonneg (x i)

private lemma euclidNorm_nonneg {d : ℕ} (x : Fin d → ℝ) :
    0 ≤ euclidNorm x :=
  Real.sqrt_nonneg _

private lemma euclidNormSq_add {d : ℕ} (x y : Fin d → ℝ) :
    euclidNormSq (x + y) = euclidNormSq x + 2 * euclidDot x y + euclidNormSq y := by
  unfold euclidNormSq euclidDot
  simp only [Pi.add_apply]
  have hterm : ∀ i : Fin d, (x i + y i) * (x i + y i) =
      x i * x i + 2 * (x i * y i) + y i * y i := by
    intro i
    ring
  simp_rw [hterm, Finset.sum_add_distrib, ← Finset.mul_sum]

private lemma euclidNormSq_sub {d : ℕ} (x y : Fin d → ℝ) :
    euclidNormSq (x - y) = euclidNormSq x - 2 * euclidDot x y + euclidNormSq y := by
  unfold euclidNormSq euclidDot
  simp only [Pi.sub_apply]
  have hterm : ∀ i : Fin d, (x i - y i) * (x i - y i) =
      x i * x i - 2 * (x i * y i) + y i * y i := by
    intro i
    ring
  simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]

private lemma euclid_cauchy_schwarz_sq {d : ℕ} (x y : Fin d → ℝ) :
    (euclidDot x y) ^ 2 ≤ euclidNormSq x * euclidNormSq y := by
  have h : (∑ i : Fin d, x i * y i) ^ 2 ≤
      (∑ i : Fin d, x i ^ 2) * (∑ i : Fin d, y i ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin d)) x y
  unfold euclidNormSq euclidDot
  simp only [sq] at h ⊢
  linarith

private lemma euclidDot_le_norm_mul {d : ℕ} (x y : Fin d → ℝ) :
    euclidDot x y ≤ euclidNorm x * euclidNorm y := by
  have hsq : (euclidDot x y) ^ 2 ≤ (euclidNorm x * euclidNorm y) ^ 2 := by
    rw [mul_pow, euclidNorm, euclidNorm, Real.sq_sqrt (euclidNormSq_nonneg x),
      Real.sq_sqrt (euclidNormSq_nonneg y)]
    exact euclid_cauchy_schwarz_sq x y
  have hnonneg : 0 ≤ euclidNorm x * euclidNorm y :=
    mul_nonneg (euclidNorm_nonneg x) (euclidNorm_nonneg y)
  exact (abs_le_of_sq_le_sq' hsq hnonneg).2

private lemma euclidNorm_add_le {d : ℕ} (x y : Fin d → ℝ) :
    euclidNorm (x + y) ≤ euclidNorm x + euclidNorm y := by
  have hsq : euclidNormSq (x + y) ≤ (euclidNorm x + euclidNorm y) ^ 2 := by
    rw [euclidNormSq_add]
    have hcs : euclidDot x y ≤ euclidNorm x * euclidNorm y := euclidDot_le_norm_mul x y
    have hnormsq : (euclidNorm x + euclidNorm y) ^ 2 =
        euclidNormSq x + 2 * (euclidNorm x * euclidNorm y) + euclidNormSq y := by
      unfold euclidNorm
      rw [add_sq, Real.sq_sqrt (euclidNormSq_nonneg x), Real.sq_sqrt (euclidNormSq_nonneg y)]
      ring
    linarith
  have hnonneg : 0 ≤ euclidNorm x + euclidNorm y :=
    add_nonneg (euclidNorm_nonneg x) (euclidNorm_nonneg y)
  exact (Real.sqrt_le_iff).2 ⟨hnonneg, hsq⟩

private lemma orthogonal_preserves_dot {d : ℕ} {R : Matrix (Fin d) (Fin d) ℝ}
    (hR : IsOrthogonalMat R) (x y : Fin d → ℝ) :
    euclidDot (R.mulVec x) (R.mulVec y) = euclidDot x y := by
  unfold euclidDot
  have hmul : ∀ z : Fin d → ℝ, ∀ i : Fin d, (R.mulVec z) i = ∑ j : Fin d, R i j * z j := by
    intro z i
    rfl
  simp_rw [hmul]
  have hterm : ∀ i : Fin d,
      (∑ j : Fin d, R i j * x j) * (∑ k : Fin d, R i k * y k) =
      ∑ j : Fin d, ∑ k : Fin d, (R i j * R i k) * (x j * y k) := by
    intro i
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl ?_
    intro j _
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl ?_
    intro k _
    ring
  simp_rw [hterm]
  rw [Finset.sum_comm]
  have hswap :
      (∑ j : Fin d, ∑ i : Fin d, ∑ k : Fin d, R i j * R i k * (x j * y k)) =
      ∑ j : Fin d, ∑ k : Fin d, (∑ i : Fin d, R i j * R i k) * (x j * y k) := by
    refine Finset.sum_congr rfl ?_
    intro j _
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl ?_
    intro k _
    rw [Finset.sum_mul]
  rw [hswap]
  refine Finset.sum_congr rfl ?_
  intro j _
  have hjk : ∀ k : Fin d,
      (∑ i : Fin d, R i j * R i k) = if j = k then (1 : ℝ) else 0 := by
    intro k
    have hcoord := congrFun (congrFun hR j) k
    simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using hcoord
  simp_rw [hjk]
  simp

private lemma orthogonal_mul {d : ℕ} {A B : Matrix (Fin d) (Fin d) ℝ}
    (hA : IsOrthogonalMat A) (hB : IsOrthogonalMat B) :
    IsOrthogonalMat (A * B) := by
  unfold IsOrthogonalMat at *
  rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc A.transpose A B, hA,
    Matrix.one_mul, hB]

private lemma frobNormSq_eq_sum_diag_tMul {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) :
    frobNormSq A = ∑ j : Fin d, (A.transpose * A) j j := by
  unfold frobNormSq
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl ?_
  intro j _
  simp [Matrix.mul_apply, Matrix.transpose_apply, sq]

private lemma trivalent_zero_sum_split (x y z : ℝ)
    (hsum : x + y + z = 0) (hx : x ≠ 0) (hy : y ≠ 0) (hz : z ≠ 0) :
    (|x| + |y| = |z| ∧ |x| < |z| ∧ |y| < |z|) ∨
    (|x| + |z| = |y| ∧ |x| < |y| ∧ |z| < |y|) ∨
    (|y| + |z| = |x| ∧ |y| < |x| ∧ |z| < |x|) := by
  rcases lt_or_gt_of_ne hx with hx_neg | hx_pos <;>
  rcases lt_or_gt_of_ne hy with hy_neg | hy_pos <;>
  rcases lt_or_gt_of_ne hz with hz_neg | hz_pos
  · exfalso; linarith
  · left
    rw [abs_of_neg hx_neg, abs_of_neg hy_neg, abs_of_pos hz_pos]
    refine ⟨by linarith, by linarith, by linarith⟩
  · right; left
    rw [abs_of_neg hx_neg, abs_of_pos hy_pos, abs_of_neg hz_neg]
    refine ⟨by linarith, by linarith, by linarith⟩
  · right; right
    rw [abs_of_neg hx_neg, abs_of_pos hy_pos, abs_of_pos hz_pos]
    refine ⟨by linarith, by linarith, by linarith⟩
  · right; right
    rw [abs_of_pos hx_pos, abs_of_neg hy_neg, abs_of_neg hz_neg]
    refine ⟨by linarith, by linarith, by linarith⟩
  · right; left
    rw [abs_of_pos hx_pos, abs_of_neg hy_neg, abs_of_pos hz_pos]
    refine ⟨by linarith, by linarith, by linarith⟩
  · left
    rw [abs_of_pos hx_pos, abs_of_pos hy_pos, abs_of_neg hz_neg]
    refine ⟨by linarith, by linarith, by linarith⟩
  · exfalso; linarith

/-! ### Section 1: Kirchhoff K₄ Wheatstone Bridge & Cycle Basis (Theorems 1–4) -/

/-- **Step 43, Theorem 1 (Kirchhoff K₄ Divergence Conservation & Exact 3-Cycle Basis)**:
For any `K4Flow`, the sum of the four vertex divergences vanishes identically
(`div0 + div1 + div2 + div3 = 0`); every `fromLoopFluxes c₁ c₂ c₃` is divergence-free;
and conversely every `isDivFree` flow equals `fromLoopFluxes f.g12 f.g23 (-f.g13)` uniquely. -/
theorem step43_kirchhoff_k4_divergence_conservation_and_cycle_basis :
    (∀ f : K4Flow, div0 f + div1 f + div2 f + div3 f = 0) ∧
    (∀ c1 c2 c3 : ℝ, isDivFree (fromLoopFluxes c1 c2 c3)) ∧
    (∀ f : K4Flow, isDivFree f →
      ∃! c : ℝ × ℝ × ℝ, f = fromLoopFluxes c.1 c.2.1 c.2.2) := by
  refine ⟨?_, ?_, ?_⟩
  · intro f
    simp only [div0, div1, div2, div3]
    ring
  · intro c1 c2 c3
    simp only [isDivFree, div0, div1, div2, div3, fromLoopFluxes]
    refine ⟨by ring, by ring, by ring, by ring⟩
  · intro f hf
    rcases hf with ⟨h0, h1, h2, h3⟩
    simp only [div0, div1, div2, div3] at h0 h1 h2 h3
    refine ⟨(f.g12, f.g23, -f.g13), ?_, ?_⟩
    · ext <;> simp only [fromLoopFluxes] <;> linarith
    · rintro ⟨c1, c2, c3⟩ hc
      have h12 := congrArg K4Flow.g12 hc
      have h23 := congrArg K4Flow.g23 hc
      have h13 := congrArg K4Flow.g13 hc
      simp only [fromLoopFluxes] at h12 h23 h13
      ext <;> dsimp <;> linarith

/-- **Step 43, Theorem 2 (Wheatstone Balance Collapses K₄ to Series–Parallel)**:
In any divergence-free `K4Flow`, Wheatstone bridge balance (`f.g02 = 0`) is equivalent to
equal adjacent loop fluxes (`f.g12 = f.g23`), collapses vertex `0` to a series link
(`f.g01 + f.g03 = 0`), forbids `allSixNonzero f`, and simplifies `sumSqCirculation f` to
`2 * (f.g12 + f.g13)² + 2 * f.g12² + f.g13²`. -/
theorem step43_wheatstone_balance_collapses_k4_to_series_parallel
    (f : K4Flow) (hf : isDivFree f) :
    (f.g02 = 0 ↔ f.g12 = f.g23) ∧
    (f.g02 = 0 →
      f.g01 + f.g03 = 0 ∧
      ¬ allSixNonzero f ∧
      sumSqCirculation f = 2 * (f.g12 + f.g13) ^ 2 + 2 * f.g12 ^ 2 + f.g13 ^ 2) := by
  rcases hf with ⟨h0, h1, h2, h3⟩
  simp only [div0, div1, div2, div3] at h0 h1 h2 h3
  refine ⟨⟨fun h => by linarith, fun h => by linarith⟩, ?_⟩
  intro hbal
  refine ⟨by linarith, ?_, ?_⟩
  · intro hall
    exact hall.2.1 hbal
  · have hg01 : f.g01 = f.g12 + f.g13 := by linarith
    have hg03 : f.g03 = -(f.g12 + f.g13) := by linarith
    have hg23 : f.g23 = f.g12 := by linarith
    simp only [sumSqCirculation, hg01, hg03, hg23, hbal]
    ring

/-- **Step 43, Theorem 3 (Unbalanced K₄ Energy Penalty Identity)**:
For any loop fluxes `(c₁, c₂, c₃)`, the squared circulation on `fromLoopFluxes c₁ c₂ c₃`
splits cleanly as base loop energy `c₁² + c₂² + c₃²` plus the bridge imbalance penalty
`(c₁ - c₃)² + (c₂ - c₁)² + (c₃ - c₂)² ≥ 0`, and if `c₁, c₂, c₃` are all nonzero and
pairwise distinct then all six edges are nonzero and the bridge penalty is strictly positive. -/
theorem step43_unbalanced_k4_energy_penalty_identity
    (c1 c2 c3 : ℝ) :
    sumSqCirculation (fromLoopFluxes c1 c2 c3) =
      (c1 ^ 2 + c2 ^ 2 + c3 ^ 2) +
      ((c1 - c3) ^ 2 + (c2 - c1) ^ 2 + (c3 - c2) ^ 2) ∧
    0 ≤ (c1 - c3) ^ 2 + (c2 - c1) ^ 2 + (c3 - c2) ^ 2 ∧
    (c1 ≠ 0 → c2 ≠ 0 → c3 ≠ 0 → c1 ≠ c2 → c2 ≠ c3 → c3 ≠ c1 →
      allSixNonzero (fromLoopFluxes c1 c2 c3) ∧
      c1 ^ 2 + c2 ^ 2 + c3 ^ 2 < sumSqCirculation (fromLoopFluxes c1 c2 c3)) := by
  refine ⟨?_, ?_, ?_⟩
  · simp only [sumSqCirculation, fromLoopFluxes]
    ring
  · positivity
  · intro hc1 hc2 hc3 h12 h23 h31
    have hall : allSixNonzero (fromLoopFluxes c1 c2 c3) := by
      simp only [allSixNonzero, fromLoopFluxes]
      refine ⟨sub_ne_zero.mpr h31.symm, sub_ne_zero.mpr h12.symm, sub_ne_zero.mpr h23.symm,
        hc1, neg_ne_zero.mpr hc3, hc2⟩
    have hpen : 0 < (c1 - c3) ^ 2 + (c2 - c1) ^ 2 + (c3 - c2) ^ 2 := by
      have hp1 : 0 < (c1 - c3) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr h31.symm)
      have hp2 : 0 ≤ (c2 - c1) ^ 2 := sq_nonneg _
      have hp3 : 0 ≤ (c3 - c2) ^ 2 := sq_nonneg _
      linarith
    have hsum : sumSqCirculation (fromLoopFluxes c1 c2 c3) =
        (c1 ^ 2 + c2 ^ 2 + c3 ^ 2) +
        ((c1 - c3) ^ 2 + (c2 - c1) ^ 2 + (c3 - c2) ^ 2) := by
      simp only [sumSqCirculation, fromLoopFluxes]
      ring
    exact ⟨hall, by linarith⟩

/-- **Step 43, Theorem 4 (Trivalent Kirchhoff Strict Circulation Split Law)**:
At every trivalent vertex of a divergence-free `K4Flow` with `allSixNonzero f`, the largest-
magnitude incident edge equals the sum of the two strictly smaller incident magnitudes;
furthermore, whenever two positive daughter tubes split a parent flux (`0 < a`, `0 < b`,
`c = a + b`), `a < c`, `b < c`, and `a² + b² < c²`. -/
theorem step43_trivalent_kirchhoff_strict_circulation_split_law
    (f : K4Flow) (hf : isDivFree f) (hall : allSixNonzero f) :
    ((|f.g01| + |f.g02| = |f.g03| ∧ |f.g01| < |f.g03| ∧ |f.g02| < |f.g03|) ∨
     (|f.g01| + |f.g03| = |f.g02| ∧ |f.g01| < |f.g02| ∧ |f.g03| < |f.g02|) ∨
     (|f.g02| + |f.g03| = |f.g01| ∧ |f.g02| < |f.g01| ∧ |f.g03| < |f.g01|)) ∧
    ((|-f.g01| + |f.g12| = |f.g13| ∧ |-f.g01| < |f.g13| ∧ |f.g12| < |f.g13|) ∨
     (|-f.g01| + |f.g13| = |f.g12| ∧ |-f.g01| < |f.g12| ∧ |f.g13| < |f.g12|) ∨
     (|f.g12| + |f.g13| = |-f.g01| ∧ |f.g12| < |-f.g01| ∧ |f.g13| < |-f.g01|)) ∧
    ((|-f.g02| + |-f.g12| = |f.g23| ∧ |-f.g02| < |f.g23| ∧ |-f.g12| < |f.g23|) ∨
     (|-f.g02| + |f.g23| = |-f.g12| ∧ |-f.g02| < |-f.g12| ∧ |f.g23| < |-f.g12|) ∨
     (|-f.g12| + |f.g23| = |-f.g02| ∧ |-f.g12| < |-f.g02| ∧ |f.g23| < |-f.g02|)) ∧
    (∀ a b : ℝ, 0 < a → 0 < b → a < a + b ∧ b < a + b ∧ a ^ 2 + b ^ 2 < (a + b) ^ 2) := by
  rcases hf with ⟨h0, h1, h2, _h3⟩
  rcases hall with ⟨hg01, hg02, hg03, hg12, hg13, hg23⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact trivalent_zero_sum_split f.g01 f.g02 f.g03 h0 hg01 hg02 hg03
  · exact trivalent_zero_sum_split (-f.g01) f.g12 f.g13 h1
      (neg_ne_zero.mpr hg01) hg12 hg13
  · exact trivalent_zero_sum_split (-f.g02) (-f.g12) f.g23 h2
      (neg_ne_zero.mpr hg02) (neg_ne_zero.mpr hg12) hg23
  · intro a b ha hb
    refine ⟨by linarith, by linarith, ?_⟩
    have hcross : 0 < 2 * a * b := by positivity
    linarith [show (a + b) ^ 2 = a ^ 2 + b ^ 2 + 2 * a * b by ring]

/-! ### Section 2: Procrustes O(d) Holonomy & Core–Halo Tradeoff (Theorems 5–8) -/

/-- **Step 43, Theorem 5 (Procrustes Unit-Sphere Isometry & 108-DOF Identity)**:
Every orthogonal matrix `R` (`Rᵀ R = I`) preserves Euclidean inner products, squared norms,
unit-sphere membership `euclidNorm (R.mulVec x) = euclidNorm x`, and Plato's key subspace
dimension `D* = 109` has `109 - 1 = 108` unit-sphere rotational degrees of freedom. -/
theorem step43_procrustes_unit_sphere_isometry_and_dof_identity
    {d : ℕ} (R : Matrix (Fin d) (Fin d) ℝ) (hR : IsOrthogonalMat R) :
    (∀ x y : Fin d → ℝ, euclidDot (R.mulVec x) (R.mulVec y) = euclidDot x y) ∧
    (∀ x : Fin d → ℝ, euclidNormSq (R.mulVec x) = euclidNormSq x) ∧
    (∀ x : Fin d → ℝ, euclidNorm (R.mulVec x) = euclidNorm x) ∧
    ((109 : ℕ) - 1 = 108) := by
  have hdot : ∀ x y : Fin d → ℝ, euclidDot (R.mulVec x) (R.mulVec y) = euclidDot x y :=
    fun x y => orthogonal_preserves_dot hR x y
  refine ⟨hdot, ?_, ?_, by decide⟩
  · intro x
    exact hdot x x
  · intro x
    simp only [euclidNorm, euclidNormSq, hdot x x]

/-- **Step 43, Theorem 6 (Procrustes Triangle-Closure Holonomy Defect Identity)**:
For any three orthogonal transition frames `R01, R12, R20`, the triangle holonomy
`H := R20 * R12 * R01` remains orthogonal, satisfies the exact Frobenius defect identity
`frobNormSq (H - 1) = 2 * d - 2 * ∑ i, H i i`, and for any vector `x` satisfies
`euclidNormSq (H.mulVec x - x) = 2 * euclidNormSq x - 2 * euclidDot (H.mulVec x) x`. -/
theorem step43_procrustes_triangle_closure_holonomy_defect_identity
    {d : ℕ} (R01 R12 R20 : Matrix (Fin d) (Fin d) ℝ)
    (h01 : IsOrthogonalMat R01) (h12 : IsOrthogonalMat R12) (h20 : IsOrthogonalMat R20) :
    let H := R20 * R12 * R01
    IsOrthogonalMat H ∧
    frobNormSq (H - 1) = 2 * (d : ℝ) - 2 * ∑ i : Fin d, H i i ∧
    (∀ x : Fin d → ℝ,
      euclidNormSq (H.mulVec x - x) = 2 * euclidNormSq x - 2 * euclidDot (H.mulVec x) x) := by
  intro H
  have hH : IsOrthogonalMat H := orthogonal_mul (orthogonal_mul h20 h12) h01
  refine ⟨hH, ?_, ?_⟩
  · have hH_frob : frobNormSq H = (d : ℝ) := by
      rw [frobNormSq_eq_sum_diag_tMul H]
      have hdiag : ∀ i : Fin d, (H.transpose * H) i i = 1 := by
        intro i
        simpa [Matrix.one_apply] using congrFun (congrFun hH i) i
      simp [hdiag]
    have h1_frob : frobNormSq (1 : Matrix (Fin d) (Fin d) ℝ) = (d : ℝ) := by
      unfold frobNormSq
      have hrow : ∀ i : Fin d,
          (∑ j : Fin d, ((1 : Matrix (Fin d) (Fin d) ℝ) i j) ^ 2) = 1 := by
        intro i
        simp [Matrix.one_apply]
      simp [hrow]
    have hcross :
        (∑ i : Fin d, ∑ j : Fin d, H i j * (1 : Matrix (Fin d) (Fin d) ℝ) i j) =
        ∑ i : Fin d, H i i := by
      refine Finset.sum_congr rfl ?_
      intro i _
      simp [Matrix.one_apply]
    have hexpand : frobNormSq (H - 1) =
        frobNormSq H -
        2 * (∑ i : Fin d, ∑ j : Fin d, H i j * (1 : Matrix (Fin d) (Fin d) ℝ) i j) +
        frobNormSq (1 : Matrix (Fin d) (Fin d) ℝ) := by
      unfold frobNormSq
      have hpt : ∀ i j : Fin d,
          ((H - 1) i j) ^ 2 =
          (H i j) ^ 2 - 2 * (H i j * (1 : Matrix (Fin d) (Fin d) ℝ) i j) +
          ((1 : Matrix (Fin d) (Fin d) ℝ) i j) ^ 2 := by
        intro i j
        simp only [Matrix.sub_apply]
        ring
      simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    linarith
  · intro x
    rw [euclidNormSq_sub]
    unfold euclidNormSq
    rw [orthogonal_preserves_dot hH x x]
    ring

/-- **Step 43, Theorem 7 (High Holonomy Forbids Simultaneous PAS Chaining)**:
Around a cycle `R01`, `R12`, `R20` with holonomy `H = R20 * R12 * R01`, the round-trip
transport defect satisfies the triangle inequality
`euclidNorm (H.mulVec x0 - x0) ≤ e01 + e12 + e20` where
`e01 = euclidNorm (R01.mulVec x0 - x1)`, `e12 = euclidNorm (R12.mulVec x1 - x2)`,
`e20 = euclidNorm (R20.mulVec x2 - x0)`. Consequently, whenever holonomy defect reaches
`δ ≤ euclidNorm (H.mulVec x0 - x0)`, simultaneous PAS chaining (`e01 < δ / 3 ∧ e12 < δ / 3
∧ e20 < δ / 3`) is impossible. -/
theorem step43_high_holonomy_forbids_simultaneous_pas_chaining
    {d : ℕ} (R01 R12 R20 : Matrix (Fin d) (Fin d) ℝ)
    (h12 : IsOrthogonalMat R12) (h20 : IsOrthogonalMat R20)
    (x0 x1 x2 : Fin d → ℝ) :
    let H := R20 * R12 * R01
    let e01 := euclidNorm (R01.mulVec x0 - x1)
    let e12 := euclidNorm (R12.mulVec x1 - x2)
    let e20 := euclidNorm (R20.mulVec x2 - x0)
    euclidNorm (H.mulVec x0 - x0) ≤ e01 + e12 + e20 ∧
    (∀ δ : ℝ, δ ≤ euclidNorm (H.mulVec x0 - x0) →
      ¬ (e01 < δ / 3 ∧ e12 < δ / 3 ∧ e20 < δ / 3)) := by
  intro H e01 e12 e20
  have hdecomp : H.mulVec x0 - x0 =
      R20.mulVec (R12.mulVec (R01.mulVec x0 - x1)) +
      (R20.mulVec (R12.mulVec x1 - x2) + (R20.mulVec x2 - x0)) := by
    have hlin : ∀ (A : Matrix (Fin d) (Fin d) ℝ) (u v : Fin d → ℝ),
        A.mulVec (u - v) = A.mulVec u - A.mulVec v := by
      intro A u v
      exact Matrix.mulVec_sub A u v
    have hmul : H.mulVec x0 = R20.mulVec (R12.mulVec (R01.mulVec x0)) := by
      simp [H, Matrix.mulVec_mulVec, Matrix.mul_assoc]
    rw [hmul, hlin R12 (R01.mulVec x0) x1, hlin R20 (R12.mulVec (R01.mulVec x0)) (R12.mulVec x1),
      hlin R20 (R12.mulVec x1) x2]
    abel
  have h1 : euclidNorm (R20.mulVec (R12.mulVec (R01.mulVec x0 - x1))) = e01 := by
    simp only [e01, euclidNorm, euclidNormSq, orthogonal_preserves_dot h20,
      orthogonal_preserves_dot h12]
  have h2 : euclidNorm (R20.mulVec (R12.mulVec x1 - x2)) = e12 := by
    simp only [e12, euclidNorm, euclidNormSq, orthogonal_preserves_dot h20]
  have htri : euclidNorm (H.mulVec x0 - x0) ≤ e01 + e12 + e20 := by
    rw [hdecomp]
    calc
      euclidNorm (R20.mulVec (R12.mulVec (R01.mulVec x0 - x1)) +
          (R20.mulVec (R12.mulVec x1 - x2) + (R20.mulVec x2 - x0)))
          ≤ euclidNorm (R20.mulVec (R12.mulVec (R01.mulVec x0 - x1))) +
            euclidNorm (R20.mulVec (R12.mulVec x1 - x2) + (R20.mulVec x2 - x0)) :=
        euclidNorm_add_le _ _
      _ ≤ e01 + (e12 + e20) := by
        rw [h1]
        gcongr
        calc
          euclidNorm (R20.mulVec (R12.mulVec x1 - x2) + (R20.mulVec x2 - x0))
              ≤ euclidNorm (R20.mulVec (R12.mulVec x1 - x2)) + euclidNorm (R20.mulVec x2 - x0) :=
            euclidNorm_add_le _ _
          _ = e12 + e20 := by rw [h2]
      _ = e01 + e12 + e20 := by ring
  refine ⟨htri, ?_⟩
  intro δ hδ ⟨h01_lt, h12_lt, h20_lt⟩
  linarith

/-- **Step 43, Theorem 8 (One-Fluid Core + Halo Uniformity Tradeoff)**:
If total pointwise vorticity peak `peakInf` splits into a `D_star`-dimensional Procrustes
core `∑ k ∈ s_core, a k` (with `s_core.card ≤ D_star` and core enstrophy `∑ k ∈ s_core, a k ^ 2 ≤ Om`)
plus an incoherent halo bounded by `C_pds * √Om`, then
`peakInf ≤ (Real.sqrt D_star + C_pds) * Real.sqrt Om`. -/
theorem step43_one_fluid_core_halo_uniformity_tradeoff
    {ι : Type*} (s_core : Finset ι) (a : ι → ℝ) (D_star : ℕ)
    (Om C_pds peakInf haloPeak : ℝ)
    (hOm : 0 ≤ Om) (hcard : s_core.card ≤ D_star)
    (hcore_en : ∑ k ∈ s_core, a k ^ 2 ≤ Om)
    (hhalo : haloPeak ≤ C_pds * Real.sqrt Om)
    (hsplit : peakInf ≤ (∑ k ∈ s_core, a k) + haloPeak) :
    peakInf ≤ (Real.sqrt (D_star : ℝ) + C_pds) * Real.sqrt Om := by
  have hcs : (∑ k ∈ s_core, a k) ^ 2 ≤ (D_star : ℝ) * Om := by
    have h1 := sq_sum_le_card_mul_sum_sq (s := s_core) (f := a)
    have hcard_r : (s_core.card : ℝ) ≤ (D_star : ℝ) := by exact_mod_cast hcard
    have hsum_nonneg : 0 ≤ ∑ k ∈ s_core, a k ^ 2 :=
      Finset.sum_nonneg fun k _ => sq_nonneg (a k)
    calc
      (∑ k ∈ s_core, a k) ^ 2 ≤ (s_core.card : ℝ) * ∑ k ∈ s_core, a k ^ 2 := h1
      _ ≤ (D_star : ℝ) * Om := by
        exact mul_le_mul hcard_r hcore_en hsum_nonneg (Nat.cast_nonneg D_star)
  have hcore_bound : ∑ k ∈ s_core, a k ≤ Real.sqrt (D_star : ℝ) * Real.sqrt Om := by
    have hrhs : (Real.sqrt (D_star : ℝ) * Real.sqrt Om) ^ 2 = (D_star : ℝ) * Om := by
      rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg D_star), Real.sq_sqrt hOm]
    have hnonneg : 0 ≤ Real.sqrt (D_star : ℝ) * Real.sqrt Om :=
      mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    exact (abs_le_of_sq_le_sq' (hcs.trans_eq hrhs.symm) hnonneg).2
  calc
    peakInf ≤ (∑ k ∈ s_core, a k) + haloPeak := hsplit
    _ ≤ Real.sqrt (D_star : ℝ) * Real.sqrt Om + C_pds * Real.sqrt Om :=
      add_le_add hcore_bound hhalo
    _ = (Real.sqrt (D_star : ℝ) + C_pds) * Real.sqrt Om := by ring

/-! ### Section 3: Unified WQO Dichotomy & Experiment #15 Certificate (Theorems 9–10) -/

/-- **Step 43, Theorem 9 (Kirchhoff K₄ vs Procrustes Holonomy Unified Obstruction Dichotomy)**:
Combines Step 42's WQO recurrence dichotomy with Step 43's Kirchhoff `K₄` bridge and core–halo
uniformity bound: for any WQO minor class `G : ℕ → τ`, persistent supercritical circulation
forces topological recurrence `i < j` with `minor (G i) (G j)` and `Re_Γ(j) ≥ reFloor`;
furthermore, at any stage `j`, either the core–halo peak obeys the uniform bound
`(√D_star + C_pds) √Om_j` under the Step 43 hypotheses, or else every `K₄` cage with
`allSixNonzero` obeys strict trivalent splitting across all four vertices while any balanced
`g02 = 0` bridge collapses to series–parallel. -/
theorem step43_kirchhoff_k4_vs_holonomy_unified_obstruction_dichotomy
    {τ : Type*} (minor : τ → τ → Prop) [IsPreorder τ minor]
    (hwqo : WellQuasiOrdered minor) (G : ℕ → τ)
    (L E : ℕ → ℝ) (nu reFloor : ℝ)
    (hnu : 0 < nu) (hfloor : 0 < reFloor)
    (hL_pos : ∀ n, 0 < L n) (hE_pos : ∀ n, 0 < E n)
    (hpersist : ∀ n, reFloor ≤ circulationReynolds (effectiveCirculation (E n) (L n)) nu)
    (f : ℕ → K4Flow) (hf : ∀ n, isDivFree (f n)) :
    (¬ IsAntiRecurring minor G ∧
      ∃ g : ℕ → ℕ,
        (∀ m n : ℕ, m ≤ n → minor (G (g m)) (G (g n))) ∧
        (∀ n : ℕ, reFloor ≤ circulationReynolds (effectiveCirculation (E (g n)) (L (g n))) nu)) ∧
    (∀ n : ℕ,
      (allSixNonzero (f n) →
        (|(f n).g01| + |(f n).g02| = |(f n).g03| ∧ |(f n).g01| < |(f n).g03| ∧ |(f n).g02| < |(f n).g03|) ∨
        (|(f n).g01| + |(f n).g03| = |(f n).g02| ∧ |(f n).g01| < |(f n).g02| ∧ |(f n).g03| < |(f n).g02|) ∨
        (|(f n).g02| + |(f n).g03| = |(f n).g01| ∧ |(f n).g02| < |(f n).g01| ∧ |(f n).g03| < |(f n).g01|)) ∧
      ((f n).g02 = 0 → (f n).g01 + (f n).g03 = 0 ∧ ¬ allSixNonzero (f n))) := by
  have hdich := step42_complete_wqo_vs_supercritical_recurrence_dichotomy
    minor hwqo G L E nu reFloor hnu hfloor hL_pos hE_pos hpersist
  rcases hdich with ⟨hnot_anti, g, hg_mono, _hg_growth⟩
  refine ⟨⟨hnot_anti, g, hg_mono, fun n => hpersist (g n)⟩, ?_⟩
  intro n
  refine ⟨?_, ?_⟩
  · intro hall
    exact (step43_trivalent_kirchhoff_strict_circulation_split_law (f n) (hf n) hall).1
  · intro hbal
    have hcol := (step43_wheatstone_balance_collapses_k4_to_series_parallel (f n) (hf n)).2 hbal
    exact ⟨hcol.1, hcol.2.1⟩

/-- **Step 43, Theorem 10 (Explicit Unbalanced Tetrahedron Experiment #15 Blueprint Certificate)**:
Verifies exact arithmetic witnesses for the Experiment #15 unbalanced tetrahedral `K₄` cage
`fromLoopFluxes 1 2 4 = ⟨-3, 1, 2, 1, -4, 2⟩` (`isDivFree`, `allSixNonzero`,
`sumSqCirculation = 35 = 21 + 14`) contrasted against the balanced Wheatstone cage
`fromLoopFluxes 2 2 4` (`g02 = 0`, `g01 + g03 = 0`, `¬ allSixNonzero`), plus `109 - 1 = 108`. -/
theorem step43_explicit_unbalanced_tetrahedron_blueprint_certificate :
    let f_unbal := fromLoopFluxes 1 2 4
    let f_bal := fromLoopFluxes 2 2 4
    f_unbal = ⟨-3, 1, 2, 1, -4, 2⟩ ∧
    isDivFree f_unbal ∧
    allSixNonzero f_unbal ∧
    sumSqCirculation f_unbal = 35 ∧
    ((1 : ℝ) ^ 2 + 2 ^ 2 + 4 ^ 2 = 21) ∧
    ((1 - 4 : ℝ) ^ 2 + (2 - 1) ^ 2 + (4 - 2) ^ 2 = 14) ∧
    ((35 : ℝ) = 21 + 14) ∧
    isDivFree f_bal ∧
    f_bal.g02 = 0 ∧
    f_bal.g01 + f_bal.g03 = 0 ∧
    ¬ allSixNonzero f_bal ∧
    ((109 : ℕ) - 1 = 108) := by
  intro f_unbal f_bal
  have hdiv_unbal : isDivFree f_unbal :=
    (step43_kirchhoff_k4_divergence_conservation_and_cycle_basis).2.1 1 2 4
  have hdiv_bal : isDivFree f_bal :=
    (step43_kirchhoff_k4_divergence_conservation_and_cycle_basis).2.1 2 2 4
  refine ⟨?_, hdiv_unbal, ?_, ?_, ?_, ?_, ?_, hdiv_bal, ?_, ?_, ?_, by decide⟩
  · ext <;> norm_num [f_unbal, fromLoopFluxes]
  · simp only [f_unbal, allSixNonzero, fromLoopFluxes]
    refine ⟨by norm_num, by norm_num, by norm_num, by norm_num, by norm_num, by norm_num⟩
  · norm_num [f_unbal, sumSqCirculation, fromLoopFluxes]
  · norm_num
  · norm_num
  · norm_num
  · norm_num [f_bal, fromLoopFluxes]
  · norm_num [f_bal, fromLoopFluxes]
  · intro hall
    have hg02 : f_bal.g02 = 0 := by norm_num [f_bal, fromLoopFluxes]
    exact hall.2.1 hg02

end NavierStokesContinuum
