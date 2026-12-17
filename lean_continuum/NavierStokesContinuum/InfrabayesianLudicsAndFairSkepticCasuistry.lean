module

public import NavierStokesContinuum.NewtonKantorovichInverseCertificateAndRadiiPolynomialAudit

/-!
# Step 50 (`NavierStokesContinuum.InfrabayesianLudicsAndFairSkepticCasuistry`)
Formalizing **Infrabayesian Ludics** & **3-Wall Fair Casuistry ($\Theta_{\mathrm{fair}}$)** —
closing the bootstrap loop between SOFIA's Unproofer and Lean 4.35:

1. **Weighted Chu Space $\mathrm{Chu}([0,1])$, Galois Adjunction & Infrabayesian Minimax Duality (Theorems 1–2)**:
   - `step50_weighted_chu_galois_adjunction_and_biorth_closure`
     (`S ⊆ polarLeft C θ E ↔ E ⊆ polarRight C θ S`, extensivity, monotonicity, and `G⊥⊥⊥⊥ = G⊥⊥`);
   - `step50_infrabayesian_minimax_survival_and_honest_unproof_duality`
     (anti-monotonicity over credal sets `E₁ ⊆ E₂`, lower-expectation survival `θ ≤ L`, and
     honest counter-witness refutation duality).
2. **Held Reverse-Bayes $\tau_S$, 3-Wall Fair Casuistry $\Theta_{\mathrm{fair}}$ & Goomba Holonomy Filter (Theorems 3–5)**:
   - `step50_held_reverse_bayes_galois_polarity_exact_law`
     (`posteriorZ z_o σ (heldTauS σ z_o z_α) = z_α` and exact `<`/`≤` sharp cutoff Equivalence);
   - `step50_skunk_unfalsifiable_and_daimon_uncalibrated_walls`
     (bans Daimon ✠ `fdrCap < nullFdr`, proves strict monotonicity of `posteriorZ` in `τ`, bans Skunk ∅);
   - `step50_wall3_goomba_holonomy_bans_equivocating_skeptic`
     (bans any skeptic with nonzero Step 48 triangle holonomy `triangleHolonomy T i j k ≠ 1`,
     while admitting calibrated falsifiable global speaker trivializations).
3. **4-Valued Belnap–Carroll Trichotomy, Provenance Attenuation & 1-Bit Cliffs (Theorems 6–8)**:
   - `step50_four_valued_belnap_carroll_trichotomy_and_interval_gap`
     (all 6 pairwise exclusions among `RED / GREY / EMPTY / CONFLICT` + strictly positive Knightian width `0 < U - L`);
   - `step50_orthogonal_provenance_attenuation_monotonicity`
     (Axis-2 booked provenance weight `modeWeight * commitment ∈ [0, 1]` never inflates `posteriorZ`);
   - `step50_carroll_hamming_one_bit_resolution_and_fragility_cliff`
     (1-bit Hamming resolution `EMPTY -> RED` vs. fragility cliff `EMPTY -> GREY`).
4. **Unified Synthesis & `(3, 4, 5)` Pythagorean Certificate (Theorems 9–10)**:
   - `step50_complete_egoepla_and_infrabayesian_ludics_synthesis`
     (unifies Step 48 `IsCech1Cocycle`/`SweetbrierBox`, Step 49 `radiiPoly`, and Step 50 3-Wall survival);
   - `step50_explicit_three_wall_casuistry_and_goomba_certificate`
     (exact `(3, 4, 5)` witness `heldTauS 1 (5/2) 2 = 4/3`, Skunk `1/3` blocked, identity honest vs.
     `goombaTriangle` failing Wall 3).

`probabilistic_structural` (constructive proofs, zero `by_contra` / `by_cases`, standard Lean axioms
`[propext, Classical.choice, Quot.sound]` only; `0` `sorryAx`, `0` custom axioms).
-/

@[expose] public section

noncomputable section

open scoped BigOperators

namespace NavierStokesContinuum

/-! ### Public Definitions (10) -/

/-- Weighted / Probabilistic Chu Space `r : A × X → ℝ` generalizing crisp Ludics orthogonality. -/
structure WeightedChuSpace (A X : Type*) where
  r : A → X → ℝ

/-- Right threshold polar `S°_θ = { x ∈ X | ∀ a ∈ S, θ ≤ r a x }`. -/
def polarRight {A X : Type*} (C : WeightedChuSpace A X) (θ : ℝ) (S : Set A) : Set X :=
  { x | ∀ a ∈ S, θ ≤ C.r a x }

/-- Left threshold polar `E°_θ = { a ∈ A | ∀ x ∈ E, θ ≤ r a x }` (Infrabayesian minimax survivors). -/
def polarLeft {A X : Type*} (C : WeightedChuSpace A X) (θ : ℝ) (E : Set X) : Set A :=
  { a | ∀ x ∈ E, θ ≤ C.r a x }

/-- Weighted biorthogonal Behaviour closure `G = (S°_θ)°_θ`. -/
def biorthBehaviour {A X : Type*} (C : WeightedChuSpace A X) (θ : ℝ) (S : Set A) : Set A :=
  polarLeft C θ (polarRight C θ S)

/-- Normal–Normal conjugate skeptical posterior z-score `(z_o * τ) / √(σ² + τ²)`. -/
def posteriorZ (z_o σ τ : ℝ) : ℝ :=
  (z_o * τ) / Real.sqrt (σ ^ 2 + τ ^ 2)

/-- Leonhard Held's Reverse-Bayes Galois threshold SD `σ / √((z_o / z_α)² - 1)`. -/
def heldTauS (σ z_o z_α : ℝ) : ℝ :=
  σ / Real.sqrt ((z_o / z_α) ^ 2 - 1)

/-- 3-Wall Fair Casuistry Space `Θ_fair`: calibrated (no Daimon), falsifiable (no Skunk), zero-holonomy (no Goomba). -/
def IsFairSkeptic3Wall {ι : Type*} {d : ℕ}
    (τ nullFdr fdrCap σ zBench zAlpha : ℝ)
    (T : ι → ι → Matrix (Fin d) (Fin d) ℝ) : Prop :=
  nullFdr ≤ fdrCap ∧
  0 < τ ∧
  zAlpha < posteriorZ zBench σ τ ∧
  IsSymmetricOrthogonalFrame T ∧
  IsCech1Cocycle T

/-- Belnap–Carroll `RED` (true across every fair skeptic): `¬ conflict ∧ θ ≤ L`. -/
def IsBelnapRed (L θ : ℝ) (conflict : Prop) : Prop :=
  ¬ conflict ∧ θ ≤ L

/-- Belnap–Carroll `GREY` (refuted even by lenient fair skeptics): `¬ conflict ∧ U < θ`. -/
def IsBelnapGrey (U θ : ℝ) (conflict : Prop) : Prop :=
  ¬ conflict ∧ U < θ

/-- Belnap–Carroll `EMPTY` (Knightian ambiguity gap `[L, U]` straddling `θ`): `¬ conflict ∧ L < θ ∧ θ ≤ U`. -/
def IsBelnapEmpty (L U θ : ℝ) (conflict : Prop) : Prop :=
  ¬ conflict ∧ L < θ ∧ θ ≤ U

/-- Belnap–Carroll `CONFLICT` (overdetermined contradiction / holonomy leak / missing derivation). -/
def IsBelnapConflict (conflict : Prop) : Prop :=
  conflict

/-- Axis-2 booked provenance attenuation weight `modeWeight * commitment`. -/
def effProvenanceWeight (modeWeight commitment : ℝ) : ℝ :=
  modeWeight * commitment

/-- Ibrahim–Chen Power Prior conjugate z-score `(z_o * √w * τ) / √(σ² + w * τ²)` (`σ_eff² = σ² / w`). -/
def powerPriorZ (z_o σ τ w : ℝ) : ℝ :=
  (z_o * Real.sqrt w * τ) / Real.sqrt (σ ^ 2 + w * τ ^ 2)

/-! ### Private Constructive Algebraic Helpers -/

private lemma pos_div_ratio_sq_sub_one_pos {z_o z_α : ℝ} (hzα : 0 < z_α) (hlt : z_α < z_o) :
    0 < (z_o / z_α) ^ 2 - 1 := by
  have h1 : 1 < z_o / z_α := (one_lt_div hzα).mpr hlt
  nlinarith

private lemma pos_sq_iff_le {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    a ^ 2 ≤ b ^ 2 ↔ a ≤ b := by
  constructor
  · intro hsq
    have hdiff : 0 ≤ (b - a) * (b + a) := by nlinarith
    have hsum : 0 < b + a := add_pos hb ha
    exact sub_nonneg.mp ((mul_nonneg_iff_of_pos_right hsum).mp hdiff)
  · intro hle
    exact sq_le_sq' (by linarith) hle

private lemma pos_sq_iff_lt {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    a ^ 2 < b ^ 2 ↔ a < b := by
  constructor
  · intro hsq
    have hdiff : 0 < (b - a) * (b + a) := by nlinarith
    have hsum : 0 < b + a := add_pos hb ha
    exact sub_pos.mp ((mul_pos_iff_of_pos_right hsum).mp hdiff)
  · intro hlt
    exact sq_lt_sq' (by linarith) hlt

/-! ### Section 1: Weighted Chu Adjunction & Infrabayesian Minimax Duality (Theorems 1–2) -/

/-- **Step 50, Theorem 1 (Weighted Chu Space Galois Adjunction & Biorthogonal Closure)**:
For any threshold `θ : ℝ`, `(polarLeft C θ, polarRight C θ)` forms an exact antitone Galois
connection, making `biorthBehaviour C θ` extensive, monotone, and idempotent (`G⊥⊥⊥⊥ = G⊥⊥`). -/
theorem step50_weighted_chu_galois_adjunction_and_biorth_closure
    {A X : Type*} (C : WeightedChuSpace A X) (θ : ℝ) :
    (∀ (S : Set A) (E : Set X), S ⊆ polarLeft C θ E ↔ E ⊆ polarRight C θ S) ∧
    (∀ S : Set A, S ⊆ biorthBehaviour C θ S) ∧
    (∀ S₁ S₂ : Set A, S₁ ⊆ S₂ → biorthBehaviour C θ S₁ ⊆ biorthBehaviour C θ S₂) ∧
    (∀ S : Set A, biorthBehaviour C θ (biorthBehaviour C θ S) = biorthBehaviour C θ S) := by
  have hadj : ∀ (S : Set A) (E : Set X), S ⊆ polarLeft C θ E ↔ E ⊆ polarRight C θ S := by
    intro S E
    constructor
    · intro hSE x hx a ha
      exact hSE ha x hx
    · intro hES a ha x hx
      exact hES hx a ha
  have hext : ∀ S : Set A, S ⊆ biorthBehaviour C θ S := by
    intro S
    exact (hadj S (polarRight C θ S)).mpr Set.Subset.rfl
  have hantiR : ∀ {S₁ S₂ : Set A}, S₁ ⊆ S₂ → polarRight C θ S₂ ⊆ polarRight C θ S₁ := by
    intro S₁ S₂ h12 x hx a ha
    exact hx a (h12 ha)
  have hantiL : ∀ {E₁ E₂ : Set X}, E₁ ⊆ E₂ → polarLeft C θ E₂ ⊆ polarLeft C θ E₁ := by
    intro E₁ E₂ h12 a ha x hx
    exact ha x (h12 hx)
  have hmono : ∀ S₁ S₂ : Set A, S₁ ⊆ S₂ → biorthBehaviour C θ S₁ ⊆ biorthBehaviour C θ S₂ := by
    intro S₁ S₂ h12
    exact hantiL (hantiR h12)
  refine ⟨hadj, hext, hmono, ?_⟩
  intro S
  apply Set.Subset.antisymm
  · exact hantiL ((hadj (polarLeft C θ (polarRight C θ S)) (polarRight C θ S)).mp Set.Subset.rfl)
  · exact hext (biorthBehaviour C θ S)

/-- **Step 50, Theorem 2 (Infrabayesian Minimax Survival, Convex-Hull Preservation & Minimal Unproof Duality)**:
Expanding the credal set `E₁ ⊆ E₂` tightens the surviving behaviour (`polarLeft E₂ ⊆ polarLeft E₁`).
A lower-expectation bound `θ ≤ L ≤ r a x` across `E` guarantees minimax survival `a ∈ polarLeft C θ E`,
AND automatically extends to every finite convex combination (finite Kosoy mixture) over `E`.
Conversely, any witness `x ∈ E` with `C.r a x < θ` constructs a minimal Honest Unproof. -/
theorem step50_infrabayesian_minimax_survival_and_honest_unproof_duality
    {A X : Type*} (C : WeightedChuSpace A X) (θ : ℝ) :
    (∀ (E₁ E₂ : Set X), E₁ ⊆ E₂ → polarLeft C θ E₂ ⊆ polarLeft C θ E₁) ∧
    (∀ (E : Set X) (a : A) (L : ℝ),
      (∀ x ∈ E, L ≤ C.r a x) → θ ≤ L → a ∈ polarLeft C θ E) ∧
    (∀ (E : Set X) (a : A),
      (∃ x ∈ E, C.r a x < θ) →
      a ∉ polarLeft C θ E ∧ ∀ L : ℝ, (∀ x ∈ E, L ≤ C.r a x) → L < θ) ∧
    (∀ {ι : Type} (s : Finset ι) (p : ι → ℝ) (x : ι → X) (a : A) (L : ℝ),
      (∀ i ∈ s, 0 ≤ p i) → (∑ i ∈ s, p i = 1) → (∀ i ∈ s, L ≤ C.r a (x i)) →
      L ≤ ∑ i ∈ s, p i * C.r a (x i)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro E₁ E₂ h12 a ha x hx
    exact ha x (h12 hx)
  · intro E a L hL hθL x hx
    exact le_trans hθL (hL x hx)
  · intro E a ⟨x, hx, hlt⟩
    refine ⟨?_, ?_⟩
    · intro ha
      exact (not_le_of_gt hlt) (ha x hx)
    · intro L hL
      exact lt_of_le_of_lt (hL x hx) hlt
  · intro ι' s p x a L hp_nn hp_sum hL
    calc
      L = (∑ i ∈ s, p i) * L := by rw [hp_sum, one_mul]
      _ = ∑ i ∈ s, p i * L := Finset.sum_mul s p L
      _ ≤ ∑ i ∈ s, p i * C.r a (x i) :=
        Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (hL i hi) (hp_nn i hi)

/-! ### Section 2: Held Reverse-Bayes, 3-Wall Θ_fair & Goomba Ban (Theorems 3–5) -/

/-- **Step 50, Theorem 3 (Held Reverse-Bayes Galois Polarity Exact Law)**:
For `0 < σ`, `0 < z_α`, and `z_α < z_o`, Held's prior SD `heldTauS σ z_o z_α` is strictly positive,
exact neutralization `posteriorZ z_o σ (heldTauS σ z_o z_α) = z_α` holds identically, and for every
`τ > 0` the credibility threshold matches `τ` cleanly:
`(z_α ≤ posteriorZ z_o σ τ ↔ heldTauS σ z_o z_α ≤ τ)` and strict `<`. -/
theorem step50_held_reverse_bayes_galois_polarity_exact_law
    (σ z_o z_α : ℝ) (hσ : 0 < σ) (hzα : 0 < z_α) (hlt : z_α < z_o) :
    0 < heldTauS σ z_o z_α ∧
    posteriorZ z_o σ (heldTauS σ z_o z_α) = z_α ∧
    (∀ τ : ℝ, 0 < τ →
      ((z_α ≤ posteriorZ z_o σ τ ↔ heldTauS σ z_o z_α ≤ τ) ∧
       (z_α < posteriorZ z_o σ τ ↔ heldTauS σ z_o z_α < τ))) := by
  have hden_arg_pos : 0 < (z_o / z_α) ^ 2 - 1 := pos_div_ratio_sq_sub_one_pos hzα hlt
  set s := Real.sqrt ((z_o / z_α) ^ 2 - 1)
  have hs_pos : 0 < s := Real.sqrt_pos.mpr hden_arg_pos
  have hs_sq : s ^ 2 = (z_o / z_α) ^ 2 - 1 := Real.sq_sqrt (le_of_lt hden_arg_pos)
  have htau_pos : 0 < heldTauS σ z_o z_α := div_pos hσ hs_pos
  have hzo_pos : 0 < z_o := lt_trans hzα hlt
  have hneut : posteriorZ z_o σ (heldTauS σ z_o z_α) = z_α := by
    have hs_ne : s ≠ 0 := ne_of_gt hs_pos
    have hz_ne : z_α ≠ 0 := ne_of_gt hzα
    have hnum_arg : σ ^ 2 + (heldTauS σ z_o z_α) ^ 2 = (σ * (z_o / z_α) / s) ^ 2 := by
      have htau_sq' : (heldTauS σ z_o z_α) ^ 2 = σ ^ 2 / s ^ 2 := by
        rw [heldTauS, div_pow]
      rw [htau_sq']
      have hcl : s ^ 2 * z_α ^ 2 + z_α ^ 2 = z_o ^ 2 := by
        have hpart : s ^ 2 * z_α ^ 2 = z_o ^ 2 - z_α ^ 2 := by
          calc
            s ^ 2 * z_α ^ 2 = ((z_o / z_α) ^ 2 - 1) * z_α ^ 2 := by rw [hs_sq]
            _ = z_o ^ 2 - z_α ^ 2 := by field_simp [hz_ne]
        linarith
      field_simp [hs_ne, hz_ne]
      linarith [hcl]
    have hpos_inner : 0 ≤ σ * (z_o / z_α) / s := by positivity
    simp only [posteriorZ]
    rw [hnum_arg, Real.sqrt_sq hpos_inner]
    have hrr : Real.sqrt ((z_o / z_α) ^ 2 - 1) = s := rfl
    simp only [heldTauS, hrr]
    have hσ_ne : σ ≠ 0 := ne_of_gt hσ
    have hzo_ne : z_o ≠ 0 := ne_of_gt hzo_pos
    field_simp [hs_ne, hσ_ne, hzo_ne, hz_ne]
  refine ⟨htau_pos, hneut, ?_⟩
  intro τ hτ
  have hu_pos : 0 < Real.sqrt (σ ^ 2 + τ ^ 2) :=
    Real.sqrt_pos.mpr (by positivity)
  have hu_sq : (Real.sqrt (σ ^ 2 + τ ^ 2)) ^ 2 = σ ^ 2 + τ ^ 2 :=
    Real.sq_sqrt (by positivity)
  have hz_ne : z_α ≠ 0 := ne_of_gt hzα
  have htau_sq : (heldTauS σ z_o z_α) ^ 2 = σ ^ 2 / ((z_o / z_α) ^ 2 - 1) := by
    rw [heldTauS, div_pow, Real.sq_sqrt (le_of_lt hden_arg_pos)]
  have hdiff_pos : 0 < z_o ^ 2 - z_α ^ 2 := by nlinarith
  have hquad : ∀ a b : ℝ, 0 < a → 0 < b →
      (z_α * Real.sqrt (σ ^ 2 + τ ^ 2) ≤ z_o * τ ↔ heldTauS σ z_o z_α ≤ τ) ∧
      (z_α * Real.sqrt (σ ^ 2 + τ ^ 2) < z_o * τ ↔ heldTauS σ z_o z_α < τ) := by
    intro a b _ _
    have h1 : 0 < z_α * Real.sqrt (σ ^ 2 + τ ^ 2) := mul_pos hzα hu_pos
    have h2 : 0 < z_o * τ := mul_pos hzo_pos hτ
    constructor
    · rw [← pos_sq_iff_le h1 h2, ← pos_sq_iff_le htau_pos hτ, htau_sq]
      have hmul1 : (z_α * Real.sqrt (σ ^ 2 + τ ^ 2)) ^ 2 = z_α ^ 2 * (σ ^ 2 + τ ^ 2) := by
        rw [mul_pow, hu_sq]
      have hmul2 : (z_o * τ) ^ 2 = z_o ^ 2 * τ ^ 2 := by ring
      rw [hmul1, hmul2, div_le_iff₀ hden_arg_pos]
      have hident :
          ((z_o / z_α) ^ 2 - 1) * z_α ^ 2 = z_o ^ 2 - z_α ^ 2 := by
        field_simp [hz_ne]
      constructor
      · intro h
        have hstep : z_α ^ 2 * σ ^ 2 ≤ (z_o ^ 2 - z_α ^ 2) * τ ^ 2 := by linarith
        nlinarith [hident]
      · intro h
        nlinarith [hident]
    · rw [← pos_sq_iff_lt h1 h2, ← pos_sq_iff_lt htau_pos hτ, htau_sq]
      have hmul1 : (z_α * Real.sqrt (σ ^ 2 + τ ^ 2)) ^ 2 = z_α ^ 2 * (σ ^ 2 + τ ^ 2) := by
        rw [mul_pow, hu_sq]
      have hmul2 : (z_o * τ) ^ 2 = z_o ^ 2 * τ ^ 2 := by ring
      rw [hmul1, hmul2, div_lt_iff₀ hden_arg_pos]
      have hident :
          ((z_o / z_α) ^ 2 - 1) * z_α ^ 2 = z_o ^ 2 - z_α ^ 2 := by
        field_simp [hz_ne]
      constructor
      · intro h
        have hstep : z_α ^ 2 * σ ^ 2 < (z_o ^ 2 - z_α ^ 2) * τ ^ 2 := by linarith
        nlinarith [hident]
      · intro h
        nlinarith [hident]
  have hq := hquad (heldTauS σ z_o z_α) τ htau_pos hτ
  simp only [posteriorZ]
  rw [le_div_iff₀ hu_pos, lt_div_iff₀ hu_pos]
  exact hq

/-- **Step 50, Theorem 4 (Skunk ∅ Unfalsifiability & Daimon ✠ Uncalibrated Walls)**:
Bans uncalibrated Daimons (`fdrCap < nullFdr`), proves strict monotonicity of `posteriorZ` in `τ > 0`,
and proves that any overly stubby Skunk prior (`τ ≤ heldTauS σ zBench zAlpha`) fails Wall 2. -/
theorem step50_skunk_unfalsifiable_and_daimon_uncalibrated_walls
    {ι : Type*} {d : ℕ} (T : ι → ι → Matrix (Fin d) (Fin d) ℝ) :
    (∀ τ nullFdr fdrCap σ zBench zAlpha : ℝ,
      fdrCap < nullFdr → ¬ IsFairSkeptic3Wall τ nullFdr fdrCap σ zBench zAlpha T) ∧
    (∀ z_o σ τ₁ τ₂ : ℝ, 0 < z_o → 0 < σ → 0 < τ₁ → τ₁ < τ₂ →
      posteriorZ z_o σ τ₁ < posteriorZ z_o σ τ₂) ∧
    (∀ τ nullFdr fdrCap σ zBench zAlpha : ℝ,
      0 < σ → 0 < zAlpha → zAlpha < zBench → 0 < τ → τ ≤ heldTauS σ zBench zAlpha →
      ¬ IsFairSkeptic3Wall τ nullFdr fdrCap σ zBench zAlpha T) := by
  refine ⟨?_, ?_, ?_⟩
  · intro τ nullFdr fdrCap σ zBench zAlpha hfdr hfair
    exact (not_le_of_gt hfdr) hfair.1
  · intro z_o σ τ₁ τ₂ hzo hσ hτ₁ hlt
    have hτ₂ : 0 < τ₂ := lt_trans hτ₁ hlt
    have hu₁ : 0 < Real.sqrt (σ ^ 2 + τ₁ ^ 2) := Real.sqrt_pos.mpr (by positivity)
    have hu₂ : 0 < Real.sqrt (σ ^ 2 + τ₂ ^ 2) := Real.sqrt_pos.mpr (by positivity)
    simp only [posteriorZ]
    rw [div_lt_div_iff₀ hu₁ hu₂]
    have hL : 0 < z_o * τ₁ * Real.sqrt (σ ^ 2 + τ₂ ^ 2) := by positivity
    have hR : 0 < z_o * τ₂ * Real.sqrt (σ ^ 2 + τ₁ ^ 2) := by positivity
    rw [← pos_sq_iff_lt hL hR]
    have hs₁ : (Real.sqrt (σ ^ 2 + τ₁ ^ 2)) ^ 2 = σ ^ 2 + τ₁ ^ 2 := Real.sq_sqrt (by positivity)
    have hs₂ : (Real.sqrt (σ ^ 2 + τ₂ ^ 2)) ^ 2 = σ ^ 2 + τ₂ ^ 2 := Real.sq_sqrt (by positivity)
    have he1 : (z_o * τ₁ * Real.sqrt (σ ^ 2 + τ₂ ^ 2)) ^ 2 =
        z_o ^ 2 * τ₁ ^ 2 * (σ ^ 2 + τ₂ ^ 2) := by
      rw [mul_pow, hs₂]; ring
    have he2 : (z_o * τ₂ * Real.sqrt (σ ^ 2 + τ₁ ^ 2)) ^ 2 =
        z_o ^ 2 * τ₂ ^ 2 * (σ ^ 2 + τ₁ ^ 2) := by
      rw [mul_pow, hs₁]; ring
    rw [he1, he2]
    have hσsq : 0 < σ ^ 2 := sq_pos_of_pos hσ
    have hzosq : 0 < z_o ^ 2 := sq_pos_of_pos hzo
    have hτsq : τ₁ ^ 2 < τ₂ ^ 2 := (pos_sq_iff_lt hτ₁ hτ₂).mpr hlt
    nlinarith [mul_pos hzosq hσsq]
  · intro τ nullFdr fdrCap σ zBench zAlpha hσ hzα hlt hτ hle hfair
    have hlaw := (step50_held_reverse_bayes_galois_polarity_exact_law σ zBench zAlpha hσ hzα hlt).2.2 τ hτ
    have hlt_tau : heldTauS σ zBench zAlpha < τ := hlaw.2.mp hfair.2.2.1
    exact (not_le_of_gt hlt_tau) hle

/-- **Step 50, Theorem 5 (Wall 3: Step 48 Goomba Holonomy Bans Equivocating Skeptics)**:
Any transition frame exhibiting non-trivial holonomy `triangleHolonomy T i j k ≠ 1` has strictly
positive Frobenius holonomy defect and is expelled from `Θ_fair` (`¬ IsFairSkeptic3Wall`) even if
well-calibrated and falsifiable. Conversely, any calibrated falsifiable global speaker trivialization
belongs to `Θ_fair`. -/
theorem step50_wall3_goomba_holonomy_bans_equivocating_skeptic
    {ι : Type*} {d : ℕ} (hne : Nonempty ι)
    (T : ι → ι → Matrix (Fin d) (Fin d) ℝ) (hT : IsSymmetricOrthogonalFrame T) :
    (∀ i j k : ι, triangleHolonomy T i j k ≠ 1 →
      0 < frobNormSq (triangleHolonomy T i j k - 1) ∧
      ∀ τ nullFdr fdrCap σ zBench zAlpha : ℝ,
        ¬ IsFairSkeptic3Wall τ nullFdr fdrCap σ zBench zAlpha T) ∧
    (∀ τ nullFdr fdrCap σ zBench zAlpha : ℝ,
      nullFdr ≤ fdrCap → 0 < τ → zAlpha < posteriorZ zBench σ τ →
      (∃ g : ι → Matrix (Fin d) (Fin d) ℝ, IsGlobalSpeakerTrivialization T g) →
      IsFairSkeptic3Wall τ nullFdr fdrCap σ zBench zAlpha T) := by
  refine ⟨?_, ?_⟩
  · intro i j k hne_h
    have hobst := step48_goomba_fallacy_fallacy_holonomy_obstruction T hT i j k hne_h
    refine ⟨hobst.1, ?_⟩
    intro τ nullFdr fdrCap σ zBench zAlpha hfair
    exact hobst.2.1 hfair.2.2.2.2
  · intro τ nullFdr fdrCap σ zBench zAlpha hfdr hτ hz hsp
    have hcoc := (step48_honesty_cech_cocycle_iff_global_speaker hne T hT).mpr hsp
    exact ⟨hfdr, hτ, hz, hT, hcoc⟩

/-! ### Section 3: 4-Valued Belnap–Carroll, Provenance Attenuation & 1-Bit Cliffs (Theorems 6–8) -/

/-- **Step 50, Theorem 6 (4-Valued Belnap–Carroll Trichotomy & Positive Knightian Gap)**:
For `L ≤ U`, all four Belnap–Carroll outcomes (`RED`, `GREY`, `EMPTY`, `CONFLICT`) are pairwise
disjoint, `IsBelnapEmpty` forces a strictly positive Kosoy interval width `0 < U - L`, and any
crisp point estimate `L = U` eliminates the `EMPTY` gap. -/
theorem step50_four_valued_belnap_carroll_trichotomy_and_interval_gap
    (L U θ : ℝ) (hLU : L ≤ U) (conflict : Prop) :
    (¬ (IsBelnapRed L θ conflict ∧ IsBelnapGrey U θ conflict)) ∧
    (¬ (IsBelnapRed L θ conflict ∧ IsBelnapEmpty L U θ conflict)) ∧
    (¬ (IsBelnapGrey U θ conflict ∧ IsBelnapEmpty L U θ conflict)) ∧
    (¬ (IsBelnapRed L θ conflict ∧ IsBelnapConflict conflict)) ∧
    (¬ (IsBelnapGrey U θ conflict ∧ IsBelnapConflict conflict)) ∧
    (¬ (IsBelnapEmpty L U θ conflict ∧ IsBelnapConflict conflict)) ∧
    (IsBelnapEmpty L U θ conflict → 0 < U - L) ∧
    (L = U → ¬ IsBelnapEmpty L U θ conflict) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨hr, hg⟩; linarith [hr.2, hg.2]
  · rintro ⟨hr, he⟩; linarith [hr.2, he.2.1]
  · rintro ⟨hg, he⟩; linarith [hg.2, he.2.2]
  · rintro ⟨hr, hc⟩; exact hr.1 hc
  · rintro ⟨hg, hc⟩; exact hg.1 hc
  · rintro ⟨he, hc⟩; exact he.1 hc
  · intro he; linarith [he.2.1, he.2.2]
  · intro hEq he; linarith [he.2.1, he.2.2]

/-- **Step 50, Theorem 7 (Axis-2 Orthogonal Provenance Attenuation & Power-Prior Variance Inflation)**:
Discounting via an Axis-2 provenance factor `w = effProvenanceWeight w_m c ∈ [0, 1]` never inflates
either effect-attenuated `posteriorZ (w * z_o) σ τ` OR Ibrahim–Chen Power-Prior `powerPriorZ z_o σ τ w`,
and strictly lowers both whenever `w < 1`. -/
theorem step50_orthogonal_provenance_attenuation_monotonicity
    (w_m commitment z_o σ τ : ℝ)
    (hw0 : 0 ≤ w_m) (hw1 : w_m ≤ 1) (hc0 : 0 ≤ commitment) (hc1 : commitment ≤ 1)
    (hzo : 0 < z_o) (hσ : 0 < σ) (hτ : 0 < τ) :
    (0 ≤ effProvenanceWeight w_m commitment ∧ effProvenanceWeight w_m commitment ≤ 1) ∧
    0 ≤ posteriorZ (effProvenanceWeight w_m commitment * z_o) σ τ ∧
    posteriorZ (effProvenanceWeight w_m commitment * z_o) σ τ ≤ posteriorZ z_o σ τ ∧
    (effProvenanceWeight w_m commitment < 1 →
      posteriorZ (effProvenanceWeight w_m commitment * z_o) σ τ < posteriorZ z_o σ τ) ∧
    (0 < effProvenanceWeight w_m commitment →
      0 < powerPriorZ z_o σ τ (effProvenanceWeight w_m commitment) ∧
      powerPriorZ z_o σ τ (effProvenanceWeight w_m commitment) ≤ posteriorZ z_o σ τ ∧
      (effProvenanceWeight w_m commitment < 1 →
        powerPriorZ z_o σ τ (effProvenanceWeight w_m commitment) < posteriorZ z_o σ τ)) := by
  set w := effProvenanceWeight w_m commitment
  have hw_nn : 0 ≤ w := mul_nonneg hw0 hc0
  have hw_le : w ≤ 1 := by
    have hm : w_m * commitment ≤ 1 * commitment := mul_le_mul_of_nonneg_right hw1 hc0
    have heq : w = w_m * commitment := rfl
    linarith [hm, hc1]
  have hu_pos : 0 < Real.sqrt (σ ^ 2 + τ ^ 2) := Real.sqrt_pos.mpr (by positivity)
  have hnn : 0 ≤ posteriorZ (w * z_o) σ τ := by
    simp only [posteriorZ]
    exact div_nonneg (mul_nonneg (mul_nonneg hw_nn (le_of_lt hzo)) (le_of_lt hτ)) (le_of_lt hu_pos)
  have hle : posteriorZ (w * z_o) σ τ ≤ posteriorZ z_o σ τ := by
    simp only [posteriorZ]
    apply div_le_div_of_nonneg_right _ (le_of_lt hu_pos)
    have hmul : w * z_o ≤ 1 * z_o := mul_le_mul_of_nonneg_right hw_le (le_of_lt hzo)
    exact mul_le_mul_of_nonneg_right (by linarith) (le_of_lt hτ)
  have hlt_lin : w < 1 → posteriorZ (w * z_o) σ τ < posteriorZ z_o σ τ := by
    intro hlt
    simp only [posteriorZ]
    apply div_lt_div_of_pos_right _ hu_pos
    have hmul : w * z_o < 1 * z_o := mul_lt_mul_of_pos_right hlt hzo
    exact mul_lt_mul_of_pos_right (by linarith) hτ
  refine ⟨⟨hw_nn, hw_le⟩, hnn, hle, hlt_lin, ?_⟩
  intro hw_pos
  have hsqw_pos : 0 < Real.sqrt w := Real.sqrt_pos.mpr hw_pos
  have hden_w : 0 < Real.sqrt (σ ^ 2 + w * τ ^ 2) := Real.sqrt_pos.mpr (by positivity)
  have hpp_pos : 0 < powerPriorZ z_o σ τ w := by
    simp only [powerPriorZ]
    exact div_pos (mul_pos (mul_pos hzo hsqw_pos) hτ) hden_w
  have hL_pos : 0 < z_o * Real.sqrt w * τ * Real.sqrt (σ ^ 2 + τ ^ 2) := by positivity
  have hR_pos : 0 < z_o * τ * Real.sqrt (σ ^ 2 + w * τ ^ 2) := by positivity
  have hL_sq :
      (z_o * Real.sqrt w * τ * Real.sqrt (σ ^ 2 + τ ^ 2)) ^ 2 =
        z_o ^ 2 * τ ^ 2 * w * (σ ^ 2 + τ ^ 2) := by
    have hs1 : (Real.sqrt w) ^ 2 = w := Real.sq_sqrt (le_of_lt hw_pos)
    have hs2 : (Real.sqrt (σ ^ 2 + τ ^ 2)) ^ 2 = σ ^ 2 + τ ^ 2 := Real.sq_sqrt (by positivity)
    calc
      (z_o * Real.sqrt w * τ * Real.sqrt (σ ^ 2 + τ ^ 2)) ^ 2
          = z_o ^ 2 * τ ^ 2 * (Real.sqrt w) ^ 2 * (Real.sqrt (σ ^ 2 + τ ^ 2)) ^ 2 := by ring
      _ = z_o ^ 2 * τ ^ 2 * w * (σ ^ 2 + τ ^ 2) := by rw [hs1, hs2]
  have hR_sq :
      (z_o * τ * Real.sqrt (σ ^ 2 + w * τ ^ 2)) ^ 2 =
        z_o ^ 2 * τ ^ 2 * (σ ^ 2 + w * τ ^ 2) := by
    have hs3 : (Real.sqrt (σ ^ 2 + w * τ ^ 2)) ^ 2 = σ ^ 2 + w * τ ^ 2 := Real.sq_sqrt (by positivity)
    calc
      (z_o * τ * Real.sqrt (σ ^ 2 + w * τ ^ 2)) ^ 2
          = z_o ^ 2 * τ ^ 2 * (Real.sqrt (σ ^ 2 + w * τ ^ 2)) ^ 2 := by ring
      _ = z_o ^ 2 * τ ^ 2 * (σ ^ 2 + w * τ ^ 2) := by rw [hs3]
  have hpp_le : powerPriorZ z_o σ τ w ≤ posteriorZ z_o σ τ := by
    simp only [powerPriorZ, posteriorZ]
    rw [div_le_div_iff₀ hden_w hu_pos, ← pos_sq_iff_le hL_pos hR_pos, hL_sq, hR_sq]
    have hgap : 0 ≤ z_o ^ 2 * τ ^ 2 * σ ^ 2 * (1 - w) := by
      have h1w : 0 ≤ 1 - w := sub_nonneg.mpr hw_le
      positivity
    linarith
  refine ⟨hpp_pos, hpp_le, ?_⟩
  intro hlt
  simp only [powerPriorZ, posteriorZ]
  rw [div_lt_div_iff₀ hden_w hu_pos, ← pos_sq_iff_lt hL_pos hR_pos, hL_sq, hR_sq]
  have hgap_pos : 0 < z_o ^ 2 * τ ^ 2 * σ ^ 2 * (1 - w) := by
    have h1w : 0 < 1 - w := sub_pos.mpr hlt
    positivity
  linarith

/-- **Step 50, Theorem 8 (Carroll 1-Bit Hamming Resolution & Fragility Cliff Certification)**:
Moving across a 1-bit Hamming neighbor in `Q_n` from an `EMPTY` gap `(L, U)`:
(a) resolving the missing predicate into `LLift` with `¬ conflictLift ∧ θ ≤ LLift` strictly lifts
lower expectation `L < LLift` and enters `IsBelnapRed`;
(b) dropping into `UDrop` with `¬ conflictDrop ∧ UDrop < θ` certifies a fragility cliff into
`IsBelnapGrey` with strictly lower upper expectation `UDrop < U`. -/
theorem step50_carroll_hamming_one_bit_resolution_and_fragility_cliff
    (L U θ LLift UDrop : ℝ) (conflict conflictLift conflictDrop : Prop)
    (hEmpty : IsBelnapEmpty L U θ conflict) :
    ((¬ conflictLift ∧ θ ≤ LLift) → IsBelnapRed LLift θ conflictLift ∧ L < LLift) ∧
    ((¬ conflictDrop ∧ UDrop < θ) → IsBelnapGrey UDrop θ conflictDrop ∧ UDrop < U) := by
  refine ⟨?_, ?_⟩
  · rintro ⟨hncLift, hθLift⟩
    exact ⟨⟨hncLift, hθLift⟩, lt_of_lt_of_le hEmpty.2.1 hθLift⟩
  · rintro ⟨hncDrop, hDropθ⟩
    exact ⟨⟨hncDrop, hDropθ⟩, lt_of_lt_of_le hDropθ hEmpty.2.2⟩

/-! ### Section 4: Unified Synthesis & `(3, 4, 5)` Pythagorean Certificate (Theorems 9–10) -/

/-- **Step 50, Theorem 9 (Complete Step 48 + Step 49 + Step 50 Infrabayesian Ludics Synthesis)**:
Combining a Step 48 honest Čech 1-cocycle frame `T`, a Step 49 contraction witness
`radiiPoly Y₀ Z₀ Z₁ Z₂ r < 0`, a **non-empty** Step 50 fair skeptic ethics `E_fair` where every member
satisfies `IsFairSkeptic3Wall`, and a uniform lower-expectation bound `θ ≤ L ≤ r a x` yields:
1. A Step 48 global speaker trivialization `IsGlobalSpeakerTrivialization T g`,
2. Strict Newton–Kantorovich contraction `contractionFactor Z₀ Z₁ Z₂ r ∈ [0, 1)`,
3. Non-vacuous Infrabayesian survival `a ∈ polarLeft C θ E_fair`, `IsBelnapRed L θ False`, and an
   inhabited 3-wall honest witness `x ∈ E_fair` with `θ ≤ C.r a x`, and
4. Sweetbrier Box `□` Axiom K and zero-holonomy preservation. -/
theorem step50_complete_egoepla_and_infrabayesian_ludics_synthesis
    {ι A X : Type*} {d : ℕ} (hne : Nonempty ι)
    (T : ι → ι → Matrix (Fin d) (Fin d) ℝ) (hT : IsSymmetricOrthogonalFrame T)
    (hcoc : IsCech1Cocycle T)
    (Y0 Z0 Z1 Z2 r : ℝ)
    (hY : 0 ≤ Y0) (hZ0 : 0 ≤ Z0) (hZ1 : 0 ≤ Z1) (hZ2 : 0 < Z2) (hr : 0 < r)
    (hp : radiiPoly Y0 Z0 Z1 Z2 r < 0) (hleft : 2 * Z2 * r < 1 - Z0 - Z1)
    (C : WeightedChuSpace A X) (E_fair : Set X) (hE_ne : E_fair.Nonempty)
    (tauF nullFdrF : X → ℝ) (fdrCap σF zBench zAlpha : ℝ)
    (frameF : X → ι → ι → Matrix (Fin d) (Fin d) ℝ)
    (hE_fair : ∀ x ∈ E_fair, IsFairSkeptic3Wall (tauF x) (nullFdrF x) fdrCap σF zBench zAlpha (frameF x))
    (a : A) (L θ : ℝ)
    (hBound : ∀ x ∈ E_fair, L ≤ C.r a x) (hRed : IsBelnapRed L θ False)
    (Guard P Q : Prop) :
    (∃ g : ι → Matrix (Fin d) (Fin d) ℝ, IsGlobalSpeakerTrivialization T g) ∧
    (0 ≤ contractionFactor Z0 Z1 Z2 r ∧ contractionFactor Z0 Z1 Z2 r < 1) ∧
    (a ∈ polarLeft C θ E_fair ∧ IsBelnapRed L θ False ∧
      ∃ x ∈ E_fair, IsFairSkeptic3Wall (tauF x) (nullFdrF x) fdrCap σF zBench zAlpha (frameF x) ∧ θ ≤ C.r a x) ∧
    ((SweetbrierBox Guard (P → Q) → SweetbrierBox Guard P → SweetbrierBox Guard Q) ∧
      ∀ i j k : ι, SweetbrierBox Guard (triangleHolonomy T i j k = 1)) := by
  have hsp := (step48_honesty_cech_cocycle_iff_global_speaker hne T hT).mp hcoc
  have hnk := (step49_radii_polynomial_banach_contraction_bound Y0 Z0 Z1 Z2 r
    hY hZ0 hZ1 hZ2 hr hp hleft).1
  have hsurv : a ∈ polarLeft C θ E_fair :=
    (step50_infrabayesian_minimax_survival_and_honest_unproof_duality C θ).2.1 E_fair a L hBound hRed.2
  rcases hE_ne with ⟨x0, hx0⟩
  have hx0_fair := hE_fair x0 hx0
  have hx0_score : θ ≤ C.r a x0 := hsurv x0 hx0
  have hbox := step48_sweetbrier_box_axiom_k_and_product_sobriety Guard P Q T
  refine ⟨hsp, hnk, ⟨hsurv, hRed, ⟨x0, hx0, hx0_fair, hx0_score⟩⟩, ⟨hbox.1, ?_⟩⟩
  intro i j k
  exact hbox.2.2.2.2 (fun _ => hT) (fun _ => hcoc) i j k

/-- **Step 50, Theorem 10 (Explicit `(3, 4, 5)` Pythagorean Reverse-Bayes & Goomba Witness Certificate)**:
Verifies exact closed-form rational witnesses:
- Held's Reverse-Bayes threshold at `σ = 1, z_o = 5/2, z_α = 2` equals `4/3` with `posteriorZ = 2`;
- Skunk `τ = 1/3` against benchmark `zBench = 6` fails Wall 2 (`posteriorZ < 2`);
- Calibrated falsifiable identity frame `τ = 1, nullFdr = 1/50, fdrCap = 1/20, zBench = 6` satisfies
  `IsFairSkeptic3Wall`, while Step 48's `goombaTriangle` at the identical parameters FAILS Wall 3. -/
theorem step50_explicit_three_wall_casuistry_and_goomba_certificate :
    heldTauS 1 (5 / 2) 2 = 4 / 3 ∧
    posteriorZ (5 / 2) 1 (4 / 3) = 2 ∧
    posteriorZ 6 1 (1 / 3) < 2 ∧
    IsFairSkeptic3Wall (1 : ℝ) (1 / 50) (1 / 20) 1 6 2
      (fun _ _ : Fin 3 => (1 : Matrix (Fin 3) (Fin 3) ℝ)) ∧
    ¬ IsFairSkeptic3Wall (1 : ℝ) (1 / 50) (1 / 20) 1 6 2 goombaTriangle := by
  have hsq916 : Real.sqrt ((5 / 2 / 2 : ℝ) ^ 2 - 1) = 3 / 4 := by
    rw [show ((5 / 2 / 2 : ℝ) ^ 2 - 1) = (3 / 4 : ℝ) ^ 2 by norm_num]
    exact Real.sqrt_sq (by norm_num)
  have htau : heldTauS 1 (5 / 2) 2 = 4 / 3 := by
    simp only [heldTauS, hsq916]
    norm_num
  have hpost := (step50_held_reverse_bayes_galois_polarity_exact_law
    1 (5 / 2) 2 (by norm_num) (by norm_num) (by norm_num)).2.1
  rw [htau] at hpost
  have hskunk : posteriorZ 6 1 (1 / 3) < 2 := by
    simp only [posteriorZ]
    have hlt : (6 * (1 / 3) : ℝ) < 2 * Real.sqrt (1 ^ 2 + (1 / 3) ^ 2) := by
      have harg : (1 : ℝ) < 1 ^ 2 + (1 / 3) ^ 2 := by norm_num
      have hsq1 : (1 : ℝ) < Real.sqrt (1 ^ 2 + (1 / 3) ^ 2) := by
        calc
          (1 : ℝ) = Real.sqrt 1 := Real.sqrt_one.symm
          _ < Real.sqrt (1 ^ 2 + (1 / 3) ^ 2) := Real.sqrt_lt_sqrt (by norm_num) harg
      linarith
    exact (div_lt_iff₀ (Real.sqrt_pos.mpr (by positivity))).mpr hlt
  have hhon_post : 2 < posteriorZ 6 1 1 := by
    simp only [posteriorZ]
    have harg : (1 ^ 2 + (1 : ℝ) ^ 2) < 3 ^ 2 := by norm_num
    have hs2 : Real.sqrt (1 ^ 2 + (1 : ℝ) ^ 2) < 3 :=
      (Real.sqrt_lt' (by norm_num)).mpr harg
    have hmul : 2 * Real.sqrt (1 ^ 2 + (1 : ℝ) ^ 2) < 6 * 1 := by linarith
    exact (lt_div_iff₀ (Real.sqrt_pos.mpr (by positivity))).mpr hmul
  have hid_frame : IsSymmetricOrthogonalFrame (fun _ _ : Fin 3 => (1 : Matrix (Fin 3) (Fin 3) ℝ)) := by
    refine ⟨?_, ?_, ?_⟩
    · intro _ _
      simp [IsOrthogonalTwoSided]
    · intro _
      rfl
    · intro _ _
      simp
  have hid_coc : IsCech1Cocycle (fun _ _ : Fin 3 => (1 : Matrix (Fin 3) (Fin 3) ℝ)) := by
    intro _ _ _
    simp
  have hfair_id :
      IsFairSkeptic3Wall (1 : ℝ) (1 / 50) (1 / 20) 1 6 2
        (fun _ _ : Fin 3 => (1 : Matrix (Fin 3) (Fin 3) ℝ)) :=
    ⟨by norm_num, by norm_num, hhon_post, hid_frame, hid_coc⟩
  have hnot_goomba :
      ¬ IsFairSkeptic3Wall (1 : ℝ) (1 / 50) (1 / 20) 1 6 2 goombaTriangle := by
    intro hfair
    exact step48_explicit_honesty_and_goomba_certificate.2.2.2.2.2.1.1 hfair.2.2.2.2
  exact ⟨htau, hpost, hskunk, hfair_id, hnot_goomba⟩

end NavierStokesContinuum
