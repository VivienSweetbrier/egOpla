module

public import Mathlib.Order.WellQuasiOrder
public import NavierStokesContinuum.PhaseDispersionSplittingAndHilbertCoherenceObstruction

/-!
# Step 42 (`NavierStokesContinuum.WellQuasiOrderMinorRecurrenceAndAntiMutationObstruction`)
Robertson–Seymour Well-Quasi-Order (`WQO`) Minor Recurrence, Finite Forbidden-Minor
Basis, Closed Subcubic Reeb-Graph Profiles, and the Anti-Mutation Obstruction for
3D Navier–Stokes Vortex Cobordisms:

1. **Abstract WQO Anti-Mutation & Forbidden-Minor Basis (Theorems 1–3)**:
   - `step42_wqo_kills_forever_mutating_antichains_and_forces_recurrence`
     (no infinite anti-recurring sequence `G : ℕ → τ` exists under any WQO minor relation;
     every trajectory contains an infinite ascending minor chain `G(g m) ≤ G(g n)`);
   - `step42_finite_forbidden_minor_basis_theorem`
     (every minor-closed class `P` is characterized by a **finite** antichain of minimal
     forbidden minors, generalizing Kuratowski's `{K_5, K_{3,3}}` and the `7` Petersen
     linkless-embedding obstructions);
   - `step42_strict_minor_descent_well_founded_and_forbidden_burn_cap`
     (well-foundedness of strict minor descent `<`).
2. **Subcubic Vortex Cobordisms & Petersen Family (Theorems 4–6)**:
   - `step42_product_wqo_topology_times_circulation_profiles`
     (unconditional Dickson WQO on `SubcubicProfile := Fin 4 → ℕ` and product WQO
     `τ × SubcubicProfile` combining topological minors with discrete vertex counts);
   - `step42_subcubic_handshaking_and_pair_of_pants_euler_identity`
     (`twiceEdges p = 0·p₀ + 1·p₁ + 2·p₂ + 3·p₃`; for closed cobordisms `p₁ = 0`,
     `Even (twiceEdges p) ↔ Even (p 3)` — pair-of-pants trivalent saddles come in pairs);
   - `step42_petersen_delta_y_edge_invariance_and_cubic_witness`
     (`(6 + k, 15)` edge-count invariance across all `7` Petersen-family `Δ–Y` graphs,
     reaching the purely 3-regular Petersen graph `(10, 15)` at `k = 4`).
3. **WQO × Step 40/41 Arrest Bridge & Complete Dichotomy (Theorems 7–10)**:
   - `step42_wqo_recurrence_forces_circulation_arrest_under_subcritical_recurrence`;
   - `step42_wqo_recurrence_plus_pds_blocks_blowup`
     (WQO minor recurrence + Step 41 `PDS` dispersion forces Reynolds below every `reCrit > 0`);
   - `step42_complete_wqo_vs_supercritical_recurrence_dichotomy`
     (killing forever-mutating chaos unconditionally and isolating persistent amplification
     along an infinite minor-recurring chain `G(g m) ≤ G(g n)` as the sole escape hatch);
   - `step42_explicit_wqo_subcubic_and_petersen_certificate`.

`probabilistic_structural` (standard Lean classical axioms `[propext, Classical.choice, Quot.sound]`
only; 0 `sorryAx`, 0 custom axioms; bridging continuous 3D PDE evolution canonically to a
subcubic graph minor chain satisfying circulation contraction / `PDS` as `ν → 0` remains the open
Clay Millennium Problem).
-/

@[expose] public section

noncomputable section

open scoped ENNReal

namespace NavierStokesContinuum

/-! ### Public Definitions (7) -/

/-- A class `P : Set τ` is minor-closed under `minor` if downward-closed (`minor x y → y ∈ P → x ∈ P`). -/
def MinorClosed {τ : Type*} (minor : τ → τ → Prop) (P : Set τ) : Prop :=
  ∀ x y : τ, minor x y → y ∈ P → x ∈ P

/-- Minimal forbidden obstructions for `P`: elements outside `P` whose every strict sub-minor is in `P`. -/
def MinimalObstructions {τ : Type*} (minor : τ → τ → Prop) (P : Set τ) : Set τ :=
  {x | x ∉ P ∧ ∀ y : τ, minor y x → ¬ minor x y → y ∈ P}

/-- A trajectory `G : ℕ → τ` is forever-mutating (anti-recurring) if no earlier state is ever a minor of a later one. -/
def IsAntiRecurring {τ : Type*} (minor : τ → τ → Prop) (G : ℕ → τ) : Prop :=
  ∀ i j : ℕ, i < j → ¬ minor (G i) (G j)

/-- Vertex-degree census `(v₀, v₁, v₂, v₃)` of a subcubic (degree `≤ 3`) Reeb / cobordism graph. -/
abbrev SubcubicProfile := Fin 4 → ℕ

/-- Total vertex count `v₀ + v₁ + v₂ + v₃`. -/
def SubcubicProfile.totalVertices (p : SubcubicProfile) : ℕ :=
  p 0 + p 1 + p 2 + p 3

/-- Handshaking sum `∑ d_v = v₁ + 2 v₂ + 3 v₃` (`= 2 |E|`). -/
def SubcubicProfile.twiceEdges (p : SubcubicProfile) : ℕ :=
  p 1 + 2 * p 2 + 3 * p 3

/-- Single `Δ → Y` topological swap step on `(V, E)` adding 1 degree-3 vertex while preserving edges. -/
def deltaYStep (ve : ℕ × ℕ) : ℕ × ℕ :=
  (ve.1 + 1, ve.2)

/-! ### Flagship Theorems (10) -/

/-- **Theorem 1 — WQO Kills Forever-Mutating Chaos & Forces Minor Recurrence**:
over any preordered well-quasi-ordered topological state space `(τ, minor)`:
1. No forever-mutating sequence `IsAntiRecurring minor G` exists;
2. Every sequence `G : ℕ → τ` contains a recurring minor pair `i < j` with `minor (G i) (G j)`;
3. Every sequence `G : ℕ → τ` admits an infinite ascending minor chain `g : ℕ ↪o ℕ` with
   `∀ m ≤ n, minor (G (g m)) (G (g n))`. -/
theorem step42_wqo_kills_forever_mutating_antichains_and_forces_recurrence
    {τ : Type*} (minor : τ → τ → Prop) [IsPreorder τ minor] (hwqo : WellQuasiOrdered minor) :
    (¬ ∃ G : ℕ → τ, IsAntiRecurring minor G) ∧
    (∀ G : ℕ → τ, ∃ i j : ℕ, i < j ∧ minor (G i) (G j)) ∧
    (∀ G : ℕ → τ, ∃ g : ℕ ↪o ℕ, ∀ m n : ℕ, m ≤ n → minor (G (g m)) (G (g n))) := by
  have hpair : ∀ G : ℕ → τ, ∃ i j : ℕ, i < j ∧ minor (G i) (G j) := hwqo
  have hno : ¬ ∃ G : ℕ → τ, IsAntiRecurring minor G := by
    rintro ⟨G, hanti⟩
    obtain ⟨i, j, hij, hmin⟩ := hpair G
    exact hanti i j hij hmin
  have hchain : ∀ G : ℕ → τ, ∃ g : ℕ ↪o ℕ, ∀ m n : ℕ, m ≤ n → minor (G (g m)) (G (g n)) :=
    fun G => hwqo.exists_monotone_subseq G
  exact ⟨hno, hpair, hchain⟩

/-- **Theorem 2 — Abstract Robertson–Seymour Finite Forbidden-Minor Basis Theorem**:
for any WQO partial order `(τ, ≤)` and any minor-closed class `P : Set τ`:
1. `MinimalObstructions (· ≤ ·) P` is an antichain;
2. `MinimalObstructions (· ≤ ·) P` is **finite** (generalizing Kuratowski's `2` planar and
   Petersen's `7` linkless forbidden minors);
3. Membership characterization: `x ∈ P ↔ ∀ m ∈ MinimalObstructions (· ≤ ·) P, ¬ m ≤ x`. -/
theorem step42_finite_forbidden_minor_basis_theorem
    {τ : Type*} [PartialOrder τ] [WellQuasiOrderedLE τ]
    (P : Set τ) (hclosed : MinorClosed (· ≤ ·) P) :
    IsAntichain (· ≤ ·) (MinimalObstructions (· ≤ ·) P) ∧
    (MinimalObstructions (· ≤ ·) P).Finite ∧
    (∀ x : τ, x ∈ P ↔ ∀ m ∈ MinimalObstructions (· ≤ ·) P, ¬ m ≤ x) := by
  have hanti : IsAntichain (· ≤ ·) (MinimalObstructions (· ≤ ·) P) := by
    intro x hx y hy hxy hle
    have hnot_yx : ¬ y ≤ x := fun hyx => hxy (le_antisymm hle hyx)
    have hxP : x ∈ P := hy.2 x hle hnot_yx
    exact hx.1 hxP
  have hfin : (MinimalObstructions (· ≤ ·) P).Finite :=
    WellQuasiOrderedLE.finite_of_isAntichain hanti
  have hiff : ∀ x : τ, x ∈ P ↔ ∀ m ∈ MinimalObstructions (· ≤ ·) P, ¬ m ≤ x := by
    intro x
    constructor
    · intro hxP m hm hmle
      exact hm.1 (hclosed m x hmle hxP)
    · intro hforb
      by_contra hxnot
      have hmin_reach : ∀ z : τ, z ∉ P → ∃ m ∈ MinimalObstructions (· ≤ ·) P, m ≤ z := by
        intro z
        induction z using (WellQuasiOrderedLE.to_wellFoundedLT (α := τ)).induction with
        | ind z ih =>
          intro hznot
          by_cases hbelow : ∀ y : τ, y ≤ z → ¬ z ≤ y → y ∈ P
          · exact ⟨z, ⟨hznot, hbelow⟩, le_rfl⟩
          · push Not at hbelow
            obtain ⟨y, hyz, hnot_zy, hynot⟩ := hbelow
            have hlt : y < z := lt_of_le_not_ge hyz hnot_zy
            obtain ⟨m, hm, hmy⟩ := ih y hlt hynot
            exact ⟨m, hm, le_trans hmy hyz⟩
      obtain ⟨m, hm, hmx⟩ := hmin_reach x hxnot
      exact hforb m hm hmx
  exact ⟨hanti, hfin, hiff⟩

/-- **Theorem 3 — Strict Minor Descent Well-Foundedness & Forbidden-Burn Cap**:
in any WQO partial order `(τ, ≤)`, strict minor simplification `(· < ·)` is well-founded, so no
infinite descending chain of simpler/unlinked skeletons exists. -/
theorem step42_strict_minor_descent_well_founded_and_forbidden_burn_cap
    {τ : Type*} [PartialOrder τ] [WellQuasiOrderedLE τ] :
    WellFounded ((· < ·) : τ → τ → Prop) ∧
    (¬ ∃ G : ℕ → τ, ∀ n : ℕ, G (n + 1) < G n) ∧
    (∀ G : ℕ → τ, ∃ N : ℕ, ¬ G (N + 1) < G N) := by
  have hwf : WellFounded ((· < ·) : τ → τ → Prop) :=
    WellQuasiOrderedLE.to_wellFoundedLT (α := τ)
  have hno : ¬ ∃ G : ℕ → τ, ∀ n : ℕ, G (n + 1) < G n := by
    rintro ⟨G, hdesc⟩
    have haux : ∀ (x : τ) (n : ℕ), G n = x → False := by
      intro x
      induction x using hwf.induction with
      | h x ih =>
        intro n hn
        have hlt : G (n + 1) < x := by
          rw [← hn]
          exact hdesc n
        exact ih (G (n + 1)) hlt (n + 1) rfl
    exact haux (G 0) 0 rfl
  have hex : ∀ G : ℕ → τ, ∃ N : ℕ, ¬ G (N + 1) < G N := by
    intro G
    by_contra hnot
    push Not at hnot
    exact hno ⟨G, hnot⟩
  exact ⟨hwf, hno, hex⟩

/-- **Theorem 4 — Unconditional Dickson WQO on Subcubic Profiles & Product `(τ × SubcubicProfile)`**:
1. Pointwise order on `SubcubicProfile := Fin 4 → ℕ` is unconditionally well-quasi-ordered;
2. Combining any WQO topological minor `(τ, minor)` with `SubcubicProfile` yields a joint WQO
   over `(topology, subcubic_degree_census)`. -/
theorem step42_product_wqo_topology_times_circulation_profiles
    {τ : Type*} (minor : τ → τ → Prop) [IsPreorder τ minor] (hwqo : WellQuasiOrdered minor) :
    WellQuasiOrdered (fun p q : SubcubicProfile => ∀ i : Fin 4, p i ≤ q i) ∧
    WellQuasiOrdered (fun a b : τ × SubcubicProfile =>
      minor a.1 b.1 ∧ ∀ i : Fin 4, a.2 i ≤ b.2 i) := by
  have hnat : WellQuasiOrdered (fun a b : ℕ => a ≤ b) := wellQuasiOrdered_le
  have hprof : WellQuasiOrdered (fun p q : SubcubicProfile => ∀ i : Fin 4, p i ≤ q i) :=
    WellQuasiOrdered.pi fun _ => hnat
  have hprod : WellQuasiOrdered (fun a b : τ × SubcubicProfile =>
      minor a.1 b.1 ∧ ∀ i : Fin 4, a.2 i ≤ b.2 i) :=
    WellQuasiOrdered.prod hwqo hprof
  exact ⟨hprof, hprod⟩

/-- **Theorem 5 — Subcubic Handshaking Law & Closed Pair-of-Pants Saddle Parity**:
for any `p : SubcubicProfile`:
1. `twiceEdges p = 0 * p 0 + 1 * p 1 + 2 * p 2 + 3 * p 3`;
2. `Even (twiceEdges p) ↔ Even (p 1 + p 3)`;
3. For any closed vortex cobordism (`p 1 = 0`, no loose endpoints), `Even (twiceEdges p) ↔ Even (p 3)`,
   forcing degree-3 pair-of-pants junctions to occur in pairs. -/
theorem step42_subcubic_handshaking_and_pair_of_pants_euler_identity
    (p : SubcubicProfile) :
    p.twiceEdges = 0 * p 0 + 1 * p 1 + 2 * p 2 + 3 * p 3 ∧
    (Even p.twiceEdges ↔ Even (p 1 + p 3)) ∧
    (p 1 = 0 → (Even p.twiceEdges ↔ Even (p 3))) := by
  have hid : p.twiceEdges = 0 * p 0 + 1 * p 1 + 2 * p 2 + 3 * p 3 := by
    unfold SubcubicProfile.twiceEdges
    ring
  have hev : Even p.twiceEdges ↔ Even (p 1 + p 3) := by
    have hsplit : p.twiceEdges = (p 1 + p 3) + 2 * (p 2 + p 3) := by
      unfold SubcubicProfile.twiceEdges
      ring
    rw [hsplit]
    simp [Nat.even_add]
  have hclosed : p 1 = 0 → (Even p.twiceEdges ↔ Even (p 3)) := by
    intro hp1
    rw [hev, hp1, zero_add]
  exact ⟨hid, hev, hclosed⟩

/-- **Theorem 6 — Petersen Family `Δ–Y` Edge Invariance & Pure Cubic Endpoint**:
starting from `K_6 = (6, 15)` vertices and edges, iterating `k` `Δ–Y` steps gives `(6 + k, 15)`
with constant edge count `15`; at `k = 4` (the Petersen graph), `(10, 15)` satisfies exact
3-regular handshaking `2 * 15 = 3 * 10`. -/
theorem step42_petersen_delta_y_edge_invariance_and_cubic_witness :
    (∀ k : ℕ, (deltaYStep^[k] (6, 15)) = (6 + k, 15)) ∧
    ((deltaYStep^[4] (6, 15)) = (10, 15) ∧ 2 * 15 = 3 * 10) := by
  have hiter : ∀ k : ℕ, (deltaYStep^[k] (6, 15)) = (6 + k, 15) := by
    intro k
    induction k with
    | zero => simp
    | succ k ih =>
      rw [Function.iterate_succ_apply', ih]
      unfold deltaYStep
      dsimp
      rw [Nat.add_assoc]
  have hpet : (deltaYStep^[4] (6, 15)) = (10, 15) ∧ 2 * 15 = 3 * 10 := by
    refine ⟨?_, by norm_num⟩
    rw [hiter 4]
  exact ⟨hiter, hpet⟩

/-- **Theorem 7 — WQO Minor Recurrence + Subcritical Circulation Contraction Forces Arrest**:
whenever a WQO sequence `G : ℕ → τ` contracts circulation (`Γ_j ≤ c Γ_i`, `c < 1`) across every
recurring minor `i < j ∧ minor (G i) (G j)`, there exists an infinite ascending minor chain `g : ℕ ↪o ℕ`
along which `Re_Γ(Γ_{g k}, ν)` drops strictly below every threshold `reCrit > 0`. -/
theorem step42_wqo_recurrence_forces_circulation_arrest_under_subcritical_recurrence
    {τ : Type*} (minor : τ → τ → Prop) [IsPreorder τ minor] (hwqo : WellQuasiOrdered minor)
    (G : ℕ → τ) (L E : ℕ → ℝ) (nu c : ℝ)
    (hnu : 0 < nu)
    (hL_pos : ∀ n, 0 < L n)
    (hE_pos : ∀ n, 0 < E n)
    (hc_nn : 0 ≤ c)
    (hc_lt : c < 1)
    (hsub : ∀ i j : ℕ, i < j → minor (G i) (G j) →
      effectiveCirculation (E j) (L j) ≤ c * effectiveCirculation (E i) (L i)) :
    ∃ g : ℕ ↪o ℕ,
      (∀ m n : ℕ, m ≤ n → minor (G (g m)) (G (g n))) ∧
      (∀ reCrit : ℝ, 0 < reCrit →
        ∃ K : ℕ, ∀ k ≥ K, circulationReynolds (effectiveCirculation (E (g k)) (L (g k))) nu < reCrit) := by
  obtain ⟨g, hg_min⟩ := hwqo.exists_monotone_subseq G
  have hstep : ∀ k : ℕ,
      effectiveCirculation (E (g (k + 1))) (L (g (k + 1))) ≤
        c * effectiveCirculation (E (g k)) (L (g k)) := by
    intro k
    have hlt_idx : g k < g (k + 1) := g.strictMono (Nat.lt_succ_self k)
    have hmin_k : minor (G (g k)) (G (g (k + 1))) := hg_min k (k + 1) (Nat.le_succ k)
    exact hsub (g k) (g (k + 1)) hlt_idx hmin_k
  have harrest :=
    (step40_fluid_hydra_dichotomy_sole_surviving_escape_hatch
      (fun k => L (g k)) (fun k => E (g k)) (fun _ => 0) nu hnu
      (fun k => hL_pos (g k)) (fun k => hE_pos (g k))).2.1
      ⟨c, hc_nn, hc_lt, hstep⟩
  exact ⟨g, hg_min, harrest⟩

/-- **Theorem 8 — Joint WQO Minor Recurrence + Step 41 `PDS` Blocks Supercritical Persistence**:
combining WQO topological recurrence with uniform `PDS` dispersion (`K_tr Φ_i ≤ c < 1` whenever
`minor (G i) (G j)`) forces Reynolds below **EVERY** viscous arrest threshold `reCrit > 0`. -/
theorem step42_wqo_recurrence_plus_pds_blocks_blowup
    {τ : Type*} (minor : τ → τ → Prop) [IsPreorder τ minor] (hwqo : WellQuasiOrdered minor)
    (G : ℕ → τ) (L E Phi : ℕ → ℝ) (nu K_tr : ℝ)
    (hnu : 0 < nu)
    (_hK : 0 < K_tr)
    (hL_pos : ∀ n, 0 < L n)
    (hE_pos : ∀ n, 0 < E n)
    (_hPhi_nn : ∀ n, 0 ≤ Phi n)
    (htransfer : ∀ i j : ℕ, i < j → minor (G i) (G j) →
      effectiveCirculation (E j) (L j) ≤ K_tr * Phi i * effectiveCirculation (E i) (L i))
    (hpds_unif : ∃ c : ℝ, 0 ≤ c ∧ c < 1 ∧ ∀ i : ℕ, K_tr * Phi i ≤ c) :
    ∀ reCrit : ℝ, 0 < reCrit →
      ∃ N : ℕ, circulationReynolds (effectiveCirculation (E N) (L N)) nu < reCrit := by
  rcases hpds_unif with ⟨c, hc_nn, hc_lt, hc_bound⟩
  have hsub : ∀ i j : ℕ, i < j → minor (G i) (G j) →
      effectiveCirculation (E j) (L j) ≤ c * effectiveCirculation (E i) (L i) := by
    intro i j hij hmin
    have h1 := htransfer i j hij hmin
    have hG_nn : 0 ≤ effectiveCirculation (E i) (L i) := by
      unfold effectiveCirculation
      exact Real.sqrt_nonneg _
    have h2 : K_tr * Phi i * effectiveCirculation (E i) (L i) ≤
        c * effectiveCirculation (E i) (L i) :=
      mul_le_mul_of_nonneg_right (hc_bound i) hG_nn
    linarith
  obtain ⟨g, _, harrest⟩ :=
    step42_wqo_recurrence_forces_circulation_arrest_under_subcritical_recurrence
      minor hwqo G L E nu c hnu hL_pos hE_pos hc_nn hc_lt hsub
  intro reCrit hcrit
  obtain ⟨K, hKbound⟩ := harrest reCrit hcrit
  exact ⟨g K, hKbound K le_rfl⟩

/-- **Theorem 9 — Complete WQO vs. Supercritical Recurrence Dichotomy**:
if an infinite 3D Navier–Stokes cascade over any WQO graph-minor state space maintains
`Re_Γ(Γ_n, ν) ≥ reFloor > 0` for all `n`:
1. Forever-mutating chaos is ruled out unconditionally (`¬ IsAntiRecurring minor G`);
2. There MUST exist an infinite ascending minor chain `g : ℕ ↪o ℕ` (`∀ m ≤ n, minor (G (g m)) (G (g n))`)
   that defeats **every** contraction ratio `c ∈ [0, 1)` (`c Γ_{g k} < Γ_{g (k + 1)}`). -/
theorem step42_complete_wqo_vs_supercritical_recurrence_dichotomy
    {τ : Type*} (minor : τ → τ → Prop) [IsPreorder τ minor] (hwqo : WellQuasiOrdered minor)
    (G : ℕ → τ) (L E : ℕ → ℝ) (nu reFloor : ℝ)
    (hnu : 0 < nu)
    (hfloor : 0 < reFloor)
    (hL_pos : ∀ n, 0 < L n)
    (hE_pos : ∀ n, 0 < E n)
    (hpersist : ∀ n, reFloor ≤ circulationReynolds (effectiveCirculation (E n) (L n)) nu) :
    ¬ IsAntiRecurring minor G ∧
    ∃ g : ℕ ↪o ℕ,
      (∀ m n : ℕ, m ≤ n → minor (G (g m)) (G (g n))) ∧
      (∀ c : ℝ, 0 ≤ c → c < 1 →
        ∃ k : ℕ, c * effectiveCirculation (E (g k)) (L (g k)) <
          effectiveCirculation (E (g (k + 1))) (L (g (k + 1)))) := by
  have hno_anti : ¬ IsAntiRecurring minor G := by
    intro hanti
    exact (step42_wqo_kills_forever_mutating_antichains_and_forces_recurrence minor hwqo).1 ⟨G, hanti⟩
  obtain ⟨g, hg_min⟩ := hwqo.exists_monotone_subseq G
  refine ⟨hno_anti, g, hg_min, ?_⟩
  intro c hc_nn hc_lt
  have hres :=
    (step40_fluid_hydra_dichotomy_sole_surviving_escape_hatch
      (fun k => L (g k)) (fun k => E (g k)) (fun _ => 0) nu hnu
      (fun k => hL_pos (g k)) (fun k => hE_pos (g k))).2.2
      reFloor hfloor (fun k => hpersist (g k))
  exact hres.2 c hc_nn hc_lt

/-- **Theorem 10 — Concrete Petersen, Trefoil-Hydra Subcubic, and WQO Recurrence Witnesses**:
1. Petersen graph profile `(0, 0, 0, 10)`: `totalVertices = 10`, `twiceEdges = 30`, `Even (p 3)`;
2. Trefoil `(0, 0, 1, 0)` $\to$ 3-branch saddle `(0, 0, 3, 2)` subcubic refinement:
   `∀ i : Fin 4, p₀ i ≤ p₁ i`, `totalVertices p₁ = 5`, `twiceEdges p₁ = 12`, `Even (p₁ 3)`;
3. Every infinite sequence `G : ℕ → SubcubicProfile` has an embedding `i < j` with `∀ k, G i k ≤ G j k`. -/
theorem step42_explicit_wqo_subcubic_and_petersen_certificate :
    (let p_Pet : SubcubicProfile := fun i => if i = 3 then 10 else 0
     p_Pet.totalVertices = 10 ∧ p_Pet.twiceEdges = 30 ∧ Even (p_Pet 3)) ∧
    (let p0 : SubcubicProfile := fun i => if i = 2 then 1 else 0
     let p1 : SubcubicProfile := fun i => if i = 2 then 3 else if i = 3 then 2 else 0
     (∀ i : Fin 4, p0 i ≤ p1 i) ∧
     p0.totalVertices = 1 ∧ p0.twiceEdges = 2 ∧
     p1.totalVertices = 5 ∧ p1.twiceEdges = 12 ∧ Even (p1 3)) ∧
    (∀ G : ℕ → SubcubicProfile, ∃ i j : ℕ, i < j ∧ ∀ k : Fin 4, G i k ≤ G j k) := by
  refine ⟨?_, ?_, ?_⟩
  · dsimp only
    unfold SubcubicProfile.totalVertices SubcubicProfile.twiceEdges
    refine ⟨by norm_num, by norm_num, ?_⟩
    exact ⟨5, by norm_num⟩
  · dsimp only
    unfold SubcubicProfile.totalVertices SubcubicProfile.twiceEdges
    refine ⟨?_, by norm_num, by norm_num, by norm_num, by norm_num, ?_⟩
    · intro i
      fin_cases i <;> decide
    · exact ⟨1, by norm_num⟩
  · have hprof : WellQuasiOrdered (fun p q : SubcubicProfile => ∀ i : Fin 4, p i ≤ q i) :=
      (step42_product_wqo_topology_times_circulation_profiles
        (fun _ _ : Unit => True) (fun _ => ⟨0, 1, Nat.zero_lt_one, trivial⟩)).1
    exact hprof

end NavierStokesContinuum
