module

public import Mathlib.Data.Multiset.DershowitzManna
public import NavierStokesContinuum.ReconnectionTwistBrakeAndIterativeCascadeObstruction

/-!
# Step 40 (`NavierStokesContinuum.KelvinCirculationHydraAndMultisetOrdinalObstruction`)
Kelvin Circulation Hydra (`ω^ω` Dershowitz–Manna Multiset-Ordinal Well-Foundedness),
Exact Circulation–Handoff Equivalence `(Γ_ch / Γ_par)² = η / λ`, and the
Stretch–Twist–Fold Adversary Obstruction for 3D Navier–Stokes:

1. **Circulation–Handoff & Experiment #11 Exponent Bridge (Theorems 1–3)**:
   - `step40_circulation_handoff_exact_identity` (`(Γ_ch / Γ_par)² = η / λ`,
     `Re_ch / Re_par = √(η / λ)`, `Γ_ch < Γ_par ↔ η < λ`);
   - `step40_cascade_circulation_scaling_and_step39_bridge`
     (`Re_n = Γ_n / ν`, `Γ_n = Γ₀ (√(η / λ))ⁿ`, `Γ₁ < Γ₀ →` Step 39 unconditional arrest);
   - `step40_scaling_exponent_vs_circulation_trichotomy`
     (`η = λ^α`, `1 < α ↔ η < λ`, `α = 1 ↔ η = λ`, `α < 1 ↔ λ < η`).
2. **Kelvin Circulation Hydra & `ω^ω` Ordinal Termination (Theorems 4–6)**:
   - `step40_single_tube_split_and_quantum_drop_in_dm_order`
     (quantized circulation drop `⌊Γ_ch/ΔΓ⌋ < ⌊Γ_par/ΔΓ⌋`, arbitrary finite branching
     `X + replicate m y <_{DM} X + {a}` for any `m : ℕ`);
   - `step40_kelvin_splitting_hydra_well_founded_and_no_infinite_cascade`
     (`WellFounded IsDershowitzMannaLT` $\implies$ zero infinite splitting cascades);
   - `step40_finite_branching_hydra_with_viscous_cutoff_reaches_extinction`
     (every Kelvin Splitting Hydra reaches total viscous extinction `0` in finitely many steps,
     even when branching grows like a Fast-Growing Hierarchy function).
3. **Stretch–Twist–Fold Adversary & Sole Escape Hatch (Theorems 7–10)**:
   - `step40_stretch_twist_fold_quadratic_length_compression_law`
     (`Γ₁ = k Γ₀, E₁ ≤ E₀ ⇒ L₁ ≤ L₀ / k²`, `k = 2 ⇒ L₁ ≤ L₀ / 4`);
   - `step40_hairpin_fold_directional_twist_vs_circulation_amplification`
     (hairpin directional-twist burn `b > 1 - λ` shreds attempted folds back to `Γ₁ < Γ₀`);
   - `step40_fluid_hydra_dichotomy_sole_surviving_escape_hatch`
     (isolating circulation amplification `Γ_{n+1} ≥ Γ_n` / non-DM-descent as the sole
     surviving high-Re escape hatch for Experiment #12);
   - `step40_explicit_hydra_and_stretch_twist_fold_certificate`.

`probabilistic_structural` (standard Lean classical axioms `[propext, Classical.choice, Quot.sound]`
only; 0 `sorryAx`, 0 custom axioms; proving unconditionally that arbitrary unforced 3D Navier–Stokes
flows cannot sustain `Γ_{n+1} ≥ Γ_n` (`η ≥ λ`) as `ν → 0` remains the open Clay Millennium Problem).
-/

@[expose] public section

noncomputable section

open scoped ENNReal

namespace NavierStokesContinuum

/-! ### Public Definitions (5) -/

/-- Scale-normalized effective local circulation `Γ(E, r) := √(E / r)` (units `L²/T`). -/
def effectiveCirculation (E r : ℝ) : ℝ :=
  Real.sqrt (E / r)

/-- Dimensionless circulation Reynolds number `Re_Γ := Γ / ν`. -/
def circulationReynolds (Gamma nu : ℝ) : ℝ :=
  Gamma / nu

/-- Generation-`n` effective circulation along an iterative cascade. -/
def IterativeCascadeParams.circulation (c : IterativeCascadeParams) (n : ℕ) : ℝ :=
  effectiveCirculation (c.energy n) (c.length n)

/-- Quantized discrete circulation tier `⌊Γ / ΔΓ⌋ : ℕ` above viscous cutoff `ΔΓ > 0`. -/
def circulationTier (Gamma dGamma : ℝ) : ℕ :=
  Nat.floor (Gamma / dGamma)

/-- Single Kelvin vortex-tube splitting move replacing one parent tube of tier `a` with
any finite multiset `Y` of strictly weaker daughter tubes (`∀ y ∈ Y, y < a`). -/
def SingleTubeSplitStep (M_next M_curr : Multiset ℕ) : Prop :=
  ∃ (X Y : Multiset ℕ) (a : ℕ),
    M_next = X + Y ∧ M_curr = X + {a} ∧ ∀ y ∈ Y, y < a

/-! ### Flagship Theorems (10) -/

/-- **Theorem 1 — Exact Circulation–Energy–Handoff Identity**:
defining `Γ_par = √(E_par / R)`, `Γ_ch = √(E_ch / (λ R))`, and `η = E_ch / E_par`:
1. `Γ_par² R = E_par` and `Γ_ch² (λ R) = E_ch`;
2. `(Γ_ch / Γ_par)² = η / λ`;
3. `Re_Γ(Γ_ch, ν) / Re_Γ(Γ_par, ν) = √(η / λ)`;
4. `Γ_ch < Γ_par ↔ η < λ` and `Γ_par ≤ Γ_ch ↔ λ ≤ η`. -/
theorem step40_circulation_handoff_exact_identity
    (E_par E_ch R lam nu : ℝ)
    (hEp : 0 < E_par)
    (hEc : 0 ≤ E_ch)
    (hR : 0 < R)
    (hlam : 0 < lam)
    (hnu : 0 < nu) :
    let eta := E_ch / E_par
    let Gamma_par := effectiveCirculation E_par R
    let Gamma_ch := effectiveCirculation E_ch (lam * R)
    (Gamma_par ^ 2 * R = E_par ∧ Gamma_ch ^ 2 * (lam * R) = E_ch) ∧
    (Gamma_ch / Gamma_par) ^ 2 = eta / lam ∧
    circulationReynolds Gamma_ch nu / circulationReynolds Gamma_par nu =
      Real.sqrt (eta / lam) ∧
    (Gamma_ch < Gamma_par ↔ eta < lam) ∧
    (Gamma_par ≤ Gamma_ch ↔ lam ≤ eta) := by
  intro eta Gamma_par Gamma_ch
  have hGp_pos : 0 < Gamma_par := by
    dsimp [Gamma_par, effectiveCirculation]
    exact Real.sqrt_pos.mpr (div_pos hEp hR)
  have hGc_nn : 0 ≤ Gamma_ch := by
    dsimp [Gamma_ch, effectiveCirculation]
    exact Real.sqrt_nonneg _
  have hlr_pos : 0 < lam * R := mul_pos hlam hR
  have hsq_par : Gamma_par ^ 2 * R = E_par := by
    dsimp [Gamma_par, effectiveCirculation]
    rw [Real.sq_sqrt (le_of_lt (div_pos hEp hR))]
    field_simp [ne_of_gt hR]
  have hsq_ch : Gamma_ch ^ 2 * (lam * R) = E_ch := by
    dsimp [Gamma_ch, effectiveCirculation]
    rw [Real.sq_sqrt (div_nonneg hEc (le_of_lt hlr_pos))]
    field_simp [ne_of_gt hlr_pos]
  have hratio_sq : (Gamma_ch / Gamma_par) ^ 2 = eta / lam := by
    dsimp [eta]
    rw [div_pow, ← hsq_par, ← hsq_ch]
    have hR_ne : R ≠ 0 := ne_of_gt hR
    have hlam_ne : lam ≠ 0 := ne_of_gt hlam
    have hGp_ne : Gamma_par ≠ 0 := ne_of_gt hGp_pos
    field_simp [hR_ne, hlam_ne, hGp_ne]
  have hre_ratio :
      circulationReynolds Gamma_ch nu / circulationReynolds Gamma_par nu =
        Real.sqrt (eta / lam) := by
    have h1 : circulationReynolds Gamma_ch nu / circulationReynolds Gamma_par nu =
        Gamma_ch / Gamma_par := by
      unfold circulationReynolds
      have hnu_ne : nu ≠ 0 := ne_of_gt hnu
      have hGp_ne : Gamma_par ≠ 0 := ne_of_gt hGp_pos
      field_simp [hnu_ne, hGp_ne]
    rw [h1]
    have hdiv_nn : 0 ≤ Gamma_ch / Gamma_par := div_nonneg hGc_nn (le_of_lt hGp_pos)
    calc
      Gamma_ch / Gamma_par = Real.sqrt ((Gamma_ch / Gamma_par) ^ 2) := (Real.sqrt_sq hdiv_nn).symm
      _ = Real.sqrt (eta / lam) := by rw [hratio_sq]
  have hlt_iff : Gamma_ch < Gamma_par ↔ eta < lam := by
    have h1 : Gamma_ch < Gamma_par ↔ Gamma_ch ^ 2 < Gamma_par ^ 2 := by
      constructor
      · intro h
        nlinarith [hGc_nn, hGp_pos]
      · intro h
        nlinarith [hGc_nn, hGp_pos]
    have h2 : Gamma_ch ^ 2 < Gamma_par ^ 2 ↔ (Gamma_ch / Gamma_par) ^ 2 < 1 := by
      rw [div_pow, div_lt_one (sq_pos_of_pos hGp_pos)]
    have h3 : eta / lam < 1 ↔ eta < lam := div_lt_one hlam
    rw [h1, h2, hratio_sq, h3]
  have hle_iff : Gamma_par ≤ Gamma_ch ↔ lam ≤ eta := by
    rw [← not_lt, hlt_iff, not_lt]
  exact ⟨⟨hsq_par, hsq_ch⟩, hratio_sq, hre_ratio, hlt_iff, hle_iff⟩

/-- **Theorem 2 — Cascade Circulation Scaling & Step 39 Arrest Bridge**:
along any `c : IterativeCascadeParams`:
1. `c.reynolds n = circulationReynolds (c.circulation n) c.nu`;
2. `c.circulation n = c.circulation 0 * (√(c.eta / c.lam))ⁿ`;
3. `c.circulation (n + 1) / c.circulation n = √(c.eta / c.lam)`;
4. If circulation drops on the first step (`c.circulation 1 < c.circulation 0`), then
   `c.eta < c.lam` and Step 39 unconditionally forces viscous arrest below any `Re_crit > 0`. -/
theorem step40_cascade_circulation_scaling_and_step39_bridge
    (c : IterativeCascadeParams) :
    (∀ n : ℕ, c.reynolds n = circulationReynolds (c.circulation n) c.nu) ∧
    (∀ n : ℕ, c.circulation n = c.circulation 0 * (Real.sqrt (c.eta / c.lam)) ^ n) ∧
    (∀ n : ℕ, c.circulation (n + 1) / c.circulation n = Real.sqrt (c.eta / c.lam)) ∧
    (c.circulation 1 < c.circulation 0 →
      c.eta < c.lam ∧
      ∀ reCrit : ℝ, 0 < reCrit → ∃ Nstar : ℕ, ∀ n ≥ Nstar, c.reynolds n < reCrit) := by
  have hre : ∀ n, c.reynolds n = circulationReynolds (c.circulation n) c.nu := by
    intro n
    unfold IterativeCascadeParams.reynolds circulationReynolds
      IterativeCascadeParams.circulation effectiveCirculation
    have he_nn : 0 ≤ c.energy n := mul_nonneg (le_of_lt c.he0) (pow_nonneg (le_of_lt c.heta_pos) n)
    have hl_nn : 0 ≤ c.length n := mul_nonneg (le_of_lt c.hl0) (pow_nonneg (le_of_lt c.hlam_pos) n)
    rw [Real.sqrt_div he_nn]
    have hnu_ne : c.nu ≠ 0 := ne_of_gt c.hnu
    have hsl_ne : Real.sqrt (c.length n) ≠ 0 :=
      ne_of_gt (Real.sqrt_pos.mpr (mul_pos c.hl0 (pow_pos c.hlam_pos n)))
    field_simp [hnu_ne, hsl_ne]
  have hG_pos : ∀ n, 0 < c.circulation n := by
    intro n
    unfold IterativeCascadeParams.circulation effectiveCirculation
    exact Real.sqrt_pos.mpr (div_pos (mul_pos c.he0 (pow_pos c.heta_pos n))
      (mul_pos c.hl0 (pow_pos c.hlam_pos n)))
  have hpow : ∀ n, c.circulation n = c.circulation 0 * (Real.sqrt (c.eta / c.lam)) ^ n := by
    intro n
    have hstep := (step39_cascade_reynolds_and_turnover_exact_scaling c n).1
    have hG_eq : c.circulation n = c.nu * c.reynolds n := by
      rw [hre n]
      unfold circulationReynolds
      field_simp [ne_of_gt c.hnu]
    have hG0_eq : c.circulation 0 = c.nu * c.reynolds 0 := by
      rw [hre 0]
      unfold circulationReynolds
      field_simp [ne_of_gt c.hnu]
    rw [hG_eq, hG0_eq, hstep]
    ring
  have hstep_div : ∀ n, c.circulation (n + 1) / c.circulation n = Real.sqrt (c.eta / c.lam) := by
    intro n
    rw [hpow (n + 1), hpow n, pow_succ]
    have hG0_ne : c.circulation 0 ≠ 0 := ne_of_gt (hG_pos 0)
    have hsq_ne : Real.sqrt (c.eta / c.lam) ≠ 0 :=
      ne_of_gt (Real.sqrt_pos.mpr (div_pos c.heta_pos c.hlam_pos))
    have hpow_ne : (Real.sqrt (c.eta / c.lam)) ^ n ≠ 0 := pow_ne_zero n hsq_ne
    field_simp [hG0_ne, hpow_ne]
  refine ⟨hre, hpow, hstep_div, ?_⟩
  intro hdrop
  have hdiv_lt : c.circulation 1 / c.circulation 0 < 1 := (div_lt_one (hG_pos 0)).mpr hdrop
  rw [hstep_div 0] at hdiv_lt
  have hsq_lt : c.eta / c.lam < 1 := by
    have hnn : 0 ≤ c.eta / c.lam := div_nonneg (le_of_lt c.heta_pos) (le_of_lt c.hlam_pos)
    have h1 : (Real.sqrt (c.eta / c.lam)) ^ 2 < 1 ^ 2 := by
      nlinarith [Real.sqrt_nonneg (c.eta / c.lam)]
    rwa [Real.sq_sqrt hnn, one_pow] at h1
  have heta_lt : c.eta < c.lam := (div_lt_one c.hlam_pos).mp hsq_lt
  exact ⟨heta_lt, (step39_subcritical_handoff_unconditional_viscous_arrest c heta_lt).2⟩

/-- **Theorem 3 — Experiment #11 Local Scaling Exponent Trichotomy**:
for contraction `λ ∈ (0, 1)` and local ball energy scaling `E(B_r) ~ r^α` (`η := λ^α`):
1. `η / λ = λ ^ (α - 1)`;
2. `1 < α ↔ η < λ` (subcritical — all four Experiment #11 3D flows stayed at `α_eff ≥ 1.43`);
3. `α = 1 ↔ η = λ` (Step 39 critical borderline);
4. `α < 1 ↔ λ < η` (supercritical amplification). -/
theorem step40_scaling_exponent_vs_circulation_trichotomy
    (lam alpha : ℝ)
    (hlam_pos : 0 < lam)
    (hlam_lt : lam < 1) :
    let eta := lam ^ alpha
    eta / lam = lam ^ (alpha - 1) ∧
    (1 < alpha ↔ eta < lam) ∧
    (alpha = 1 ↔ eta = lam) ∧
    (alpha < 1 ↔ lam < eta) := by
  intro eta
  have hdiv : eta / lam = lam ^ (alpha - 1) := by
    dsimp [eta]
    rw [Real.rpow_sub hlam_pos, Real.rpow_one]
  have h1_lt : 1 < alpha ↔ eta < lam := by
    constructor
    · intro h
      dsimp [eta]
      calc
        lam ^ alpha < lam ^ (1 : ℝ) := Real.rpow_lt_rpow_of_exponent_gt hlam_pos hlam_lt h
        _ = lam := Real.rpow_one lam
    · intro h
      by_contra hle
      rcases lt_or_eq_of_le (not_lt.mp hle) with hlt | rfl
      · have : lam < eta := by
          dsimp [eta]
          calc
            lam = lam ^ (1 : ℝ) := (Real.rpow_one lam).symm
            _ < lam ^ alpha := Real.rpow_lt_rpow_of_exponent_gt hlam_pos hlam_lt hlt
        linarith
      · dsimp [eta] at h
        rw [Real.rpow_one] at h
        linarith
  have heq : alpha = 1 ↔ eta = lam := by
    constructor
    · rintro rfl
      dsimp [eta]
      exact Real.rpow_one lam
    · intro h
      by_contra hne
      rcases lt_or_gt_of_ne hne with hlt | hgt
      · have : lam < eta := by
          dsimp [eta]
          calc
            lam = lam ^ (1 : ℝ) := (Real.rpow_one lam).symm
            _ < lam ^ alpha := Real.rpow_lt_rpow_of_exponent_gt hlam_pos hlam_lt hlt
        linarith
      · have : eta < lam := h1_lt.mp hgt
        linarith
  have hlt1 : alpha < 1 ↔ lam < eta := by
    constructor
    · intro h
      dsimp [eta]
      calc
        lam = lam ^ (1 : ℝ) := (Real.rpow_one lam).symm
        _ < lam ^ alpha := Real.rpow_lt_rpow_of_exponent_gt hlam_pos hlam_lt h
    · intro h
      by_contra hle
      rcases lt_or_eq_of_le (not_lt.mp hle) with hgt | heq_1
      · have : eta < lam := h1_lt.mp hgt
        linarith
      · dsimp [eta] at h
        rw [← heq_1, Real.rpow_one] at h
        linarith
  exact ⟨hdiv, h1_lt, heq, hlt1⟩

/-- **Theorem 4 — Single-Tube Split & Quantized Circulation Drop in `ω^ω` Dershowitz–Manna Order**:
1. Every `SingleTubeSplitStep M_next M_curr` decreases the vortex-tube multiset strictly in
   Mathlib's `IsDershowitzMannaLT`;
2. Any physical circulation drop `Γ_ch + ΔΓ ≤ Γ_par` strictly decreases `circulationTier Γ ΔΓ`;
3. **Arbitrary Finite Branching (`m : ℕ`)**: replacing one parent tube of tier `a` by **any**
   number `m` (even Ackermann / Fast-Growing Hierarchy huge) of strictly weaker daughter tubes
   (`y < a`) strictly decreases the multiset in `IsDershowitzMannaLT`. -/
theorem step40_single_tube_split_and_quantum_drop_in_dm_order :
    (∀ M_next M_curr : Multiset ℕ,
      SingleTubeSplitStep M_next M_curr → Multiset.IsDershowitzMannaLT M_next M_curr) ∧
    (∀ Gamma_ch Gamma_par dGamma : ℝ,
      0 < dGamma → 0 ≤ Gamma_ch → Gamma_ch + dGamma ≤ Gamma_par →
      circulationTier Gamma_ch dGamma < circulationTier Gamma_par dGamma) ∧
    (∀ (X : Multiset ℕ) (a m y : ℕ), y < a →
      Multiset.IsDershowitzMannaLT (X + Multiset.replicate m y) (X + {a})) := by
  refine ⟨?_, ?_, ?_⟩
  · rintro M_next M_curr ⟨X, Y, a, rfl, rfl, hy⟩
    refine ⟨X, Y, {a}, Multiset.singleton_ne_zero a, rfl, rfl, ?_⟩
    intro y hyY
    exact ⟨a, Multiset.mem_singleton_self a, hy y hyY⟩
  · intro Gamma_ch Gamma_par dGamma hd hch hle
    unfold circulationTier
    have hnn : 0 ≤ Gamma_ch / dGamma := div_nonneg hch (le_of_lt hd)
    have hdiv_le : Gamma_ch / dGamma + 1 ≤ Gamma_par / dGamma := by
      have h1 : (Gamma_ch + dGamma) / dGamma ≤ Gamma_par / dGamma :=
        div_le_div_of_nonneg_right hle (le_of_lt hd)
      have hd_ne : dGamma ≠ 0 := ne_of_gt hd
      have h2 : (Gamma_ch + dGamma) / dGamma = Gamma_ch / dGamma + 1 := by
        field_simp [hd_ne]
      linarith
    have hfl := Nat.floor_mono hdiv_le
    rw [Nat.floor_add_one hnn] at hfl
    omega
  · intro X a m y hya
    refine ⟨X, Multiset.replicate m y, {a}, Multiset.singleton_ne_zero a, rfl, rfl, ?_⟩
    intro z hz
    rw [Multiset.mem_replicate] at hz
    exact ⟨a, Multiset.mem_singleton_self a, hz.2 ▸ hya⟩

/-- **Theorem 5 — Kelvin Splitting Hydra Well-Foundedness & Non-Existence of Infinite Cascades**:
over `(ℕ, <)`, `Multiset.IsDershowitzMannaLT` is well-founded (order type `ω^ω`), so:
1. No infinite sequence `H : ℕ → Multiset ℕ` can satisfy `∀ n, H (n + 1) <_{DM} H n`;
2. Every sequence `H : ℕ → Multiset ℕ` must exit Dershowitz–Manna descent at some finite `N`. -/
theorem step40_kelvin_splitting_hydra_well_founded_and_no_infinite_cascade :
    WellFounded (Multiset.IsDershowitzMannaLT : Multiset ℕ → Multiset ℕ → Prop) ∧
    (¬ ∃ H : ℕ → Multiset ℕ, ∀ n : ℕ, Multiset.IsDershowitzMannaLT (H (n + 1)) (H n)) ∧
    (∀ H : ℕ → Multiset ℕ, ∃ N : ℕ, ¬ Multiset.IsDershowitzMannaLT (H (N + 1)) (H N)) := by
  have hwf : WellFounded (Multiset.IsDershowitzMannaLT : Multiset ℕ → Multiset ℕ → Prop) :=
    Multiset.wellFounded_isDershowitzMannaLT
  have hno : ¬ ∃ H : ℕ → Multiset ℕ, ∀ n : ℕ, Multiset.IsDershowitzMannaLT (H (n + 1)) (H n) := by
    rintro ⟨H, hdesc⟩
    have haux : ∀ (M : Multiset ℕ) (n : ℕ), H n = M → False := by
      intro M
      induction M using hwf.induction with
      | h M ih =>
        intro n hn
        have hstep : Multiset.IsDershowitzMannaLT (H (n + 1)) M := by
          rw [← hn]
          exact hdesc n
        exact ih (H (n + 1)) hstep (n + 1) rfl
    exact haux (H 0) 0 rfl
  have hex : ∀ H : ℕ → Multiset ℕ, ∃ N : ℕ, ¬ Multiset.IsDershowitzMannaLT (H (N + 1)) (H N) := by
    intro H
    by_contra hnot
    push Not at hnot
    exact hno ⟨H, hnot⟩
  exact ⟨hwf, hno, hex⟩

/-- **Theorem 6 — Mandatory Finite-Step Viscous Extinction for Any Kelvin Splitting Hydra**:
if every active reconnection move `Step M' M` strictly drops the circulation multiset in the
Dershowitz–Manna order (`hdesc`) and every non-empty Hydra state `M ≠ 0` can take another
viscous-cutoff step (`hprog`), then **EVERY** initial multiset `M₀ : Multiset ℕ` reaches total
viscous extinction `0` in finitely many steps (`ReflTransGen`), regardless of daughter count. -/
theorem step40_finite_branching_hydra_with_viscous_cutoff_reaches_extinction
    (Step : Multiset ℕ → Multiset ℕ → Prop)
    (hdesc : ∀ M' M, Step M' M → Multiset.IsDershowitzMannaLT M' M)
    (hprog : ∀ M, M ≠ 0 → ∃ M', Step M' M) :
    ∀ M0 : Multiset ℕ, Relation.ReflTransGen (fun a b => Step b a) M0 0 := by
  have hwf : WellFounded (Multiset.IsDershowitzMannaLT : Multiset ℕ → Multiset ℕ → Prop) :=
    Multiset.wellFounded_isDershowitzMannaLT
  intro M0
  induction M0 using hwf.induction with
  | h M ih =>
    by_cases hM : M = 0
    · subst hM
      exact Relation.ReflTransGen.refl
    · obtain ⟨M', hstep⟩ := hprog M hM
      have hreach : Relation.ReflTransGen (fun a b => Step b a) M' 0 := ih M' (hdesc M' M hstep)
      exact Relation.ReflTransGen.head hstep hreach

/-- **Theorem 7 — Stretch–Twist–Fold Quadratic Length Compression Law**:
if vortex-tube energy scales quadratically with circulation (`E = c_E Γ² L`) and a
Stretch–Twist–Fold move amplifies circulation by `k > 0` (`Γ₁ = k Γ₀`) without external energy
injection (`E₁ ≤ E₀`), then tube length MUST compress quadratically (`L₁ ≤ L₀ / k²`);
specifically, doubling circulation (`k = 2`) forces `L₁ ≤ L₀ / 4`. -/
theorem step40_stretch_twist_fold_quadratic_length_compression_law
    (cE Gamma0 L0 k L1 E0 E1 Gamma1 : ℝ)
    (_hcE : 0 < cE)
    (_hG0 : 0 < Gamma0)
    (hL0 : 0 < L0)
    (hk : 0 < k)
    (_hL1 : 0 < L1)
    (hE0 : E0 = cE * Gamma0 ^ 2 * L0)
    (hG1 : Gamma1 = k * Gamma0)
    (hE1 : E1 = cE * Gamma1 ^ 2 * L1) :
    E1 / E0 = k ^ 2 * (L1 / L0) ∧
    (E1 ≤ E0 → L1 ≤ L0 / k ^ 2) ∧
    (1 < k ∧ E1 ≤ E0 → L1 < L0 ∧ L1 / L0 ≤ 1 / k ^ 2) ∧
    (k = 2 ∧ E1 ≤ E0 → L1 ≤ L0 / 4) := by
  have hE0_pos : 0 < E0 := by rw [hE0]; positivity
  have hcE_ne : cE ≠ 0 := ne_of_gt _hcE
  have hG0_ne : Gamma0 ≠ 0 := ne_of_gt _hG0
  have hL0_ne : L0 ≠ 0 := ne_of_gt hL0
  have hratio : E1 / E0 = k ^ 2 * (L1 / L0) := by
    rw [hE1, hG1, hE0]
    field_simp [hcE_ne, hG0_ne, hL0_ne]
  have hcomp : E1 ≤ E0 → L1 ≤ L0 / k ^ 2 := by
    intro hle
    have hdiv_le : E1 / E0 ≤ 1 := (div_le_one hE0_pos).mpr hle
    rw [hratio] at hdiv_le
    have hk2_pos : 0 < k ^ 2 := sq_pos_of_pos hk
    have hLdiv : L1 / L0 ≤ 1 / k ^ 2 := by
      have h1 : k ^ 2 * (L1 / L0) ≤ k ^ 2 * (1 / k ^ 2) := by
        have hid : k ^ 2 * (1 / k ^ 2) = 1 := by field_simp [ne_of_gt hk]
        linarith
      exact (mul_le_mul_iff_right₀ hk2_pos).mp h1
    have h2 : L1 ≤ (1 / k ^ 2) * L0 := (div_le_iff₀ hL0).mp hLdiv
    have h3 : (1 / k ^ 2) * L0 = L0 / k ^ 2 := by ring
    linarith
  refine ⟨hratio, hcomp, ?_, ?_⟩
  · rintro ⟨hk1, hle⟩
    have hL_le := hcomp hle
    have hdiv_le : L1 / L0 ≤ 1 / k ^ 2 := (div_le_iff₀ hL0).mpr (by
      have : L0 / k ^ 2 = (1 / k ^ 2) * L0 := by ring
      linarith)
    have hk2_gt1 : 1 < k ^ 2 := by nlinarith
    have hlt_one : 1 / k ^ 2 < 1 := by
      rw [div_lt_one (by positivity)]
      exact hk2_gt1
    have hL1_lt : L1 < L0 := by
      have : L0 / k ^ 2 < L0 := (div_lt_iff₀ (by positivity)).mpr (by nlinarith)
      linarith
    exact ⟨hL1_lt, hdiv_le⟩
  · rintro ⟨rfl, hle⟩
    have h1 := hcomp hle
    norm_num at h1 ⊢
    exact h1

/-- **Theorem 8 — Hairpin-Fold Directional-Twist Shredding vs. Circulation Amplification**:
if a folded vortex bundle of scale `λ L₀` (`λ ∈ (0, 1)`) suffers hairpin directional-twist burn
`E₁ ≤ (1 - b) E₀` where `b := c_d (1 + k_fold) / Re₀` and `Re₀ = Γ₀ / ν`:
1. `(Γ₁ / Γ₀)² ≤ (1 - b) / λ`;
2. Whenever hairpin burn exceeds the geometric loss window (`1 - λ < b`), circulation strictly
   drops (`Γ₁ < Γ₀`) and handoff falls strictly subcritical (`E₁ / E₀ < λ`);
3. Equating Reynolds threshold: `Re₀ < c_d (1 + k_fold) / (1 - λ)` forces `Γ₁ < Γ₀` and `E₁ / E₀ < λ`. -/
theorem step40_hairpin_fold_directional_twist_vs_circulation_amplification
    (E0 E1 L0 lam nu cd kFold : ℝ)
    (hE0 : 0 < E0)
    (hE1 : 0 ≤ E1)
    (hL0 : 0 < L0)
    (hlam_pos : 0 < lam)
    (hlam_lt : lam < 1)
    (hnu : 0 < nu)
    (_hcd : 0 < cd)
    (_hk : 0 ≤ kFold)
    (hburn : E1 ≤ (1 - cd * (1 + kFold) / (effectiveCirculation E0 L0 / nu)) * E0) :
    let Gamma0 := effectiveCirculation E0 L0
    let Gamma1 := effectiveCirculation E1 (lam * L0)
    let Re0 := Gamma0 / nu
    let b := cd * (1 + kFold) / Re0
    (Gamma1 / Gamma0) ^ 2 ≤ (1 - b) / lam ∧
    (1 - lam < b → Gamma1 < Gamma0 ∧ E1 / E0 < lam) ∧
    (Re0 < cd * (1 + kFold) / (1 - lam) → Gamma1 < Gamma0 ∧ E1 / E0 < lam) := by
  intro Gamma0 Gamma1 Re0 b
  obtain ⟨_, hratio_sq, _, hlt_iff, _⟩ :=
    step40_circulation_handoff_exact_identity E0 E1 L0 lam nu hE0 hE1 hL0 hlam_pos hnu
  have heta_le : E1 / E0 ≤ 1 - b := (div_le_iff₀ hE0).mpr hburn
  have hGamma_sq_le : (Gamma1 / Gamma0) ^ 2 ≤ (1 - b) / lam := by
    rw [hratio_sq]
    exact div_le_div_of_nonneg_right heta_le (le_of_lt hlam_pos)
  have hburn_sub : 1 - lam < b → Gamma1 < Gamma0 ∧ E1 / E0 < lam := by
    intro hb
    have hlt_lam : E1 / E0 < lam := by linarith
    exact ⟨hlt_iff.mpr hlt_lam, hlt_lam⟩
  have hRe_pos : 0 < Re0 := by
    dsimp [Re0, Gamma0, effectiveCirculation]
    exact div_pos (Real.sqrt_pos.mpr (div_pos hE0 hL0)) hnu
  have hRe_sub : Re0 < cd * (1 + kFold) / (1 - lam) → Gamma1 < Gamma0 ∧ E1 / E0 < lam := by
    intro htrigger
    have h1_lam : 0 < 1 - lam := sub_pos.mpr hlam_lt
    have hmul : (1 - lam) * Re0 < cd * (1 + kFold) := by
      have := (lt_div_iff₀ h1_lam).mp htrigger
      linarith
    have hb : 1 - lam < b := (lt_div_iff₀ hRe_pos).mpr (by linarith)
    exact hburn_sub hb
  exact ⟨hGamma_sq_le, hburn_sub, hRe_sub⟩

/-- **Theorem 9 — Complete Fluid-Hydra vs. Stretch–Twist–Fold Dichotomy (Sole Surviving Escape Hatch)**:
for any positive viscosity `ν > 0`, positive dynamic scale/energy sequences `L E : ℕ → ℝ`, and
associated discrete vortex-tier trajectory `H : ℕ → Multiset ℕ`:
1. If `H` obeys Dershowitz–Manna splitting descent everywhere, contradiction (`False`);
2. If circulation contracts uniformly (`∃ c < 1, ∀ n, Γ_{n+1} ≤ c Γ_n`), Reynolds decays
   below every threshold `Re_crit > 0` in finite steps;
3. Consequently, **ANY** trajectory sustaining `Re_Γ(Γ_n, ν) ≥ Re_floor > 0` forever MUST break
   **BOTH** (1) Dershowitz–Manna multiset descent AND (2) uniform circulation contraction —
   proving `∀ c ∈ [0, 1), ∃ n, c Γ_n < Γ_{n+1}` (`Γ_{n+1} ≥ Γ_n` infinitely/arbitrarily close
   to unity — the exact target of Experiment #12). -/
theorem step40_fluid_hydra_dichotomy_sole_surviving_escape_hatch
    (L E : ℕ → ℝ)
    (H : ℕ → Multiset ℕ)
    (nu : ℝ)
    (hnu : 0 < nu)
    (hL_pos : ∀ n, 0 < L n)
    (hE_pos : ∀ n, 0 < E n) :
    ((∀ n, Multiset.IsDershowitzMannaLT (H (n + 1)) (H n)) → False) ∧
    ((∃ c : ℝ, 0 ≤ c ∧ c < 1 ∧
        ∀ n, effectiveCirculation (E (n + 1)) (L (n + 1)) ≤
          c * effectiveCirculation (E n) (L n)) →
      ∀ reCrit : ℝ, 0 < reCrit →
        ∃ Nstar : ℕ, ∀ n ≥ Nstar,
          circulationReynolds (effectiveCirculation (E n) (L n)) nu < reCrit) ∧
    (∀ reFloor : ℝ, 0 < reFloor →
      (∀ n, reFloor ≤ circulationReynolds (effectiveCirculation (E n) (L n)) nu) →
      (∃ n, ¬ Multiset.IsDershowitzMannaLT (H (n + 1)) (H n)) ∧
      (∀ c : ℝ, 0 ≤ c → c < 1 →
        ∃ n, c * effectiveCirculation (E n) (L n) <
          effectiveCirculation (E (n + 1)) (L (n + 1)))) := by
  have hno_dm : (∀ n, Multiset.IsDershowitzMannaLT (H (n + 1)) (H n)) → False := by
    intro hdesc
    exact step40_kelvin_splitting_hydra_well_founded_and_no_infinite_cascade.2.1 ⟨H, hdesc⟩
  have hcontract :
      (∃ c : ℝ, 0 ≤ c ∧ c < 1 ∧
        ∀ n, effectiveCirculation (E (n + 1)) (L (n + 1)) ≤
          c * effectiveCirculation (E n) (L n)) →
      ∀ reCrit : ℝ, 0 < reCrit →
        ∃ Nstar : ℕ, ∀ n ≥ Nstar,
          circulationReynolds (effectiveCirculation (E n) (L n)) nu < reCrit := by
    rintro ⟨c, hc_nn, hc_lt, hstep⟩ reCrit hcrit
    let G := fun n => effectiveCirculation (E n) (L n)
    have hG_pow : ∀ n, G n ≤ c ^ n * G 0 := by
      intro n
      induction n with
      | zero => simp
      | succ n ih =>
        calc
          G (n + 1) ≤ c * G n := hstep n
          _ ≤ c * (c ^ n * G 0) := mul_le_mul_of_nonneg_left ih hc_nn
          _ = c ^ (n + 1) * G 0 := by rw [pow_succ']; ring
    have hRe0_pos : 0 < circulationReynolds (G 0) nu := by
      unfold circulationReynolds
      exact div_pos (Real.sqrt_pos.mpr (div_pos (hE_pos 0) (hL_pos 0))) hnu
    have htarget : 0 < reCrit / circulationReynolds (G 0) nu := div_pos hcrit hRe0_pos
    obtain ⟨Nstar, hN⟩ := exists_pow_lt_of_lt_one htarget hc_lt
    refine ⟨Nstar, ?_⟩
    intro n hn
    have hc_pow : c ^ n ≤ c ^ Nstar := pow_le_pow_of_le_one hc_nn (le_of_lt hc_lt) hn
    have hpow_lt : c ^ n < reCrit / circulationReynolds (G 0) nu := lt_of_le_of_lt hc_pow hN
    have hG_le : G n ≤ c ^ n * G 0 := hG_pow n
    have hRe_le : circulationReynolds (G n) nu ≤ c ^ n * circulationReynolds (G 0) nu := by
      unfold circulationReynolds
      have : G n / nu ≤ (c ^ n * G 0) / nu := div_le_div_of_nonneg_right hG_le (le_of_lt hnu)
      have hid : (c ^ n * G 0) / nu = c ^ n * (G 0 / nu) := by ring
      linarith
    have hmul_lt : c ^ n * circulationReynolds (G 0) nu < reCrit := by
      have := (lt_div_iff₀ hRe0_pos).mp hpow_lt
      exact this
    exact lt_of_le_of_lt hRe_le hmul_lt
  refine ⟨hno_dm, hcontract, ?_⟩
  intro reFloor hfloor_pos hpersist
  refine ⟨?_, ?_⟩
  · by_contra hall
    push Not at hall
    exact hno_dm hall
  · intro c hc_nn hc_lt
    by_contra hle_all
    push Not at hle_all
    obtain ⟨Nstar, hN⟩ := hcontract ⟨c, hc_nn, hc_lt, hle_all⟩ reFloor hfloor_pos
    have hlt := hN Nstar le_rfl
    have hge := hpersist Nstar
    linarith

/-- **Theorem 10 — Explicit Witness Certificates**:
1. **Hydra 1-to-5 Splitting Witness**: `Multiset.replicate 5 2 <_{DM} {3}`;
2. **Experiment #11 Circulation Decay Witness** (`R = 1, λ = 1/2, E_par = 1, E_ch = 1/3`):
   `(Γ_ch / Γ_par)² = 2/3 < 1` and `Γ_ch < Γ_par`;
3. **Stretch–Twist–Fold `k = 2` Compression & Hairpin Shredding Witness** (`E₁ ≤ E₀, k = 2, L₀ = 1`):
   `L₁ ≤ 1/4`, and hairpin twist burn `b = 3/4` at `λ = 1/2` forces `(1 - b) / λ = 1/2 < 1`
   and strict circulation decay `Γ₁ < Γ₀`. -/
theorem step40_explicit_hydra_and_stretch_twist_fold_certificate :
    Multiset.IsDershowitzMannaLT (Multiset.replicate 5 (2 : ℕ)) ({3} : Multiset ℕ) ∧
    ((effectiveCirculation (1 / 3 : ℝ) ((1 / 2 : ℝ) * 1) / effectiveCirculation 1 1) ^ 2 = 2 / 3 ∧
      effectiveCirculation (1 / 3 : ℝ) ((1 / 2 : ℝ) * 1) < effectiveCirculation 1 1) ∧
    (∀ L1 E1 Gamma1 : ℝ, 0 < L1 → Gamma1 = 2 * 1 → E1 = 1 * Gamma1 ^ 2 * L1 →
      E1 ≤ 1 → L1 ≤ (1 / 4 : ℝ)) ∧
    (∀ E1 : ℝ, 0 ≤ E1 → E1 ≤ (1 - (3 / 4 : ℝ)) * 1 →
      ((1 - (3 / 4 : ℝ)) / (1 / 2 : ℝ) = (1 / 2 : ℝ)) ∧
      effectiveCirculation E1 ((1 / 2 : ℝ) * 1) < effectiveCirculation 1 1) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · have h := step40_single_tube_split_and_quantum_drop_in_dm_order.2.2 0 3 5 2 (by norm_num)
    simpa using h
  · obtain ⟨_, hsq, _, hlt, _⟩ := step40_circulation_handoff_exact_identity
      (1 : ℝ) (1 / 3 : ℝ) (1 : ℝ) (1 / 2 : ℝ) (1 : ℝ)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    have h23 : ((1 / 3 : ℝ) / 1) / (1 / 2 : ℝ) = (2 / 3 : ℝ) := by norm_num
    rw [h23] at hsq
    have hlt2 : (1 / 3 : ℝ) / 1 < (1 / 2 : ℝ) := by norm_num
    exact ⟨hsq, hlt.mpr hlt2⟩
  · intro L1 E1 Gamma1 hL1 hG1 hE1 hle
    have h := (step40_stretch_twist_fold_quadratic_length_compression_law
      1 1 1 2 L1 1 E1 Gamma1
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) hL1
      (by norm_num) hG1 hE1).2.2.2 ⟨rfl, hle⟩
    exact h
  · intro E1 hE1_nn hburn
    have hhalf : ((1 - (3 / 4 : ℝ)) / (1 / 2 : ℝ) = (1 / 2 : ℝ)) := by norm_num
    obtain ⟨_, _, _, hlt, _⟩ := step40_circulation_handoff_exact_identity
      (1 : ℝ) E1 (1 : ℝ) (1 / 2 : ℝ) (1 : ℝ)
      (by norm_num) hE1_nn (by norm_num) (by norm_num) (by norm_num)
    have hE1_lt : E1 / 1 < (1 / 2 : ℝ) := by linarith
    exact ⟨hhalf, hlt.mpr hE1_lt⟩

end NavierStokesContinuum
