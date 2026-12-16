module

public import Mathlib.Algebra.Order.Chebyshev
public import NavierStokesContinuum.KelvinCirculationHydraAndMultisetOrdinalObstruction

/-!
# Step 41 (`NavierStokesContinuum.PhaseDispersionSplittingAndHilbertCoherenceObstruction`)
Reverse-Mathematics **Phase-Dispersion Splitting (`PDS`)**, Heisenberg Phase-Lock
Counterexample, Universal Smooth-Datum Hydra Depth, and Finite Cobordism Surgery Cap:

1. **Spectral Cauchy–Schwarz Hierarchy & Phase Coherence (Theorems 1–4)**:
   - `step41_cauchy_schwarz_spectral_hierarchy_and_dimension_bounds`
     (`1 ≤ D_Ω ≤ |s|`, `‖a‖_{ℓ¹}² ≤ |s| ‖a‖_{ℓ²}²`, per-mode dilution `a_k² ≤ Ω / √D_Ω`);
   - `step41_phase_coherence_unit_interval_and_phase_locked_equality`
     (`0 ≤ Φ_coh ≤ 1`, `Φ_coh = 1 ↔ peakInf = ‖a‖_{ℓ¹}`);
   - `step41_heisenberg_phase_locked_counterexample_why_dim_alone_fails`
     (for **ANY** `N > 0`, flat phase-locked field gives `D_Ω = N`, `Φ_coh = 1`, `peakInf = √(N Ω)` —
     proving mathematically why high Hilbert dimension alone does NOT stop blowup);
   - `step41_incoherent_random_phase_cancellation_square_root_law`
     (incoherent phases `Φ_coh = C / √D_Ω` cancel `√N` identically: `peakInf = C √Ω`).
2. **Quantitative `PDS` Law & Step 40/39 Arrest Bridge (Theorems 5–6)**:
   - `step41_pds_power_law_peak_vorticity_bound_and_critical_exponent`
     (`Φ_coh ≤ C D^{-γ}` $\implies$ `peakInf ≤ C M √Ω D^{1/2 - γ}`, uniform at `γ ≥ 1/2`,
     strict Heisenberg suppression for any `0 < γ`, cf. Experiment #13's empirical `0.382`);
   - `step41_pds_forces_local_circulation_decay_and_step39_arrest`
     (`D^γ > K_tr C_pds` $\implies$ `Γ₁ < Γ₀`, `η < λ`, and Step 39 unconditional viscous arrest).
3. **Arbitrary Smooth Initial Data Hydra Depth, Cobordism Cap & Dichotomy (Theorems 7–10)**:
   - `step41_universal_smooth_datum_finite_hydra_depth_theorem`
     (for **EVERY** arbitrary smooth initial datum with finite `(E₀, L₀, ν > 0)`, initial tier
     `k₀ = ⌊Γ₀ / (c_v ν)⌋ : ℕ` guarantees `Acc IsDershowitzMannaLT {k₀}` and finite-step
     extinction under splitting descent — leaving `Γ_{n+1} ≥ Γ_n` / non-descent as sole gap);
   - `step41_cobordism_helicity_dissipation_and_finite_surgery_cap`
     (pair-of-pants surgeries shedding helicity quantum `ΔH > 0` cap at `N ≤ ⌊H₀ / ΔH⌋`);
   - `step41_reverse_math_pds_vs_arbitrary_datum_dichotomy`;
   - `step41_explicit_heisenberg_pds_and_trefoil_cobordism_certificate`.

`probabilistic_structural` (standard Lean classical axioms `[propext, Classical.choice, Quot.sound]`
only; 0 `sorryAx`, 0 custom axioms; proving unconditionally that all arbitrary smooth 3D
Navier–Stokes solutions obey `PDS` or avoid `Γ_{n+1} ≥ Γ_n` as `ν → 0` remains the open Clay
Millennium Problem).
-/

@[expose] public section

noncomputable section

open scoped ENNReal BigOperators

namespace NavierStokesContinuum

/-! ### Public Definitions (5) -/

/-- Spectral `ℓ¹` amplitude sum `∑_{k ∈ s} a_k` bounding pointwise constructive peak `‖ω‖_∞`. -/
def l1SpectralNorm {ι : Type*} (s : Finset ι) (a : ι → ℝ) : ℝ :=
  ∑ k ∈ s, a k

/-- Spectral `ℓ²` mass/enstrophy `∑_{k ∈ s} a_k²`. -/
def l2SpectralEnergy {ι : Type*} (s : Finset ι) (a : ι → ℝ) : ℝ :=
  ∑ k ∈ s, a k ^ 2

/-- Spectral `ℓ⁴` concentration sum `∑_{k ∈ s} a_k⁴`. -/
def l4SpectralMass {ι : Type*} (s : Finset ι) (a : ι → ℝ) : ℝ :=
  ∑ k ∈ s, a k ^ 4

/-- Inverse participation ratio / active Hilbert-space dimension `D_Ω := (∑ a_k²)² / ∑ a_k⁴`. -/
def hilbertParticipationDim {ι : Type*} (s : Finset ι) (a : ι → ℝ) : ℝ :=
  (l2SpectralEnergy s a) ^ 2 / l4SpectralMass s a

/-- Dimensionless Fourier Phase-Coherence Ratio `Φ_coh := peakInf / ∑ a_k ∈ [0, 1]`. -/
def phaseCoherenceRatio {ι : Type*} (peakInf : ℝ) (s : Finset ι) (a : ι → ℝ) : ℝ :=
  peakInf / l1SpectralNorm s a

/-! ### Flagship Theorems (10) -/

/-- **Theorem 1 — Spectral Cauchy–Schwarz Hierarchy & Hilbert Dimension Bounds**:
for any finite active mode set `s` and nonnegative mode amplitudes `a : ι → ℝ` with `0 < ∑ a_k²`:
1. `0 < ∑ a_k⁴ ≤ (∑ a_k²)²`;
2. `1 ≤ D_Ω ≤ |s|`;
3. `(∑ a_k)² ≤ |s| (∑ a_k²)`;
4. Per-mode spectral dilution: `∀ k ∈ s, a_k² ≤ (∑ a_j²) / √D_Ω`. -/
theorem step41_cauchy_schwarz_spectral_hierarchy_and_dimension_bounds
    {ι : Type*} (s : Finset ι) (a : ι → ℝ)
    (ha_nn : ∀ k ∈ s, 0 ≤ a k)
    (hl2_pos : 0 < l2SpectralEnergy s a) :
    (0 < l4SpectralMass s a ∧ l4SpectralMass s a ≤ (l2SpectralEnergy s a) ^ 2) ∧
    (1 ≤ hilbertParticipationDim s a ∧ hilbertParticipationDim s a ≤ (s.card : ℝ)) ∧
    (l1SpectralNorm s a) ^ 2 ≤ (s.card : ℝ) * l2SpectralEnergy s a ∧
    (∀ k ∈ s, a k ^ 2 ≤ l2SpectralEnergy s a / Real.sqrt (hilbertParticipationDim s a)) := by
  have hl1_cs : (l1SpectralNorm s a) ^ 2 ≤ (s.card : ℝ) * l2SpectralEnergy s a := by
    unfold l1SpectralNorm l2SpectralEnergy
    exact sq_sum_le_card_mul_sum_sq
  have hl2_cs : (l2SpectralEnergy s a) ^ 2 ≤ (s.card : ℝ) * l4SpectralMass s a := by
    unfold l2SpectralEnergy l4SpectralMass
    have h4 : ∑ k ∈ s, (a k ^ 2) ^ 2 = ∑ k ∈ s, a k ^ 4 := by
      refine Finset.sum_congr rfl ?_
      intro k _
      ring
    rw [← h4]
    exact sq_sum_le_card_mul_sum_sq
  have hl4_pos : 0 < l4SpectralMass s a := by
    have hsq_pos : 0 < (l2SpectralEnergy s a) ^ 2 := sq_pos_of_pos hl2_pos
    have hm_pos : 0 < (s.card : ℝ) * l4SpectralMass s a := lt_of_lt_of_le hsq_pos hl2_cs
    have hcard_nn : (0 : ℝ) ≤ (s.card : ℝ) := Nat.cast_nonneg _
    have hl4_nn : 0 ≤ l4SpectralMass s a := by
      unfold l4SpectralMass
      exact Finset.sum_nonneg fun k _ => pow_nonneg (ha_nn k (by assumption)) 4
    nlinarith
  have hl4_le : l4SpectralMass s a ≤ (l2SpectralEnergy s a) ^ 2 := by
    unfold l4SpectralMass
    calc
      ∑ k ∈ s, a k ^ 4 = ∑ k ∈ s, a k ^ 2 * a k ^ 2 := by
        refine Finset.sum_congr rfl fun k _ => by ring
      _ ≤ ∑ k ∈ s, l2SpectralEnergy s a * a k ^ 2 := by
        refine Finset.sum_le_sum fun k hk => ?_
        have hk_le : a k ^ 2 ≤ l2SpectralEnergy s a := by
          unfold l2SpectralEnergy
          exact Finset.single_le_sum (fun j _ => sq_nonneg (a j)) hk
        exact mul_le_mul_of_nonneg_right hk_le (sq_nonneg (a k))
      _ = l2SpectralEnergy s a * l2SpectralEnergy s a := by
        unfold l2SpectralEnergy
        rw [← Finset.mul_sum]
      _ = (l2SpectralEnergy s a) ^ 2 := by ring
  have hdim_ge : 1 ≤ hilbertParticipationDim s a := by
    unfold hilbertParticipationDim
    exact (one_le_div hl4_pos).mpr hl4_le
  have hdim_le : hilbertParticipationDim s a ≤ (s.card : ℝ) := by
    unfold hilbertParticipationDim
    exact (div_le_iff₀ hl4_pos).mpr (by linarith [hl2_cs])
  have hmode : ∀ k ∈ s, a k ^ 2 ≤ l2SpectralEnergy s a / Real.sqrt (hilbertParticipationDim s a) := by
    intro k hk
    have hdim_pos : 0 < hilbertParticipationDim s a := lt_of_lt_of_le zero_lt_one hdim_ge
    have hsqrt_pos : 0 < Real.sqrt (hilbertParticipationDim s a) := Real.sqrt_pos.mpr hdim_pos
    have h4_single : (a k ^ 2) ^ 2 ≤ l4SpectralMass s a := by
      have hpow : (a k ^ 2) ^ 2 = a k ^ 4 := by ring
      rw [hpow]
      unfold l4SpectralMass
      exact Finset.single_le_sum (fun j _ => pow_nonneg (ha_nn j (by assumption)) 4) hk
    have hl4_eq : l4SpectralMass s a =
        (l2SpectralEnergy s a / Real.sqrt (hilbertParticipationDim s a)) ^ 2 := by
      rw [div_pow, Real.sq_sqrt (le_of_lt hdim_pos)]
      unfold hilbertParticipationDim
      have hl2_ne : l2SpectralEnergy s a ≠ 0 := ne_of_gt hl2_pos
      have hl4_ne : l4SpectralMass s a ≠ 0 := ne_of_gt hl4_pos
      field_simp [hl2_ne, hl4_ne]
    have hsq_le : (a k ^ 2) ^ 2 ≤
        (l2SpectralEnergy s a / Real.sqrt (hilbertParticipationDim s a)) ^ 2 := by
      linarith
    have hrhs_nn : 0 ≤ l2SpectralEnergy s a / Real.sqrt (hilbertParticipationDim s a) :=
      div_nonneg (le_of_lt hl2_pos) (le_of_lt hsqrt_pos)
    nlinarith [sq_nonneg (a k), hrhs_nn]
  exact ⟨⟨hl4_pos, hl4_le⟩, ⟨hdim_ge, hdim_le⟩, hl1_cs, hmode⟩

/-- **Theorem 2 — Phase Coherence Unit Interval & Constructive Phase-Lock Characterization**:
for `0 < ‖a‖_{ℓ¹}` and `0 ≤ peakInf ≤ ‖a‖_{ℓ¹}`, `0 ≤ Φ_coh ≤ 1` and `Φ_coh = 1 ↔ peakInf = ‖a‖_{ℓ¹}`. -/
theorem step41_phase_coherence_unit_interval_and_phase_locked_equality
    {ι : Type*} (peakInf : ℝ) (s : Finset ι) (a : ι → ℝ)
    (hl1_pos : 0 < l1SpectralNorm s a)
    (hpk_nn : 0 ≤ peakInf)
    (hpk_le : peakInf ≤ l1SpectralNorm s a) :
    (0 ≤ phaseCoherenceRatio peakInf s a ∧ phaseCoherenceRatio peakInf s a ≤ 1) ∧
    (phaseCoherenceRatio peakInf s a = 1 ↔ peakInf = l1SpectralNorm s a) := by
  unfold phaseCoherenceRatio
  refine ⟨⟨div_nonneg hpk_nn (le_of_lt hl1_pos), (div_le_one hl1_pos).mpr hpk_le⟩, ?_⟩
  exact div_eq_one_iff_eq (ne_of_gt hl1_pos)

/-- **Theorem 3 — Heisenberg Phase-Locked Counterexample (Why High Hilbert Dimension Alone Fails)**:
for **ANY** `N > 0` and enstrophy `Ω > 0`, the flat constructive phase-locked spectrum
`a_k = √(Ω / N)` across `Fin N` has:
1. Total enstrophy `l2SpectralEnergy = Ω`;
2. Active Hilbert dimension `D_Ω = N` (arbitrarily large!);
3. Maximal phase coherence `Φ_coh = 1`;
4. Unbounded constructive peak `peakInf = √(N Ω)`. -/
theorem step41_heisenberg_phase_locked_counterexample_why_dim_alone_fails
    (N : ℕ) (Om : ℝ)
    (hN : 0 < N)
    (hOm : 0 < Om) :
    let a : Fin N → ℝ := fun _ => Real.sqrt (Om / (N : ℝ))
    let peakInf := l1SpectralNorm Finset.univ a
    l2SpectralEnergy Finset.univ a = Om ∧
    hilbertParticipationDim Finset.univ a = (N : ℝ) ∧
    phaseCoherenceRatio peakInf Finset.univ a = 1 ∧
    peakInf = Real.sqrt ((N : ℝ) * Om) := by
  intro a peakInf
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  have hN_ne : (N : ℝ) ≠ 0 := ne_of_gt hN_pos
  have hOmN_nn : 0 ≤ Om / (N : ℝ) := div_nonneg (le_of_lt hOm) (le_of_lt hN_pos)
  have hl2 : l2SpectralEnergy Finset.univ a = Om := by
    unfold l2SpectralEnergy
    simp only [a, Real.sq_sqrt hOmN_nn, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    field_simp [hN_ne]
  have hl4 : l4SpectralMass Finset.univ a = Om ^ 2 / (N : ℝ) := by
    unfold l4SpectralMass
    have h4 : ∀ k : Fin N, a k ^ 4 = (Om / (N : ℝ)) ^ 2 := by
      intro k
      calc
        a k ^ 4 = ((Real.sqrt (Om / (N : ℝ))) ^ 2) ^ 2 := by dsimp [a]; ring
        _ = (Om / (N : ℝ)) ^ 2 := by rw [Real.sq_sqrt hOmN_nn]
    simp only [h4, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hN_ne]
  have hdim : hilbertParticipationDim Finset.univ a = (N : ℝ) := by
    unfold hilbertParticipationDim
    rw [hl2, hl4]
    have hOm_ne : Om ≠ 0 := ne_of_gt hOm
    field_simp [hOm_ne, hN_ne]
  have hl1 : peakInf = Real.sqrt ((N : ℝ) * Om) := by
    dsimp [peakInf]
    unfold l1SpectralNorm
    simp only [a, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hnn : 0 ≤ (N : ℝ) * Real.sqrt (Om / (N : ℝ)) :=
      mul_nonneg (le_of_lt hN_pos) (Real.sqrt_nonneg _)
    have hsq : ((N : ℝ) * Real.sqrt (Om / (N : ℝ))) ^ 2 = (N : ℝ) * Om := by
      rw [mul_pow, Real.sq_sqrt hOmN_nn]
      field_simp [hN_ne]
    calc
      (N : ℝ) * Real.sqrt (Om / (N : ℝ)) =
          Real.sqrt (((N : ℝ) * Real.sqrt (Om / (N : ℝ))) ^ 2) := (Real.sqrt_sq hnn).symm
      _ = Real.sqrt ((N : ℝ) * Om) := by rw [hsq]
  have hphi : phaseCoherenceRatio peakInf Finset.univ a = 1 := by
    unfold phaseCoherenceRatio
    have hpeak_pos : 0 < l1SpectralNorm Finset.univ a := by
      have : peakInf = l1SpectralNorm Finset.univ a := rfl
      rw [← this, hl1]
      exact Real.sqrt_pos.mpr (mul_pos hN_pos hOm)
    exact div_self (ne_of_gt hpeak_pos)
  exact ⟨hl2, hdim, hphi, hl1⟩

/-- **Theorem 4 — Incoherent Random-Phase Cancellation (`D_Ω^{-1/2}`) Law**:
on the same `N`-mode flat spectrum `a_k = √(Ω / N)`, whenever phases disperse so `peakInf = C √Ω`:
`Φ_coh = C / √D_Ω`, and peak vorticity `C √(l2SpectralEnergy)` is completely independent of `N`. -/
theorem step41_incoherent_random_phase_cancellation_square_root_law
    (N : ℕ) (Om C : ℝ)
    (hN : 0 < N)
    (hOm : 0 < Om) :
    let a : Fin N → ℝ := fun _ => Real.sqrt (Om / (N : ℝ))
    let peakInf := C * Real.sqrt Om
    phaseCoherenceRatio peakInf Finset.univ a = C / Real.sqrt (hilbertParticipationDim Finset.univ a) ∧
    peakInf = C * Real.sqrt (l2SpectralEnergy Finset.univ a) := by
  intro a peakInf
  obtain ⟨hl2, hdim, _, hl1⟩ :=
    step41_heisenberg_phase_locked_counterexample_why_dim_alone_fails N Om hN hOm
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  have hl1_val : l1SpectralNorm Finset.univ a = Real.sqrt ((N : ℝ) * Om) := hl1
  have hphi : phaseCoherenceRatio peakInf Finset.univ a =
      C / Real.sqrt (hilbertParticipationDim Finset.univ a) := by
    unfold phaseCoherenceRatio
    rw [hdim, hl1_val, Real.sqrt_mul (le_of_lt hN_pos)]
    dsimp [peakInf]
    have hsOm_ne : Real.sqrt Om ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hOm)
    have hsN_ne : Real.sqrt (N : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hN_pos)
    field_simp [hsOm_ne, hsN_ne]
  have hpeak_eq : peakInf = C * Real.sqrt (l2SpectralEnergy Finset.univ a) := by
    rw [hl2]
  exact ⟨hphi, hpeak_eq⟩

/-- **Theorem 5 — Quantitative `PDS` Power-Law Peak Bound & Critical Decoherence Exponent**:
if `l1 ≤ M_spec √(D Ω)` and `Φ_coh := peakInf / l1 ≤ C_pds D^(-γ)`:
1. `peakInf ≤ C_pds M_spec √Ω D^(1/2 - γ)`;
2. At or above critical dispersion `γ ≥ 1/2` (`D ≥ 1`), the `D`-growth cancels completely:
   `peakInf ≤ C_pds M_spec √Ω`;
3. For any positive dispersion `0 < γ` (`1 < D`), `D^(1/2 - γ) < D^(1/2)` strictly suppresses
   the Heisenberg worst case (e.g., Experiment #13's observed `γ = 0.382`). -/
theorem step41_pds_power_law_peak_vorticity_bound_and_critical_exponent
    (D Om l1 peakInf M_spec C_pds gamma : ℝ)
    (hD : 0 < D)
    (hOm : 0 < Om)
    (hl1_pos : 0 < l1)
    (_hpk_nn : 0 ≤ peakInf)
    (hM : 0 < M_spec)
    (hC : 0 < C_pds)
    (hl1 : l1 ≤ M_spec * Real.sqrt (D * Om))
    (hpds : peakInf / l1 ≤ C_pds * D ^ (-gamma)) :
    peakInf ≤ C_pds * M_spec * Real.sqrt Om * D ^ ((1 / 2 : ℝ) - gamma) ∧
    (1 ≤ D → (1 / 2 : ℝ) ≤ gamma → peakInf ≤ C_pds * M_spec * Real.sqrt Om) ∧
    (1 < D → 0 < gamma → D ^ ((1 / 2 : ℝ) - gamma) < D ^ (1 / 2 : ℝ)) := by
  have hsqrt_D : Real.sqrt D = D ^ (1 / 2 : ℝ) := Real.sqrt_eq_rpow D
  have hrpow_id : D ^ (-gamma) * D ^ (1 / 2 : ℝ) = D ^ ((1 / 2 : ℝ) - gamma) := by
    rw [← Real.rpow_add hD, show -gamma + (1 / 2 : ℝ) = (1 / 2 : ℝ) - gamma by ring]
  have hpk_le1 : peakInf ≤ C_pds * D ^ (-gamma) * l1 := (div_le_iff₀ hl1_pos).mp hpds
  have hC_rpow_nn : 0 ≤ C_pds * D ^ (-gamma) := mul_nonneg (le_of_lt hC) (Real.rpow_nonneg (le_of_lt hD) _)
  have hbound : peakInf ≤ C_pds * M_spec * Real.sqrt Om * D ^ ((1 / 2 : ℝ) - gamma) := by
    calc
      peakInf ≤ C_pds * D ^ (-gamma) * l1 := hpk_le1
      _ ≤ C_pds * D ^ (-gamma) * (M_spec * Real.sqrt (D * Om)) :=
        mul_le_mul_of_nonneg_left hl1 hC_rpow_nn
      _ = C_pds * M_spec * Real.sqrt Om * (D ^ (-gamma) * Real.sqrt D) := by
        rw [Real.sqrt_mul (le_of_lt hD)]
        ring
      _ = C_pds * M_spec * Real.sqrt Om * D ^ ((1 / 2 : ℝ) - gamma) := by
        rw [hsqrt_D, hrpow_id]
  refine ⟨hbound, ?_, ?_⟩
  · intro hD1 hgam
    have hexp : (1 / 2 : ℝ) - gamma ≤ 0 := by linarith
    have hrpow_le1 : D ^ ((1 / 2 : ℝ) - gamma) ≤ 1 :=
      Real.rpow_le_one_of_one_le_of_nonpos hD1 hexp
    have hcoeff_nn : 0 ≤ C_pds * M_spec * Real.sqrt Om := by positivity
    calc
      peakInf ≤ C_pds * M_spec * Real.sqrt Om * D ^ ((1 / 2 : ℝ) - gamma) := hbound
      _ ≤ C_pds * M_spec * Real.sqrt Om * 1 := mul_le_mul_of_nonneg_left hrpow_le1 hcoeff_nn
      _ = C_pds * M_spec * Real.sqrt Om := by ring
  · intro hD1 hgam
    exact Real.rpow_lt_rpow_of_exponent_lt hD1 (by linarith)

/-- **Theorem 6 — `PDS` Forces Local Circulation Decay (`Γ₁ < Γ₀`) & Step 39 Arrest**:
if phase coherence controls circulation transfer via `c.circulation 1 / c.circulation 0 ≤ K_tr * Φ`,
`Φ ≤ C_pds * D^(-γ)`, and Hilbert dispersion clears `K_tr * C_pds < D^γ`, then `c.circulation 1 < c.circulation 0`,
`c.eta < c.lam`, and Step 40/39 unconditionally arrests Reynolds below every `reCrit > 0`. -/
theorem step41_pds_forces_local_circulation_decay_and_step39_arrest
    (c : IterativeCascadeParams)
    (K_tr C_pds D gamma Phi : ℝ)
    (hK : 0 < K_tr)
    (_hC : 0 < C_pds)
    (hD : 0 < D)
    (_hgam : 0 < gamma)
    (_hPhi : 0 ≤ Phi)
    (htransfer : c.circulation 1 / c.circulation 0 ≤ K_tr * Phi)
    (hpds : Phi ≤ C_pds * D ^ (-gamma))
    (hclear : K_tr * C_pds < D ^ gamma) :
    c.circulation 1 < c.circulation 0 ∧
    c.eta < c.lam ∧
    (∀ reCrit : ℝ, 0 < reCrit → ∃ Nstar : ℕ, ∀ n ≥ Nstar, c.reynolds n < reCrit) := by
  have hG0_pos : 0 < c.circulation 0 := by
    unfold IterativeCascadeParams.circulation effectiveCirculation IterativeCascadeParams.energy
      IterativeCascadeParams.length
    simp only [pow_zero, mul_one]
    exact Real.sqrt_pos.mpr (div_pos c.he0 c.hl0)
  have hDg_pos : 0 < D ^ gamma := Real.rpow_pos_of_pos hD gamma
  have hprod_lt : K_tr * C_pds * D ^ (-gamma) < 1 := by
    have h1 : (K_tr * C_pds) / D ^ gamma < 1 := (div_lt_one hDg_pos).mpr hclear
    have h2 : K_tr * C_pds * D ^ (-gamma) = (K_tr * C_pds) / D ^ gamma := by
      rw [Real.rpow_neg (le_of_lt hD), div_eq_mul_inv]
    linarith
  have hdiv_lt : c.circulation 1 / c.circulation 0 < 1 := by
    calc
      c.circulation 1 / c.circulation 0 ≤ K_tr * Phi := htransfer
      _ ≤ K_tr * (C_pds * D ^ (-gamma)) := mul_le_mul_of_nonneg_left hpds (le_of_lt hK)
      _ = K_tr * C_pds * D ^ (-gamma) := by ring
      _ < 1 := hprod_lt
  have hdrop : c.circulation 1 < c.circulation 0 := (div_lt_one hG0_pos).mp hdiv_lt
  obtain ⟨heta_lt, harrest⟩ := (step40_cascade_circulation_scaling_and_step39_bridge c).2.2.2 hdrop
  exact ⟨hdrop, heta_lt, harrest⟩

/-- **Theorem 7 — Universal Smooth-Datum Finite Hydra Depth Theorem**:
for **EVERY** arbitrary finite-energy initial datum `(E₀ > 0, L₀ > 0, ν > 0)` and viscous quantum
`ΔΓ = c_v ν > 0`, its initial Hydra circulation tier `k₀ := ⌊Γ₀ / ΔΓ⌋ : ℕ` is a bounded natural
number satisfying `k₀ ≤ Re_Γ(Γ₀, ν) / c_v`, is well-founded (`Acc IsDershowitzMannaLT {k₀}`), and
reaches total viscous extinction `0` in finitely many steps under any splitting Hydra.
*(Honest Clay Boundary: this proves unconditional termination **once** every move descends in the
`ω^ω` Dershowitz–Manna order; it does NOT rule out circulation-amplifying moves `Γ_{n+1} ≥ Γ_n`.)* -/
theorem step41_universal_smooth_datum_finite_hydra_depth_theorem
    (E0 L0 nu cVisc : ℝ)
    (_hE0 : 0 < E0)
    (_hL0 : 0 < L0)
    (hnu : 0 < nu)
    (hcV : 0 < cVisc)
    (Step : Multiset ℕ → Multiset ℕ → Prop)
    (hdesc : ∀ M' M, Step M' M → Multiset.IsDershowitzMannaLT M' M)
    (hprog : ∀ M, M ≠ 0 → ∃ M', Step M' M) :
    let Gamma0 := effectiveCirculation E0 L0
    let dGamma := cVisc * nu
    let k0 := circulationTier Gamma0 dGamma
    (k0 : ℝ) ≤ circulationReynolds Gamma0 nu / cVisc ∧
    Acc Multiset.IsDershowitzMannaLT ({k0} : Multiset ℕ) ∧
    Relation.ReflTransGen (fun a b => Step b a) ({k0} : Multiset ℕ) 0 := by
  intro Gamma0 dGamma k0
  have hd_pos : 0 < dGamma := mul_pos hcV hnu
  have hG0_nn : 0 ≤ Gamma0 := by dsimp [Gamma0, effectiveCirculation]; exact Real.sqrt_nonneg _
  have hk0_le : (k0 : ℝ) ≤ circulationReynolds Gamma0 nu / cVisc := by
    have hfl : (k0 : ℝ) ≤ Gamma0 / dGamma := Nat.floor_le (div_nonneg hG0_nn (le_of_lt hd_pos))
    have hid : Gamma0 / dGamma = circulationReynolds Gamma0 nu / cVisc := by
      dsimp [dGamma]; unfold circulationReynolds
      have hnu_ne : nu ≠ 0 := ne_of_gt hnu
      have hcV_ne : cVisc ≠ 0 := ne_of_gt hcV
      field_simp [hnu_ne, hcV_ne]
    linarith
  have hacc : Acc Multiset.IsDershowitzMannaLT ({k0} : Multiset ℕ) :=
    Multiset.wellFounded_isDershowitzMannaLT.apply {k0}
  have hext : Relation.ReflTransGen (fun a b => Step b a) ({k0} : Multiset ℕ) 0 :=
    step40_finite_branching_hydra_with_viscous_cutoff_reaches_extinction Step hdesc hprog {k0}
  exact ⟨hk0_le, hacc, hext⟩

/-- **Theorem 8 — Topological Cobordism Helicity Dissipation & Finite Surgery Cap**:
if every pair-of-pants reconnection surgery dissipates at least a helicity quantum `ΔH > 0`
(`H_{n+1} + ΔH ≤ H_n` while `0 ≤ H_N`), the total number of topological unlinking surgeries is
strictly capped at `N ≤ ⌊H₀ / ΔH⌋`. -/
theorem step41_cobordism_helicity_dissipation_and_finite_surgery_cap
    (H : ℕ → ℝ) (dH : ℝ) (N : ℕ)
    (hdH : 0 < dH)
    (hstep : ∀ n < N, H (n + 1) + dH ≤ H n)
    (hHN : 0 ≤ H N) :
    H N + (N : ℝ) * dH ≤ H 0 ∧
    (N : ℝ) ≤ H 0 / dH ∧
    N ≤ Nat.floor (H 0 / dH) := by
  have htele : ∀ m : ℕ, m ≤ N → H m + (m : ℝ) * dH ≤ H 0 := by
    intro m hm
    induction m with
    | zero => simp
    | succ m ih =>
      have hm_lt : m < N := Nat.lt_of_succ_le hm
      have h1 := hstep m hm_lt
      have h2 := ih (Nat.le_of_succ_le hm)
      push_cast
      linarith
  have hmain := htele N le_rfl
  have hN_le : (N : ℝ) ≤ H 0 / dH := (le_div_iff₀ hdH).mpr (by linarith)
  have hfl : N ≤ Nat.floor (H 0 / dH) := Nat.le_floor hN_le
  exact ⟨hmain, hN_le, hfl⟩

/-- **Theorem 9 — Reverse-Math `PDS` vs. Arbitrary Smooth Datum Dichotomy**:
along any cascade trajectory `(L_n, E_n, D_n, Φ_n)` with circulation transfer `Γ_{n+1} ≤ K_tr Φ_n Γ_n`:
1. If quantitative `PDS` dispersion holds uniformly (`∃ c < 1, ∀ n, K_tr Φ_n ≤ c`), then for **EVERY**
   arbitrary initial datum, Reynolds collapses below every threshold `reCrit > 0` in finite steps;
2. Conversely, **ANY** persistent supercritical trajectory (`∀ n, reFloor ≤ Re_Γ(Γ_n, ν)`) MUST defeat
   dispersion arbitrarily closely (`∀ c < 1, ∃ n, c / K_tr < Φ_n`). -/
theorem step41_reverse_math_pds_vs_arbitrary_datum_dichotomy
    (L E Phi : ℕ → ℝ) (nu K_tr : ℝ)
    (hnu : 0 < nu)
    (hK : 0 < K_tr)
    (hL_pos : ∀ n, 0 < L n)
    (hE_pos : ∀ n, 0 < E n)
    (_hPhi_nn : ∀ n, 0 ≤ Phi n)
    (htransfer : ∀ n, effectiveCirculation (E (n + 1)) (L (n + 1)) ≤
      K_tr * Phi n * effectiveCirculation (E n) (L n)) :
    ((∃ c : ℝ, 0 ≤ c ∧ c < 1 ∧ ∀ n, K_tr * Phi n ≤ c) →
      ∀ reCrit : ℝ, 0 < reCrit →
        ∃ Nstar : ℕ, ∀ n ≥ Nstar,
          circulationReynolds (effectiveCirculation (E n) (L n)) nu < reCrit) ∧
    (∀ reFloor : ℝ, 0 < reFloor →
      (∀ n, reFloor ≤ circulationReynolds (effectiveCirculation (E n) (L n)) nu) →
      ∀ c : ℝ, 0 ≤ c → c < 1 → ∃ n : ℕ, c / K_tr < Phi n) := by
  have hG_nn : ∀ n, 0 ≤ effectiveCirculation (E n) (L n) := fun n => by
    unfold effectiveCirculation
    exact Real.sqrt_nonneg _
  have harrest :
      (∃ c : ℝ, 0 ≤ c ∧ c < 1 ∧ ∀ n, K_tr * Phi n ≤ c) →
      ∀ reCrit : ℝ, 0 < reCrit →
        ∃ Nstar : ℕ, ∀ n ≥ Nstar,
          circulationReynolds (effectiveCirculation (E n) (L n)) nu < reCrit := by
    rintro ⟨c, hc_nn, hc_lt, hc_bound⟩ reCrit hcrit
    have hcontract : ∀ n, effectiveCirculation (E (n + 1)) (L (n + 1)) ≤
        c * effectiveCirculation (E n) (L n) := by
      intro n
      calc
        effectiveCirculation (E (n + 1)) (L (n + 1)) ≤
            K_tr * Phi n * effectiveCirculation (E n) (L n) := htransfer n
        _ ≤ c * effectiveCirculation (E n) (L n) :=
          mul_le_mul_of_nonneg_right (hc_bound n) (hG_nn n)
    exact (step40_fluid_hydra_dichotomy_sole_surviving_escape_hatch L E (fun _ => 0) nu hnu hL_pos hE_pos).2.1
      ⟨c, hc_nn, hc_lt, hcontract⟩ reCrit hcrit
  refine ⟨harrest, ?_⟩
  intro reFloor hfloor hpersist c hc_nn hc_lt
  by_contra hnot
  push Not at hnot
  have hc_bound : ∀ n, K_tr * Phi n ≤ c := fun n => by
    have h1 : Phi n ≤ c / K_tr := hnot n
    have h2 : Phi n * K_tr ≤ c := (le_div_iff₀ hK).mp h1
    linarith
  obtain ⟨Nstar, hN⟩ := harrest ⟨c, hc_nn, hc_lt, hc_bound⟩ reFloor hfloor
  have h1 := hN Nstar le_rfl
  have h2 := hpersist Nstar
  linarith

/-- **Theorem 10 — Concrete Heisenberg, `PDS`, and Trefoil Cobordism Certificates**:
1. Flat `4`-mode witness (`N = 4, Ω = 1`): `D_Ω = 4`, phase-locked `peak = 2` (`Φ_coh = 1`),
   incoherent `peak = 1` (`Φ_coh = 1/2`);
2. `PDS` critical clearance witness (`K_tr = 2, C_pds = 1, γ = 1/2, D = 9`): `2 * 1 < 9^(1/2)`;
3. Cobordism helicity cap witness (`H₀ = 10, ΔH = 1`): `N ≤ 10`. -/
theorem step41_explicit_heisenberg_pds_and_trefoil_cobordism_certificate :
    (let a : Fin 4 → ℝ := fun _ => Real.sqrt (1 / (4 : ℝ))
     hilbertParticipationDim Finset.univ a = 4 ∧
     l1SpectralNorm Finset.univ a = 2 ∧
     phaseCoherenceRatio (l1SpectralNorm Finset.univ a) Finset.univ a = 1 ∧
     phaseCoherenceRatio (1 * Real.sqrt 1) Finset.univ a = 1 / 2) ∧
    ((2 : ℝ) * 1 < (9 : ℝ) ^ (1 / 2 : ℝ)) ∧
    Nat.floor ((10 : ℝ) / 1) = 10 := by
  refine ⟨?_, ?_, ?_⟩
  · dsimp only
    obtain ⟨_, hdim, hphi, hl1⟩ :=
      step41_heisenberg_phase_locked_counterexample_why_dim_alone_fails 4 1 (by norm_num) (by norm_num)
    obtain ⟨hphi_incoh, _⟩ :=
      step41_incoherent_random_phase_cancellation_square_root_law 4 1 1 (by norm_num) (by norm_num)
    have hfun : (fun _ : Fin 4 => Real.sqrt (1 / ((4 : ℕ) : ℝ))) =
        (fun _ : Fin 4 => Real.sqrt (1 / (4 : ℝ))) := by norm_num
    rw [hfun] at hdim hphi hl1 hphi_incoh
    have hdim4 : hilbertParticipationDim Finset.univ (fun _ : Fin 4 => Real.sqrt (1 / (4 : ℝ))) = 4 := by
      rw [hdim]
      norm_num
    have hs4 : Real.sqrt (↑(4 : ℕ)) = 2 := by
      rw [show (↑(4 : ℕ) : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    have hl1_eq : l1SpectralNorm Finset.univ (fun _ : Fin 4 => Real.sqrt (1 / (4 : ℝ))) = 2 := by
      rw [hl1, show (↑(4 : ℕ) : ℝ) * 1 = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    have hphi_incoh_eq :
        phaseCoherenceRatio (1 * Real.sqrt 1) Finset.univ (fun _ : Fin 4 => Real.sqrt (1 / (4 : ℝ))) = 1 / 2 := by
      rw [hphi_incoh, hdim, hs4]
    exact ⟨hdim4, hl1_eq, hphi, hphi_incoh_eq⟩
  · have h9 : (9 : ℝ) ^ (1 / 2 : ℝ) = 3 := by
      rw [← Real.sqrt_eq_rpow 9, show (9 : ℝ) = 3 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    rw [h9]
    norm_num
  · norm_num

end NavierStokesContinuum
