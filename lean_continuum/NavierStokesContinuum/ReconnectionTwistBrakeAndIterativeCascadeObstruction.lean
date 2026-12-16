module

public import NavierStokesContinuum.AxisymmetricSwirlTornadoAndLiouvilleObstruction

/-!
# Step 39 (`NavierStokesContinuum.ReconnectionTwistBrakeAndIterativeCascadeObstruction`)
3D Route-1 / Route-2 Strain Seesaw Law, Step 36/37 Directional-Twist Enstrophy
Turnaround & Half-Fraction Doubling, and Iterative High-Reynolds-Number
Reconnection Cascade Obstruction:

1. **Route-1 / Route-2 Strain Seesaw Law (Theorems 1–2)**:
   `step39_route1_route2_strain_seesaw_identity`
   (`(λ₁ - λ₂)(λ₂ - λ₃) + 3 λ₂² = ½ |S|_F²`, `g_Route2 + 6 λ₂² / |S|_F² = 1`),
   `step39_route2_gap_bounds_and_extremal_characterization`
   (`0 ≤ g_Route2 ≤ 1`, `g_Route2 = 0 ↔ axisymmetry`, `g_Route2 = 1 ↔ λ₂ = 0`).
2. **Directional-Twist Turnaround & Joint Route-2 Brake (Theorems 3–4)**:
   `step39_directional_twist_turnaround_and_half_fraction_doubling`
   (`ν P_dir ≥ S_ω ⇒ dΩ ≤ 0`, `P_dir / P ≥ 1/2 ⇒ P_dir ≥ P_mag`),
   `step39_joint_route2_e2_alignment_and_twist_turnaround`.
3. **Iterative High-Re Reconnection Cascade Obstruction (Theorems 5–10)**:
   `step39_cascade_reynolds_and_turnover_exact_scaling`
   (`Re_n = Re₀ (√(η/λ))ⁿ`, `τ_n = τ₀ (λ² √(λ/η))ⁿ`),
   `step39_cascade_finite_time_and_total_energy_budget` (`HasSum τ` for `λ⁵ < η`, `∑ (1 - η) E_n = E₀`),
   `step39_subcritical_handoff_unconditional_viscous_arrest`
   (`η < λ ⇒ ∀ ν > 0, Re_crit > 0, ∃ N*, ∀ n ≥ N*, Re_n < Re_crit`),
   `step39_leray_hopf_twist_burn_feedback_runaway_arrest`
   (`Re_{n₀} < c_d(1 + κ_twist)/(1 - λ) ⇒ η_{n₀} < λ` & geometric runaway arrest),
   `step39_surviving_high_re_cascade_loophole_necessary_conditions`
   (pinpointing the exact surviving `λ ≤ η ≤ 1` handoff loophole for Experiment #11), and
   `step39_explicit_route2_twist_and_cascade_loophole_certificate`.

`probabilistic_structural` (standard Lean classical axioms `[propext, Classical.choice, Quot.sound]`
only; 0 `sorryAx`, 0 custom axioms; proving unconditionally that no dynamic 3D Navier–Stokes flow
maintains `η ≥ λ` across infinitely many reconnection generations as `ν → 0` for arbitrary large
unforced 3D initial data remains the open Clay Millennium Problem).
-/

@[expose] public section

noncomputable section

open scoped ENNReal

namespace NavierStokesContinuum

/-! ### Public Definitions & Structures (6) -/

/-- Normalized Route-2 non-axisymmetric strain eigenvalue gap index
`g_Route2 = (λ₁ - λ₂)(λ₂ - λ₃) / (½ (λ₁² + λ₂² + λ₃²)) ∈ [0, 1]`. -/
def route2GapIndex (lam1 lam2 lam3 : ℝ) : ℝ :=
  ((lam1 - lam2) * (lam2 - lam3)) / ((1 / 2 : ℝ) * (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2))

/-- Instantaneous 3D enstrophy budget decomposed via the Step 36 Pythagorean
palinstrophy split `P = P_mag + P_dir`. -/
structure EnstrophyTwistBudget where
  nu : ℝ
  pMag : ℝ
  pDir : ℝ
  stretching : ℝ
  hnu : 0 < nu
  hpMag : 0 ≤ pMag
  hpDir : 0 ≤ pDir

/-- Total palinstrophy `P = P_mag + P_dir`. -/
def EnstrophyTwistBudget.pTotal (b : EnstrophyTwistBudget) : ℝ :=
  b.pMag + b.pDir

/-- Enstrophy time-derivative `dΩ/dt = 2 (S_ω - ν (P_mag + P_dir))`. -/
def EnstrophyTwistBudget.dOmega (b : EnstrophyTwistBudget) : ℝ :=
  2 * (b.stretching - b.nu * (b.pMag + b.pDir))

/-- Geometric-handoff parameters for an iterative `Re`-driven 3D vortex reconnection cascade
with scale contraction factor `λ ∈ (0, 1)` and energy handoff efficiency `η ∈ (0, 1]`. -/
structure IterativeCascadeParams where
  l0 : ℝ
  e0 : ℝ
  nu : ℝ
  lam : ℝ
  eta : ℝ
  hl0 : 0 < l0
  he0 : 0 < e0
  hnu : 0 < nu
  hlam_pos : 0 < lam
  hlam_lt : lam < 1
  heta_pos : 0 < eta
  heta_le : eta ≤ 1

/-- Daughter vortex length scale `L_n = L₀ λⁿ` at generation `n`. -/
def IterativeCascadeParams.length (c : IterativeCascadeParams) (n : ℕ) : ℝ :=
  c.l0 * c.lam ^ n

/-- Daughter vortex kinetic energy `E_n = E₀ ηⁿ` at generation `n`. -/
def IterativeCascadeParams.energy (c : IterativeCascadeParams) (n : ℕ) : ℝ :=
  c.e0 * c.eta ^ n

/-- Dimensionless local Reynolds number `Re_n = √E_n / (ν √L_n)` at generation `n`. -/
def IterativeCascadeParams.reynolds (c : IterativeCascadeParams) (n : ℕ) : ℝ :=
  Real.sqrt (c.energy n) / (c.nu * Real.sqrt (c.length n))

/-- Dimensionless turnover timescale `τ_n = L_n^{5/2} / √E_n` at generation `n`. -/
def IterativeCascadeParams.turnover (c : IterativeCascadeParams) (n : ℕ) : ℝ :=
  (c.length n) ^ 2 * Real.sqrt (c.length n) / Real.sqrt (c.energy n)

/-- Enstrophy-scale density `Ω_n = E_n / L_n²` at generation `n`. -/
def IterativeCascadeParams.enstrophyDensity (c : IterativeCascadeParams) (n : ℕ) : ℝ :=
  c.energy n / (c.length n) ^ 2

/-! ### Flagship Theorems (10) -/

/-- **Theorem 1 — Route-1 / Route-2 Trace-Free Strain Seesaw Identity**:
for any trace-free strain eigenvalues `λ₁ + λ₂ + λ₃ = 0`, the Route-2 eigenvalue-gap product
`(λ₁ - λ₂)(λ₂ - λ₃)` and Route-1 middle-eigenvalue term `3 λ₂²` sum identically to `½ |S|_F²`.
When `S₂ := λ₁² + λ₂² + λ₃² > 0`, `route2GapIndex λ₁ λ₂ λ₃ + 6 λ₂² / S₂ = 1`. -/
theorem step39_route1_route2_strain_seesaw_identity
    (lam1 lam2 lam3 : ℝ)
    (htr : lam1 + lam2 + lam3 = 0) :
    (lam1 - lam2) * (lam2 - lam3) + 3 * lam2 ^ 2 =
      (1 / 2 : ℝ) * (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2) ∧
    (0 < lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2 →
      route2GapIndex lam1 lam2 lam3 +
        6 * lam2 ^ 2 / (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2) = 1) := by
  have h3 : lam3 = -(lam1 + lam2) := by linarith
  have hId : (lam1 - lam2) * (lam2 - lam3) + 3 * lam2 ^ 2 =
      (1 / 2 : ℝ) * (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2) := by
    rw [h3]
    ring
  refine ⟨hId, ?_⟩
  intro hS2
  unfold route2GapIndex
  have hS2_ne : lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2 ≠ 0 := ne_of_gt hS2
  field_simp [hS2_ne]
  linarith [hId]

/-- **Theorem 2 — Route-2 Gap Bounds & Extremal Characterization**:
for ordered trace-free eigenvalues `λ₁ ≥ λ₂ ≥ λ₃` with `λ₁² + λ₂² + λ₃² > 0`:
1. `0 ≤ route2GapIndex ≤ 1`;
2. `route2GapIndex = 0 ↔ λ₁ = λ₂ ∨ λ₂ = λ₃` (pure axisymmetry);
3. `route2GapIndex = 1 ↔ λ₂ = 0` (pure planar shear);
4. `λ₂² = ((1 - route2GapIndex) / 6) * (λ₁² + λ₂² + λ₃²)` (Route-1 `e₂`-stretching depletion). -/
theorem step39_route2_gap_bounds_and_extremal_characterization
    (lam1 lam2 lam3 : ℝ)
    (h12 : lam2 ≤ lam1)
    (h23 : lam3 ≤ lam2)
    (htr : lam1 + lam2 + lam3 = 0)
    (hS2 : 0 < lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2) :
    (0 ≤ route2GapIndex lam1 lam2 lam3 ∧ route2GapIndex lam1 lam2 lam3 ≤ 1) ∧
    (route2GapIndex lam1 lam2 lam3 = 0 ↔ lam1 = lam2 ∨ lam2 = lam3) ∧
    (route2GapIndex lam1 lam2 lam3 = 1 ↔ lam2 = 0) ∧
    lam2 ^ 2 = ((1 - route2GapIndex lam1 lam2 lam3) / 6) * (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2) := by
  obtain ⟨hId, hSum⟩ := step39_route1_route2_strain_seesaw_identity lam1 lam2 lam3 htr
  have hSum' := hSum hS2
  have hden : 0 < (1 / 2 : ℝ) * (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2) := by linarith
  have hnonneg_gap : 0 ≤ route2GapIndex lam1 lam2 lam3 := by
    unfold route2GapIndex
    exact div_nonneg (mul_nonneg (by linarith) (by linarith)) (le_of_lt hden)
  have hnonneg_rem : 0 ≤ 6 * lam2 ^ 2 / (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2) := by positivity
  have hle_one : route2GapIndex lam1 lam2 lam3 ≤ 1 := by linarith
  have hzero : route2GapIndex lam1 lam2 lam3 = 0 ↔ lam1 = lam2 ∨ lam2 = lam3 := by
    unfold route2GapIndex
    rw [div_eq_zero_iff]
    constructor
    · intro h
      rcases h with hmul | hdz
      · rcases mul_eq_zero.mp hmul with ha | hb
        · left; linarith
        · right; linarith
      · exfalso; linarith
    · intro h
      left
      rcases h with ha | hb
      · rw [ha]; ring
      · rw [hb]; ring
  have hone : route2GapIndex lam1 lam2 lam3 = 1 ↔ lam2 = 0 := by
    constructor
    · intro hg
      have hfrac : 6 * lam2 ^ 2 / (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2) = 0 := by linarith
      rw [div_eq_zero_iff] at hfrac
      rcases hfrac with h6 | h0
      · have hsq : lam2 ^ 2 = 0 := by linarith
        exact sq_eq_zero_iff.mp hsq
      · exfalso; linarith
    · intro h2
      have hfrac : 6 * lam2 ^ 2 / (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2) = 0 := by
        rw [h2]; ring
      linarith
  have hlam2sq : lam2 ^ 2 =
      ((1 - route2GapIndex lam1 lam2 lam3) / 6) * (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2) := by
    have hS2_ne : lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2 ≠ 0 := ne_of_gt hS2
    have hfrac : 6 * lam2 ^ 2 / (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2) =
        1 - route2GapIndex lam1 lam2 lam3 := by linarith
    calc
      lam2 ^ 2 = ((6 * lam2 ^ 2 / (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2)) / 6) *
          (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2) := by
        field_simp [hS2_ne]
      _ = ((1 - route2GapIndex lam1 lam2 lam3) / 6) *
          (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2) := by
        rw [hfrac]
  exact ⟨⟨hnonneg_gap, hle_one⟩, hzero, hone, hlam2sq⟩

/-- **Theorem 3 — Step 36/37 Directional-Twist Enstrophy Turnaround & Half-Fraction Doubling**:
in any `EnstrophyTwistBudget`,
1. If directional-twist dissipation alone covers stretching (`ν P_dir ≥ S_ω`), `dΩ ≤ 0`;
2. Whenever directional twist accounts for at least half of total palinstrophy (`P_dir / P ≥ 1/2`),
   `P_dir ≥ P_mag` and total viscous braking is at least double the magnitude brake (`ν P ≥ 2 ν P_mag`);
3. If `S_ω / (ν P) ≤ P_dir / P` (`S_ω > 0, P > 0`), `dΩ ≤ 0`. -/
theorem step39_directional_twist_turnaround_and_half_fraction_doubling
    (b : EnstrophyTwistBudget) :
    (b.stretching ≤ b.nu * b.pDir → b.dOmega ≤ 0) ∧
    (0 < b.pTotal → (1 / 2 : ℝ) ≤ b.pDir / b.pTotal →
      b.pMag ≤ b.pDir ∧ 2 * (b.nu * b.pMag) ≤ b.nu * b.pTotal) ∧
    (0 < b.pTotal → 0 < b.stretching →
      b.stretching / (b.nu * b.pTotal) ≤ b.pDir / b.pTotal → b.dOmega ≤ 0) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hdir
    unfold EnstrophyTwistBudget.dOmega
    have hmag_nonneg : 0 ≤ b.nu * b.pMag := mul_nonneg (le_of_lt b.hnu) b.hpMag
    linarith
  · intro hp hhalf
    unfold EnstrophyTwistBudget.pTotal at hp hhalf ⊢
    have hmul : (1 / 2 : ℝ) * (b.pMag + b.pDir) ≤ b.pDir := (le_div_iff₀ hp).mp hhalf
    have hle : b.pMag ≤ b.pDir := by linarith
    have h2 : 2 * b.pMag ≤ b.pMag + b.pDir := by linarith
    have h2_nu : 2 * (b.nu * b.pMag) ≤ b.nu * (b.pMag + b.pDir) := by
      calc
        2 * (b.nu * b.pMag) = b.nu * (2 * b.pMag) := by ring
        _ ≤ b.nu * (b.pMag + b.pDir) := mul_le_mul_of_nonneg_left h2 (le_of_lt b.hnu)
    exact ⟨hle, h2_nu⟩
  · intro hp _ hratio
    unfold EnstrophyTwistBudget.pTotal at hp hratio
    have hden : 0 < b.nu * (b.pMag + b.pDir) := mul_pos b.hnu hp
    have hcross : b.stretching * (b.pMag + b.pDir) ≤ b.pDir * (b.nu * (b.pMag + b.pDir)) :=
      (div_le_div_iff₀ hden hp).mp hratio
    have hdir : b.stretching ≤ b.nu * b.pDir := by nlinarith
    unfold EnstrophyTwistBudget.dOmega
    have hmag_nonneg : 0 ≤ b.nu * b.pMag := mul_nonneg (le_of_lt b.hnu) b.hpMag
    linarith

/-- **Theorem 4 — Joint Route-2 Gap + `e₂`-Alignment + Directional-Twist Turnaround**:
combining Theorem 2's depletion `λ₂² = ((1 - g_Route2)/6) S₂` with an `e₂`-aligned stretching bound
`S_ω² ≤ λ₂² Ω²`, whenever `((1 - g_Route2)/6) S₂ Ω² ≤ (ν (P_mag + P_dir))²`, vortex stretching
cannot outpace viscous + directional-twist braking (`S_ω ≤ ν (P_mag + P_dir)` and `dΩ ≤ 0`). -/
theorem step39_joint_route2_e2_alignment_and_twist_turnaround
    (lam1 lam2 lam3 Omega nu pMag pDir stretching : ℝ)
    (h12 : lam2 ≤ lam1)
    (h23 : lam3 ≤ lam2)
    (htr : lam1 + lam2 + lam3 = 0)
    (hS2 : 0 < lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2)
    (_hOm : 0 ≤ Omega)
    (hnu : 0 < nu)
    (hpMag : 0 ≤ pMag)
    (hpDir : 0 ≤ pDir)
    (halign : stretching ^ 2 ≤ lam2 ^ 2 * Omega ^ 2)
    (hcap : ((1 - route2GapIndex lam1 lam2 lam3) / 6) *
        (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2) * Omega ^ 2 ≤
        (nu * pMag + nu * pDir) ^ 2) :
    stretching ≤ nu * (pMag + pDir) ∧
    2 * (stretching - nu * (pMag + pDir)) ≤ 0 := by
  have h2 := (step39_route2_gap_bounds_and_extremal_characterization lam1 lam2 lam3 h12 h23 htr hS2).2.2.2
  have hsq : stretching ^ 2 ≤ (nu * (pMag + pDir)) ^ 2 := by
    calc
      stretching ^ 2 ≤ lam2 ^ 2 * Omega ^ 2 := halign
      _ = ((1 - route2GapIndex lam1 lam2 lam3) / 6) *
          (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2) * Omega ^ 2 := by rw [← h2]
      _ ≤ (nu * pMag + nu * pDir) ^ 2 := hcap
      _ = (nu * (pMag + pDir)) ^ 2 := by ring
  have hvisc_nonneg : 0 ≤ nu * (pMag + pDir) := mul_nonneg (le_of_lt hnu) (add_nonneg hpMag hpDir)
  have hle : stretching ≤ nu * (pMag + pDir) := by nlinarith
  exact ⟨hle, by linarith⟩

/-- **Theorem 5 — Iterative High-Re Cascade Exact Scaling Laws**:
for `c : IterativeCascadeParams` (`L_n = L₀ λⁿ`, `E_n = E₀ ηⁿ`), the generation Reynolds number
and turnover timescale obey exact geometric laws:
`Re_n = Re₀ (√(η/λ))ⁿ`, `Re_n² = Re₀² (η/λ)ⁿ`,
`τ_n = τ₀ (λ² √(λ/η))ⁿ`, and `τ_n² = τ₀² (λ⁵/η)ⁿ`. -/
theorem step39_cascade_reynolds_and_turnover_exact_scaling
    (c : IterativeCascadeParams) (n : ℕ) :
    c.reynolds n = c.reynolds 0 * (Real.sqrt (c.eta / c.lam)) ^ n ∧
    (c.reynolds n) ^ 2 = (c.reynolds 0) ^ 2 * (c.eta / c.lam) ^ n ∧
    c.turnover n = c.turnover 0 * (c.lam ^ 2 * Real.sqrt (c.lam / c.eta)) ^ n ∧
    (c.turnover n) ^ 2 = (c.turnover 0) ^ 2 * (c.lam ^ 5 / c.eta) ^ n := by
  have hsqrt_pow : ∀ x : ℝ, 0 ≤ x → ∀ k : ℕ, Real.sqrt (x ^ k) = (Real.sqrt x) ^ k := by
    intro x hx k
    induction k with
    | zero => simp
    | succ k ih =>
      rw [pow_succ, Real.sqrt_mul (pow_nonneg hx k), ih, pow_succ]
  have hl0_nn : 0 ≤ c.l0 := le_of_lt c.hl0
  have he0_nn : 0 ≤ c.e0 := le_of_lt c.he0
  have hlam_nn : 0 ≤ c.lam := le_of_lt c.hlam_pos
  have heta_nn : 0 ≤ c.eta := le_of_lt c.heta_pos
  have hsq_l0_pos : 0 < Real.sqrt c.l0 := Real.sqrt_pos.mpr c.hl0
  have hsq_e0_pos : 0 < Real.sqrt c.e0 := Real.sqrt_pos.mpr c.he0
  have hsq_lam_pos : 0 < Real.sqrt c.lam := Real.sqrt_pos.mpr c.hlam_pos
  have hsq_eta_pos : 0 < Real.sqrt c.eta := Real.sqrt_pos.mpr c.heta_pos
  have hre0 : c.reynolds 0 = Real.sqrt c.e0 / (c.nu * Real.sqrt c.l0) := by
    unfold IterativeCascadeParams.reynolds IterativeCascadeParams.energy IterativeCascadeParams.length
    simp
  have htau0 : c.turnover 0 = c.l0 ^ 2 * Real.sqrt c.l0 / Real.sqrt c.e0 := by
    unfold IterativeCascadeParams.turnover IterativeCascadeParams.energy IterativeCascadeParams.length
    simp
  have hsq_en : Real.sqrt (c.energy n) = Real.sqrt c.e0 * (Real.sqrt c.eta) ^ n := by
    unfold IterativeCascadeParams.energy
    rw [Real.sqrt_mul he0_nn, hsqrt_pow c.eta heta_nn n]
  have hsq_ln : Real.sqrt (c.length n) = Real.sqrt c.l0 * (Real.sqrt c.lam) ^ n := by
    unfold IterativeCascadeParams.length
    rw [Real.sqrt_mul hl0_nn, hsqrt_pow c.lam hlam_nn n]
  have hRe_exact : c.reynolds n = c.reynolds 0 * (Real.sqrt (c.eta / c.lam)) ^ n := by
    rw [hre0]
    unfold IterativeCascadeParams.reynolds
    rw [hsq_en, hsq_ln, Real.sqrt_div heta_nn, div_pow]
    have hnu_ne : c.nu ≠ 0 := ne_of_gt c.hnu
    have h1 : Real.sqrt c.l0 ≠ 0 := ne_of_gt hsq_l0_pos
    have h2 : Real.sqrt c.lam ≠ 0 := ne_of_gt hsq_lam_pos
    field_simp [hnu_ne, h1, h2]
  have hRe_sq : (c.reynolds n) ^ 2 = (c.reynolds 0) ^ 2 * (c.eta / c.lam) ^ n := by
    rw [hRe_exact, mul_pow, ← pow_mul, mul_comm n 2, pow_mul,
      Real.sq_sqrt (div_nonneg heta_nn hlam_nn)]
  have hTau_exact : c.turnover n = c.turnover 0 * (c.lam ^ 2 * Real.sqrt (c.lam / c.eta)) ^ n := by
    rw [htau0]
    unfold IterativeCascadeParams.turnover
    have hln_expr : c.length n = c.l0 * c.lam ^ n := rfl
    rw [hsq_en, hsq_ln, hln_expr, mul_pow c.l0 (c.lam ^ n) 2, Real.sqrt_div hlam_nn,
      mul_pow (c.lam ^ 2) _ n, div_pow, ← pow_mul, ← pow_mul, mul_comm 2 n]
    have h1 : Real.sqrt c.e0 ≠ 0 := ne_of_gt hsq_e0_pos
    have h2 : Real.sqrt c.eta ≠ 0 := ne_of_gt hsq_eta_pos
    field_simp [h1, h2]
  have hTau_sq : (c.turnover n) ^ 2 = (c.turnover 0) ^ 2 * (c.lam ^ 5 / c.eta) ^ n := by
    have hsq_r : (Real.sqrt (c.lam / c.eta)) ^ (n * 2) = (c.lam / c.eta) ^ n := by
      rw [mul_comm n 2, pow_mul, Real.sq_sqrt (div_nonneg hlam_nn heta_nn)]
    rw [hTau_exact, mul_pow, mul_pow, mul_pow, ← pow_mul, ← pow_mul, ← pow_mul, hsq_r, div_pow, div_pow]
    have heta_ne : c.eta ≠ 0 := ne_of_gt c.heta_pos
    field_simp [heta_ne]
    rw [mul_assoc, ← pow_add, ← pow_mul]
    congr 2
    omega
  exact ⟨hRe_exact, hRe_sq, hTau_exact, hTau_sq⟩

/-- **Theorem 6 — Finite-Time Collapse Criterion, Total Leray–Hopf Burn & Enstrophy Growth**:
1. Whenever `λ⁵ < η`, the generation turnover times have exact finite sum
   `τ₀ / (1 - λ² √(λ/η))` (so infinitely many steps fit in finite physical time);
2. For `η < 1`, cumulative inter-generation dissipated energy sums to `E₀`:
   `HasSum (fun n => (1 - η) * E_n) E₀`;
3. Enstrophy density obeys `Ω_n = Ω₀ (η / λ²)ⁿ` and diverges above every bound whenever `λ² < η`. -/
theorem step39_cascade_finite_time_and_total_energy_budget
    (c : IterativeCascadeParams) :
    (c.lam ^ 5 < c.eta →
      HasSum c.turnover (c.turnover 0 / (1 - c.lam ^ 2 * Real.sqrt (c.lam / c.eta)))) ∧
    (c.eta < 1 →
      HasSum (fun n => (1 - c.eta) * c.energy n) c.e0) ∧
    (∀ n, c.enstrophyDensity n = c.enstrophyDensity 0 * (c.eta / c.lam ^ 2) ^ n) ∧
    (c.lam ^ 2 < c.eta → ∀ M : ℝ, ∃ n : ℕ, M < c.enstrophyDensity n) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro hfin
    let r : ℝ := c.lam ^ 2 * Real.sqrt (c.lam / c.eta)
    have hr_nn : 0 ≤ r := mul_nonneg (pow_nonneg (le_of_lt c.hlam_pos) 2) (Real.sqrt_nonneg _)
    have hr_sq : r ^ 2 = c.lam ^ 5 / c.eta := by
      dsimp [r]
      rw [mul_pow, Real.sq_sqrt (div_nonneg (le_of_lt c.hlam_pos) (le_of_lt c.heta_pos))]
      have heta_ne : c.eta ≠ 0 := ne_of_gt c.heta_pos
      field_simp [heta_ne]
    have hr_sq_lt : r ^ 2 < 1 := by
      rw [hr_sq]
      exact (div_lt_one c.heta_pos).mpr hfin
    have hr_lt : r < 1 := by nlinarith
    have hgeom : HasSum (fun n => r ^ n) (1 - r)⁻¹ := hasSum_geometric_of_lt_one hr_nn hr_lt
    have hscaled : HasSum (fun n => c.turnover 0 * r ^ n) (c.turnover 0 * (1 - r)⁻¹) :=
      hgeom.mul_left (c.turnover 0)
    have hfun : (fun n => c.turnover 0 * r ^ n) = c.turnover := by
      ext n
      exact ((step39_cascade_reynolds_and_turnover_exact_scaling c n).2.2.1).symm
    rw [hfun] at hscaled
    simpa [div_eq_mul_inv, r] using hscaled
  · intro heta_lt
    have heta_nn : 0 ≤ c.eta := le_of_lt c.heta_pos
    have hgeom : HasSum (fun n => c.eta ^ n) (1 - c.eta)⁻¹ := hasSum_geometric_of_lt_one heta_nn heta_lt
    have hscaled : HasSum (fun n => ((1 - c.eta) * c.e0) * c.eta ^ n)
        (((1 - c.eta) * c.e0) * (1 - c.eta)⁻¹) := hgeom.mul_left ((1 - c.eta) * c.e0)
    have h1 : 1 - c.eta ≠ 0 := sub_ne_zero.mpr (ne_of_gt heta_lt)
    have hsum_val : ((1 - c.eta) * c.e0) * (1 - c.eta)⁻¹ = c.e0 := by
      field_simp [h1]
    have hfun : (fun n => ((1 - c.eta) * c.e0) * c.eta ^ n) =
        (fun n => (1 - c.eta) * c.energy n) := by
      ext n
      unfold IterativeCascadeParams.energy
      ring
    rw [hfun, hsum_val] at hscaled
    exact hscaled
  · intro n
    unfold IterativeCascadeParams.enstrophyDensity IterativeCascadeParams.energy IterativeCascadeParams.length
    simp only [pow_zero, mul_one]
    have hl0_ne : c.l0 ≠ 0 := ne_of_gt c.hl0
    have hlam_ne : c.lam ≠ 0 := ne_of_gt c.hlam_pos
    rw [mul_pow, div_pow, ← pow_mul, ← pow_mul]
    field_simp [hl0_ne, hlam_ne]
    rw [mul_comm 2 n]
  · intro hgrow M
    have hlam2_pos : 0 < c.lam ^ 2 := pow_pos c.hlam_pos 2
    have hgt1 : 1 < c.eta / c.lam ^ 2 := (one_lt_div hlam2_pos).mpr hgrow
    have hOm0_pos : 0 < c.enstrophyDensity 0 := by
      unfold IterativeCascadeParams.enstrophyDensity IterativeCascadeParams.energy IterativeCascadeParams.length
      simp only [pow_zero, mul_one]
      exact div_pos c.he0 (pow_pos c.hl0 2)
    obtain ⟨n, hn⟩ := pow_unbounded_of_one_lt (max M 1 / c.enstrophyDensity 0) hgt1
    refine ⟨n, ?_⟩
    have hOm_n : c.enstrophyDensity n = c.enstrophyDensity 0 * (c.eta / c.lam ^ 2) ^ n := by
      unfold IterativeCascadeParams.enstrophyDensity IterativeCascadeParams.energy IterativeCascadeParams.length
      simp only [pow_zero, mul_one]
      have hl0_ne : c.l0 ≠ 0 := ne_of_gt c.hl0
      have hlam_ne : c.lam ≠ 0 := ne_of_gt c.hlam_pos
      rw [mul_pow, div_pow, ← pow_mul, ← pow_mul]
      field_simp [hl0_ne, hlam_ne]
      rw [mul_comm 2 n]
    have h1 : max M 1 < c.enstrophyDensity 0 * (c.eta / c.lam ^ 2) ^ n := by
      rw [mul_comm]
      exact (div_lt_iff₀ hOm0_pos).mp hn
    have h2 : M ≤ max M 1 := le_max_left M 1
    linarith

/-- **Theorem 7 — Main High-Re Iterative Cascade Obstruction (`η < λ`)**:
whenever energy handoff efficiency drops below spatial contraction (`η < λ`), for **EVERY**
viscosity `ν > 0` and **EVERY** viscous arrest threshold `Re_crit > 0`:
1. The Reynolds number decreases strictly at every handoff (`Re_{n+1} < Re_n`);
2. There exists a finite generation `N*` such that `∀ n ≥ N*, Re_n < Re_crit`. -/
theorem step39_subcritical_handoff_unconditional_viscous_arrest
    (c : IterativeCascadeParams)
    (hsub : c.eta < c.lam) :
    (∀ n : ℕ, c.reynolds (n + 1) < c.reynolds n) ∧
    (∀ reCrit : ℝ, 0 < reCrit → ∃ Nstar : ℕ, ∀ n ≥ Nstar, c.reynolds n < reCrit) := by
  have hRe_pos : ∀ n, 0 < c.reynolds n := by
    intro n
    unfold IterativeCascadeParams.reynolds
    have he_n : 0 < c.energy n := mul_pos c.he0 (pow_pos c.heta_pos n)
    have hl_n : 0 < c.length n := mul_pos c.hl0 (pow_pos c.hlam_pos n)
    exact div_pos (Real.sqrt_pos.mpr he_n) (mul_pos c.hnu (Real.sqrt_pos.mpr hl_n))
  have hratio_pos : 0 < c.eta / c.lam := div_pos c.heta_pos c.hlam_pos
  have hratio_lt1 : c.eta / c.lam < 1 := (div_lt_one c.hlam_pos).mpr hsub
  refine ⟨?_, ?_⟩
  · intro n
    have hs_n := (step39_cascade_reynolds_and_turnover_exact_scaling c n).2.1
    have hs_n1 := (step39_cascade_reynolds_and_turnover_exact_scaling c (n + 1)).2.1
    have hsq_lt : (c.reynolds (n + 1)) ^ 2 < (c.reynolds n) ^ 2 := by
      rw [hs_n1, hs_n, pow_succ (c.eta / c.lam) n, ← mul_assoc]
      have hpos : 0 < (c.reynolds 0) ^ 2 * (c.eta / c.lam) ^ n :=
        mul_pos (sq_pos_of_pos (hRe_pos 0)) (pow_pos hratio_pos n)
      simpa using mul_lt_mul_of_pos_left hratio_lt1 hpos
    nlinarith [hRe_pos n, hRe_pos (n + 1)]
  · intro reCrit hcrit
    let r : ℝ := c.eta / c.lam
    have htarget : 0 < (reCrit / c.reynolds 0) ^ 2 :=
      sq_pos_of_pos (div_pos hcrit (hRe_pos 0))
    obtain ⟨Nstar, hN⟩ := exists_pow_lt_of_lt_one htarget hratio_lt1
    refine ⟨Nstar, ?_⟩
    intro n hn
    have hpow : r ^ n ≤ r ^ Nstar :=
      pow_le_pow_of_le_one (le_of_lt hratio_pos) (le_of_lt hratio_lt1) hn
    have hs_n := (step39_cascade_reynolds_and_turnover_exact_scaling c n).2.1
    have hsq_re : (c.reynolds n) ^ 2 < reCrit ^ 2 := by
      rw [hs_n]
      have hr0_pos : 0 < (c.reynolds 0) ^ 2 := sq_pos_of_pos (hRe_pos 0)
      have hstep1 : r ^ n < (reCrit / c.reynolds 0) ^ 2 := lt_of_le_of_lt hpow hN
      have hstep2 : (c.reynolds 0) ^ 2 * r ^ n < (c.reynolds 0) ^ 2 * (reCrit / c.reynolds 0) ^ 2 :=
        mul_lt_mul_of_pos_left hstep1 hr0_pos
      have hre0_ne : c.reynolds 0 ≠ 0 := ne_of_gt (hRe_pos 0)
      have hid : (c.reynolds 0) ^ 2 * (reCrit / c.reynolds 0) ^ 2 = reCrit ^ 2 := by
        field_simp [hre0_ne]
      linarith [hstep2, hid]
    nlinarith [hRe_pos n, hcrit]

/-- **Theorem 8 — Leray–Hopf Twist-Amplified Viscous Burn Runaway Feedback Arrest**:
for any dynamic sequence `(E_n, L_n, Re_n)` obeying spatial contraction `L_{n+1} = λ L_n` (`λ ∈ (0, 1)`)
and twist-amplified viscous energy burn `E_{n+1} ≤ E_n (1 - c_d(1 + κ_twist) / Re_n)`:
if at some generation `n₀`, `Re_{n₀} < c_d(1 + κ_twist) / (1 - λ)`, then the effective handoff
ratio satisfies `E_{n₀+1}/E_{n₀} < λ`, triggering strict monotonic Reynolds collapse `Re_{n+1} < Re_n`
and uniform geometric contraction `Re_{n₀+k}² ≤ ρᵏ Re_{n₀}²` (`ρ < 1`) for **every** subsequent
generation `k ≥ 0`. -/
theorem step39_leray_hopf_twist_burn_feedback_runaway_arrest
    (E L Re : ℕ → ℝ)
    (lam nu cd kappaTwist : ℝ)
    (n0 : ℕ)
    (hlam_pos : 0 < lam)
    (hlam_lt : lam < 1)
    (hnu : 0 < nu)
    (hcd : 0 < cd)
    (hk : 0 ≤ kappaTwist)
    (hL_pos : ∀ n, 0 < L n)
    (hL_step : ∀ n, L (n + 1) = lam * L n)
    (hE_pos : ∀ n, 0 < E n)
    (hRe_def : ∀ n, Re n = Real.sqrt (E n) / (nu * Real.sqrt (L n)))
    (hburn : ∀ n, E (n + 1) ≤ E n * (1 - cd * (1 + kappaTwist) / Re n))
    (htrigger : Re n0 < cd * (1 + kappaTwist) / (1 - lam)) :
    let rho := (1 - cd * (1 + kappaTwist) / Re n0) / lam
    E (n0 + 1) / E n0 < lam ∧
    0 ≤ rho ∧ rho < 1 ∧
    (∀ k : ℕ, Re (n0 + k + 1) < Re (n0 + k) ∧
      (Re (n0 + k)) ^ 2 ≤ rho ^ k * (Re n0) ^ 2) := by
  intro rho
  have hRe_pos : ∀ n, 0 < Re n := fun n => by
    rw [hRe_def]
    exact div_pos (Real.sqrt_pos.mpr (hE_pos n)) (mul_pos hnu (Real.sqrt_pos.mpr (hL_pos n)))
  have hburn_num_pos : 0 < cd * (1 + kappaTwist) := by positivity
  have h1_lam_pos : 0 < 1 - lam := sub_pos.mpr hlam_lt
  have hfrac_gt : 1 - lam < cd * (1 + kappaTwist) / Re n0 := by
    have hmul : (1 - lam) * Re n0 < cd * (1 + kappaTwist) := by
      have := (lt_div_iff₀ h1_lam_pos).mp htrigger
      linarith
    exact (lt_div_iff₀ (hRe_pos n0)).mpr (by linarith)
  have hcap_lt_lam : 1 - cd * (1 + kappaTwist) / Re n0 < lam := by linarith
  have hstep_ratio_lt : ∀ m, Re m ≤ Re n0 → E (m + 1) / E m ≤ rho * lam := by
    intro m hm
    have hE_m : 0 < E m := hE_pos m
    have hdiv_le : E (m + 1) / E m ≤ 1 - cd * (1 + kappaTwist) / Re m :=
      (div_le_iff₀ hE_m).mpr (by rw [mul_comm]; exact hburn m)
    have hfrac_le : cd * (1 + kappaTwist) / Re n0 ≤ cd * (1 + kappaTwist) / Re m :=
      div_le_div_of_nonneg_left (le_of_lt hburn_num_pos) (hRe_pos m) hm
    have hrho_lam : rho * lam = 1 - cd * (1 + kappaTwist) / Re n0 := by
      dsimp [rho]
      field_simp [ne_of_gt hlam_pos]
    linarith
  have hrho_nn : 0 ≤ rho := by
    have hE_ratio_pos : 0 < E (n0 + 1) / E n0 := div_pos (hE_pos (n0 + 1)) (hE_pos n0)
    have h1 : E (n0 + 1) / E n0 ≤ rho * lam := hstep_ratio_lt n0 le_rfl
    have hrl_pos : 0 < rho * lam := lt_of_lt_of_le hE_ratio_pos h1
    nlinarith
  have hrho_lt : rho < 1 := by
    dsimp [rho]
    exact (div_lt_one hlam_pos).mpr hcap_lt_lam
  have hE0_lt : E (n0 + 1) / E n0 < lam := by
    have h1 : E (n0 + 1) / E n0 ≤ rho * lam := hstep_ratio_lt n0 le_rfl
    have h2 : rho * lam < 1 * lam := mul_lt_mul_of_pos_right hrho_lt hlam_pos
    linarith
  have hRe_sq_step : ∀ m, (Re (m + 1)) ^ 2 = ((E (m + 1) / E m) / lam) * (Re m) ^ 2 := by
    intro m
    rw [hRe_def (m + 1), hRe_def m, div_pow, div_pow, mul_pow, mul_pow,
      Real.sq_sqrt (le_of_lt (hE_pos (m + 1))), Real.sq_sqrt (le_of_lt (hL_pos (m + 1))),
      Real.sq_sqrt (le_of_lt (hE_pos m)), Real.sq_sqrt (le_of_lt (hL_pos m)), hL_step m]
    have hnu_ne : nu ≠ 0 := ne_of_gt hnu
    have hEm_ne : E m ≠ 0 := ne_of_gt (hE_pos m)
    have hLm_ne : L m ≠ 0 := ne_of_gt (hL_pos m)
    have hlam_ne : lam ≠ 0 := ne_of_gt hlam_pos
    field_simp [hnu_ne, hEm_ne, hLm_ne, hlam_ne]
  have hind : ∀ k : ℕ, Re (n0 + k) ≤ Re n0 ∧ (Re (n0 + k)) ^ 2 ≤ rho ^ k * (Re n0) ^ 2 := by
    intro k
    induction k with
    | zero =>
      simp only [Nat.add_zero, pow_zero, one_mul]
      exact ⟨le_rfl, le_rfl⟩
    | succ k ih =>
      have hk_le : Re (n0 + k) ≤ Re n0 := ih.1
      have hrat : (E (n0 + k + 1) / E (n0 + k)) / lam ≤ rho := by
        have h1 := hstep_ratio_lt (n0 + k) hk_le
        have h2 : (E (n0 + k + 1) / E (n0 + k)) / lam ≤ (rho * lam) / lam :=
          div_le_div_of_nonneg_right h1 (le_of_lt hlam_pos)
        have hlam_ne : lam ≠ 0 := ne_of_gt hlam_pos
        simpa [hlam_ne] using h2
      have hsq_le : (Re (n0 + k + 1)) ^ 2 ≤ rho * (Re (n0 + k)) ^ 2 := by
        rw [hRe_sq_step (n0 + k)]
        exact mul_le_mul_of_nonneg_right hrat (sq_nonneg _)
      have hsq_lt : (Re (n0 + k + 1)) ^ 2 < (Re (n0 + k)) ^ 2 := by
        have hpos : 0 < (Re (n0 + k)) ^ 2 := sq_pos_of_pos (hRe_pos (n0 + k))
        have h1 : rho * (Re (n0 + k)) ^ 2 < 1 * (Re (n0 + k)) ^ 2 :=
          mul_lt_mul_of_pos_right hrho_lt hpos
        linarith
      have hstep_lt : Re (n0 + k + 1) < Re (n0 + k) := by
        nlinarith [hRe_pos (n0 + k + 1), hRe_pos (n0 + k)]
      have hle_n0 : Re (n0 + (k + 1)) ≤ Re n0 := by
        rw [← Nat.add_assoc]
        exact le_trans (le_of_lt hstep_lt) hk_le
      have hpow_le : (Re (n0 + (k + 1))) ^ 2 ≤ rho ^ (k + 1) * (Re n0) ^ 2 := by
        rw [show n0 + (k + 1) = n0 + k + 1 by omega, pow_succ rho k]
        calc
          (Re (n0 + k + 1)) ^ 2 ≤ rho * (Re (n0 + k)) ^ 2 := hsq_le
          _ ≤ rho * (rho ^ k * (Re n0) ^ 2) := mul_le_mul_of_nonneg_left ih.2 hrho_nn
          _ = (rho ^ k * rho) * (Re n0) ^ 2 := by ring
      exact ⟨hle_n0, hpow_le⟩
  refine ⟨hE0_lt, hrho_nn, hrho_lt, ?_⟩
  intro k
  obtain ⟨hk_le, hk_pow⟩ := hind k
  have hrat : (E (n0 + k + 1) / E (n0 + k)) / lam ≤ rho := by
    have h1 := hstep_ratio_lt (n0 + k) hk_le
    have h2 : (E (n0 + k + 1) / E (n0 + k)) / lam ≤ (rho * lam) / lam :=
      div_le_div_of_nonneg_right h1 (le_of_lt hlam_pos)
    have hlam_ne : lam ≠ 0 := ne_of_gt hlam_pos
    simpa [hlam_ne] using h2
  have hsq_le : (Re (n0 + k + 1)) ^ 2 ≤ rho * (Re (n0 + k)) ^ 2 := by
    rw [hRe_sq_step (n0 + k)]
    exact mul_le_mul_of_nonneg_right hrat (sq_nonneg _)
  have hsq_lt : (Re (n0 + k + 1)) ^ 2 < (Re (n0 + k)) ^ 2 := by
    have hpos : 0 < (Re (n0 + k)) ^ 2 := sq_pos_of_pos (hRe_pos (n0 + k))
    have h1 : rho * (Re (n0 + k)) ^ 2 < 1 * (Re (n0 + k)) ^ 2 :=
      mul_lt_mul_of_pos_right hrho_lt hpos
    linarith
  have hstep_lt : Re (n0 + k + 1) < Re (n0 + k) := by
    nlinarith [hRe_pos (n0 + k + 1), hRe_pos (n0 + k)]
  exact ⟨hstep_lt, hk_pow⟩

/-- **Theorem 9 — Exact Surviving High-Re Cascade Loophole (`λ ≤ η ≤ 1`)**:
any infinite finite-time cascade (`λ⁵ < η ≤ 1`) that resists viscous arrest uniformly
(`∃ Re_crit > 0, ∀ n, Re_crit ≤ Re_n`) MUST simultaneously satisfy `λ ≤ η ≤ 1` and non-decaying
Reynolds numbers (`∀ n, Re₀ ≤ Re_n`); moreover, under twist-amplified viscous burn
`η ≤ 1 - c_d(1 + κ_twist)/Re₀`, initial Reynolds MUST clear `c_d(1 + κ_twist) / (1 - λ) ≤ Re₀`. -/
theorem step39_surviving_high_re_cascade_loophole_necessary_conditions
    (c : IterativeCascadeParams)
    (_hfin : c.lam ^ 5 < c.eta)
    (hpersist : ∃ reCrit : ℝ, 0 < reCrit ∧ ∀ n : ℕ, reCrit ≤ c.reynolds n) :
    (c.lam ≤ c.eta ∧ c.eta ≤ 1) ∧
    (∀ n : ℕ, c.reynolds 0 ≤ c.reynolds n) ∧
    (∀ cd kappaTwist : ℝ, 0 < cd → 0 ≤ kappaTwist →
      c.eta ≤ 1 - cd * (1 + kappaTwist) / c.reynolds 0 →
      cd * (1 + kappaTwist) / (1 - c.lam) ≤ c.reynolds 0) := by
  rcases hpersist with ⟨reCrit, hcrit_pos, hbound⟩
  have hlam_le_eta : c.lam ≤ c.eta := by
    by_contra hlt
    have hsub : c.eta < c.lam := lt_of_not_ge hlt
    obtain ⟨_, harrest⟩ := step39_subcritical_handoff_unconditional_viscous_arrest c hsub
    obtain ⟨Nstar, hN⟩ := harrest reCrit hcrit_pos
    have h1 := hN Nstar le_rfl
    have h2 := hbound Nstar
    linarith
  have hRe_pos : ∀ n, 0 < c.reynolds n := fun n => by
    unfold IterativeCascadeParams.reynolds
    exact div_pos (Real.sqrt_pos.mpr (mul_pos c.he0 (pow_pos c.heta_pos n)))
      (mul_pos c.hnu (Real.sqrt_pos.mpr (mul_pos c.hl0 (pow_pos c.hlam_pos n))))
  have hRe_nondec : ∀ n : ℕ, c.reynolds 0 ≤ c.reynolds n := by
    intro n
    have hs := (step39_cascade_reynolds_and_turnover_exact_scaling c n).2.1
    have hge1 : 1 ≤ c.eta / c.lam := (one_le_div c.hlam_pos).mpr hlam_le_eta
    have hpow_ge1 : 1 ≤ (c.eta / c.lam) ^ n := one_le_pow₀ hge1
    have hsq_ge : (c.reynolds 0) ^ 2 ≤ (c.reynolds n) ^ 2 := by
      rw [hs]
      exact le_mul_of_one_le_right (sq_nonneg _) hpow_ge1
    nlinarith [hRe_pos 0, hRe_pos n]
  refine ⟨⟨hlam_le_eta, c.heta_le⟩, hRe_nondec, ?_⟩
  intro cd kappaTwist _ _ hburn0
  have h1_lam_pos : 0 < 1 - c.lam := sub_pos.mpr c.hlam_lt
  rw [div_le_iff₀ h1_lam_pos]
  have hdiv : cd * (1 + kappaTwist) / c.reynolds 0 ≤ 1 - c.lam := by linarith
  have hmul := (div_le_iff₀ (hRe_pos 0)).mp hdiv
  linarith

/-- **Theorem 10 — Explicit Route-2, `f_dir = 1/2` Twist-Brake & Loophole Witness Certificate**:
concrete rational realizations matching Experiments #9–#10:
1. Planar shear `(1, 0, -1)` gives `route2GapIndex = 1` and axisymmetric `(2, -1, -1)` gives `0`;
2. `f_dir = 1/2` directional-twist witness (`P_mag = 5, P_dir = 5, ν = 1/1000, S_ω = 1/200`)
   satisfies `dΩ ≤ 0` and `pDir / pTotal = 1/2`;
3. Subcritical arrest (`λ = 1/2, η = 1/4`) shrinks `Re₂ = Re₀ / 2`;
4. Surviving loophole (`λ = 1/2, η = 3/4 ≥ λ`) satisfies `λ⁵ = 1/32 < 3/4` and `Re₁² = (3/2) Re₀²`. -/
theorem step39_explicit_route2_twist_and_cascade_loophole_certificate :
    route2GapIndex 1 0 (-1) = 1 ∧
    route2GapIndex 2 (-1) (-1) = 0 ∧
    (let b : EnstrophyTwistBudget :=
        { nu := 1 / 1000
          pMag := 5
          pDir := 5
          stretching := 1 / 200
          hnu := by norm_num
          hpMag := by norm_num
          hpDir := by norm_num };
      b.pDir / b.pTotal = 1 / 2 ∧ b.dOmega ≤ 0) ∧
    (let cSub : IterativeCascadeParams :=
        { l0 := 1
          e0 := 1
          nu := 1 / 1000
          lam := 1 / 2
          eta := 1 / 4
          hl0 := by norm_num
          he0 := by norm_num
          hnu := by norm_num
          hlam_pos := by norm_num
          hlam_lt := by norm_num
          heta_pos := by norm_num
          heta_le := by norm_num };
      cSub.reynolds 2 = cSub.reynolds 0 / 2) ∧
    (let cLoop : IterativeCascadeParams :=
        { l0 := 1
          e0 := 1
          nu := 1 / 1000
          lam := 1 / 2
          eta := 3 / 4
          hl0 := by norm_num
          he0 := by norm_num
          hnu := by norm_num
          hlam_pos := by norm_num
          hlam_lt := by norm_num
          heta_pos := by norm_num
          heta_le := by norm_num };
      cLoop.lam ^ 5 < cLoop.eta ∧
      (cLoop.reynolds 1) ^ 2 = (3 / 2 : ℝ) * (cLoop.reynolds 0) ^ 2) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold route2GapIndex; norm_num
  · unfold route2GapIndex; norm_num
  · dsimp only
    unfold EnstrophyTwistBudget.pTotal EnstrophyTwistBudget.dOmega
    norm_num
  · dsimp only
    have hre := (step39_cascade_reynolds_and_turnover_exact_scaling
      { l0 := 1, e0 := 1, nu := 1 / 1000, lam := 1 / 2, eta := 1 / 4
        hl0 := by norm_num, he0 := by norm_num, hnu := by norm_num
        hlam_pos := by norm_num, hlam_lt := by norm_num
        heta_pos := by norm_num, heta_le := by norm_num } 2).1
    rw [hre]
    have hsqrt : Real.sqrt ((1 / 4 : ℝ) / (1 / 2)) ^ 2 = 1 / 2 := by
      rw [Real.sq_sqrt (by norm_num)]
      norm_num
    rw [hsqrt]
    ring
  · dsimp only
    constructor
    · norm_num
    · have hsq := (step39_cascade_reynolds_and_turnover_exact_scaling
        { l0 := 1, e0 := 1, nu := 1 / 1000, lam := 1 / 2, eta := 3 / 4
          hl0 := by norm_num, he0 := by norm_num, hnu := by norm_num
          hlam_pos := by norm_num, hlam_lt := by norm_num
          heta_pos := by norm_num, heta_le := by norm_num } 1).2.1
      rw [hsq]
      norm_num
      ring

end NavierStokesContinuum
