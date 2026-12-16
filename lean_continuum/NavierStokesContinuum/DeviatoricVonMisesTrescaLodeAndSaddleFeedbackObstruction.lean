module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import NavierStokesContinuum.KirchhoffK4WheatstoneBridgeAndProcrustesHolonomyObstruction

/-!
# Step 44 (`NavierStokesContinuum.DeviatoricVonMisesTrescaLodeAndSaddleFeedbackObstruction`)
Deviatoric Cauchy Stress Decomposition, von Mises–Tresca–Lode Invariants, Step 43 $K_4$
Bridge Penalty Identity, and Cybernetic Hyperbolic Saddle Feedback Obstruction:

1. **Cauchy Split, Tresca–von Mises Hexagon & $45^\circ$ Rotation (Theorems 1–4)**:
   - `step44_cauchy_hydrostatic_deviatoric_orthogonal_decomposition`
     (`isDeviatoric (deviatoricPart σ)`, `strainNormSq σ = 3 * (hydrostaticMean σ)^2 + strainNormSq (deviatoricPart σ)`,
     `vonMisesSq σ = (3 / 2) * strainNormSq (deviatoricPart σ)`, and hydrostatic shift invariance);
   - `step44_von_mises_tresca_lode_hexagon_equivalence`
     (`Real.sqrt 3 * trescaShear σ ≤ Real.sqrt (vonMisesSq σ) ≤ 2 * trescaShear σ` across all Lode angles);
   - `step44_45_degree_max_shear_rotation_theorem`
     (`rotatedShear2D s1 s2 θ = ((s2 - s1) / 2) * Real.sin (2 * θ)`, peak `|s2 - s1| / 2` at `π / 4`);
   - `step44_k4_bridge_penalty_equals_twice_von_mises_sq`
     (`sumSqCirculation (fromLoopFluxes c₁ c₂ c₃) = (c₁² + c₂² + c₃²) + 2 * vonMisesSq ⟨c₁, c₂, c₃⟩`).
2. **Betchov–Lode Bound, Hyperbolic Saddle & Cybernetic Contraction (Theorems 5–8)**:
   - `step44_betchov_lode_determinant_exact_sos_bound`
     (`(strainNormSq s)^3 - 54 * (strainDet s)^2 = 2 * (s₁ - s₂)^2 * (s₂ - s₃)^2 * (s₃ - s₁)^2 ≥ 0`);
   - `step44_hyperbolic_saddle_principal_stretching_and_triaxial_deficit`
     (`2 * strainNormSq s - 3 * s₁² = (s₂ - s₃)²`, `s₁ ≤ √(2/3) * √(strainNormSq s)`);
   - `step44_intermediate_eigenvector_alignment_halves_stretching_bound`
     (`6 * s₂² ≤ strainNormSq s`, `|s₂| ≤ √(strainNormSq s) / √6`, and minimax stretching bounds);
   - `step44_cybernetic_nonlinear_feedback_node_contraction_law`
     (stretching–dissipation contraction at general vs. intermediate-eigenvector-aligned saddles).
3. **Unified WQO Dichotomy & Numerical Witness (Theorems 9–10)**:
   - `step44_triaxial_saddle_k4_and_wqo_unified_obstruction_dichotomy`;
   - `step44_explicit_unbalanced_k4_von_mises_and_triaxial_saddle_certificate`.

`probabilistic_structural` (standard Lean classical axioms `[propext, Classical.choice, Quot.sound]`
only; `0` `sorryAx`, `0` custom axioms; proving unconditionally whether arbitrary large unforced
3D Navier–Stokes solutions prevent alignment with the maximum positive strain axis or sustained
supercritical $K_4$/nonplanar minor recurrence as `ν → 0` remains the open Clay Millennium Problem).
-/

@[expose] public section

noncomputable section

namespace NavierStokesContinuum

/-! ### Public Definitions (10) -/

/-- Three principal eigenvalues `(s₁, s₂, s₃)` of a symmetric 3D Cauchy stress or rate-of-strain tensor. -/
@[ext]
structure PrincipalStress3 where
  s1 : ℝ
  s2 : ℝ
  s3 : ℝ

/-- Hydrostatic mean normal stress `(s₁ + s₂ + s₃) / 3 = tr(σ) / 3`. -/
def hydrostaticMean (σ : PrincipalStress3) : ℝ :=
  (σ.s1 + σ.s2 + σ.s3) / 3

/-- Purely deviatoric tensor obtained by subtracting the hydrostatic mean from each diagonal entry. -/
def deviatoricPart (σ : PrincipalStress3) : PrincipalStress3 :=
  ⟨σ.s1 - hydrostaticMean σ, σ.s2 - hydrostaticMean σ, σ.s3 - hydrostaticMean σ⟩

/-- Trace-free / incompressible deviatoric predicate `s₁ + s₂ + s₃ = 0`. -/
def isDeviatoric (s : PrincipalStress3) : Prop :=
  s.s1 + s.s2 + s.s3 = 0

/-- Squared Frobenius norm `‖S‖_F² = s₁² + s₂² + s₃²` in principal axes. -/
def strainNormSq (s : PrincipalStress3) : ℝ :=
  s.s1 ^ 2 + s.s2 ^ 2 + s.s3 ^ 2

/-- Third principal invariant `det(S) = s₁ s₂ s₃`. -/
def strainDet (s : PrincipalStress3) : ℝ :=
  s.s1 * s.s2 * s.s3

/-- Squared von Mises equivalent stress `σ_vM² = ((s₁ - s₂)² + (s₂ - s₃)² + (s₃ - s₁)²) / 2`. -/
def vonMisesSq (σ : PrincipalStress3) : ℝ :=
  ((σ.s1 - σ.s2) ^ 2 + (σ.s2 - σ.s3) ^ 2 + (σ.s3 - σ.s1) ^ 2) / 2

/-- Tresca maximum shear stress `τ_max = max(|s₁ - s₂|, |s₂ - s₃|, |s₃ - s₁|) / 2`. -/
def trescaShear (σ : PrincipalStress3) : ℝ :=
  max |σ.s1 - σ.s2| (max |σ.s2 - σ.s3| |σ.s3 - σ.s1|) / 2

/-- Off-diagonal shear component `(s₂ - s₁) sin θ cos θ` obtained by rotating principal axes by `θ`. -/
def rotatedShear2D (s1 s2 θ : ℝ) : ℝ :=
  (s2 - s1) * Real.sin θ * Real.cos θ

/-- Normalized vortex stretching rate `ω̂ᵀ S ω̂ = s₁ u₁² + s₂ u₂² + s₃ u₃²` in strain eigenbasis. -/
def vortexStretchRate (s : PrincipalStress3) (u1 u2 u3 : ℝ) : ℝ :=
  s.s1 * u1 ^ 2 + s.s2 * u2 ^ 2 + s.s3 * u3 ^ 2

/-! ### Section 1: Cauchy Split, Tresca–von Mises Hexagon & 45° Shear Rotation (Theorems 1–4) -/

/-- **Step 44, Theorem 1 (Cauchy = Hydrostatic + Deviatoric Orthogonal Decomposition)**:
For any principal stress triple `σ`: its `deviatoricPart σ` is trace-free; total Frobenius
norm splits orthogonally as `strainNormSq σ = 3 * (hydrostaticMean σ)² + strainNormSq (deviatoricPart σ)`;
`vonMisesSq σ = (3 / 2) * strainNormSq (deviatoricPart σ)`; and adding any hydrostatic pressure
`p` leaves `deviatoricPart`, `vonMisesSq`, and `trescaShear` identically invariant. -/
theorem step44_cauchy_hydrostatic_deviatoric_orthogonal_decomposition
    (σ : PrincipalStress3) :
    isDeviatoric (deviatoricPart σ) ∧
    strainNormSq σ = 3 * (hydrostaticMean σ) ^ 2 + strainNormSq (deviatoricPart σ) ∧
    vonMisesSq σ = (3 / 2 : ℝ) * strainNormSq (deviatoricPart σ) ∧
    (∀ p : ℝ,
      let σp : PrincipalStress3 := ⟨σ.s1 + p, σ.s2 + p, σ.s3 + p⟩
      deviatoricPart σp = deviatoricPart σ ∧
      vonMisesSq σp = vonMisesSq σ ∧
      trescaShear σp = trescaShear σ) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [isDeviatoric, deviatoricPart, hydrostaticMean]
    ring
  · simp only [strainNormSq, deviatoricPart, hydrostaticMean]
    ring
  · simp only [vonMisesSq, strainNormSq, deviatoricPart, hydrostaticMean]
    ring
  · intro p σp
    refine ⟨?_, ?_, ?_⟩
    · ext <;> simp only [σp, deviatoricPart, hydrostaticMean] <;> ring
    · simp only [σp, vonMisesSq]
      ring
    · simp only [σp, trescaShear]
      have h12 : (σ.s1 + p) - (σ.s2 + p) = σ.s1 - σ.s2 := by ring
      have h23 : (σ.s2 + p) - (σ.s3 + p) = σ.s2 - σ.s3 := by ring
      have h31 : (σ.s3 + p) - (σ.s1 + p) = σ.s3 - σ.s1 := by ring
      rw [h12, h23, h31]

/-- **Step 44, Theorem 2 (von Mises–Tresca Lode-Angle Hexagon Equivalence)**:
For ordered principal stresses `σ.s1 ≥ σ.s2 ≥ σ.s3`, `trescaShear σ = (σ.s1 - σ.s3) / 2`,
the von Mises circle and Tresca hexagon bracket each other via exact identities
`vonMisesSq σ + (σ.s1 - σ.s2) * (σ.s2 - σ.s3) = (2 * trescaShear σ)²` and
`4 * vonMisesSq σ - 3 * (2 * trescaShear σ)² = (σ.s1 + σ.s3 - 2 * σ.s2)²`, yielding
`√3 * trescaShear σ ≤ √(vonMisesSq σ) ≤ 2 * trescaShear σ`. -/
theorem step44_von_mises_tresca_lode_hexagon_equivalence
    (σ : PrincipalStress3) (h12 : σ.s1 ≥ σ.s2) (h23 : σ.s2 ≥ σ.s3) :
    trescaShear σ = (σ.s1 - σ.s3) / 2 ∧
    vonMisesSq σ + (σ.s1 - σ.s2) * (σ.s2 - σ.s3) = (2 * trescaShear σ) ^ 2 ∧
    4 * vonMisesSq σ - 3 * (2 * trescaShear σ) ^ 2 = (σ.s1 + σ.s3 - 2 * σ.s2) ^ 2 ∧
    (3 * (2 * trescaShear σ) ^ 2 ≤ 4 * vonMisesSq σ ∧ vonMisesSq σ ≤ (2 * trescaShear σ) ^ 2) ∧
    (Real.sqrt 3 * trescaShear σ ≤ Real.sqrt (vonMisesSq σ) ∧
      Real.sqrt (vonMisesSq σ) ≤ 2 * trescaShear σ) := by
  have htresca : trescaShear σ = (σ.s1 - σ.s3) / 2 := by
    have ha12 : |σ.s1 - σ.s2| = σ.s1 - σ.s2 := abs_of_nonneg (sub_nonneg.mpr h12)
    have ha23 : |σ.s2 - σ.s3| = σ.s2 - σ.s3 := abs_of_nonneg (sub_nonneg.mpr h23)
    have ha31 : |σ.s3 - σ.s1| = σ.s1 - σ.s3 := by
      rw [abs_sub_comm]
      exact abs_of_nonneg (by linarith)
    unfold trescaShear
    rw [ha12, ha23, ha31]
    have hm23 : max (σ.s2 - σ.s3) (σ.s1 - σ.s3) = σ.s1 - σ.s3 := max_eq_right (by linarith)
    have hm13 : max (σ.s1 - σ.s2) (σ.s1 - σ.s3) = σ.s1 - σ.s3 := max_eq_right (by linarith)
    rw [hm23, hm13]
  have hid1 : vonMisesSq σ + (σ.s1 - σ.s2) * (σ.s2 - σ.s3) = (2 * trescaShear σ) ^ 2 := by
    rw [htresca]
    unfold vonMisesSq
    ring
  have hid2 : 4 * vonMisesSq σ - 3 * (2 * trescaShear σ) ^ 2 = (σ.s1 + σ.s3 - 2 * σ.s2) ^ 2 := by
    rw [htresca]
    unfold vonMisesSq
    ring
  have hprod_nonneg : 0 ≤ (σ.s1 - σ.s2) * (σ.s2 - σ.s3) :=
    mul_nonneg (sub_nonneg.mpr h12) (sub_nonneg.mpr h23)
  have hsq_nonneg : 0 ≤ (σ.s1 + σ.s3 - 2 * σ.s2) ^ 2 := sq_nonneg _
  have h3le4 : 3 * (2 * trescaShear σ) ^ 2 ≤ 4 * vonMisesSq σ := by linarith
  have hvm_le : vonMisesSq σ ≤ (2 * trescaShear σ) ^ 2 := by linarith
  have ht_nonneg : 0 ≤ trescaShear σ := by
    rw [htresca]
    linarith
  have hsqrt_lb : Real.sqrt 3 * trescaShear σ ≤ Real.sqrt (vonMisesSq σ) := by
    have hnonneg : 0 ≤ Real.sqrt 3 * trescaShear σ :=
      mul_nonneg (Real.sqrt_nonneg 3) ht_nonneg
    refine Real.le_sqrt_of_sq_le ?_
    rw [mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3)]
    linarith
  have hsqrt_ub : Real.sqrt (vonMisesSq σ) ≤ 2 * trescaShear σ :=
    (Real.sqrt_le_iff).2 ⟨by linarith, hvm_le⟩
  exact ⟨htresca, hid1, hid2, ⟨h3le4, hvm_le⟩, ⟨hsqrt_lb, hsqrt_ub⟩⟩

/-- **Step 44, Theorem 3 ($45^\circ$ Maximum Shear Plane Rotation Theorem)**:
Rotating 2D principal stresses `(s₁, s₂)` by angle `θ` generates shear
`rotatedShear2D s₁ s₂ θ = ((s₂ - s₁) / 2) * sin(2 θ)`, bounded everywhere by `|s₂ - s₁| / 2`,
and attaining the exact maximum magnitude `|s₂ - s₁| / 2` at `θ = π / 4`. -/
theorem step44_45_degree_max_shear_rotation_theorem
    (s1 s2 θ : ℝ) :
    rotatedShear2D s1 s2 θ = ((s2 - s1) / 2) * Real.sin (2 * θ) ∧
    |rotatedShear2D s1 s2 θ| ≤ |s2 - s1| / 2 ∧
    |rotatedShear2D s1 s2 (Real.pi / 4)| = |s2 - s1| / 2 := by
  have hform : ∀ phi : ℝ, rotatedShear2D s1 s2 phi = ((s2 - s1) / 2) * Real.sin (2 * phi) := by
    intro phi
    unfold rotatedShear2D
    rw [Real.sin_two_mul]
    ring
  refine ⟨hform θ, ?_, ?_⟩
  · rw [hform θ, abs_mul, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    exact mul_le_of_le_one_right (by positivity) (Real.abs_sin_le_one (2 * θ))
  · rw [hform (Real.pi / 4)]
    have harg : 2 * (Real.pi / 4) = Real.pi / 2 := by ring
    rw [harg, Real.sin_pi_div_two, mul_one, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]

/-- **Step 44, Theorem 4 (Step 43 K₄ Bridge Penalty Equals Twice von Mises Squared)**:
The Step 43 Kirchhoff $K_4$ unbalanced bridge penalty for loop fluxes `(c₁, c₂, c₃)` is
identically `2 * vonMisesSq ⟨c₁, c₂, c₃⟩`; `vonMisesSq ⟨c₁, c₂, c₃⟩ = 0` iff `c₁ = c₂ = c₃`;
and keeping all six edges of `fromLoopFluxes c₁ c₂ c₃` alive forces a genuinely triaxial
deviatoric loop state (`0 < vonMisesSq ⟨c₁, c₂, c₃⟩` and all three pairwise differences nonzero). -/
theorem step44_k4_bridge_penalty_equals_twice_von_mises_sq
    (c1 c2 c3 : ℝ) :
    sumSqCirculation (fromLoopFluxes c1 c2 c3) =
      (c1 ^ 2 + c2 ^ 2 + c3 ^ 2) + 2 * vonMisesSq ⟨c1, c2, c3⟩ ∧
    (vonMisesSq ⟨c1, c2, c3⟩ = 0 ↔ c1 = c2 ∧ c2 = c3) ∧
    (allSixNonzero (fromLoopFluxes c1 c2 c3) →
      0 < vonMisesSq ⟨c1, c2, c3⟩ ∧
      0 < |c1 - c2| ∧ 0 < |c2 - c3| ∧ 0 < |c3 - c1|) := by
  refine ⟨?_, ?_, ?_⟩
  · simp only [sumSqCirculation, fromLoopFluxes, vonMisesSq]
    ring
  · constructor
    · intro hvm
      simp only [vonMisesSq] at hvm
      have h12_sq : (c1 - c2) ^ 2 = 0 := by
        nlinarith [sq_nonneg (c2 - c3), sq_nonneg (c3 - c1)]
      have h23_sq : (c2 - c3) ^ 2 = 0 := by
        nlinarith [sq_nonneg (c1 - c2), sq_nonneg (c3 - c1)]
      exact ⟨sub_eq_zero.mp (sq_eq_zero_iff.mp h12_sq),
        sub_eq_zero.mp (sq_eq_zero_iff.mp h23_sq)⟩
    · rintro ⟨h12, h23⟩
      simp only [vonMisesSq, h12, h23]
      ring
  · intro hall
    rcases hall with ⟨hg01, hg02, hg03, _hg12, _hg13, _hg23⟩
    simp only [fromLoopFluxes] at hg01 hg02 hg03
    have hc12 : c1 - c2 ≠ 0 := fun h => hg02 (by linarith)
    have hc23 : c2 - c3 ≠ 0 := fun h => hg03 (by linarith)
    have hc31 : c3 - c1 ≠ 0 := fun h => hg01 (by linarith)
    have hvm_pos : 0 < vonMisesSq ⟨c1, c2, c3⟩ := by
      have hp : 0 < (c1 - c2) ^ 2 := sq_pos_of_ne_zero hc12
      unfold vonMisesSq
      nlinarith [sq_nonneg (c2 - c3), sq_nonneg (c3 - c1)]
    exact ⟨hvm_pos, abs_pos.mpr hc12, abs_pos.mpr hc23, abs_pos.mpr hc31⟩

/-! ### Section 2: Betchov–Lode Determinant, Hyperbolic Saddle & Cybernetic Contraction (Theorems 5–8) -/

/-- **Step 44, Theorem 5 (Betchov–Lode Exact Sum-of-Squares Determinant Bound)**:
For any trace-free rate-of-strain tensor `isDeviatoric s`, the cubic norm–determinant gap
factors as an exact nonnegative square:
`(strainNormSq s)³ - 54 * (strainDet s)² = 2 * (s₁ - s₂)² * (s₂ - s₃)² * (s₃ - s₁)² ≥ 0`,
which is strictly sharp whenever the strain state is triaxial (`s₁, s₂, s₃` pairwise distinct). -/
theorem step44_betchov_lode_determinant_exact_sos_bound
    (s : PrincipalStress3) (hs : isDeviatoric s) :
    (strainNormSq s) ^ 3 - 54 * (strainDet s) ^ 2 =
      2 * (s.s1 - s.s2) ^ 2 * (s.s2 - s.s3) ^ 2 * (s.s3 - s.s1) ^ 2 ∧
    54 * (strainDet s) ^ 2 ≤ (strainNormSq s) ^ 3 ∧
    (s.s1 ≠ s.s2 → s.s2 ≠ s.s3 → s.s3 ≠ s.s1 →
      54 * (strainDet s) ^ 2 < (strainNormSq s) ^ 3) := by
  have hs3 : s.s3 = -(s.s1 + s.s2) := by
    unfold isDeviatoric at hs
    linarith
  have hid : (strainNormSq s) ^ 3 - 54 * (strainDet s) ^ 2 =
      2 * (s.s1 - s.s2) ^ 2 * (s.s2 - s.s3) ^ 2 * (s.s3 - s.s1) ^ 2 := by
    simp only [strainNormSq, strainDet, hs3]
    ring
  have hnonneg : 0 ≤ 2 * (s.s1 - s.s2) ^ 2 * (s.s2 - s.s3) ^ 2 * (s.s3 - s.s1) ^ 2 := by
    positivity
  refine ⟨hid, by linarith, ?_⟩
  intro h12 h23 h31
  have hp1 : 0 < (s.s1 - s.s2) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr h12)
  have hp2 : 0 < (s.s2 - s.s3) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr h23)
  have hp3 : 0 < (s.s3 - s.s1) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr h31)
  have hpos : 0 < 2 * (s.s1 - s.s2) ^ 2 * (s.s2 - s.s3) ^ 2 * (s.s3 - s.s1) ^ 2 := by
    positivity
  linarith

/-- **Step 44, Theorem 6 (Hyperbolic Saddle Principal Stretching Cap & Triaxial Deficit)**:
At any divergence-free hyperbolic saddle (`isDeviatoric s`), `2 * strainNormSq s - 3 * s₁² = (s₂ - s₃)²`,
capping maximal axial stretching at `s₁ ≤ √(2 / 3) * √(strainNormSq s)` with strict deficit
`3 * s₁² < 2 * strainNormSq s` whenever the transverse axes are unbalanced (`s₂ ≠ s₃`). -/
theorem step44_hyperbolic_saddle_principal_stretching_and_triaxial_deficit
    (s : PrincipalStress3) (hs : isDeviatoric s) :
    2 * strainNormSq s - 3 * s.s1 ^ 2 = (s.s2 - s.s3) ^ 2 ∧
    3 * s.s1 ^ 2 ≤ 2 * strainNormSq s ∧
    s.s1 ≤ Real.sqrt (2 / 3) * Real.sqrt (strainNormSq s) ∧
    (s.s2 ≠ s.s3 → 3 * s.s1 ^ 2 < 2 * strainNormSq s) := by
  have hs3 : s.s3 = -(s.s1 + s.s2) := by
    unfold isDeviatoric at hs
    linarith
  have hid : 2 * strainNormSq s - 3 * s.s1 ^ 2 = (s.s2 - s.s3) ^ 2 := by
    simp only [strainNormSq, hs3]
    ring
  have hle : 3 * s.s1 ^ 2 ≤ 2 * strainNormSq s := by
    nlinarith [sq_nonneg (s.s2 - s.s3)]
  have hnorm_nonneg : 0 ≤ strainNormSq s := by
    unfold strainNormSq
    positivity
  have hsqrt : s.s1 ≤ Real.sqrt (2 / 3) * Real.sqrt (strainNormSq s) := by
    have hrhs : (Real.sqrt (2 / 3) * Real.sqrt (strainNormSq s)) ^ 2 = (2 / 3 : ℝ) * strainNormSq s := by
      rw [mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2 / 3), Real.sq_sqrt hnorm_nonneg]
    have hnonneg : 0 ≤ Real.sqrt (2 / 3) * Real.sqrt (strainNormSq s) :=
      mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    exact (abs_le_of_sq_le_sq' (by linarith) hnonneg).2
  refine ⟨hid, hle, hsqrt, ?_⟩
  intro h23
  have hp : 0 < (s.s2 - s.s3) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr h23)
  linarith

/-- **Step 44, Theorem 7 (Intermediate Strain-Axis Alignment Halves Stretching Bound)**:
For ordered trace-free eigenvalues `s₁ ≥ s₂ ≥ s₃` (`isDeviatoric s`), the intermediate
eigenvalue obeys `6 * s₂² ≤ strainNormSq s` (`|s₂| ≤ √(strainNormSq s) / √6` — half the
maximum eigenvalue variance factor `2/3`), while any unit vorticity direction `(u₁, u₂, u₃)`
satisfies `s₃ ≤ vortexStretchRate s u₁ u₂ u₃ ≤ s₁` and alignment `(0, 1, 0)` locks to `s₂`. -/
theorem step44_intermediate_eigenvector_alignment_halves_stretching_bound
    (s : PrincipalStress3) (hs : isDeviatoric s)
    (h12 : s.s1 ≥ s.s2) (h23 : s.s2 ≥ s.s3) :
    6 * s.s2 ^ 2 ≤ strainNormSq s ∧
    |s.s2| ≤ Real.sqrt (strainNormSq s) / Real.sqrt 6 ∧
    (∀ u1 u2 u3 : ℝ, u1 ^ 2 + u2 ^ 2 + u3 ^ 2 = 1 →
      s.s3 ≤ vortexStretchRate s u1 u2 u3 ∧ vortexStretchRate s u1 u2 u3 ≤ s.s1) ∧
    vortexStretchRate s 0 1 0 = s.s2 := by
  have hs3 : s.s3 = -(s.s1 + s.s2) := by
    unfold isDeviatoric at hs
    linarith
  have h6s2 : 6 * s.s2 ^ 2 ≤ strainNormSq s := by
    unfold strainNormSq
    rcases le_total 0 s.s2 with hs2_pos | hs2_neg
    · have h1 : s.s2 ^ 2 ≤ s.s1 ^ 2 := by nlinarith
      have h3 : 4 * s.s2 ^ 2 ≤ s.s3 ^ 2 := by
        have hm : 2 * s.s2 ≤ -s.s3 := by linarith
        nlinarith
      linarith
    · have h3 : s.s2 ^ 2 ≤ s.s3 ^ 2 := by nlinarith
      have h1 : 4 * s.s2 ^ 2 ≤ s.s1 ^ 2 := by
        have hm : -2 * s.s2 ≤ s.s1 := by linarith
        nlinarith
      linarith
  have hnorm_nonneg : 0 ≤ strainNormSq s := by
    unfold strainNormSq
    positivity
  have habs_s2 : |s.s2| ≤ Real.sqrt (strainNormSq s) / Real.sqrt 6 := by
    have hrhs : (Real.sqrt (strainNormSq s) / Real.sqrt 6) ^ 2 = strainNormSq s / 6 := by
      rw [div_pow, Real.sq_sqrt hnorm_nonneg, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 6)]
    have hnonneg : 0 ≤ Real.sqrt (strainNormSq s) / Real.sqrt 6 := by positivity
    exact abs_le.mpr (abs_le_of_sq_le_sq' (by linarith) hnonneg)
  refine ⟨h6s2, habs_s2, ?_, ?_⟩
  · intro u1 u2 u3 hu
    unfold vortexStretchRate
    have hs13 : s.s3 ≤ s.s1 := by linarith
    refine ⟨?_, ?_⟩
    · nlinarith [sq_nonneg u1, sq_nonneg u2, sq_nonneg u3]
    · nlinarith [sq_nonneg u1, sq_nonneg u2, sq_nonneg u3]
  · simp [vortexStretchRate]

/-- **Step 44, Theorem 8 (Cybernetic Nonlinear Feedback Node Contraction Law)**:
Models the enstrophy feedback equation `dΩ/dt = 2 (ω̂ᵀ S ω̂ - ν k_eff²) Ω` at a triaxial
splitting node (`isDeviatoric s`, `s₁ ≥ s₂ ≥ s₃`, unit direction `u₁² + u₂² + u₃² = 1`, `0 ≤ Ω`):
both general dissipation dominance `√(2 / 3) √‖S‖_F² ≤ ν k_eff²` and the weaker
intermediate-aligned threshold `√‖S‖_F² / √6 ≤ ν k_eff²` (`u = (0, 1, 0)`) enforce
non-positive feedback `2 * (vortexStretchRate s u₁ u₂ u₃ - ν * k_eff²) * Ω ≤ 0`. -/
theorem step44_cybernetic_nonlinear_feedback_node_contraction_law
    (s : PrincipalStress3) (hs : isDeviatoric s)
    (h12 : s.s1 ≥ s.s2) (h23 : s.s2 ≥ s.s3)
    (u1 u2 u3 nu k_eff Om : ℝ)
    (hu : u1 ^ 2 + u2 ^ 2 + u3 ^ 2 = 1) (hOm : 0 ≤ Om) :
    (Real.sqrt (2 / 3) * Real.sqrt (strainNormSq s) ≤ nu * k_eff ^ 2 →
      2 * (vortexStretchRate s u1 u2 u3 - nu * k_eff ^ 2) * Om ≤ 0) ∧
    (u1 = 0 ∧ u2 = 1 ∧ u3 = 0 →
      Real.sqrt (strainNormSq s) / Real.sqrt 6 ≤ nu * k_eff ^ 2 →
      2 * (vortexStretchRate s u1 u2 u3 - nu * k_eff ^ 2) * Om ≤ 0) := by
  have hs1_cap := (step44_hyperbolic_saddle_principal_stretching_and_triaxial_deficit s hs).2.2.1
  have halign := step44_intermediate_eigenvector_alignment_halves_stretching_bound s hs h12 h23
  have hstretch_ub : vortexStretchRate s u1 u2 u3 ≤ s.s1 := (halign.2.2.1 u1 u2 u3 hu).2
  refine ⟨?_, ?_⟩
  · intro hvisc
    have hdiff : vortexStretchRate s u1 u2 u3 - nu * k_eff ^ 2 ≤ 0 := by linarith
    nlinarith
  · rintro ⟨rfl, rfl, rfl⟩ hvisc_mid
    have hs2_abs : |s.s2| ≤ Real.sqrt (strainNormSq s) / Real.sqrt 6 := halign.2.1
    have hs2_le : s.s2 ≤ Real.sqrt (strainNormSq s) / Real.sqrt 6 :=
      le_trans (le_abs_self s.s2) hs2_abs
    have hval : vortexStretchRate s 0 1 0 = s.s2 := halign.2.2.2
    have hdiff : vortexStretchRate s 0 1 0 - nu * k_eff ^ 2 ≤ 0 := by linarith
    nlinarith

/-! ### Section 3: Unified WQO Dichotomy & Explicit Numerical Certificate (Theorems 9–10) -/

/-- **Step 44, Theorem 9 (Triaxial Saddle + Kirchhoff K₄ + WQO Unified Obstruction Dichotomy)**:
Composes Step 43's Kirchhoff `K₄` vs. WQO dichotomy (`step43_kirchhoff_k4_vs_holonomy_unified_obstruction_dichotomy`)
with Step 44's deviatoric invariants: persistent supercritical circulation in a WQO minor class
forces an infinite minor-monotone supercritical subsequence; every `allSixNonzero` `fromLoopFluxes`
`K₄` cage pays strictly positive von Mises bridge penalty `2 * vonMisesSq > 0`; and every strictly
triaxial deviatoric saddle obeys both `54 * (strainDet s)² < (strainNormSq s)³` and
`3 * s.s1² < 2 * strainNormSq s`. -/
theorem step44_triaxial_saddle_k4_and_wqo_unified_obstruction_dichotomy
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
    (∀ c1 c2 c3 : ℝ, allSixNonzero (fromLoopFluxes c1 c2 c3) →
      0 < vonMisesSq ⟨c1, c2, c3⟩ ∧
      sumSqCirculation (fromLoopFluxes c1 c2 c3) =
        (c1 ^ 2 + c2 ^ 2 + c3 ^ 2) + 2 * vonMisesSq ⟨c1, c2, c3⟩) ∧
    (∀ s : PrincipalStress3, isDeviatoric s →
      s.s1 ≠ s.s2 → s.s2 ≠ s.s3 → s.s3 ≠ s.s1 →
      54 * (strainDet s) ^ 2 < (strainNormSq s) ^ 3 ∧ 3 * s.s1 ^ 2 < 2 * strainNormSq s) ∧
    (∀ n : ℕ, (f n).g02 = 0 → (f n).g01 + (f n).g03 = 0 ∧ ¬ allSixNonzero (f n)) := by
  have hdich43 := step43_kirchhoff_k4_vs_holonomy_unified_obstruction_dichotomy
    minor hwqo G L E nu reFloor hnu hfloor hL_pos hE_pos hpersist f hf
  refine ⟨hdich43.1, ?_, ?_, ?_⟩
  · intro c1 c2 c3 hall
    have h4 := step44_k4_bridge_penalty_equals_twice_von_mises_sq c1 c2 c3
    exact ⟨(h4.2.2 hall).1, h4.1⟩
  · intro s hs h12 h23 h31
    exact ⟨(step44_betchov_lode_determinant_exact_sos_bound s hs).2.2 h12 h23 h31,
      (step44_hyperbolic_saddle_principal_stretching_and_triaxial_deficit s hs).2.2.2 h23⟩
  · intro n hbal
    exact (hdich43.2 n).2 hbal

/-- **Step 44, Theorem 10 (Explicit Unbalanced K₄ von Mises & Triaxial Saddle Certificate)**:
Verifies exact witnesses linking Experiment #15 and the deviatoric saddle bounds:
- Unbalanced `(1, 2, 4)`: `vonMisesSq = 7`, `2 * vonMisesSq = 14`, `sumSq = 35`, `trescaShear = 3 / 2`;
- Balanced `(2, 2, 4)`: `vonMisesSq = 4`, `(fromLoopFluxes 2 2 4).g02 = 0`;
- Axisymmetric pinch `⟨2, -1, -1⟩`: `isDeviatoric`, Betchov equality `54 * 2² = 6³ = 216`;
- Triaxial saddle `⟨3, -1, -2⟩`: `isDeviatoric`, `54 * 6² = 1944 < 2744 = 14³`,
  `3 * 3² = 27 < 28 = 2 * 14`, and intermediate-axis cap `6 * (-1)² = 6 ≤ 14`. -/
theorem step44_explicit_unbalanced_k4_von_mises_and_triaxial_saddle_certificate :
    let σ124 : PrincipalStress3 := ⟨1, 2, 4⟩
    let σ224 : PrincipalStress3 := ⟨2, 2, 4⟩
    let s_pinch : PrincipalStress3 := ⟨2, -1, -1⟩
    let s_triax : PrincipalStress3 := ⟨3, -1, -2⟩
    vonMisesSq σ124 = 7 ∧
    2 * vonMisesSq σ124 = 14 ∧
    sumSqCirculation (fromLoopFluxes 1 2 4) = 35 ∧
    trescaShear σ124 = 3 / 2 ∧
    vonMisesSq σ224 = 4 ∧
    (fromLoopFluxes 2 2 4).g02 = 0 ∧
    isDeviatoric s_pinch ∧
    54 * (strainDet s_pinch) ^ 2 = (strainNormSq s_pinch) ^ 3 ∧
    isDeviatoric s_triax ∧
    54 * (strainDet s_triax) ^ 2 < (strainNormSq s_triax) ^ 3 ∧
    3 * s_triax.s1 ^ 2 < 2 * strainNormSq s_triax ∧
    6 * s_triax.s2 ^ 2 ≤ strainNormSq s_triax := by
  intro σ124 σ224 s_pinch s_triax
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · norm_num [σ124, vonMisesSq]
  · norm_num [σ124, vonMisesSq]
  · norm_num [sumSqCirculation, fromLoopFluxes]
  · norm_num [σ124, trescaShear]
  · norm_num [σ224, vonMisesSq]
  · norm_num [fromLoopFluxes]
  · norm_num [s_pinch, isDeviatoric]
  · norm_num [s_pinch, strainDet, strainNormSq]
  · norm_num [s_triax, isDeviatoric]
  · norm_num [s_triax, strainDet, strainNormSq]
  · norm_num [s_triax, strainNormSq]
  · norm_num [s_triax, strainNormSq]

end NavierStokesContinuum
