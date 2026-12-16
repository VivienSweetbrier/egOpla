module

public import Mathlib.Analysis.Fourier.AddCircle
public import Mathlib.MeasureTheory.Integral.Pi
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity

/-!
# Step 27 (`NavierStokesContinuum.Torus3D`)
Continuum 3-Torus (`Torus3 = Fin 3 → AddCircle 1`) with normalized product Haar
probability measure `torus3Haar`, real 3D vector/matrix primitives (`Vec3R`, `Mat3R`),
trace-free strain predicates, Okubo-Weiss scalar, 3D Riesz Fourier symbol `rieszSymbol3R`,
and 3D Fourier characters `fourierChar3`.

Scope & Governance (`probabilistic_structural`):
- `external_forcing_f_identically_zero := true` (unforced 3D incompressible case `f ≡ 0`).
- Standalone `Steps 2 → 26` in `bsa-r/lean/` remain untouched and 100% constructive
  (zero `Classical.choice`).
- This continuum Mathlib4 library (`Step 27`) uses Lean's standard classical real-analysis
  axioms `[propext, Classical.choice, Quot.sound]`, with **0 `sorryAx`** and **0 custom axioms**.
- Establishes the continuum `T^3` foundation; unconditional global Sobolev regularity
  for Navier-Stokes weak solutions remains open.
-/

@[expose] public section

noncomputable section

namespace NavierStokesContinuum

def external_forcing_f_identically_zero : Bool := true

/-- Unit-period 3-torus `T^3 = (R / Z)^3`. -/
abbrev Torus3 := Fin 3 → AddCircle (1 : ℝ)

instance instFactZeroLtOne : Fact ((0 : ℝ) < 1) := ⟨by norm_num⟩

/-- Normalized product Haar probability measure on `T^3`. -/
noncomputable def torus3Haar : MeasureTheory.Measure Torus3 :=
  MeasureTheory.Measure.pi (fun _ : Fin 3 => AddCircle.haarAddCircle (T := (1 : ℝ)))

instance instIsProbabilityMeasureTorus3Haar :
    MeasureTheory.IsProbabilityMeasure torus3Haar := by
  unfold torus3Haar
  infer_instance

theorem step27_torus3Haar_univ : torus3Haar Set.univ = 1 :=
  MeasureTheory.measure_univ

/-- Continuum real 3D vector and matrix types. -/
abbrev Vec3R := Fin 3 → ℝ
abbrev Mat3R := Matrix (Fin 3) (Fin 3) ℝ

def dot3R (u v : Vec3R) : ℝ := ∑ i : Fin 3, u i * v i

def normSq3R (u : Vec3R) : ℝ := dot3R u u

def frobSq3R (A : Mat3R) : ℝ := ∑ i : Fin 3, ∑ j : Fin 3, (A i j) ^ 2

def IsSym3R (A : Mat3R) : Prop := A.transpose = A

def IsSymTraceFree3R (S : Mat3R) : Prop := IsSym3R S ∧ Matrix.trace S = 0

def okuboWeissRho (S : Mat3R) (w : Vec3R) : ℝ :=
  (1 / 2 : ℝ) * normSq3R w - frobSq3R S

def outer3R (u v : Vec3R) : Mat3R := Matrix.of fun i j => u i * v j

def quadForm3R (A : Mat3R) (v : Vec3R) : ℝ :=
  ∑ i : Fin 3, ∑ j : Fin 3, v i * A i j * v j

/-- Real 3D Calderón-Zygmund Riesz symbol `M(k) = (1/|k|^2) k k^T - (1/3) I`. -/
noncomputable def rieszSymbol3R (k : Vec3R) : Mat3R :=
  Matrix.of fun i j => (k i * k j) / normSq3R k - (if i = j then (1 / 3 : ℝ) else 0)

/-- 3D Fourier character `e^{2π i k · x}` on `Torus3`. -/
noncomputable def fourierChar3 (k : Fin 3 → ℤ) (x : Torus3) : ℂ :=
  ∏ j : Fin 3, (fourier (T := (1 : ℝ)) (k j) (x j) : ℂ)

theorem step27_normSq3R_nonneg (u : Vec3R) : 0 ≤ normSq3R u := by
  unfold normSq3R dot3R
  rw [Fin.sum_univ_three]
  have h0 : 0 ≤ u 0 * u 0 := mul_self_nonneg (u 0)
  have h1 : 0 ≤ u 1 * u 1 := mul_self_nonneg (u 1)
  have h2 : 0 ≤ u 2 * u 2 := mul_self_nonneg (u 2)
  positivity

theorem step27_frobSq3R_nonneg (A : Mat3R) : 0 ≤ frobSq3R A := by
  unfold frobSq3R
  refine Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem step27_normSq3R_pos_of_ne_zero {u : Vec3R} (hu : u ≠ 0) : 0 < normSq3R u := by
  unfold normSq3R dot3R
  rw [Fin.sum_univ_three]
  have h0 : 0 ≤ u 0 * u 0 := mul_self_nonneg (u 0)
  have h1 : 0 ≤ u 1 * u 1 := mul_self_nonneg (u 1)
  have h2 : 0 ≤ u 2 * u 2 := mul_self_nonneg (u 2)
  by_cases hu0 : u 0 = 0
  · by_cases hu1 : u 1 = 0
    · have hu2 : u 2 ≠ 0 := by
        intro hu2
        apply hu
        funext i
        fin_cases i <;> assumption
      have hpos : 0 < u 2 * u 2 := mul_self_pos.mpr hu2
      linarith
    · have hpos : 0 < u 1 * u 1 := mul_self_pos.mpr hu1
      linarith
  · have hpos : 0 < u 0 * u 0 := mul_self_pos.mpr hu0
    linarith

theorem step27_fourierChar3_zero (x : Torus3) : fourierChar3 0 x = 1 := by
  unfold fourierChar3
  simp

theorem step27_fourierChar3_norm (k : Fin 3 → ℤ) (x : Torus3) :
    ‖fourierChar3 k x‖ = 1 := by
  unfold fourierChar3
  rw [norm_prod]
  refine Finset.prod_eq_one fun j _ => ?_
  rw [fourier_apply, Circle.norm_coe]

theorem step27_fourierChar3_add (k m : Fin 3 → ℤ) (x : Torus3) :
    fourierChar3 (k + m) x = fourierChar3 k x * fourierChar3 m x := by
  unfold fourierChar3
  simp_rw [Pi.add_apply, fourier_add, Finset.prod_mul_distrib]

theorem step27_fourierChar3_star (k : Fin 3 → ℤ) (x : Torus3) :
    star (fourierChar3 k x) = fourierChar3 (-k) x := by
  unfold fourierChar3
  rw [Complex.star_def, map_prod]
  refine Finset.prod_congr rfl fun j _ => ?_
  rw [Pi.neg_apply, fourier_neg]

theorem step27_fourierChar3_continuous (k : Fin 3 → ℤ) :
    Continuous (fourierChar3 k) := by
  unfold fourierChar3
  refine continuous_finsetProd Finset.univ fun j _ => ?_
  exact (ContinuousMap.continuous (fourier (T := (1 : ℝ)) (k j))).comp (continuous_apply j)

end NavierStokesContinuum
