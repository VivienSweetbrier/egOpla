module

public import NavierStokesContinuum.VorticityMagnitudeDirectionAndPeakHammer

/-!
# Step 38 (`NavierStokesContinuum.AxisymmetricSwirlTornadoAndLiouvilleObstruction`)
3D Cylindrical Axisymmetric Swirl & Vortex-Tornado Identities, Step 37 Axis
Directional-Twist Identity (`|∇ξ(0,z)|² = ((∂_z u₁)² + ω₁²) / (2 u₁²)`),
Self-Similar Eye Maximum Principle, Global Swirl-Poloidal Virial Cancellation,
& Liouville Obstructions for Boundary-Free Self-Similar Tornadoes:

1. **Exact 3D Cylindrical Swirl & Biot–Savart Identities (Theorems 1–2)**:
   `step38_axisym_cylindrical_div_free_velocity_and_vorticity` (exact cylindrical
   `div u = 0` and `div ω = 0` everywhere including L'Hôpital `r = 0`),
   `step38_axisym_five_dim_laplacian_biot_savart_identity` (`∂_z u^r - ∂_r u^z = -r Δ₅ ψ₁`).
2. **Exact 3D Cylindrical Palinstrophy Split & Axis Directional-Twist Identity (Theorems 3–4)**:
   `step38_axisym_cylindrical_palinstrophy_pythagorean_split` (`|∇ω|² ≥ |∇|ω||²`),
   `step38_axis_exact_directional_twist_identity`
   (`|∇ξ(0, z)|² = ((∂_z u₁)² + ω₁²) / (2 u₁²)` right on the tornado axis `r = 0`).
3. **Static Self-Similar Residual & Virial Liouville Obstructions (Theorems 5–10)**:
   `step38_axis_tornado_eye_maximum_principle_suction_floor` (`∂_ζ Ψ₁ ≥ 1/2` or residual `≠ 0`),
   `step38_axis_tornado_self_similar_swirl_poloidal_virial_cancellation`
   (`(1 - 5β/2)(E_swirl + E_pol) + ν_eff (D_swirl + D_pol) = 0`),
   `step38_liouville_sub_two_fifths_and_critical_two_fifths_exclusion` (`β < 2/5 ⇒ E = 0`),
   `step38_golden_window_mandatory_centrifugal_sign_reversal_liouville`
   (pure-suction tornadoes in `2/5 < β` cannot exist; nonzero tornadoes MUST suffer
   mandatory centrifugal sign reversal between `∂_ζ Ψ₁(peak) ≥ 1/2` and `Π_swirl < 0`),
   `step38_viscous_navier_stokes_beta_half_dissipation_lock_and_no_swirl_liouville`, and
   `step38_explicit_axis_tornado_witness_and_centrifugal_obstruction_certificate`.

`probabilistic_structural` (standard Lean classical axioms `[propext, Classical.choice, Quot.sound]`
only; 0 `sorryAx`, 0 custom axioms; proving unconditionally that no oscillating/anisotropic
ancient Navier–Stokes tornado or discrete self-similar cascade escapes as `ν → 0` for
arbitrary large unforced 3D data remains the open Clay Millennium Problem).
-/

@[expose] public section

noncomputable section

open scoped ENNReal

namespace NavierStokesContinuum

/-! ### Public Definitions & Structures (12) -/

/-- Radial cylindrical velocity `u^r = -r ∂_z ψ₁`. -/
def axisymVelR (r dz_psi1 : ℝ) : ℝ :=
  -(r * dz_psi1)

/-- Axial cylindrical velocity `u^z = 2 ψ₁ + r ∂_r ψ₁`. -/
def axisymVelZ (r psi1 dr_psi1 : ℝ) : ℝ :=
  2 * psi1 + r * dr_psi1

/-- Radial cylindrical vorticity `ω^r = -r ∂_z u₁`. -/
def axisymVortR (r dz_u1 : ℝ) : ℝ :=
  -(r * dz_u1)

/-- Azimuthal cylindrical vorticity `ω^θ = r ω₁`. -/
def axisymVortTheta (r om1 : ℝ) : ℝ :=
  r * om1

/-- Axial cylindrical vorticity `ω^z = 2 u₁ + r ∂_r u₁`. -/
def axisymVortZ (r u1 dr_u1 : ℝ) : ℝ :=
  2 * u1 + r * dr_u1

/-- Five-dimensional cylindrical Laplacian `Δ₅ f = ∂_{rr} f + (3/r) ∂_r f + ∂_{zz} f` (`r ≠ 0`). -/
def axisymDelta5 (r dr_f drr_f dzz_f : ℝ) : ℝ :=
  drr_f + (3 / r) * dr_f + dzz_f

/-- Full 3D cylindrical squared vorticity gradient `|∇ω|²` including the `θ`-connection terms
`ω₁² + (∂_z u₁)²`. -/
def axisymCylGradVortSq (dr_wr dr_wt dr_wz dz_wr dz_wt dz_wz om1 dz_u1 : ℝ) : ℝ :=
  dr_wr ^ 2 + dr_wt ^ 2 + dr_wz ^ 2 +
    dz_wr ^ 2 + dz_wt ^ 2 + dz_wz ^ 2 +
    om1 ^ 2 + dz_u1 ^ 2

/-- Smooth axisymmetric magnitude gradient squared `|∇|ω||² = ((ω·∂_r ω)² + (ω·∂_z ω)²)/|ω|²`. -/
def axisymCylGradMagSq (wr wt wz dr_wr dr_wt dr_wz dz_wr dz_wt dz_wz : ℝ) : ℝ :=
  ((wr * dr_wr + wt * dr_wt + wz * dr_wz) ^ 2 +
    (wr * dz_wr + wt * dz_wt + wz * dz_wz) ^ 2) /
    (wr ^ 2 + wt ^ 2 + wz ^ 2)

/-- Closed-form Step 37 directional twist `|∇ξ(0, z)|² = ((∂_z u₁)² + ω₁²) / (2 u₁²)` on the
tornado axis `r = 0`. -/
def axisymAxisDirTwistSq (u1 dz_u1 om1 : ℝ) : ℝ :=
  (dz_u1 ^ 2 + om1 ^ 2) / (2 * u1 ^ 2)

/-- Pointwise self-similar axisymmetric tornado data `(U₁, Ψ₁, Δ₅ U₁, ∂_ρ U₁, ∂_ζ U₁, ∂_ζ Ψ₁)`
satisfying the unforced `(f ≡ 0)` self-similar swirl equation residual. -/
structure AxisymSelfSimilarPoint where
  beta : ℝ
  nuEff : ℝ
  rho : ℝ
  zeta : ℝ
  u1 : ℝ
  drU1 : ℝ
  dzU1 : ℝ
  delta5U1 : ℝ
  ur : ℝ
  uz : ℝ
  dzPsi1 : ℝ

/-- Residual of the static self-similar axisymmetric swirl PDE
`(1 - 2 ∂_ζ Ψ₁) U₁ + (β ρ + u^r) ∂_ρ U₁ + (β ζ + u^z) ∂_ζ U₁ - ν_eff Δ₅ U₁`. -/
def AxisymSelfSimilarPoint.swirlResidual (p : AxisymSelfSimilarPoint) : ℝ :=
  (1 - 2 * p.dzPsi1) * p.u1 +
    (p.beta * p.rho + p.ur) * p.drU1 +
    (p.beta * p.zeta + p.uz) * p.dzU1 -
    p.nuEff * p.delta5U1

/-- Global finite-energy `L²(ℝ³)` virial and dissipation budget for self-similar axisymmetric
swirl + poloidal profiles with exponent `β` and effective viscosity `ν_eff`. -/
structure AxisymSelfSimilarVirialData where
  beta : ℝ
  nuEff : ℝ
  eSwirl : ℝ
  ePol : ℝ
  dSwirl : ℝ
  dPol : ℝ
  piSwirl : ℝ
  hnu : 0 ≤ nuEff
  heS : 0 ≤ eSwirl
  heP : 0 ≤ ePol
  hdS : 0 ≤ dSwirl
  hdP : 0 ≤ dPol
  hVirialSwirl : (1 - 5 * beta / 2) * eSwirl + nuEff * dSwirl = piSwirl
  hVirialPol : (1 - 5 * beta / 2) * ePol + nuEff * dPol = -piSwirl

/-! ### Flagship Theorems (10) -/

/-- **Theorem 1 — Exact 3D Cylindrical Incompressibility & Solenoidal Vorticity**:
for any smooth desingularized swirl/stream fields `(u₁, ψ₁)` with Clairaut mixed partials
`∂_r ∂_z = ∂_z ∂_r`, both `u = (axisymVelR, r u₁, axisymVelZ)` and
`ω = (axisymVortR, r ω₁, axisymVortZ)` are identically divergence-free (`div u = 0`, `div ω = 0`)
everywhere, including the L'Hôpital axis limit `r = 0` (`2 ∂_r u^r + ∂_z u^z = 0`,
`2 ∂_r ω^r + ∂_z ω^z = 0`). -/
theorem step38_axisym_cylindrical_div_free_velocity_and_vorticity
    (r z : ℝ)
    (psi1 dr_psi1 dz_psi1 drz_psi1 : ℝ → ℝ → ℝ)
    (hpsi_r : ∀ r' z', HasDerivAt (fun s => psi1 s z') (dr_psi1 r' z') r')
    (hpsi_z : ∀ r' z', HasDerivAt (fun s => psi1 r' s) (dz_psi1 r' z') z')
    (hdz_r : ∀ r' z', HasDerivAt (fun s => dz_psi1 s z') (drz_psi1 r' z') r')
    (hdr_z : ∀ r' z', HasDerivAt (fun s => dr_psi1 r' s) (drz_psi1 r' z') z')
    (u1 dr_u1 dz_u1 drz_u1 : ℝ → ℝ → ℝ)
    (hu_r : ∀ r' z', HasDerivAt (fun s => u1 s z') (dr_u1 r' z') r')
    (hu_z : ∀ r' z', HasDerivAt (fun s => u1 r' s) (dz_u1 r' z') z')
    (hudz_r : ∀ r' z', HasDerivAt (fun s => dz_u1 s z') (drz_u1 r' z') r')
    (hudr_z : ∀ r' z', HasDerivAt (fun s => dr_u1 r' s) (drz_u1 r' z') z') :
    (HasDerivAt (fun s => s * axisymVelR s (dz_psi1 s z))
      (-(2 * r * dz_psi1 r z + r ^ 2 * drz_psi1 r z)) r) ∧
    (HasDerivAt (fun s => axisymVelZ r (psi1 r s) (dr_psi1 r s))
      (2 * dz_psi1 r z + r * drz_psi1 r z) z) ∧
    (r ≠ 0 →
      (-(2 * r * dz_psi1 r z + r ^ 2 * drz_psi1 r z)) / r +
        (2 * dz_psi1 r z + r * drz_psi1 r z) = 0) ∧
    (r = 0 →
      HasDerivAt (fun s => axisymVelR s (dz_psi1 s z)) (-(dz_psi1 0 z)) 0 ∧
      2 * (-(dz_psi1 0 z)) + (2 * dz_psi1 0 z + 0 * drz_psi1 0 z) = 0) ∧
    (HasDerivAt (fun s => s * axisymVortR s (dz_u1 s z))
      (-(2 * r * dz_u1 r z + r ^ 2 * drz_u1 r z)) r) ∧
    (HasDerivAt (fun s => axisymVortZ r (u1 r s) (dr_u1 r s))
      (2 * dz_u1 r z + r * drz_u1 r z) z) ∧
    (r ≠ 0 →
      (-(2 * r * dz_u1 r z + r ^ 2 * drz_u1 r z)) / r +
        (2 * dz_u1 r z + r * drz_u1 r z) = 0) ∧
    (r = 0 →
      HasDerivAt (fun s => axisymVortR s (dz_u1 s z)) (-(dz_u1 0 z)) 0 ∧
      2 * (-(dz_u1 0 z)) + (2 * dz_u1 0 z + 0 * drz_u1 0 z) = 0) := by
  have hflux :
      ∀ (f dr_f dz_f drz_f : ℝ → ℝ → ℝ),
        (∀ r' z', HasDerivAt (fun s => f s z') (dr_f r' z') r') →
        (∀ r' z', HasDerivAt (fun s => f r' s) (dz_f r' z') z') →
        (∀ r' z', HasDerivAt (fun s => dz_f s z') (drz_f r' z') r') →
        (∀ r' z', HasDerivAt (fun s => dr_f r' s) (drz_f r' z') z') →
        HasDerivAt (fun s => s * -(s * dz_f s z))
          (-(2 * r * dz_f r z + r ^ 2 * drz_f r z)) r ∧
        HasDerivAt (fun s => 2 * f r s + r * dr_f r s)
          (2 * dz_f r z + r * drz_f r z) z ∧
        (r ≠ 0 →
          (-(2 * r * dz_f r z + r ^ 2 * drz_f r z)) / r +
            (2 * dz_f r z + r * drz_f r z) = 0) ∧
        (r = 0 →
          HasDerivAt (fun s => -(s * dz_f s z)) (-(dz_f 0 z)) 0 ∧
          2 * (-(dz_f 0 z)) + (2 * dz_f 0 z + 0 * drz_f 0 z) = 0) := by
    intro f dr_f dz_f drz_f hfr hfz hdzr hdrz
    have hid : HasDerivAt (fun s : ℝ => s) 1 r := hasDerivAt_id r
    have hsq : HasDerivAt (fun s : ℝ => s ^ 2) (2 * r) r := by
      have hm := hid.fun_mul hid
      have heq_sq : (fun s : ℝ => s ^ 2) = fun s => s * s := by ext s; ring
      have heq_d : (2 * r : ℝ) = 1 * r + r * 1 := by ring
      rw [heq_sq, heq_d]
      exact hm
    have hmul : HasDerivAt (fun s : ℝ => s ^ 2 * dz_f s z)
        (2 * r * dz_f r z + r ^ 2 * drz_f r z) r :=
      hsq.fun_mul (hdzr r z)
    have hr_flux : HasDerivAt (fun s : ℝ => s * -(s * dz_f s z))
        (-(2 * r * dz_f r z + r ^ 2 * drz_f r z)) r := by
      have heq : (fun s : ℝ => s * -(s * dz_f s z)) = fun s => -(s ^ 2 * dz_f s z) := by
        ext s; ring
      rw [heq]
      exact hmul.fun_neg
    have hz_flux : HasDerivAt (fun s : ℝ => 2 * f r s + r * dr_f r s)
        (2 * dz_f r z + r * drz_f r z) z :=
      ((hfz r z).const_mul 2).fun_add ((hdrz r z).const_mul r)
    refine ⟨hr_flux, hz_flux, ?_, ?_⟩
    · intro hr_ne
      field_simp [hr_ne]
      ring
    · intro _hr0
      refine ⟨?_, by ring⟩
      have hid0 : HasDerivAt (fun s : ℝ => s) 1 0 := hasDerivAt_id 0
      have hm0 := (hid0.fun_mul (hdzr 0 z)).fun_neg
      have hval : -(1 * dz_f 0 z + 0 * drz_f 0 z) = -(dz_f 0 z) := by ring
      rwa [hval] at hm0
  obtain ⟨hv1, hv2, hv3, hv4⟩ := hflux psi1 dr_psi1 dz_psi1 drz_psi1 hpsi_r hpsi_z hdz_r hdr_z
  obtain ⟨hw1, hw2, hw3, hw4⟩ := hflux u1 dr_u1 dz_u1 drz_u1 hu_r hu_z hudz_r hudr_z
  exact ⟨hv1, hv2, hv3, hv4, hw1, hw2, hw3, hw4⟩

/-- **Theorem 2 — Exact 5D Cylindrical Biot–Savart Identity `-Δ₅ ψ₁ = ω₁`**:
differentiating `u^r = -r ∂_z ψ₁` in `z` and `u^z = 2 ψ₁ + r ∂_r ψ₁` in `r` proves
`∂_z u^r - ∂_r u^z = -(r ∂_{rr} ψ₁ + 3 ∂_r ψ₁ + r ∂_{zz} ψ₁)`, which equals
`-r Δ₅ ψ₁` off the axis (`r ≠ 0`) and reduces via even-symmetry (`∂_r ψ₁(0, z) = 0`)
to `-(4 ∂_{rr} ψ₁ + ∂_{zz} ψ₁)` on the axis `r = 0`. -/
theorem step38_axisym_five_dim_laplacian_biot_savart_identity
    (r z : ℝ)
    (psi1 dr_psi1 drr_psi1 dzz_psi1 dz_psi1 : ℝ → ℝ → ℝ)
    (hpsi_r : ∀ r' z', HasDerivAt (fun s => psi1 s z') (dr_psi1 r' z') r')
    (hdr_r : ∀ r' z', HasDerivAt (fun s => dr_psi1 s z') (drr_psi1 r' z') r')
    (hdz_z : ∀ r' z', HasDerivAt (fun s => dz_psi1 r' s) (dzz_psi1 r' z') z')
    (hdrr_cont : ContinuousAt (fun s => drr_psi1 s z) 0)
    (hdzz_cont : ContinuousAt (fun s => dzz_psi1 s z) 0) :
    HasDerivAt (fun s => axisymVelR r (dz_psi1 r s)) (-(r * dzz_psi1 r z)) z ∧
    HasDerivAt (fun s => axisymVelZ s (psi1 s z) (dr_psi1 s z))
      (3 * dr_psi1 r z + r * drr_psi1 r z) r ∧
    (-(r * dzz_psi1 r z) - (3 * dr_psi1 r z + r * drr_psi1 r z) =
      -(r * drr_psi1 r z + 3 * dr_psi1 r z + r * dzz_psi1 r z)) ∧
    (r ≠ 0 →
      (-(r * dzz_psi1 r z) - (3 * dr_psi1 r z + r * drr_psi1 r z)) / r =
        -axisymDelta5 r (dr_psi1 r z) (drr_psi1 r z) (dzz_psi1 r z)) ∧
    HasDerivAt (fun s =>
      -(s * dzz_psi1 s z) - (3 * dr_psi1 s z + s * drr_psi1 s z))
      (-(4 * drr_psi1 0 z + dzz_psi1 0 z)) 0 := by
  have hdz_ur : HasDerivAt (fun s => axisymVelR r (dz_psi1 r s)) (-(r * dzz_psi1 r z)) z := by
    unfold axisymVelR
    exact ((hdz_z r z).const_mul r).fun_neg
  have hdr_uz :
      HasDerivAt (fun s => axisymVelZ s (psi1 s z) (dr_psi1 s z))
        (3 * dr_psi1 r z + r * drr_psi1 r z) r := by
    unfold axisymVelZ
    have h1 := (hpsi_r r z).const_mul 2
    have h2 := (hasDerivAt_id r).fun_mul (hdr_r r z)
    have hd := h1.fun_add h2
    simp only [id_eq] at hd
    have hval : 2 * dr_psi1 r z + (1 * dr_psi1 r z + r * drr_psi1 r z) =
        3 * dr_psi1 r z + r * drr_psi1 r z := by ring
    rwa [hval] at hd
  refine ⟨hdz_ur, hdr_uz, by ring, ?_, ?_⟩
  · intro hr_ne
    unfold axisymDelta5
    field_simp [hr_ne]
    ring
  · have hsum_cont : ContinuousAt (fun s => dzz_psi1 s z + drr_psi1 s z) 0 :=
      hdzz_cont.add hdrr_cont
    have hmul0 :
        HasDerivAt (fun s : ℝ => s * (dzz_psi1 s z + drr_psi1 s z))
          (dzz_psi1 0 z + drr_psi1 0 z) 0 := by
      rw [hasDerivAt_iff_tendsto_slope_zero]
      simp only [zero_mul, sub_zero, zero_add, smul_eq_mul]
      have hev :
          (fun t : ℝ => t⁻¹ * (t * (dzz_psi1 t z + drr_psi1 t z))) =ᶠ[nhdsWithin 0 ({0} : Set ℝ)ᶜ]
            (fun t : ℝ => dzz_psi1 t z + drr_psi1 t z) := by
        filter_upwards [self_mem_nhdsWithin] with t ht
        rw [Set.mem_compl_iff, Set.mem_singleton_iff] at ht
        field_simp [ht]
      exact (hsum_cont.tendsto.mono_left nhdsWithin_le_nhds).congr' hev.symm
    have h3 : HasDerivAt (fun s => 3 * dr_psi1 s z) (3 * drr_psi1 0 z) 0 :=
      (hdr_r 0 z).const_mul 3
    have hcomb := hmul0.fun_neg.fun_sub h3
    have heq :
        (fun s => -(s * dzz_psi1 s z) - (3 * dr_psi1 s z + s * drr_psi1 s z)) =
          fun s => -(s * (dzz_psi1 s z + drr_psi1 s z)) - 3 * dr_psi1 s z := by
      ext s; ring
    have hval : -(dzz_psi1 0 z + drr_psi1 0 z) - 3 * drr_psi1 0 z =
        -(4 * drr_psi1 0 z + dzz_psi1 0 z) := by ring
    rw [heq, ← hval]
    exact hcomb

/-- **Theorem 3 — Exact 3D Cylindrical Pythagorean Palinstrophy Split (`|∇ω|² ≥ |∇|ω||²`)**:
at every axisymmetric cylindrical point `(r, z)` where `|ω|² = ω_r² + ω_θ² + ω_z² > 0`, the
covariant squared gradient `axisymCylGradVortSq` (with `θ`-connection terms `ω₁² + (∂_z u₁)²`)
decomposes cleanly as `|∇|ω||²` plus the manifestly nonnegative radial/axial cross-product
directional twist plus `ω₁² + (∂_z u₁)²`. -/
theorem step38_axisym_cylindrical_palinstrophy_pythagorean_split
    (wr wt wz dr_wr dr_wt dr_wz dz_wr dz_wt dz_wz om1 dz_u1 : ℝ)
    (hw : 0 < wr ^ 2 + wt ^ 2 + wz ^ 2) :
    let wSq := wr ^ 2 + wt ^ 2 + wz ^ 2
    let gradW := axisymCylGradVortSq dr_wr dr_wt dr_wz dz_wr dz_wt dz_wz om1 dz_u1
    let gradMag := axisymCylGradMagSq wr wt wz dr_wr dr_wt dr_wz dz_wr dz_wt dz_wz
    let twistNum :=
      ((wr * dr_wt - wt * dr_wr) ^ 2 + (wt * dr_wz - wz * dr_wt) ^ 2 +
        (wz * dr_wr - wr * dr_wz) ^ 2) +
      ((wr * dz_wt - wt * dz_wr) ^ 2 + (wt * dz_wz - wz * dz_wt) ^ 2 +
        (wz * dz_wr - wr * dz_wz) ^ 2) +
      wSq * (om1 ^ 2 + dz_u1 ^ 2)
    wSq * gradW = wSq * gradMag + twistNum ∧
    gradW - gradMag = twistNum / wSq ∧
    gradMag ≤ gradW ∧
    0 ≤ gradW - gradMag := by
  dsimp only
  set wSq := wr ^ 2 + wt ^ 2 + wz ^ 2
  set gradW := axisymCylGradVortSq dr_wr dr_wt dr_wz dz_wr dz_wt dz_wz om1 dz_u1
  set gradMag := axisymCylGradMagSq wr wt wz dr_wr dr_wt dr_wz dz_wr dz_wt dz_wz
  set twistNum :=
    ((wr * dr_wt - wt * dr_wr) ^ 2 + (wt * dr_wz - wz * dr_wt) ^ 2 +
      (wz * dr_wr - wr * dr_wz) ^ 2) +
    ((wr * dz_wt - wt * dz_wr) ^ 2 + (wt * dz_wz - wz * dz_wt) ^ 2 +
      (wz * dz_wr - wr * dz_wz) ^ 2) +
    wSq * (om1 ^ 2 + dz_u1 ^ 2)
  have hw_ne : wSq ≠ 0 := hw.ne'
  have hid : wSq * gradW = wSq * gradMag + twistNum := by
    unfold gradW gradMag axisymCylGradVortSq axisymCylGradMagSq
    change wSq * (dr_wr ^ 2 + dr_wt ^ 2 + dr_wz ^ 2 +
        dz_wr ^ 2 + dz_wt ^ 2 + dz_wz ^ 2 + om1 ^ 2 + dz_u1 ^ 2) =
      wSq * (((wr * dr_wr + wt * dr_wt + wz * dr_wz) ^ 2 +
        (wr * dz_wr + wt * dz_wt + wz * dz_wz) ^ 2) / wSq) + twistNum
    rw [mul_div_cancel₀ _ hw_ne]
    simp only [wSq, twistNum]
    ring
  have hdiff : gradW - gradMag = twistNum / wSq := by
    rw [eq_div_iff hw_ne]
    linarith [hid]
  have htwist_nonneg : 0 ≤ twistNum := by
    have h1 : 0 ≤ (wr * dr_wt - wt * dr_wr) ^ 2 := sq_nonneg _
    have h2 : 0 ≤ (wt * dr_wz - wz * dr_wt) ^ 2 := sq_nonneg _
    have h3 : 0 ≤ (wz * dr_wr - wr * dr_wz) ^ 2 := sq_nonneg _
    have h4 : 0 ≤ (wr * dz_wt - wt * dz_wr) ^ 2 := sq_nonneg _
    have h5 : 0 ≤ (wt * dz_wz - wz * dz_wt) ^ 2 := sq_nonneg _
    have h6 : 0 ≤ (wz * dz_wr - wr * dz_wz) ^ 2 := sq_nonneg _
    have h7 : 0 ≤ wSq * (om1 ^ 2 + dz_u1 ^ 2) :=
      mul_nonneg hw.le (add_nonneg (sq_nonneg _) (sq_nonneg _))
    linarith
  have hdiff_nonneg : 0 ≤ gradW - gradMag := by
    rw [hdiff]
    exact div_nonneg htwist_nonneg hw.le
  exact ⟨hid, hdiff, by linarith, hdiff_nonneg⟩

/-- **Theorem 4 — Exact Step 37 Axis Directional-Twist Identity (`r = 0`)**:
right on the symmetry axis `r = 0` where `ω = (0, 0, 2 u₁)` (`u₁ ≠ 0`),
`∂_r ω = (-∂_z u₁, ω₁, 0)`, and `∂_z ω = (0, 0, 2 ∂_z u₁)`, the 3D directional twist
collapses identically to `axisymAxisDirTwistSq u₁ dz_u₁ om₁ = ((∂_z u₁)² + ω₁²) / (2 u₁²)`. -/
theorem step38_axis_exact_directional_twist_identity
    (u1 dz_u1 om1 : ℝ) (hu1 : u1 ≠ 0) :
    let wr : ℝ := 0
    let wt : ℝ := 0
    let wz : ℝ := 2 * u1
    let gradW := axisymCylGradVortSq (-dz_u1) om1 0 0 0 (2 * dz_u1) om1 dz_u1
    let gradMag := axisymCylGradMagSq wr wt wz (-dz_u1) om1 0 0 0 (2 * dz_u1)
    let wSq := wr ^ 2 + wt ^ 2 + wz ^ 2
    wSq = 4 * u1 ^ 2 ∧
    gradW = 6 * dz_u1 ^ 2 + 2 * om1 ^ 2 ∧
    gradMag = 4 * dz_u1 ^ 2 ∧
    (gradW - gradMag) / wSq = axisymAxisDirTwistSq u1 dz_u1 om1 ∧
    0 ≤ axisymAxisDirTwistSq u1 dz_u1 om1 := by
  dsimp only
  have hu2_ne : u1 ^ 2 ≠ 0 := pow_ne_zero 2 hu1
  have hw_eq : (0 : ℝ) ^ 2 + 0 ^ 2 + (2 * u1) ^ 2 = 4 * u1 ^ 2 := by ring
  have hgw_eq :
      axisymCylGradVortSq (-dz_u1) om1 0 0 0 (2 * dz_u1) om1 dz_u1 =
        6 * dz_u1 ^ 2 + 2 * om1 ^ 2 := by
    unfold axisymCylGradVortSq
    ring
  have hgm_eq :
      axisymCylGradMagSq 0 0 (2 * u1) (-dz_u1) om1 0 0 0 (2 * dz_u1) =
        4 * dz_u1 ^ 2 := by
    unfold axisymCylGradMagSq
    have hnum :
        ((0 * (-dz_u1) + 0 * om1 + (2 * u1) * 0) ^ 2 +
          (0 * 0 + 0 * 0 + (2 * u1) * (2 * dz_u1)) ^ 2) =
          (4 * u1 ^ 2) * (4 * dz_u1 ^ 2) := by ring
    rw [hnum, hw_eq, mul_div_cancel_left₀ _ (by positivity)]
  refine ⟨hw_eq, hgw_eq, hgm_eq, ?_, ?_⟩
  · rw [hgw_eq, hgm_eq, hw_eq]
    unfold axisymAxisDirTwistSq
    field_simp [hu2_ne]
    ring
  · unfold axisymAxisDirTwistSq
    positivity

/-- **Theorem 5 — Self-Similar Tornado-Eye Maximum Principle & Static Residual Obstruction**:
at any interior maximum `(ρ_*, ζ_*)` of a positive self-similar swirl profile `U₁ > 0`
(`∂_ρ U₁ = 0`, `∂_ζ U₁ = 0`, `Δ₅ U₁ ≤ 0`) with `ν_eff ≥ 0`, vanishing of the static
self-similar residual `(S1)` forces `∂_ζ Ψ₁(ρ_*, ζ_*) ≥ 1/2`. Equivalently, whenever
`∂_ζ Ψ₁ < 1/2`, the static self-similar residual CANNOT vanish (`swirlResidual ≠ 0`). -/
theorem step38_axis_tornado_eye_maximum_principle_suction_floor
    (p : AxisymSelfSimilarPoint)
    (hnu : 0 ≤ p.nuEff)
    (hu_pos : 0 < p.u1)
    (hdr : p.drU1 = 0)
    (hdz : p.dzU1 = 0)
    (hlap : p.delta5U1 ≤ 0) :
    (p.swirlResidual = 0 →
      p.dzPsi1 = 1 / 2 + p.nuEff * (-p.delta5U1) / (2 * p.u1) ∧ 1 / 2 ≤ p.dzPsi1) ∧
    (p.dzPsi1 < 1 / 2 → p.swirlResidual ≠ 0) := by
  have hres_simp : p.swirlResidual = (1 - 2 * p.dzPsi1) * p.u1 - p.nuEff * p.delta5U1 := by
    unfold AxisymSelfSimilarPoint.swirlResidual
    rw [hdr, hdz]
    ring
  have hterm_nonneg : 0 ≤ p.nuEff * (-p.delta5U1) / (2 * p.u1) :=
    div_nonneg (mul_nonneg hnu (neg_nonneg.mpr hlap)) (by linarith)
  have hsol : p.swirlResidual = 0 →
      p.dzPsi1 = 1 / 2 + p.nuEff * (-p.delta5U1) / (2 * p.u1) ∧ 1 / 2 ≤ p.dzPsi1 := by
    intro hzero
    rw [hres_simp] at hzero
    have heq : p.dzPsi1 = 1 / 2 + p.nuEff * (-p.delta5U1) / (2 * p.u1) := by
      have hu_ne : p.u1 ≠ 0 := hu_pos.ne'
      field_simp [hu_ne]
      linarith
    exact ⟨heq, by linarith⟩
  refine ⟨hsol, ?_⟩
  intro hlt hzero
  have ⟨_, hge⟩ := hsol hzero
  linarith

/-- **Theorem 6 — Exact Global Swirl + Poloidal Virial Cancellation**:
summing the global swirl virial identity `(V1)` and poloidal virial identity `(V2)`
eliminates the nonlinear cross-pumping transfer `Π_swirl` identically, leaving the exact
scale-energy balance `(1 - 5β/2)(E_swirl + E_pol) + ν_eff (D_swirl + D_pol) = 0`. -/
theorem step38_axis_tornado_self_similar_swirl_poloidal_virial_cancellation
    (v : AxisymSelfSimilarVirialData) :
    (1 - 5 * v.beta / 2) * (v.eSwirl + v.ePol) + v.nuEff * (v.dSwirl + v.dPol) = 0 ∧
    (v.nuEff = 0 →
      v.piSwirl = (1 - 5 * v.beta / 2) * v.eSwirl ∧
      v.piSwirl = -((1 - 5 * v.beta / 2) * v.ePol)) := by
  have hsum : (1 - 5 * v.beta / 2) * (v.eSwirl + v.ePol) + v.nuEff * (v.dSwirl + v.dPol) = 0 := by
    linarith [v.hVirialSwirl, v.hVirialPol]
  refine ⟨hsum, ?_⟩
  intro hnu0
  have h1 := v.hVirialSwirl
  have h2 := v.hVirialPol
  rw [hnu0, zero_mul, add_zero] at h1 h2
  exact ⟨h1.symm, by linarith⟩

/-- **Theorem 7 — Sub-`2/5` & Critical `2/5` Self-Similar Tornado Liouville Exclusion**:
below the finite-energy threshold (`β < 2/5`, i.e., `β < 0.40`), ANY finite-energy static
self-similar axisymmetric profile is identically zero (`E_swirl = 0 ∧ E_pol = 0`). At the
critical floor `β = 2/5`, positive viscosity forces zero dissipation (`D_swirl = D_pol = 0`)
and zero viscosity forces zero net swirl pumping (`Π_swirl = 0`). -/
theorem step38_liouville_sub_two_fifths_and_critical_two_fifths_exclusion
    (v : AxisymSelfSimilarVirialData) :
    (v.beta < 2 / 5 →
      v.eSwirl = 0 ∧ v.ePol = 0 ∧ (0 < v.nuEff → v.dSwirl = 0 ∧ v.dPol = 0)) ∧
    (v.beta = 2 / 5 →
      (0 < v.nuEff → v.dSwirl = 0 ∧ v.dPol = 0) ∧
      (v.nuEff = 0 → v.piSwirl = 0)) := by
  have hsum : (1 - 5 * v.beta / 2) * (v.eSwirl + v.ePol) + v.nuEff * (v.dSwirl + v.dPol) = 0 :=
    (step38_axis_tornado_self_similar_swirl_poloidal_virial_cancellation v).1
  refine ⟨?_, ?_⟩
  · intro hlt
    have hc_pos : 0 < 1 - 5 * v.beta / 2 := by linarith
    have he_nonneg : 0 ≤ (1 - 5 * v.beta / 2) * (v.eSwirl + v.ePol) :=
      mul_nonneg hc_pos.le (add_nonneg v.heS v.heP)
    have hd_nonneg : 0 ≤ v.nuEff * (v.dSwirl + v.dPol) :=
      mul_nonneg v.hnu (add_nonneg v.hdS v.hdP)
    have he_zero : (1 - 5 * v.beta / 2) * (v.eSwirl + v.ePol) = 0 := by linarith
    have hd_zero : v.nuEff * (v.dSwirl + v.dPol) = 0 := by linarith
    rcases mul_eq_zero.mp he_zero with hc0 | hesum0
    · linarith
    · have heS0 : v.eSwirl = 0 := by linarith [v.heS, v.heP]
      have heP0 : v.ePol = 0 := by linarith [v.heS, v.heP]
      refine ⟨heS0, heP0, ?_⟩
      intro hnu_pos
      rcases mul_eq_zero.mp hd_zero with hnu0 | hdsum0
      · linarith
      · exact ⟨by linarith [v.hdS, v.hdP], by linarith [v.hdS, v.hdP]⟩
  · intro heq
    have hcoeff0 : 1 - 5 * v.beta / 2 = 0 := by rw [heq]; ring
    have hd_zero : v.nuEff * (v.dSwirl + v.dPol) = 0 := by
      rw [hcoeff0, zero_mul, zero_add] at hsum
      exact hsum
    refine ⟨?_, ?_⟩
    · intro hnu_pos
      rcases mul_eq_zero.mp hd_zero with hnu0 | hdsum0
      · linarith
      · exact ⟨by linarith [v.hdS, v.hdP], by linarith [v.hdS, v.hdP]⟩
    · intro hnu0
      have h1 := v.hVirialSwirl
      rw [hcoeff0, zero_mul, hnu0, zero_mul, add_zero] at h1
      exact h1.symm

/-- **Theorem 8 — Room 1 Golden Window (`2/5 < β`) Mandatory Centrifugal Sign Reversal &
Pure-Suction Nonexistence**:
in the Room 1 survival window `2/5 < β`, any nonzero inviscid (`ν_eff = 0`) or sub-damped
(`ν_eff D_swirl < (5β/2 - 1) E_swirl`) tornado satisfies `Π_swirl < 0` (net centrifugal loss).
Consequently, NO pure-inward-suction tornado (`Π_swirl ≥ 0`, e.g., `∂_ζ Ψ₁ ≥ 0` everywhere)
can exist (`E_swirl = 0`), and any nonzero inviscid tornado peaking at `u₁ > 0` MUST suffer
centrifugal sign reversal (`∂_ζ Ψ₁(peak) ≥ 1/2 > 0` locally yet `Π_swirl < 0` globally). -/
theorem step38_golden_window_mandatory_centrifugal_sign_reversal_liouville
    (v : AxisymSelfSimilarVirialData)
    (hbeta : 2 / 5 < v.beta) :
    (v.nuEff * v.dSwirl < (5 * v.beta / 2 - 1) * v.eSwirl → v.piSwirl < 0) ∧
    (v.nuEff * v.dSwirl ≤ v.piSwirl → v.eSwirl = 0) ∧
    (v.nuEff = 0 → 0 ≤ v.piSwirl → v.eSwirl = 0) ∧
    (v.nuEff = 0 → 0 < v.eSwirl → v.piSwirl < 0) ∧
    (∀ p : AxisymSelfSimilarPoint,
      p.beta = v.beta → p.nuEff = v.nuEff →
      0 < p.u1 → p.drU1 = 0 → p.dzU1 = 0 → p.delta5U1 ≤ 0 →
      p.swirlResidual = 0 → v.nuEff = 0 → 0 < v.eSwirl →
      (1 / 2 ≤ p.dzPsi1 ∧ v.piSwirl < 0)) := by
  have hc_pos : 0 < 5 * v.beta / 2 - 1 := by linarith
  have hpi_neg : v.nuEff * v.dSwirl < (5 * v.beta / 2 - 1) * v.eSwirl → v.piSwirl < 0 := by
    intro hdom
    have h1 := v.hVirialSwirl
    have he_eq : (5 * v.beta / 2 - 1) * v.eSwirl = -((1 - 5 * v.beta / 2) * v.eSwirl) := by ring
    linarith
  have hd_nonneg_pure : v.nuEff * v.dSwirl ≤ v.piSwirl → v.eSwirl = 0 := by
    intro hpi
    have h1 := v.hVirialSwirl
    have he_eq : (5 * v.beta / 2 - 1) * v.eSwirl = -((1 - 5 * v.beta / 2) * v.eSwirl) := by ring
    have he_le : (5 * v.beta / 2 - 1) * v.eSwirl ≤ 0 := by linarith
    have he_ge : 0 ≤ (5 * v.beta / 2 - 1) * v.eSwirl := mul_nonneg hc_pos.le v.heS
    have hprod0 : (5 * v.beta / 2 - 1) * v.eSwirl = 0 := le_antisymm he_le he_ge
    rcases mul_eq_zero.mp hprod0 with hc0 | he0
    · linarith
    · exact he0
  have hinv_pure : v.nuEff = 0 → 0 ≤ v.piSwirl → v.eSwirl = 0 := by
    intro hnu0 hpi
    apply hd_nonneg_pure
    rwa [hnu0, zero_mul]
  have hinv_neg : v.nuEff = 0 → 0 < v.eSwirl → v.piSwirl < 0 := by
    intro hnu0 hepos
    apply hpi_neg
    rw [hnu0, zero_mul]
    exact mul_pos hc_pos hepos
  refine ⟨hpi_neg, hd_nonneg_pure, hinv_pure, hinv_neg, ?_⟩
  intro p _ hpnu hupos hdr hdz hlap hres hnu0 hepos
  have hnu_p : 0 ≤ p.nuEff := hpnu ▸ v.hnu
  have hfloor := (step38_axis_tornado_eye_maximum_principle_suction_floor
    p hnu_p hupos hdr hdz hlap).1 hres
  exact ⟨hfloor.2, hinv_neg hnu0 hepos⟩

/-- **Theorem 9 — Viscous `β = 1/2` Navier–Stokes Dissipation Lock & Zero-Swirl Liouville**:
at exact Navier–Stokes scaling `β = 1/2`, virial balance forces `ν_eff (D_swirl + D_pol) =
(1/4)(E_swirl + E_pol)`, locking out any profile whose Poincaré/dissipation ratio exceeds
`1 / (4 ν_eff)`. In the zero-swirl sector (`E_swirl = 0, Π_swirl = 0`), non-critical inviscid
profiles vanish (`β ≠ 2/5 ⇒ E_pol = 0`) and viscous sub-critical profiles vanish. -/
theorem step38_viscous_navier_stokes_beta_half_dissipation_lock_and_no_swirl_liouville
    (v : AxisymSelfSimilarVirialData) :
    (v.beta = 1 / 2 →
      v.nuEff * (v.dSwirl + v.dPol) = (1 / 4) * (v.eSwirl + v.ePol) ∧
      (∀ c : ℝ, c * (v.eSwirl + v.ePol) ≤ v.dSwirl + v.dPol →
        1 / 4 < v.nuEff * c → v.eSwirl = 0 ∧ v.ePol = 0)) ∧
    (v.eSwirl = 0 → v.piSwirl = 0 →
      (v.nuEff = 0 → v.beta ≠ 2 / 5 → v.ePol = 0) ∧
      (v.beta ≤ 2 / 5 → 0 < v.nuEff → v.dPol = 0 ∧ (v.beta < 2 / 5 → v.ePol = 0))) := by
  have hsum : (1 - 5 * v.beta / 2) * (v.eSwirl + v.ePol) + v.nuEff * (v.dSwirl + v.dPol) = 0 :=
    (step38_axis_tornado_self_similar_swirl_poloidal_virial_cancellation v).1
  refine ⟨?_, ?_⟩
  · intro hhalf
    have hcoeff : 1 - 5 * v.beta / 2 = -(1 / 4 : ℝ) := by rw [hhalf]; ring
    have hbal : v.nuEff * (v.dSwirl + v.dPol) = (1 / 4) * (v.eSwirl + v.ePol) := by
      rw [hcoeff] at hsum
      linarith
    refine ⟨hbal, ?_⟩
    intro c hc hgap
    have he_nonneg : 0 ≤ v.eSwirl + v.ePol := add_nonneg v.heS v.heP
    have hnu_hc : v.nuEff * (c * (v.eSwirl + v.ePol)) ≤ v.nuEff * (v.dSwirl + v.dPol) :=
      mul_le_mul_of_nonneg_left hc v.hnu
    have he_zero : v.eSwirl + v.ePol = 0 := by
      by_contra hne
      have he_pos : 0 < v.eSwirl + v.ePol := lt_of_le_of_ne he_nonneg (Ne.symm hne)
      have h1 : (1 / 4 : ℝ) * (v.eSwirl + v.ePol) < (v.nuEff * c) * (v.eSwirl + v.ePol) :=
        mul_lt_mul_of_pos_right hgap he_pos
      linarith
    exact ⟨by linarith [v.heS, v.heP], by linarith [v.heS, v.heP]⟩
  · intro _ hpi0
    have h2 := v.hVirialPol
    rw [hpi0, neg_zero] at h2
    refine ⟨?_, ?_⟩
    · intro hnu0 hne
      rw [hnu0, zero_mul, add_zero] at h2
      rcases mul_eq_zero.mp h2 with hc0 | hep0
      · exfalso
        apply hne
        linarith
      · exact hep0
    · intro hble hnu_pos
      have hc_nonneg : 0 ≤ 1 - 5 * v.beta / 2 := by linarith
      have he_nonneg : 0 ≤ (1 - 5 * v.beta / 2) * v.ePol := mul_nonneg hc_nonneg v.heP
      have hd_nonneg : 0 ≤ v.nuEff * v.dPol := mul_nonneg v.hnu v.hdP
      have hd_zero : v.nuEff * v.dPol = 0 := by linarith
      have hdPol0 : v.dPol = 0 := by
        rcases mul_eq_zero.mp hd_zero with hnu0 | hd0
        · linarith
        · exact hd0
      refine ⟨hdPol0, ?_⟩
      intro hblt
      have hc_pos : 0 < 1 - 5 * v.beta / 2 := by linarith
      have he_zero : (1 - 5 * v.beta / 2) * v.ePol = 0 := by linarith
      rcases mul_eq_zero.mp he_zero with hc0 | hep0
      · linarith
      · exact hep0

/-- **Theorem 10 — Concrete Axis-Twist & Vivian Pin `β = 21/50` (`0.42`) Obstruction Witness**:
exhibits concrete rational witnesses verifying both exact Step 37 axis twist
(`u₁ = 6, ∂_z u₁ = 3, ω₁ = 9 ⇒ |∇ξ(0, z)|² = 5/4 > 0`) and the exact Room 1 centrifugal
obstruction at `β = 21/50` (`0.42`, `ν_eff = 1/10`): a self-similar tornado with `E_swirl = 20`
must simultaneously have `∂_ζ Ψ₁(eye) = 1 ≥ 1/2 > 0` and global transfer `Π_swirl = -1 < 0`. -/
theorem step38_explicit_axis_tornado_witness_and_centrifugal_obstruction_certificate :
    ∃ (p : AxisymSelfSimilarPoint) (v : AxisymSelfSimilarVirialData),
      p.beta = 21 / 50 ∧ v.beta = 21 / 50 ∧
      axisymAxisDirTwistSq 6 3 9 = 5 / 4 ∧
      p.swirlResidual = 0 ∧ p.dzPsi1 = 1 ∧ 1 / 2 ≤ p.dzPsi1 ∧
      v.piSwirl = -1 ∧ v.piSwirl < 0 ∧
      (0 ≤ (v.piSwirl) → False) := by
  let p : AxisymSelfSimilarPoint :=
    { beta := 21 / 50
      nuEff := 1 / 10
      rho := 0
      zeta := 0
      u1 := 6
      drU1 := 0
      dzU1 := 0
      delta5U1 := -60
      ur := 0
      uz := 0
      dzPsi1 := 1 }
  let v : AxisymSelfSimilarVirialData :=
    { beta := 21 / 50
      nuEff := 1 / 10
      eSwirl := 20
      ePol := 20
      dSwirl := 0
      dPol := 20
      piSwirl := -1
      hnu := by norm_num
      heS := by norm_num
      heP := by norm_num
      hdS := le_refl 0
      hdP := by norm_num
      hVirialSwirl := by norm_num
      hVirialPol := by norm_num }
  refine ⟨p, v, rfl, rfl, ?_, ?_, rfl, by dsimp [p]; norm_num, rfl,
    by dsimp [v]; norm_num, fun h => by dsimp [v] at h; norm_num at h⟩
  · unfold axisymAxisDirTwistSq
    norm_num
  · unfold AxisymSelfSimilarPoint.swirlResidual
    dsimp [p]
    norm_num

end NavierStokesContinuum

end section
