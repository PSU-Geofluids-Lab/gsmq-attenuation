> **Imported 2026-09-25** from the Paper-2 prototype (`FRAMEWORK_attenuation.md`). Framing input for Paper 2;
> numbers to be regenerated from `gsmq`.

# A minimal poroviscoelastic attenuation framework for melt, mush, and geothermal rock

*Synthesis and roadmap. Convention `exp(+iωt)`, `Q⁻¹ = Im M/Re M`.*

---

## 0. Thesis

Attenuation in melt-bearing and fractured rock is a **sum of relaxation
operators**, each a Debye-class mode characterised by three numbers (corner
frequency `ω_c`, strength `Δ`, spectral width `σ`) and organised along two axes:
**mode of deformation** (bulk `Q_K⁻¹` vs shear `Q_μ⁻¹`) and **length scale** (grain →
band/fracture → macroscopic).

In mantle melt, crustal mush, and geothermal reservoirs the controlling geometry
(aspect-ratio distributions, band/fracture spacing, connectivity, wetting angles,
volatile content) is **irreducibly uncertain** and cannot be resolved from
geophysical data. The central design decision follows: do **not** build a
high-fidelity microstructural forward model whose extra parameters are
unconstrained and whose output is degenerate with a few-mode model. Build the
**minimal effective spectral operator**, a few bounded relaxation modes for
each mode of deformation, and let the microphysics supply the *bounds* (priors), not the detail.

The work to date has (i) **proven** the coarse-graining is legitimate (mechanism
details collapse to `(ω_c, Δ, σ)`), (ii) **derived and verified** the bounds for
volumetric (bulk) deformation, and (iii) **identified** that the dominant melt attenuation is
grain-scale squirt, with band-scale flow controlled by fluid compressibility. The
remaining work is to **close the shear response**, **assemble the bounded operator**,
and **cast it as the forward operator** for the two inverse problems.

---

## 1. The unifying structure

**Relaxation operators.** Every mechanism is a complex modulus

    M*(ω) = M_U − Σ_k ΔM_k · χ_k(ω),

with each `χ_k` a causal kernel, `χ→1` (relaxed/low-f), `χ→0`
(unrelaxed/high-f). `Q⁻¹ = Im M/Re M`; the dispersion `Re M(ω)` is the
Kramers–Kronig partner; the Cole–Cole locus is a Debye-class arc. Because each
mode is a positive-weighted sum of `1/(1+iωτ)` terms, **thermodynamic
admissibility is automatic**: the dissipation is a positive friction bracket
(GENERIC `T[S,S]`). This was demonstrated end-to-end: KK reconstruction to
`1.7×10⁻³`, energy-balance identity `∫(η/κ)|q|² = ω Im H*|ε̄|²` to `1.8×10⁻⁸`.

**Bulk and shear responses are disjoint.** Bulk `Q_K⁻¹` (flow/squirt-dominated) and shear
`Q_μ⁻¹` (sliding/GBS-dominated) have different mechanisms and must be tracked
separately. The standard seismological assumption `Q_K → ∞` **fails** for melt.

**Length-scale ladder** (each a mode at a different corner frequency):

| scale | mechanism | corner frequency | deformation |
|---|---|---|---|
| grain (mm) | squirt | `ω_c = α³ K_s/η` | bulk |
| band/fracture (cm–m) | mesoscopic WIFF | `ω_c ~ κK/(ηSL²)` | bulk |
| macroscopic (m+) | Biot global flow | `ω ~ ηφ/(κρ_f)` | bulk (≫ band for melt) |
| grain boundary | GBS / melt-film sliding | thermally activated | shear |
| pore fluid | melt Maxwell | `ω_M = G_∞/η` | shear/both |

The relaxation-mode map (`attenuation_mode_map.png`) places these on the
frequency axis with their bounded ranges and the instrument observation bands.

---

## 2. State: what is built and verified

| # | deliverable | deformation | result | status |
|---|---|---|---|---|
| D1 | **squirt equivalence** (`squirt_equivalence.py`) | bulk, grain | melt-squirt ≡ penny-crack ≡ Zener = one Debye class, differing only in spectral width | 14/14 ✓ |
| D2 | **melt Maxwell** (`melt_maxwell_squirt.py`) | bulk→shear | Newtonian squirt valid at peak (`ω_c/ω_M = α³K_s/G_∞ ≪ 1`); poroelastic class breaks only for `η ≳ 10⁹` (silicic mush) | 5/5 ✓ |
| D3 | **mesoscopic-WIFF operator** (`mesoscopic_wiff_upscaling.py`) | bulk, band | geometry → `Q⁻¹`; **dry melt/melt WIFF negligible** (Q⁻¹~6×10⁻⁵), **turns on with a compressible phase** (volatiles/water → Q⁻¹~3×10⁻³); `f_c ∝ L⁻²` | 12/12 ✓ |

**Three load-bearing conclusions already secured:**
1. Micro-detail is degenerate: the equivalence (D1) is the *license* to
   coarse-grain to `(ω_c, Δ, σ)`.
2. Grain-scale squirt dominates dry-melt bulk attenuation; band-scale flow is a
   **volatile/water-compressibility signature** (D3), directly useful as a
   discriminant and directly transferable to geothermal (where the fluid *is*
   compressible).
3. The simple poroelastic picture is valid except for high-viscosity (silicic /
   deep-geothermal) regimes, which need a distinct two-phase model (D2).

Everything built so far is for **volumetric (bulk) deformation**. That is the principal gap.

---

## 3. The design rule: complexity vs utility

The equivalence result makes coarse-graining not a compromise but the *correct*
modelling choice. Operationally:

> **The minimal effective spectral operator.** For each mode of deformation, represent `M*(ω)` by
> ≤3 relaxation modes, each `(ω_c, Δ, σ)`, with every parameter **bounded** by the
> derived microphysics. Add a parameter only if (a) some observable can constrain
> it AND (b) it changes `Q⁻¹` in the observation band by more than the data error.
> Otherwise fold it into an effective width.

Concretely the bounds are: `ω_c` from `(α, η, L, κ)` ranges; `Δ` from melt
fraction / contiguity / volatile fraction; `σ` from the plausible geometric
spread (a single broadened mode replaces an unknown distribution; D1 shows the
distribution only sets width). This is a constrained relaxation-spectrum model:
few parameters, physically interpretable, identifiable from data, and honest:
**the priors are the uncertainty**. Microstructural DNS is then demoted to a tool
for *calibrating the bounds offline*, never the forward model.

This is the answer to the irreducible texture uncertainty: **bound, don't
resolve.** Adding fidelity adds false precision.

---

## 4. What is missing (ranked)

**A. Shear deformation: the biggest gap.** All of D1–D3 are bulk. Seismology
measures `V_S` and `Q_S`; without `Q_μ⁻¹(ω)` the framework cannot predict the
primary observables. The shear modes (GBS / melt-film sliding after Faul–Jackson
and Takei; elastically- vs diffusionally-accommodated GBS; the melt Maxwell shear
relaxation) are all Debye-class and slot into the same `(ω_c, Δ, σ)` form.

**B. The observation operator.** Map `(Q_K, Q_μ) → (Q_P, Q_S, V_P, V_S, V_P/V_S)`
and the partition over the `(frequency, melt fraction)` plane. This is what links
the model to data and is currently absent.

**C. Texture/structure priors as bounds.** We have the scalings; we need the
numerical bounded ranges of `(α, L, φ, contiguity, volatile fraction, fracture
aperture/spacing)` for each setting: the priors that make the minimal model
identifiable.

**D. The high-viscosity composite.** When poroelasticity breaks (`η ≳ 10⁹`:
silicic mush, deep geothermal), a two-phase Maxwell self-consistent model
replaces the squirt picture. Needed only for that regime.

**E. Multi-band assembly.** Bridge normal-mode/body-wave (mHz–1 Hz) ↔ geothermal
microseismic/active (1 Hz–kHz) ↔ lab (mHz–MHz). The relaxation framework does
this naturally but the assembled multi-band operator does not yet exist.

**F. Anisotropy.** Aligned bands/cracks → anisotropic `Q`. Treat as an
**anisotropic relaxation tensor with bounded parameters** (not DNS).

**G. Calibration/validation.** Against lab data (Jackson–Faul olivine+melt;
Takei) and field `Q` tomography, then the inverse problem.

---

## 5. Next calculations (tiered by utility ÷ effort)

**Tier 1: close the minimal model (high utility, low–moderate effort).**
1. **Shear relaxation operator.** Assemble `Q_μ⁻¹(ω)` as a bounded ≤3-mode
   relaxation (GBS sliding + melt-film + melt-Maxwell-shear), same Debye
   structure and same verification battery (KK, positivity, limits). *Pairs with
   the bulk operator to give the bulk and shear moduli.*
2. **Observation operator + partition diagram.** `(Q_K, Q_μ) → (Q_P, Q_S,
   V_P/V_S)` and a regime map over `(f, φ)`. *The deliverable that touches data.*
3. **Assemble the single forward operator.** One function: inputs `(φ, volatile
   fraction, T, η, bounded geometry priors)` → `M*_K(ω), M*_μ(ω), Q_P, Q_S, V_P,
   V_S` across mHz–kHz. **This is the usable product** for both applications.

**Tier 2: sharpen and apply (moderate effort).**
4. **Identifiability / sensitivity analysis.** Which observable constrains which
   parameter; collapse the unconstrained ones. *Quantitatively justifies the
   minimalism and sets the achievable resolution.*
5. **Geothermal forward + time-lapse inverse.** Reuse D3 with `K_f` for
   water/brine/steam (strong WIFF). Forward: `ΔQ, ΔV` as aperture / saturation /
   steam fraction evolve; inverse: monitor those from `4-D` `Q`/`V`. *Highest
   near-term external payoff: the fluid is compressible, so the operator we
   already built is directly predictive.*
6. **High-η two-phase composite** for silicic mush / deep geothermal (regime D).

**Tier 3: fidelity only if data demand it.**
7. **2-D/3-D anisotropic effective relaxation tensor** (bounded parameters).
   Validate by collapsing the 2-D solver to the 1-D layered benchmark (D3) before
   running inclined fabrics.
8. **Microstructural DNS** strictly to calibrate the Tier-1 bounds, not as a
   forward model.

---

## 6. Application framing

**Mantle melt / mush** (LAB, asthenosphere, MELT-type zones). Low-η basaltic
melt → squirt corner frequency in/near the body-wave band; **bulk WIFF weak** (volatile-poor)
so `Q_K` is squirt-set; **shear dominated by GBS + melt films**. Observables:
`V_S` reduction, `Q_S`, `V_P/V_S`. Minimal model: bounded squirt-bulk + GBS-shear
+ small `φ`. **Carbonatite/H₂O-rich melt would activate bulk WIFF → a
compositional discriminant** (testable prediction from D3).

**Crustal mush** (volcanic systems). Higher melt fraction, possible bands/lenses,
**volatiles exsolving on ascent → bulk WIFF switches on** (D3), a *degassing
signature* in `Q`. Intermediate-`η` melt → Maxwell shear starts to enter the band
(D2).

**Geothermal / EGS.** Fractured rock + water/brine/steam: the fluid is
**compressible**, so fracture-scale (mesoscopic) WIFF is **strong** (White-type
patchy saturation). D3 applies directly with `K_f` for water/steam; "band
spacing" becomes fracture spacing/aperture. Texture (fracture network) is again
uncertain → minimal effective model. The natural product is **time-lapse
monitoring**: `ΔQ`, `ΔV_P/V_S` track stimulation, saturation, and steam
fraction. *This is where the operator already built is most immediately
predictive.*

---

## 7. Honest uncertainty statement

Texture is the dominant and **irreducible** uncertainty in all three settings.
The framework's response is structural, not cosmetic: the minimal operator's
parameters *are* the uncertainty, carried as physically-bounded priors; the
forward model is deliberately coarse-grained to the resolvable. The equivalence
result (D1) is the formal license for that coarse-graining: it proves that
microstructural fidelity beyond `(ω_c, Δ, σ)` per mode is **unidentifiable** from
the seismic/geophysical observables and therefore adds false precision rather
than information. **Bound, don't resolve.**

---

## 8. One-line status

Bulk deformation: **built and verified**. Shear deformation + observation operator +
assembled forward model: **the next three calculations**, and they convert this
from a set of correct physics demonstrations into a usable, identifiable
predictor for mantle, mush, and geothermal `Q`/`V`. Geothermal time-lapse is the
fastest external payoff because the compressible pore fluid makes the
already-built WIFF operator directly predictive.

---

### Reference status
All loci are memory-tagged (network was unavailable); verify before manuscript
use. Anchors: Mavko (1980) *JGR* 85; Hammond & Humphreys (2000) *JGR* 105;
Gurevich et al. (2010) *Geophysics* 75, N109; O'Connell & Budiansky (1977) *JGR*
82; Takei (1998, 2002); Faul & Jackson (2005) *EPSL*; Jackson & Faul (2010)
*PEPI*; White (1975) *Geophysics* 40, 224; Dingwell & Webb (1989) *Phys. Chem.
Min.* 16; von Bargen & Waff (1986) *JGR* 91; Masson & Pride (2007) *JGR* 112;
Quintal et al. (2011) *JGR* 116. The relaxation/GENERIC structure, the
penny-crack derivation, and the energy-balance identity are first-principles and
reference-independent.
