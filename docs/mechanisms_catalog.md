> **Imported 2026-09-25** from the Paper-2 prototype (`MECHANISMS_catalog.md`). Framing input for the Paper-2
> introduction and mechanism table. Every number here must be re-derived from `gsmq` before use (see
> the `theory_bulk.md` errata).

# Complete mechanism catalog: poroviscoelastic attenuation in melt / mush / geothermal rock

*Master reference. Every dissipation mechanism raised across the project, organized
by mode of deformation (bulk or shear) and length scale, with characteristic frequency, texture and
melt-fraction levers, build status, and references. Convention `exp(+iωt)`,
`Q⁻¹ = Im M/Re M = tanδ = ΔE_cyc/2πE_st`.*

Companion to `FRAMEWORK_attenuation.md` (strategy) and the operator scripts
(`squirt_equivalence`, `melt_maxwell_squirt`, `mesoscopic_wiff_upscaling`,
`shear_operator`).

---

## 0. The master object and the one scaling law

All mechanisms are a normalized friction-matrix contraction (the GENERIC
dissipation bracket over the reversible energy):

    Q⁻¹(ω) = ∫_V η ŵ·κ⁻¹·ŵ* dV  /  ( 2ω ∫_V ½ ε̂:C':ε̂* dV )
           = ⟨T[S,S]⟩ / ( ω ⟨2E_stored⟩ )

with `ŵ = φ(v̂_f − v̂_s)` the Darcy flux. This is the numerical-upscaling program
(Masson & Pride 2007; Quintal et al. 2011; Rubino et al. 2009): mesh the textured
RVE, solve quasi-static Biot, integrate the dissipation; no closed form assumed.

**Every flow mechanism obeys one master scaling**, a fluid-pressure-diffusion
relaxation:

    f_c ~ D/ℓ²,    D = κK/η   (hydraulic diffusivity)

with `ℓ` the relevant flow length. Squirt is the small-`ℓ`/thin-crack limit
(`α³K/η`); mesoscopic patch/fracture WIFF is the large-`ℓ` limit (`κK/ηL²`).
**One law, two limits.** Hammond worked the grain-scale limit by hand; the
porous-media community works the whole range numerically and calls the result
"energy dissipation."

---

## 1. The friction-matrix decomposition by mechanism (the complete inventory skeleton)

Write the convex dissipation potential Φ (⇒ GSM-admissible by construction) as a
block sum over fluxes:

    Φ  = ½ η w·κ⁻¹·w            (a) Darcy / WIFF
       + (1/2η)|σ_dev,melt|²    (b) melt Maxwell
       + Σ_k ½ (H_k/τ_k) ξ_k²   (c) squirt / anelastic SLS spectrum
       + ½ q·Λ⁻¹·q              (d) thermal
       + ½ Ḟ_fab:B:Ḟ_fab        (e) fabric evolution

Block (b) is written in its dual (force) form through the melt deviatoric stress; its rate form is
`½ η |ε̇_dev,melt|²`, the Legendre transform of `(1/2η)|σ_dev,melt|²`.
Off-diagonal Onsager-symmetric blocks couple (a)↔(d) [thermo-hydraulic, §6 below]
and (a)↔(e) [flow-driven segregation, §7 below]. The standard partial-melt
seismology literature carries only a degenerate version of (c). The total is an
**energy-weighted** sum, not a naive sum of peaks:

    Q⁻¹_tot(ω) = Σ_α (E_α(ω)/E_tot(ω)) Q⁻¹_α(ω)

Mechanisms that store little reciprocal energy contribute little even if locally
very lossy.

---

## 2. Master catalog table

Legend: **B** bulk `Q_K⁻¹`, **S** shear `Q_μ⁻¹`. Build: ✅ coded & verified,
◑ structure coded (partial), ○ not yet coded. In-band relevance for the **minimal
model** flagged.

| # | Mechanism | Deformation | `f_c` scaling | Texture lever | Melt/fluid lever | Build | In-band weight |
|---|---|---|---|---|---|---|---|
| M1 | Grain-scale squirt ("melt squirt") | B(+S) | `α³K/η` | aspect ratio `α` (cubic) | `ΔK(φ)`, connectivity | ✅ D1 | **dominant (dry melt)** |
| M2 | Mesoscopic WIFF (White/Pride) | B | `κK/ηL²` | band/patch spacing `L`, `Δφ` | `κ(φ)`, storativity, `K_f` | ✅ D3 | weak for melt, **strong w/ volatiles/water** |
| M3 | Fracture-scale squirt (Chapman) | B | `(α³K/η)(r_g/r_f)` | fracture size `r_f` vs grain `r_g` | as M1 | ○ | second peak, drags below band |
| M4 | Fracture-to-background (FB) WIFF | B | `D/L_frac²` | fracture compliance, matrix `κ` | `K_f`, `κ(φ)` | ○ | geothermal-relevant |
| M5 | Fracture-to-fracture (FTF) WIFF | B | `D/ℓ_net²` | **network connectivity**, orientation | `K_f` | ○ | controls `Q_P(θ)` anisotropy |
| M6 | Double-/triple-/continuous-porosity | B | multi-peak / spectrum | scale distribution `g(τ)` | per-pore `K_f`,`κ` | ◑ (D1 distrib.) | broadened band |
| M7 | Biot global flow | B+S | `φη/ρ_f κ` | network `κ` tensor | `κ(φ)`, `ρ_f` | ✅ (shown ≫band) | **negligible for melt (GHz)** |
| M8 | Melt compressibility in storativity | B | shifts strength | pore geometry | `K_f(melt)≈10–20 GPa` | ◑ (in D3 `M`) | sets relaxation strength |
| M9 | Diffusionally-accommodated GBS | S | `D_gb δΩ/d³kT · μ` | grain size `d`, contiguity | melt-enhanced `D_gb` | ✅ shear (band) | background |
| M10 | Elastically-accommodated GBS / melt-film sliding | S | melt-film diffusion | melt-film geometry, SPO | melt fraction, contiguity | ✅ shear (peak) | **dominant shear (melt)** |
| M11 | Premelting / near-solidus peak | S | thermally activated | grain-boundary state | homologous `T`, incipient melt | ◑ (shear band) | **can dominate before melt** |
| M12 | Dislocation (sub-grain) relaxation | S | activation-controlled | dislocation density | `T`, stress | ○ | situational |
| M13 | Melt Maxwell (shear + squirt rolloff) | S/both | `ω_M=G_∞/η` | — | `η`, `G_∞≈10 GPa` | ✅ D2 + shear | **silicic mush only** |
| M14 | Dynamic permeability (JKD) | B | rollover `η/ρ_f κ` | pore tortuosity `α_∞` | `ρ_f`, `η` | ✅ (proven negligible) | **drop for melt (GHz)** |
| M15 | Biot–Rayleigh local-flow inertia | B | overdamped for melt | mesoscale `R` | `ρ_f`, `η` | ○ (collapses) | drop mass, keep DOF |
| M16 | Fractional Darcy / memory (SHD) | B | continuum spectrum | Hurst `H`, fractal dim. | — | ◑ (D1 distrib.) | constant-`Q` band |
| M17 | Continuous-random-media (Müller–Gurevich) | B | `ω_a~D/a²` | correlation spectrum `B̃(k)`, `H` | `σ²` variance | ○ | gives `Q⁻¹∝ω^{-γ(H)}` |
| M18 | Micromorphic / second-gradient poroelasticity | B | at `ω_meso` | length `ℓ~√(D/ω)` vs `L` | — | ○ | `k`-dependent `Q`, O(1) at peak |
| M19 | Thermo-poro coupling (thermal pressurization) | B | `ω_th~D_th/d²` ↔ `ω_hyd~D_hyd/L²` | pore geometry | `Λ_tp=∂p/∂T|_ζ`, fluid `α_T` | ○ | hybridized peaks, melt-relevant |
| M20 | Slow–fast evolving fabric (segregation) | B,S | `C*(ω;F_fab(t))` | `F_fab(t)`: SPO, `L`, `ψ_ij` | `φ(t)` | ○ | **novel; state diagnostic** |

---

## 3. Per-mechanism notes

### Bulk WIFF family (M1–M8)

**M1: Grain-scale squirt** (Mavko 1980; O'Connell–Budiansky 1977; Mavko–Nur
1975; Hammond & Humphreys 2000). Melt = population of oblate spheroids, aspect
ratio `α`; induced pore pressure depends on `α` and orientation; thin films
(`α~10⁻³`) develop large pressures, equant pockets (`α~10⁻¹`) small ones;
pressure differences drive squirt. The **cube** in `α³K/η` is why geometry, not
just `φ`, controls in-band loss: basalt films at `α~10⁻³` give `f_c~0.08–0.5 Hz`
(in band); equant pockets give ~kHz. Hammond's advance over Mavko: a textural
**distribution** `c(α)` (von Bargen–Waff equilibrium geometry) broadening the
band. *Built (D1): proven equivalent to penny-crack (Gurevich-type) and single
Zener: one Debye class, differing only in width.* What Hammond approximated, and
where modern work corrects: (1) dilute/non-interacting inclusions; (2) idealized
spheroids with assumed `c(α)`; (3) the `α³`-vs-`α²` prefactor was geometry-model-
dependent, **adjudicated by 2020–2022 digital-rock DNS** (Alkhimenkov, Caspari,
Quintal, Gurevich); (4) Newtonian incompressible melt (→ M8, M13).

**M2: Mesoscopic WIFF** (White 1975; Pride–Berryman–Harris 2004). Pressure
diffusion across melt-band spacing `L`. *Built (D3): energy-upscaled, verified;
key finding: weak for melt/melt (`Q⁻¹~10⁻⁵`, melt too incompressible), strong
with a compressible phase (volatiles/water/steam, `Q⁻¹~10⁻³–10⁻¹`).* Anisotropic:
band orientation sets `Q_P(θ)`.

**M3: Fracture-scale squirt** (Chapman 2003; Chapman–Zatsepin–Crampin 2002).
Cracks + equant pores + meso-fractures with squirt among all; fracture-scale
relaxation scales **inversely with fracture size** `f_frac ~ f_grain·(r_g/r_f)`,
so meter-scale melt fractures drag a second peak below the band → broadened
plateau. *Not built.*

**M4/M5: Fracture-network WIFF** (Rubino–Caspari–Barbosa–Holliger). Two regimes:
**FB** (fracture→matrix, set by fracture compliance × matrix `κ`) and **FTF**
(connected fractures of different orientation/aperture exchange fluid).
**Connectivity controls both magnitude and `f_c`.** This is the modern quantitative
"geometry matters," directly the melt-band-network / geothermal-fracture problem,
and the source of `Q_P(θ)` anisotropy. *Not built; the natural geothermal
extension.*

**M6: Double-/continuous-porosity** (Pride & Berryman 2003, PRE; Auriault–Boutin;
Ba–Carcione–Nie 2011). Two (or a continuum of) pore pressures with a mesoscopic
inter-porosity transfer term: `K*(ω)=K_R+∫ g(τ)(K_U−K_R) iωτ/(1+iωτ) dτ`, `g(τ)`
= image of the fracture-size/aspect-ratio distribution. Two scales → two peaks;
fractal → continuum → fractional element (M16). This **is** the GSM internal-
variable form; the transfer coefficient is the off-diagonal mobility block.
*Structure present in D1 (distributed-α superposition).*

**M7: Biot global flow.** `f_c~φη/ρ_f κ` ~ **GHz for melt** (high `η`), ~10
decades above the band → drop. *Shown off-scale in the mode map.*

**M8: Melt compressibility in storativity.** Melt `K_f≈10–20 GPa` (basaltic)
enters `1/M=(α_B−φ)/K_s+φ/K_f`, setting the relaxed–unrelaxed contrast (relaxation
strength). The water community can ignore it; melt cannot. *In D3's `M`.*

### Shear family (M9–M13)

**M9/M10: Grain-boundary sliding** (Jackson & Faul 2010; Faul & Jackson 2015;
Takei 1998/2002; Takei & Holtzman 2009). Diffusionally-accommodated GBS = the
broad anelastic absorption band (`Q⁻¹∝ω^{-α}`, `α~0.25–0.35`); elastically-
accommodated / melt-film sliding = a sharper peak when melt is present. *Built
(shear_operator): band + melt-film peak + viscous Maxwell tail, spanning
geodetic→MHz.*

**M11: Premelting / near-solidus peak** (Yamauchi & Takei 2016; Takei 2017). A
substantial dissipation peak controlled by homologous temperature that exists
**before melt is present**; for shear it often dominates the direct melt effect.
*Critical caveat: high observed `Q` is not automatically a melt reading.*
*Partially in the shear absorption band; deserves an explicit homologous-`T`
term.*

**M13: Melt Maxwell** (Dingwell & Webb 1989). Melt is a Maxwell body,
`τ_M=η/G_∞`, `G_∞≈10 GPa`. `ω_squirt/ω_M = α³K_s/G_∞ ≪ 1` ⇒ Newtonian squirt
valid at the peak; in-band only for `η≳10⁹–10¹⁰` (silicic mush) where the
poroelastic class breaks. *Built (D2 + shear_operator).*

### Higher-order flow physics (M14–M18) and the honest melt verdict

**M14: Dynamic permeability (JKD)** (Johnson–Koplik–Dashen 1987).
`κ(ω)=κ₀[√(1−i(4/M)ω/ω_c)−iω/ω_c]⁻¹`, rollover `ω_c=ηφ/α_∞κ₀ρ_f ~ 10⁹ rad/s`
(GHz) for melt. **Provably negligible: refuse to carry it.**

**M15: Biot–Rayleigh local-flow inertia** (Ba–Carcione–Nie 2011). The local
fluid oscillator is massively overdamped for melt (~10 decades) → collapses to
quasi-static Pride–Berryman double-porosity. **Keep the extra flow DOF, drop the
mass** (relaxation, not resonance).

**M16: Fractional Darcy / memory kernel.** Continuous-spectrum limit is a
fractional Darcy law `w = −(κ/η) ₀D_t^{1−a} ∇p` (Caputo), which is exactly a
continuous internal-variable (Mori–Zwanzig / SHD) system → **KK-consistency and
positive dissipation automatic**. Fractional Zener
`K*(ω)=K_R+(K_U−K_R)/(1+(iωτ₀)^{1−a})`: `a` ↔ aspect-ratio/fracture-size power-law
slope (`a→1` Debye, smaller `a` = broader, flatter constant-`Q` band).
*Structure present in D1.*

**M17: Continuous-random-media** (Müller & Gurevich 2005). Porosity/moduli as
random fields with two-point correlation `B(r)`, spectrum `B̃(k)`; first-order
smoothing gives `Q⁻¹ ∝ σ² F[B̃; ω/ω_a]`, `ω_a~D/a²`. **Von Kármán/fractal media
(Hurst `H`) yield a power law `Q⁻¹∝ω^{-γ(H)}`, the rigorous derivation of the
fractional/constant-`Q` behavior.** The fractional exponent `a` is the image of
`H`. *Direct hook to the TDA "rock-genome" pipeline: measured fabric correlation
spectrum → predicted `Q(ω)` slope. Not built.*

**M18: Micromorphic / second-gradient poroelasticity** (Boutin; Auriault).
Non-local effective stress `∝∇∇ε`, intrinsic length `ℓ~√(D/ω)`;
`M_eff(ω,k)=M₀(ω)[1+ℓ²(ω)k²+…]`, so `Q` becomes weakly **wavenumber-dependent**.
`ℓ~L` at the mesoscopic peak ⇒ the gradient term is O(1) there, not a small
correction. *Not built.*

### THMC coupling (M19)

**M19: Thermo-poro-viscoelastic coupling.** Wave compression heats the fluid;
thermal (`q`, `Λ`) and hydraulic (`w`, `κ/η`) diffusions couple through thermal
pressurization `Λ_tp=∂p/∂T|_ζ` (large in low-`κ` melt-bearing rock). Two coupled
relaxations (thermoelastic `ω_th~D_th/d²` and hydraulic `ω_hyd~D_hyd/L²`)
hybridize/avoid-cross into a broadened composite peak. The natural place the THMC
GENERIC framework adds value. *Magnitude poorly constrained; structurally required.
Not built.* (Zener 1948.)

### Slow–fast evolving fabric (M20)

**M20: Attenuation about an evolving fabric** (Stevenson 1989; Holtzman et al.
2003; Katz–Spiegelman–Holtzman 2006). The melt-rich shear fabric is **produced by
the flow** (compaction–segregation instability). Slow internal variable `F_fab`
(SPO, band amplitude/spacing, contiguity tensor `ψ_ij`) evolves under its own
dissipation potential (block (e)); seismic attenuation is the **fast linear
response about the current `F_fab(t)`**: `C*(ω;t)=C*[ω;F_fab(t)]`,
`κ=κ(F_fab)`, `ψ_ij=ψ_ij(F_fab)`. Consequences: (i) **attenuation is a state
diagnostic of the deformation–melt state**: strain rotates/sharpens the
anisotropy of `Q_P(θ)`; (ii) closing coefficients are themselves dynamical; (iii)
at large strain → finite-strain poroviscoelasticity. *Architecturally identical to
the CDD/GND crystal-plasticity GSM work. The novel claim: no published joint
fast-WIFF / slow-segregation treatment. Not built; the riskiest, highest-reward
item.*

---

## 4. The unified operator (the synthesis these collapse into)

A two-scale **Havriliak–Negami** anisotropic complex stiffness assembling
M1–M2/M6, M16–M17, with the M13 rolloff and M18 gradient:

    C*_ijkl(ω) = C^R_ijkl(ψ_ij,φ)
               + Σ_{m=1,2} ΔC^(m)_ijkl(ψ_ij,Ω,φ) / [1+(iωτ_m)^{1−a_m}]^{b_m}
               × melt-Maxwell rolloff [1+(ωτ_M)²]⁻¹ (M13)
               × gradient correction [1+ℓ²(ω)k²] (M18)
               + thermo-poro coupled pair (M19)

with the **parameter map** (this is "parameterization from texture + melt
fraction"):

| coefficient | origin | texture lever | melt-fraction lever |
|---|---|---|---|
| `ΔC^(m)` (strength tensor) | `K_U−K_R` per scale | contiguity `ψ_ij`, crack-density `α_ij,β_ijkl` | `φ` via Takei; `K_f≈10–20 GPa` |
| `τ_1` (grain/film) | squirt | aspect ratio `ᾱ` (`τ∝ᾱ⁻³`) | sets `η` regime |
| `τ_2` (band/fracture) | mesoscopic WIFF | band spacing `L`, `κ_ij(φ)` | `κ(φ)=φⁿd²/C` |
| `a_m` (fractional exponent) | spectral slope | Hurst `H` of `B̃(k)` (from TDA) | — |
| `b_m` (HN asymmetry) | spectral skew | aspect-ratio-distribution skew under shear | — |
| `τ_M, G_∞` (melt rolloff) | melt Maxwell | — | comp./`T`/H₂O via GRD08 |
| `Λ_tp` (thermo-poro) | thermal pressurization | pore geometry | `φ`, fluid `α_T` |
| `κ, ψ_ij, ΔC(t)` | state dependence | `F_fab(t)` (slow) | `φ(t)` |

**Calibration loop (avoid degeneracy):** do NOT fit the closed form to data
directly. Generate the training set by RVE energy-upscaling on synthetic textured
volumes spanning `(ψ_ij,Ω,φ,L,η)`, then fit the HN/SHD coefficients (the
Quintal/Rubino workflow repurposed). **SO(3)-equivariant ICNN closure:**
`(ψ_ij,α_ij,β_ijkl,B̃(k); φ,η) → (ΔC^(1,2),τ_{1,2},a_{1,2},b_{1,2})` with output
activations enforcing `ΔC⪰0, τ>0, 0<a<1, b>0` (convex ⇒ positive dissipation ⇒
GENERIC-admissible via the SHD realization; KK inherited).

---

## 5. Texture descriptors (how geometry enters: the equivariant inputs)

1. **Crack/fracture ODF** `Ω(n)` → second/fourth-rank crack-density tensors
   `α_ij, β_ijkl` (Sayers & Kachanov 1995); Schoenberg–Sayers linear-slip /
   non-interaction approximation. Squirt couples cracks of **different
   orientation** (different normal tractions under a given stress).
2. **Contiguity** `ψ` (Takei 1998/2002) = solid–solid contact area / total
   grain-boundary area; `ψ(φ,θ)` via von Bargen–Waff equilibrium geometry;
   `ψ≈1−c√φ` near small `φ`. Under shear-induced melt-preferred orientation it
   becomes a **tensor** `ψ_ij` (lower normal to bands), the cleanest single
   texture+melt scalar/tensor for the poroelastic moduli.
3. **Aspect-ratio spectrum** `c(α)`; power-law `c(α)∝α^{-p}` → fractional element.
   Shear migrates weight high-`α`→low-`α` (tubes→films), shifting and broadening.
4. **Dihedral angle** `θ` and connectivity (`θ<60°` → interconnected tubes); sets
   drained (Gassmann) vs undrained low-frequency limit, hence relaxation strength.
5. **Two-point correlation / power spectrum** `B̃(k)`, **Hurst exponent** `H`,
   fractal dimension, lacunarity, from the TDA "rock-genome" pipeline; feeds the
   continuous-random-media `Q(ω)` (M17) and the fractional exponent.

---

## 6. Melt-fraction / fluid closures

- **Moduli / strength:** `K_R(φ), K_U(φ)` from contiguity (Takei) or
  Mackenzie/Walsh dilute-inclusion; melt `K_f≈10–20 GPa` sets unrelaxed contrast;
  gap `K_U−K_R` grows with `φ` then saturates/turns over as the frame loses
  rigidity. For geothermal use `K_f` for water/brine/steam (much more compressible
  ⇒ strong WIFF).
- **Permeability:** `κ(φ)=φⁿ d²/C`, `n≈2–3`, `C≈100–3000` (von Bargen & Waff 1986;
  Miller, Zhu, Montési & Gaetani 2014). Anisotropic `κ_ij(φ,SPO)` for bands.
- **Melt viscosity:** `η(T,H₂O,X)`, a melt-phase property, weakly `φ`-dependent,
  strongly `T`/water/composition-dependent. Giordano–Russell–Dingwell (2008);
  `~10 Pa·s` (hot basalt) to `≫10⁶` (cool/dry silicic). The lever that moves all
  squirt/WIFF/Maxwell corner frequencies by orders of magnitude.

---

## 7. The five-vocabulary translation (one number, computed five ways)

| Physics | Seismology | Rock physics | Applied math | Rheology | This framework |
|---|---|---|---|---|---|
| inter-compartment viscous flow loss | `Q⁻¹=Im M/Re M` | dissipated energy / modulus dispersion / loss modulus | Im part of homogenized effective coefficient; viscodynamic memory operator | `tanδ`, `G''` | `T[S,S]/(ω·2E)` (dissipation bracket) |

Seismic `Q⁻¹`, rock-physics "energy dissipation," applied-math "imaginary effective
coefficient," and rheological loss tangent are **the same object**. The
porous-media community has computed the GENERIC dissipation bracket for fifteen
years without naming it.

---

## 8. Build status: what is coded vs. open

**Coded & verified (✅):**
- M1 grain-scale squirt: `squirt_equivalence.py` (equivalence of three forms, 14/14).
- M13 melt Maxwell: `melt_maxwell_squirt.py` (regime boundary, 5/5).
- M2 mesoscopic WIFF: `mesoscopic_wiff_upscaling.py` (energy-upscaled, 12/12).
- M9/M10/M13 shear: `shear_operator.py` (EBM band + melt-film + viscous tail,
  geodetic→MHz, 12/12).
- M7, M14: shown negligible (mode map / analysis).
- Synthesis: `attenuation_mode_map.py`.

**Partial structure (◑):** M6 / M16 (distributed-`α` superposition in D1), M8,
M11 (shear background).

**Open (○), in priority order for the framework roadmap:**
1. **Observation operator** `(Q_K,Q_μ)→(Q_P,Q_S,V_P,V_S,V_P/V_S)` (Tier 1.2).
2. **Assembled forward operator** (the HN form, §4) (Tier 1.3).
3. **Geothermal fracture WIFF (M4/M5)** with water/steam `K_f`: fastest payoff.
4. **Continuous-random-media (M17)** linking TDA `B̃(k)` → `Q(ω)` slope.
5. **Premelting homologous-`T` term (M11)**, to avoid mis-reading `Q` as melt.
6. **THMC coupling (M19)**, **micromorphic gradient (M18)**, **anisotropic
   `C*_ijkl` / fracture ODF**, **slow–fast evolving fabric (M20)**: higher-order.
7. **Fracture-scale / double-porosity second peak (M3/M6)**, when data show it.

Complexity-vs-utility ordering: M1, M2(+volatiles), M9–M11, M13 are the
**load-bearing in-band** set and are essentially done; everything below #3 is
higher-order or regime-specific and should be added only when an observable
demands it.

---

## 9. Caveats (limits on what can be claimed)

1. **Bulk `Q` for melt is essentially uncalibrated by direct experiment**: all
   good lab data (Jackson–Faul; Yamauchi–Takei) is torsion → **shear**. The
   volumetric (bulk) response is model-extrapolated; state bulk relaxation strengths as
   poorly constrained.
2. **Inertial corrections are correctly dropped** for melt (`ω_c~GHz`): a
   defensible strength, not a gap.
3. **Squirt lubrication theory was built for water-like fluids.** Pushing to
   `η≳10⁴` Pa·s is extrapolation; the melt-Maxwell crossover (`η≳10¹⁰`) is where
   it formally breaks → silicic mush is a different constitutive class.
4. **Don't over-attribute to melt**: the premelting/near-solidus peak (M11)
   exists before melt; high `Q⁻¹` is not automatically a melt-fraction reading.
5. **Continuous-random-media gives the rigorous fractional law, but the inversion
   `B̃(k)↔Q(ω)` is non-unique** without independent fabric constraints; feed real
   TDA correlation spectra, don't fit `a` blindly.
6. **The slow–fast coupling (M20) is the novel and riskiest claim**: it needs a
   clean separation-of-scales argument (compaction time ≫ seismic period, which
   holds) and a synthetic demonstration before it's defensible.
7. **Severe parameter degeneracy**: `{α-distribution, crack density, φ, η, L}`
   trade off in any single dispersion curve; ill-posed without independent
   constraints (petrology for `φ,θ`; anisotropy for fabric; MT for connectivity).
8. **Carry `C*_ijkl(ω)`, never scalar `Q_K`**: in an anisotropic fabric "bulk
   attenuation" is an abuse of language; the volumetric loss is direction-dependent
   and that anisotropy **is** the fabric signal.

---

## 10. References (memory-tagged, since the network was unavailable; verify before manuscript use)

*Squirt / melt squirt:* Mavko & Nur (1975) JGR 80, 1444; O'Connell & Budiansky
(1977) JGR 82, 5719; Mavko (1980) JGR 85, ~5173; Mavko & Jizba (1991) Geophysics
56, 1940; Dvorkin & Nur (1993) Geophysics 58, 524; Gurevich, Makarynska, de Paula
& Pervukhina (2010) Geophysics 75, N109; Hammond & Humphreys (2000a,b) JGR 105,
~10975 & ~10987; Schmeling (1985) PEPI 41, ~34.
*Numerical / digital-rock squirt:* Alkhimenkov, Caspari, Quintal, Gurevich
(~2020–2022): author cluster from memory, verify titles/years.
*Multiscale fractures / double porosity:* Chapman, Zatsepin & Crampin (2002) GJI
151, 427; Chapman (2003) Geophys. Prospecting 51, 369; Pride & Berryman (2003)
Phys. Rev. E 68, 036603 & 036604; Auriault & Boutin (1992–1994) Transp. Porous
Media; Ba, Carcione & Nie (2011) JGR 116, B06202.
*Fracture-network WIFF:* Rubino, Ravazzoli & Santos (2009) Geophysics 74, N1;
Rubino et al. (2014); Barbosa, Rubino, Caspari & Holliger (~2016–2019); verify.
*Energy-upscaling / dissipation-first:* Masson & Pride (2007) JGR 112, B03204;
Quintal, Steeb, Frehner & Schmalholz (2011) JGR 116, B01201; Quintal, Rubino,
Caspari & Holliger (~2016) Geophysics; verify locus.
*Mesoscopic WIFF:* White (1975) Geophysics 40, 224; Pride, Berryman & Harris
(2004) JGR 109, B01201; Müller, Gurevich & Lebedev (2010) Geophysics 75, 75A147;
Müller & Gurevich (2005) JASA 117, ~1796.
*Dynamic permeability:* Johnson, Koplik & Dashen (1987) J. Fluid Mech. 176, 379.
*Contiguity / partial-melt poroelasticity:* Takei (1998) JGR 103, 18183; Takei
(2002) JGR 107, 2043; Takei & Holtzman (2009, 3-part) JGR 114; Takei (2017) AREPS
45, 447; von Bargen & Waff (1986) JGR 91, 9261.
*Shear fabric / melt bands:* Holtzman et al. (2003) Science 301, 1227; Katz,
Spiegelman & Holtzman (2006) Nature 442, 676; Stevenson (1989) GRL 16, 1067.
*Crack ODF / anisotropy:* Sayers & Kachanov (1995) JGR 100, 4149.
*Background anelasticity / premelting:* Jackson & Faul (2010) PEPI 183, 151; Faul
& Jackson (2015) AREPS 43, 541; Yamauchi & Takei (2016) JGR 121, 7790.
*Melt rheology / properties:* Dingwell & Webb (1989) Phys. Chem. Min. 16, 508;
Giordano, Russell & Dingwell (2008) EPSL 271, 123; Miller, Zhu, Montési & Gaetani
(2014), permeability.
*Thermo-poro / thermoelastic:* Zener (1948) *Elasticity and Anelasticity*;
thermo-poroelastic wave propagation, Carcione et al.; verify exact locus.

The physics (the master scaling, the friction-matrix decomposition, the
penny-crack derivation, the energy-balance identity, the equivalence) is
first-principles and reference-independent.
