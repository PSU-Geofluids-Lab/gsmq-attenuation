# Bulk-attenuation theory notes (Paper 2): prototype derivations, audited

> **Status.** Imported 2026-09-25 from the Paper-2 prototype (`MATH_derivations.md`, identical in five
> prototype zips). Audited against the code in September 2026. The text
> below is the prototype's, unchanged; **the errata here override it**, and the code in `gsmq` implements
> the corrected forms.
>
> **Errata (bulk audit):**
> 1. §4.1: use one crack geometry. Spheroid, c_e = 4/π, consistent with ε = 3φ/(4πα). The prototype mixed
>    4/π and 16/(3π). → `gsmq.squirt.omega_diffusion`.
> 2. §4.2–4.5: "ω_c" was used both for the diffusion rate ω_D = D/a² and for the loss peak
>    ω_pk = ν*ω_D. Two symbols now: ν* = argmax(−Im Υ) ≈ 6.325, a Bessel-kernel property (not topology).
>    → `disk_peak_factor`.
> 3. §2.6: 1/M* = 1/M_U + (1/M_R − 1/M_U)Υ is the DILUTE approximation. Gurevich et al. (2010) put the
>    kernel inside K_f* in a modified-frame formula, now with the −1/K_s grain term. → `squirt_moduli`.
> 4. §5.3: Maxwell melt in the lubrication time is exactly one Debye relaxation (τ′ = τ₀ + τ_M). There is no
>    feature at ω_M and no roll-over. → `maxwell_melt_debye`.
> 5. §6: the numerical WIFF solver is right. The predicted corner frequency used the wrong layer and length:
>    f_c ≈ (π²/4) D_hyd/(2π l²), with D_hyd and the half-thickness l of the layer whose pressure must relax.
>    → `poro.layered_wiff_fd` (docstring) and its test against the closed form.
> 6. §10.2–10.3: the Cole–Cole form is inverted. Correct: M* = M_R + ΔM (iωτ)^(1−a)/(1 + (iωτ)^(1−a)),
>    Debye at a = 0.
> 7. §12.2: the self-consistent crack scheme percolates at 9/16 (O'Connell & Budiansky). The "0.36 variant"
>    was a solver artefact. → `cracks.sc_dry`.
> 8. Verification §5–7 of the prototype were self-referential. Only independent checks are kept:
>    `tests/test_bulk_derivations.py`.
> 9. Contiguity: three mutually inconsistent laws appear in the prototypes. One shared law must be
>    adopted (open, Paper 2).

# Mathematical derivations: poroviscoelastic attenuation in melt / mush / geothermal rock

*Every closed-form result below is verified symbolically in `verify_derivations.py`
(SymPy, 30/30 checks: forward equality, list of assumptions, dimensional analysis,
limiting cases incl. ones that could falsify, numerical agreement at 42 points with
logged seeds and near-singular configurations). Verification status is tagged
**[V✓]** per equation. Convention throughout: time dependence `exp(+iωt)`,
`Q⁻¹ = Im M*/Re M* > 0`. Angular frequency `ω` [rad s⁻¹], cyclic `f=ω/2π` [Hz].*

---

## 0. Preliminaries: the master object

**Symbols.** `M*(ω)` complex modulus [Pa]; `M'=Re M*`, `M''=Im M*`; `ε` strain [–];
`σ` stress [Pa]; `E_st` stored energy density [J m⁻³]; `ΔE_cyc` energy dissipated per
cycle [J m⁻³]; `Q⁻¹` inverse quality factor [–]; `tanδ` loss tangent [–].

**0.1 The quality factor and the loss tangent.** For a linear viscoelastic solid
under harmonic strain `ε(t)=Re[ε̄ e^{iωt}]` with `σ=M*ε`, the standard definition is

    Q⁻¹ ≡ ΔE_cyc / (2π E_st).                                              (0.1)

*Derivation of `Q⁻¹ = M''/M'`.* The instantaneous dissipated power density is the
real stress times the real strain rate, `P(t)=Re[σ]·Re[ε̇]`. With `σ=M*ε̄ e^{iωt}`
and `ε̇=iωε̄ e^{iωt}`, the cycle average of a product of two real harmonics is
`⟨Re[A e^{iωt}]Re[B e^{iωt}]⟩ = ½Re[A B*]`, so

    ⟨P⟩ = ½ Re[M*ε̄ · (iωε̄)*] = ½ Re[−iω M* |ε̄|²] = ½ ω M'' |ε̄|².        (0.2) [V✓]

Energy per cycle `ΔE_cyc = ⟨P⟩·(2π/ω) = π M'' |ε̄|²` **[V✓]**. Peak stored energy
`E_st = ½ M' |ε̄|²`. Substituting into (0.1):

    Q⁻¹ = π M'' |ε̄|² / (2π · ½ M' |ε̄|²) = M''/M' = tanδ.                   (0.3) [V✓]

*Physical reading.* Attenuation is the phase lag between stress and strain; `M''`
is the out-of-phase (dissipative) modulus. **Dimensional check:** `M''/M'` is
[Pa]/[Pa] = dimensionless ✓.

**0.2 The energy-upscaling / GENERIC form.** For a heterogeneous representative
volume with Darcy flux `ŵ=φ(v̂_f−v̂_s)` [m s⁻¹], permeability tensor `κ` [m²],
viscosity `η` [Pa s], the dissipation is viscous flow and (0.1) becomes

    Q⁻¹(ω) = ∫_V η ŵ·κ⁻¹·ŵ* dV / ( 2ω ∫_V ½ ε̂:C':ε̂* dV ).                 (0.4)

The numerator is the GENERIC irreversible entropy production × temperature,
`T[S,S]=⟨∇S, M ∇S⟩`, with conjugate force `∇p` and friction block (mobility)
`κ/η`; the denominator is the Hamiltonian (reversible) energy. So

    Q⁻¹ = ⟨T[S,S]⟩ / (ω ⟨2 E_stored⟩),                                      (0.5)

the ratio of the dissipative-metric contraction to the reversible-metric
contraction on the same harmonic field. **Units:** numerator [Pa s][m s⁻¹]²[m⁻²]⁻¹
... `η|w|²/κ` = [Pa s][m²s⁻²]/[m²] = [Pa s⁻¹] = [W m⁻³]; denominator
`ω·E` = [s⁻¹][J m⁻³] = [W m⁻³]; ratio dimensionless ✓.

---

## 1. Single Debye / Zener relaxation (the building block)

**Symbols.** `M_R` relaxed (low-f, drained) modulus [Pa]; `M_U` unrelaxed (high-f,
isolated) modulus [Pa], `M_U>M_R`; `τ` relaxation time [s]; `x≡ωτ` [–].

**1.1 Complex modulus.** The standard linear solid interpolating `M_R→M_U`:

    M*(ω) = M_R + (M_U − M_R) · iωτ/(1+iωτ).                                (1.1)

Multiply numerator and denominator by the conjugate `(1−iωτ)`:
`iωτ/(1+iωτ) = iωτ(1−iωτ)/(1+ω²τ²) = (ω²τ² + iωτ)/(1+ω²τ²)`. Hence with `x=ωτ`:

    M' = M_R + (M_U−M_R) x²/(1+x²),    M'' = (M_U−M_R) x/(1+x²).            (1.2) [V✓]

**Limits:** `x→0`: `M'→M_R`, `M''→0` (relaxed). `x→∞`: `M'→M_U`, `M''→0`
(unrelaxed). **Dimensional check:** every term [Pa] ✓.

**1.2 Attenuation.** From (0.3) and (1.2):

    Q⁻¹(x) = M''/M' = (M_U−M_R) x / (M_R + M_U x²).                          (1.3) [V✓]

**1.3 Peak position.** Set `dQ⁻¹/dx=0`. With `N=(M_U−M_R)x`, `D=M_R+M_U x²`,
`d/dx(N/D)=(N'D−ND')/D²`; numerator `=(M_U−M_R)(M_R+M_U x²)−(M_U−M_R)x·2M_U x
=(M_U−M_R)(M_R−M_U x²)`. Zero at

    x* = ωτ|_peak = √(M_R/M_U) < 1.                                         (1.4) [V✓]

**1.4 Peak height.** Substitute (1.4) into (1.3): denominator
`M_R+M_U(M_R/M_U)=2M_R`, numerator `(M_U−M_R)√(M_R/M_U)`, so

    Q⁻¹_max = (M_U−M_R)/(2√(M_R M_U)).                                       (1.5) [V✓]

*Physical reading.* Peak height grows with the relaxation strength `M_U−M_R` (set
by melt fraction / fluid compressibility); peak position is set by `τ` (set by
fabric and viscosity).

**1.5 Bandwidth (FWHM).** Solve `Q⁻¹(x)=½Q⁻¹_max`:
`(M_U−M_R)x/(M_R+M_U x²) = (M_U−M_R)/(4√(M_R M_U))`, i.e.
`M_U x² − 4√(M_R M_U) x + M_R = 0`. Substitute `u=x√(M_U/M_R)`:
`M_R u² − 4M_R u + M_R = 0 ⇒ u²−4u+1=0 ⇒ u=2±√3`. The half-power frequencies are
`x_± = (2±√3)√(M_R/M_U)`, ratio `x_+/x_− = (2+√3)/(2−√3) = (2+√3)²`. Therefore

    FWHM = log₁₀(x_+/x_−) = 2 log₁₀(2+√3) ≈ 1.144 decades.                  (1.6) [V✓]

This is the **narrowest** possible loss peak (a single relaxation time); any
distribution of `τ` broadens it. A pure Debye in the complex-modulus (Cole–Cole)
plane is a **semicircle** of diameter `M_U−M_R`, the defining signature of the
class.

**1.6 Kramers–Kronig / causality.** `M*(ω)−M_U` is the Fourier transform of a
causal (one-sided) relaxation kernel `∝ e^{−t/τ}H(t)`, so `M'` and `M''` are
Hilbert-transform partners:

    M'(ω) − M_U = −(2/π) P∫₀^∞ ω' M''(ω') / (ω'²−ω²) dω'.                   (1.7)

Verified numerically (Hilbert reconstruction of `M'` from `M''` to `1.7×10⁻³`,
`squirt_equivalence.py`). Any **positive-weighted sum** of Debye terms inherits
(1.7) automatically; this is why every mechanism in the catalog is
KK-consistent / GENERIC-admissible by construction.

---

## 2. Penny-shaped crack squirt kernel (Gurevich-type), derived from scratch

**Symbols.** `p(r,t)` crack pore pressure [Pa]; `a` crack radius [m]; `D_c` in-crack
hydraulic diffusivity [m² s⁻¹]; `S(t)=S₀e^{iωt}` wave-induced volumetric source
[Pa s⁻¹]; `γ`=√(iω/D_c) [m⁻¹]; `ω_c'=D_c/a²` [rad s⁻¹]; `I₀,I₁` modified Bessel
functions.

**2.1 Governing BVP.** Radial pressure diffusion in a disk crack, forced by the
wave and drained at the rim to a stiff pore held at the reference pressure:

    ∂p/∂t = D_c ∇²p + S(t),   p(a)=0,   p regular at r=0.                    (2.1)

**2.2 Harmonic reduction.** Write `p=p̂(r)e^{iωt}`, `∂_t→iω`:
`iω p̂ = D_c(p̂'' + p̂'/r) + S₀`, i.e.

    p̂'' + p̂'/r − γ² p̂ = −S₀/D_c,   γ² ≡ iω/D_c.                            (2.2)

**2.3 Solution.** Particular solution `p̂_p = S₀/(iω)` (constant: `−γ²S₀/(iω) =
−(iω/D_c)(S₀/iω) = −S₀/D_c` ✓). The homogeneous equation is the modified Bessel
equation of order 0; the solution regular at `r=0` is `A I₀(γr)` (the `K₀` branch is
singular at 0, dropped). Apply `p̂(a)=0`: `A=−(S₀/iω)/I₀(γa)`. Hence

    p̂(r) = (S₀/iω) [ 1 − I₀(γr)/I₀(γa) ].                                   (2.3)

**2.4 Disk average.** `⟨p̂⟩ = (2/a²)∫₀^a p̂(r) r dr`. Using the **Bessel integral
identity** (from `d/dz[z I₁(z)] = z I₀(z)`):

    ∫₀^a I₀(γr) r dr = (a/γ) I₁(γa),                                        (2.4) [V✓]

so `(2/a²)·(a/γ)I₁(γa)/I₀(γa) = 2I₁(γa)/(γa I₀(γa))`. Therefore

    ⟨p̂⟩ = (S₀/iω)[1 − Υ(ω)],   Υ(ω) = 2I₁(γa)/(γa I₀(γa)),  γa=√(iω/ω_c').  (2.5)

**2.5 Limits of the kernel** (`Υ` = normalized drained pressure relief):
- `γa→0`: `I₁(z)≈z/2`, `I₀≈1` ⇒ `Υ→2(γa/2)/(γa)=1` **[V✓]** (low-f, fully drained,
  relaxed → soft crack).
- `γa→∞`: `I₁(z)/I₀(z)→1` **[V✓]** ⇒ `Υ≈2/(γa)→0` (high-f, undrained, stiff crack).

**2.6 Modified-frame compliance.** The crack stiffening interpolates the relaxed and
unrelaxed compliances through `Υ`:

    1/M*(ω) = 1/M_U + (1/M_R − 1/M_U) · Υ(ω).                               (2.6)

*Physical reading.* A single penny crack is itself a **spectrum** of radial-diffusion
eigenmodes, so (2.6) is a mild superposition of Debye terms, slightly broader than
one Zener (verified: FWHM 1.47 vs 1.14 decades) and the first step toward the
distributed model of §3. **Dimensional check:** `γa=√(iω/ω_c')` dimensionless ✓;
`Υ` dimensionless ✓; (2.6) in [Pa⁻¹] ✓.

---

## 3. Hammond / Mavko distributed aspect ratios

**Symbols.** `g(α)` aspect-ratio spectrum [–], `∫g dα=1`; `τ(α)=η/(α³K_s)` [s];
`ΔJ_tot=1/M_R−1/M_U` total excess compliance [Pa⁻¹].

**3.1 Compliance superposition.** Independent crack populations contribute excess
compliances additively (Sayers–Kachanov non-interaction / dilute limit). Each
population of aspect ratio `α` is a Debye element in compliance with weight `g(α)`:

    1/M*(ω) = 1/M_U + ΔJ_tot ∫ g(α)/(1+iωτ(α)) dα.                          (3.1)

**3.2 Endpoint recovery.** `ω→0`: `∫g dα=1` ⇒ `1/M*=1/M_U+ΔJ_tot=1/M_R` (relaxed).
`ω→∞`: each term →0 ⇒ `1/M*=1/M_U` (unrelaxed). Endpoints are pinned to §1–§2
identically, isolating the effect of spectral width.

**3.3 The relaxation-time spectrum.** With a log-normal `g` in `log₁₀α` of width
`σ_logα`, and `τ∝α⁻³` (§4), the loss band spans `≈3σ_logα` decades at ±1σ;
the verified ordering is Zener (1.14) < penny (1.47) < distributed (3.32 decades). A
**power-law** `g(α)∝α^{−p}` collapses (3.1) into a single **fractional** element
(§10).

---

## 4. Squirt characteristic frequency: the exponent is a derived storativity crossover

The squirt corner frequency is often quoted as `f_c ~ α³K/η`, with the exponent "3 or 2,
topology-dependent." That ambiguity dissolves once the storage term is written
out: the exponent is a *derived function of `α`*, fixed by which of two storage
mechanisms dominates. Only an O(1) prefactor is genuinely model-dependent (pinned
numerically in `squirt_fem_solver.py`, §below).

**Symbols.** `α=b/a` aspect ratio (aperture `b`, radius `a`) [–]; `K_f` fluid
(melt) modulus [Pa]; `E'=E/(1−ν²)` plane-strain matrix modulus [Pa]; `k_c` crack-
channel permeability [m²]; `β` storativity per unit crack volume [Pa⁻¹]; `D_c`
in-crack hydraulic diffusivity [m² s⁻¹]; `c_e=O(1)` Sneddon-compliance constant.

**4.1 Two storage mechanisms.** A pressurized thin crack absorbs injected fluid two
ways:

    β = β_fluid + β_elastic = 1/K_f + c_e/(E'α).                            (4.1)

- *Fluid compressibility* `β_fluid = 1/K_f`, **independent of α**.
- *Elastic crack opening*: a penny crack pries its faces apart. Sneddon's solution
  gives opening volume `ΔV=(16/3)a³p/E'`, so per unit crack volume `V_c∝αa³` the
  storativity is `β_elastic = c_e/(E'α)`, which **diverges as α→0** (thin cracks are
  extraordinarily compliant to opening). `c_e` is O(1), set by the aperture/volume
  convention (e.g. `4/π`, `8/3π`, `16/3π` for spheroid vs slot bookkeeping); this is
  the only quantity the analytics leave free.

**4.2 The corner frequency.** The squirt corner frequency is the radial pressure-diffusion frequency
`ω_c=D_c/a²`, with `D_c=k_c/(ηβ)` and the **cubic (lubrication) law** fixing the
crack-channel permeability `k_c ≈ α²a²/12` (permeability ∝ aperture²). Hence

    ω_c = k_c/(a²ηβ) = α²/(12 η β),                                         (4.2)

and substituting (4.1):

    ω_c(α) = E' K_f α³ / [ 12 η ( E'α + c_e K_f ) ].                        (4.3) [V✓]

**The cube is "α² from the cubic-law conductance × α from the elastic-opening
storativity."** **Dimensional check:** `[Pa][Pa]·[–]³/([Pa s]([Pa]·[–]+[–][Pa]))` =
[Pa]/[Pa s] = [s⁻¹] ✓.

**4.3 The two limits and the crossover.** From (4.3):

| regime | condition | limit of `ω_c` | exponent |
|---|---|---|---|
| thin films | `α ≪ c_e K_f/E'` (elastic storage) | `ω_c → α³ E'/(12 c_e η)` | **3** [V✓] |
| equant pockets | `α ≫ c_e K_f/E'` (fluid storage) | `ω_c → α² K_f/(12 η)` | **2** [V✓] |

The **effective exponent** is the analytic logarithmic slope

    n(α) ≡ d ln ω_c/d ln α = (2E'α + 3 c_e K_f)/(E'α + c_e K_f),            (4.4) [V✓]

running monotonically `n→3` (α→0) to `n→2` (α→∞), passing `n=2.5` at the storage-
equality crossover

    α_c = c_e K_f/E'  (where β_fluid=β_elastic).                            (4.5) [V✓]

For melt (`K_f≈15`, `E'≈120` GPa, `c_e=O(1)`), `α_c ~ 0.05–0.2`, so the
**seismically relevant thin films (α~10⁻³) sit firmly in the exponent-3 regime**;
only near-equant geometry (α≳0.1) approaches exponent 2.

**4.4 What this fixes in the operator.** The exponent need never be chosen. In the
distributed/fractional treatment (§3, §10) one integrates the *exact* `ω_c(α)` from
(4.3) over the aspect-ratio spectrum `c(α)`:

    1/M*(ω) = 1/M_U + ΔJ ∫ c(α) /(1+iω/ω_c(α)) dα,                          (4.6)

and the crossover is handled automatically wherever `c(α)` spans `α_c`. The "2 vs 3"
flag becomes a closed-form kernel.

**4.5 The residual model-dependence (pinned numerically).** Two things (4.3) does not
fix from first principles: (i) the O(1) prefactor (the `1/12`, `c_e`, the lubrication
constant); (ii) the connection topology (crack-relaxes-to-rim vs crack-to-pore, and
the rim drainage conductance). Both are pinned by the axisymmetric poroelastic
lubrication solver `squirt_fem_solver.py`: solving the radial pressure-diffusion field
with the exact Sneddon compliance and a variable rim conductance, the solver returns
`ω_c(α)` with the crossover and recovers `n→3` in the thin limit, while the prefactor
shifts smoothly with connection conductance (the quantified topology dependence); the
thin-crack **exponent stays 3 regardless**, because the crack-opening compliance
`∝1/α` always dominates the storativity contrast for thin cracks.

---

## 5. Melt Maxwell rheology

**Symbols.** `G_∞` unrelaxed melt shear modulus [Pa] (≈10 GPa); `η₀` melt zero-
frequency viscosity [Pa s]; `τ_M=η₀/G_∞` melt relaxation time [s]; `η*(ω)` complex
viscosity [Pa s].

**5.1 Complex viscosity.** Maxwell shear modulus `G*(ω)=G_∞ iωτ_M/(1+iωτ_M)`; the
complex viscosity is `η*=G*/(iω)`:

    η*(ω) = G_∞ τ_M/(1+iωτ_M) = η₀/(1+iωτ_M),  using τ_M=η₀/G_∞.            (5.1) [V✓]

Magnitude and dissipative (real) part:

    |η*|² = η₀²/(1+(ωτ_M)²),    Re η* = η₀/(1+(ωτ_M)²).                      (5.2) [V✓]

**5.2 Complex squirt time.** Replacing the Newtonian `η` in `τ_squirt=η/(α³K_s)` by
`η*(ω)`:

    τ(ω) = η*(ω)/(α³K_s) = τ₀/(1+iωτ_M),   τ₀=η₀/(α³K_s),                   (5.3)

and `M*(ω)` is the Zener (1.1) evaluated with this complex `τ(ω)` (nested two-
relaxation structure).

**5.3 Timescale separation.** Squirt corner frequency `ω_c=α³K_s/η₀`; melt corner frequency
`ω_M=G_∞/η₀`. Their ratio is independent of viscosity:

    ω_c/ω_M = α³ K_s/G_∞.                                                   (5.4) [V✓]

For any crack (`α≲10⁻¹·⁵`) this is `10⁻⁹–10⁻⁴ ≪ 1` (merging requires
`α=(G_∞/K_s)^{1/3}≈0.58`). **Consequence:** Newtonian squirt is valid at the squirt
peak; the Maxwell rolloff (5.2) only suppresses the already-small high-frequency
squirt tail near `ω_M`.

**5.4 Class-change threshold.** `ω_M` enters the seismic band (top `f_b`) when

    η₀ ≳ G_∞/(2π f_b) ≈ 1.6×10⁹ Pa s (f_b≈1 Hz).                            (5.5)

Above this (cold silicic mush / deep geothermal) the melt supports shear, pore
pressure is no longer isotropic, and **poroelasticity breaks** → a two-near-solid
viscoelastic composite. This is a constitutive-class change, not a perturbation.
**Dimensional check:** `G_∞/(2πf)` = [Pa]/[s⁻¹] = [Pa s] ✓.

---

## 6. Quasi-static Biot poroelasticity: mesoscopic WIFF (full derivation)

**Symbols (1-D uniaxial strain).** `u(x,t)` displacement [m]; `ε=∂u/∂x` strain [–];
`σ` total stress [Pa]; `p` pore pressure [Pa]; `ζ` increment of fluid content [–];
`q` Darcy flux [m s⁻¹]; `H` drained P-wave (uniaxial) modulus [Pa],
`H=K_dr+4μ_dr/3`; `α_B` Biot–Willis coefficient [–]; `M` Biot modulus [Pa]; `κ`
permeability [m²]; `η` fluid viscosity [Pa s]; `S` storage [Pa⁻¹].

**6.1 Constitutive relations** (linear poroelasticity, uniaxial strain):

    σ = H ε − α_B p,        ζ = α_B ε + p/M,        q = −(κ/η) ∂p/∂x.        (6.1)

**6.2 Balance laws.** Quasi-static momentum (no inertia, justified because the melt Biot
corner frequency is ~GHz, §catalog M7/M14), no body force:

    ∂σ/∂x = 0  ⇒  σ = σ̄  (uniform across layers).                          (6.2)

Fluid mass conservation, harmonic `e^{iωt}`:

    ∂ζ/∂t + ∂q/∂x = 0  ⇒  iω ζ − (κ/η) ∂²p/∂x² = 0.                         (6.3)

**6.3 Pressure-diffusion BVP.** Eliminate `ε` from (6.1a): `ε=(σ̄+α_B p)/H`.
Substitute into `ζ`:

    ζ = α_B(σ̄+α_B p)/H + p/M = α_B σ̄/H + S p,   S ≡ α_B²/H + 1/M.          (6.4)

Insert into (6.3):

    (κ/η) p'' − iω S p = iω (α_B/H) σ̄.                                      (6.5) ★

This is a driven Helmholtz equation; the elastic-mismatch source `iω(α_B/H)σ̄`
differs between layers, which is what drives inter-layer flow.

**6.4 Undrained (particular) pressure.** The constant particular solution of (6.5)
(set `p''=0`):

    p_p = −α_B σ̄/(H S).                                                     (6.6) [V✓]

**6.5 Undrained modulus.** With no flow, `p=p_p`, `ε_u=(σ̄+α_B p_p)/H`. Then
`H_u=σ̄/ε_u`. Using `HS=α_B²+H/M` so `HS−α_B²=H/M`:

    H_u = H + M α_B²        (the Gassmann / no-flow modulus).               (6.7) [V✓]

**6.6 Diffusion length.** Writing (6.5) homogeneous part as `p''−k²p=…` with

    k² = iω S η/κ,   pressure diffusivity D_p = κ/(ηS),   k=√(iω/D_p).       (6.8)

**6.7 Composite limits (periodic two-layer, uniform stress).** Layer fractions
`f_i`, properties `(H_i,α_{B,i},S_i,H_{u,i})`; `⟨·⟩=Σf_i(·)_i`.

*Unrelaxed (high-f, no flow):* each layer undrained, strains add under uniform
stress (Reuss): `ε̄=σ̄⟨1/H_u⟩`, so

    H_U = 1 / ⟨1/H_u⟩.                                                      (6.9)

*Relaxed (low-f, pressure equilibrated):* `p→p̄` uniform. The closed cell conserves
fluid: integrating (6.3) over the period, `⟨∂q/∂x⟩=0` (periodic) ⇒ `⟨ζ⟩=0`. With
(6.4), `⟨ζ⟩=σ̄⟨α_B/H⟩+⟨S⟩p̄=0 ⇒ p̄=−σ̄⟨α_B/H⟩/⟨S⟩`. Then `ε̄=σ̄⟨1/H⟩+p̄⟨α_B/H⟩`:

    H_R = 1 / ( ⟨1/H⟩ − ⟨α_B/H⟩²/⟨S⟩ ).                                    (6.10) [V✓]

Ordering `H_R ≤ H_U` (relaxed softer) verified on 25 random parameter draws (seed
20260627) **[V✓]**.

**6.8 Energy-balance identity (the GENERIC bracket, computed two ways).** From (0.2)
the time-averaged dissipation density is `½ω Im(H*)|ε̄|²`; physically all dissipation
is viscous Darcy flow, `½(η/κ)|q|²` averaged. Equating:

    (1/L) ∫₀^L (η/κ)|q|² dx = ω Im(H*) |ε̄|².                              (6.11) [V✓]

This is the statement "**dissipated energy = modulus attenuation = `Q⁻¹`**." Verified
numerically to `1.8×10⁻⁸` (`mesoscopic_wiff_upscaling.py`). **Dimensional check:**
LHS `[Pa s][m²]⁻¹[m s⁻¹]²` = [W m⁻³]; RHS `[s⁻¹][Pa]` = [W m⁻³] ✓.

**6.9 Semi-analytic layered solution.** In each layer the general solution of (6.5)
is `p_i(x)=p_{p,i}+A_i cosh(k_i x)+B_i sinh(k_i x)`. Four constants `(A₁,B₁,A₂,B₂)`
fixed by continuity of `p` and `q=−(κ/η)p'` at the interface and periodicity over the
cell: a 4×4 linear system per `ω`. **Conditioning caveat:** the `sinh` coefficients
become undetermined as `k→0` (low-`ω`, rows degenerate to rank 2) and `cosh` overflows
as `k→∞` (high-`ω`); the system is well-posed only near the corner frequency. The closed-form
limits (6.9)–(6.10) plus the energy identity (6.11) therefore carry the verification,
not the 4×4 across all `ω`.

**6.10 Finite-difference discretization.** On a cell-centred periodic grid
`x_j=(j+½)h`, `h=L/N`, discretize the **flux** form `d/dx[D dp/dx]` with `D=κ/η` and
**harmonic-mean face transmissivities** (exact for flux continuity across the `κ`
jump): `D_{j+½}=2D_jD_{j+1}/(D_j+D_{j+1})`. The stencil at node `j`:

    [D_{j+½}(p_{j+1}−p_j) − D_{j−½}(p_j−p_{j−1})]/h² − iωS_j p_j = iω(α_{B,j}/H_j)σ̄.

Truncation error `O(h²)` (centred differences). Solve the complex tridiagonal-plus-
periodic-corners system; then `ε̄=⟨(σ̄+α_B p)/H⟩`, `H*=σ̄/ε̄`, and the dissipation
integral via `q_{j+½}=−D_{j+½}(p_{j+1}−p_j)/h`. FD reproduces (6.9)–(6.10) to 4
digits.

---

## 7. Extended Burgers model: shear deformation

**Symbols.** `J(t)` shear creep compliance [Pa⁻¹]; `J_U=1/G_U` unrelaxed compliance;
`Δ_B` anelastic relaxation strength [–]; `D(τ)` normalized anelastic relaxation-time
spectrum [s⁻¹]; `[τ_L,τ_H]` band limits [s]; `α` (here) spectral exponent [–];
`τ_M=η_ss/G_U` Maxwell (viscous) time [s]; `G*(ω)=1/J*(ω)` complex shear modulus.

**7.1 Creep function** (anelastic absorption band + viscous Maxwell tail):

    J(t) = J_U [ 1 + Δ_B ∫_{τ_L}^{τ_H} D(τ)(1−e^{−t/τ}) dτ + t/τ_M ].        (7.1)

**7.2 Complex compliance.** Each anelastic element `(1−e^{−t/τ})` transforms to
`1/(1+iωτ)`; the viscous term `t/τ_M` transforms to `−i/(ωτ_M)`. Hence

    J*(ω) = J_U [ 1 + Δ_B ∫_{τ_L}^{τ_H} D(τ)/(1+iωτ) dτ − i/(ωτ_M) ].        (7.2)

Splitting into storage and loss (`1/(1+iωτ)=(1−iωτ)/(1+ω²τ²)`):

    J' = J_U[1 + Δ_B ∫ D/(1+ω²τ²) dτ],
    J'' = J_U[Δ_B ∫ D ωτ/(1+ω²τ²) dτ + 1/(ωτ_M)].                          (7.3)

**7.3 Normalized spectrum.** Power-law over the band:

    D(τ) = α τ^{α−1}/(τ_H^α − τ_L^α),    ∫_{τ_L}^{τ_H} D(τ) dτ = 1.         (7.4) [V✓]

**7.4 Observables.** `G*=1/J*`, `Q_μ⁻¹ = Im G*/Re G* = J''/J'`, shear speed
`V_S=√(Re G*/ρ)`.

**7.5 Limits across geodetic→MHz** (`ρ` density [kg m⁻³]):
- `ω→∞` (ultrasonic): band integral →0 ⇒ `J'→J_U`, `G→G_U` (unrelaxed elastic)
  **[V✓]**.
- intermediate (anelastic-relaxed plateau): band integral →1 ⇒ `J'→J_U(1+Δ_B)`,
  hence the **relaxed shear modulus**

      G_R = G_U/(1+Δ_B).                                                    (7.5) [V✓]

- `ω→0` (geodetic/tidal): the Maxwell term dominates, `J''→J_U/(ωτ_M)`, giving the
  **viscous tail** `Q_μ⁻¹ → 1/[(1+Δ_B)ωτ_M] ∝ ω⁻¹` (`d ln J''/d ln ω = −1`)
  **[V✓]**. This is the tidal/strainmeter regime; present only where `τ_M` is small
  enough (hot/weak) that the Maxwell corner frequency has climbed into the band.

**7.6 Tidal phase lag (geodetic observable).** The strain response lags stress by

    δ(ω) = arctan(Q_μ⁻¹(ω)),                                               (7.6)

evaluated at the M2 tidal frequency `f=2.236×10⁻⁵ Hz`. **Dimensional check:** `J',
J''` in [Pa⁻¹] ✓; `Q_μ⁻¹`, `δ` dimensionless ✓.

---

## 8. The friction-matrix / GENERIC structure (sum over mechanisms)

**8.1 Convex dissipation potential.** The total dissipation potential Φ is a block sum over
fluxes (each block positive semi-definite ⇒ GSM-admissible by construction):

    Φ  = ½ η w·κ⁻¹·w  +  (1/2η)|σ^dev_melt|²  +  Σ_k ½(H_k/τ_k)ξ_k²
         + ½ q·Λ⁻¹·q  +  ½ Ḟ_fab:B:Ḟ_fab,                                   (8.1)

i.e. (a) Darcy/WIFF, (b) melt Maxwell, (c) squirt/anelastic SLS spectrum, (d)
thermal, (e) fabric evolution, with Onsager-symmetric off-diagonals (a)↔(d) and
(a)↔(e). Block (b) is written in its dual (force) form through the melt deviatoric
stress; its rate form is `½ η |ε̇^dev_melt|²`, the Legendre transform of `(1/2η)|σ^dev_melt|²`.

**8.2 Energy-weighted sum rule.** Because (0.5) weights each mechanism by the cycle
energy it stores,

    Q⁻¹_tot(ω) = Σ_α (E_α(ω)/E_tot(ω)) Q⁻¹_α(ω),                           (8.2)

**not** a naive sum of peaks. **8.3 Causality.** Each block is a positive sum of
Debye terms (or the viscous limit), each the Fourier transform of a causal kernel, so
`Q⁻¹_tot` satisfies the Kramers–Kronig relations (1.7) automatically.

---

## 9. The unifying scaling and its two limits

Every flow mechanism is a fluid-pressure-diffusion relaxation with

    f_c ~ D/ℓ²,    D = κ K/η  (hydraulic diffusivity).                      (9.1)

- **Squirt (grain scale):** `ℓ` ~ crack dimension, low effective `κ` (thin crack) ⇒
  `f_c ~ α³K/η` (§4).
- **Mesoscopic WIFF (band/fracture scale):** `ℓ ~ L` (band spacing) ⇒
  `f_c ~ κK/(ηL²)` (§6.6, `D_p=κ/ηS` with the storage factor).

One master scaling, two limits. **Dimensional check:** `D/ℓ²` = [m²s⁻¹]/[m²] = [s⁻¹]
✓; `κK/η` = [m²][Pa]/[Pa s] = [m² s⁻¹] ✓.

---

## 10. The fractional / Havriliak–Negami operator (continuous-spectrum closure)

**10.1 Continuous spectrum.** Replacing the discrete sum (3.1) by an integral over a
relaxation-time spectrum `g(τ)`:

    M*(ω) = M_R + (M_U−M_R) ∫₀^∞ g(τ) iωτ/(1+iωτ) dτ.                       (10.1)

**10.2 Power-law → fractional element.** A power-law `g` (equivalently a fractional
Darcy law `w=−(κ/η) ₀D_t^{1−a}∇p`, Caputo memory kernel) collapses (10.1) to the
**fractional Zener / Cole–Cole**:

    M*(ω) = M_R + (M_U−M_R)/(1+(iωτ₀)^{1−a}),   0<a<1.                       (10.2)

`a→1` recovers the single Debye (1.1); smaller `a` gives a broader, flatter
constant-`Q` band. The fractional kernel is the **continuous-internal-variable
(Mori–Zwanzig / SHD) realization**, which carries positive dissipation and
Kramers–Kronig consistency automatically.

**10.3 Anisotropic, two-scale generalization (the assembled operator).** For a
sheared fabric (skewed spectrum) with two scales (films + bands/fractures):

    C*_ijkl(ω) = C^R_ijkl + Σ_{m=1,2} ΔC^(m)_ijkl / [1+(iωτ_m)^{1−a_m}]^{b_m},  (10.3)

a two-scale **Havriliak–Negami** form: `a_m` from the spectral slope (Hurst exponent
`H` of the fabric correlation spectrum `B̃(k)`), `b_m` from spectral asymmetry; the
melt-Maxwell rolloff (5.2) multiplies each `ΔC^(m)`, the gradient term (M18) adds
`ℓ²k²`, the thermo-poro pair (M19) adds a coupled block. This is the full operator the
mechanisms collapse into (parameter map in `MECHANISMS_catalog.md` §4).

---

## 11. Verification log

`verify_derivations.py` (SymPy): **30/30 PASS**. Battery applied to each tagged
equation: forward symbolic equality `simplify(LHS−RHS)=0`; list of assumptions (all
moduli positive, `exp(+iωt)`, nothing injected mid-derivation); dimensional analysis
(separate check); limiting cases including ones that could falsify (e.g. `Υ→0` as
well as `Υ→1`; `H_R≤H_U`); numerical agreement via `lambdify` at 42 points with
logged seeds (20260627, 424242) and near-singular configurations (`x→0,∞`),
max relative residual `2.4×10⁻¹⁶`.

| Eq | Result | Status |
|---|---|---|
| 0.2,0.3,6.11 | dissipation = ½ω Im(M*)|ε̄|²; `Q⁻¹=M''/M'`; energy identity | PASS |
| 1.2–1.6 | Zener `M',M'',Q⁻¹`; peak `x*=√(M_R/M_U)`, height, FWHM=2log₁₀(2+√3) | PASS |
| 2.4–2.5 | Bessel integral; `Υ→1,0` limits | PASS |
| 6.6,6.7,6.10 | `p_p`, `H_u=H+Mα_B²`, `H_R` closed form; `H_R≤H_U` | PASS |
| 5.1,5.2,5.4 | `η*=η₀/(1+iωτ_M)`, `|η*|²`, `ω_c/ω_M=α³K_s/G_∞` | PASS |
| 7.4,7.5 | EBM normalization; `G_R=G_U/(1+Δ_B)`; viscous slope −1; `G→G_U` | PASS |
| 4.3–4.5 | squirt `ω_c(α)` closed form; exponents 3 (thin)/2 (equant); `n(α)`; crossover `α_c=c_eK_f/E'` | PASS |

**Reference status:** all literature loci are memory-tagged (network unavailable this
session) and listed in `MECHANISMS_catalog.md` §10; verify before manuscript use. The
derivations here are first-principles and reference-independent; the verification
artifact (`verify_derivations.py`) ships with them.

**Not yet Stage-2 escalated:** equations destined for an abstract/central-result claim
(e.g. the assembled HN operator 10.3, or any single load-bearing closed form) should
additionally pass the `advanced-derivation-verification` A1–A10 battery (two-CAS
cross-check, constant provenance with DOIs, next-order asymptotic bounds) before being
reported as a headline result.

---

## 12. Assumptions, limitations, and domain of validity (manuscript section)

A single organizing distinction governs this entire framework and should be stated
plainly in any paper built on it. **The spectral structure is rigorous; the absolute
magnitudes are a calibrated closure.** "Spectral structure" means the corner
frequencies `ω_c(α)` and their exponent crossover (§4), the Debye/Zener kernels and
their Kramers–Kronig consistency (§1, §6), the decomposition into bulk and shear
responses (§8), and the band-pass character of attenuation in `(φ,α)` and frequency;
these follow from first principles and are verified (`verify_derivations.py`,
`squirt_fem_solver.py`). "Magnitudes" means the relaxed and unrelaxed moduli
`K_R,K_U,G_R,G_U`, which require an effective-medium closure whose accuracy degrades
in exactly the regime (thin films at finite melt fraction) where the seismic signal is
strongest. Conclusions that rest on *where* features sit in frequency or geometry are
reliable; conclusions that rest on the *amplitude* of a velocity or `Q` anomaly inherit
the closure uncertainty and should be calibrated against laboratory or anchored
field data. The twelve specific assumptions below are organized by which side of this
line they fall on.

**12.1 Mean-field elastic closure (local Sneddon compliance).** The squirt corner
frequency (§4) and the operator's unrelaxed moduli treat each crack's opening as responding to
the *local* fluid pressure through the crack's mean compliance (Sneddon), rather than
to the full nonlocal penny-crack opening kernel `w(r)=(4/πE')∫…p(s)…` (the double-Abel
operator). This is the standard squirt assumption (Mavko & Nur 1975; O'Connell &
Budiansky 1977; Gurevich et al. 2010) and is what makes the radial pressure-diffusion
problem (§2, §4) tractable. *Justification and scope:* the nonlocal kernel changes the
spatial mode shape of the relaxing pressure field and hence shifts the O(1) prefactor
`ν*` (numerically pinned at 6.325 for the open crack↔pore topology in
`squirt_fem_solver.py`), but it **cannot change the exponent**, because the crack-
opening compliance `∝1/α` always dominates the thin-crack storativity contrast (§4.1):
the storativity ratio that sets `n(α)` is a property of the *integrated* fluid vs
elastic storage, which is insensitive to the internal mode shape. The full nonlocal
solve would refine `ν*` by a factor of order unity and is the natural Stage-2
refinement; it is not required for any statement about `ω_c∝α^n` or the crossover.

**12.2 Effective-medium closure for the magnitudes: two regimes, now implemented.**
The modulus magnitudes require an effective-medium closure, and a *single* closure
cannot span the `(φ,α)` plane because two genuinely different microstructures live
there. **(i) Dilute crack regime.** For non-interacting cracks the bulk increment is
Sneddon-derived and coincides exactly with Walsh (1965),
`1/K_dry=(1/K_s)[1+(16/9)((1−ν²)/(1−2ν))ε]`, and the shear increment is the
O'Connell–Budiansky (1974) form `(32/45)((1−ν)(5−ν)/(2−ν))ε`. This is accurate only for
crack density `ε≲0.1`. Because `ε=3φ/(4πα)` grows as `1/α`, the seismically interesting
thin-film regime (`α∼10⁻³`, `φ≳1%`) has `ε≫1`, where the dilute estimate collapses the
shear modulus toward zero (the HS lower bound), which is physically wrong, since a connected
solid skeleton at a few percent melt retains most of its shear strength. **(ii)
Texturally-equilibrated regime (Takei contiguity).** For melt distributed as an
equilibrium wetted network (films on faces, tubes along edges, set by the dihedral
angle), the controlling variable is the contiguity `χ(φ)` (the grain–grain contact
fraction), not an aspect ratio. The skeleton moduli are then **linear in `φ`** at small
`φ` with no `1/α` blow-up, and shear softens faster than bulk (raising `V_P/V_S`),
which is Takei's central diagnostic (Takei 1998, 2002; contiguity vs `φ` after von
Bargen & Waff 1986).

`observation_operator.py` implements **both**, plus the **exact Hashin–Shtrikman (1963)
bounds as rigorous rails**, and an `auto` closure that blends crack→contiguity in
compliance space with weight `w=1/(1+(ε/ε_crit)²)`, `ε_crit≈0.3`: dilute cracks where
they are valid, Takei contiguity in the high-`ε` thin-film zone. Verification (19/19 in
the operator's battery) confirms the saturated moduli of the `auto` and `takei`
closures stay **inside the HS bounds across the whole `(φ,α)` grid**, where the
crack-only closure does not, and that nothing is non-finite or negative.

*Honest flags on the contiguity closure.* The contiguity-vs-melt-fraction relation
`χ(φ,θ)=(1−φ)^{m(θ)}` and the modulus map `K_sk/K_s=χ^{a_K}`, `G_sk/G_s=χ^{a_G}` are
**Takei-consistent parametrizations of the correct structure, not Takei's tabulated
polynomials**: the steepness `m(θ)` and exponents `a_K,a_G` are flagged in the code and
should be replaced with the verified Takei (2002) functions and a von Bargen–Waff
contiguity table for quantitative magnitudes. What is rigorous and not parametrized: the
HS bounds (exact), the linear-in-`φ` (non-singular) character of the equilibrium regime,
and the requirement that any physical closure lie within the bounds. *Consequence:* the
ridge *location* `ω_c(α)=2πf` and the qualitative `(φ,α)` structure are reliable; absolute
`V_P/V_S` and `Q` *amplitudes* carry the closure-coefficient uncertainty, bracketed by
the HS rails.

*Non-dilute crack closures and the regime they delimit (`nondilute_emt.py`).* The crack
EMT can be carried to high crack density **without any new parametrized coefficients**:
the differential effective medium (DEM; Norris 1985; Berryman, Pride & Wang 2002, *GJI*
151:597; the scheme in the GassDem package, Kim et al. 2019, *Comput. Geosci.*) integrates
the *verified* Walsh/O–B dilute kernels evaluated at the current effective medium,
`dK/dε=−K·(16/9)(1−ν̄²)/(1−2ν̄)`, `dμ/dε=−μ·(32/45)(1−ν̄)(5−ν̄)/(2−ν̄)`, from the solid;
the self-consistent scheme (SC; Budiansky & O'Connell 1976) evaluates the same kernels at
the effective Poisson ratio with the full crack density, implicitly. Validation (7/7):
both recover the dilute limit as `ε→0`; DEM stays inside the HS bounds and is monotone and
non-percolating (isolated melt); crack interactions *soften*, ordering `SC ≤ DEM ≤ dilute`;
and SC *percolates* (loses rigidity) at a finite `ε_c`. The result that matters physically
is not a magnitude correction but a **regime delimitation**: for thin films the crack
density `ε=3φ/(4πα)` exceeds the percolation threshold at sub-percent melt (`α=10⁻³` gives
`ε≈2.4` at `φ=1%`), so a *crack network would have no shear rigidity*, yet observed
partial melt at these fractions transmits `S`-waves. Therefore the seismically relevant
geometry cannot be cracks; it must be the texturally-equilibrated wetted network, which
the Takei contiguity closure (sub-percolation-stiff, `G≈76` GPa where the crack SC gives
zero) represents. DEM and SC thus *bracket melt connectivity* for the crack microstructure
and *bound where that microstructure can apply at all*; the contiguity closure carries the
equilibrium regime. (Flag: the SC variant implemented is the linear effective-field form,
which loses rigidity near `ε_c≈0.36`; the canonical O–B coupled scheme percolates at
`ε_c=9/16≈0.56` with `ν̄→0`; the exact threshold is SC-variant-dependent and should be
taken from O'Connell & Budiansky 1976 for quantitative use. The DEM and the dilute-limit
and HS checks are not variant-dependent.)

**12.3 Cubic (lubrication) flow law.** Radial flux in the crack is taken as
`q=−(b³/12η)∂_rp` (parallel-plate Poiseuille). *Scope:* valid for thin apertures
(`α≲0.1`) and low reduced frequency (no inertial boundary layer; §12.9). The
approximation is *worst in precisely the equant regime* where the exponent tends to 2,
because there the lubrication picture of a slot breaks down and the flow becomes fully
three-dimensional. The exponent-3 (thin-film) regime, which is the seismic target, is
where the cubic law is most accurate. This asymmetry should be stated: the model is
most trustworthy exactly where it matters.

**12.4 Single relaxation time per mechanism vs an aspect-ratio distribution.** The
operator uses one corner frequency `ω_c(α)` per mechanism (the minimal effective spectral
operator). Real rocks contain a *distribution* of aspect ratios, which broadens each
Debye peak into a Cole–Cole/Havriliak–Negami band (§3, §10). *Justification:* the
minimal operator is the correct first object: it bounds the loss with the fewest
parameters and the crossover is handled analytically by integrating `ω_c(α)` over the
spectrum `c(α)` (eq. 4.6). *Consequence:* predicted `Q⁻¹` peaks are sharper (higher and
narrower) than observed; for inversion against broadband data the distributed kernel
(§10) should replace the single Debye, at the cost of one or two shape parameters.

**12.5 Gassmann assumptions for the relaxed (low-frequency) moduli.** `K_R` is the
Gassmann saturated modulus and `G_R=G_dry` (Gassmann 1951), used here via the
Mavko–Jizba (1991) two-frame construction (relaxed = saturated dry frame; unrelaxed =
saturated wet-stiffened frame). Gassmann assumes a fully connected pore space, a single
homogeneous solid mineralogy, low frequency (global pressure equilibration), and **no
chemical or wetting interaction between fluid and solid**. *Scope:* silicate melt can
violate the last assumption: it wets grain boundaries, has a contiguity-dependent
geometry (Takei & Holtzman 2009), and is chemically reactive with the host. Where melt
geometry is contiguity-controlled rather than crack-controlled, the Takei (2002)
poroelastic moduli are the appropriate relaxed-state closure and should be substituted
for Gassmann; the dynamic machinery (the retardation between `M_R` and `M_U`) is
unchanged.

**12.6 Anisotropy from oriented melt (now analyzed: `fabric_anisotropy.py`).** The
operator proper is the isotropic orientation average. Partial melt under deformation,
however, develops a melt-preferred orientation (MPO), aligned films/bands at a
characteristic angle to the shear plane (Holtzman et al. 2003; Takei & Holtzman 2009),
which makes the aggregate anisotropic. `fabric_anisotropy.py` adds this as a transversely-
isotropic (VTI) extension: a fraction `ζ` of the melt occupies aligned cracks (normal =
symmetry axis), contributing excess normal `Z_N` and tangential `Z_T` compliances in the
linear-slip / crack-density framework (Schoenberg–Sayers; Sayers & Kachanov 1995); the
remaining `(1−ζ)` is the isotropic background. The full VTI Christoffel velocities
`V_P(θ), V_{SV}(θ), V_{SH}(θ)` and the Thomsen (1986) parameters `(ε,γ,δ)` are computed
by 6×6 inversion. Three results, verified (9/9):

(i) **Fabric strength sets the magnitude.** `ζ=0` recovers exact isotropy; `ε,γ,δ` grow
monotonically with `ζ`, reaching `ε≈0.28` (28% P-anisotropy) and ~10% shear splitting at
strong alignment for a dilute-valid case (`φ`=1%, `α`=2×10⁻², `ε`≈0.12).

(ii) **The melt makes the anisotropy frequency-dependent, and the squirt corner frequency is the
crossover.** This is the key physics. Melt suppresses the *normal* compliance only:
`Z_N→Z_N/(1+W)` when undrained (the fluid resists crack opening), while the *tangential*
`Z_T` is fluid-independent (melt carries no shear). Hence the **P-anisotropy relaxes
across `ω_c(α)`** (≈24%→4% in the example) while the **shear splitting persists
unchanged**. Below `ω_c` the medium is both P- and S-anisotropic; above `ω_c` it is
shear-split-dominated. Which of the two regimes the seismic band samples is set by
where `ω_c(α)` (geometry, viscosity) falls relative to the band, a direct,
mechanism-grounded diagnostic linking the fabric to the same corner frequency derived in §4.

(iii) **What is rigorous vs flagged.** Rigorous and not parametrized: the VTI Christoffel
velocities and Thomsen parameters, the 6×6 inversion, `Z_N` (Sneddon-derived), and the
*frequency relaxation* of the anisotropy (driven by the verified `ω_c` and `W`). Flagged:
the tangential/normal ratio `Z_T/Z_N=R_T` (an O(1) Hudson/Kachanov penny-crack Poisson
factor) and the absolute compliance magnitudes (dilute closure, valid `ε≲0.1`). For thin
films whose `ω_c` is in-band but whose `ε≫1`, the magnitudes require the
contiguity/crack-density-tensor anisotropy extension; the qualitative frequency behavior
(P relaxes, S persists) is closure-independent.

**12.7 Linear, infinitesimal-strain viscoelasticity.** The entire framework is linear:
complex moduli, superposable relaxations, KK relations. *Justification:* seismic
strains are `∼10⁻⁶`, far below any nonlinear or finite-strain threshold, so linearity
is well satisfied for body- and surface-wave amplitudes. *Caveat at the other end of
the band:* tidal and longer-period forcing can reach strains where melt transport
becomes advective and the steady-state (Maxwell) limb (§5, §7) is the relevant physics;
the linear operator remains valid for the *modulus* response but not for any large-
amplitude transport. This bounds the geodetic end of the stated `10⁻⁸–10⁶` Hz range.

**12.8 Melt viscosity and its temperature/composition/volatile dependence.** The corner
frequency scales as `ω_c∝1/η`, so it is **the single most sensitive input**. Melt viscosity spans
orders of magnitude with temperature, composition, and especially dissolved water and
crystallinity (Giordano, Russell & Dingwell 2008). A factor-of-ten error in `η`
translates directly into a decade shift of the entire attenuation band in frequency.
*Consequence:* any inversion for melt geometry from the position of a `Q` band is
only as good as the assumed `η(T,X,H₂O,φ_crystal)`; this should be propagated as a
primary uncertainty, not a nuisance parameter. Conversely, if `η` is independently
constrained, the band position becomes a direct geometry (`α`) estimator.

**12.9 Frequency range and excluded physics.** The operator is quasi-static: it
includes grain-scale squirt (§2, §4), mesoscopic wave-induced flow (§6), and a sub-
solidus background band (§7), over `≈10⁻⁸–10⁶` Hz. **Excluded:** Biot global flow,
whose corner frequency sits near `ω_Biot=φη/(κρ_f)` in the MHz–GHz range for these parameters and
is therefore above the seismic band (Biot 1956; Johnson, Koplik & Dashen 1987); and all
inertial/scattering effects (the wavelength is assumed `≫` the heterogeneity scale, so
this is an effective-medium, not a scattering, theory). Using the operator near or above
the Biot corner frequency, or in strongly heterogeneous media where scattering `Q` competes with
intrinsic `Q`, is out of scope.

**12.10 Mechanism completeness.** The operator sums squirt + WIFF + a shear background.
It does **not** include dislocation/grain-boundary anelasticity beyond the parameterized
background, premelting/near-solidus relaxation (Yamauchi & Takei 2016), thermal
pressurization, or melting/freezing latent-heat effects, unless those modes are added
explicitly as further Debye/Andrade terms in the sum over mechanisms (§8). The architecture is
additive by construction, so each is a documented insertion rather than a
reformulation; but their omission means the present `Q` floor is a *lower bound* on
total intrinsic attenuation near the solidus.

**12.11 Density and the velocity mapping.** Bulk density uses simple volume mixing
`ρ=(1−φ)ρ_s+φρ_f`; thermal expansion and compositional density variation of the melt
are not separately modeled. Because velocities go as `√(M/ρ)`, a few-percent density
error maps to a `∼1%` velocity error, small relative to the modulus-closure
uncertainty (§12.2) but worth stating. Phase velocities are computed exactly from the
complex moduli (`V=1/Re√(ρ/M*)`), not via the small-`Q` approximation, so the velocity–
attenuation coupling is internally consistent.

**12.12 This is the forward operator, not the inverse problem.** `observation_operator.py`
maps `(φ,α,η,T)→(V_P,V_S,V_P/V_S,Q_P⁻¹,Q_S⁻¹)`. Tomographic *inversion* against it
introduces a separate layer of issues outside this document: finite ray/kernel
resolution, regularization and the resulting smoothing of sharp `(φ,α)` structure,
ray-theoretical vs full-waveform sensitivity, and the non-uniqueness between melt
fraction and melt geometry that the `Q_P⁻¹/Q_S⁻¹` discriminant is specifically intended
to break (bulk loss from squirt drives `Q_P⁻¹/Q_S⁻¹` above the shear-only value
`(4/3)(V_S/V_P)²`, panel d). The operator provides the forward map and the discriminant;
the inverse problem and its resolution analysis are a distinct undertaking.

**Net.** Use the framework for what is rigorous in it: the location and frequency
structure of velocity dispersion and attenuation, the exponent crossover, the
KK-consistent coupling between `V` and `Q`, and the bulk-loss melt discriminant.
Calibrate, bound, or replace the magnitude closure (§12.2, §12.5) before quoting
absolute anomaly amplitudes, and propagate `η` (§12.8) as the dominant control on band
position.

> **Erratum (2026-09-25), eq. 4.3.** The prefactor 12 assumes `α` = full aperture / radius, but `c_e = 4/π` is the
> Sneddon storativity for `α` = spheroid SEMI-axis ratio. With one convention (semi-axis; conductance at the central
> aperture `2αa`) the prefactor is 3: `ω_D = E'K_f α³/[3η(E'α + c_e K_f)]`, whose stiff-wall limit `α²K_f/(3η)` equals
> the Gurevich et al. (2010) kernel rate with c = 3. The mean aperture `(4/3)αa` would give 6.75 (factor ~2 residual).
> Code: `gsmq.squirt.omega_diffusion(..., c=3.0)`.
