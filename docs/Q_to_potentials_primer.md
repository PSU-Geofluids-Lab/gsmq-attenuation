# From Q⁻¹(ω) to potentials: a primer

*A new-user guide to what `K, H, B, C_u` mean, how a viscoelastic material becomes a relaxation
spectrum, what `τ` (relaxation time) has to do with `f` (frequency), and how the inversion
Q⁻¹(ω) → potential actually works, step by step.*

Companion to the SI section *“From attenuation to potentials”* and the slide decks
the Paper-1 slide deck (`slides/`) (the deeper
dive: gauge, resolution, the four gotchas).

---

## 1. The physical picture

A viscoelastic material stores some energy elastically (springs) and loses some to internal
friction (dashpots). GSM ("Generalized Standard Material") describes it with **two state
quantities** and **two energy functions**:

- **strain `ε`**: what you impose from outside (the wave squeezes the rock).
- **internal variables `α`**: hidden degrees of freedom that carry the material's *memory*
  (think: the stretch in each internal relaxing element, such as a grain-boundary region or a fluid pocket).

The mechanical cartoon is the **generalized-Maxwell (Wiechert) solid**: a fast spring in parallel
with several "Maxwell branches," each a spring in series with a dashpot.

![Wiechert model](figs/wiechert_model.png)

That picture is *exactly* what the four symbols encode.

---

## 2. The two potentials, and what `K, H, B, C_u` are

Everything comes from two convex functions:

- **Free energy `Ψ(ε, α)`**: the *recoverable, stored* (elastic) energy.
- **Dissipation potential `Φ(α̇)`**: governs how the internal variables *relax* (the lossy part).
  Its Legendre dual `Φ*(Xᵈ)` is the same dissipation written in terms of forces instead of rates.

In the linear theory both are quadratic, and the four matrices are simply their **curvatures**
(second derivatives):

| Symbol | It is the curvature… | Physical meaning | Units |
|--------|----------------------|------------------|-------|
| **`C_u`** | `∂²Ψ/∂ε²` | **unrelaxed (instantaneous) modulus**: the stiffness you feel the instant you push, before anything internal moves (the fast spring) | Pa |
| **`K`** | `∂²Ψ/∂α²` | **stiffness of the internal springs** (the back-stress that builds as hidden elements deform) | Pa |
| **`B`** | `∂²Ψ/∂ε∂α` | **coupling / lever**: how strongly pulling on `ε` loads each internal element | Pa |
| **`H`** | `∂²Φ/∂α̇²` | **viscosity**: the dashpot resistance; how fast the internal variables can move | Pa·s |

From these:

```
stress              σ   = ∂Ψ/∂ε = C_u ε + Bᵀ α
affinity            A_α = ∂Ψ/∂α = B ε + K α
driving force       Xᵈ  = ∂Φ/∂α̇ = H α̇ = −A_α      ⇒    H α̇ + K α = −B ε
```

Convexity of `Ψ` and `Φ` (i.e. `K, H` positive-definite) is what guarantees the **second law**:
the dissipation rate `𝒟 = Xᵈ·α̇ = α̇ᵀHα̇ = 2Φ ≥ 0` automatically. That is the whole point of the potential
formulation: admissibility is built in, not checked afterward.

---

## 3. From potentials to a spectrum (and to Q⁻¹)

Push the material at angular frequency `ω` and the complex modulus is

```
M(ω) = C_u − Bᵀ (K + iωH)⁻¹ B .
```

The **generalized eigenproblem** `K v = λ H v` (the Spectral Hessian Decomposition) diagonalizes
this into a sum of simple **Debye/Prony modes**:

```
M(ω) = C_u − Σ_n  Δ_n / (1 + iω τ_n) ,      τ_n = 1/λ_n .
```

Two facts fall out:

- **Sum rule (energy conservation):**  `Σ_n Δ_n = Bᵀ K⁻¹ B = C_u − C_relax`, where `C_relax` is the
  fully-relaxed (long-period) modulus.
- **Attenuation** is the loss tangent: `Q⁻¹(ω) = M″/M′` (`″` = imaginary, `′` = real part).

So a material, for all linear purposes, *is* a list of relaxation times and weights plus the fast
modulus: the **spectrum `{τ_n, Δ_n, C_u}`**. Each `(τ_n, Δ_n)` is one Maxwell branch in the cartoon
(`τ_n = H_n/K_n`, `Δ_n` set by the coupling `B`).

---

## 4. Is `τ` the same as `f`? No: they are reciprocals (times 2π)

`τ` is a **time** (seconds): the relaxation time of an internal mode, a property of the *material*.
`f` is a **frequency** (Hz): the rate of the wave you *probe* with. A mode of time `τ` dissipates
the most where `ωτ ≈ 1`, i.e. at

```
f ≈ 1 / (2π τ)        ( equivalently period ≈ 2π τ ,  ω = 2πf ) .
```

![tau versus f](figs/tau_vs_f.png)

Concretely: a `τ = 1 s` mode peaks near `f ≈ 0.16 Hz`. Long `τ` (slow relaxation) → low `f`; short
`τ` (fast relaxation) → high `f`. A spectrum spread over `τ ∈ [10⁻³, 10³] s` produces loss features
across roughly `f ∈ [10⁻⁴, 10²] Hz`. We describe the **material in `τ`** (intrinsic to its
microphysics) and make the **measurement in `f`**; the forward map converts via `ω = 2πf`.

---

## 5. The inversion, step by step

The forward map takes potentials → `Q⁻¹(f)`. The **inverse** takes a measured `Q⁻¹(f)` and recovers
the potential. Here is exactly how `gsmq.fit_admissible_spectrum` (and its uncertainty-aware sibling
`invert_Q_with_uncertainty.py`) does it.

**What you start with.** A loss spectrum: `Q⁻¹` measured at frequencies `f_j` (ideally with
uncertainties `σ_j`), all at one set of conditions (one temperature, grain size, melt fraction).

**Step 1. Choose the skeleton (fix what the data cannot resolve).**
Fix a *dense logarithmic grid* of relaxation times `{τ_n}` (say 24–40 points from `10⁻³` to `10³` s)
and fix `C_u` (the unrelaxed modulus, pinned by the high-frequency seismic velocity `V_S²ρ`). The
grid is the "graphic-equalizer bands": you will not move the bands, only set their levels. A single
loss curve cannot separately pin the times, the weights, *and* the absolute modulus, so you fix the
times (as a basis) and the fast modulus.

**Step 2. Parameterize admissibly.**
The unknowns are the weights `Δ_n ≥ 0` on the grid (and `C_relax = C_u − Σ Δ_n`). The constraint
`Δ_n ≥ 0` makes the result **thermodynamically admissible by construction**: `M″ ≥ 0`, `Q⁻¹ ≥ 0`
for *any* weights. (In the learned variant the weights are produced by an input-convex neural
network as a function of condition; `softplus`/`softmax` enforce `Δ_n ≥ 0` and `Σ Δ_n < C_u`.)

**Step 3. Solve.**
Predict `Q⁻¹(f_j)` from `{τ_n, Δ_n, C_u}` via the Prony modulus; minimize the misfit in
`log Q⁻¹` (it spans orders of magnitude) plus a smoothness penalty on `Δ_n(τ)` (so the fit does not
plant spurious spikes where the data are silent). This is a non-negative least-squares problem. The
recovered `{τ_n, Δ_n, C_u}` **is** the canonical GSM potential (the Wiechert form). One call:
`gsmq.fit_admissible_spectrum(ω, Qinv, C_u=…)`.

**Step 4. Quantify the non-uniqueness.**
Band-limited, noisy data do not pin a unique spectrum (the strength↔band-width trade-off). Run a
**parametric bootstrap**: perturb the data within `σ_j`, re-invert, repeat ~100×, and report the
*median + 16–84% band* on `Δ_n(τ)`. The band is tight where the data have frequency coverage and
blows up where they do not; that spread is the honest content of the inversion.

**Step 5. Interpret, carefully.**
You have recovered the relaxation spectrum = the potential, at the single (unknown) condition of the
data, exact on every linear observable. You have **not** determined the temperature (degenerate with
grain size and melt; see §6.1 of the paper), nor any higher-order/nonlinear structure, nor anything
outside the measured frequency band.

---

## 6. What the recovered potential can and cannot do

**Can (at its one state):** the full linear response. Reconstruct `(K, H, B, C_u)` from the spectrum
and you get the complex modulus, creep, **stress relaxation** (`σ` decays `C_u ε₀ → C_relax ε₀`),
the **hysteresis loop** (area `π M″ ε₀²` per cycle), and the response to **any strain history**
`ε(t)` via the time-domain ODE.

**Cannot, without adding structure:**
- **Temperature forcing**: the spectrum is one snapshot; to move in `T` you must *assume* (or
  separately fit) an Arrhenius law `τ(T) = τ_ref·exp[(E/R)(1/T−1/T_ref)]`. A single curve does not
  contain `E_a`.
- **Amplitude dependence**: in the linear theory `Q⁻¹` is strain-amplitude independent. Amplitude
  effects live in the **non-associative / dislocation** branch (the bipotential engine); the
  inverted linear spectrum is their small-amplitude limit.

---

## 7. The learned (neural-network) variant and the quadratic assumption

`gsmq.ICNNSpectrum` is the same inversion with the weights produced by an **input-convex neural
network** of a condition vector (e.g. normalized `T`). It **fixes** the `τ`-grid and `C_u` and
**learns** the weights `Δ_n(condition)`; equivalently it learns `B` on a fixed `(H, K-grid, C_u)`
skeleton. Trained on `Q⁻¹(f)` at several temperatures, it interpolates to a held-out temperature
(demo 10: held-out-`T` log₁₀ RMS ≈ 0.008), with admissibility guaranteed at every step.

Two honest caveats, both structural:
- The `T`-dependence is *learned within the data range* as a mode-reweighting, not as a physical
  Arrhenius law, so it does not extrapolate, and it does not hand you `E_a`.
- The whole construction assumes **quadratic potentials** (`Ψ`, `Φ` are quadratic ⇒ a Prony
  spectrum). That is all a *linear* observable like `Q⁻¹(ω)` can constrain: linear response probes
  only the Hessian (second-order) part of the potentials. Higher-order (anharmonic) terms produce
  amplitude-dependent response that a small-strain `Q⁻¹(ω)` measurement never excites, so they are
  unconstrained by linear attenuation data, by construction rather than by choice.

---

## 8. Try it

```bash
cd v2 && pip install -e .
# form inversion of a single curve:
python -c "import numpy as np, gsmq as gsm; f=np.logspace(-3,1,40); \
m=gsm.fit_admissible_spectrum(2*np.pi*f, gsm.OlivineJF10(T=1600, P=3e9, d=5e-3).Qinv(2*np.pi*f), C_u=80e9); \
print('recovered modes:', m.Delta_n.size, ' C_relax/GPa:', round(m.C_relax/1e9,1))"

# uncertainty-aware inversion (synthetic self-test; or pass a CSV f_Hz,Qinv,sigma_log10Q):
python demos/13_invert_Q_with_uncertainty.py

# what the inverted potential can forward-model (relaxation, hysteresis, T-forcing):
python demos/11_forward_from_inverted.py

# the forward↔inverse correspondence + gauge round-trip:
python demos/12_inverse_vs_forward_potential.py

# real data: invert lab + field Q to potentials, and train the learned model:
python demos/10_real_data_inversion.py
```

**Further reading:** SI §*“From attenuation to potentials”* (with Fig. S15–S16), and the decks
`slides/GSM_inversion_primer.pptx` (this primer) and `slides/GSM_inversion_deck.pptx` (gauge,
band-limited resolution, the four gotchas, logic pitfalls).
