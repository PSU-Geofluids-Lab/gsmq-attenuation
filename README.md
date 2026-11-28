# gsmq — seismic attenuation and transient rheology from two thermodynamic potentials

`gsmq` computes the complex modulus M(ω), attenuation Q⁻¹(ω), creep and relaxation of
linear (and, for dislocations/SCAM, nonlinear) viscoelastic solids from **two convex potentials**:
a free energy Ψ and a dissipation potential 𝒟 (a Generalized Standard Material, GSM; notation in `docs/notation.md`). Lab
stress–strain tests, seismic/tidal Q and geodetic transients are three read-outs of the same
relaxation spectrum; the package makes that explicit and checks it numerically.

It is the code base for two companion GJI papers:

| | Paper 1 (framework + shear channel) | Paper 2 (bulk attenuation) |
|---|---|---|
| Scope | GSM theory, Gibbs dual (creep ↔ relaxation), literature benchmarks (VBRc methods, Burgers, Andrade, back-stress, dislocation, SCAM, bipotentials), KK-exact broadband olivine, identifiability, Q/V_S thermometry, one short bulk example | Q_K and the Q_K/Q_μ partition: poroelastic, crack/squirt, mesoscopic, anisotropic, phase-change and thermoelastic mechanisms |
| Physics | `core`, `models`, `rheology_library`, `materials`, `readouts`, `fit`, `vbr_*`, `dislocation`, `scam`, `composite`, `bipotential`, `druckerprager`, `thermometry`, `inversion` | `poro`, `cracks`, `squirt`, `fabric`, `observation`, `bulk_mechanisms`, `texture`, `fielddata` |
| Scripts | `repro/paper1/` | `repro/paper2/` |
| Manuscript | `paper1/main.tex` + `paper1/si/` | `paper2/main.tex` + `paper2/si/` |

**Rule of the repo:** all physics lives in the `gsmq` package; `repro/` scripts only set
parameters, call `gsmq`, and write numbers/figures to `build/`.

## Changes from the v1 draft code

The **v1 code** (package `gsm`) behind the original draft of Paper 1 is not part of this repository and is not
imported anywhere in v2. v2 was forked from it and changes it in ways that matter for the papers:

- **Olivine:** v1 `OlivineModel` (truncated Andrade band anchored at lab grain size) rolls over at
  low frequency / high T and is ~10× too attenuating at mantle grain size. v2 `OlivineJF10` is the
  full Jackson & Faul (2010) extended Burgers + Maxwell as an exact GSM. v1 classes remain in
  `materials` for comparison only.
- **Solver:** `GSMModel.from_retardation` builds a generalized Burgers chain and finds the spectrum
  from the secular equation, exact for any span of τ (checked against 90-digit arithmetic to 35 decades). SciPy's default dense driver loses the slow rates beyond ~15 decades; general `GSMModel(K, H, ...)` uses the QR driver, good to ~1e-6 out to 30 decades.
- **Master-curve models:** `premelt_gsm`, `mxw_gsm` give KK-exact and calibrated (NNLS) GSM versions
  of the VBRc narrow-kernel models, which are not Kramers–Kronig pairs (derivation in
  the Supporting Information of Paper I).
- **New modules:** creep/retardation spectrum, thermometry, all Paper-2 bulk modules, bipotential
  convexity checks, and the fixed-bias nonlinear Q of the dislocation model.
- **Fixes:** Burgers now in physical (η_M, η_K) coordinates, loop-area sign, SCAM e:e term, and the
  bulk example (v1 implied K_s ≈ 157 GPa).
- **Numbers:** no typed numbers; all come from `config/params.toml` (see below).

## Install and run

```bash
conda env create -f environment.yml   # conda env `gsmq`: Python 3.11 + gsmq (editable) with all extras
conda activate gsmq
# or, in any Python >= 3.11 environment:  pip install -e ".[figures,test]"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # see note below
make test       # full suite: theory identities, literature benchmarks, number-drift guards
make figures    # all Paper-1 figures -> build/ (runs the worked examples first)
make numbers    # build/numbers_paper1.tex: every Paper-1 number as a \newcommand macro
make paper2-numbers   # Paper-2 figures + numbers + Table S1 (macros for the manuscript)
# make paper1 / paper2 / papers compile the manuscripts in the authors' working copy (not part of the public release)
make demos      # run every demo, demos/01-42 (figures in demos/figs/)
make docs       # regenerate docs/api.md from the docstrings
```

**Threads.** Run with single-threaded BLAS (`OMP_NUM_THREADS=1`, as above; `make test` and `make demos` set it
themselves). The GSM matrices are small (N ~ 10²), so threaded BLAS only adds overhead, and on a busy machine it
makes model construction 10-100× slower (the thermometry quick start below then takes many minutes instead of ~20 s).

Dependencies: numpy, scipy, sympy, mpmath; matplotlib for figures; pytest, nbformat, nbconvert for tests; `iapws` for the Paper-2
geothermal case (`pip install -e ".[repro]"`). LaTeX: pdflatex with the `lmodern` fonts.

## Quick start

**New to this?** Work through the six notebooks in [`tutorials/`](tutorials/README.md) first (student starting place).

```python
import numpy as np, gsmq
from gsmq import thermometry as th

# Broadband olivine at LVZ conditions (T [K], P [Pa], grain size d [m])
m = gsmq.OlivineJF10(T=1600.0, P=4.7e9, d=5e-3)
m.Qinv(2*np.pi*np.array([1e-2, 1.0]))          # Q^-1 at 0.01 and 1 Hz -> [0.0093, 0.0028]
np.isclose(m.Delta_n.sum(), m.C_u - m.C_relax)  # sum rule (= KK dispersion sum rule) -> True

# The same potentials give creep: retardation spectrum and steady-state viscosity
tau_ret, dJ, eta_ss = m.retardation_spectrum()  # eta_ss ~ 2.3e23 Pa s

# Phase velocity and a temperature estimate from Q (grain size marginalised)
th.phase_velocity(m, [0.01], th.density(1600.0, 4.7e9))           # ~4566 m/s
r = th.invert_temperature(0.01, 4.7e9, Qinv_obs=1/80, sig_lnQ=0.2)  # PREM LVZ Q
r["T_mean"], r["T_sd"]                                              # ~1669 ± 78 K
```

Any GSM can also be built directly from (K, H, B, C_u), from a relaxation spectrum
(`GSMModel.from_spectrum`) or from a retardation spectrum (`GSMModel.from_retardation`).

## GUI

```bash
pip install -e ".[gui]"     # streamlit, plotly, pandas
gsmq-gui                    # opens the app in the browser (also: python -m gsmq.gui)
```

Four tabs: **forward model** (pick a model and its parameters; Q⁻¹(f), modulus dispersion, creep and relaxation
from the same two potentials), **fit a stress-strain record** (creep, relaxation or any loading history, from a
built-in example or your own CSV), **fit Q(f) data** (Q⁻¹ alone, or with the storage modulus or phase velocity,
which fixes the absolute moduli), and **how it works** (the theory behind the fits and what the data identify).
The fits are the functions of [`gsmq/fit.py`](gsmq/fit.py) (non-negative least squares on a log-τ grid,
smoothing weight by the discrepancy principle), which can be called directly from Python.

## Layout

```
gsmq/                the package (physics only; Paper 1 and Paper 2)
  fit.py             admissible GSM fits to stress-strain records and Q^-1(f) (docs/fitting.md)
  examples.py        synthetic data sets with a known truth (for the fits, the GUI and the demos)
  gui/               the browser GUI (gsmq-gui)
config/params.toml   single source of truth for every parameter a paper quotes
repro/
  paper_numbers.py   params.toml + worked examples -> build/numbers_paper1.{tex,json} (LaTeX macros)
  expected_numbers_paper1.json   snapshot guarded by tests/test_paper_numbers.py
  figstyle.py        shared figure style (validated palette, GJI widths)
  paper2_numbers.py  -> build/numbers_paper2.{tex,json}; paper2_table_s1.py -> Paper-2 Table S1
  paper1/            Paper-1 figure, worked-example and SI scripts
  paper2/            Paper-2 figure and application scripts
data/                the digitized Butler (2025) spectra; data/external/ is fetched by repro/fetch_external_data.sh
tutorials/           six executed student notebooks, generated by tutorials/build_tutorials.py
demos/               runnable demos, one or more per model family (demos/README.md)
docs/                index, model catalogue (docs/models/), fitting and GUI (docs/fitting.md), notation, API
                     reference, primer, Paper-2 theory notes
tests/               pytest suite
build/               generated outputs (never edit by hand)
```

The authors' working copy also holds the manuscripts, slide decks and revision records, which are not part of the
public release.

## Module map

| Module | Contents | Checked against (tests/) |
|---|---|---|
| `core` | `GSMModel` (K, H, B, C_u) → relaxation spectrum (Kv = λHv); `from_spectrum`; `from_retardation` (secular-equation spectrum); `compliance`, `Qinv`; `retardation_spectrum`; `creep_response` (stress control); `time_domain_response` (strain control) | sum rule, causality/passivity, Gibbs dual and interlacing, creep vs analytic |
| `models`, `rheology_library` | Maxwell, Kelvin–Voigt (as an SLS limit), SLS, Burgers (physical η_M, η_K), Andrade (modulus and Tobie/Efroimsky compliance forms), Sundberg–Cooper, extended Burgers, Cole (ice), bulk Maxwell/SLS, power-law tangent, `MesoscopicFlowModel` (exact drained slab); catalogue in `docs/models/index.md` | closed forms, Gassmann limits, ω^−1/2 tail, published forms (tests/test_model_library.py) |
| `readouts` | every read-out of one GSM: hysteresis loop and energy per cycle, complex viscosity, tidal Love number k₂ and lag, time-domain forward solve | energy identity ΔW/2πW = M″/M′, k₂ limits, ODE vs spectral |
| `materials` | `OlivineJF10`, `MushJF10` (melt-dependent compliance and times), `BackstressModel`; v1 `OlivineModel`/`MushModel` (reference only) | VBRc transcription, no roll-over, Hein Eq. 19 |
| `vbr_reference`, `vbr_bridge` | Python transcription of VBRc anelastic methods (no Octave); Gibbs-dual bridges; `premelt_gsm`, `mxw_gsm` (exact / calibrated) | exact vs narrow-kernel forms, sec(πα/2) derivation |
| `dislocation`, `scam`, `bipotential` | Breithaupt/Hein back-stress dislocation model with fixed-bias forced oscillation (tan δ₁, loop area, THD); SCAM; bipotentials (separately convex Drucker–Prager, SCAM dual potential, generic convexity/Fenchel–Young checker) | published equations (no stress–strain data fits), convexity certificates |
| `thermometry` | density, phase velocity, anharmonic vs anelastic ∂lnV/∂T, low-loss correction, grid T inversion from V_S, Q or both | elastic limit, Karato (1993) Eq. 5 |
| `learned`, `mixing`, `scaling` | admissible (ICNN / NNLS) spectrum fits; co-active mechanisms (`series_mechanisms`: common stress, compliances add; `parallel_mechanisms`: common strain) and Voigt/Reuss/HS bounds; Arrhenius/grain/water shifts | admissibility, Voigt–Reuss–HS bounds |
| `fit`, `examples`, `gui` | admissible GSM fits to stress-strain records (strain or stress control) and to Q^-1(f) with or without a modulus (NNLS, discrepancy-principle smoothing, ensemble); synthetic data with known truth; the browser GUI | exact convolution basis (and a wrong quadrature that the test rejects), recovery inside the window, normalisation, gauges, headless GUI (tests/test_fit.py, tests/test_gui.py) |
| `texture` | Paper 2: melt contiguity laws (textural equilibrium default), calibrated skeleton closure, relaxed/unrelaxed limits for any pocket mix, melt squirt as admissible models with storage consistent with the assigned compliance | continuity, superadditivity (K_U ≥ K_R), identical pockets → shear only |
| `poro`, `cracks`, `squirt`, `fabric`, `observation`, `bulk_mechanisms` | Paper 2: Gassmann, Brown–Korringa, Wood/Hill, exact layered WIFF, Johnson patchy; dilute/SC/DEM cracks; coupled K+μ squirt and the disk-drainage kernel as an exact GSM (single and log-normal crack populations); VTI, anisotropic Gassmann, Backus layering and Christoffel directional Q; exact Q_P/Q_S/Q_K partition; melting–freezing and thermoelastic bulk relaxation | bulk-literature benchmarks B1–B11, finite-difference cross-checks |

## Conventions

- SI units throughout; time dependence e^{+iωt}; Q⁻¹ = M″/M′.
- Only the ratio Δ/C_u is identifiable from Q; the models are gauge-invariant in the internal
  variables (see Paper 1, identifiability).
- **Numbers policy:** the manuscripts quote only macros generated from code (`build/numbers_paper1.tex`,
  `build/numbers_paper2.tex`, `build/numbers_readouts.tex`, `build/p1_si_*.tex`). To change a number, edit
  `config/params.toml` (or `config/paper1_inputs.toml`), rerun the generator, and refresh the snapshot
  (`python repro/paper_numbers.py --snapshot`, `python repro/paper2_numbers.py --snapshot`) once intended.
- Benchmarks against literature models compare to their *equations*. Stress–strain data for
  back-stress/dislocation/SCAM models are sparse, and no claim is made beyond equation agreement.

## Status and known gaps

- Every figure and number of both papers builds from this repository (`make figures numbers paper2-numbers`).
- Illustrative Paper-2 parameters are listed in Paper-2 Table S1; phase-change inputs are independent literature
  values and do not reproduce Weidner & Li (2021) (stated in the paper).
- The Armstrong–Frederick dissipation function is not a separately convex bipotential as written (at fixed back stress its
  domain is two rays of different slope, a non-convex set); only D ≥ 0 is claimed, and it is checked at every step.
