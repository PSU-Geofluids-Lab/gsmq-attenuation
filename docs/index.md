# gsmq documentation

`gsmq` computes attenuation, dispersion, creep and relaxation from two convex thermodynamic potentials
(a Generalized Standard Material): a free energy $\Psi(\varepsilon,\boldsymbol\alpha)$ and a dissipation potential
$\Phi(\dot{\boldsymbol\alpha})$, with the relaxation equation $\mathbf H\dot{\boldsymbol\alpha}+\mathbf K\boldsymbol\alpha=-\mathbf B\varepsilon$.
One package serves both companion papers: Paper 1 (framework, the model library, literature benchmarks, shear
deformation and olivine thermometry) and Paper 2 (bulk attenuation in fluid- and melt-bearing rock, and the
partition of P-wave loss between bulk and shear). Symbols follow [`notation.md`](notation.md): $\Phi$ is the
dissipation potential and $\mathcal D$ the dissipation rate.

## Start here
| Document | What it is |
|---|---|
| [`../tutorials/README.md`](../tutorials/README.md) | **Students start here**: six executed notebooks, from two potentials to $Q$, olivine thermometry, nonlinear tangents, the bulk partition and inversion |
| [`../README.md`](../README.md) | Install, quick start, layout, module map |
| [`slides/gsmq_concepts.pdf`](slides/gsmq_concepts.pdf) | Slides on the concepts and the method: the two potentials, normal modes, admissibility, response functions, generalized Burgers chains, fitting and bulk attenuation (source and rebuild: [`slides/README.md`](slides/README.md)) |
| [`Q_to_potentials_primer.md`](Q_to_potentials_primer.md) | New-user primer: what $\mathbf K$, $\mathbf H$, $\mathbf B$, $C_u$ mean; $\tau$ vs $f$; how $Q^{-1}(\omega)$ becomes potentials |
| [`notation.md`](notation.md) | The shared symbol table for both papers and all documentation |
| [`fitting.md`](fitting.md) | Fitting the two potentials to data (stress--strain records and Q(f)), what each data type identifies, and the GUI (`gsmq-gui`) |
| [`models/index.md`](models/index.md) | Model catalogue: every model in `gsmq` with its GSM status, documentation page, demo, tests and Paper 1 SI section |
| [`../demos/README.md`](../demos/README.md) | The runnable demos (`make demos`): what each shows, which models, which figures |
| [`api.md`](api.md) | API reference for every module (generated from the docstrings by `python docs/build_api.py`; `make docs`) |

## Model pages
Classical: [Maxwell](models/maxwell.md), [Kelvin–Voigt](models/kelvin_voigt.md), [standard linear solid](models/sls.md), [Burgers](models/burgers.md).
Andrade family and review sets: [Andrade and pseudo-Andrade](models/andrade.md), [Sundberg–Cooper](models/sundberg_cooper.md), [Cole & Durell ice](models/cole.md), [the Tobie et al. (2025) family](models/tobie_family.md).
Olivine and melt: [extended Burgers / OlivineJF10 and the VBRc methods](models/olivine_jf10.md), [MushJF10](models/mush_jf10.md), [Yamauchi–Takei pre-melting and melt](models/premelt_yamauchi_takei.md), [McCarthy master curve](models/mccarthy_master_curve.md).
Bulk: [bulk Maxwell, bulk SLS and the isotropic GSM](models/bulk_isotropic.md).
Nonlinear: [power-law tangent](models/powerlaw_tangent.md), [dislocation back stress](models/dislocation_backstress.md), [SCAM brittle damage](models/scam.md), [bipotentials](models/bipotentials.md), [Drucker–Prager integrator and general bipotential solver](models/druckerprager.md), [composite creep with grain-size and dislocation-density evolution](models/composite_creep.md).
Data-driven: [learned potentials](models/learned_potentials.md).

## Analysis modules behind the papers' numbers
All analysis the papers depend on lives in `gsmq`; the scripts in `repro/` only wire configuration to it, draw the
figures and write the macros.
| Module | What it holds | Used by |
|---|---|---|
| `gsmq.inversion` | Paper 1 inversion: admissible-spectrum fit with pruning of near-empty modes, exact $C_u$-normalised response functions ($Q^{-1}(f)$, $G(t)/C_u$, $J(t)C_u$), creep sum-rule check, the $(T,\ln d)$ grid posterior with a log-uniform grain-size prior, ridge slope and prior-limited width, $\ln d$ refinement, coverage statistics | `repro/paper1/fig_synth_inversion.py`, `inversion_identifiability.py`, `inversion_ql6_prem.py`, `thermometry_joint.py`; `gsmq.thermometry.invert_temperature` |
| `gsmq.fielddata` | Paper 2 field data: NZ-wide 2.3 $Q_P$, $Q_S$ and velocity tables (spread-function convention: small SF = resolved, SF = 6 unconstrained), column permutation test; Butler (2025) digitized spectra, the censored maximum-likelihood fit in $\ln Q^{-1}$ with fitted scatter, residual autocorrelation length, AIC/BIC scaled to $n_\mathrm{eff}$ | `repro/paper2/geothermal_partition.py`, `hawaii_fit.py` |
| `gsmq.observation` | Exact $Q_P$ partition and its ratio form $Q_K^{-1}/Q_S^{-1}=(Q_S/Q_P-L_S)/L_K$ (`bulk_shear_ratio`, `qs_over_qp_from_ratio`) | Paper 2 Secs 3, 6 |
| `gsmq.texture.melt_squirt_Qinv` | Fast compliance-form $Q_K^{-1}$, $Q_S^{-1}$ of the texture melt-squirt GSM | `repro/paper2/hawaii_fit.py` |
| `gsmq.poro.johnson_patchy_saturation`, `johnson_params_from_layering` | Johnson patchy saturation between the Gassmann–Wood/Hill limits; its $	au,\zeta$ from the asymptotes of the exact periodic layering | `repro/paper2/fig05b_hawaii.py`, `fig06_co2.py` |

## Theory
| Document | What it is |
|---|---|
| [`Q_to_potentials_primer.md`](Q_to_potentials_primer.md) | From $Q^{-1}$ to potentials, step by step (Paper 1) |
| [`theory_bulk.md`](theory_bulk.md) | Paper 2 derivations for bulk (volumetric) deformation, with the audit errata that override the prototype text |
| [`mechanisms_catalog.md`](mechanisms_catalog.md), [`framework_attenuation.md`](framework_attenuation.md) | Paper 2 framing: mechanism catalogue and attenuation mode map (`figs/attenuation_mode_map.png`) |
| Paper 1 Supporting Information | Published with Paper 1 (not in this repository): second law to two potentials, normal modes and the Gibbs dual, the model library, power-law spectra and narrow kernels, bipotentials, inversion, sensitivity |
| [`priors.md`](priors.md) | The physical constraints every result must satisfy, and the tests that enforce them |

## Conventions (all modules)
- SI units; time dependence $e^{+i\omega t}$; $Q^{-1}=M''/M'$; a relaxation spectrum $(\tau_n,\Delta_n)$ and its Gibbs dual
  (retardation) spectrum $(\tau_{ret},\delta J_n,\eta)$ describe the same material.
- Only $\Delta/C_u$ is identifiable from $Q$ (a ratio). $Q$ is therefore immune to errors in $G_U$ and density; $V_S$ is not.
- Every number quoted in a paper is a LaTeX macro generated from `config/params.toml` (`make numbers`). Numbers in
  these documentation pages are typed, but each is what the code prints (the demo or test named next to it).
- Literature models are benchmarked against their published equations and model outputs, not against
  stress–strain data (which are scarce). VBRc forms are a Python transcription of the VBRc source.
