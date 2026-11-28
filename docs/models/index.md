# Model catalogue

Every rheological model in `gsmq`, written as a Generalized Standard Material: a free energy $\Psi(\varepsilon,\boldsymbol\alpha)$, a dissipation potential $\mathcal D(\dot{\boldsymbol\alpha})$ and, for linear models, the relaxation equation $\mathbf H\dot{\boldsymbol\alpha}+\mathbf K\boldsymbol\alpha=-\mathbf B\varepsilon$ whose normal modes $\mathbf K\mathbf v=\lambda\mathbf H\mathbf v$ give an exact Prony series. Notation follows [`../notation.md`](../notation.md). Each model page has the same sections: published constitutive form with its source, the potentials and $\mathbf K$, $\mathbf H$, $\mathbf B$ (or the bipotential), GSM status, a worked example with the numbers the code prints, fully captioned figures, and the tests that check it.

GSM status key:
* finite: an exact finite GSM, meaning a finite $(\mathbf K,\mathbf H,\mathbf B,C_u)$ and an exact Prony series.
* ∞-chain: an exact infinite chain. The compliance is a Stieltjes function (a continuous retardation density), and any finite `gsmq` object truncates it with a stated error.
* closest-adm.: the published $J_1$, $J_2$ pair is not a Kramers–Kronig pair, so no GSM reproduces it exactly. `gsmq` offers the closest admissible GSM and, where it makes sense, the exact GSM of the published spectrum read as a density.
* nonlinear: a non-quadratic $\mathcal D$ (associative) or a bipotential (non-associative). The tangent about a steady state is a finite GSM.
* parameter law: not a model on its own; it moves $\mathbf K$ or $\mathbf H$ of another model.
* not a GSM object: a complex modulus or an elastic closure used inside other models; listed for completeness.

Tests are in `tests/` (`ML` = `test_model_library.py`). Demos are in [`../../demos/`](../../demos/README.md). SI sections refer to `paper1/si/` (`SI_models.tex` inputs `SI_models_band.tex` and `SI_models_nonlinear.tex`; those two files were being written in parallel on 2026-09-26, so check the titles against the current SI); "none" means the Paper 1 SI has no section for that model yet.

## Linear models, one shear channel (Paper 1)

| Model (`gsmq` object) | Family | GSM status | Page | Demo | Tests | Paper 1 SI section |
|---|---|---|---|---|---|---|
| `MaxwellModel(k, eta)` | classical | finite (N = 1, fluid) | [maxwell.md](maxwell.md) | 15, 01 | ML `test_maxwell_*`; `test_limiting_cases.py`, `test_sum_rule_and_properties.py` | `SI_models.tex` "Maxwell" |
| `KelvinVoigtModel(G, eta)` | classical | finite, degenerate ($C_u=\infty$; SLS limit) | [kelvin_voigt.md](kelvin_voigt.md) | 15 | ML `test_kelvin_voigt_is_the_sls_limit` | `SI_models.tex` "Kelvin–Voigt" |
| `StandardLinearSolid(k1, k2, eta)` | classical | finite (N = 1, solid) | [sls.md](sls.md) | 15, 01 | ML `test_sls_*`; `test_creep_and_retardation.py` | `SI_models.tex` "Standard linear solid (Zener)" |
| `BurgersModel(k_M, k_K, eta_M, eta_K)` | classical | finite (N = 2, fluid) | [burgers.md](burgers.md) | 15, 01 | ML `test_burgers_*`; `test_creep_and_retardation.py` | `SI_models.tex` "Burgers" |
| `GSMModel(K, H, B, C_u)`, `.from_spectrum`, `.from_retardation` | generic constructors | finite | [`../Q_to_potentials_primer.md`](../Q_to_potentials_primer.md) | 01, 12 | `test_sum_rule_and_properties.py`, `test_creep_and_retardation.py`, `test_convergence_symmetry.py` | `SI_derivations.tex` (all); `SI_models.tex` "The general recipe" |
| `AndradeCreepModel` (`.from_efroimsky`, `.from_tobie`), `andrade_relaxation_function` | Andrade | ∞-chain | [andrade.md](andrade.md) | 16 | ML `test_andrade_*`, `test_efroimsky_*`, `test_pure_andrade_*` | `SI_models_band.tex` "Andrade: the compliance form and its exact chain"; `SI_andrade_prefactor.tex` |
| `pseudo_andrade_maxwell(model, omega0)` | Andrade | closest-adm. at one frequency (a different GSM for each $\omega_0$) | [andrade.md](andrade.md#pseudo-andrade-not-a-gsm-of-andrade) | 16 | ML `test_pseudo_andrade_matches_one_frequency_only` | `SI_models_band.tex` "Andrade: the compliance form and its exact chain" (pseudo-Andrade paragraph) |
| `SundbergCooperModel` | Andrade | ∞-chain | [sundberg_cooper.md](sundberg_cooper.md) | 16 | ML `test_sundberg_cooper_*` | `SI_models_band.tex` "Sundberg–Cooper" |
| `vbr_bridge.rudge_diffusion_Jstar`, `rudge_tauH` | Andrade (diffusion-creep GBS) | ∞-chain | [andrade.md](andrade.md) (Efroimsky form) | – | `test_diffusion_creep.py`; ML `test_efroimsky_mapping_and_rudge_identity` | none |
| `AndradeModel(C_u, C_relax, alpha, ...)` (v1) | Andrade, modulus side | finite (truncated relaxation band; not the Andrade creep law) | [andrade.md](andrade.md) ("Relaxation side") | – | `test_prefactor_derivation.py`, `test_limiting_cases.py`, `test_convergence_symmetry.py` | `SI_models_band.tex` "Band-limited Andrade in modulus form"; `SI_andrade_prefactor.tex` |
| `ColeModel(mode="exact"/"fk"/"calibrated")`, `cole_published_Jstar`, `cole_X`, `fuoss_kirkwood_density` | ice dislocation (Cole & Durell) | closest-adm. (every reading an ∞-chain) | [cole.md](cole.md) | 17 | ML `test_cole_*` (4) | `SI_models_band.tex` "Cole–Durell model for ice"; `SI_andrade_prefactor.tex` Steps 4–6 |
| The T25 family (Maxwell, Kelvin–Voigt, Burgers, Andrade, Sundberg–Cooper, Cole, bulk Maxwell, pseudo-Andrade) | review set | see rows | [tobie_family.md](tobie_family.md) | 16, 15, 17, 19 | ML `test_tobie_zoo_silicates_at_earth_tidal_periods` | `SI_models.tex`, `SI_models_band.tex`, `SI_models_nonlinear.tex` |
| `OlivineJF10(T, P, d, fit)` | extended Burgers (Jackson & Faul 2010) | ∞-chain (bounded band + Maxwell) | [olivine_jf10.md](olivine_jf10.md) | 23, 02 | `test_olivine_jf10.py` (6) | `SI_models_band.tex` "Extended Burgers (Jackson and Faul)"; `SI_derivations.tex` "Generalized Burgers chain and the secular equation"; `SI_sensitivity.tex` |
| `vbr_bridge.extended_burgers_retardation`, `extended_burgers_Jstar`, `lau_faul_model`, `complex_viscosity`, `andrade_Jstar`, `andrade_retardation` | extended Burgers, VBRc Andrade, Lau & Faul | ∞-chain | [olivine_jf10.md](olivine_jf10.md) | 03, 23 | `test_vbr_bridge.py` (4) | `SI_models_band.tex` "Extended Burgers (Jackson and Faul)" |
| `ExtendedBurgersModel` (v1) | extended Burgers, modulus side | finite (two truncated relaxation bands) | [olivine_jf10.md](olivine_jf10.md#which-object-is-the-extended-burgers-model) | – | none | none |
| `OlivineModel`, `MushModel`, `OLIVINE_DEFAULTS` (v1) | olivine, modulus side | finite (truncated band) | [olivine_jf10.md](olivine_jf10.md) (GSM status) | – | `test_regression.py`, `test_sum_rule_and_properties.py`, `test_learned.py`, `test_mixing.py` | `SI_andrade_prefactor.tex` |
| `MushJF10(phi, T, P, d, ...)` | olivine + melt | ∞-chain | [mush_jf10.md](mush_jf10.md) | 23, 02 | `test_mush_jf10.py` (4) | `SI_sensitivity.tex` |
| `vbr_bridge.premelt_gsm`, `premelt_yt24_gsm`, `premelt_Jstar`, `premelt_X`, `premelt_ApSigp`, `YT24_DIRECT_MELT` | pre-melting + melt (Yamauchi & Takei 2016, 2024) | closest-adm. (printed eq. 7) or ∞-chain (`mode="exact"`) | [premelt_yamauchi_takei.md](premelt_yamauchi_takei.md) | 18, 06, 03 | ML `test_yt24_*`; `test_premelt_exact.py`, `test_premelt_water.py` | `SI_models_band.tex` "Yamauchi–Takei pre-melting (2016) and melt (2024)"; `SI_andrade_prefactor.tex` Steps 4–6 |
| `vbr_bridge.mxw_gsm`, `mxw_Jstar`, `mxw_X` | master curve (McCarthy et al. 2011) | closest-adm. or ∞-chain | [mccarthy_master_curve.md](mccarthy_master_curve.md) | 23, 03 | `test_mxw_master_curve.py` (3) | `SI_models_band.tex` "McCarthy master curve"; `SI_andrade_prefactor.tex` Steps 4–6 |
| `vbr_bridge.eagbs_distributed_modulus` | elastically accommodated GBS, log-normal (Li & Rudge 2026) | ∞-chain (returns $G^*(\omega)$, not a `GSMModel`) | none | – | `test_diffusion_creep.py` | none |
| `BackstressModel(T, sig_MPa, d)` | linearised dislocation back stress (Hein 2025; VBRc `backstress_linear`) | finite (N = 1, solid) | [dislocation_backstress.md](dislocation_backstress.md) | 21 | `test_vbr_reference.py`, `test_dislocation.py` | `SI_models_nonlinear.tex` "Dislocation back stress (Breithaupt and Hein) and its exact tangent" |
| `vbr_reference.eburgers_vbrc`, `andrade_analytical_vbrc`, `backstress_linear_vbrc`, `Gu_anharmonic` | VBRc transcriptions (reference only) | not a GSM object (published formulae) | [olivine_jf10.md](olivine_jf10.md), [dislocation_backstress.md](dislocation_backstress.md) | 23, 21 | `test_vbr_reference.py` (6) | none |
| `vbr_bridge.premelt_viscosity_factor`, `premelt_viscosity`; `scaling.arrhenius_shift`, `grainsize_shift`, `water_shift` | state variables (T, melt, grain size, water) | parameter law (scales $\mathbf H$) | [premelt_yamauchi_takei.md](premelt_yamauchi_takei.md), [olivine_jf10.md](olivine_jf10.md) | 18, 06, 11 | ML `test_premelt_viscosity_factor`; `test_premelt_water.py`, `test_convergence_symmetry.py` (`grainsize_shift`: none) | `SI_sensitivity.tex` |

## Isotropic and bulk channel

| Model | Family | GSM status | Page | Demo | Tests | Paper 1 SI section |
|---|---|---|---|---|---|---|
| `bulk_maxwell(K, zeta)`, `bulk_sls(K_U, K_R, tau)`, `IsotropicGSM(shear, bulk)`, `rheology_library.channel_dissipation_rate` | bulk and two-channel isotropic | finite (bulk Maxwell is a bulk fluid) | [bulk_isotropic.md](bulk_isotropic.md) | 19 | ML `test_bulk_maxwell_*`, `test_isotropic_eq20_*` | `SI_models_nonlinear.tex` "Bulk Maxwell and bulk standard linear solid"; Paper 2: [`../theory_bulk.md`](../theory_bulk.md) |
| `MesoscopicFlowModel` | poroelastic slab (wave-induced flow) | ∞-chain (exact Prony series, 200 modes) | [`../theory_bulk.md`](../theory_bulk.md) | – | `test_mesoscopic_flow.py` | Paper 2 |
| `SquirtFlowModel` (v1, deprecated) | Biot–Coussy single mode | finite (N = 1); time scale 2.5–3× too long | [`../theory_bulk.md`](../theory_bulk.md) | – | `test_squirt.py` | Paper 2 |
| `squirt.penny_gsm`, `distributed_penny_gsm`, `maxwell_melt_debye`; `texture.melt_squirt_gsm` | squirt flow, melt squirt | ∞-chain (Bessel-mode Prony series) | [`../theory_bulk.md`](../theory_bulk.md) | – | `test_squirt_coupled.py`, `test_texture.py` | Paper 2 |
| `squirt.squirt_moduli`, `crack_fluid_modulus`; `poro.layered_wiff_modulus`, `layered_wiff_fd`, `johnson_patchy_modulus` | squirt (Gurevich 2010), layered WIFF, patchy saturation | not a GSM object (exact complex moduli; Prony forms above where they exist) | [`../theory_bulk.md`](../theory_bulk.md) | – | `test_squirt_coupled.py`, `test_poro_bulk.py`, `test_paper2_apps.py` | Paper 2 |
| `bulk_mechanisms.phase_change_bulk`, `thermoelastic_bulk` | melting–freezing and thermoelastic bulk relaxation | finite (N = 1) | [`../theory_bulk.md`](../theory_bulk.md) | – | `test_bulk_mechanisms.py` | Paper 2 |
| `bulk_mechanisms.melt_shear_modulus`, `melt_bulk_modulus` | melt inclusion moduli | not a GSM object (complex moduli, Maxwell and Debye forms) | [`../theory_bulk.md`](../theory_bulk.md) | – | `test_bulk_mechanisms.py` | Paper 2 |
| `poro.gassmann`, `biot_modulus`, `brown_korringa`, `wood`, `gassmann_wood`, `gassmann_hill`, `biot_frequency`; `cracks.dilute_dry`, `sc_dry`, `dem_dry`; `texture.skeleton_moduli`, `contiguity`, `pockets`, `melt_limits`; `fabric.*` | elastic closures, crack and melt geometry, anisotropy | not a GSM object | [`../theory_bulk.md`](../theory_bulk.md), [`../mechanisms_catalog.md`](../mechanisms_catalog.md) | – | `test_poro_bulk.py`, `test_cracks_observation.py`, `test_texture.py`, `test_fabric.py` | Paper 2 |

## Composition of models

| Model | Family | GSM status | Page | Demo | Tests | Paper 1 SI section |
|---|---|---|---|---|---|---|
| `series_mechanisms`, `parallel_mechanisms`, `CoactiveGSM`, `loss_decomposition` | co-active mechanisms | finite or ∞-chain (union of the channel spectra; loss moduli add) | [API: `gsmq.mixing`](../api.md#gsmqmixing) | 07 | `test_mixing.py` | none |
| `voigt`, `reuss`, `hashin_shtrikman`, `melt_contiguity`, `melt_skeleton_factor`, `crack_density_modulus`, `Qinv_of` | multiphase homogenisation (correspondence principle) | not a GSM object (bounds on complex moduli) | [API: `gsmq.mixing`](../api.md#gsmqmixing) | 07 | `test_mixing.py` | none |

## Nonlinear models and their tangents

| Model | Family | GSM status | Page | Demo | Tests | Paper 1 SI section |
|---|---|---|---|---|---|---|
| `powerlaw_tangent_maxwell`, `composite_tangent_maxwell`, `rheology_library.powerlaw_dissipation_potential` | power-law (Glen, dislocation) and composite creep | nonlinear; tangent finite (Maxwell) | [powerlaw_tangent.md](powerlaw_tangent.md) | 20 | ML `test_powerlaw_*` | `SI_models_nonlinear.tex` "Power-law and composite creep: the tangent Maxwell body" |
| `DislocationCreep` (`.tangent_gsm`, `.tangent_sls`, `.forced_oscillation_full`), `DISLOCATION_OLIVINE`, `dislocation.breithaupt_stress_dip_model` | dislocation back stress (Breithaupt 2023; Hein 2025) | nonlinear (large grain: associative; full: non-associative); tangent finite (Burgers) | [dislocation_backstress.md](dislocation_backstress.md) | 21, 04, 05 | `test_dislocation.py` (7); ML `test_dislocation_tangent_kelvin_element_is_hein_sls`; `test_bipotential_engine.py` | `SI_models_nonlinear.tex` "Dislocation back stress (Breithaupt and Hein) and its exact tangent"; `SI_derivations.tex` "The exact tangent of the dislocation model" |
| `composite.CompositeCreepGSM` (`.tangent_full`, `.tangent_gsm`, `.hybrid_gsm`, `.loss_partition`, `.dissipation_terms`) | composite olivine creep (HK03 diffusion + Breithaupt/Hein glide + Hansen disGBS) with dislocation-density and wattmeter grain-size evolution; hybrid with the JF10 band | nonlinear, partly non-associative (storage, AF, wattmeter); GSM part of the tangent finite (Burgers), grain-size mode a passive weakening element | [composite_creep.md](composite_creep.md) | 25 | `test_composite.py` (12) | `SI_models_nonlinear.tex` "Composite creep with grain-size evolution" |
| `SCAMModel`, `SCAM_WESTERLY`, `SCAM_DARLEY_DALE`, `run_scam_bipotential`, `bipotential.scam_dual_potential` | brittle damage (Petit et al. 2024) | nonlinear (associative damage GSM) | [scam.md](scam.md) | 22, 04, 05 | `test_scam.py` (3); `test_bipotential_engine.py`, `test_bipotential_convexity.py` | `SI_models_nonlinear.tex` "SCAM brittle damage"; `SI_bipotential.tex` "Damage (SCAM) is associative" |
| `bipotential.dp_bipotential`, `check_bipotential` | non-associated Drucker–Prager | nonlinear (certified bipotential) | [bipotentials.md](bipotentials.md) | 24, 05 | `test_bipotential_convexity.py` (7) | `SI_models_nonlinear.tex` "Bipotentials: Drucker–Prager and Armstrong–Frederick"; `SI_bipotential.tex` "The Drucker–Prager bipotential and its certification" |
| `ArmstrongFrederick`, `NonAssociativeGSM`, `bipotential.af_bipotential`, `run_dislocation_bipotential` | kinematic hardening, second-law engine | nonlinear (non-associative; $\dot W_d\ge0$ enforced, bipotential not certified) | [bipotentials.md](bipotentials.md) | 24, 05 | `test_bipotential_engine.py` (5) | `SI_models_nonlinear.tex` "Bipotentials: Drucker–Prager and Armstrong–Frederick"; `SI_bipotential.tex` "Armstrong–Frederick hardening and its return map" |
| `bipotential.coulomb_bipotential`, `scam_bipotential` | Coulomb friction; SCAM check form | nonlinear (bipotential forms) | [bipotentials.md](bipotentials.md) | – | `test_bipotential_engine.py`, `test_bipotential_convexity.py` | `SI_bipotential.tex` "Definition and the extremal pairs" |
| `DruckerPrager` (`.step`, `.tangent`, `.drained_triaxial`) | non-associated Drucker–Prager integrator: exact closed-form step incl. apex, consistent tangent | nonlinear (non-associative, bipotential) | [druckerprager.md](druckerprager.md) | 40 | `test_druckerprager.py` (20) | `SI2_main.tex` Section 7 "Drucker–Prager: the exact step" |
| `bipotential_solver.solve_step`, `BipotentialLaw` | general frozen-force solver for one step of any bipotential law (exact inner solve, verified result) | numerical method | [druckerprager.md](druckerprager.md) | 40 | `test_bipotential_solver.py` (25) | `SI2_main.tex` Section 7 "The general solver" |

## Data-driven

| Model | Family | GSM status | Page | Demo | Tests | Paper 1 SI section |
|---|---|---|---|---|---|---|
| `fit_admissible_spectrum`, `ICNNSpectrum`, `fit_arrhenius_spectrum` | learned spectra | finite (N = `n_modes`, always a solid) | [learned_potentials.md](learned_potentials.md) | 08, 09, 10, 13, 14 | `test_learned.py` (5) | `SI_inversion.tex` "Identifiability (main-text Fig. 3)" |

## Not models
Read-out and inversion tools act on any of the objects above and are documented in the API: `gsmq.readouts` (complex viscosity, stored energy, dissipation rate, hysteresis loop, $k_2$ Love number, time-domain ODE and Boltzmann routes; `test_readouts.py`), `gsmq.models.creep_function` and `relaxation_function`, `gsmq.observation` ($V$, $Q$ from $K$ and $G$), `gsmq.thermometry` (temperature inversion; `test_thermometry.py`) and `gsmq.Q_spectrum`.

## Figures
All figures on the model pages are written by the demos: demos 15–24 save to both `demos/figs/` and `docs/figs/models/` through `demos/_plotstyle.py`; `python docs/make_model_figs.py` reruns them and copies the four figures reused from demos 02, 06, 08 and 09.
