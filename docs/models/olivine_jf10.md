# Broadband olivine: extended Burgers (Jackson & Faul 2010) and the VBRc compliance methods

[Catalogue](index.md) · class `gsmq.OlivineJF10(T, P, d, fit="bg_only"|"bg_peak", ntau)`; `vbr_bridge.extended_burgers_*`, `lau_faul_model`, `complex_viscosity`, `andrade_Jstar`/`andrade_retardation`; `vbr_reference.eburgers_vbrc`, `andrade_analytical_vbrc` · demos [`23_vbrc_olivine.py`](../../demos/23_vbrc_olivine.py), [`02_olivine_mush.py`](../../demos/02_olivine_mush.py), [`03_vbr_bridge.py`](../../demos/03_vbr_bridge.py) · API [`gsmq.materials`](../api.md#gsmqmaterials), [`gsmq.vbr_bridge`](../api.md#gsmqvbr_bridge), [`gsmq.vbr_reference`](../api.md#gsmqvbr_reference) · SI: `SI_models_band.tex`, "Extended Burgers (Jackson and Faul)"; `SI_derivations.tex`, "Generalized Burgers chain and the secular equation"; `SI_sensitivity.tex`

## Theory
Jackson & Faul (2010, *PEPI* 183, 151), the VBRc method `eburgers_psp`:
$$J^*(\omega)=J_U\Big[1+\Delta_B\!\int_{\tau_L}^{\tau_H}\!\frac{X_B(\tau)\,d\tau}{1+i\omega\tau}+\Delta_P\!\int\!\frac{X_P(\tau)\,d\tau}{1+i\omega\tau}\Big]+\frac{1}{i\omega\,\tau_MG_U},$$
$X_B=\alpha\tau^{\alpha-1}/(\tau_H^\alpha-\tau_L^\alpha)$ (absorption band), $X_P$ log-normal (optional high-T peak, `bg_peak`). $G_U(T,P)$ is anharmonic (Isaak 1992, Cammarano 2003). All times scale as $(d/d_R)^m\exp[(E/R)(1/T-1/T_R)]\exp[(V^*/R)(P/T-P_R/T_R)]$, with separate grain exponents for the band ($m_a$) and the Maxwell time ($m_v$). The quadrature is VBRc's trapezoid in $\tau$.
GSM: a generalized Burgers chain (`from_retardation`), $\Psi=\tfrac12G_U(\varepsilon-\sum b_n)^2+\tfrac12\sum k_nb_n^2$, $\Phi=\tfrac12\sum\eta_n\dot b_n^2+\tfrac12\eta\dot b_\eta^2$. Its relaxation spectrum comes from the secular equation $J(-\lambda)=0$.
The VBRc Andrade (`andrade_analytical`, pseudo-period form $J_1=J_U[1+\mathrm{Beta}\,\Gamma(1+\alpha)\cos(\alpha\pi/2)\omega^{-\alpha}]$, etc.) is the [Andrade chain](andrade.md) with $\beta=\mathrm{Beta}/G_U$. Lau & Faul (2019) use the same extended Burgers compliance read out as the complex viscosity $\eta^*=1/(i\omega J^*)$ (`lau_faul_model`, `complex_viscosity`).

### Which object is the extended Burgers model
This page is also the extended Burgers page; there is no separate `extended_burgers_jf10.md`. The plain extended Burgers model (background band plus Maxwell dashpot, no peak) is `OlivineJF10(fit="bg_only")`, or `vbr_bridge.extended_burgers_retardation`/`extended_burgers_Jstar` with $\Delta_P=0$ for user-chosen band parameters. `fit="bg_peak"` adds the log-normal peak. The v1 class `gsmq.ExtendedBurgersModel` is a different object: two power-law bands on the modulus (relaxation) side, normalised to $C_u-C_r$. It is not the Jackson & Faul compliance (its bands are power laws in the relaxation spectrum, not in the retardation spectrum, and there is no separate Maxwell dashpot), and it is kept only for regression of v1 tables. `OlivineJF10` is the canonical implementation.

## GSM status
Exact infinite chain, bounded band. With the finite `ntau` it matches VBRc to rounding. The v1 `OlivineModel` (truncated modulus-side band) is kept only for the Andrade-prefactor illustration.

## Worked example
```python
ol = gsmq.OlivineJF10(T=1573., P=3e9, d=3e-3)
ol.Qinv(2*np.pi*np.array([0.01, 1.0])), ol.eta_ss
gsmq.creep_function(ol, t), gsmq.relaxation_function(ol, t)      # same potentials, time domain
```
Result (demo 23): `OlivineJF10(ntau=500)` vs the VBRc `eburgers_psp` transcription gives max $Q^{-1}$ deviation 1e-12 at 1473, 1573 and 1673 K. VBRc `andrade_analytical` vs the GSM chain: 1.3e-10.

![VBRc methods and olivine](../figs/models/vbrc_olivine.png)

Figure (demo 23), all panels $Q^{-1}$ (log). (a) `OlivineJF10` (`bg_only`, 1 mm, 0.2 GPa, `ntau` = 500) against frequency (Hz) at 1473, 1573 and 1673 K (colours, legend); open circles of the same colour, the VBRc `eburgers_psp` transcription (`vbr_reference.eburgers_vbrc`). (b) `MushJF10` (1573 K, 3 GPa, 3 mm) for $\phi$ = 0, 0.01 and 0.03; see [mush_jf10.md](mush_jf10.md). (c) McCarthy et al. (2011) master curve against the normalised period $p=1/(\omega\tau_M)$ ($G_U$ = 60 GPa, $\tau_M$ = $10^9$ s): blue, closest-admissible GSM; orange dashed, exact-density GSM; open grey circles, the printed narrow-kernel pair; see [mccarthy_master_curve.md](mccarthy_master_curve.md). (d) VBRc Andrade (`andrade_analytical`, $G_U$ = 60 GPa, $\eta$ = $10^{20}$ Pa s, $\alpha$ = 1/3, Beta = 1e-4) against frequency: blue, the `AndradeCreepModel` chain with $\beta$ = Beta$/G_U$; open grey circles, the VBRc transcription.

![Olivine response functions](../figs/models/olivine_readouts.png)

Figure (demo 23), four response functions of `OlivineJF10` (blue; 1573 K, 3 GPa, 3 mm) and `MushJF10` with $\phi$ = 0.02 at the same conditions (orange). $G_U$ is each model's unrelaxed modulus. (a) Creep compliance $J(t)G_U$ (dimensionless, log) after a unit stress step, against time $t$ (s, log). (b) Relaxation modulus $G(t)/G_U$ (linear) after a unit strain step. (c) Attenuation $Q^{-1}=M''/M'$ (log) against frequency $f$ (Hz, log). (d) Storage modulus $M'(f)/G_U$ (linear). Solid lines: the GSM solution (normal modes of $\mathbf K\mathbf v=\lambda\mathbf H\mathbf v$; creep through the Gibbs dual). No published time-domain form exists; the plateau at $G/G_U\approx0.47$ separates the absorption band (short times) from the Maxwell flow (long times).

![Demo 02: olivine vs T](../figs/models/olivine_mush_demo02.png)

Figure (demo 02). $Q^{-1}$ of `OlivineJF10` (`bg_only`, 4.7 GPa, 5 mm grain size) against frequency (Hz), log–log, at 1300, 1500 and 1700 K (colours, legend). The steepening at high frequency for 1300 and 1500 K is the short-period edge of the absorption band ($\tau_L$), shifted by the Arrhenius scaling.

## Checks
| Test (existing) | Checks | Outcome |
|---|---|---|
| `test_olivine_jf10.py` (6 tests) | matches VBRc transcription; exact Gibbs dual; no long-period roll-off; sum rule; grain-size sense; secular = dense GEP | pass |
| `test_vbr_reference.py` (6 tests) | matched quadrature to machine precision; $V_S(T)$; Andrade analytical; back-stress SLS | pass |
| `test_vbr_bridge.py` (4 tests) | Andrade Gibbs-Prony, extended Burgers, Lau–Faul $\eta^*$ | pass |
| `test_model_library.py::test_andrade_*` | Andrade chain (see [andrade.md](andrade.md)) | pass |

Constant provenance: JF10 `bg_peak` uses $\Delta_B=1.13$ (the VBRc value), whereas two secondary tabulations give 1.04 (`gsmq/vbr_reference.py`).
