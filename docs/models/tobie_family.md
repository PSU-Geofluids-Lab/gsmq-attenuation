# The Tobie et al. (2025) model family as GSMs

[Catalogue](index.md) · classes `gsmq.MaxwellModel`, `gsmq.KelvinVoigtModel`, `gsmq.BurgersModel`, `gsmq.AndradeCreepModel.from_tobie`, `gsmq.SundbergCooperModel`, `gsmq.ColeModel`, `gsmq.bulk_maxwell`, `gsmq.IsotropicGSM`, `gsmq.pseudo_andrade_maxwell` · demos [`16_andrade_family.py`](../../demos/16_andrade_family.py) (silicates, this page's figure), [`15_classical_models.py`](../../demos/15_classical_models.py), [`17_ice_cole.py`](../../demos/17_ice_cole.py), [`19_bulk_maxwell_sls.py`](../../demos/19_bulk_maxwell_sls.py) · API [`gsmq.rheology_library`](../api.md#gsmqrheology_library), [`gsmq.models`](../api.md#gsmqmodels) · SI: `SI_models.tex` (classical models and the model table), `SI_models_band.tex` (Andrade, Sundberg–Cooper, Cole), `SI_models_nonlinear.tex` (bulk Maxwell)

Tobie et al. (2025, *Space Sci. Rev.* 221:6; "T25") review the rheologies used for tidal dissipation in planetary interiors. Their Fig. 2 (p. 9) draws five models as spring–dashpot networks with $D(t)$ and $\tilde D(\omega)$; the text adds the Cole & Durell ice model (eq. 14, p. 10), a bulk Maxwell rheology (eqs. 15–20, pp. 15–16) and the pseudo-Andrade effective viscosity used in finite-element codes (pp. 6, 37). Their Fig. 3 (p. 11) compares the storage and loss shear moduli of the models against period for ices and silicates. This page collects all of them as Generalized Standard Materials and redraws the silicate half of Fig. 3 from `gsmq` objects.

## Theory: one table of potentials
Each model is a quadratic free energy $\Psi(\varepsilon,\boldsymbol\alpha)$ and dissipation potential $\mathcal D(\dot{\boldsymbol\alpha})$. The relaxation equation is $\mathbf H\dot{\boldsymbol\alpha}+\mathbf K\boldsymbol\alpha=-\mathbf B\varepsilon$, and $\sigma=C_u\varepsilon+\mathbf B^T\boldsymbol\alpha$. T25 write $\mu$ for the shear modulus; here it is $G$.

| Model (T25 source) | $\Psi$ | $\mathcal D$ | $\mathbf K$, $\mathbf H$, $\mathbf B$, $C_u$ | GSM status | Page |
|---|---|---|---|---|---|
| Maxwell (Fig. 2; eq. 18) | $\tfrac12G(\varepsilon-\alpha)^2$ | $\tfrac12\eta\dot\alpha^2$ | $G$, $\eta$, $-G$, $G$ | finite (N = 1, fluid) | [maxwell.md](maxwell.md) |
| Kelvin–Voigt (Fig. 2) | $\tfrac12G\varepsilon^2$ | $\tfrac12\eta\dot\varepsilon^2$ | none ($C_u=\infty$); built as the SLS limit $k_1\to\infty$ | finite, degenerate | [kelvin_voigt.md](kelvin_voigt.md) |
| Burgers (Fig. 2; p. 10) | $\tfrac12G(\varepsilon-e_M-e_K)^2+\tfrac12G_Be_K^2$ | $\tfrac12\eta\dot e_M^2+\tfrac12\eta_B\dot e_K^2$ | $\begin{pmatrix}G&G\\G&G+G_B\end{pmatrix}$, $\mathrm{diag}(\eta,\eta_B)$, $-G(1,1)$, $G$ | finite (N = 2, fluid) | [burgers.md](burgers.md) |
| Andrade (Fig. 2; p. 10) | $\tfrac12G(\varepsilon-\sum b_n)^2+\tfrac12\sum k_nb_n^2$ | $\tfrac12\sum\eta_n\dot b_n^2+\tfrac12\eta\dot b_\eta^2$ | $G\mathbf{11}^T+\mathrm{diag}(k_n,0)$, $\mathrm{diag}(\eta_n,\eta)$, $-G\mathbf 1$, $G$ | exact infinite chain | [andrade.md](andrade.md) |
| Sundberg–Cooper (Fig. 2; pp. 10, 14) | Andrade chain + one Kelvin element $(G_{SC},\eta_{SC})$ | as Andrade | as Andrade, one extra row | exact infinite chain | [sundberg_cooper.md](sundberg_cooper.md) |
| Cole & Durell (eq. 14) | generalized Burgers chain, sech or Fuoss–Kirkwood density | as Andrade | as Andrade | closest-admissible (printed pair is not KK) | [cole.md](cole.md) |
| Bulk Maxwell (eqs. 15–20) | $\tfrac12K(\theta-\alpha)^2$ | $\tfrac12\zeta\dot\alpha^2$ | $K$, $\zeta$, $-K$, $K$ (volumetric channel) | finite, but a bulk fluid | [bulk_isotropic.md](bulk_isotropic.md) |
| Pseudo-Andrade (pp. 6, 37) | Maxwell with $\eta_{eff}(\omega_0)$ | $\tfrac12\eta_{eff}\dot\alpha^2$ | as Maxwell | a different GSM for each $\omega_0$ | [andrade.md](andrade.md#pseudo-andrade-not-a-gsm-of-andrade) |

In the Andrade chain $k_n=1/\delta J_n$, $\eta_n=\tau_n/\delta J_n$ and $\delta J_n=C\tau_n^\alpha h$ with $C=\beta\Gamma(1+\alpha)\sin(\alpha\pi)/\pi$ (the exact retardation density of $\beta\Gamma(1+\alpha)(i\omega)^{-\alpha}$). Elements in series add compliances, so the Sundberg–Cooper compliance is the Andrade compliance plus $1/(G_{SC}+i\omega\eta_{SC})$, which is one `GSMModel.from_retardation` call.

Published compliances (T25 Fig. 2, p. 9; convention $e^{i\omega t}$, $J^*=J_1-iJ_2$):

$$J^*_{Maxwell}=\frac1G-\frac{i}{\omega\eta},\qquad J^*_{Burgers}=J^*_{Maxwell}+\frac{1}{G_B+i\omega\eta_B},\qquad J^*_{Andrade}=J^*_{Maxwell}+\beta\Gamma(1+\alpha)(i\omega)^{-\alpha},\qquad J^*_{SC}=J^*_{Andrade}+\frac{1}{G_{SC}+i\omega\eta_{SC}} .$$

## Parameters (T25 Fig. 3 caption, p. 11)
Silicates: $G$ = 70 GPa, $\eta$ = $10^{20}$ Pa s ($\tau_M=\eta/G$ = 1.43e9 s), Andrade $\alpha$ = 0.2 or 0.3 with $\beta=1/(G\tau_M^\alpha)$ (so $\beta$ = 2.11e-13 and 2.56e-14 in SI units, and $\zeta=\tau_A/\tau_M$ = 1 in the Efroimsky form), $G_B=G_{SC}$ = 70 GPa, $\eta_B=\eta_{SC}$ = 7e16 Pa s. Ices: $G$ = 3.3 GPa, $\eta$ = $10^{14}$ Pa s; Cole $\alpha_g$ = 0.53, $\tau_d$ = 3300 s, $\delta D$ = 1.4e-9 Pa⁻¹. Two oddities are not copied: the ice Burgers viscosity is printed as "60 GPa s", and the Cole width is called $\alpha_d$ in the text but $\alpha_g$ in eq. 14. The observational points are Earth tidal $Q$ from the same caption: 295 ± 65 at 12.42 h (Ray et al. 2001), 115 ± 30 at 13.66 d (Ding et al. 2021) and 85 ± 25 at 27.5 d (Zou et al. 2024); they are plotted as $\mathrm{Im}\,G\approx G/Q$ with $G$ = 70 GPa.

## Worked example
```python
import numpy as np, gsmq
from gsmq import rheology_library as rl
G, ETA = 70e9, 1e20
a3 = rl.AndradeCreepModel.from_tobie(G, ETA, 0.3)                 # beta = 1/(G tau_M^0.3)
zoo = {"Maxwell": gsmq.MaxwellModel(G, ETA),
       "Burgers": gsmq.BurgersModel(G, G, ETA, 7e16),
       "Andrade 0.2": rl.AndradeCreepModel.from_tobie(G, ETA, 0.2),
       "Andrade 0.3": a3,
       "Sundberg-Cooper": rl.SundbergCooperModel(G, ETA, G, 7e16, 0.3, a3.beta)}
P = np.array([12.42/24, 13.66, 27.5]) * 86400.0                   # Earth tidal periods (s)
{k: m.complex_modulus(2*np.pi/P).imag/1e9 for k, m in zoo.items()}  # Im G in GPa
```

Results ($\mathrm{Im}\,G$ in GPa at 12.42 h, 13.66 d and 27.5 d; the Earth values $70/Q$ are 0.237, 0.609 and 0.824):

| Model | 12.42 h | 13.66 d | 27.5 d |
|---|---|---|---|
| Maxwell | 0.0003 | 0.0092 | 0.0185 |
| Burgers | 0.498 | 11.5 | 16.9 |
| Andrade, $\alpha$ = 0.2 | 1.49 | 2.53 | 2.81 |
| Andrade, $\alpha$ = 0.3 | 0.703 | 1.76 | 2.13 |
| Sundberg–Cooper | 1.18 | 11.9 | 16.4 |

The Maxwell body lies a factor of about 700 below the Earth value at 12.42 h with these parameters (T25 p. 12 describe the gap for Earth and Mars as 4 to 5 orders of magnitude; the factor here is for Earth M2 only). Maxwell–Andrade with $\alpha$ = 0.3 lies a factor 2.6–3.0 above the three Earth values. The Burgers body has two relaxation modes of equal strength (35.0 GPa each, times 5.0e5 s and 2.86e9 s), and its $\mathrm{Im}\,G$ peaks near a period of 36 days: the fast normal mode is the secondary dissipation peak that T25 discuss (p. 15). Sundberg–Cooper inherits that peak (35 days) on top of the Andrade background. The GSM chains reproduce the published compliances to 4e-11 (Andrade $\alpha$ = 0.2) and 3e-10 (Andrade $\alpha$ = 0.3, Sundberg–Cooper) over $10^{-13}$–10 Hz (demo 16); the finite Maxwell and Burgers GSMs reproduce theirs to rounding (demo 15).

![T25 Fig. 3, silicates, from gsmq](../figs/models/tobie_zoo.png)

Figure (demo 16). T25 Fig. 3 (silicates) redrawn from `gsmq` objects. Horizontal axis in both panels: forcing period (days), log scale, from 100 s to $10^{11}$ s (about 3000 years). (a) Storage shear modulus $\mathrm{Re}\,G$ (GPa, linear axis). (b) Loss shear modulus $\mathrm{Im}\,G$ (GPa, log axis). Colours, shared by both panels (legend in (a)): blue, Maxwell; orange, Burgers; green, Maxwell–Andrade with $\alpha$ = 0.2; yellow, Maxwell–Andrade with $\alpha$ = 0.3; pink, Sundberg–Cooper ($\alpha$ = 0.3). Parameters as listed above. Grey diamonds with error bars in (b): Earth tidal $Q$ at 12.42 h, 13.66 d and 27.5 d from the T25 Fig. 3 caption, plotted as 70 GPa/$Q$ with the bars spanning $Q\pm\delta Q$. T25's green (laboratory) and grey (tidal) period bands and the Mars and Moon points are not redrawn. The ice half of T25 Fig. 3 is on [cole.md](cole.md) (Cole) and [burgers.md](burgers.md) (the viscosity scan of T25 Fig. 4).

## Checks
| Test (`tests/test_model_library.py`) | Checks | Outcome |
|---|---|---|
| `test_tobie_zoo_silicates_at_earth_tidal_periods` | Maxwell $70/Q$ over $\mathrm{Im}\,G$ at 12.42 h in (600, 800); Andrade $\alpha$ = 0.3 ratio in (2, 4) at all three periods; Burgers modes equal and summing to $G$; Burgers $\mathrm{Im}\,G$ peak at 35–38 d | pass |
| `test_maxwell_all_readouts_match_T25`, `test_burgers_closed_form_gep_and_readouts`, `test_kelvin_voigt_is_the_sls_limit` | Fig. 2 closed forms (see the model pages) | pass |
| `test_andrade_chain_reproduces_closed_form[0.2, 0.3, 1/3]`, `test_efroimsky_mapping_and_rudge_identity`, `test_pseudo_andrade_matches_one_frequency_only` | Andrade and its parametrisations | pass |
| `test_sundberg_cooper_closed_form_and_composition` | Sundberg–Cooper closed form and composition | pass |
| `test_cole_*` (4 tests) | Cole: KK violation of eq. 14, the 23% peak-loss overstatement, admissible readings | pass |
| `test_bulk_maxwell_eq19_and_fluid_limit`, `test_isotropic_eq20_equals_time_averaged_dissipation_potential` | bulk Maxwell eq. 19 and dissipation eq. 20 | pass |
