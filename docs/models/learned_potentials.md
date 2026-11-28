# Learned potentials (admissible spectra from data; ICNN)

[Catalogue](index.md) · `gsmq.fit_admissible_spectrum(omega, Qinv, tau_min, tau_max, n_modes, C_u, smooth)`, `gsmq.ICNNSpectrum(n_cond, n_modes, n_hidden, tau_min, tau_max, C_u)`, `gsmq.fit_arrhenius_spectrum(T_list, omega, Qinv_list, T_ref, C_u)` · demos [`08_learned_potential.py`](../../demos/08_learned_potential.py), [`09_learned_trained.py`](../../demos/09_learned_trained.py), [`10_real_data_inversion.py`](../../demos/10_real_data_inversion.py), [`13_invert_Q_with_uncertainty.py`](../../demos/13_invert_Q_with_uncertainty.py), [`14_learned_data_examples.py`](../../demos/14_learned_data_examples.py) · API [`gsmq.learned`](../api.md#gsmqlearned) · SI: `SI_inversion.tex`, "Identifiability (main-text Fig. 3)"

## What it is
A learned model in `gsmq` is a quadratic GSM whose relaxation spectrum is produced by a fitted parametrisation instead of a published formula. On a fixed grid of relaxation times $\tau_n$ (log-spaced in $[\tau_{min},\tau_{max}]$) the strengths are

$$\Delta_n=C_u\,\mathrm{sigmoid}(s)\,\mathrm{softmax}(\boldsymbol\theta)_n ,\qquad \Delta_n\ge0,\qquad \sum_n\Delta_n<C_u ,$$

and the object is built with `GSMModel.from_spectrum` in the canonical gauge

$$\Psi(\varepsilon,\boldsymbol\alpha)=\tfrac12C_u\varepsilon^2+\varepsilon\sum_n\sqrt{\Delta_n}\,\alpha_n+\tfrac12\sum_n\alpha_n^2,\qquad
\mathcal D(\dot{\boldsymbol\alpha})=\tfrac12\sum_n\tau_n\dot\alpha_n^2,$$

so that $\mathbf K=\mathbf I$, $\mathbf H=\mathrm{diag}(\tau_n)$, $\mathbf B=(\sqrt{\Delta_n})$ and the relaxation equation $\tau_n\dot\alpha_n+\alpha_n=-\sqrt{\Delta_n}\,\varepsilon$ returns the spectrum exactly ($\lambda_n=1/\tau_n$, weights $\Delta_n$). Because every $\Delta_n\ge0$ and $C_r=C_u-\sum\Delta_n>0$ for any parameter values, $\Psi$ is convex, $\mathcal D$ is convex, and $M''\ge0$, $Q^{-1}\ge0$ at every frequency. Admissibility is therefore built into the output layer, not checked afterwards.

Three entry points use this construction:
* `fit_admissible_spectrum`: the parameters $(\boldsymbol\theta,s)$ are fitted by least squares to a target $\ln Q^{-1}(\omega)$, with a second-difference penalty `smooth` on $\boldsymbol\theta$. The attribute `fit_cost` is the RMS misfit in natural log.
* `ICNNSpectrum`: a one-hidden-layer network maps a condition vector $x$ (for example a scaled temperature) to $(\boldsymbol\theta,s)$: $h=\mathrm{softplus}(W_1x+b_1)$, $\boldsymbol\theta=|W_2|h+b_2$, $s=|w_s|\cdot h+b_s$. The non-negative output weights make the logits convex in $x$ (the input-convex network of Amos, Xu & Kolter 2017). `train` fits the weights to $Q^{-1}(\omega)$ curves at several conditions (L-BFGS-B on the summed squared $\ln Q^{-1}$ misfit plus an L2 penalty).
* `fit_arrhenius_spectrum`: one reference spectrum at $T_{ref}$ plus an activation energy, fitted jointly to $Q^{-1}(\omega)$ at several temperatures, with $\tau_n(T)=\tau_n\exp[(E_a/R)(1/T-1/T_{ref})]$. This is the parametrised, multi-condition inverse problem of the SI.

## What it is not
* It is not a learned nonlinear potential. For every $x$ the potentials are quadratic, so the object is a linear viscoelastic GSM at one state. Learning non-quadratic $\Psi$ or $\mathcal D$ from time-domain records is future work (Paper 1, Conclusions).
* The input convexity of the network is not what makes it admissible. Thermodynamic convexity concerns $\Psi$ and $\mathcal D$ in $(\varepsilon,\boldsymbol\alpha,\dot{\boldsymbol\alpha})$, and that holds because $\Delta_n\ge0$ (the sigmoid and softmax). Convexity of the logits in $x$ has no thermodynamic role, and the spectrum is not convex in $x$ after the softmax. The module docstring of `gsmq.learned` states this distinction.
* It is always a solid. $C_r>0$ by construction and there is no steady-flow dashpot, so a learned model cannot represent Maxwell creep or any spectrum whose weight lies beyond $\tau_{max}$. Weight that the data would put there piles up in the last grid modes (panel (b) of the first figure below).
* It does not identify the spectrum outside the data band. Only $\Delta/C_u$ inside the sensitivity window is constrained; outside it the spectrum is the regulariser's choice (Paper 1, Fig. 3). A near-zero misfit to a laboratory law (demos 08, 10) is a self-consistency check, because the law is itself a Prony sum; it is not the discovery of a potential from raw measurements.
* The temperature dependence learned by `ICNNSpectrum` is an interpolation within the training range; nothing constrains extrapolation. `fit_arrhenius_spectrum` replaces it with one physical constant, $E_a$.
* Demos 09, 10 and 14 use illustrative points inside published $Q$ ranges, not digitised measurements (see [`demos/README.md`](../../demos/README.md)).

## GSM status
Exact finite GSM for every parameter setting ($N$ = `n_modes`, a solid).

## Worked example
```python
import numpy as np, gsmq
f = np.logspace(-3, 1, 60); w = 2*np.pi*f
ol = gsmq.OlivineJF10(T=1400.0, P=3e9, d=5e-3)
m = gsmq.fit_admissible_spectrum(w, ol.Qinv(w), tau_min=1e-3, tau_max=1e3, n_modes=40, C_u=ol.C_u)
m.fit_cost, m.C_relax/1e9, m.Delta_n.sum()/1e9     # 1e-4 (RMS ln misfit), 67.4 GPa, 2.9 GPa
```
Results (demo 08): RMS misfit in $\ln Q^{-1}$ = 0.0001, median relative error below 0.01%; all $\Delta_n\ge0$, $C_r$ = 67.4 GPa. The recovered $\sum\Delta_n$ = 2.9 GPa is only the in-band part of the olivine relaxation. An untrained `ICNNSpectrum(n_cond=1, n_modes=32, C_u=80 GPa)` gives $C_r$ = 12.4, 10.6 and 9.0 GPa at $x$ = 0, 0.5 and 1, all admissible.

Demo 09: an ICNN (18 modes, 8 hidden units) trained on `OlivineJF10` $Q^{-1}(f)$ at 1200, 1300, 1400 and 1500 K (3 GPa, 5 mm, 16 frequencies from $10^{-2.5}$ to $10^{0.5}$ Hz) predicts the held-out 1350 K curve with an RMS $\log_{10}Q^{-1}$ error of 0.068 (1.661 before training; mean training error 0.046). A spectrum fitted to four illustrative points in the PI-LAB range (0.025–0.067 Hz) reproduces them with a median relative error of 3.8%.

![Demo 08: learned spectrum](../figs/models/learned_demo08.png)

Figure (demo 08). (a) Attenuation $Q^{-1}$ (dimensionless) against frequency $f$ (Hz), log–log. Solid black: target, `OlivineJF10` at 1400 K, 3 GPa, 5 mm grain size. Dashed red: the admissible spectrum fitted by `fit_admissible_spectrum` (40 modes, $\tau$ from $10^{-3}$ to $10^3$ s); the two curves coincide. (b) The fitted relaxation strengths $\Delta_n$ (GPa, linear axis) against relaxation time $\tau_n$ (s, log axis); dots are the 40 grid modes. The rise at $\tau\to10^3$ s is weight from outside the grid collected in the last modes.

![Demo 09: trained ICNN and sparse-data fit](../figs/models/learned_demo09.png)

Figure (demo 09). (a) $Q_S^{-1}$ against frequency (Hz), log–log. Colours are temperatures of the training set (legend); solid pale lines are the `OlivineJF10` targets (3 GPa, 5 mm) and dashed lines of the same colour are the trained ICNN. Thick black: the held-out 1350 K target; red dotted: the ICNN prediction at 1350 K. (b) $Q_S^{-1}$ (linear axis) against frequency (Hz, log axis). Black dots: four illustrative points inside the PI-LAB range of Saikia et al. (2021), not their data. Blue line: the admissible spectrum fitted to them (24 modes, $\tau$ from 0.1 to $10^3$ s, `smooth` = 0.03). Outside 0.025–0.067 Hz the curve is set by the regulariser.

## Checks
| Test (`tests/test_learned.py`) | Checks | Outcome |
|---|---|---|
| `test_learned_fit_reproduces_andrade` | fit to the v1 `OlivineModel` $Q^{-1}$: `fit_cost` < 0.02 (natural log; the test comment says log10), median error < 5% | pass |
| `test_learned_fit_admissible` | all $\Delta_n\ge0$, $C_r>0$, $Q^{-1}\ge0$ | pass |
| `test_icnn_training_generalizes_in_T` | training lowers the held-out (1300 K) error; prediction admissible | pass |
| `test_icnn_admissible_for_any_weights_and_conditions` | four seeds × five conditions: $\Delta_n\ge0$, $C_r>0$, $Q^{-1}\ge0$ | pass |
| `test_arrhenius_spectrum_recovers_Ea` | recovers $E_a$ = 303 kJ/mol within 20 kJ/mol from four-temperature synthetic data; RMS < 0.05 | pass |
