# Cole & Durell (ice dislocation model)

[Catalogue](index.md) · class `gsmq.ColeModel(G=3.3e9, eta=1e14, dD=1.4e-9, alpha_g=0.53, tau_d=3300, mode="exact"|"fk"|"calibrated")`; `rheology_library.cole_published_Jstar`, `cole_X`, `fuoss_kirkwood_density` · demo [`17_ice_cole.py`](../../demos/17_ice_cole.py) · API [`gsmq.rheology_library`](../api.md#gsmqrheology_library) · SI: `SI_models_band.tex`, "Cole–Durell model for ice"; `SI_andrade_prefactor.tex` Steps 4–6 (narrow-kernel pairs)

## Theory
Cole & Durell (1995, *Phil. Mag. A* 72, 209), as printed in T25 eq. 14 (p. 10), with $s=\ln(\tau_d\omega)$ and $a=\alpha_g$:
$$\tilde D=\frac1G+\delta D\left[1-\frac2\pi\arctan e^{as}\right]-i\,\delta D\frac{a}{e^{as}+e^{-as}}-\frac{i}{\omega\eta},\qquad \delta D=\Delta\Omega b^2/\sigma_r .$$
T25 Fig. 3 ice: $\alpha_g=0.53$, $\tau_d=3300$ s, $\delta D=1.4\times10^{-9}$ Pa⁻¹, $G=3.3$ GPa, $\eta=10^{14}$ Pa s. T25 write "$\alpha_d$" in the text and "$\alpha_g$" in the equation.

### Diagnosis
With $X(u)=(\alpha_g/\pi)\,\mathrm{sech}(\alpha_gu)$, $u=\ln(\tau/\tau_d)$, $\int X=1$:
* the printed $J_1$ is exactly the *narrow-kernel* integral $\delta D\int_{-\infty}^{-s}X\,du$;
* the printed $J_2=\delta D\,(\alpha_g/2)\,\mathrm{sech}(\alpha_gs)$ is exactly the Debye loss of a *different* density, the Fuoss–Kirkwood (1941) distribution
  $F(u)=\frac{\alpha_g}{\pi}\frac{\cos(\alpha_g\pi/2)\cosh(\alpha_gu)}{\cos^2(\alpha_g\pi/2)+\sinh^2(\alpha_gu)}$.

So eq. 14 is not a Kramers–Kronig pair: its KK residual reaches 0.032 δD. Each admissible reading is a generalized Burgers chain with $J_U=1/G$, $\delta J_n=\delta D\,\rho(u_n)h$ and the Maxwell dashpot (matrices as for [Andrade](andrade.md)):
* `mode="exact"`: $\rho=X$. $J_1$ stays within 0.016 δD of the printed one, but the peak loss at $\omega\tau_d=1$ is 0.216 δD against the printed 0.265 δD. The published formula overstates the peak loss by 22.7% relative to its own spectrum.
* `mode="fk"`: $\rho=F$. $J_2$ equals the printed $J_2$ (to 1e-9 over 8 decades), and $J_1$ differs from the printed one by up to 0.03 δD.
* `mode="calibrated"`: NNLS weights ≥ 0 fitted to the printed $J_1,J_2$ over $\omega\tau_d\in[10^{-6},10^6]$. This is the closest admissible GSM in that norm: max $Q^{-1}$ misfit 7.5%, peak 0.259 δD.

## GSM status
Closest-admissible. Every reading is an exact infinite chain; the printed pair itself admits none.

## Worked example
```python
c = gsmq.ColeModel(mode="exact")             # T25 Fig. 3 ice
c.loss_peak()                                 # (0.265, 0.2160): printed vs GSM, in units of dD
gsmq.ColeModel(mode="fk").loss_peak()         # (0.265, 0.2650)
gsmq.ColeModel(mode="calibrated").calib_misfit   # 0.075
```

![Cole: printed vs admissible](../figs/models/cole.png)

Figure (demo 17), T25 Fig. 3 ice parameters ($G$ = 3.3 GPa, $\eta$ = $10^{14}$ Pa s, $\alpha_g$ = 0.53, $\tau_d$ = 3300 s, $\delta D$ = 1.4e-9 Pa⁻¹). Colours in all panels: thick grey, the printed eq. 14; blue, `mode="exact"` (sech density $X$); orange, `mode="fk"` (Fuoss–Kirkwood density); green, `mode="calibrated"` (NNLS closest fit). (a) Anelastic storage compliance $(J_1-1/G)/\delta D$ (dimensionless, linear) against $\omega\tau_d$ (log); the flow term is left out. (b) Anelastic loss compliance $J_2/\delta D$ without the flow term; the annotation gives the two peak values at $\omega\tau_d$ = 1. (c) $Q^{-1}$ including the Maxwell dashpot $\eta$, against frequency $f$ (Hz); open grey circles, the printed eq. 14. (d) Kramers–Kronig residual $(J_1-J_1^{KK})/\delta D$, where $J_1^{KK}$ is the storage compliance predicted from each curve's own loss by the KK integral (`kk_storage_from_loss`): grey circles, the printed pair; blue and orange squares, the exact and FK chains (zero to 1e-8).

![Cole response functions](../figs/models/cole_readouts.png)

Figure (demo 17), four response functions of the admissible Cole GSMs with the same parameters ($G_U=G$ = 3.3 GPa). Blue, `mode="exact"`; orange, `mode="fk"`. (a) Creep compliance $J(t)G_U$ (dimensionless, log) after a unit stress step, against time $t$ (s, log). (b) Relaxation modulus $G(t)/G_U$ (linear) after a unit strain step. (c) Attenuation $Q^{-1}=M''/M'$ (log) against frequency $f$ (Hz, log). (d) Storage modulus $M'(f)/G_U$ (linear). Solid lines: the GSM solution (normal modes of $\mathbf K\mathbf v=\lambda\mathbf H\mathbf v$; creep through the Gibbs dual). Open blue circles in (c) and (d): the printed eq. 14 including the dashpot, every tenth point; there is no printed time-domain form. In (b) $G(t)/G_U$ starts below 1 at $t$ = 1 s because part of the sech density lies at $\tau<1$ s.

## Checks
| Test | Checks | Outcome |
|---|---|---|
| `test_cole_chains_equal_independent_quadrature[exact, fk]` | chain = scipy quad of the density ≤ 1e-8; sum rule; $Q^{-1}>0$ | pass |
| `test_cole_published_peak_loss_overstated_23_percent` | printed/exact − 1 ∈ [0.22, 0.24]; FK $J_2$ = printed ≤ 1e-8; exact $J_1$ within 0.016 δD | pass |
| `test_cole_published_pair_violates_kk_gsm_does_not` | printed KK residual > 0.02 δD; GSM residual ≤ 1e-8 | pass |
| `test_cole_calibrated_is_admissible_closest_fit` | weights ≥ 0, $Q^{-1}>0$, misfit < 10% | pass |

Note: the sech tails put 30% of the 458 modes at weights below ~1e-10. Their roots lie closer to their poles than a bracket can resolve, and `from_retardation` takes them from first-order perturbation about the pole, so no mode is dropped: the relaxation spectrum reproduces $1/J^*$ of the chain to 3e-14 for $|\ln\omega\tau_d|\le20$ (checked 2026-11-28; `tests/test_solver_range.py`).
