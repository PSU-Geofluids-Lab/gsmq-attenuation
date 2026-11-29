# Andrade (Maxwell–Andrade creep, Efroimsky form, pseudo-Andrade)

[Catalogue](index.md) · class `gsmq.AndradeCreepModel(G, beta, alpha, eta=inf, tau_min=1e-12, tau_max=1e16, per_decade=10, tails=True)`, constructors `.from_efroimsky(G, eta, alpha, zeta)`, `.from_tobie(G, eta, alpha, beta_norm)`; `andrade_relaxation_function`, `pseudo_andrade_maxwell` · demo [`16_andrade_family.py`](../../demos/16_andrade_family.py) · API [`gsmq.rheology_library`](../api.md#gsmqrheology_library) · SI: `SI_models_band.tex`, "Andrade: the compliance form and its exact chain" (includes pseudo-Andrade) and "Band-limited Andrade in modulus form"; `SI_andrade_prefactor.tex`

## Theory
Published compliance form (T25 Fig. 2 p. 9, text p. 10; Efroimsky 2012):
$$J(t)=\frac1G+\beta t^\alpha+\frac t\eta,\qquad J^*(\omega)=\frac1G+\beta\,\Gamma(1+\alpha)(i\omega)^{-\alpha}+\frac{1}{i\omega\eta}.$$
### Exact retardation density
From $\int_0^\infty\tau^{\alpha-1}/(1+i\omega\tau)\,d\tau=\pi(i\omega)^{-\alpha}/\sin\alpha\pi$, the Andrade element is a Stieltjes function with density per $d\ln\tau$
$$L(\tau)=C\tau^\alpha,\qquad C=\beta\,\Gamma(1+\alpha)\sin(\alpha\pi)/\pi .$$
So Andrade is T25's "infinite number of springs and pistons in series" (p. 10) made exact: a generalized Burgers chain
$\Psi=\tfrac12G(\varepsilon-\sum b_n)^2+\tfrac12\sum k_nb_n^2$, $\Phi=\tfrac12\sum\eta_n\dot b_n^2+\tfrac12\eta\dot b_\eta^2$, with $k_n=1/\delta J_n$, $\eta_n=\tau_n/\delta J_n$, $\delta J_n=C\tau_n^\alpha h$ ($\mathbf K=G\mathbf{11}^T+\mathrm{diag}(k_n)$, $\mathbf H=\mathrm{diag}(\eta_n)$, $\mathbf B=-G\mathbf 1$).
The finite chain samples a uniform $\ln\tau$ grid with full weights $h$ and sums both semi-infinite remainders in closed form (geometric series). The modes below $\tau_{min}$ become one Kelvin mode with matched zeroth and first moments (error $O((\omega\tau_{min})^{2+\alpha})$). The modes above $\tau_{max}$ act as a parallel dashpot $1/\eta_{tail}=\sum\delta J_n/\tau_n$ (error $O((\omega\tau_{max})^{\alpha-2})$).

### Relaxation side
For $\eta=\infty$, $G(t)=G\,E_\alpha(-ct^\alpha)$ with $c=\beta\Gamma(1+\alpha)G$ (Mittag-Leffler). Its exact relaxation spectrum is $K(r)=\frac{c}{\pi}\frac{r^{\alpha-1}\sin\alpha\pi}{r^{2\alpha}+2cr^\alpha\cos\alpha\pi+c^2}$, which is not a power law. The band-limited modulus-side `gsmq.AndradeModel` is therefore a different object.

### Efroimsky / Tobie parametrisation
$J^*=J_U[1+\Gamma(1+\alpha)(i\omega\tau_A)^{-\alpha}-i/(\omega\tau_M)]$ with $\tau_M=\eta/G$ and $\tau_A=\zeta\tau_M$. Hence $\beta=J_U\tau_A^{-\alpha}$ and $\beta G\tau_M^\alpha=\zeta^{-\alpha}$. T25's choice $\beta G\tau_M^\alpha=1$ (Figs. 3–4) is $\zeta=1$. Their range 0.1–10 is $\zeta=2.2\times10^3$ to $4.6\times10^{-4}$ at $\alpha=0.3$. This is the same form as Rudge (2025) eq. 47 (`vbr_bridge.rudge_diffusion_Jstar`).

### Pseudo-Andrade (not a GSM of Andrade)
FE codes use a Maxwell body whose $\eta_{eff}$ reproduces the Andrade dissipation at the tidal frequency (T25 p. 6, Fig. 10). Solving $G^2\omega\eta/(G^2+\omega^2\eta^2)=M''_{A}(\omega_0)$ always works, because any GSM has $M''\le C_u/2$. The result is a different GSM for each $\omega_0$ and has no transient memory. The exact Andrade chain gives that memory as N internal variables (O(N) per time step).

## GSM status
Exact infinite chain. The finite object reproduces the closed form to < 1e-8 in $[10^{3}/\tau_{max},10^{-3}/\tau_{min}]$. For large $\alpha$ (≥ 0.5) and very wide windows, `from_retardation`'s 1e-12 mode-drop threshold limits this to ~1e-8.

## Worked example
```python
a = gsmq.AndradeCreepModel.from_tobie(G=70e9, eta=1e20, alpha=0.3)       # T25 silicates, zeta = 1
a.compliance(w) / a.compliance_analytical(w)       # 1 +- 3e-10 over 1e-13..10 Hz (283 internal variables)
a.creep_function(t), a.relaxation_function(t)
pm = gsmq.pseudo_andrade_maxwell(a, omega0=2*np.pi/(12.42*3600))          # eta_eff = 4.96e16 Pa s at M2
```
Results (demo 16): $J^*$ 4e-11 ($\alpha$ = 0.2) and 3e-10 ($\alpha$ = 0.3); $J(t)$ ≤ 9e-10; pure-Andrade $G(t)$ vs Mittag-Leffler 4e-8 over $t\le10^{13}$ s. Pseudo-Andrade matches Im $G$ at M2 exactly but gives 0.20× the Andrade Im $G$ at 10×M2.

![Andrade response functions](../figs/models/andrade.png)

Figure (demo 16), four response functions of the same potentials, T25 silicate parameters ($G_U=G$ = 70 GPa, $\eta$ = $10^{20}$ Pa s, $\beta=1/(G\tau_M^\alpha)$). Colours (legend below the panels): blue, Maxwell–Andrade with $\alpha$ = 0.2; orange, Maxwell–Andrade with $\alpha$ = 0.3; green, pure Andrade with $\alpha$ = 0.3 and no steady flow ($\eta=\infty$). Solid lines: the GSM solution (normal modes of $\mathbf K\mathbf v=\lambda\mathbf H\mathbf v$; creep through the Gibbs dual). Open circles of the same colour: the published closed forms ($J(t)$ and $J^*$ above; for pure Andrade in (b), the Mittag-Leffler relaxation modulus), every tenth point. (a) Creep compliance $J(t)G_U$ (dimensionless, log) after a unit stress step, against time $t$ (s, log). (b) Relaxation modulus $G(t)/G_U$ (linear) after a unit strain step. (c) Attenuation $Q^{-1}=M''/M'$ against frequency $f$ (Hz). (d) Storage modulus $M'(f)/G_U$ (linear). The $\alpha$ = 0.2 curve is hidden under the $\alpha$ = 0.3 curve at long times in (a) and low frequencies in (c).

![Andrade spectra and truncation](../figs/models/andrade_spectra.png)

Figure (demo 16), spectra and truncation. (a) Pure Andrade ($\alpha$ = 0.3, $\eta=\infty$): blue, retardation density $G_U\,\delta J/d\ln\tau$ of the chain (the power law $C\tau^\alpha$ times $G_U$); orange, relaxation density $\Delta/(G_U\,d\ln\tau)$ from the normal modes; open orange circles, the exact Mittag-Leffler relaxation spectrum $K(r)$ plotted at $\tau=1/r$. Both axes log; $\tau$ in s. The orange drop at $\tau\to10^{16}$ s is the upper edge of the finite window. (b) Maximum relative error of $J^*$ over $10^{-13}$–10 Hz against the number of modes per decade (window $10^{-12}$–$10^{16}$ s, $\alpha$ = 0.3, $\eta$ = $10^{20}$ Pa s). (c) The same error against the upper window edge $\tau_{max}$ (s) at 10 modes per decade: blue circles, with the closed-form tail sums (default); orange squares, plain truncation.

![Pseudo-Andrade](../figs/models/pseudo_andrade.png)

Figure (demo 16), pseudo-Andrade. (a) Loss modulus $\mathrm{Im}\,G$ (GPa) against frequency $f$ (Hz), log–log: blue, Maxwell–Andrade ($\alpha$ = 0.3, T25 silicates); orange, the Maxwell body whose viscosity $\eta_{eff}$ = 4.96e16 Pa s matches the Andrade loss at the M2 tide (12.42 h, dotted vertical line). (b) Creep compliance $J(t)G_U$ against time (s) for the same two bodies: the Andrade chain keeps its transient creep; the effective Maxwell body has none and flows about 2000 times faster.

The T25 Fig. 3 comparison of all silicate models is on [tobie_family.md](tobie_family.md).

## Checks
| Test (`tests/test_model_library.py`) | Checks | Outcome |
|---|---|---|
| `test_andrade_chain_reproduces_closed_form[0.2, 0.3, 1/3]` | $J^*$ ($10^{-9}$–$10^3$ rad/s) and $J(t)$ ≤ 1e-8; sum rule; $C_r=0$; $Q^{-1}>0$ | pass |
| `test_andrade_tail_summation_matters` | tails ≤ 1e-8, plain truncation > 1e-5 | pass |
| `test_efroimsky_mapping_and_rudge_identity` | $\beta G\tau_M^\alpha=\zeta^{-\alpha}$; equals Rudge eq. 47 ≤ 1e-8 | pass |
| `test_pure_andrade_relaxation_is_mittag_leffler` | $G(t)$ ≤ 1e-8 | pass |
| `test_andrade_closed_form_is_kk_pair` | numerical KK ≤ 1e-7 | pass |
| `test_pseudo_andrade_matches_one_frequency_only` | match at $\omega_0$, > 30% off at 0.1× and 10×; both branches | pass |
| `test_vbr_bridge.py`, `test_diffusion_creep.py` (existing) | VBRc Andrade, Rudge | pass |
