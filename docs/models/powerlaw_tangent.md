# Power-law creep: tangent linearisation

[Catalogue](index.md) · `gsmq.powerlaw_tangent_maxwell(G, A, n, sigma0)`, `gsmq.composite_tangent_maxwell(G, eta_diff, A, n, sigma0)`, `rheology_library.powerlaw_dissipation_potential` · demo [`20_powerlaw_tangent.py`](../../demos/20_powerlaw_tangent.py) · API [`gsmq.rheology_library`](../api.md#gsmqrheology_library) · SI: `SI_models_nonlinear.tex`, "Power-law and composite creep: the tangent Maxwell body"

## Theory
Power-law (Glen or dislocation) creep, $\dot\varepsilon=A\sigma^n$, is a GSM with a non-quadratic dissipation potential:
$$\Psi=\tfrac12G(\varepsilon-\alpha)^2,\qquad \mathcal D(\dot\alpha)=\frac{n}{n+1}A^{-1/n}|\dot\alpha|^{1+1/n},\qquad \sigma=\partial\mathcal D/\partial\dot\alpha=(\dot\alpha/A)^{1/n}.$$
Linearising about a bias stress $\sigma_0$ (steady rate $\dot\varepsilon_0=A\sigma_0^n$) gives a Maxwell GSM whose $\mathbf H$ is the Hessian of $\mathcal D$:
$$\mathbf H_{tan}=\frac{\partial^2\mathcal D}{\partial\dot\alpha^2}\Big|_{\dot\varepsilon_0}=\frac{\sigma_0}{n\dot\varepsilon_0}=\frac{\eta_{sec}}{n},\qquad \eta_{sec}=\sigma_0/\dot\varepsilon_0 .$$
The tangent Maxwell time is $n$ times shorter than the secant one. For composite creep $\dot\varepsilon=\sigma/\eta_{diff}+A\sigma^n$, $1/\eta_{tan}=1/\eta_{diff}+nA\sigma_0^{n-1}$. The fully nonlinear dislocation model with back stress is on [dislocation_backstress.md](dislocation_backstress.md).

## GSM status
The nonlinear model is a GSM with non-quadratic $\mathcal D$. Its tangent is an exact finite GSM (Maxwell).

## Worked example
```python
tan = gsmq.powerlaw_tangent_maxwell(G=3.3e9, A=2.4e-24, n=3, sigma0=1e5)   # ice, Glen law near 0 C (illustrative)
tan.eta, tan.eta_sec                                                          # 1.39e13, 4.17e13 Pa s
```
Result (demo 20): the small-amplitude response of the integrated nonlinear body equals the tangent Maxwell modulus to 4e-8, over 4 decades of $\omega\eta_{tan}/G$. The secant Maxwell is off by up to 67%.

![Power-law tangent](../figs/models/powerlaw_tangent.png)

Figure (demo 20), Glen-type creep of ice ($G$ = 3.3 GPa, $n$ = 3, $A$ = 2.4e-24 Pa⁻³ s⁻¹; illustrative) about a bias stress $\sigma_0$ = 100 kPa ($\dot\varepsilon_0$ = 2.4e-9 s⁻¹). Horizontal axis of (a) and (b): dimensionless frequency $\omega\eta_{tan}/G$ (log). (a) $Q^{-1}$ (log); (b) storage modulus $M'/G$ (linear). Blue solid: tangent Maxwell GSM ($\eta_{tan}=\eta_{sec}/n$ = 1.39e13 Pa s); orange dashed: secant Maxwell ($\eta_{sec}=\sigma_0/\dot\varepsilon_0$ = 4.17e13 Pa s); open black circles: the nonlinear body integrated in time under a small harmonic strain (amplitude 1e-9) on top of the steady creep. (c) Viscosity (Pa s, log) against the rate normalised by the bias rate, $\dot\alpha/\dot\varepsilon_0$ (log): blue, the Hessian $\partial^2\mathcal D/\partial\dot\alpha^2$ (the tangent $\mathbf H$); orange dashed, the secant ratio $\sigma/\dot\alpha$. The dotted line marks the bias state, where the two differ by the factor $n$ = 3.

## Checks
| Test | Checks | Outcome |
|---|---|---|
| `test_powerlaw_dissipation_hessian_is_tangent_viscosity` | $\partial\mathcal D/\partial\dot\alpha=\sigma_0$; Hessian = $\eta_{tan}$ = $\eta_{sec}/n$ (analytic and finite difference); composite | pass |
| `test_powerlaw_small_amplitude_response_is_tangent_maxwell` | integrated nonlinear ODE vs tangent $M^*$ ≤ 1e-4 | pass |
