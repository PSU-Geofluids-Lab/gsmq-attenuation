# Bulk Maxwell vs bulk SLS, and the isotropic GSM

[Catalogue](index.md) · `gsmq.bulk_maxwell(K, zeta)`, `gsmq.bulk_sls(K_U, K_R, tau)`, `gsmq.IsotropicGSM(shear, bulk)`, `rheology_library.channel_dissipation_rate` · demo [`19_bulk_maxwell_sls.py`](../../demos/19_bulk_maxwell_sls.py) · API [`gsmq.rheology_library`](../api.md#gsmqrheology_library) · see also [`../theory_bulk.md`](../theory_bulk.md) (Paper 2) · SI: `SI_models_nonlinear.tex`, "Bulk Maxwell and bulk standard linear solid"

## Theory
T25 eqs. 15–19 (pp. 15–16): a Maxwell rheology in both deviatoric (shear) and volumetric (bulk) deformation, $\tilde\sigma=\tilde\lambda\,\mathrm{tr}\tilde\varepsilon\,\mathbf I+2\tilde\mu\tilde\varepsilon$, $\tilde\lambda=\tilde K-\tfrac23\tilde\mu$,
$$\tilde K(\omega)=\frac{K\omega^2\zeta^2+iK^2\omega\zeta}{K^2+\omega^2\zeta^2}.$$
For an isotropic material shear and bulk deformation decouple: $\Psi=\Psi_G(\mathbf e,\boldsymbol\alpha_G)+\Psi_K(\theta,\boldsymbol\alpha_K)$ and $\Phi=\Phi_G+\Phi_K$. Each mode of deformation is its own GSM with its own Prony series, and `IsotropicGSM` pairs them.
* Bulk Maxwell: $\Psi_K=\tfrac12K(\theta-\alpha)^2$, $\Phi_K=\tfrac12\zeta\dot\alpha^2$ ($\mathbf K=K$, $\mathbf H=\zeta$, $\mathbf B=-K$). It is a *bulk fluid*: $K(\omega\to0)=0$, so a sustained pressure compacts it without limit. That is admissible only above the rheological critical melt fraction.
* Bulk SLS: $K_U$, $K_R>0$, $\tau$, built as `StandardLinearSolid(K_U, K_UK_R/(K_U-K_R), \tau(k_1+k_2))`, so that $\tilde K=K_U-(K_U-K_R)/(1+i\omega\tau)$. This is the admissible solid choice.

Tidal dissipation (T25 eq. 20): $h=\omega\,\mathrm{Im}\tilde\mu\,(\tilde\varepsilon:\tilde\varepsilon^*-\tfrac13|\mathrm{tr}\tilde\varepsilon|^2)+\tfrac\omega2\mathrm{Im}\tilde K|\mathrm{tr}\tilde\varepsilon|^2$. It is exactly the cycle-averaged dissipation rate $\mathcal D=\dot{\boldsymbol\alpha}^T\mathbf H\dot{\boldsymbol\alpha}$ of the shear and bulk parts. Their strain amplitudes are $\sqrt{2\,\mathbf e:\mathbf e^*}$ and $|\mathrm{tr}\,\varepsilon|$, and $(i\omega\mathbf H+\mathbf K)\tilde{\boldsymbol\alpha}=-\mathbf Bx$ gives $\langle\mathcal D\rangle=\tfrac12\omega^2\tilde{\boldsymbol\alpha}^H\mathbf H\tilde{\boldsymbol\alpha}$.

## GSM status
Both are exact finite GSMs. The isotropic object is two decoupled Prony series.

## Worked example
```python
from gsmq import rheology_library as rl
iso = rl.IsotropicGSM(rl.AndradeCreepModel.from_tobie(40e9, 1e18, 0.3), rl.bulk_sls(100e9, 60e9, 1e16/100e9))
iso.dissipation_rate(w, eps), iso.dissipation_from_potentials(w, eps)   # T25 eq. 20 vs <adot H adot>
iso.Qinv(w)["P"], iso.velocities(w, rho=3300.)
```
Result (demo 19): bulk Maxwell = T25 eq. 19 to 7e-16. Eq. 20 equals the potentials' dissipation to 2e-13 for both bulk choices. The bulk Maxwell's $K(t)\to0$; the SLS keeps $K_R=60$ GPa.

![Bulk Maxwell vs SLS](../figs/models/bulk_isotropic.png)

Figure (demo 19). Colours in all panels: blue, bulk Maxwell ($K$ = 100 GPa, $\zeta$ = $10^{16}$ Pa s, relaxation time $\zeta/K$ = $10^5$ s); orange, bulk SLS ($K_U$ = 100 GPa, $K_R$ = 60 GPa, $\tau$ = $10^5$ s). (a) Bulk storage modulus $\mathrm{Re}\,K$ (GPa) against frequency $f$ (Hz); open blue circles, T25 eq. 19 in closed form. (b) Bulk attenuation $Q_K^{-1}$ (log); circles as in (a). (c) Bulk relaxation modulus $K(t)$ (GPa) after a unit step in $\mathrm{tr}\,\varepsilon$, against time (s): the bulk Maxwell relaxes to zero (a bulk fluid), the SLS to $K_R$. (d) Time-averaged dissipation rate $\langle\dot W_d\rangle$ (W m⁻³, log) of the isotropic GSM (shear channel: Maxwell–Andrade, $G$ = 40 GPa, $\eta$ = $10^{18}$ Pa s, $\alpha$ = 0.3) driven by a fixed complex strain tensor of amplitude about $10^{-6}$ ($\mathrm{tr}\,\varepsilon$ = 1.2e-6). Solid lines: T25 eq. 20, total; dashed lines: its bulk term $\tfrac\omega2\mathrm{Im}\tilde K|\mathrm{tr}\,\varepsilon|^2$; open circles: the cycle average of $\dot{\boldsymbol\alpha}^T\mathbf H\dot{\boldsymbol\alpha}$ computed from the potentials of the two channels.

## Checks
| Test | Checks | Outcome |
|---|---|---|
| `test_bulk_maxwell_eq19_and_fluid_limit` | eq. 19 ≤ 1e-12; $C_r=0$, $K'(\omega\to0)\to0$; SLS $K_R$, $\tau$, closed form | pass |
| `test_isotropic_eq20_equals_time_averaged_dissipation_potential` | eq. 20 = potentials ≤ 1e-9 at three frequencies; all $Q^{-1}>0$; $Q_P^{-1}$ | pass |
