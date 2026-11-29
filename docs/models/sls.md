# Standard linear solid (Zener)

[Catalogue](index.md) · class `gsmq.StandardLinearSolid(k1, k2, eta)` · demo [`15_classical_models.py`](../../demos/15_classical_models.py) · API [`gsmq.models`](../api.md#gsmqmodels) · SI: `SI_models.tex`, "Standard linear solid (Zener)"

## Theory
$$\Psi=\tfrac12k_1(\varepsilon-\alpha)^2+\tfrac12k_2\alpha^2,\quad \Phi=\tfrac12\eta\dot\alpha^2\;\Rightarrow\;\mathbf K=k_1+k_2,\ \mathbf H=\eta,\ \mathbf B=-k_1,\ C_u=k_1.$$
One mode: $\tau=\eta/(k_1+k_2)$, $\Delta=k_1^2/(k_1+k_2)$, $C_r=k_1k_2/(k_1+k_2)$. Kelvin (compliance) form (Nowick & Berry 1972):
$$J^*=\frac1{k_1}+\frac1{k_2+i\omega\eta},\quad J(t)=\frac1{k_1}+\frac1{k_2}\left(1-e^{-tk_2/\eta}\right),\quad G(t)=C_r+\Delta e^{-t/\tau}.$$
Retardation/relaxation time ratio $\tau_{ret}/\tau=C_u/C_r$. True loss-tangent peak $\Delta/(2\sqrt{C_r(C_r+\Delta)})$ (not the value $\Delta/(2C_r+\Delta)$ at $\omega\tau=1$).

## GSM status
Exact finite GSM (N = 1, a solid). Not drawn in T25; it is the Burgers body without the Maxwell dashpot. `BackstressModel` (Hein 2025; see [dislocation_backstress.md](dislocation_backstress.md)) and `bulk_sls` (see [bulk_isotropic.md](bulk_isotropic.md)) are SLSs.

## Worked example
```python
sls = gsmq.StandardLinearSolid(k1=60e9, k2=30e9, eta=1e16)
sls.Qinv_peak_analytical(), sls.Qinv_at_omega_tau_unity()   # 0.5774, 0.5000
```
Result (demo 15): deviation 3e-16 ($J^*$), 2e-16 ($G(t)$).

![SLS response functions](../figs/models/sls.png)

Figure (demo 15), four response functions of the SLS with $k_1=G_U$ = 60 GPa, $k_2$ = 30 GPa, $\eta$ = $10^{16}$ Pa s ($\tau$ = 1.11e5 s, $C_r$ = 20 GPa, so $G(t)/G_U\to1/3$). (a) Creep compliance $J(t)G_U$ (dimensionless, log) after a unit stress step, against time $t$ (s, log). (b) Relaxation modulus $G(t)/G_U$ (linear) after a unit strain step. (c) Attenuation $Q^{-1}=M''/M'$ (log) against frequency $f$ (Hz, log). (d) Storage modulus $M'(f)/G_U$ (linear). Solid line: the GSM solution (normal modes of $\mathbf K\mathbf v=\lambda\mathbf H\mathbf v$; creep through the Gibbs dual). Open circles: the published closed form, every eighth point. The closed forms are the Kelvin-form $J(t)$, $J^*$ and $G(t)=C_r+\Delta e^{-t/\tau}$ above.

## Checks
| Test | Checks | Outcome |
|---|---|---|
| `test_sls_readouts_and_sum_rule` | $J^*$, $J(t)$, $G(t)$ ≤ 1e-12; sum rule; $\tau_{ret}/\tau=C_u/C_r$ | pass |
| `tests/test_creep_and_retardation.py::test_sls_creep_matches_analytic_with_retardation_time` (existing) | creep | pass |
