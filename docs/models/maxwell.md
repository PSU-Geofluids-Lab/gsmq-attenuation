# Maxwell

[Catalogue](index.md) · class `gsmq.MaxwellModel(k, eta)` · demo [`15_classical_models.py`](../../demos/15_classical_models.py) · API [`gsmq.models`](../api.md#gsmqmodels) · SI: `SI_models.tex`, "Maxwell"

## Theory
A spring $k$ (= $G$, T25's $\mu$) in series with a dashpot $\eta$. One internal variable, the dashpot strain $\alpha$:

$$\Psi(\varepsilon,\alpha)=\tfrac12 k(\varepsilon-\alpha)^2,\qquad \Phi(\dot\alpha)=\tfrac12\eta\,\dot\alpha^2
\;\Rightarrow\; \mathbf K=[k],\ \mathbf H=[\eta],\ \mathbf B=[-k],\ C_u=k .$$

Relaxation equation $\eta\dot\alpha+k\alpha=k\varepsilon$; one normal mode $\tau=\eta/k$, $\Delta=k$, $C_r=0$.

Published forms (Tobie et al. 2025, *Space Sci. Rev.* 221:6, Fig. 2 p. 9; eq. 18 p. 16):

$$J^*(\omega)=\frac1k-\frac{i}{\omega\eta},\quad J(t)=\frac1k+\frac t\eta,\quad G(t)=k\,e^{-tk/\eta},\quad
\tilde\mu(\omega)=\frac{k\omega^2\eta^2+ik^2\omega\eta}{k^2+\omega^2\eta^2},\quad Q^{-1}=\frac{1}{\omega\tau}.$$

## GSM status
Exact finite GSM (N = 1, a fluid: $C_r=0$). The same object with $(k,\eta)\to(K,\zeta)$ is T25's bulk Maxwell (eq. 19; see [bulk_isotropic.md](bulk_isotropic.md)).

## Worked example
```python
import numpy as np, gsmq
m = gsmq.MaxwellModel(k=60e9, eta=1e18)          # tau = 1.67e7 s
w = 2*np.pi*np.logspace(-11, -3, 200); t = np.logspace(3, 11, 200)
Q, Mp = m.Qinv(w), m.M_prime(w)                   # GEP solution
J, G = m.creep_function(t), m.relaxation_function(t)
m.modulus_analytical(w)                            # T25 eq. 18, for comparison
```
Result (demo 15): GSM solution vs T25 closed forms, max relative deviation 8e-16 ($J^*$), 7e-16 ($J(t)$), 9e-16 (eq. 18). Im $\tilde\mu$ at fixed $\omega$ peaks at $\omega\eta/k=1$ with value $k/2$: T25's "optimal viscosity" (their Fig. 4).

![Maxwell response functions](../figs/models/maxwell.png)

Figure (demo 15), four response functions of $\Psi=\tfrac12k(\varepsilon-\alpha)^2$, $\Phi=\tfrac12\eta\dot\alpha^2$ with $k=G_U$ = 60 GPa and $\eta$ = $10^{18}$ Pa s ($\tau$ = 1.67e7 s). (a) Creep compliance $J(t)G_U$ (dimensionless, log) after a unit stress step, against time $t$ (s, log). (b) Relaxation modulus $G(t)/G_U$ (linear) after a unit strain step. (c) Attenuation $Q^{-1}=M''/M'$ (log) against frequency $f$ (Hz, log). (d) Storage modulus $M'(f)/G_U$ (linear). Solid line: the GSM solution (normal modes of $\mathbf K\mathbf v=\lambda\mathbf H\mathbf v$; creep through the Gibbs dual). Open circles: the published closed form, every eighth point. The closed forms are T25 Fig. 2 ($J(t)$, $J^*$) and $G(t)=ke^{-t/\tau}$.

## Checks
| Test (`tests/test_model_library.py`) | Checks | Outcome |
|---|---|---|
| `test_maxwell_all_readouts_match_T25` | $M^*$ (eq. 18), $J^*$, $J(t)$, $G(t)$, $Q^{-1}$ ≤ 1e-12; Im $M$ peak at $\omega\eta/k=1$, value $k/2$ | pass |
| `tests/test_limiting_cases.py`, `test_sum_rule_and_properties.py` (existing) | sum rule, limits | pass |
