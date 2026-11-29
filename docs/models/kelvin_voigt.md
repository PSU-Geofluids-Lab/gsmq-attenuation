# Kelvin–Voigt

[Catalogue](index.md) · class `gsmq.KelvinVoigtModel(G, eta, stiffness_ratio=1e12)` · demo [`15_classical_models.py`](../../demos/15_classical_models.py) · API [`gsmq.rheology_library`](../api.md#gsmqrheology_library) · SI: `SI_models.tex`, "Kelvin–Voigt"

## Theory
Spring $G$ in parallel with dashpot $\eta$. Written with the observable alone, $\Psi=\tfrac12G\varepsilon^2$ and $\Phi=\tfrac12\eta\dot\varepsilon^2$: the dissipation acts on the observable rate, so $\alpha\equiv\varepsilon$ and there is no instantaneous elasticity.

Published form (T25 Fig. 2 p. 9, text pp. 9–10):

$$J^*(\omega)=\frac{1}{G+i\omega\eta}=\frac{G-i\omega\eta}{G^2+\omega^2\eta^2},\quad J(t)=\frac1G\left(1-e^{-t/\tau_{KV}}\right),\quad M^*=G+i\omega\eta,\quad Q^{-1}=\omega\tau_{KV}.$$

## GSM status
Finite but degenerate. $C_u=\infty$ and $G(t)$ contains $\eta\,\delta(t)$, so no finite $(\mathbf K,\mathbf H,\mathbf B,C_u)$ represents it. It is the $k_1\to\infty$ limit of the SLS
$\Psi=\tfrac12k_1(\varepsilon-\alpha)^2+\tfrac12G\alpha^2$, $\Phi=\tfrac12\eta\dot\alpha^2$ ($\mathbf K=k_1+G$, $\mathbf H=\eta$, $\mathbf B=-k_1$, $C_u=k_1$), whose compliance is $1/k_1+1/(G+i\omega\eta)$.
`KelvinVoigtModel` builds that SLS with $k_1=10^{12}G$. The relative error of $J^*$ is $\sqrt{1+(\omega\tau_{KV})^2}/10^{12}$; the loss tangent's error is $(\omega\tau_{KV})^2/10^{12}$. $C_r$ is set exactly ($k_1G/(k_1+G)$), because $C_u-\Sigma\Delta$ would cancel 12 digits. As T25 note, KV alone is unusable for tides, but it is the retardation element of every Burgers chain (one mode of `GSMModel.from_retardation`).

## Worked example
```python
kv = gsmq.KelvinVoigtModel(G=30e9, eta=1e16)      # tau_KV = 3.3e5 s
kv.compliance(w) / kv.compliance_analytical(w)    # = 1 to 2e-9 for w tau_KV <= 3e3
kv.creep_function(t)                              # exact Gibbs spectrum (J_U = 1/k1, one Kelvin mode)
```
Result (demo 15): max deviation 2.1e-9 ($J^*$), 3.3e-10 ($J(t)$).

![Kelvin–Voigt response functions](../figs/models/kelvin_voigt.png)

Figure (demo 15), four response functions of Kelvin–Voigt with $G$ = 30 GPa, $\eta$ = $10^{16}$ Pa s ($\tau_{KV}$ = 3.3e5 s), built as the SLS limit $k_1=10^{12}G$. Here $G_U$ is taken as $G$ (the relaxed modulus), because the true $C_u$ is infinite. (a) Creep compliance $J(t)G_U$ (dimensionless, log) after a unit stress step, against time $t$ (s, log). (b) Relaxation modulus $G(t)/G_U$ (linear) after a unit strain step. (c) Attenuation $Q^{-1}=M''/M'$ (log) against frequency $f$ (Hz, log). (d) Storage modulus $M'(f)/G_U$ (linear). Solid line: the GSM solution (normal modes of $\mathbf K\mathbf v=\lambda\mathbf H\mathbf v$; creep through the Gibbs dual). Open circles: the published closed form, every eighth point. In (b) the line is flat at 1: the relaxation response is $G$ plus the $\eta\,\delta(t)$ spike, which lasts $\eta/k_1\approx3\times10^{-7}$ s and is not resolved. In (d) $M'=G$ at all frequencies, and in (c) $Q^{-1}=\omega\tau_{KV}$ grows without bound.

## Checks
| Test | Checks | Outcome |
|---|---|---|
| `test_kelvin_voigt_is_the_sls_limit` | $J^*$ ≤ 1e-8 for $\omega\tau\in[10^{-3},10^3]$; $J(t)$; $Q^{-1}$ ≤ 1e-5; error ∝ 1/stiffness_ratio | pass |
