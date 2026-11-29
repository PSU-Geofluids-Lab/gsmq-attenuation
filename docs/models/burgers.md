# Burgers

[Catalogue](index.md) · class `gsmq.BurgersModel(k_M, k_K, eta_M, eta_K)` · demo [`15_classical_models.py`](../../demos/15_classical_models.py) · API [`gsmq.models`](../api.md#gsmqmodels) · SI: `SI_models.tex`, "Burgers"

## Theory
Maxwell element $(k_M,\eta_M)$ in series with a Kelvin–Voigt element $(k_K,\eta_K)$ (T25: $\mu,\eta,\mu_B,\eta_B$). Internal variables are the two dashpot strains:
$$\Psi=\tfrac12k_M(\varepsilon-e_M-e_K)^2+\tfrac12k_Ke_K^2,\quad \Phi=\tfrac12\eta_M\dot e_M^2+\tfrac12\eta_K\dot e_K^2,$$
$$\mathbf K=\begin{pmatrix}k_M&k_M\\k_M&k_M+k_K\end{pmatrix},\ \mathbf H=\mathrm{diag}(\eta_M,\eta_K),\ \mathbf B=-(k_M,k_M),\ C_u=k_M .$$
Published form (T25 Fig. 2; p. 10): $J^*=1/k_M+(k_K-i\omega\eta_K)/(k_K^2+\omega^2\eta_K^2)-i/(\omega\eta_M)$, $J(t)=1/k_M+(1/k_K)(1-e^{-t/\tau_B})+t/\eta_M$.

### Closed-form GEP
The relaxation rates are the roots of $J(-\lambda)=0$:
$\eta_M\eta_K\lambda^2-(\eta_Mk_K+k_M\eta_K+k_M\eta_M)\lambda+k_Mk_K=0$, with strengths $\Delta_i=-1/(\lambda_iJ'(-\lambda_i))$ and $\Delta_1+\Delta_2=k_M$ ($C_r=0$). `relaxation_spectrum_analytical()` returns them.

## GSM status
Exact finite GSM (N = 2, fluid). T25's *secondary dissipation peak* (p. 15) is the fast normal mode reaching $\omega\tau_{fast}\approx1$: a property of the spectrum, not an artefact of the formula (right panel below, with an illustrative $\eta_K=10^{-3}\eta_M$).

## Worked example
```python
bu = gsmq.BurgersModel(k_M=60e9, k_K=30e9, eta_M=1e18, eta_K=1e16)
tau, D = bu.relaxation_spectrum_analytical()      # 1.106e5, 5.022e7 s ; 40.18, 19.82 GPa (sum 60 GPa)
bu.creep_function(t), bu.relaxation_analytical(t)
```
Result (demo 15): the GEP modes equal the quadratic roots to 1e-10; $J^*$ deviation 1.9e-15; $J(t)$ 1.8e-15.

![Burgers response functions](../figs/models/burgers.png)

Figure (demo 15), four response functions of the Burgers body with $k_M=G_U$ = 60 GPa, $k_K$ = 30 GPa, $\eta_M$ = $10^{18}$ Pa s, $\eta_K$ = $10^{16}$ Pa s. (a) Creep compliance $J(t)G_U$ (dimensionless, log) after a unit stress step, against time $t$ (s, log). (b) Relaxation modulus $G(t)/G_U$ (linear) after a unit strain step. (c) Attenuation $Q^{-1}=M''/M'$ (log) against frequency $f$ (Hz, log). (d) Storage modulus $M'(f)/G_U$ (linear). Solid line: the GSM solution (normal modes of $\mathbf K\mathbf v=\lambda\mathbf H\mathbf v$; creep through the Gibbs dual). Open circles: the published closed form, every eighth point. The closed forms are T25 Fig. 2 ($J(t)$, $J^*$) and the two-exponential $G(t)$ from the quadratic roots.
![Burgers modes and secondary peak](../figs/models/burgers_modes.png)

Figure (demo 15), normal modes and T25's secondary peak. (a) Bars at the time constants $\tau$ (s, log axis): blue, the two relaxation strengths $\Delta_n$ (GPa) of the Burgers body above (40.2 GPa at 1.1e5 s, 19.8 GPa at 5.0e7 s); orange, the single retardation strength $\delta J\,G_U$ (dimensionless, = $k_M/k_K$ = 2) at the Kelvin time $\eta_K/k_K$ = 3.3e5 s (bar shifted right by 12% for visibility). The Maxwell dashpot (steady flow, $\eta_M$) has no bar. (b) Loss modulus $\mathrm{Im}\,G$ (GPa, log) at a 3.55-day period (Europa, as in T25 Fig. 4) against the Maxwell viscosity $\eta_M$ (Pa s, log), for ice ($G$ = 3.3 GPa): blue, Maxwell; orange, Burgers with $k_K$ = 3.3 GPa and $\eta_K=10^{-3}\eta_M$ (an illustrative ratio, not T25's). Each curve peaks where a normal mode has $\omega\tau\approx1$; the Burgers second peak is its fast mode.

## Checks
| Test | Checks | Outcome |
|---|---|---|
| `test_burgers_closed_form_gep_and_readouts` | GEP = quadratic roots/residues ≤ 1e-10; $\Sigma\Delta=k_M$; $J(t)$, $G(t)$, $J^*$ ≤ 1e-9 | pass |
| `test_creep_and_retardation.py::test_burgers_retardation_recovers_maxwell_viscosity_and_kelvin_time` (existing) | Gibbs dual | pass |
