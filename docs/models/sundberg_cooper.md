# Sundberg–Cooper

[Catalogue](index.md) · class `gsmq.SundbergCooperModel(G, eta, G_SC, eta_SC, alpha, beta, ...)` · demo [`16_andrade_family.py`](../../demos/16_andrade_family.py) · API [`gsmq.rheology_library`](../api.md#gsmqrheology_library) · SI: `SI_models_band.tex`, "Sundberg–Cooper"

## Theory
Sundberg & Cooper (2010, *Phil. Mag.* 90, 2817): a Burgers body, whose Kelvin element is elastically accommodated grain-boundary sliding, in series with an Andrade element (T25 Fig. 2 p. 9; pp. 10, 14):
$$J^*=\frac1G+\frac{1}{G_{SC}+i\omega\eta_{SC}}+\beta\Gamma(1+\alpha)(i\omega)^{-\alpha}+\frac1{i\omega\eta},\qquad
J(t)=\frac1G+\frac{1-e^{-t/\tau_{SC}}}{G_{SC}}+\beta t^\alpha+\frac t\eta .$$
Elements in series add compliances, so their retardation densities add (Gibbs form). The model is one Kelvin mode $(1/G_{SC},\ \eta_{SC}/G_{SC})$ + the Andrade density + the Maxwell dashpot: one `GSMModel.from_retardation` call. Potentials and matrices are those of the [Andrade chain](andrade.md) with one extra Kelvin element.

## GSM status
Exact infinite chain. It inherits the Burgers secondary dissipation peak (T25 p. 15). The comparison with the other T25 models is on [tobie_family.md](tobie_family.md).

## Worked example
```python
a3 = gsmq.AndradeCreepModel.from_tobie(70e9, 1e20, 0.3)
sc = gsmq.SundbergCooperModel(G=70e9, eta=1e20, G_SC=70e9, eta_SC=7e16, alpha=0.3, beta=a3.beta)  # T25 silicates
sc.compliance(w) / sc.compliance_analytical(w)     # 1 +- 3e-10
```
Result (demo 16): 284 internal variables; $J^*$ 2.8e-10, $J(t)$ 9e-10. $J^*_{SC}-J^*_{Andrade}=1/(G_{SC}+i\omega\eta_{SC})$ to 1e-8. As $\beta\to0$ the model tends to the Burgers body.

![Sundberg–Cooper](../figs/models/sundberg_cooper.png)

Figure (demo 16), four response functions with T25 silicate parameters ($G_U$ = 70 GPa, $\eta$ = $10^{20}$ Pa s, $G_{SC}$ = 70 GPa, $\eta_{SC}$ = 7e16 Pa s, $\alpha$ = 0.3, $\beta=1/(G\tau_M^\alpha)$). Colours (legend below): blue, Sundberg–Cooper; orange, its Burgers part (Andrade term removed); green, its Maxwell–Andrade part (Kelvin element removed). (a) Creep compliance $J(t)G_U$ (dimensionless, log) after a unit stress step, against time $t$ (s, log). (b) Relaxation modulus $G(t)/G_U$ (linear) after a unit strain step. (c) Attenuation $Q^{-1}=M''/M'$ (log) against frequency $f$ (Hz, log). (d) Storage modulus $M'(f)/G_U$ (linear). Solid lines: the GSM solution (normal modes of $\mathbf K\mathbf v=\lambda\mathbf H\mathbf v$; creep through the Gibbs dual). Open circles of the same colour: the published closed forms (T25 Fig. 2), every tenth point; the Andrade part has its own page. The Sundberg–Cooper loss in (c) is the Andrade background plus the Burgers peak near $2\times10^{-7}$ Hz (fast relaxation mode, about $5\times10^5$ s).

## Checks
| Test | Checks | Outcome |
|---|---|---|
| `test_sundberg_cooper_closed_form_and_composition` | $J^*$, $J(t)$ ≤ 1e-8; composition = Andrade + KV; sum rule; $Q^{-1}>0$; $\beta\to0$ → Burgers ≤ 1e-6 | pass |
