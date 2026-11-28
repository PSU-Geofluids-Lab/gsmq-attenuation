# Non-associative laws as bipotentials: Drucker–Prager, Armstrong–Frederick, Coulomb

[Catalogue](index.md) · `gsmq.bipotential.dp_bipotential(ep, sig, k, af, ag)`, `check_bipotential(b, flux_sampler, force_sampler, n, graph_sampler)`, `coulomb_bipotential`, `af_bipotential`, `scam_bipotential`, `scam_dual_potential`; classes `gsmq.NonAssociativeGSM(flow, dissipation)`, `gsmq.ArmstrongFrederick(E, a, gamma, sigma_y)`; runners `gsmq.run_scam_bipotential`, `gsmq.run_dislocation_bipotential` · demos [`24_bipotentials.py`](../../demos/24_bipotentials.py), [`05_nonassociative.py`](../../demos/05_nonassociative.py) · API [`gsmq.bipotential`](../api.md#gsmqbipotential) · SI: `SI_models_nonlinear.tex`, "Bipotentials: Drucker–Prager and Armstrong–Frederick"; `SI_bipotential.tex`, "Non-associative laws: the bipotential" (all subsections)

## Theory
A step-by-step treatment (definitions, proofs, worked Drucker–Prager and Armstrong–Frederick examples, the solution algorithms with schematics, and a ledger of what is proved) is the standalone document `paper1/si2/SI2_main.pdf` (SI2); numbers and figures come from `repro/paper1/si2_bipotential.py`, checks from `tests/test_si2_bipotential.py`.

A GSM with potentials $\Psi$ and $\mathcal D$ is associative: the flux $\dot{\boldsymbol\alpha}$ and the thermodynamic force $\mathbf A=-\partial\Psi/\partial\boldsymbol\alpha$ satisfy the Fenchel–Young equality $\mathcal D(\dot{\boldsymbol\alpha})+\mathcal D^*(\mathbf A)=\langle\mathbf A,\dot{\boldsymbol\alpha}\rangle$, so the flux is normal to the level sets of $\mathcal D^*$. Laws whose flux is not normal (non-associated plastic flow, dynamic recovery of a back stress, Coulomb friction) need a second construction. The bipotential of de Saxcé & Feng (1991) is a function $b(\dot{\boldsymbol\alpha},\mathbf A)$ that is

1. separately convex: convex in $\dot{\boldsymbol\alpha}$ at fixed $\mathbf A$ and in $\mathbf A$ at fixed $\dot{\boldsymbol\alpha}$;
2. an upper bound on the power: $b(\dot{\boldsymbol\alpha},\mathbf A)\ge\langle\mathbf A,\dot{\boldsymbol\alpha}\rangle$ for all pairs (generalised Fenchel–Young);

and the constitutive law is the set of extremal pairs, $b=\langle\mathbf A,\dot{\boldsymbol\alpha}\rangle$. On the law the dissipation is $\dot W_d=\langle\mathbf A,\dot{\boldsymbol\alpha}\rangle=b$, which is non-negative whenever $b\ge0$ on its domain. A separable bipotential $b=\mathcal D(\dot{\boldsymbol\alpha})+\mathcal D^*(\mathbf A)$ is exactly an associative GSM; non-separability is non-associativity. $\Psi$ is unchanged, so the state laws and the elastic part of the response are those of the GSM.

### Drucker–Prager with non-associated dilatancy
Stress $\sigma=\mathbf s+p\mathbf I$ with deviator $\mathbf s$, mean stress $p$ (positive in tension) and $\tau=\sqrt{\mathbf s:\mathbf s/2}$; plastic strain rate $\dot{\boldsymbol\varepsilon}_p=\mathbf e+\tfrac13\theta\mathbf I$ with $\varepsilon_{eq}=\sqrt{2\,\mathbf e:\mathbf e}$. Elastic domain $\mathcal K=\{\tau\le k-a_fp\}$ (cohesion $k$, friction $a_f$); flow rule with dilatancy $\theta=a_g\varepsilon_{eq}$, $0\le a_g\le a_f$. The implemented bipotential (SI eq. si:eq:dp; cf. Berga & de Saxcé 1994; Hjiaj, Fortin & de Saxcé 2003) is

$$b(\dot{\boldsymbol\varepsilon}_p,\sigma)=I_{\mathcal K}(\sigma)+I_{\{\theta\ge a_g\varepsilon_{eq}\}}(\dot{\boldsymbol\varepsilon}_p)+\frac k{a_f}\theta+(a_f-a_g)\Big(\frac k{a_f}-p\Big)\varepsilon_{eq},$$

with $I_S$ the indicator of the set $S$ (0 inside, $+\infty$ outside). It is separately convex because the coefficient of the norm $\varepsilon_{eq}$ is non-negative on $\mathcal K$ when $a_g\le a_f$; the code refuses $a_g>a_f$ or $a_g<0$. By Cauchy–Schwarz, $b-\sigma:\dot{\boldsymbol\varepsilon}_p\ge(k-a_fp-\tau)\varepsilon_{eq}\ge0$, with equality exactly for flow on the yield surface, $\mathbf e\parallel\mathbf s$ and $\theta=a_g\varepsilon_{eq}$: the non-associated law. For $a_g=a_f$ the last term vanishes and $b$ splits into $I_{\mathcal K}$ and its support function, the associated law. The form written in the first submission, $b=(k-(a_f-a_g)p)\varepsilon_{eq}$ restricted to the cone surface $\theta=a_g\varepsilon_{eq}$, has a non-convex domain and fails the convexity test.

### Armstrong–Frederick kinematic hardening (1-D)
$\Psi=\tfrac12E(\varepsilon-\varepsilon_p)^2+\tfrac12a\chi^2$ with back stress $X=a\chi$, yield function $|\sigma-X|-\sigma_y\le0$ and

$$\dot\varepsilon_p=\dot p\,n,\quad n=\mathrm{sign}(\sigma-X),\qquad \dot\chi=\dot\varepsilon_p-\frac\gamma aX\dot p\quad(\dot X=a\dot\varepsilon_p-\gamma X\dot p),\qquad \dot W_d=\sigma_y\dot p+\frac\gamma aX^2\dot p\ge0 .$$

The recovery term $-\gamma X\dot p$ is not normal to the yield surface, so the law is non-associative, and $|X|$ saturates at $a/\gamma$. `ArmstrongFrederick.step_strain` integrates it by backward Euler: trial stress $\sigma^{tr}=E(\varepsilon_{n+1}-\varepsilon_{p,n})$; if plastic, $X_{n+1}=(X_n+a\Delta p\,n)/(1+\gamma\Delta p)$, $\sigma_{n+1}=X_{n+1}+\sigma_yn$, with $\Delta p$ the root of the consistency condition (bisection). Every dissipation increment $\sigma_y\Delta p+(\gamma/a)X_{n+1}^2\Delta p$ is checked to be non-negative. The function `af_bipotential` equals $\dot W_d$ on the flow rule but does not depend on $\dot\chi$, so it bounds $\sigma\dot\varepsilon_p-X\dot\chi$ only on the flow rule. At fixed $X$ that domain is two rays, $\dot\chi=(1\mp\gamma X/a)\dot\varepsilon_p$ for $\dot\varepsilon_p\gtrless0$, with different slopes whenever $X\ne0$: a kinked, non-convex set (the midpoint of a loading and an unloading flux lies on neither ray). So it is not separately convex and not a certified bipotential. The kink is the non-associativity itself; the separately convex AF bipotential of Bodovillé & de Saxcé (2001) is not implemented. Only $\dot W_d\ge0$ is claimed for AF.

### Coulomb friction, SCAM, dislocation creep
`coulomb_bipotential` returns the frictional part $\mu R_n\|\dot{\mathbf u}_t\|$ of the de Saxcé–Feng contact bipotential (slip rate $\dot{\mathbf u}_t$, normal reaction $R_n$, friction coefficient $\mu$). SCAM damage is associative (see [scam.md](scam.md)); `scam_bipotential` is kept only as a check. The full-polycrystal dislocation model contains an Armstrong–Frederick dynamic-recovery term (see [dislocation_backstress.md](dislocation_backstress.md)); `run_dislocation_bipotential` runs it in forced oscillation and asserts the cycle dissipation ($Q^{-1}$) is non-negative.

### The engine and the certification screen
`NonAssociativeGSM(flow, dissipation)` advances a state with a user flow rule and raises an error if any step has $\dot W_d<-\mathrm{tol}$, so a sign error cannot pass silently. The AF, SCAM and dislocation runners check $\dot W_d\ge0$ on their own integrators; only the negative-dissipation unit test exercises `NonAssociativeGSM.step` itself. `check_bipotential` is a screen for necessary conditions, not a proof: over random admissible pairs it tests (i) the midpoint convexity inequality in the flux, (ii) the same in the force, (iii) Fenchel–Young; with a `graph_sampler` it also tests (iv) equality on the intended flow rule and Fenchel–Young at small perturbations of it. Random pairs rarely come near the flow rule, where Fenchel–Young is tight, so (iv) is what detects a bipotential used with the wrong flow law.

## Solving a bipotential law
The Drucker–Prager step has an exact closed form (`gsmq.DruckerPrager`), the Armstrong–Frederick step an exact return map, and any bipotential law can be solved by the general frozen-force solver `gsmq.bipotential_solver.solve_step`; see [druckerprager.md](druckerprager.md) and SI2 Section 7.

## GSM status
Nonlinear, non-associative (bipotential). Drucker–Prager: a certified separately convex bipotential. Armstrong–Frederick: non-associative with $\dot W_d\ge0$ enforced; bipotential not certified. None of these has a linear viscoelastic spectrum; the linear GSM is their small-amplitude, below-yield limit (elastic here, since these are rate-independent laws).

## Worked example
```python
import numpy as np, gsmq
from gsmq.bipotential import dp_bipotential, check_bipotential
af = gsmq.ArmstrongFrederick(E=70e3, a=20e3, gamma=80.0, sigma_y=200.0)     # MPa units
eps = np.concatenate([np.linspace(0, .02, 400), np.linspace(.02, -.02, 800), np.linspace(-.02, .02, 800)])
sig, X = af.simulate(eps)             # af.min_D_inc = 7.7e-3 MPa > 0; |X|max = 208 MPa < a/gamma = 250 MPa
b = lambda x, s: dp_bipotential(x, s, k=10.0, af=0.5, ag=0.2)
# flux, force, graph: samplers of admissible fluxes, admissible stresses and flow-rule pairs (see demo 24)
check_bipotential(b, flux, force, n=2000, graph_sampler=graph)   # all failure counts 0; 2000 pairs tested
```
Results (demos 24 and 05): over a ±2% strain cycle the Armstrong–Frederick minimum dissipation increment is 7.7e-3 MPa (positive), the cumulative dissipation 19.3 MPa (energy per unit volume, MJ m⁻³) and $|X|_{max}$ = 208 MPa, below the saturation $a/\gamma$ = 250 MPa. The Drucker–Prager bipotential ($k$ = 10, $a_f$ = 0.5, $a_g$ = 0.2) passes all four tests on 2000 random pairs and 400 flow-rule pairs, with no failures. The full-polycrystal dislocation model through the runner gives $Q^{-1}$ = 0.133 at 1 mHz, 20 MPa bias and 5 MPa amplitude.

![Bipotentials](../figs/models/bipotentials.png)

Figure (demo 24). (a) Armstrong–Frederick model ($E$ = 70 GPa, $a$ = 20 GPa, $\gamma$ = 80, $\sigma_y$ = 200 MPa) driven by strain from 0 to 2%, down to −2% and back to 2%: blue, stress $\sigma$ (MPa); orange, back stress $X$ (MPa); both against strain (%). Dotted horizontal lines: the saturation back stress $\pm a/\gamma$ = ±250 MPa. (b) Cumulative dissipation $\sum\Delta W_d$ (MPa, that is MJ m⁻³) against strain-step index (steps 0–400 loading, 400–1200 reverse loading, 1200–2000 reloading); the flat segments are elastic unloading, and the curve never decreases. (c) Histogram (count) of the $\log_{10}$ relative Fenchel–Young gap $[b-\langle A,x\rangle]/(1+|b|)$ for the Drucker–Prager bipotential ($k$ = 10, $a_f$ = 0.5, $a_g$ = 0.2): blue, 3000 random admissible (flux, stress) pairs, all with a positive gap of order 0.01–1; orange, 400 pairs on the non-associated flow rule, where the gap is zero to rounding ($|{\rm gap}|\sim10^{-16}$, floored at $10^{-16}$ for the log). The title reports the failure counts of `check_bipotential`.

## Checks
| Test | Checks | Outcome |
|---|---|---|
| `test_bipotential_convexity.py::test_dp_repaired_is_separately_convex_and_FY` | 4000 pairs: no convexity or Fenchel–Young failures | pass |
| `test_bipotential_convexity.py::test_dp_extremal_on_flow_rule` | $b=\sigma:\dot{\boldsymbol\varepsilon}_p$ on the non-associated flow rule (50 pairs, 1e-9) | pass |
| `test_bipotential_convexity.py::test_dp_SI_form_is_not_convex_in_flux` | the first-submission form fails flux convexity in > 90% of pairs | pass |
| `test_bipotential_convexity.py::test_graph_check_passes_on_flow_rule_and_catches_wrong_flow_law` | graph test passes for $a_g$ = 0.2, flags $a_g$ = 0.1 | pass |
| `test_bipotential_convexity.py::test_dp_parameter_range_guard` | $a_g>a_f$ and $a_g<0$ raise | pass |
| `test_bipotential_engine.py::test_engine_raises_on_negative_dissipation` | engine raises on $\dot W_d<0$ | pass |
| `test_bipotential_engine.py::test_armstrong_frederick_in_package` | increments ≥ 0, net dissipation > 0; $|X|\to a/\gamma$ within 5% under monotonic loading | pass |
| `test_bipotential_engine.py::test_scam_through_engine_Dgeq0_and_peak`, `test_dislocation_full_polycrystal_Dgeq0_and_bias_dependence`, `test_bipotential_forms_nonnegative_gap` | SCAM and dislocation runners; algebra of the AF form | pass |
| `test_bipotential_convexity.py::test_scam_dual_potential_convex_and_generates_rate`, `test_scam_bipotential_gated_obeys_FY` | SCAM is associative (see [scam.md](scam.md)) | pass |
