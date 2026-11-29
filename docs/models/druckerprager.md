# Non-associated Drucker–Prager plasticity and the general bipotential solver

[Catalogue](index.md) · `gsmq.DruckerPrager(K, G, k, a_f, a_g)` (`.step`, `.return_map`, `.tangent`, `.drained_triaxial`, `.simulate`), `gsmq.bipotential_solver.solve_step(law, M, A_tr)`, laws `DruckerPragerLaw`, `ArmstrongFrederickLaw`, `SeparableLaw`, base class `BipotentialLaw` · demo [`40_druckerprager_and_solver.py`](../../demos/40_druckerprager_and_solver.py) · SI2 (`paper1/si2/SI2_main.pdf`, Sections 5 and 7) · tests `tests/test_druckerprager.py`, `tests/test_bipotential_solver.py`

## Theory
Small strain, isotropic elasticity ($K$, $G$), perfect plasticity, tension positive. Elastic domain $\tau+a_fp\le k$; plastic flow along the stress deviator with dilatancy $\theta=a_g\varepsilon_{eq}$, $0\le a_g\le a_f$ (at the apex the flow is the fan $\theta\ge a_g\varepsilon_{eq}$). The law is the extremality of the bipotential of [bipotentials.md](bipotentials.md) (`dp_bipotential`); no dissipation potential exists for $a_g<a_f$ (SI2 Section 2), and the tangent is non-symmetric.

**The step is a closed form** (SI2 Section 7.3). With the trial state $p_{tr}=K\,\mathrm{tr}\,\varepsilon_e$, $\tau_{tr}$, $f_{tr}=\tau_{tr}+a_fp_{tr}-k>0$ and $H=G+a_fa_gK$:

* smooth branch, $\Delta\lambda=f_{tr}/H$ with $G\Delta\lambda\le\tau_{tr}$: $\Delta\varepsilon_p=\Delta\lambda(\mathbf n+\tfrac13a_g\mathbf I)$, $\mathbf n=\mathbf s_{tr}/2\tau_{tr}$; stress on the yield surface;
* apex branch otherwise: stress $=(k/a_f)\mathbf I$, $\Delta\varepsilon_p=\mathrm{dev}\,\varepsilon_e+\tfrac13\,\frac{p_{tr}-k/a_f}{K}\mathbf I$.

The branches are complementary (the condition $G\Delta\lambda\ge\tau_{tr}$ is the condition that the apex flux lies inside the dilatancy fan), so the step is defined for every trial state, including $\tau_{tr}=0$. `tangent` returns the consistent tangent (SI2 eq. tangent): $\mathbb C$ (elastic), $0$ (apex), and on the smooth branch $\mathbb C-\frac{2G^2\Delta\lambda}{\tau_{tr}}(\mathbb I_{dev}-2\mathbf n\otimes\mathbf n)-\frac{(2G\mathbf n+Ka_g\mathbf I)\otimes(2G\mathbf n+Ka_f\mathbf I)}{H}$.

## The general solver
`solve_step(law, M, A_tr)` solves one incremental step $\boldsymbol X^{d}=\boldsymbol X^{d}_{tr}-\mathbf M\mathbf x$, $\boldsymbol X^{d}\in\partial_{\mathbf x}b(\mathbf x,\boldsymbol X^{d})$ for any law given as a `BipotentialLaw` (the argument `A_tr` is the trial dissipative force $\boldsymbol X^{d}_{tr}$), by the frozen-force iteration: freeze the force in $b$, minimise the convex problem $b(\mathbf x,\boldsymbol X^{d}_k)+\tfrac12\mathbf x\cdot\mathbf M\mathbf x-\boldsymbol X^{d}_{tr}\cdot\mathbf x$, update $\boldsymbol X^{d}_{k+1}=\boldsymbol X^{d}_{tr}-\mathbf M\mathbf x$, repeat. The inner problem is solved **exactly** by active-set enumeration with Newton on each candidate (no penalty or NLP tolerance); the outer iteration is damped adaptively and Anderson-accelerated; the result is **verified** (residual, admissibility, Fenchel–Young gap, non-negative dissipation) or `BipotentialSolverError` is raised. For Drucker–Prager the undamped contraction factor is $\rho=Ka_g(a_f-a_g)/(G+Ka_g^2)$, which is below 1 for every dilatancy iff $Ka_f^2<8G$.

To add a law, subclass `BipotentialLaw`: implement `flux_part(z, A)` (the bipotential without the force indicator; `A` is the force $\boldsymbol X^{d}$), `force_ok(A, tol)`, and optionally `flux_constraints` (the linear flux domain), `flux_grad`, `strict_constraints` (barriers) and `project_force`.

## Limits
Perfect plasticity only (no hardening in `DruckerPrager`); small strain; strain-driven, plus a drained-triaxial mixed-control driver. The built-in inner solvers are for low-dimensional flux with a smooth flux part on a polyhedral domain; supply `inner=` otherwise. The general solver is slower than the closed forms (about 70× on the Armstrong–Frederick cycle) and is the cross-check, not the production path. The two-sided separately convex Armstrong–Frederick bipotential of Bodovillé & de Saxcé (2001) is not implemented; the solver uses its loading-branch form (SI2 Step 6).

## Worked example
```python
import numpy as np, gsmq
m = gsmq.DruckerPrager(K=1000., G=600., k=10., a_f=0.5, a_g=0.2)
ea, el, sa, q, p, trp, eeq = m.drained_triaxial(-5.0, -np.linspace(0, 0.08, 400))
# |q| -> 30.437056 = (k - a_f*sigma_c)/(1/sqrt(3) - a_f/3);  tr(eps_p)/eps_eq = 0.2 = a_g  (demo 40)
from gsmq.bipotential_solver import solve_step, DruckerPragerLaw
r = solve_step(DruckerPragerLaw(10., .5, .2), np.diag([10., 6.]), np.array([4.8, 25.0]))   # r.A, r.z, r.iterations, r.converged
```
![Drucker–Prager](../figs/models/druckerprager.png)

## GSM status
Nonlinear, non-associative (bipotential). The closed-form step and the general solver are independent of each other and are tested against each other.

## Checks
| Test | Checks | Outcome |
|---|---|---|
| `test_druckerprager.py::test_all_three_modes_satisfy_the_law_and_the_bipotential_is_extremal` | 3000 steps: admissible, flow rule, $b=\sigma:\Delta\varepsilon_p$, $\Delta W>0$ in all three modes | pass |
| `::test_tensor_variational_inequality_holds_without_the_reduction_assumption` | full-tensor minimality of the step (no two-variable reduction assumed) | pass |
| `::test_consistent_tangent_matches_central_finite_differences_in_every_mode` | tangent vs finite differences (smooth, apex, elastic) | pass |
| `::test_drained_triaxial_strength_and_dilatancy` | analytic strength and $\mathrm{tr}\,\varepsilon_p=a_g\varepsilon_{eq}$ | pass |
| `::test_first_order_convergence_in_the_step_size` | error ratio ≈ 2 per halving | pass |
| `::test_frame_indifference`, `::test_homogeneity_of_perfect_plasticity` | rotation and scaling symmetries | pass |
| `::test_general_solver_route_equals_closed_form_step` | solver vs closed form, 150 steps, all modes | pass |
| `test_bipotential_solver.py::test_af_general_matches_independent_return_map` | 500 AF steps vs bisection return map | pass |
| `::test_dp_contraction_factor_matches_measured_convergence_rate` | measured residual ratio $=\rho^2$ over two passes | pass |
| `::test_divergent_undamped_map_is_rescued_by_adaptive_damping` | $\rho>1$ converges with damping | pass |
| `::test_a_wrong_inner_solver_cannot_produce_a_converged_result` | verification catches a wrong inner solve | pass |
