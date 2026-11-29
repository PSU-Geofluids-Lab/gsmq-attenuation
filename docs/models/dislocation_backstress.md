# Dislocation back stress (Breithaupt et al. 2023; Hein et al. 2025) and its linear tangents

[Catalogue](index.md) · class `gsmq.DislocationCreep(T, d, large_grain, **overrides)` with `.tangent_gsm(bias)`, `.tangent_sls(bias)`, `.forced_oscillation_full(f, sigA, sig_dc)`, `.transient(t, sigma_of_t, sig_rho0)`; `gsmq.dislocation.breithaupt_stress_dip_model`; `gsmq.BackstressModel(T, sig_MPa, d)` (VBRc `backstress_linear`) · demos [`21_dislocation_backstress.py`](../../demos/21_dislocation_backstress.py), [`04_dislocation_scam.py`](../../demos/04_dislocation_scam.py), [`05_nonassociative.py`](../../demos/05_nonassociative.py) · API [`gsmq.dislocation`](../api.md#gsmqdislocation), [`gsmq.materials`](../api.md#gsmqmaterials) · SI: `SI_models_nonlinear.tex`, "Dislocation back stress (Breithaupt and Hein) and its exact tangent"; `SI_derivations.tex`, "The exact tangent of the dislocation model"

## Published constitutive form
Breithaupt et al. (2023, *PNAS* 120, e2203448120; SI eqs. 24–25, large-grain limit eqs. 28–29) and Hein et al. (2025, *JGR Solid Earth* 130, e2025JB031674; eqs. 11–12, p. 6). The state variable is the Taylor (back) stress $\sigma_\rho=\alpha\mu b\sqrt\rho$ of the dislocation density $\rho$:

$$\dot\varepsilon_p=A'(T)\,\sigma_\rho^2\sinh\!\frac{\sigma-\sigma_\rho-\sigma_d}{\sigma_{ref}(T)},\qquad
\dot\sigma_\rho=M\Big[\frac{\sigma_\rho+\sigma_d}{\sigma_\rho}\dot\varepsilon_p-\frac{\sigma_\rho}{\sigma_{\rho,max}}|\dot\varepsilon_p|-R'_p(T)\sigma_\rho^5-R'_{gb}(T)\sigma_\rho^3\sigma_d\Big],$$

with $\sigma_{ref}=\Sigma RT/Q$ (the Peierls-barrier stress), $\sigma_d=\beta\mu b/d$ (grain-size threshold), $A'$, $R'_p$, $R'_{gb}\propto e^{-Q/RT}$ and the uniaxial strain $\varepsilon=\sigma/E_U+\varepsilon_p$. The four terms of $\dot\sigma_\rho$ are storage, dynamic recovery (Armstrong–Frederick type), static recovery by pipe diffusion and static recovery by grain-boundary diffusion. Parameters are Breithaupt Table S1 (`DISLOCATION_OLIVINE`: $E_U$ = 190 GPa, $M$ = 135 GPa, $Q$ = 450 kJ/mol, $\Sigma$ = 3.1 GPa, $\sigma_{\rho,max}$ = 1.8 GPa). In the large-grain limit (`large_grain=True`) $\sigma_d\to0$, the dynamic-recovery and grain-boundary terms drop, and $\dot\sigma_\rho=M(\dot\varepsilon_p-R'_p\sigma_\rho^5)$. Breithaupt's general law (SI eqs. [6], [25]) also has lattice-diffusion recovery $-R'_{lat}\sigma_\rho^3$, which they set to zero because alone it gives a stress exponent of 3 and $\rho\propto\sigma^2$, inconsistent with olivine experiments, and no data constrain it (they note it may dominate at higher $T$ and lower stress). It is available as the override `Rlat` (default 0), a convex term $R'_{lat}\sigma_\rho^4/4$ of `Omega_recovery`.

Hein et al. (2025, §5.3, eqs. 14–19, pp. 22–23) linearise the flow law and drop recovery. The result is a standard linear solid,

$$E^*(\omega)=\Big[\frac{1}{E_R+i\omega\eta_1}+\frac1{E_U}\Big]^{-1},\qquad \eta_1=\frac{\sigma_{ref}}{A'\sigma_\rho^2},\qquad E_R=M\frac{\sigma_\rho+\sigma_d}{\sigma_\rho},$$

and they recommend evaluating it at $\sigma_\rho=0.8\times$ the bias stress (p. 23). VBRc `backstress_linear` implements the shear version $1/G^*=3/(E_R+i\omega\eta_1)+1/G_U$; in `gsmq` this is `BackstressModel`.

## Theory: the model as a GSM
Large-grain branch. Take the plastic strain $\varepsilon_p$ and a recovered strain $\varepsilon_r$ as internal variables, with $\sigma_\rho=M(\varepsilon_p-\varepsilon_r)$:

$$\Psi(\varepsilon,\varepsilon_p,\varepsilon_r)=\tfrac12E_U(\varepsilon-\varepsilon_p)^2+\tfrac12M(\varepsilon_p-\varepsilon_r)^2 .$$

The dissipative driving forces are $X^d_p=-\partial\Psi/\partial\varepsilon_p=\sigma-\sigma_\rho$ and $X^d_r=-\partial\Psi/\partial\varepsilon_r=\sigma_\rho$ (minus the affinities $A_p=\partial\Psi/\partial\varepsilon_p$ and $A_r=\partial\Psi/\partial\varepsilon_r$). The fluxes are gradients of two convex dual dissipation potentials (`Omega_glide`, `Omega_recovery` in the code),

$$\Phi^*_{glide}(X^d_p)=A'\sigma_\rho^2\,\sigma_{ref}\Big[\cosh\frac{X^d_p}{\sigma_{ref}}-1\Big],\qquad \Phi^*_{rec}(X^d_r)=\tfrac16R'_p\,(X^d_r)^6 ,$$

$\dot\varepsilon_p=\partial\Phi^*_{glide}/\partial X^d_p$ and $\dot\varepsilon_r=\partial\Phi^*_{rec}/\partial X^d_r$. Then $\dot\sigma_\rho=M(\dot\varepsilon_p-\dot\varepsilon_r)$ is exactly the large-grain law, and the dissipation rate $\mathcal D=X^d_p\dot\varepsilon_p+X^d_r\dot\varepsilon_r\ge0$. The prefactor $A'\sigma_\rho^2$ depends on the state, so $\Phi^*_{glide}$ is convex in the force at fixed state (a state-dependent associative GSM). The code writes $\Psi$ with $\sigma_\rho^2/2M$ in place of the second term, which is the same function.

Full polycrystal (`large_grain=False`). The storage factor $(\sigma_\rho+\sigma_d)/\sigma_\rho$ and the dynamic-recovery term $-(\sigma_\rho/\sigma_{\rho,max})|\dot\varepsilon_p|$ are not normal to any potential, so this branch is non-associative (see [bipotentials.md](bipotentials.md)). Its dissipation rate is still non-negative term by term: $\mathcal D=(\sigma-\sigma_\rho-\sigma_d)\dot\varepsilon_p+\sigma_\rho\dot\varepsilon_r+(\sigma_\rho^2/\sigma_{\rho,max})|\dot\varepsilon_p|\ge0$ (`DislocationCreep.dissipation`).

Exact tangent (SI, "The exact tangent of the dislocation model"). `tangent_gsm` evaluates the partials analytically (`tangent_partials`) and the dashpot in the cancelled form $f_\sigma\lambda_d+f_\rho g_\sigma=Mf_\sigma(R'-S_\rho)$; at low bias the steady effective stress is only ~1 Pa (1 MPa) to ~100 Pa (5 MPa) and the two terms agree to ~5 digits, which a finite-difference tangent cannot resolve. `tangent_fd_partials` is the finite-difference cross-check (agreement ≤1e-8 from 1 to 100 MPa, `tests/test_dislocation.py`). Linearise about the steady state at bias $\bar\sigma$, with $f=\dot\varepsilon_p$, $g=\dot\sigma_\rho$, $f_\sigma$, $f_\rho$, $g_\sigma$ the partial derivatives and $\lambda_d=-\partial g/\partial\sigma_\rho>0$. Then

$$J(\omega)=\frac1{E_U}+\frac{\delta J}{1+i\omega\tau}+\frac1{i\omega\eta},\qquad \tau=\frac1{\lambda_d},\quad \delta J=-\frac{f_\rho g_\sigma}{\lambda_d^2},\quad \eta=\frac{\lambda_d}{f_\sigma\lambda_d+f_\rho g_\sigma}.$$

This is a Burgers element. As a GSM it is $\Psi=\tfrac12E_U(\varepsilon-b_1-b_\eta)^2+\tfrac12k_1b_1^2$, $\Phi=\tfrac12\eta_1'\dot b_1^2+\tfrac12\eta\dot b_\eta^2$ with $k_1=1/\delta J$ and $\eta_1'=\tau/\delta J$ ($\mathbf K$, $\mathbf H$, $\mathbf B$ as for [Burgers](burgers.md); built by `GSMModel.from_retardation`).

Relation to Hein's SLS. In the large-grain limit, with $\rho_\eta=\eta_1/\eta_{sec}$ and $\eta_{sec}=\bar\sigma/\dot{\bar\varepsilon}$ the secant steady-state viscosity, the partial derivatives give

$$\delta J=\frac1{E_R}\big(1-8\rho_\eta+\dots\big),\qquad \tau=\frac{\eta_1}{E_R}\big(1-3\rho_\eta+\dots\big),\qquad \eta=\frac{\eta_{sec}}{n},\ n=5 ,$$

where $E_R$ and $\eta_1$ are Hein's eqs. 16–17 evaluated at the model's own steady Taylor stress (in the large-grain limit $\sigma_d=0$, so $E_R=M$). `tangent_sls` keeps Hein's grain-size threshold for $d$ = 1 mm, so its $E_R$ exceeds $M$ by $\sigma_d/\sigma_\rho$ (0.3% at 20 MPa); that is why its $E_U/E_R$ = 1.4028 in the example below lies close to the tangent's $E_U\delta J$ = 1.4025 while $E_U/M$ = 1.4074. So the Kelvin part of the exact tangent is Hein's SLS up to $O(\eta_1/\eta_{sec})$, which is $3\times10^{-5}$ to $3\times10^{-3}$ between 5 and 50 MPa at 1473 K. The new element is the Maxwell dashpot: the linearised steady creep, whose viscosity is the secant viscosity divided by the steady-state stress exponent. That exponent is 5 because at steady state $\dot{\bar\varepsilon}=R'_p\bar\sigma_\rho^5$ and $\bar\sigma_\rho\approx\bar\sigma$. Hein's SLS omits the dashpot, which is why it underpredicts $Q^{-1}$ on the low-frequency flank. `tangent_sls(bias)` builds Hein's SLS with $\sigma_\rho$ = bias; `BackstressModel(sig_MPa)` follows VBRc and uses $0.8\,\sigma$.

## GSM status
Nonlinear. The large-grain branch is an associative GSM with state-dependent, non-quadratic $\Phi^*$; the full-polycrystal branch is non-associative with $\mathcal D\ge0$. The exact tangent at any bias is an exact finite GSM (Burgers, N = 2, a fluid); Hein's linearised model and `BackstressModel` are exact finite GSMs (SLS, N = 1).

## Worked example
```python
import numpy as np, gsmq
m  = gsmq.DislocationCreep(T=1473.0, d=1e-3, large_grain=True)
tg = m.tangent_gsm(20e6)          # Burgers: dJ*E_U = 1.4025, tau = 1.628e3 s, eta = 1.015e17 Pa s
hs = m.tangent_sls(20e6)          # Hein SLS at sigma_rho = bias: E_U/E_R = 1.4028, tau = 1.621e3 s
r  = m.forced_oscillation_full(1e-3, 5e6, 20e6)     # nonlinear: r["Qinv"] = 0.1343, r["THD"] = 1.6e-3
```
Results (demos 04 and 21): at bias 20 MPa and 1 mHz, $Q^{-1}=\tan\delta_1$ = 0.1343, 0.1343, 0.1343, 0.1344 and 0.1346 for $\sigma_A$ = 0.5, 2, 5, 10 and 15 MPa, while the total harmonic distortion rises from 1.6e-4 to 4.9e-3. The steady Taylor stress is 19.99 MPa and $\eta_{sec}$ = 5.07e17 Pa s = 5.00 $\eta_{tan}$. At small amplitude (0.4 MPa) the nonlinear model gives $Q^{-1}$ = 0.0720, 0.4178, 0.1343 and 0.0137 at $10^{-5}$, $10^{-4}$, $10^{-3}$ and $10^{-2}$ Hz; the exact tangent gives 0.0719, 0.4178, 0.1343 and 0.0137. Hein's SLS gives 0.0592 at $10^{-5}$ Hz (18% low) and agrees above the peak. `BackstressModel` equals the VBRc `backstress_linear` transcription to 7e-16 at 0.1, 1 and 10 MPa.

![Dislocation back stress](../figs/models/dislocation_backstress.png)

Figure (demo 21). (a) Plastic strain ($\times10^3$, dimensionless) against time after an instantaneous stress reduction (s), for the single-crystal set-up of Breithaupt Fig. 2 (1523 K; $A'$ and $R'_p$ fixed by the steady state before the drop, `breithaupt_stress_dip_model`). Colours: stress drops of 5, 30, 69 and 79%. Small drops give forward creep (the 5% and 30% curves leave the axis, which is clipped at 4); large drops give reverse (Bauschinger) strain. Thin black line: zero strain. (b) Forced oscillation at a fixed bias of 20 MPa and 1 mHz (large-grain model, 1473 K, 1 mm): blue circles, $Q^{-1}=\tan\delta_1$ (phase lag of the strain fundamental); orange squares with dashed line, total harmonic distortion of the strain; both dimensionless, log axis, against stress amplitude $\sigma_A$ (MPa). (c) $Q^{-1}$ against frequency (Hz) at bias 20 MPa: blue solid, exact tangent GSM (Burgers); orange dashed, Hein's back-stress SLS; open black circles, the nonlinear model integrated at $\sigma_A$ = 0.4 MPa. The rise of the blue curve below $10^{-5}$ Hz is the steady-creep dashpot. (d) Shear $Q^{-1}$ against frequency (Hz) for `BackstressModel` (lines) and the VBRc `backstress_linear` transcription (open circles, same colour) at 1400 K, 1 mm grain size and stresses of 0.1, 1 and 10 MPa (legend).

## Checks
| Test | Checks | Outcome |
|---|---|---|
| `test_dislocation.py::test_transient_creep_bauschinger_sense_and_magnitude` | Breithaupt Fig. 2: forward creep > 1e-3 after a 5% drop; reverse strain below −5e-4 (69%) and −1e-3 (79%) | pass |
| `test_dislocation.py::test_forced_oscillation_fixed_bias_both_branches` | both branches: $Q^{-1}$ flat within 5% in amplitude at fixed bias; THD grows; loop-area $Q^{-1}$ = $\tan\delta_1$ within 2%; $Q^{-1}$(50 MPa) > 5 $Q^{-1}$(5 MPa) | pass |
| `test_dislocation.py::test_rates_are_potential_gradients` | flow law and recovery flux are gradients of the convex potentials (1e-5); $\mathcal D\ge0$ | pass |
| `test_dislocation.py::test_af_term_in_dissipation_nonnegative` | full branch $\mathcal D\ge0$ on 200 random states | pass |
| `test_dislocation.py::test_steady_state_consistency` | $\dot\sigma_\rho=0$ at the computed steady state | pass |
| `test_dislocation.py::test_small_amplitude_limit_is_backstress_sls_at_sigma_p_equal_bias` | at 5 MPa bias the nonlinear $Q^{-1}$ equals Hein's SLS within 2% from $10^{-5}$ to $10^{-2}$ Hz; VBRc 0.8 convention scales the high-frequency $Q^{-1}$ by $1/0.8^2$ | pass |
| `test_dislocation.py::test_exact_tangent_is_burgers_and_matches_nonlinear_model` | tangent is a fluid Burgers; equals the nonlinear $Q^{-1}$ within 0.2% (large grain) and 1.5% (full) at 5 and 20 MPa; Hein SLS > 15% low at $10^{-5}$ Hz, 20 MPa | pass |
| `test_model_library.py::test_dislocation_tangent_kelvin_element_is_hein_sls[5, 20, 50 MPa]` | $\delta J\,E_R=1-8\rho_\eta$, $\tau E_R/\eta_1=1-3\rho_\eta$ (to $O(\rho_\eta^{3/2})$ + 3e-4), $\eta_{sec}/\eta_{tan}=5$ within 1% | pass |
| `test_bipotential_engine.py::test_dislocation_full_polycrystal_Dgeq0_and_bias_dependence` | full polycrystal through the engine: $Q^{-1}>0$, flat in amplitude, strong in bias | pass |
| `test_vbr_reference.py` (back-stress SLS) | `BackstressModel` = VBRc `backstress_linear` | pass |
