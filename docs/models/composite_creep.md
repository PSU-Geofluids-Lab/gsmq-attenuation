# Composite olivine creep with grain-size and dislocation-density evolution

[Catalogue](index.md) · class `gsmq.composite.CompositeCreepGSM(T, P, d0, evolve_d=True, gbs=True, partition="dissipation")` with `.steady_state(sigma)`, `.tangent_full(bias)`, `.compliance_full(bias, omega)`, `.tangent_gsm(bias)`, `.hybrid_gsm(bias)`, `.hybrid_compliance(hyb, omega)`, `.loss_partition(hyb, omega)`, `.dissipation_terms(sigma, sigma_rho, d)`, `.forced_oscillation_full(f, sigA, sig_dc)`, `.wattmeter_d(sigma, edot_dyn)` · demo [`25_composite_creep.py`](../../demos/25_composite_creep.py) · SI: `SI_models_nonlinear.tex`, "Composite creep with grain-size evolution" (numbers: `repro/paper1/si_composite.py`) · tests `tests/test_composite.py` · parameters `config/params.toml` `[composite]`

The talk's "microphysical zoo" (diffusion and dislocation creep, grain-size evolution, dislocation density) as one
coupled GSM rather than mechanisms added by hand. One free energy stores the lattice, dislocation-network and
grain-boundary energies; series creep mechanisms add their dual dissipation potentials; the couplings (storage of
dislocations, the wattmeter) are explicit and their dissipation is checked term by term.

## Potentials
State under stress control: viscous strain $\varepsilon_v$, Taylor stress $\sigma_\rho$, grain size $d$.

$$\Psi=\tfrac12E_U(\varepsilon-\varepsilon_v)^2+\frac{\sigma_\rho^2}{2M}+\frac{c_{gb}\gamma}{d},\qquad A_d=\frac{\partial\Psi}{\partial d}=-\frac{c_{gb}\gamma}{d^2},$$

so the capillary force driving grain growth is $-A_d=c_{gb}\gamma/d^2>0$.

Dual dissipation potentials, functions of the forces (effective stress $\sigma_{\mathrm{eff}}=\sigma-\sigma_\rho-\sigma_d$, $\sigma_d=\beta\mu b/d$):

| potential | form | flux | status |
|---|---|---|---|
| diffusion (HK03 dry) | $\Phi^*_{diff}=A_{diff}(T,P)\,d^{-3}\sigma^2/2$ | $f_{diff}=\partial_\sigma\Phi^*_{diff}$ | associative |
| glide with back stress (Breithaupt/Hein) | $\Phi^*_{glide}=2A'\sigma_\rho^2\sigma_{ref}\sinh^2(\sigma_{\mathrm{eff}}/2\sigma_{ref})$ | $f_{dis}=\partial_\sigma\Phi^*_{glide}$ | associative in $\sigma_{\mathrm{eff}}$ |
| disGBS (Hansen et al. 2011) | $\Phi^*_{gbs}=A_{gbs}(T,P)\,d^{-0.73}\sigma^{n+1}/(n+1)$ | $f_{gbs}$ | associative |
| static recovery | $\Phi^*_{rec}=R'_p\sigma_\rho^6/6+R'_{gb}\sigma_\rho^4\sigma_d/4$ | $R=\partial_{\sigma_\rho}\Phi^*_{rec}$ | associative |
| grain growth | $\Phi^*_{grow}=L(d)A_d^2/2$, $L=K_g d^{3-p}/(p\,c_{gb}\gamma)$ | $\dot d_{grow}=\partial\Phi^*_{grow}/\partial(-A_d)=(K_g/p)d^{1-p}$ | associative |

$\dot\varepsilon_v=f_{diff}+f_{dis}+f_{gbs}$ (the strain rates add because the dual potentials add). Non-associative
couplings:

$$\dot\sigma_\rho=M\Big[\frac{\sigma_\rho+\sigma_d}{\sigma_\rho}f_{dis}-\frac{\sigma_\rho}{\sigma_{\rho,max}}|f_{dis}|-R\Big],\qquad
\dot d_{red}=-\lambda_w\frac{d^2}{c_{gb}\gamma}\mathcal D_{dyn},\quad \mathcal D_{dyn}=\sigma_{\mathrm{eff}}f_{dis}+\sigma_\rho R+\frac{\sigma_\rho^2}{\sigma_{\rho,max}}|f_{dis}|+\sigma f_{gbs}.$$

The wattmeter of Austin & Evans (2007) charges a fraction $\lambda_w$ of the work of the dislocation-mediated
processes to new boundary area. Here it is charged to their *dissipation rate* $\mathcal D_{dyn}$ (`partition="dissipation"`,
default), which equals the work $\sigma(f_{dis}+f_{gbs})$ at steady state, so the steady grain size is exactly the
wattmeter $d_{ss}^{p+1}=c_{gb}\gamma K_g/[p\lambda_w\sigma(f_{dis}+f_{gbs})]$, and the second law holds term by term:

$$\mathcal D=\sigma f_{diff}+(1-\lambda_w)\mathcal D_{dyn}+LA_d^2\ \ge 0 .$$

The literal work version (`partition="work"`) has the same steady state, but where the network is still being
charged part of that work is stored, and $\mathcal D<0$ occurs (tests; SI).

## Tangent and the hybrid
`tangent_full` linearises about the steady state $(\sigma_\rho,d)$ with `gsmq.linearise` (40-digit Jacobian):

$$J(\omega)=\frac1{E_U}+\frac{\delta J_{dis}}{1+i\omega\tau_{dis}}+\frac{\delta J_d}{1+i\omega\tau_d}+\frac1{i\omega\eta}.$$

The back-stress mode has $\delta J_{dis}>0$ (at large bias Hein's SLS, $\delta J\to\sigma_\rho/[M(\sigma_\rho+\sigma_d)]$).
The grain-size mode has $\delta J_d<0$: after a stress increase the grains shrink and creep *accelerates*. No
spring-dashpot chain does that, so the non-associative wattmeter takes the tangent out of the linear-GSM class. It stays
passive: with $1/\eta_s=1/\eta+\delta J_d/\tau_d$ (grains frozen) and $a_d=1/\eta-1/\eta_s>0$,

$$\frac{\delta J_d}{1+i\omega\tau_d}+\frac1{i\omega\eta}=\frac1{i\omega\eta_s}+\frac{a_d}{i\omega(1+i\omega\tau_d)},\qquad J''>0\ \forall\omega .$$

`tangent_gsm` is the GSM part (back-stress Kelvin element + $\eta_s$); `hybrid_gsm` puts it in series with the
Jackson & Faul (2010) anelastic band (`OlivineJF10` without its own Maxwell dashpot, at $d_{ss}$), mapping the creep
compliances to shear by the factor 3 used by Hein et al. (2025) and VBRc (`backstress_linear`). `hybrid_compliance`
adds the weakening element back. Caveat: a nonlinear tangent about a uniaxial bias is anisotropic; the factor 3 is exact
for perturbations coaxial with the bias.

## Worked example (1573 K, 3 GPa; `config/params.toml [composite]`)
![composite creep](../figs/models/composite_creep.png)

(a) $Q_\mu^{-1}(f)$ of the hybrid at 0.3, 1 and 3 MPa bias (steady grain sizes 56, 13 and 3.6 mm); dotted grey: JF10 with
its own Maxwell time at the 1-MPa grain size. (b) Shares of $Q_\mu^{-1}$ at 1 MPa: JF10 band, back-stress mode, steady
dashpot. (c) Dominant steady mechanism at frozen grain size (green diffusion, orange glide, yellow disGBS), with the
wattmeter $d_{ss}(\sigma)$ (black) and the glide threshold $\sigma_d(d)$ (dashed). (d) $\tau_{dis}$, $\tau_d$ and the
Maxwell time $\eta_s/(3G_U)$ against bias; dotted lines at $1/\omega$ for 1 s, M2, 1 yr and 10 yr.

Findings (numbers from `build/p1_si_composite.json`): the JF10 band sets $Q^{-1}$ at 1 Hz (100 per cent) and at M2 up to a
few MPa; the back-stress mode takes over at M2 above about 3.6 MPa and reaches $\omega\tau_{dis}=1$ at M2 at about
17 MPa, but never approaches 1 Hz ($\omega\tau_{dis}\approx1400$ even at 100 MPa). At a 1-yr period the
back-stress mode carries about 70 per cent of the loss at 0.3 and 1 MPa, the JF10 band about half at 3 MPa; at 10 yr the
disGBS dashpot takes over at 3 MPa (94 per cent). The grain-size mode enters the
postseismic band ($\omega\tau_d=1$ at a 10-yr period) at about 14 MPa. In the wattmeter steady state disGBS carries 98–100
per cent of the steady creep: Breithaupt's glide law, calibrated at laboratory stress, extrapolates with a stress
exponent near 5 and is about 2200 times slower than HK03 dislocation creep at 1 MPa (a factor 2.3 at 100 MPa).

## Checks (`tests/test_composite.py`, `repro/paper1/si_composite.py`)
- rates are symbolic gradients of the potentials; parameters come from `params.toml`;
- steady $d$ equals the Austin–Evans closed form (6e-14);
- the configured $\lambda_w$ reproduces the Van der Wal et al. (1993) piezometer (rms 0.026, max 0.046 in $\log_{10}d$ over 30–300 MPa at 1300 °C, 0.3 GPa) and is its least-squares optimum to rounding; $d_{ss}\propto\lambda_w^{-1/(p+1-p_{gbs})}$ verified;
- $\mathcal D$ direct = term-by-term sum (2e-14) and $\ge0$ at 2000 random states; `partition="work"` violates it;
- $1/\eta$ = slope of steady composite creep (9e-9);
- nonlinear forced oscillation at 3 Pa amplitude = exact tangent at 1e-5 and 1e-6 Hz (3e-6). Above the steady effective
  stress (31 Pa at 3 MPa) the Armstrong–Frederick $|f_{dis}|$ kink is crossed and $Q^{-1}$ departs by about 1e-3 at any
  amplitude;
- hybrid sum rule (4e-14), passivity ($M''>0$, exact $J''>0$), weakening element below 3e-3 in the figure band;
- limits: tiny bias at frozen $d$ = JF10 + diffusion Maxwell (2e-4 at 5 kPa); 30 MPa dislocation mode = Hein SLS (9e-3).

## Parameters and caveats
HK03 dry diffusion and Hansen et al. (2011) disGBS as transcribed in VBRc (`Params_Viscous.m`); Breithaupt et al. (2023)
Table S1 for glide and recovery, with HK03's dry dislocation activation volume added to $A'$ and $R'$ (an assumption:
Breithaupt has no pressure term); grain growth and wattmeter geometry from Turner et al. (2015, Table 2: $K_g=10^{-5}$
m$^p$ s$^{-1}$, $p=3$, $E_g=350$ kJ/mol, $V_g=8$ cm$^3$/mol, $c_{gb}=12$, $\gamma=1$ J m$^{-2}$). At the reference state this
growth rate is within a factor 2.5 of the wet natural-olivine law of Speciale et al. (2020). Wet growth kinetics with
dry creep laws is an inconsistency to keep in mind.

**$\lambda_w$ is calibrated** (`gsmq.composite.calibrate_lambda_w`, config `piezo_*`, `calib_*`): least squares in
$\ln d$ of the model's steady wattmeter grain size against the olivine piezometer of Van der Wal et al. (1993),
$d=15000\,\mu\mathrm{m}\,\sigma_{\mathrm{MPa}}^{-1.33}$ (wet and dry, 30–300 MPa, 1100–1650 °C, linear intercepts;
constants as quoted by Holtzman et al. 2018, eq. 20, and GrainSizeTools; primary text closed), at 13 stresses over
30–300 MPa, 1300 °C and 0.3 GPa (gas-apparatus pressure, an assumption). Result $\lambda_w=0.145$, rms misfit 0.026 in
$\log_{10}d$ (6 per cent; max 11 per cent), systematic because the model's piezometric slope is 1.25 vs 1.33. The
piezometer is T-independent but the model wattmeter is not ($E_g=350$ vs disGBS 445 kJ/mol): the same fit at 1100 and
1650 °C gives 0.43 and 0.037, taken as the range (at 1 GPa: 0.21). Because disGBS ($\propto d^{-0.73}$) carries the
dislocation work, $d_{ss}\propto\lambda_w^{-1/(p+1-p_{gbs})}=\lambda_w^{-0.306}$, not $\lambda_w^{-1/(p+1)}$. Over the range,
$d_{ss}$ = 40–85, 9.6–20, 2.6–5.5 mm at 0.3, 1, 3 MPa, while $Q^{-1}$ changes by at most a factor 1.3 (1 Hz, 10 yr) and
1.1 (M2, 1 yr). Replacing the former illustrative 0.1 by 0.145 shrank $d_{ss}$ by 11 per cent and changed $Q^{-1}$ by
at most 7 per cent. Numbers: `build/p1_si_composite.json`.
