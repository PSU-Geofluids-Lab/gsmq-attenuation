"""
Build (and execute) the gsmq tutorial notebooks from the cell lists below.

    python tutorials/build_tutorials.py            # write + execute all notebooks (outputs stored)
    python tutorials/build_tutorials.py --no-exec  # write only

The notebooks are generated so they never drift from the code: edit the cells HERE, rebuild, and
the executed notebooks (with figures) are what students open. tests/test_tutorials.py runs this
script, so a change in gsmq that breaks a tutorial fails the test suite.
"""
import pathlib
import sys

import nbformat as nbf

HERE = pathlib.Path(__file__).resolve().parent
SETUP = """import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent))   # run from tutorials/: make `import gsmq` work
import numpy as np
import matplotlib.pyplot as plt
import gsmq
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
TWO_PI = 2 * np.pi"""

NB = {}

# =====================================================================================================
NB["01_two_potentials_to_Q"] = [
("md", r"""# Tutorial 1: From two potentials to $Q$

**Goal.** Build the simplest attenuating material, the *standard linear solid* (SLS), from two scalar
functions, and see every seismological response function follow from them. Nothing here is specific to the SLS:
the same four steps apply to every model in `gsmq`.

A *generalized standard material* (GSM) is specified by

* a **free energy** $\Psi(\varepsilon,\boldsymbol\alpha)$, the energy stored at strain $\varepsilon$ with internal variables $\boldsymbol\alpha$ (J m$^{-3}$);
* a **dissipation potential** $\Phi(\dot{\boldsymbol\alpha})$, which sets the rate at which energy is lost (W m$^{-3}$): the dissipation rate is $\mathcal D=\dot{\boldsymbol\alpha}\cdot\partial\Phi/\partial\dot{\boldsymbol\alpha}$, equal to $2\Phi$ when $\Phi$ is quadratic.

Both must be convex. The internal variables evolve so that the dissipative driving force $\boldsymbol X^{d}=\partial\Phi/\partial\dot{\boldsymbol\alpha}$ balances the thermodynamic affinity $\boldsymbol A_{\boldsymbol\alpha}=\partial\Psi/\partial\boldsymbol\alpha$,

$$\boldsymbol X^{d}+\boldsymbol A_{\boldsymbol\alpha}=\frac{\partial\Phi}{\partial\dot{\boldsymbol\alpha}}+\frac{\partial\Psi}{\partial\boldsymbol\alpha}=0,\qquad \sigma=\frac{\partial\Psi}{\partial\varepsilon}.$$

For quadratic potentials this is a linear ODE, $\mathbf H\dot{\boldsymbol\alpha}+\mathbf K\boldsymbol\alpha=-\mathbf B\varepsilon$,
with $\mathbf K=\partial^2\Psi/\partial\boldsymbol\alpha^2$, $\mathbf H=\partial^2\Phi/\partial\dot{\boldsymbol\alpha}^2$,
$\mathbf B=\partial^2\Psi/\partial\boldsymbol\alpha\,\partial\varepsilon$ and $C_u=\partial^2\Psi/\partial\varepsilon^2$
(the unrelaxed modulus). Everything else (relaxation, creep, $Q$) follows from $(\mathbf K,\mathbf H,\mathbf B,C_u)$."""),
("code", SETUP),
("md", r"""## Step 1: write the potentials

The SLS is a spring $k_1$ in series with a Kelvin element (spring $k_2$, dashpot $\eta$). With the Kelvin strain
as the internal variable $\alpha$:

$$\Psi=\tfrac12k_1(\varepsilon-\alpha)^2+\tfrac12k_2\alpha^2,\qquad \Phi=\tfrac12\eta\,\dot\alpha^2 .$$

We let `sympy` take the derivatives, so nothing is typed by hand."""),
("code", r"""import sympy as sp
eps, a, adot = sp.symbols("epsilon alpha alphadot", real=True)
k1, k2, eta = 40e9, 20e9, 1e15              # Pa, Pa, Pa s

Psi = sp.Rational(1, 2) * k1 * (eps - a)**2 + sp.Rational(1, 2) * k2 * a**2
D   = sp.Rational(1, 2) * eta * adot**2     # the dissipation potential Phi

K  = float(sp.diff(Psi, a, 2))              # curvature of Psi in alpha
H  = float(sp.diff(D, adot, 2))             # curvature of Phi in alpha-dot
B  = float(sp.diff(Psi, a, eps))            # strain coupling
Cu = float(sp.diff(Psi, eps, 2))            # unrelaxed modulus
print(f"K = {K:.3e} Pa, H = {H:.3e} Pa s, B = {B:.3e} Pa, C_u = {Cu:.3e} Pa")"""),
("md", r"""## Step 2: build the GSM and solve the eigenproblem

`GSMModel` solves $\mathbf K\mathbf v=\lambda\mathbf H\mathbf v$. Each eigenpair is a *relaxation mode* with time
$\tau_n=1/\lambda_n$ and strength $\Delta_n$. It also checks that the potentials are convex (positive-definite
$\mathbf K$, $\mathbf H$) and that the strengths obey the sum rule $\sum\Delta_n=C_u-C_r$."""),
("code", r"""m = gsmq.GSMModel([[K]], [[H]], [B], C_u=Cu, name="SLS from potentials")
print("relaxation time tau =", m.tau_n, "s")
print("strength Delta      =", m.Delta_n, "Pa")
print("relaxed modulus C_r =", m.C_relax, "Pa   (series springs: k1 k2/(k1+k2) =", k1*k2/(k1+k2), ")")"""),
("md", r"""## Step 3: compute $Q^{-1}(\omega)$

The complex modulus is the sum of the modes, $M(\omega)=C_r+\sum_n\Delta_n\,i\omega\tau_n/(1+i\omega\tau_n)$, and
$Q^{-1}=M''/M'$. We compare with the built-in `StandardLinearSolid`, whose peak has a closed form."""),
("code", r"""f, Qinv = gsmq.Q_spectrum(m, f_min=1e-10, f_max=1e-2, nf=4001)   # fine grid: the peak value needs it
sls = gsmq.StandardLinearSolid(k1=k1, k2=k2, eta=eta)
print(f"peak Q^-1 numerical = {Qinv.max():.5f},  closed form = {sls.Qinv_peak_analytical():.5f}")
plt.figure(figsize=(5, 3.2))
plt.loglog(f, Qinv, label="GSM from our potentials")
plt.loglog(f[::20], sls.Qinv(TWO_PI * f[::20]), "o", ms=4, mfc="none", label="gsmq.StandardLinearSolid")
plt.xlabel("frequency (Hz)"); plt.ylabel(r"$Q^{-1}$"); plt.legend(); plt.title("One relaxation peak");"""),
("md", r"""## Step 4: the same potentials give every other response function

* **Relaxation** $G(t)$ after a strain step and **creep** $J(t)$ after a stress step (the Gibbs dual).
* **Hysteresis**: drive the material at one frequency. The loop area $\Delta W$ is the energy lost per cycle, and
  $\Delta W/(2\pi W)=Q^{-1}$ with $W=\tfrac12M'\varepsilon_0^2$. This is the physical meaning of $Q$."""),
("code", r"""from gsmq import readouts as ro
t = m.tau_n[0] * np.logspace(-3, 3, 300)                 # six decades around tau
G = ro.relaxation_modulus(m, t); J = ro.creep_compliance(m, t)
w0 = 1 / m.tau_n[0]
loop = ro.hysteresis_loop(m, strain_amp=1e-6, omega=w0)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
ax[0].semilogx(t / m.tau_n[0], G / 1e9); ax[0].set(xlabel=r"$t/\tau$", ylabel="G(t) (GPa)", title="relaxation")
ax[1].semilogx(t / m.tau_n[0], J * 1e11); ax[1].set(xlabel=r"$t/\tau$", ylabel=r"J(t) ($10^{-11}$ Pa$^{-1}$)", title="creep")
ax[2].plot(loop["eps"] * 1e6, loop["sigma"] / 1e3); ax[2].set(xlabel=r"strain ($10^{-6}$)", ylabel="stress (kPa)", title="hysteresis loop")
fig.tight_layout()
print(f"Q^-1 from the loop area = {loop['Qinv_energy']:.6f};  from the spectrum = {loop['Qinv_spectral']:.6f}")"""),
("md", r"""## Try it

1. Double $\eta$. What happens to the peak *height* and to the peak *frequency*? Why?
2. Make $k_2\to0$. The relaxed modulus goes to zero: which classical model do you get, and what happens to $Q^{-1}$ at low frequency?
3. Add a second internal variable (a second Kelvin element) to $\Psi$ and $\Phi$ and rebuild $\mathbf K$, $\mathbf H$, $\mathbf B$ as $2\times2$ / length-2 arrays with `sp.hessian`. You have just built a two-peak material.

**Next:** Tutorial 2 builds the classical models (Maxwell, Kelvin–Voigt, Burgers, Andrade) and shows that a published
*spectrum* can always be turned back into potentials."""),
]

# =====================================================================================================
NB["02_classical_models"] = [
("md", r"""# Tutorial 2: The classical models as GSMs

Maxwell, Kelvin–Voigt, SLS, Burgers and Andrade are usually introduced as separate spring–dashpot cartoons with
separate formulas for $Q$. In the GSM they are all the same object, a set of relaxation modes, and differ only in
their potentials. This tutorial compares them on one set of axes and checks two exact identities that every
admissible model obeys."""),
("code", SETUP),
("code", r"""G, etaM = 60e9, 1e19                         # Pa, Pa s  -> Maxwell time tau_M = eta/G
tauM = etaM / G
models = {
    "Maxwell":        gsmq.MaxwellModel(k=G, eta=etaM),
    "Kelvin-Voigt":   gsmq.KelvinVoigtModel(G=G, eta=etaM * 1e-2),
    "SLS":            gsmq.StandardLinearSolid(k1=G, k2=G, eta=etaM * 1e-2),
    "Burgers":        gsmq.BurgersModel(k_M=G, k_K=G, eta_M=etaM, eta_K=etaM * 1e-2),
    "Andrade (creep)": gsmq.AndradeCreepModel(G=G, beta=1 / (G * tauM**0.3), alpha=0.3, eta=etaM),
}
for name, mdl in models.items():
    print(f"{name:16s} modes = {mdl.tau_n.size:4d}   C_u = {mdl.C_u:.2e}   C_r = {mdl.C_relax:.2e}")"""),
("md", r"""A note on Kelvin–Voigt: a spring and dashpot in *parallel* has no instantaneous elasticity: its unrelaxed modulus is
infinite. `KelvinVoigtModel` is therefore built as the limit of an SLS whose series spring is $10^{12}$ times stiffer
(hence the huge $C_u$ printed above), and it is left out of the normalised dispersion panel below."""),
("md", r"""## Loss and dispersion on one plot

Frequencies are scaled by the Maxwell time $\tau_M=\eta/G$. Note the shapes: a single Debye peak (SLS, Kelvin),
a monotonic rise to low frequency (Maxwell: a fluid flows), and the broad power law $Q^{-1}\propto\omega^{-\alpha}$ of Andrade,
which is what seismic and laboratory data show."""),
("code", r"""f = np.logspace(-6, 4, 400) / tauM
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for name, mdl in models.items():
    M = mdl.C_u - (mdl.Delta_n[None] / (1 + 1j * TWO_PI * f[:, None] * mdl.tau_n[None])).sum(1)
    line, = ax[0].loglog(f * tauM, mdl.Qinv(TWO_PI * f), label=name)
    if name != "Kelvin-Voigt":                      # no finite unrelaxed modulus to normalise by
        ax[1].semilogx(f * tauM, M.real / mdl.C_u, color=line.get_color(), label=name)
ax[0].set(xlabel=r"$f\,\tau_M$", ylabel=r"$Q^{-1}$", ylim=(1e-4, 1e2)); ax[0].legend(fontsize=8)
ax[1].set(xlabel=r"$f\,\tau_M$", ylabel=r"$M'(\omega)/C_u$ (dispersion)")
fig.tight_layout()"""),
("md", r"""## Two identities every admissible model obeys

1. **Kramers–Kronig sum rule**: the total relaxation equals the area under the loss,
   $C_u-C_r=\tfrac{2}{\pi}\int M''(\omega)\,\mathrm d\ln\omega$. Loss and dispersion are not independent.
2. **Gibbs duality**: the relaxation spectrum (strain control) and the retardation spectrum (stress control) describe the
   same material. Their times differ: for a Burgers body the creep times are longer than the relaxation times."""),
("code", r"""from gsmq import readouts as ro
for name in ["SLS", "Burgers"]:
    I, S, res = ro.loss_integral_sum_rule(models[name])
    print(f"{name:8s}: (2/pi) int M'' dln w = {I:.4e},  sum Delta = {S:.4e},  relative residual = {res:.1e}")
b = models["Burgers"]
tr, dJ, eta_ss = b.retardation_spectrum()
print("\nBurgers relaxation times:", np.array2string(b.tau_n, precision=3), "s")
print("Burgers retardation times:", np.array2string(tr, precision=3), "s;  steady viscosity", f"{eta_ss:.2e} Pa s")"""),
("md", r"""## From a published spectrum back to potentials

Many published models are *defined* by a spectrum (Andrade, Jackson–Faul, Yamauchi–Takei). `GSMModel.from_retardation`
turns any positive retardation spectrum $\{\delta J_n,\tau_n\}$ (plus a steady viscosity) into the exact potentials of a
generalized Burgers chain:

$$\Psi=\tfrac12G_U\Big(\varepsilon-\sum_n\beta_n\Big)^2+\tfrac12\sum_n\frac{\beta_n^2}{\delta J_n},\qquad
\Phi=\tfrac12\sum_n\frac{\tau_n}{\delta J_n}\dot\beta_n^2\;(+\text{Maxwell dashpot}).$$

So "is this published model thermodynamically admissible?" becomes "are all its $\delta J_n\ge0$?"."""),
("code", r"""m = gsmq.GSMModel.from_retardation(J_U=1 / G, dJ_n=[0.2 / G, 0.1 / G], tau_ret_n=[1e3, 1e6], eta_ss=1e20)
print("potential matrices: K is", m.K.shape, " H is", m.H.shape)
print("relaxation times:", np.array2string(m.tau_n, precision=3), "s   (shorter than the retardation times 1e3, 1e6 s)")"""),
("md", r"""## Try it

1. Change the Andrade exponent `alpha` from 0.3 to 0.2 and 0.4. Measure the slope $d\ln Q^{-1}/d\ln f$ in the band.
2. Try `from_retardation` with a negative `dJ_n`. What does the code do, and why is that the right answer thermodynamically?
3. Open `docs/models/index.md`: every model in the library has a page with its potentials, GSM status and a worked example.

**Next:** Tutorial 3 uses a laboratory-calibrated olivine model to see how $Q$ depends on temperature and grain size."""),
]

# =====================================================================================================
NB["03_olivine_and_temperature"] = [
("md", r"""# Tutorial 3: Olivine $Q$, temperature and grain size

The upper mantle is mostly olivine. `gsmq.OlivineJF10` is the laboratory model of Jackson & Faul (2010), an extended
Burgers (Andrade-like) absorption band plus a steady viscosity, written as a GSM with ~150 modes. Temperature,
pressure and grain size enter by shifting all relaxation times together (a single Arrhenius and grain-size scaling).

**Question:** if we measure $Q_S$ and $V_S$ at one frequency, how well do we know the temperature?"""),
("code", SETUP),
("code", r"""f = np.logspace(-10, 1, 300)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for T in [1400, 1500, 1600, 1700]:
    ol = gsmq.OlivineJF10(T=T, P=4e9, d=5e-3)
    ax[0].loglog(f, ol.Qinv(TWO_PI * f), label=f"{T} K")
for d in [1e-3, 5e-3, 2e-2]:
    ol = gsmq.OlivineJF10(T=1600, P=4e9, d=d)
    ax[1].loglog(f, ol.Qinv(TWO_PI * f), label=f"d = {d*1e3:g} mm")
for a_ in ax:
    a_.axvspan(1e-3, 1, color="0.85", zorder=0); a_.set(xlabel="frequency (Hz)", ylabel=r"$Q_S^{-1}$", ylim=(1e-3, 10))
    a_.legend(fontsize=8)
ax[0].set_title("temperature (d = 5 mm)"); ax[1].set_title("grain size (1600 K)")
ax[0].text(3e-3, 5, "seismic band", fontsize=8)
fig.tight_layout()"""),
("md", r"""Hotter and finer-grained both shift the band to higher frequency, so both raise $Q^{-1}$ in the seismic band. That is
the **temperature–grain-size trade-off**: a single $Q$ cannot separate them.

## A Bayesian temperature estimate

`gsmq.thermometry.invert_temperature` computes the posterior of $T$ on a grid, with grain size marginalised over a
log-uniform prior (1–30 mm). We make a synthetic observation at 1580 K and 8 mm and invert it using $Q$ alone,
$V_S$ alone, and both."""),
("code", r"""from gsmq import thermometry as th
T_true, d_true, P, fobs = 1580.0, 8e-3, 4e9, 0.05
ol = gsmq.OlivineJF10(T=T_true, P=P, d=d_true)
Q_obs = ol.Qinv(TWO_PI * np.array([fobs]))[0]
V_obs = th.phase_velocity(ol, [fobs], th.density(T_true, P))[0]
grid = dict(T_grid=np.arange(1400.0, 1761.0, 10.0), d_grid=np.logspace(-3, -1.5, 8))
cases = {"Q only (10 %)": dict(Qinv_obs=Q_obs, sig_lnQ=0.10),
         "V_S only (0.5 %)": dict(Vs_obs=V_obs, sig_lnV=0.005),
         "Q and V_S": dict(Qinv_obs=Q_obs, sig_lnQ=0.10, Vs_obs=V_obs, sig_lnV=0.005)}
plt.figure(figsize=(5.5, 3.4))
for lab, kw in cases.items():
    r = th.invert_temperature(fobs, P, **kw, **grid)
    plt.plot(r["T_grid"], r["pT"], label=f"{lab}: {r['T_mean']:.0f} ± {r['T_sd']:.0f} K")
plt.axvline(T_true, color="k", ls=":", label="true T")
plt.xlabel("temperature (K)"); plt.ylabel("posterior probability"); plt.legend(fontsize=8);"""),
("md", r"""## Try it

1. Tighten the $Q$ uncertainty to 2 %. Does the $Q$-only posterior narrow much? (Hint: the trade-off with grain size, not the noise, limits it.)
2. Change `fobs` to 1 Hz. Which datum becomes more informative, and why? (Look at the first plot.)
3. Paper 1, section on thermometry, uses exactly this machinery for the PREM and QL6 low-velocity zone.

**Next:** Tutorial 4 goes nonlinear: creep laws and dislocation back stress, and how a nonlinear model is linearised
*exactly* for seismic waves."""),
]

# =====================================================================================================
NB["04_nonlinear_and_tangents"] = [
("md", r"""# Tutorial 4: Nonlinear models and their exact tangents

Mantle rocks creep nonlinearly (power-law dislocation creep), but seismic and tidal waves are tiny perturbations on top
of a background stress. The small-amplitude response is then a **linear GSM, the tangent** of the nonlinear one, and
the tangent depends on the background (bias) stress.

`gsmq.linearise` derives that tangent *automatically*: the model supplies its potentials as symbolic expressions, the
code differentiates them, finds the steady state, and turns the Jacobian into relaxation modes. You never write a
tangent formula by hand."""),
("code", SETUP),
("md", r"""## 1. Power-law creep: the tangent viscosity is the secant viscosity divided by $n$

For $\dot\varepsilon=A\sigma^n$ the dual dissipation potential is $\Phi^*(\sigma)=A\sigma^{n+1}/(n+1)$. Its curvature at
the bias stress is the inverse tangent viscosity."""),
("code", r"""m = gsmq.powerlaw_tangent_maxwell(G=60e9, A=1e-30, n=3.5, sigma0=1e6)
print(f"secant viscosity  sigma0/edot0 = {m.eta_sec:.3e} Pa s")
print(f"tangent viscosity (automatic)  = {m.eta_tan:.3e} Pa s  -> ratio {m.eta_sec/m.eta_tan:.3f} = n")"""),
("md", r"""## 2. Dislocation back stress (Breithaupt et al. 2023; Hein et al. 2025)

The model has an internal *Taylor stress* $\sigma_\rho$ carried by the dislocation network. Glide is driven by
$\sigma-\sigma_\rho$; the network stores energy and recovers. Its tangent is a **Burgers body**: a Kelvin element
(the back-stress transient) plus a dashpot (linearised steady creep). Hein's linear model has the Kelvin part only."""),
("code", r"""dc = gsmq.DislocationCreep(T=1473.0, d=1e-3, large_grain=True)
f = np.logspace(-8, 0, 300)
plt.figure(figsize=(5.5, 3.5))
for bias in [5e6, 20e6, 50e6]:
    tg = dc.tangent_gsm(bias)
    plt.loglog(f, tg.Qinv(TWO_PI * f), label=f"exact tangent, {bias/1e6:.0f} MPa")
    plt.loglog(f, dc.tangent_sls(bias).Qinv(TWO_PI * f), ":", color=plt.gca().lines[-1].get_color())
plt.xlabel("frequency (Hz)"); plt.ylabel(r"$Q^{-1}$"); plt.legend(fontsize=8)
plt.title("solid: exact tangent (Burgers); dotted: Hein SLS", fontsize=9);"""),
("md", r"""### Check the tangent against the nonlinear model

Drive the full nonlinear model with a small oscillating stress on top of the bias and measure the phase lag. It must match
the tangent's $Q^{-1}$. (This integrates the nonlinear ODEs, so it takes a few seconds.)"""),
("code", r"""bias, fq = 20e6, 1e-3
r = dc.forced_oscillation_full(fq, 0.02 * bias, bias, ncyc=30, ppc=300)
q_tan = dc.tangent_gsm(bias).Qinv(TWO_PI * np.array([fq]))[0]
print(f"nonlinear forced oscillation Q^-1 = {r['Qinv']:.5f};  exact tangent = {q_tan:.5f};  "
      f"harmonic distortion = {r['THD']:.1e}")"""),
("md", r"""## 3. Write your own nonlinear model

Give `SymbolicRateModel` the plastic strain rate $f(\sigma,x)$ and the internal-variable rates $g(\sigma,x)$ (ideally as
gradients of potentials) and ask for the tangent. Here: a creep law with a hardening variable $x$ (a kinematic back stress
with linear recovery)."""),
("code", r"""import sympy as sp
from gsmq.linearise import SymbolicRateModel
s, x = sp.symbols("sigma x", real=True)
A, n, h, r_ = 1e-30, 3.0, 5e10, 1e-9          # creep prefactor, exponent, hardening modulus, recovery rate
Omega = A * (s - x)**(n + 1) / (n + 1)        # dual dissipation potential Phi* of glide, driven by sigma - x
f_ = sp.diff(Omega, s)                        # plastic rate = gradient of the potential
g_ = h * f_ - r_ * x                          # back stress: hardening by glide, static recovery
model = SymbolicRateModel(s, [x], f_, [g_], E_U=60e9, name="my back-stress creep")
tg, info = model.tangent(5e6, x_guess=[4e6])
print("steady back stress:", f"{info['x_ss'][0]/1e6:.3f} MPa")
print("tangent: dJ*E =", f"{tg.dJ_ret[0]*60e9:.3f}", " tau =", f"{tg.tau_ret[0]:.3e} s", " eta =", f"{tg.eta_ss:.3e} Pa s")"""),
("md", r"""## Try it

1. Plot the tangent $Q^{-1}$ of your model at 1, 5 and 20 MPa. At which bias does its transient enter the tidal band (~$2\times10^{-5}$ Hz)?
2. In the dislocation model, switch on lattice-diffusion recovery: `gsmq.DislocationCreep(..., Rlat=...)`. Breithaupt et al.
   set it to zero but note it may matter at mantle conditions. How does the tangent change?
3. See `docs/models/dislocation_backstress.md` and `docs/models/powerlaw_tangent.md`.

**Next:** Tutorial 5 turns to volumetric (bulk) deformation: fluids, and how the P-wave loss splits into bulk and shear parts."""),
]

# =====================================================================================================
NB["05_bulk_and_partition"] = [
("md", r"""# Tutorial 5: Bulk attenuation and the partition of P-wave loss (Paper 2)

Seismologists usually assume all attenuation is in shear. But a P wave also compresses the rock, and anything that
relaxes under compression (fluid flowing between pores, melt squirting between pockets, a phase change) attenuates
the **bulk** modulus $K$. The P-wave modulus is $M_P=K+\tfrac43G$, and its loss splits *exactly* as

$$Q_P^{-1}=L_K\,Q_K^{-1}+L_S\,Q_S^{-1},\qquad L_K=\frac{K'}{M_P'},\quad L_S=\frac{\tfrac43G'}{M_P'},\quad L_K+L_S=1 .$$"""),
("code", SETUP),
("md", r"""## A bulk mechanism as a GSM: wave-induced fluid flow in a layer

`MesoscopicFlowModel` is the exact solution for pore pressure diffusing out of a slab of half-thickness $L$, written as a
sum of Debye modes (a GSM). Its peak frequency scales with the hydraulic diffusivity divided by $L^2$."""),
("code", r"""common = dict(K_dry=20e9, K_s=37e9, phi=0.15, K_f=2.2e9, eta_f=1e-3, kappa=1e-15)
f = np.logspace(-3, 5, 300)
plt.figure(figsize=(5.5, 3.4))
for L in [0.01, 0.1, 1.0]:
    mf = gsmq.MesoscopicFlowModel(**common, L=L)
    plt.loglog(f, mf.Qinv(TWO_PI * f), label=f"L = {L:g} m")
plt.xlabel("frequency (Hz)"); plt.ylabel(r"$Q_K^{-1}$"); plt.legend(fontsize=8)
plt.title("bulk loss from pressure diffusion (water, 1 mD)", fontsize=9);"""),
("md", r"""## The partition

Combine a bulk mechanism with a modest shear loss and ask what fraction of the P-wave loss is bulk. `gsmq.observation.observables`
does the bookkeeping from the two complex moduli."""),
("code", r"""from gsmq import observation as ob
mf = gsmq.MesoscopicFlowModel(**common, L=0.1)
w = TWO_PI * f
Kc = mf.C_u - (mf.Delta_n[None] / (1 + 1j * w[:, None] * mf.tau_n[None])).sum(1)   # complex K(omega)
G0, QS = 15e9, 200.0
Gc = G0 * (1 + 1j / QS) * np.ones_like(w)                                           # constant-Q shear
o = ob.observables(Kc, Gc, rho=2400.0)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].loglog(f, o["Qinv_P"], label=r"$Q_P^{-1}$"); ax[0].loglog(f, o["Qinv_K"], "--", label=r"$Q_K^{-1}$")
ax[0].loglog(f, o["Qinv_S"], ":", label=r"$Q_S^{-1}$"); ax[0].set(xlabel="frequency (Hz)", ylim=(1e-4, 1)); ax[0].legend(fontsize=8)
share = o["L_K"] * o["Qinv_K"] / o["Qinv_P"]
ax[1].semilogx(f, 100 * share); ax[1].set(xlabel="frequency (Hz)", ylabel="bulk share of P loss (%)")
fig.tight_layout()
i = np.argmax(o["Qinv_K"]); print(f"at the bulk peak ({f[i]:.2g} Hz) bulk loss is {100*share[i]:.0f} % of the P-wave loss")"""),
("md", r"""So near a bulk relaxation, a P-wave attenuation model that ignored bulk loss would assign almost all of it to shear, and
hence to temperature or melt. Paper 2 applies this to Mauna Loa and Kīlauea (Butler 2025), where $Q_K<Q_S$.

## Try it

1. Replace water by gas (`K_f=0.1e9, eta_f=2e-5`). Why does the bulk loss almost vanish? (Paper 2 calls this the compressibility criterion.)
2. Set $Q_S=50$. How does the bulk share at the peak change?
3. Check $L_K+L_S=1$ and that $Q_P^{-1}$ equals the weighted sum to round-off.

**Next:** Tutorial 6 runs the problem backwards: from noisy $Q(f)$ data to a spectrum, and what the data can and cannot tell you."""),
]

# =====================================================================================================
NB["06_synthetic_inversion"] = [
("md", r"""# Tutorial 6: Inverting $Q(f)$ and what the data can and cannot tell you

We run the forward model one way (potentials → spectrum → $Q^{-1}(f)$), add noise, and try to recover the spectrum from
the noisy data. The lesson (Paper 1, synthetic-inversion section) is general: **inside the data window the recovered model
follows the data; outside it, the regulariser decides.** The fit is always admissible, because the spectrum is
parameterised with non-negative strengths."""),
("code", SETUP),
("code", r"""rng = np.random.default_rng(1)
truth = gsmq.AndradeCreepModel(G=60e9, beta=1 / (60e9 * 1e4**0.3), alpha=0.3, eta=1e20)
f_obs = np.logspace(-3, 1, 25)                      # a 4-decade data window
q_true = truth.Qinv(TWO_PI * f_obs)
fits = {}
for noise in [0.01, 0.05, 0.20]:
    q_obs = q_true * np.exp(noise * rng.standard_normal(f_obs.size))     # log-normal noise
    fits[noise] = (q_obs, gsmq.fit_admissible_spectrum(TWO_PI * f_obs, q_obs, tau_min=1e-5, tau_max=1e6,
                                                       n_modes=40, C_u=1.0, smooth=1e-2))
f = np.logspace(-6, 4, 300)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for a_, (noise, (q_obs, fit)) in zip(ax, fits.items()):
    a_.loglog(f, truth.Qinv(TWO_PI * f), "k", lw=1, label="truth")
    a_.loglog(f, fit.Qinv(TWO_PI * f), label="admissible fit")
    a_.loglog(f_obs, q_obs, "o", ms=3, label="data")
    a_.axvspan(f_obs[0], f_obs[-1], color="0.9", zorder=0)
    a_.set(xlabel="frequency (Hz)", title=f"{noise*100:g} % noise", ylim=(1e-3, 10))
ax[0].set_ylabel(r"$Q^{-1}$"); ax[0].legend(fontsize=8); fig.tight_layout()"""),
("md", r"""Inside the grey window the fits track the truth, more loosely as noise grows. Outside it they diverge from the truth and
from each other: there the answer comes from the smoothness penalty, not from the data.

## Try it

1. Change `smooth` by factors of 10. Which part of the curve changes: inside or outside the window?
2. Widen the window to 6 decades. Does the extrapolation improve?
3. Every fit is a GSM: check `fit.Delta_n.min() >= 0` and compute its creep function with `gsmq.readouts.creep_compliance`.
   A spectrum fitted to $Q$ alone predicts transient creep, but only where the data constrained it.

**Where next.** `docs/models/` (one page per model), `demos/` (scripts behind every paper figure) and the two papers."""),
]


def build(execute=True):
    from nbconvert.preprocessors import ExecutePreprocessor
    for name, cells in NB.items():
        nb = nbf.v4.new_notebook()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
                    for kind, src in cells]
        for i, c in enumerate(nb.cells):          # fixed ids and no timing: a rebuild leaves the files unchanged
            c["id"] = f"{name[:2]}-cell-{i:02d}"
        if execute:
            ExecutePreprocessor(timeout=900, kernel_name="python3", record_timing=False).preprocess(
                nb, {"metadata": {"path": str(HERE)}})
        nbf.write(nb, HERE / f"{name}.ipynb")
        print("wrote", name)


if __name__ == "__main__":
    build(execute="--no-exec" not in sys.argv)
