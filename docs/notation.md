# Notation (shared by Paper 1, Paper 2 and their SI): decided 2026-09-25, updated 2026-11-28

One symbol, one meaning, in both papers. Each paper carries a notation table (SI §S0) built from this list.

The potentials and forces follow the TIP-INN manuscript (K. Li, T. Mittal, B. K. Holtzman et al., manuscript): $\Phi$ is
the dissipation (pseudo-)potential, $\mathcal{D}$ is the dissipation rate, $\boldsymbol{X}^{d}$ is the dissipative
driving force and $\boldsymbol{A}_{\boldsymbol{\alpha}}$ is the thermodynamic affinity. Before 2026-11-28 the papers
and this package wrote $\mathcal D$ for the dissipation potential, $\dot W_d$ for the dissipation rate and
$\mathbf A=-\partial\Psi/\partial\boldsymbol\alpha$ for the force conjugate to $\boldsymbol\alpha$; the right-hand
column records the old symbols. Code identifiers keep their names (for example `W_d`, `dW_diss`, `Omega_glide`,
`gsmq.readouts`).

## Potentials, forces and dissipation

| Symbol | Meaning | Notes |
|---|---|---|
| $\Psi$ | Helmholtz free energy per unit volume | |
| $\Phi$ | dissipation (pseudo-)potential, $\Phi(\dot{\boldsymbol\alpha})$ | was $\mathcal D$; $\phi$ in earlier drafts, and lower-case $\phi$ is the porosity/melt fraction |
| $\Phi^*$ | its Legendre–Fenchel dual, $\Phi^*(\boldsymbol{X}^{d})$ | was $\mathcal D^*$ |
| $\mathcal{D}$ | dissipation rate per unit volume, $\mathcal{D}=\boldsymbol{X}^{d}\cdot\dot{\boldsymbol\alpha}\ge0$ | was $\dot W_d$; for the quadratic GSM $\mathcal{D}=\dot{\boldsymbol\alpha}^{\mathsf T}\mathbf H\dot{\boldsymbol\alpha}=2\Phi$ |
| $\boldsymbol{A}_{\boldsymbol{\alpha}}$ | thermodynamic affinity of $\boldsymbol\alpha$, $\boldsymbol{A}_{\boldsymbol{\alpha}}=\partial\Psi/\partial\boldsymbol\alpha$ | new |
| $\boldsymbol{X}^{d}$ | dissipative driving force on $\boldsymbol\alpha$, $\boldsymbol{X}^{d}=\partial\Phi/\partial\dot{\boldsymbol\alpha}=-\boldsymbol{A}_{\boldsymbol{\alpha}}$ | was $\mathbf A=-\partial\Psi/\partial\boldsymbol\alpha$ |
| $b(\dot{\boldsymbol\alpha},\boldsymbol{X}^{d})$ | bipotential, separately convex, $b\ge\boldsymbol{X}^{d}\cdot\dot{\boldsymbol\alpha}$ | equality on the constitutive law |

Relations: normality $\boldsymbol{X}^{d}\in\partial\Phi(\dot{\boldsymbol\alpha})$; the dual law
$\dot{\boldsymbol\alpha}=\partial\Phi^*/\partial\boldsymbol{X}^{d}$; the Fenchel–Young inequality
$\Phi(\dot{\boldsymbol\alpha})+\Phi^*(\boldsymbol{X}^{d})\ge\boldsymbol{X}^{d}\cdot\dot{\boldsymbol\alpha}$. The force
balance $\boldsymbol{X}^{d}+\boldsymbol{A}_{\boldsymbol{\alpha}}=0$ with the quadratic potentials gives the relaxation
equation $\mathbf H\dot{\boldsymbol\alpha}+\mathbf K\boldsymbol\alpha=-\mathbf B\varepsilon$ (unchanged).

## Linear GSM, spectrum and response functions

| Symbol | Meaning | Notes |
|---|---|---|
| $\boldsymbol\alpha$ (bold) | internal-variable vector | italic $\alpha$ alone never means this |
| $\mathbf K,\ \mathbf H,\ \mathbf B$ (bold) | Hessians of $\Psi$ in $\boldsymbol\alpha$ and of $\Phi$ in $\dot{\boldsymbol\alpha}$; strain coupling | italic $K$ = bulk modulus |
| $\lambda_n,\ \tau_n=1/\lambda_n,\ \Delta_n$ | modal eigenvalue, relaxation time, strength | |
| $C_u,\ C_r$ | unrelaxed, relaxed modulus (bulk or shear, for any mode of deformation) | |
| $M(\omega)=M'+iM''$ | complex modulus, convention $e^{+i\omega t}$ | $Q^{-1}=M''/M'$ |
| $J(\omega)$, $\delta J_n$ | complex compliance, retardation strengths | |
| $G(t)$, $J(t)$ | stress-relaxation modulus, creep compliance | |
| $s$ | Laplace variable ($s=i\omega$ on the imaginary axis) | also the specific entropy in Paper 1 SI S1 only |
| $X(\tau)$ | relaxation-spectrum density of the extended Burgers model (Jackson & Faul notation) | keeps $X$; not a force |

## Materials

| Symbol | Meaning | Notes |
|---|---|---|
| $K,\ G$ | bulk and shear modulus | never $\kappa$ or $\mu$ for moduli in text (Butler's $Q_\mu$ = our $Q_S$) |
| $Q_S,\ Q_K,\ Q_P$ | shear, bulk and P-wave quality factors | $Q_P^{-1}=L_KQ_K^{-1}+L_SQ_S^{-1}$ |
| $M_B$ | Biot modulus | |
| $\alpha_B$ | Biot coefficient | |
| $\phi$ | porosity / melt fraction | |
| $\kappa$ | permeability | |
| $\alpha$ (italic) | Andrade/band exponent (Paper 1); pocket aspect ratio (Paper 2) | never both in one paper |
| $\alpha_T,\ \alpha_v$ | thermal expansivity (linear-use / volumetric) | |
| $\lambda_d$ | dislocation-model rate constant (Paper 1 §3.3) | was $\lambda$ |
| $f_a$ | adiabatic factor (Paper 2) | was $f$ |
| $f_{\mathrm{film}}$ | film fraction of melt (Paper 2) | was $f$ |
| $\zeta$ | fluid content | Johnson's patch parameter written $\zeta_J$ |
| $\psi$ | contiguity | |
| $\Lambda$ | small-melt shear softening coefficient ($\Delta G/G=\Lambda\phi$) | $=c_\mu$ of Paper 1 |
| $\mathcal B,\ \mathcal B_k$ | Skempton coefficient (of a layer / pocket bin $k$) | calligraphic, so it never clashes with the coupling $\mathbf B$ |
| $\varepsilon_c$ | crack density (Paper 2) | Thomsen parameters keep $\epsilon,\ \gamma,\ \delta$ |
| $s$ | specific entropy (Paper 1 SI S1); $\rho s$ is the entropy per unit volume | was $\eta_s$ |

## Nonlinear models

| Symbol | Meaning | Notes |
|---|---|---|
| $\sigma_\rho,\ \varepsilon_p$ | Taylor back stress and plastic strain of the dislocation model | |
| $\sigma_b$ | back stress of the Armstrong–Frederick law, the affinity $A_\chi$ of its hardening variable $\chi$ | was $X$ |
| $\sigma_{\mathrm{eff}}$ | effective stress of composite creep, $\sigma-\sigma_\rho-\sigma_d$ | was $s$ |
| $A_d$ | affinity of the grain size, $A_d=\partial\Psi/\partial d$; the capillary force is $-A_d$ | was $X_d=-\partial\Psi/\partial d$ |
| $\Phi^*,\ \Phi^*_{\mathrm{diff}},\ \Phi^*_{\mathrm{glide}},\ \Phi^*_{\mathrm{gbs}},\ \Phi^*_{\mathrm{rec}},\ \Phi^*_{\mathrm{grow}}$ | dual dissipation potentials of the creep mechanisms (flow law $\dot\varepsilon=\partial\Phi^*/\partial\sigma$) | was $\Omega,\ \Omega_{\mathrm{glide}},\dots$ |

## Renamed to avoid clashes with $\Phi$

| Symbol | Meaning | Notes |
|---|---|---|
| $\Upsilon(x)$ | disk-drainage kernel of the penny-crack squirt model, $\Upsilon=2I_1(g)/(g\,I_0(g))$ | was $\Phi(x)$ |
| $F_{\mathcal N}$ | standard normal distribution function | was $\Phi$ |
| $\mathcal L(\theta,s)$ | misfit of the Paper 1 inversion | was $\Phi(\theta,s)$ |

## Terms

Bulk and shear are the two modes of deformation of an isotropic material ("in shear", "in bulk", "volumetric (bulk)
deformation"); the papers no longer speak of channels. $G(t)$, $J(t)$, $M(\omega)$, $Q^{-1}(\omega)$, the dispersion,
hysteresis loops and $k_2$ are response functions of one GSM (module `gsmq.readouts`); the kinds of data that measure
them are observables.
