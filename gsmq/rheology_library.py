"""
gsmq.rheology_library: the published linear rheologies as Generalized Standard Materials.

Every model here is (or is the documented limit of) a GSM: free energy Psi(eps, a), dissipation potential
Phi(adot) = 1/2 adot^T H adot, relaxation equation H adot + K a = -B eps, and an exact Prony (relaxation) or
retardation spectrum. Models whose published compliance is a Stieltjes function with a continuous retardation
density (Andrade, Sundberg-Cooper, Cole, Yamauchi-Takei) are built as generalized Burgers chains with
GSMModel.from_retardation: Psi = 1/2 G_U (eps - sum b_n)^2 + 1/2 sum k_n b_n^2, Phi = 1/2 sum eta_n bdot_n^2
(+ 1/2 eta_ss bdot_ss^2), i.e. K = G_U 11^T + diag(k_n), H = diag(eta_n), B = -G_U 1.

Also here: bulk (volumetric) relaxation and the isotropic GSM with separate shear and bulk responses (bulk_maxwell,
bulk_sls, IsotropicGSM), and power-law / composite creep, whose non-quadratic Phi (powerlaw_dissipation_potential)
enters the linear response functions through
its tangent Maxwell GSM (powerlaw_tangent_maxwell, composite_tangent_maxwell). One documentation page per model,
with worked examples, figures and tests: docs/models/index.md (the model catalogue).

Sign convention: e^{+i w t}, J*(w) = J1 - i J2 (J2 > 0), M* = 1/J*, Q^-1 = J2/J1 = M''/M'. Tobie et al. (2025)
write the compliance D~ = D1 + i D2 with D2 < 0 (their eqs. 12-13): the same convention.

Sources: T25 = Tobie et al. (2025), Space Sci. Rev. 221:6, doi:10.1007/s11214-025-01136-y (Fig. 2 p. 9,
eqs. 14-20 pp. 10-16); YT24 = Yamauchi & Takei (2024), JGR 129, e2023JB027738; Sundberg & Cooper (2010),
Phil. Mag. 90, 2817 (key Sundberg2010); Cole & Durell (1995), Phil. Mag. A 72, 209; Efroimsky (2012),
Celest. Mech. Dyn. Astr. 112, 283; Fuoss & Kirkwood (1941), JACS 63, 385.
"""
from __future__ import annotations
import numpy as np
from scipy.special import gamma as _gamma
from scipy.integrate import quad

from .core import GSMModel
from .models import (LinearReadoutsMixin, MaxwellModel, StandardLinearSolid,
                     creep_function, relaxation_function)

__all__ = ["KelvinVoigtModel", "andrade_chain", "AndradeCreepModel", "andrade_relaxation_function",
           "pseudo_andrade_maxwell", "SundbergCooperModel",
           "cole_published_Jstar", "cole_X", "fuoss_kirkwood_density", "ColeModel",
           "IsotropicGSM", "bulk_maxwell", "bulk_sls", "channel_dissipation_rate",
           "powerlaw_tangent_maxwell", "composite_tangent_maxwell", "powerlaw_dissipation_potential",
           "powerlaw_integrated_modulus",
           "kk_storage_from_loss", "creep_function", "relaxation_function"]


def _adopt(obj, model, name):
    """Make `obj` (a subclass instance) carry the matrices/spectrum of a freshly built GSMModel."""
    obj.__dict__.update(model.__dict__)
    obj.name = name


# ============================================================================ 1. Kelvin-Voigt
class KelvinVoigtModel(StandardLinearSolid):
    """
    Kelvin-Voigt solid (spring G || dashpot eta). Published form (T25 Fig. 2 p. 9, text pp. 9-10):
        J*(w) = 1/(G + i w eta) = (G - i w eta)/(G^2 + w^2 eta^2),   J(t) = (1/G)(1 - e^{-t/tau_KV}),
        M*(w) = G + i w eta,   Q^-1 = w tau_KV,   tau_KV = eta/G.
    GSM status: finite but DEGENERATE. Its potentials Psi = 1/2 G eps^2, Phi = 1/2 eta epsdot^2 put the dissipation
    on the observable rate itself (a == eps), so there is no instantaneous elasticity (C_u = infinity) and
    the relaxation modulus contains eta delta(t). No finite (K, H, B, C_u) represents it exactly. It is the
    k1 -> infinity limit of the standard linear solid
        Psi = 1/2 k1 (eps - a)^2 + 1/2 G a^2,  Phi = 1/2 eta adot^2   (K = k1 + G, H = eta, B = -k1, C_u = k1),
        J*(w) = 1/k1 + 1/(G + i w eta),
    which is what this class builds, with k1 = stiffness_ratio * G (default 1e12). The relative error of
    J*(w) is |J_U / J_KV| = sqrt(1 + (w tau_KV)^2)/stiffness_ratio, so the GSM compliance is the KV body to
    <1e-8 for w tau_KV < 1e4 with the default; the loss tangent (sensitive to the storage part only) has
    relative error (w tau_KV)^2/stiffness_ratio. Exact closed forms: `compliance_analytical` (J_U = 0), `modulus_analytical`.
    As T25 note, a KV body alone is unusable for tides, but it is the retardation element of every Burgers chain
    (one mode of GSMModel.from_retardation).
    """

    def __init__(self, G: float, eta: float, stiffness_ratio: float = 1e12):
        super().__init__(k1=stiffness_ratio * G, k2=G, eta=eta)
        self.name = "KelvinVoigt(SLS limit)"
        self.G, self.eta_KV, self.stiffness_ratio = float(G), float(eta), float(stiffness_ratio)
        self.tau_KV = self.eta_KV / self.G
        # C_relax exactly (k1 k2/(k1+k2)), not C_u - Delta: that difference cancels ~12 digits for k1/k2 = 1e12
        self.C_relax = self.k1 * self.k2 / (self.k1 + self.k2)
        # exact Gibbs (creep) spectrum, used by creep_function: J_U = 1/k1, one Kelvin mode (1/G, eta/G)
        self.J_U, self.dJ_ret, self.tau_ret, self.eta_ss = 1.0 / self.k1, np.array([1.0 / G]), \
            np.array([self.tau_KV]), np.inf

    def compliance_analytical(self, omega):
        """Exact KV compliance J*(w) = 1/(G + i w eta) (T25 Fig. 2)."""
        return 1.0 / (self.G + 1j * np.asarray(omega, float) * self.eta_KV)

    def modulus_analytical(self, omega):
        """Exact KV modulus M*(w) = G + i w eta (no instantaneous elasticity)."""
        return self.G + 1j * np.asarray(omega, float) * self.eta_KV

    def creep_analytical(self, t):
        """J(t) = (1/G)(1 - exp(-t/tau_KV))."""
        return -np.expm1(-np.asarray(t, float) / self.tau_KV) / self.G

    def Qinv_analytical(self, omega):
        """Q^-1 = w tau_KV."""
        return np.asarray(omega, float) * self.tau_KV


# ============================================================================ 2. Andrade (compliance form)
def andrade_chain(beta, alpha, tau_min=1e-12, tau_max=1e16, per_decade=10, tails=True):
    """
    Exact retardation spectrum of the Andrade element beta Gamma(1+alpha) (i w)^{-alpha} as a Burgers chain.

    Mellin identity: int_0^inf tau^{alpha-1}/(1 + i w tau) d tau = pi (i w)^{-alpha} / sin(alpha pi), hence the
    density per d ln tau is  L(tau) = C tau^alpha,  C = beta Gamma(1+alpha) sin(alpha pi)/pi  (Stieltjes; T25 p. 10:
    "an infinite number of springs and pistons in series"). It is sampled on a uniform ln tau grid with FULL
    weights h (a window of an infinite uniform grid: for this analytic integrand the infinite trapezoid sum
    converges geometrically, error ~ exp(-pi^2/h)). With tails=True the two semi-infinite remainders of that grid
    are summed in closed form (geometric series):
      * modes below tau_min: one Kelvin mode carrying their total compliance W and first moment (placed at the
        weighted mean time)  -> error O((w tau_min)^{2+alpha});
      * modes above tau_max: they act as dashpots in parallel, 1/eta_tail = sum dJ_n/tau_n  -> error
        O((w tau_max)^{alpha-2}). This makes J(t) linear for t >> tau_max (pure Andrade has J(t) ~ t^alpha).
    Returns (tau_n, dJ_n, inv_eta_tail).
    """
    C = beta * _gamma(1 + alpha) * np.sin(alpha * np.pi) / np.pi
    n = int(np.ceil(np.log10(tau_max / tau_min) * per_decade)) + 1
    u = np.linspace(np.log(tau_min), np.log(tau_max), n)
    h = u[1] - u[0]
    tau = np.exp(u)
    dJ = C * h * tau ** alpha
    inv_eta_tail = 0.0
    if tails:
        q0, q1 = np.exp(-alpha * h), np.exp(-(1 + alpha) * h)
        W = C * h * tau[0] ** alpha * q0 / (1 - q0)
        S1 = C * h * tau[0] ** (1 + alpha) * q1 / (1 - q1)
        tau = np.concatenate([[S1 / W], tau])
        dJ = np.concatenate([[W], dJ])
        p = np.exp((alpha - 1) * h)
        inv_eta_tail = C * h * np.exp((alpha - 1) * u[-1]) * p / (1 - p)
    return tau, dJ, inv_eta_tail


class AndradeCreepModel(LinearReadoutsMixin, GSMModel):
    """
    Maxwell-Andrade creep law in compliance form (T25 Fig. 2 p. 9, text p. 10; Efroimsky 2012):
        J(t)  = 1/G + beta t^alpha + t/eta,
        J*(w) = 1/G + beta Gamma(1+alpha) (i w)^{-alpha} + 1/(i w eta)       (eta = inf: pure Andrade).
    Parameters: G (unrelaxed shear modulus, T25's mu), beta [Pa^-1 s^-alpha], alpha (0 < alpha < 1; T25: 0.1-0.5),
    eta (steady viscosity). T25 Figs. 3-4 use alpha = 0.2-0.3 and beta = 1/(G tau_M^alpha).
    GSM status: exact INFINITE chain. (i w)^{-alpha} is a Stieltjes function with retardation density
    C tau^alpha per d ln tau (andrade_chain), so the model is a generalized Burgers chain with one Kelvin element
    per retardation time. The finite object here reproduces the closed form to < 1e-8 (relative) for
    w in [~1e3/tau_max, ~1e-3/tau_min] (tests/test_model_library.py). The RELAXATION spectrum is not a power law:
    for eta = inf it is the Mittag-Leffler spectrum (andrade_relaxation_function).
    Distinct from models.AndradeModel (a band-limited power law on the modulus/relaxation side).
    """

    def __init__(self, G: float, beta: float, alpha: float, eta: float = np.inf,
                 tau_min: float = 1e-12, tau_max: float = 1e16, per_decade: int = 10, tails: bool = True,
                 name: str = "AndradeCreep"):
        tau, dJ, inv_tail = andrade_chain(beta, alpha, tau_min, tau_max, per_decade, tails)
        inv_eta = (1.0 / eta if np.isfinite(eta) else 0.0) + inv_tail
        eta_ss = 1.0 / inv_eta if inv_eta > 0 else np.inf
        _adopt(self, GSMModel.from_retardation(1.0 / G, dJ, tau, eta_ss=eta_ss, name=name), name)
        self.G, self.beta, self.alpha, self.eta = float(G), float(beta), float(alpha), float(eta)
        self.eta_tail = 1.0 / inv_tail if inv_tail > 0 else np.inf
        self.tau_min, self.tau_max = float(tau_min), float(tau_max)

    # -- constructors for the published parametrisations
    @classmethod
    def from_efroimsky(cls, G, eta, alpha, zeta=1.0, **kw):
        """Efroimsky (2012) / Castillo-Rogez et al. (2011) / Rudge (2025, eq. 47) parametrisation
            J*(w) = J_U [1 + Gamma(1+alpha) (i w tau_A)^{-alpha} - i/(w tau_M)],  tau_M = eta/G,  tau_A = zeta tau_M,
        i.e. beta = J_U tau_A^{-alpha} = 1/(G (zeta tau_M)^alpha), so beta G tau_M^alpha = zeta^{-alpha}.
        T25's choice beta G tau_M^alpha = 1 (Figs. 3-4) is zeta = 1."""
        tau_M = eta / G
        beta = 1.0 / (G * (zeta * tau_M) ** alpha)
        m = cls(G, beta, alpha, eta=eta, **kw)
        m.zeta, m.tau_M, m.tau_A = float(zeta), float(tau_M), float(zeta * tau_M)
        return m

    @classmethod
    def from_tobie(cls, G, eta, alpha, beta_norm=1.0, **kw):
        """T25 parametrisation beta = beta_norm / (G tau_M^alpha) (T25 p. 10: beta_norm = 0.1-10; Figs. 3-4: 1).
        Equivalent to from_efroimsky with zeta = beta_norm^(-1/alpha)."""
        return cls.from_efroimsky(G, eta, alpha, zeta=beta_norm ** (-1.0 / alpha), **kw)

    @staticmethod
    def zeta_from_beta(beta, G, eta, alpha):
        """zeta = (beta G tau_M^alpha)^(-1/alpha)."""
        return (beta * G * (eta / G) ** alpha) ** (-1.0 / alpha)

    # -- published closed forms
    def compliance_analytical(self, omega):
        """J*(w) = 1/G + beta Gamma(1+alpha)(i w)^{-alpha} + 1/(i w eta)."""
        w = np.asarray(omega, float)
        J = 1.0 / self.G + self.beta * _gamma(1 + self.alpha) * (1j * w) ** (-self.alpha)
        return J + (1.0 / (1j * w * self.eta) if np.isfinite(self.eta) else 0.0)

    def creep_analytical(self, t):
        """J(t) = 1/G + beta t^alpha + t/eta."""
        t = np.asarray(t, float)
        return 1.0 / self.G + self.beta * t ** self.alpha + (t / self.eta if np.isfinite(self.eta) else 0.0)


def andrade_relaxation_function(t, G, beta, alpha):
    """
    Exact relaxation modulus of PURE Andrade (eta = inf), J(t) = 1/G + beta t^alpha:
        s J~(s) = 1/G + c/G s^{-alpha},  c = beta Gamma(1+alpha) G
        =>  G(t) = G E_alpha(-c t^alpha)     (Mittag-Leffler),
    evaluated through its completely-monotone (relaxation-spectrum) representation
        E_alpha(-c t^alpha) = int_0^inf e^{-r t} K(r) dr,
        K(r) = (c/pi) r^{alpha-1} sin(alpha pi) / (r^{2 alpha} + 2 c r^alpha cos(alpha pi) + c^2).
    K(r) is the exact continuous relaxation spectrum: NOT a power law (it is ~ r^{alpha-1} for r^alpha << c and
    ~ r^{-alpha-1} for r^alpha >> c). Independent check of the GSM chain's relaxation spectrum."""
    t = np.atleast_1d(np.asarray(t, float))
    c = beta * _gamma(1 + alpha) * G
    sa, ca = np.sin(alpha * np.pi), np.cos(alpha * np.pi)
    xc = np.log(c) / alpha                                     # ln r at the spectrum's knee

    def K_lnr(x, ti):                                          # integrand in x = ln r
        r_a = np.exp(alpha * x)
        return c / np.pi * r_a * sa / (r_a ** 2 + 2 * c * r_a * ca + c * c) * np.exp(-np.exp(x) * ti)

    out = np.empty_like(t)
    for i, ti in enumerate(t):
        lo, hi = xc - 120.0 / alpha, min(xc + 120.0 / alpha, np.log(60.0 / ti) if ti > 0 else xc + 120 / alpha)
        pts = [p for p in (xc, -np.log(ti) if ti > 0 else xc) if lo < p < hi]
        out[i] = quad(K_lnr, lo, hi, args=(ti,), points=sorted(set(pts)), limit=800,
                      epsabs=0, epsrel=1e-12)[0]
    return G * out


def pseudo_andrade_maxwell(model, omega0, branch="high"):
    """
    'Pseudo-Andrade' effective Maxwell body (T25 p. 6 and Fig. 10, after Soucek et al. 2019): the Maxwell
    viscosity eta_eff that gives the SAME loss modulus Im M(omega0) as `model` at the single forcing frequency
    omega0, with the same G = C_u. Solving G^2 w eta/(G^2 + w^2 eta^2) = M''(omega0) for x = w eta/G:
        x^2 - (G/M'') x + 1 = 0,   'high' root = cold (solid-like) branch, 'low' = hot branch.
    NOT a GSM of Andrade: it is a different GSM for each omega0. It matches the dissipation rate at omega0 only;
    its storage modulus, its response at other frequencies and its creep/relaxation (no transient memory) are
    wrong. A solution always exists: any GSM has M'' = sum Delta_n w tau_n/(1 + w^2 tau_n^2) <= C_u/2, the Maxwell
    loss maximum (the ValueError guard only catches a model whose C_u is not its unrelaxed modulus).
    Returns a MaxwellModel."""
    Mpp = float(np.imag(model.complex_modulus(np.array([omega0])))[0])
    G = float(model.C_u)
    r = G / Mpp
    if r < 2.0:
        raise ValueError("target loss exceeds the Maxwell maximum G/2: no pseudo-Andrade viscosity")
    x = 0.5 * (r + np.sqrt(r * r - 4.0)) if branch == "high" else 0.5 * (r - np.sqrt(r * r - 4.0))
    m = MaxwellModel(G, x * G / omega0)
    m.name, m.omega0 = f"pseudo-Andrade Maxwell (w0={omega0:.3g})", float(omega0)
    return m


# ============================================================================ 3. Sundberg-Cooper
class SundbergCooperModel(LinearReadoutsMixin, GSMModel):
    """
    Sundberg & Cooper (2010) composite: a Burgers body (Maxwell + one Kelvin-Voigt element for elastically
    accommodated grain-boundary sliding) in series with an Andrade element (T25 Fig. 2 p. 9, text pp. 10, 14):
        J*(w) = 1/G + 1/(G_SC + i w eta_SC) + beta Gamma(1+alpha)(i w)^{-alpha} + 1/(i w eta),
        J(t)  = 1/G + (1/G_SC)(1 - e^{-t/tau_SC}) + beta t^alpha + t/eta,   tau_SC = eta_SC/G_SC.
    (T25 write the KV term as (mu_SC - i w eta_SC)/(mu_SC^2 + w^2 eta_SC^2) = 1/(mu_SC + i w eta_SC).)
    GSM status: exact infinite chain = one Kelvin mode + the Andrade density + the Maxwell dashpot. Elements in
    series add compliances, so their retardation densities simply add (Gibbs form): the whole model is one
    GSMModel.from_retardation call. It inherits the Burgers secondary dissipation peak (T25 p. 15): the Kelvin
    mode reaches w tau_SC ~ 1. T25 Fig. 3 silicates: G = G_SC = 70 GPa, eta = 1e20 Pa s, eta_SC = 7e16 Pa s.
    """

    def __init__(self, G, eta, G_SC, eta_SC, alpha, beta, tau_min=1e-12, tau_max=1e16, per_decade=10,
                 tails=True, name="SundbergCooper"):
        tau, dJ, inv_tail = andrade_chain(beta, alpha, tau_min, tau_max, per_decade, tails)
        tau = np.concatenate([tau, [eta_SC / G_SC]])
        dJ = np.concatenate([dJ, [1.0 / G_SC]])
        inv_eta = (1.0 / eta if np.isfinite(eta) else 0.0) + inv_tail
        _adopt(self, GSMModel.from_retardation(1.0 / G, dJ, tau, eta_ss=1.0 / inv_eta if inv_eta > 0 else np.inf,
                                               name=name), name)
        self.G, self.eta, self.G_SC, self.eta_SC = float(G), float(eta), float(G_SC), float(eta_SC)
        self.alpha, self.beta = float(alpha), float(beta)
        self.tau_SC = self.eta_SC / self.G_SC

    def compliance_analytical(self, omega):
        """Closed form (T25 Fig. 2)."""
        w = np.asarray(omega, float)
        J = 1.0 / self.G + 1.0 / (self.G_SC + 1j * w * self.eta_SC) \
            + self.beta * _gamma(1 + self.alpha) * (1j * w) ** (-self.alpha)
        return J + (1.0 / (1j * w * self.eta) if np.isfinite(self.eta) else 0.0)

    def creep_analytical(self, t):
        """J(t) = 1/G + (1/G_SC)(1 - e^{-t/tau_SC}) + beta t^alpha + t/eta."""
        t = np.asarray(t, float)
        return (1.0 / self.G - np.expm1(-t / self.tau_SC) / self.G_SC + self.beta * t ** self.alpha
                + (t / self.eta if np.isfinite(self.eta) else 0.0))


# ============================================================================ 4. Cole (ice)
def cole_published_Jstar(omega, G, eta, dD=1.4e-9, alpha_g=0.53, tau_d=3300.0):
    """Cole & Durell (1995) dislocation compliance as printed in T25 eq. 14 (p. 10), s = ln(tau_d w):
        D~ = 1/G + dD [1 - (2/pi) arctan(e^{a s})] - i dD a/(e^{a s} + e^{-a s}) - i/(w eta),   a = alpha_g.
    Defaults are T25 Fig. 3 ice values (alpha_g = 0.53, tau_d = 3300 s, dD = 1.4e-9 Pa^-1; T25 call the width
    'alpha_d' in the text and 'alpha_g' in the equation). dD = Delta Omega b^2 / sigma_r."""
    w = np.asarray(omega, float)
    s = np.log(tau_d * w)
    a = alpha_g
    J1 = 1.0 / G + dD * (1.0 - 2.0 / np.pi * np.arctan(np.exp(a * s)))
    J2 = dD * a / (np.exp(a * s) + np.exp(-a * s))
    J = J1 - 1j * J2
    return J + (1.0 / (1j * w * eta) if np.isfinite(eta) else 0.0)


def cole_X(u, alpha_g=0.53):
    """Normalised retardation density behind T25 eq. 14, per d ln tau, u = ln(tau/tau_d):
        X(u) = (alpha_g/pi) sech(alpha_g u),   int X du = 1.
    The published J1 is exactly its narrow-kernel integral dD int_{-inf}^{-s} X du, and the published J2 is
    (pi/2) dD X(-s): the same 'narrow-kernel' pair as VBRc xfit_mxw / xfit_premelt."""
    return alpha_g / np.pi / np.cosh(alpha_g * np.asarray(u, float))


def fuoss_kirkwood_density(u, b=0.53):
    """Fuoss & Kirkwood (1941) distribution of ln tau whose EXACT Debye loss is (b/2) sech(b ln(w tau_0)):
        F(u) = (b/pi) cos(b pi/2) cosh(b u) / (cos^2(b pi/2) + sinh^2(b u)),   int F du = 1.
    T25 eq. 14's imaginary part is exactly this loss (with b = alpha_g), so reading eq. 14's J2 as exact fixes
    the density to F, and then the KK-consistent J1 differs from the printed one."""
    u = np.asarray(u, float)
    c = np.cos(b * np.pi / 2)
    return (b / np.pi) * c * np.cosh(b * u) / (c * c + np.sinh(b * u) ** 2)


class ColeModel(LinearReadoutsMixin, GSMModel):
    """
    Cole & Durell (1995) dislocation-relaxation model for ice (T25 eq. 14 p. 10; Fig. 3 params p. 11), as a GSM.
    Published form: `cole_published_Jstar`. GSM status: CLOSEST-ADMISSIBLE. The printed pair (J1, J2) is not a
    Kramers-Kronig pair: J1 is the narrow-kernel integral of the sech density X (cole_X), while J2 is the exact
    Fuoss-Kirkwood loss of a different density F. Three admissible readings (all exact infinite chains):
      mode="exact"      X read as a true retardation density (the inventory's 'exact spectrum'). J1 within
                        ~0.016 dD of the printed one; peak loss (w tau_d = 1) 0.216 dD vs the printed
                        alpha_g/2 = 0.265 dD, i.e. the published formula overstates the peak loss by ~23%.
      mode="fk"         the Fuoss-Kirkwood density F: J2 equals the printed J2 exactly; J1 then differs from
                        the printed J1 by up to ~0.03 dD.
      mode="calibrated" non-negative least squares for the retardation weights on the same grid, fitted to the
                        printed J1 and J2 (relative) over w tau_d in fit_window: the closest admissible model in
                        that norm (misfit stored as .calib_misfit, max relative in Q^-1).
    Chain: J_U = 1/G, dJ_n = dD * density(u_n) * h on u in [-decades, +decades] ln10 around tau_d, + eta.
    The density decays as e^{-alpha_g |u|}; decades = 19 leaves < 1e-10 dD outside the window.
    """

    def __init__(self, G=3.3e9, eta=1e14, dD=1.4e-9, alpha_g=0.53, tau_d=3300.0, mode="exact",
                 decades=19.0, per_decade=12, fit_window=(1e-6, 1e6)):
        n = int(np.ceil(2 * decades * per_decade)) + 1
        u = np.linspace(-decades * np.log(10), decades * np.log(10), n)
        h = u[1] - u[0]
        tau = tau_d * np.exp(u)
        if mode == "exact":
            dJ = dD * cole_X(u, alpha_g) * h
        elif mode == "fk":
            dJ = dD * fuoss_kirkwood_density(u, alpha_g) * h
        elif mode == "calibrated":
            from scipy.optimize import nnls
            x = np.logspace(np.log10(fit_window[0]), np.log10(fit_window[1]), 300)     # w tau_d
            w = x / tau_d
            Jp = cole_published_Jstar(w, G, np.inf, dD, alpha_g, tau_d)                  # anelastic + J_U
            sel = (tau >= 1e-2 * fit_window[0] * tau_d) & (tau <= 1e2 * fit_window[1] * tau_d)
            u, tau = u[sel], tau[sel]
            kern = 1.0 / (1.0 + 1j * w[:, None] * tau[None, :])
            s1, s2 = 1.0 / np.abs(Jp.real), 1.0 / np.abs(Jp.imag)
            A = np.vstack([kern.real * s1[:, None], kern.imag * s2[:, None]])
            b = np.concatenate([(Jp.real - 1.0 / G) * s1, Jp.imag * s2])
            dJ, _ = nnls(A, b, maxiter=50 * tau.size)
        else:
            raise ValueError("mode must be 'exact', 'fk' or 'calibrated'")
        keep = dJ > 0
        _adopt(self, GSMModel.from_retardation(1.0 / G, dJ[keep], tau[keep], eta_ss=eta, name=f"Cole({mode})"),
               f"Cole({mode})")
        self.G, self.eta, self.dD, self.alpha_g, self.tau_d, self.mode = G, eta, dD, alpha_g, tau_d, mode
        if mode == "calibrated":
            wq = x / tau_d
            q_p = -np.imag(cole_published_Jstar(wq, G, eta, dD, alpha_g, tau_d)) / \
                np.real(cole_published_Jstar(wq, G, eta, dD, alpha_g, tau_d))
            self.calib_misfit = float(np.max(np.abs(self.Qinv(wq) / q_p - 1)))

    def compliance_published(self, omega):
        """T25 eq. 14 with this object's parameters."""
        return cole_published_Jstar(omega, self.G, self.eta, self.dD, self.alpha_g, self.tau_d)

    def loss_peak(self):
        """(published, this GSM) anelastic loss compliance J2 at w tau_d = 1, in units of dD."""
        w = np.array([1.0 / self.tau_d])
        J = self.compliance(w)[0] - (1.0 / (1j * w[0] * self.eta) if np.isfinite(self.eta) else 0.0)
        return self.alpha_g / 2.0, float(-J.imag / self.dD)


# ============================================================================ 5. bulk + shear: isotropic GSM
def bulk_maxwell(K, zeta):
    """Bulk Maxwell (T25 eqs. 15, 19): K~(w) = (K w^2 zeta^2 + i K^2 w zeta)/(K^2 + w^2 zeta^2).
    GSM: Psi = 1/2 K (theta - a)^2, Phi = 1/2 zeta adot^2 (theta = volumetric strain): an exact finite GSM, but a
    bulk FLUID: K(w -> 0) = 0, i.e. it relaxes ALL volumetric stiffness and a sustained pressure compacts it
    without limit. Physically admissible for a solid only above the rheological critical melt fraction; use
    bulk_sls below it."""
    m = MaxwellModel(K, zeta)
    m.name = "BulkMaxwell"
    return m


def bulk_sls(K_U, K_R, tau):
    """Bulk standard linear solid: unrelaxed K_U, relaxed K_R > 0, relaxation time tau:
        K~(w) = K_U - (K_U - K_R)/(1 + i w tau).
    GSM: StandardLinearSolid(k1 = K_U, k2 = K_U K_R/(K_U - K_R), eta = tau (k1 + k2)) -- exact, N = 1. This is
    the admissible solid choice for bulk relaxation (e.g. melt-squirt/phase-change relaxation of a mush)."""
    if not 0 < K_R < K_U:
        raise ValueError("need 0 < K_R < K_U")
    k2 = K_U * K_R / (K_U - K_R)
    m = StandardLinearSolid(K_U, k2, tau * (K_U + k2))
    m.name = "BulkSLS"
    return m


def channel_dissipation_rate(model, omega, amp):
    """Time-averaged dissipation rate computed from the POTENTIALS of one GSM (one mode of deformation, shear or
    bulk) driven by a harmonic strain x(t) = Re(amp e^{i w t}): the internal variables obey (i w H + K) a~ = -B amp and
        <D> = <adot^T H adot> = 1/2 w^2 a~^H H a~   (D the dissipation rate).
    By the second law in steady state this equals the work input (w/2) M''(w) |amp|^2."""
    a = np.linalg.solve(1j * omega * model.H + model.K, -model.B * amp)
    return 0.5 * omega ** 2 * float(np.real(np.conj(a) @ model.H @ a))


class IsotropicGSM:
    """
    Isotropic linear GSM = a shear GSM (deviatoric deformation, modulus G~) + a bulk GSM (volumetric deformation, K~),
    uncoupled for an isotropic material: Psi = Psi_G(e, a_G) + Psi_K(theta, a_K), Phi = Phi_G + Phi_K. Each mode of
    deformation is its own Prony series. T25 eqs. 15-17: sigma~ = lambda~ tr(eps~) I + 2 G~ eps~,
    lambda~ = K~ - (2/3) G~.
    `dissipation_rate` is T25 eq. 20,
        h = w Im(G~) (eps~:eps~* - |tr eps~|^2/3) + (w/2) Im(K~) |tr eps~|^2,
    and `dissipation_from_potentials` computes the same quantity as the time-averaged adot^T H adot of the shear and
    bulk GSMs (deviatoric amplitude sqrt(2 e:e*), volumetric amplitude |tr eps|): eq. 20 is exactly the dissipation
    rate D = 2 Phi averaged over a cycle.
    """

    def __init__(self, shear: GSMModel, bulk: GSMModel):
        self.shear, self.bulk = shear, bulk

    def G(self, omega):
        """Complex shear modulus G~(w)."""
        return self.shear.complex_modulus(np.atleast_1d(np.asarray(omega, float)))

    def K(self, omega):
        """Complex bulk modulus K~(w)."""
        return self.bulk.complex_modulus(np.atleast_1d(np.asarray(omega, float)))

    def lame(self, omega):
        """lambda~(w) = K~ - (2/3) G~ (T25 eq. 17)."""
        return self.K(omega) - 2.0 / 3.0 * self.G(omega)

    def P_modulus(self, omega):
        """Complex P-wave modulus K~ + (4/3) G~."""
        return self.K(omega) + 4.0 / 3.0 * self.G(omega)

    def Qinv(self, omega):
        """dict of Q_S^-1, Q_K^-1, Q_P^-1 (loss tangents of G~, K~, K~ + 4G~/3)."""
        q = lambda M: np.imag(M) / np.real(M)               # noqa: E731
        return {"S": q(self.G(omega)), "K": q(self.K(omega)), "P": q(self.P_modulus(omega))}

    def velocities(self, omega, rho):
        """Phase velocities V_S, V_P [m/s] (1/Re(1/sqrt(M/rho)))."""
        v = lambda M: 1.0 / np.real(1.0 / np.sqrt(M / rho))  # noqa: E731
        return v(self.G(omega)), v(self.P_modulus(omega))

    def dissipation_rate(self, omega, eps):
        """T25 eq. 20 for a complex strain-amplitude tensor eps (3x3)."""
        eps = np.asarray(eps, complex)
        tr = np.trace(eps)
        dev2 = float(np.real(np.sum(eps * np.conj(eps)))) - abs(tr) ** 2 / 3.0
        Gw, Kw = self.G(omega)[0], self.K(omega)[0]
        return omega * Gw.imag * dev2 + 0.5 * omega * Kw.imag * abs(tr) ** 2

    def dissipation_from_potentials(self, omega, eps):
        """Same quantity from the H, K, B of the shear and bulk GSMs (channel_dissipation_rate)."""
        eps = np.asarray(eps, complex)
        tr = np.trace(eps)
        dev2 = float(np.real(np.sum(eps * np.conj(eps)))) - abs(tr) ** 2 / 3.0
        return (channel_dissipation_rate(self.shear, omega, np.sqrt(2.0 * dev2))
                + channel_dissipation_rate(self.bulk, omega, abs(tr)))


# ============================================================================ 6. power-law tangent
def powerlaw_dissipation_potential(adot, A, n):
    """Dissipation potential of power-law creep edot = A sigma^n (Glen / dislocation creep):
        Phi(adot) = n/(n+1) A^{-1/n} |adot|^{1+1/n},   sigma = dPhi/dadot = (adot/A)^{1/n}.
    Returns (Phi, dPhi/dadot, d2Phi/dadot2). The Hessian at the bias rate adot_0 = A sigma_0^n is
        H_tan = d2Phi/dadot2 = (1/n) A^{-1/n} adot_0^{1/n - 1} = sigma_0/(n adot_0) = eta_sec/n."""
    adot = np.asarray(adot, float)
    D = n / (n + 1.0) * A ** (-1.0 / n) * np.abs(adot) ** (1.0 + 1.0 / n)
    dD = np.sign(adot) * (np.abs(adot) / A) ** (1.0 / n)
    d2D = (1.0 / n) * A ** (-1.0 / n) * np.abs(adot) ** (1.0 / n - 1.0)
    return D, dD, d2D


def powerlaw_tangent_maxwell(G, A, n, sigma0):
    """Tangent linearisation of a Maxwell body with power-law creep (spring G + dashpot edot = A sigma^n) about a
    bias stress sigma0 (e.g. tidal loading on a convective stress). Small perturbations obey a LINEAR Maxwell
    GSM with the tangent viscosity
        eta_tan = d sigma/d edot = sigma0/(n edot0) = eta_sec/n,   edot0 = A sigma0^n,  eta_sec = sigma0/edot0,
    so the tangent Maxwell time is n times shorter than the secant one. The nonlinear model itself is a GSM with
    the non-quadratic Phi of `powerlaw_dissipation_potential` (gsmq.dislocation for the full nonlinear case).
    Returns a MaxwellModel with attributes eta_tan, eta_sec, edot0, n."""
    edot0 = A * sigma0 ** n
    eta_sec = sigma0 / edot0
    eta_tan = _tangent_from_dual_potential(lambda s: A * s ** (n + 1) / (n + 1), G, sigma0)
    m = MaxwellModel(G, eta_tan)
    m.name = f"power-law tangent Maxwell (n={n:g})"
    m.eta_tan, m.eta_sec, m.edot0, m.n_exp, m.sigma0 = eta_tan, eta_sec, edot0, float(n), float(sigma0)
    return m


def powerlaw_integrated_modulus(omega, G, A, n, sigma0, tau_tan, strain_amp=1e-9):
    """Small-amplitude complex modulus of the NONLINEAR power-law Maxwell body about the bias sigma0, by direct time
    integration (independent check of `powerlaw_tangent_maxwell`). The stress perturbation s obeys
        ds/dt = G d w cos(w t) - G A ((sigma0 + s)^n - sigma0^n)      (imposed strain d sin(w t), d = strain_amp)
    integrated with LSODA (rtol 1e-10, atol 1e-10 G d) from rest over t0 = max(30 tau_tan, 4 periods); a sine/cosine
    least-squares fit over the next three periods (900 samples) gives M* = (c_sin + i c_cos)/d.
    tau_tan: tangent Maxwell time eta_tan/G (sets the transient). omega: scalar angular frequency [rad/s]."""
    import math
    from scipy.integrate import solve_ivp
    wv, d = omega, strain_amp
    rhs = lambda tt, s_: [G * d * wv * math.cos(wv * tt) - G * A * ((sigma0 + s_[0]) ** n - sigma0 ** n)]  # noqa: E731
    Tp = 2 * math.pi / wv; t0 = max(30 * tau_tan, 4 * Tp)
    tg = np.linspace(t0, t0 + 3 * Tp, 900)
    sol = solve_ivp(rhs, (0, tg[-1]), [0.0], t_eval=tg, rtol=1e-10, atol=1e-10 * G * d, method="LSODA")
    X = np.column_stack([np.sin(wv * tg), np.cos(wv * tg)])
    cs, cc = np.linalg.lstsq(X, sol.y[0], rcond=None)[0]
    return (cs + 1j * cc) / d


def composite_tangent_maxwell(G, eta_diff, A, n, sigma0):
    """Composite (diffusion + dislocation in series) creep edot = sigma/eta_diff + A sigma^n, linearised about
    sigma0: 1/eta_tan = 1/eta_diff + n A sigma0^(n-1). Returns a MaxwellModel (attributes eta_tan, eta_sec)."""
    edot0 = sigma0 / eta_diff + A * sigma0 ** n
    # series creep mechanisms: their dual potentials add, Phi* = sigma^2/(2 eta_diff) + A sigma^(n+1)/(n+1)
    eta_tan = _tangent_from_dual_potential(lambda s: s ** 2 / (2 * eta_diff) + A * s ** (n + 1) / (n + 1), G, sigma0)
    m = MaxwellModel(G, eta_tan)
    m.name = "composite tangent Maxwell"
    m.eta_tan, m.eta_sec, m.edot0, m.sigma0 = eta_tan, sigma0 / edot0, edot0, float(sigma0)
    return m


def _tangent_from_dual_potential(Omega_star, G, sigma0):
    """Tangent viscosity 1/eta_tan = d^2 Phi*/d sigma^2 at sigma0, obtained symbolically from the dual
    dissipation potential Phi*(sigma) (argument `Omega_star`; flow law edot = d Phi*/d sigma) by `gsmq.linearise`."""
    import sympy as sp
    from .linearise import SymbolicRateModel
    s = sp.symbols("sigma", positive=True)
    return SymbolicRateModel(s, [], sp.diff(Omega_star(s), s), [], G).tangent_viscosity(sigma0)


# ============================================================================ causality check
def kk_storage_from_loss(J2_fun, omega, J_inf, lnw_range=(-120.0, 120.0)):
    """Kramers-Kronig prediction of the storage compliance from the loss compliance (no steady-flow term):
        J1(w) = J_inf + (2/pi) int_0^inf [x J2(x) - w J2(w)] / (x^2 - w^2) dx
    (subtracted form, since PV int_0^inf dx/(x^2 - w^2) = 0; integrand regular at x = w), evaluated in ln x.
    A causal (admissible) response satisfies J1 = the returned value; a narrow-kernel pair does not."""
    omega = np.atleast_1d(np.asarray(omega, float))
    out = np.empty_like(omega)
    for i, w in enumerate(omega):
        J2w = float(J2_fun(np.array([w]))[0])

        def f(y):
            x = np.exp(y)
            if abs(x - w) < 1e-9 * w:
                x = w * (1 + 1e-9)
            return (x * float(J2_fun(np.array([x]))[0]) - w * J2w) / (x * x - w * w) * x

        lw = np.log(w)
        lo, hi = lw + lnw_range[0], lw + lnw_range[1]
        val = quad(f, lo, lw, limit=800, epsabs=0, epsrel=1e-11)[0] + quad(f, lw, hi, limit=800, epsabs=0,
                                                                            epsrel=1e-11)[0]
        out[i] = J_inf + 2.0 / np.pi * val
    return out
