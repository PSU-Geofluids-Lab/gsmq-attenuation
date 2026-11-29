"""
gsmq.models: standard rheological models as Generalized Standard Materials.

Each model maps to the verified GSM forms (Paper I and docs/models/). Where a model has a known
diagonal Debye spectrum (Andrade, squirt, extended Burgers), it is built via
GSMModel.from_spectrum so the stored matrices are the *consistent* canonical ones.
Maxwell, SLS and Burgers use their exact small matrices and the real GEP.
"""
from __future__ import annotations
import numpy as np
from .core import GSMModel

__all__ = ["MaxwellModel", "StandardLinearSolid", "BurgersModel",
           "AndradeModel", "ExtendedBurgersModel", "SquirtFlowModel", "MesoscopicFlowModel",
           "LinearReadoutsMixin", "creep_function", "relaxation_function"]


# ---------------------------------------------------------------- time-domain response functions (any GSM)
def _gibbs_spectrum(m):
    """(J_U, dJ_n, tau_ret_n, eta_ss) of a GSM: the stored input spectrum for chains built with
    GSMModel.from_retardation (exact), otherwise the Gibbs dual from GSMModel.retardation_spectrum."""
    if hasattr(m, "dJ_ret"):
        return m.J_U, np.asarray(m.dJ_ret, float), np.asarray(m.tau_ret, float), m.eta_ss
    tr, dJ, eta = m.retardation_spectrum()
    return 1.0 / m.C_u, np.asarray(dJ, float), np.asarray(tr, float), eta


def creep_function(model, t):
    """Creep compliance J(t) (strain for a unit stress step at t=0) from the Gibbs spectrum:
        J(t) = J_U + sum_n dJ_n (1 - exp(-t/tau_ret,n)) + t/eta_ss.
    Exact for any GSM (the retardation spectrum is the Gibbs dual of the relaxation spectrum)."""
    t = np.atleast_1d(np.asarray(t, float))
    J_U, dJ, tr, eta = _gibbs_spectrum(model)
    J = J_U + np.sum(dJ[:, None] * -np.expm1(-t[None, :] / tr[:, None]), axis=0)
    if np.isfinite(eta):
        J = J + t / eta
    return J


def relaxation_function(model, t):
    """Relaxation modulus G(t) (stress for a unit strain step at t=0) from the Prony spectrum:
        G(t) = C_relax + sum_n Delta_n exp(-t/tau_n),   G(0) = C_u."""
    t = np.atleast_1d(np.asarray(t, float))
    return model.C_relax + np.sum(model.Delta_n[:, None] * np.exp(-t[None, :] / model.tau_n[:, None]), axis=0)


class LinearReadoutsMixin:
    """Response functions shared by every linear model of the library: creep J(t), relaxation G(t), complex
    compliance J*(w) (= 1/M*, convention e^{+i w t}, J* = J1 - i J2 with J2 > 0)."""

    def creep_function(self, t):
        """Creep compliance J(t) = J_U + sum dJ_n (1 - e^{-t/tau_ret,n}) + t/eta_ss."""
        return creep_function(self, t)

    def relaxation_function(self, t):
        """Relaxation modulus G(t) = C_relax + sum Delta_n e^{-t/tau_n}."""
        return relaxation_function(self, t)

    def complex_compliance(self, omega):
        """Complex compliance J*(w) = 1/M*(w)."""
        return self.compliance(omega)


class MaxwellModel(LinearReadoutsMixin, GSMModel):
    """Maxwell body (spring k in series with dashpot eta).
    Potentials: Psi = 1/2 k (eps - a)^2,  Phi = 1/2 eta adot^2  (a = dashpot strain), so
    K=[k], H=[eta], B=[-k], C_u=k  =>  tau=eta/k, C_relax=0, Q^-1=1/(w tau).
    Published forms (Tobie et al. 2025, Space Sci. Rev. 221:6, Fig. 2 p. 9 and eq. 18 p. 16, with mu=k):
        J*(w) = 1/k - i/(w eta),   J(t) = 1/k + t/eta,   G(t) = k exp(-t k/eta),
        M*(w) = (k w^2 eta^2 + i k^2 w eta)/(k^2 + w^2 eta^2).
    GSM status: exact finite GSM (N = 1). The same class is the bulk Maxwell of T25 eq. 19 (k=K, eta=zeta)."""
    def __init__(self, k: float, eta: float):
        super().__init__([[k]], [[eta]], [-k], C_u=k, name="Maxwell")
        self.k, self.eta = float(k), float(eta)

    def Qinv_analytical(self, omega):
        """Closed-form Maxwell Q^-1 = 1/(w tau) (reference for the GEP solution)."""
        return 1.0 / (np.asarray(omega, float) * (self.eta / self.k))

    def compliance_analytical(self, omega):
        """J*(w) = 1/k + 1/(i w eta)  (T25 Fig. 2)."""
        w = np.asarray(omega, float)
        return 1.0 / self.k + 1.0 / (1j * w * self.eta)

    def modulus_analytical(self, omega):
        """M*(w) = (k w^2 eta^2 + i k^2 w eta)/(k^2 + w^2 eta^2)  (T25 eq. 18; eq. 19 for bulk)."""
        w = np.asarray(omega, float)
        k, e = self.k, self.eta
        return (k * w ** 2 * e ** 2 + 1j * k ** 2 * w * e) / (k ** 2 + w ** 2 * e ** 2)

    def creep_analytical(self, t):
        """J(t) = 1/k + t/eta."""
        return 1.0 / self.k + np.asarray(t, float) / self.eta

    def relaxation_analytical(self, t):
        """G(t) = k exp(-t k/eta)."""
        return self.k * np.exp(-np.asarray(t, float) * self.k / self.eta)


class StandardLinearSolid(LinearReadoutsMixin, GSMModel):
    """Zener/SLS (SI eq:SLS_Psi/eq:SLS_matrices): Psi = 1/2 k1 (eps-a)^2 + 1/2 k2 a^2, so
    C_u=k1, K=k1+k2, H=eta, B=-k1  =>  C_relax = k1 k2/(k1+k2), Delta = k1^2/(k1+k2),
    tau = eta/(k1+k2). The TRUE loss-tangent peak is Delta/(2 sqrt(C_r(C_r+Delta)))
    (eq:SLS_Q_peak); the value at omega*tau=1 is Delta/(2 C_r + Delta)."""
    def __init__(self, k1: float, k2: float, eta: float):
        super().__init__([[k1 + k2]], [[eta]], [-k1], C_u=k1, name="StandardLinearSolid")
        self.k1, self.k2, self.eta = float(k1), float(k2), float(eta)

    def Qinv_peak_analytical(self) -> float:
        """True loss-tangent maximum Q^-1_peak = Delta/(2 sqrt(C_r (C_r+Delta)))  [SI eq:SLS_Q_peak]."""
        Delta = self.Delta_n.sum()
        return Delta / (2.0 * np.sqrt(self.C_relax * (self.C_relax + Delta)))

    def Qinv_at_omega_tau_unity(self) -> float:
        """Value at omega*tau=1 (often quoted as the 'peak'): Delta/(2 C_r + Delta)."""
        Delta = self.Delta_n.sum()
        return Delta / (2.0 * self.C_relax + Delta)

    def compliance_analytical(self, omega):
        """Kelvin form J*(w) = 1/k1 + 1/(k2 + i w eta)  (spring k1 in series with a Kelvin-Voigt
        element k2 || eta; Nowick & Berry 1972)."""
        w = np.asarray(omega, float)
        return 1.0 / self.k1 + 1.0 / (self.k2 + 1j * w * self.eta)

    def creep_analytical(self, t):
        """J(t) = 1/k1 + (1/k2)(1 - exp(-t k2/eta))  (retardation time eta/k2)."""
        t = np.asarray(t, float)
        return 1.0 / self.k1 - np.expm1(-t * self.k2 / self.eta) / self.k2

    def relaxation_analytical(self, t):
        """G(t) = C_r + Delta exp(-t/tau),  C_r = k1 k2/(k1+k2), Delta = k1^2/(k1+k2), tau = eta/(k1+k2)."""
        t = np.asarray(t, float)
        k1, k2 = self.k1, self.k2
        return k1 * k2 / (k1 + k2) + k1 ** 2 / (k1 + k2) * np.exp(-t * (k1 + k2) / self.eta)


class BurgersModel(LinearReadoutsMixin, GSMModel):
    """
    Burgers body: Maxwell element (spring k_M, dashpot eta_M) in series with a Kelvin-Voigt
    element (spring k_K parallel to dashpot eta_K). Internal variables are the physical
    dashpot strains a = (e_M, e_K):
        Psi = 1/2 k_M (eps - e_M - e_K)^2 + 1/2 k_K e_K^2,
        Phi = 1/2 eta_M edot_M^2 + 1/2 eta_K edot_K^2,
    so  K = [[k_M, k_M], [k_M, k_M + k_K]],  H = diag(eta_M, eta_K),  B = (-k_M, -k_M),
        C_u = k_M,  C_relax = 0 (the Maxwell dashpot flows).
    Closed-form creep compliance (independent check, `compliance_analytical`):
        J*(w) = 1/k_M + 1/(i w eta_M) + 1/(k_K + i w eta_K).
    (The v1 form H = eta*I in the (e_M+e_K, e_M) coordinates forced a coupled, non-physical
    dissipation; it is not a Burgers body with independent dashpots.)
    """
    def __init__(self, k_M: float, k_K: float, eta_M: float, eta_K: float):
        K = np.array([[k_M, k_M], [k_M, k_M + k_K]], float)
        H = np.diag([float(eta_M), float(eta_K)])
        B = np.array([-k_M, -k_M], float)
        super().__init__(K, H, B, C_u=k_M, name="Burgers")
        self.k_M, self.k_K = float(k_M), float(k_K)
        self.eta_M, self.eta_K = float(eta_M), float(eta_K)

    def compliance_analytical(self, omega):
        """Closed-form Burgers compliance J* = 1/k_M + 1/(i w eta_M) + 1/(k_K + i w eta_K)."""
        w = np.asarray(omega, float)
        return 1.0 / self.k_M + 1.0 / (1j * w * self.eta_M) + 1.0 / (self.k_K + 1j * w * self.eta_K)

    def modulus_analytical(self, omega):
        """Closed-form Burgers modulus 1/J* (reference for the GEP solution)."""
        return 1.0 / self.compliance_analytical(omega)

    def creep_analytical(self, t):
        """J(t) = 1/k_M + t/eta_M + (1/k_K)(1 - exp(-t k_K/eta_K))  (T25 Fig. 2, mu_B = k_K, eta_B = eta_K)."""
        t = np.asarray(t, float)
        return 1.0 / self.k_M + t / self.eta_M - np.expm1(-t * self.k_K / self.eta_K) / self.k_K

    def relaxation_spectrum_analytical(self):
        """Closed-form 2x2 GEP. The relaxation rates are the roots of J(-lambda) = 0,
            eta_M eta_K lambda^2 - (eta_M k_K + k_M eta_K + k_M eta_M) lambda + k_M k_K = 0,
        and the strengths are the residues Delta_i = -1/(lambda_i J'(-lambda_i)) with
        J'(s) = -1/(s^2 eta_M) - eta_K/(k_K + s eta_K)^2; Delta_1 + Delta_2 = k_M (C_relax = 0).
        Returns (tau_n, Delta_n) sorted by tau. The slow mode is the Maxwell flow; the fast mode is the
        transient that makes T25's secondary dissipation peak (p. 15) when w tau_fast ~ 1."""
        kM, kK, eM, eK = self.k_M, self.k_K, self.eta_M, self.eta_K
        a, b, c = eM * eK, -(eM * kK + kM * eK + kM * eM), kM * kK
        disc = np.sqrt(b * b - 4 * a * c)
        lam = np.array([(-b - disc) / (2 * a), 2 * c / (-b - disc)])      # stable forms of both roots
        dJ = lambda s: -1.0 / (s ** 2 * eM) - eK / (kK + s * eK) ** 2    # noqa: E731
        Delta = np.array([-1.0 / (l * dJ(-l)) for l in lam])
        tau = 1.0 / lam
        o = np.argsort(tau)
        return tau[o], Delta[o]

    def relaxation_analytical(self, t):
        """G(t) = sum_i Delta_i exp(-lambda_i t) from `relaxation_spectrum_analytical`."""
        t = np.atleast_1d(np.asarray(t, float))
        tau, D = self.relaxation_spectrum_analytical()
        return np.sum(D[:, None] * np.exp(-t[None, :] / tau[:, None]), axis=0)


def _andrade_spectrum(C_u, C_relax, alpha, tau_min, tau_max, N):
    """
    Discrete tau^{+alpha} Andrade spectrum on a log grid (PAPER convention, §2.7):
        density per log-interval  Delta(tau) = D0 tau^{alpha}
        => Delta_n = D0 tau_n^{alpha} dln(tau),  normalized so sum = C_u - C_relax.
    Returns (tau_n, Delta_n).  (Contrast with the old code's tau^{1-alpha}; see CODE_AUDIT C-1.)
    """
    tau = np.logspace(np.log10(tau_min), np.log10(tau_max), N)
    dlnt = np.log(tau_max / tau_min) / (N - 1)
    Delta = tau**alpha * dlnt
    Delta *= (C_u - C_relax) / Delta.sum()
    return tau, Delta


class AndradeModel(GSMModel):
    """
    Band-limited RELAXATION (modulus-side) Andrade: a power-law relaxation spectrum Delta(tau) ~ tau^{+alpha}
    per d ln tau on [tau_min, tau_max], normalised to C_u - C_relax.
    Q^-1 in the absorption band ~ (pi D0 sec(alpha pi/2)/(2 C_u)) w^{-alpha}  [verified].
    This is NOT the published Andrade creep law J(t) = J_U + beta t^alpha + t/eta (Tobie et al. 2025; Efroimsky
    2012); that law is `gsmq.rheology_library.AndradeCreepModel`, whose exact retardation spectrum is a power
    law but whose relaxation spectrum is not.
    """
    def __init__(self, C_u, C_relax, alpha, tau_min, tau_max, N: int = 200):
        self.alpha = float(alpha)
        self.tau_min, self.tau_max, self.N = float(tau_min), float(tau_max), int(N)
        tau, Delta = _andrade_spectrum(C_u, C_relax, alpha, tau_min, tau_max, N)
        model = GSMModel.from_spectrum(tau, Delta, C_u=C_u, name="Andrade")
        # adopt the constructed canonical matrices/spectrum
        self.__dict__.update(model.__dict__)
        self.name = "Andrade"


class ExtendedBurgersModel(GSMModel):
    """
    Extended Burgers: superposition of an anelastic (AB) tau^{+alpha} band and a
    high-temperature viscous (HTB) band, each tau^{+alpha} per log-interval.
    """
    def __init__(self, C_u, C_relax, alpha_AB, alpha_HTB,
                 tau_min_AB, tau_max_AB, tau_min_HTB, tau_max_HTB,
                 fraction_AB: float = 0.7, N_AB: int = 200, N_HTB: int = 50):
        strength = C_u - C_relax
        tau_a, D_a = _andrade_spectrum(C_u, C_u - fraction_AB * strength, alpha_AB,
                                       tau_min_AB, tau_max_AB, N_AB)
        tau_h, D_h = _andrade_spectrum(C_u, C_u - (1 - fraction_AB) * strength, alpha_HTB,
                                       tau_min_HTB, tau_max_HTB, N_HTB)
        tau = np.concatenate([tau_a, tau_h])
        Delta = np.concatenate([D_a, D_h])
        model = GSMModel.from_spectrum(tau, Delta, C_u=C_u, name="ExtendedBurgers")
        self.__dict__.update(model.__dict__)
        self.name = "ExtendedBurgers"
        self.fraction_AB = float(fraction_AB)


class MesoscopicFlowModel(GSMModel):
    """
    Wave-induced pressure diffusion in a poroelastic slab drained at +/-L (L = drainage HALF-length),
    under uniform imposed volumetric strain: the exact solution
        K*(w) = K_dry + alpha_B^2 M [1 - tanh(kL)/(kL)],   k = sqrt(i w / D),  D = kappa M / eta_f
    has the exact Debye (Prony) expansion used here as a multi-mode GSM,
        tau_n   = 4 L^2 / ((2n-1)^2 pi^2 D),     Delta_n = alpha_B^2 M * 8/((2n-1)^2 pi^2),
    with sum_n Delta_n -> alpha_B^2 M (the full drained->undrained increment; the truncation remainder
    is assigned to the last mode so the sum rule is exact; default 200 modes: Q^-1 within 1% of the
    closed form up to 1e4 x the peak frequency, 40 modes gives +17% there). Biot modulus with grain compressibility:
        1/M = (alpha_B - phi)/K_s + phi/K_f,     alpha_B = 1 - K_dry/K_s  (Biot-Willis).
    C_u = K_dry + alpha_B^2 M (Gassmann), C_relax = K_dry. Bulk modulus only.

    Scope: Delta = alpha_B^2 M is reached only with ideal drains at distance L (drained sample; gas
    pockets / open fractures of negligible volume). For interbedded layers the strength is the smaller
    White/Norris value -- see the companion bulk-attenuation work. With bulk permeability and L ~ m this
    is MESOSCOPIC flow, not grain-scale squirt.
    """
    def __init__(self, K_dry, K_s, phi, K_f, eta_f, kappa, L, alpha_B=None, n_modes: int = 200):
        if alpha_B is None:
            alpha_B = 1.0 - K_dry / K_s
        if not (phi < alpha_B <= 1.0):
            raise ValueError(f"need phi < alpha_B <= 1 (got alpha_B={alpha_B:.3f}, phi={phi})")
        M = 1.0 / ((alpha_B - phi) / K_s + phi / K_f)
        D = kappa * M / eta_f
        n = np.arange(1, n_modes + 1)
        w = 8.0 / ((2 * n - 1) ** 2 * np.pi ** 2)
        w[-1] += 1.0 - w.sum()                               # exact sum rule
        tau = 4.0 * L ** 2 / ((2 * n - 1) ** 2 * np.pi ** 2 * D)
        Delta = alpha_B ** 2 * M * w
        model = GSMModel.from_spectrum(tau, Delta, C_u=K_dry + alpha_B ** 2 * M, name="MesoscopicFlow")
        self.__dict__.update(model.__dict__)
        self.name = "MesoscopicFlow"
        self.K_dry, self.K_s, self.alpha_B, self.phi = float(K_dry), float(K_s), float(alpha_B), float(phi)
        self.K_f, self.eta_f, self.kappa, self.L = float(K_f), float(eta_f), float(kappa), float(L)
        self.M_biot, self.D_hyd = float(M), float(D)
        self.tau_1 = float(tau[0])

    def modulus_exact(self, omega):
        """Closed-form slab response K*(w) (independent check of the Prony expansion)."""
        w = np.atleast_1d(np.asarray(omega, float))
        z = np.sqrt(1j * w / self.D_hyd) * self.L
        return self.K_dry + self.alpha_B ** 2 * self.M_biot * (1 - np.tanh(z) / z)


class SquirtFlowModel(GSMModel):
    """
    DEPRECATED (v1 single-mode form; kept for regression of the v1 tables). Its tau = eta L^2/(kappa M)
    is ~2.5-3x too long relative to the exact slab (bulk theory audit 2026-09-24). Use
    MesoscopicFlowModel.

    Biot-Coussy flow relaxation, single-mode Debye (bulk modulus). Internal variable: fluid-content
    increment zeta; Biot modulus M from the storage coefficient including grain compressibility,
        1/M   = (alpha_B - phi_c)/K_s + phi_c/K_f
        C_u   = K_dry + alpha_B^2 M                 (undrained = Gassmann, omega->inf)
        Delta = alpha_B^2 M                         (C_relax = K_dry, drained limit)
        tau   = H/K = eta_f L_d^2 / (kappa M)       [s]
    L_d is the pressure-diffusion length. With L_d of order the fracture/band spacing and a bulk
    permeability this is MESOSCOPIC wave-induced flow, not grain-scale squirt (whose corner frequency
    scales with crack aspect ratio cubed; see the companion bulk-attenuation work).

    K_s: grain bulk modulus. Default None -> Biot-Willis consistency K_s = K_dry/(1 - alpha_B).
    K_s = np.inf recovers the v1 incompressible-grain limit M = K_f/phi_c (which overstated Delta
    by ~3x for crustal parameters).
    """
    def __init__(self, K_dry, alpha_B, phi_c, K_f, eta_f, kappa, L_d: float = 1.0, K_s=None):
        if K_s is None:
            K_s = K_dry / (1.0 - alpha_B)
        inv_M = (alpha_B - phi_c) / K_s + phi_c / K_f
        M = 1.0 / inv_M
        C_u = K_dry + alpha_B**2 * M
        Delta = alpha_B**2 * M
        tau = eta_f * L_d**2 / (kappa * M)
        self.K_s, self.M_biot = float(K_s), float(M)
        model = GSMModel.from_spectrum([tau], [Delta], C_u=C_u, name="SquirtFlow")
        self.__dict__.update(model.__dict__)
        self.name = "SquirtFlow"
        self.K_dry, self.alpha_B, self.phi_c = float(K_dry), float(alpha_B), float(phi_c)
        self.K_f, self.eta_f, self.kappa, self.L_d = float(K_f), float(eta_f), float(kappa), float(L_d)
        self.tau_sq = float(tau)
