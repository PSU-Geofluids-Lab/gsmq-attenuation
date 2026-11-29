"""
gsmq.dislocation: nonlinear dislocation creep / anelasticity (Breithaupt et al. 2023, PNAS;
Hein et al. 2025, JGR) as a nonlinear internal-variable GSM.

This is the *nonlinear* generalization of the single-mode standard-linear-solid `BackstressModel`
(gsmq.materials), which is its small-amplitude linearization (Hein's "linearized backstress model",
implemented identically in the VBR calculator as `backstress_linear`). The state variable is the
Taylor (back) stress sigma_rho = alpha mu b sqrt(rho), an internal stress conjugate to the
dislocation density rho. The model couples a sinh flow law to a dislocation-density evolution law
with storage and static recovery (pipe + grain-boundary diffusion):

  Flow law (Breithaupt Eq 24 / Hein Eq 11):
      eps_dot = A'(T) sigma_rho^2 sinh( (sigma - sigma_rho - sigma_d) / sigma_ref(T) )
  Taylor-stress evolution (Breithaupt Eq 25 / Hein Eq 12):
      sigma_rho_dot = M [ (sigma_rho + sigma_d)/sigma_rho eps_dot
                          - sigma_rho/sigma_rho_max |eps_dot|
                          - R'_pipe(T) sigma_rho^5 - R'_gb(T) sigma_rho^3 sigma_d ]
  with sigma_ref(T) = sigma_P* R T / Q,  sigma_d = beta mu b / d (grain-size threshold),
       A'(T) = A'* exp(-Q/RT),  R'_x(T) = R'_x* exp(-Q/RT).
Lattice-diffusion recovery (Breithaupt et al. 2023, SI eqs [6], [25]: - R'_lattice sigma_rho^3) is available through
the optional coefficient `Rlat` (Pa-units, default 0). Breithaupt et al. set it to zero in their calibration because it
alone would give a stress exponent of 3 and rho ~ sigma^2, both inconsistent with olivine experiments, and no mechanical
data constrain it; they note it may dominate at higher T and lower stress. It is one more convex term of Phi*_rec
(method `Omega_recovery`).

Large-grain (single-crystal) limit (sigma_d -> 0, gb recovery negligible; Breithaupt Eqs 28-29):
      eps_dot      = A'(T) sigma_rho^2 sinh( (sigma - sigma_rho)/sigma_ref )
      sigma_rho_dot = M [ eps_dot - R'_pipe(T) sigma_rho^5 ].

Parameters: Breithaupt et al. 2023 Table S1 (olivine). Validated here against (i) Breithaupt Fig 2
transient stress-reduction creep (Bauschinger effect) and (ii) Hein et al. 2025 amplitude-dependent
forced-oscillation attenuation. See tests/test_dislocation.py and the SI.
"""
from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import sympy as sp

__all__ = ["DISLOCATION_OLIVINE", "DislocationCreep"]

R_GAS = 8.314

# Breithaupt et al. 2023 Table S1 (olivine), "full model" column unless noted.
DISLOCATION_OLIVINE = dict(
    mu=65e9,            # shear modulus [Pa]
    b=5e-10,            # Burgers vector [m]
    beta=2.0,           # threshold-stress geometric constant
    alpha=2.46,         # Taylor constant
    sigP=3.1e9,         # local-barrier (Peierls) strength sigma_P* [Pa]
    Q=450e3,            # activation energy [J/mol]
    M=135e9,            # Taylor-stress (hardening) modulus [Pa]
    sig_rho_max=1.8e9,  # max Taylor stress [Pa]
    Aprime_star=10**6.94,    # MPa^-2 s^-1   (A'*)
    Rpipe_star=10**(-0.95),  # MPa^-5 s^-1   (R'*_pipe, full model)
    Rgb_star=10**(2.58),     # um m^2 s^-1 -> handled via inferred form; full model
    E_U=190e9,          # unrelaxed Young's modulus [Pa] (for forced-oscillation Q_E)
)


class DislocationCreep:
    """
    Nonlinear dislocation creep/anelasticity model (Breithaupt 2023 / Hein 2025).

    Parameters
    ----------
    T : float            temperature [K]
    d : float            grain size [m] (np.inf for the single-crystal / large-grain limit)
    large_grain : bool   use Eqs 28-29 (drop sigma_d and gb recovery)
    overrides            override any entry of DISLOCATION_OLIVINE, plus 'Aprime','Rpipe' to set
                         the flow-law / recovery coefficients directly (e.g. from steady-state data).
    """

    def __init__(self, T: float = 1473.0, d: float = 1e-3, large_grain: bool = False, **ov):
        p = dict(DISLOCATION_OLIVINE); p.update(ov)
        self.T = float(T); self.d = float(d); self.large_grain = bool(large_grain)
        self.mu, self.b, self.beta = p["mu"], p["b"], p["beta"]
        self.M, self.sig_rho_max, self.E_U = p["M"], p["sig_rho_max"], p["E_U"]
        self.Q = p["Q"]
        self.sig_ref = p["sigP"] * R_GAS * T / p["Q"]                # Eq 13
        self.sig_d = 0.0 if (large_grain or not np.isfinite(d)) else p["beta"] * p["mu"] * p["b"] / d
        # temperature-dependent coefficients (Pa-unit), Arrhenius A'* exp(-Q/RT)
        self.Aprime = ov.get("Aprime", p["Aprime_star"] * (1e6) ** -2 * np.exp(-p["Q"] / (R_GAS * T)))
        self.Rpipe = ov.get("Rpipe", p["Rpipe_star"] * (1e6) ** -5 * np.exp(-p["Q"] / (R_GAS * T)))
        self.Rgb = ov.get("Rgb", 0.0)   # grain-boundary recovery (Pa-units); default off
        self.Rlat = ov.get("Rlat", 0.0)  # lattice-diffusion recovery (Pa-units); default off, as in Breithaupt 2023
        self._build_symbolic()

    def _build_symbolic(self):
        """The two dual dissipation potentials, written ONCE as sympy expressions. Every rate used by
        the integrator (eps_dot, recovery flux) and the exact tangent (`tangent_gsm`) is obtained by
        differentiating these expressions -- nothing downstream is typed by hand."""
        sig, sr = sp.symbols("sigma sigma_rho", real=True)
        se = sig - sr - self.sig_d
        # cosh(x) - 1 written as 2 sinh^2(x/2): at low bias x ~ 1e-6 and cosh(x) - 1 loses ~4 digits
        Og = 2 * self.Aprime * sr ** 2 * self.sig_ref * sp.sinh(se / (2 * self.sig_ref)) ** 2
        Orec = self.Rpipe * sr ** 6 / 6 + self.Rgb * sr ** 4 * self.sig_d / 4 + self.Rlat * sr ** 4 / 4
        f = sp.diff(Og, sig)                                   # flow law = d Phi*_glide / d sigma
        R = sp.diff(Orec, sr)                                  # static recovery = d Phi*_rec / d sigma_rho
        if self.large_grain or self.sig_d == 0.0:
            storage = f
        else:                                                  # non-associative storage + AF dynamic recovery
            storage = (sr + self.sig_d) / sr * f - sr / self.sig_rho_max * sp.Abs(f)
        g = self.M * (storage - R)
        self._sym = dict(sigma=sig, sigma_rho=sr, Omega_glide=Og, Omega_rec=Orec, f=f, R=R, g=g)
        self._Og_num = sp.lambdify((sig, sr), Og, "numpy")
        self._Orec_num = sp.lambdify((sr,), Orec, "numpy")
        self._f_num = sp.lambdify((sig, sr), f, "numpy")
        self._R_num = sp.lambdify((sr,), R, "numpy")
        self._rate_model = None

    # ---- GSM potentials -------------------------------------------------------
    # The model is a nonlinear GSM: its kinetics are GRADIENTS of convex potentials, not ad hoc
    # ODEs. Free energy Psi stores lattice-elastic + dislocation back-stress energy; two convex
    # dual dissipation potentials (Phi*_glide for thermally-activated glide, method `Omega_glide`; Phi*_rec for
    # static recovery, method `Omega_recovery`) generate the flow law and the recovery flux. Convexity => dissipation
    # rate >= 0.
    def free_energy(self, eps, eps_p, sig_rho):
        """Psi(eps, eps_p, sigma_rho) = 1/2 E_U (eps-eps_p)^2 + sigma_rho^2/(2 M)  [J/m^3].
        The back stress is sigma_rho = M d(Psi_back)/d(back-strain); Psi_back = sigma_rho^2/(2M)."""
        return 0.5 * self.E_U * (eps - eps_p) ** 2 + sig_rho ** 2 / (2.0 * self.M)

    def Omega_glide(self, sigma, sig_rho):
        """Convex dual dissipation potential for thermally-activated glide [Pa/s].
        Phi*_glide: d Phi*_glide / d sigma_eff = eps_dot (flow law); Phi*_glide >= 0, = 0 at sigma_eff = 0.
        Evaluated from the symbolic expression built in `_build_symbolic`."""
        return self._Og_num(sigma, sig_rho)

    def Omega_recovery(self, sig_rho):
        """Convex dual dissipation potential for static recovery [Pa/s].
        Phi*_rec: d Phi*_rec / d sigma_rho = recovery flux (pipe + grain-boundary + optional lattice diffusion)."""
        return self._Orec_num(sig_rho)

    # ---- kinetics: ALL rates are numerical gradients of the potentials above ---
    # Nothing below hard-codes a flow law; every flux is d(potential)/d(force), so changing a
    # potential changes the dynamics and Q automatically. (Analytic forms are recovered exactly;
    # see tests/test_dislocation.py::test_rates_are_potential_gradients.)
    @staticmethod
    def _ddx(f, x, h=None):
        """Central finite-difference derivative df/dx."""
        h = h if h is not None else (abs(x) * 1e-6 + 1e-3)
        return (f(x + h) - f(x - h)) / (2 * h)

    def stress(self, eps, eps_p):
        """sigma = d Psi / d eps."""
        return self._ddx(lambda e: self.free_energy(e, eps_p, 0.0), eps)

    def eps_dot(self, sigma, sig_rho):
        """Plastic strain rate = d Phi*_glide / d sigma  (force conjugate to eps_p is sigma), the
        symbolic gradient of the potential (sympy), evaluated numerically."""
        return self._f_num(sigma, sig_rho)

    def recovery_flux(self, sig_rho):
        """Static-recovery flux = d Phi*_rec / d sigma_rho (symbolic gradient)."""
        return self._R_num(sig_rho)

    def sig_rho_dot(self, sigma, sig_rho, ed=None):
        """Taylor-stress rate (Eq 25/28): M [ storage(eps_dot) - recovery_flux ].
        Storage = associative kinematic-hardening coupling to glide (large-grain: = eps_dot);
        recovery = grad(Phi*_rec). Both fluxes are potential gradients."""
        if ed is None:
            ed = self.eps_dot(sigma, sig_rho)
        if self.large_grain or self.sig_d == 0.0:
            storage = ed
        else:
            storage = (sig_rho + self.sig_d) / sig_rho * ed - sig_rho / self.sig_rho_max * abs(ed)
        return self.M * (storage - self.recovery_flux(sig_rho))

    def dissipation(self, sigma, sig_rho):
        """Total dissipation rate D = sigma eps_dot - d(Psi_back)/dt  [Pa/s], with
        Psi_back = sigma_rho^2/(2M) and sigma_rho_dot = M (storage - recovery):
            D = (sigma - sigma_rho - sigma_d) eps_dot + sigma_rho recovery_flux
                + [full branch only] sigma_rho^2/sigma_rho_max |eps_dot|   (Armstrong-Frederick
                  dynamic-recovery term; non-associative, dissipative).
        Each term is >= 0 (sinh flow law, convex recovery potential, AF term)."""
        se = sigma - sig_rho - self.sig_d
        ed = self.eps_dot(sigma, sig_rho)
        D = se * ed + sig_rho * self.recovery_flux(sig_rho)
        if not (self.large_grain or self.sig_d == 0.0):
            D += sig_rho ** 2 / self.sig_rho_max * abs(ed)
        return D

    def steady_state_sig_rho(self, sigma):
        """Solve sigma_rho_dot = 0 for the steady-state Taylor stress at applied stress sigma."""
        f = lambda sr: self.sig_rho_dot(sigma, sr)
        lo, hi = 1e2, max(sigma, 1e3)
        if f(lo) * f(hi) > 0:                      # bracket fallback
            hi = sigma * (1 - 1e-9)
        # tight tolerance: at low bias the effective stress sigma - sigma_rho is only ~1e-6 sigma_ref
        # (about 1 Pa at 1 MPa), so an absolute 1 Pa tolerance corrupts the steady rate
        return brentq(f, lo, hi, xtol=1e-12 * max(sigma, 1.0), rtol=1e-15, maxiter=500)

    # ---- forcings -------------------------------------------------------------
    def transient(self, t, sigma_of_t, sig_rho0, rtol=1e-9, atol=1e-14, max_step=None):
        """Integrate (sigma_rho, eps_p) for an arbitrary applied-stress history sigma_of_t(t)."""
        def rhs(tt, y):
            sr, ep = y
            ed = self.eps_dot(sigma_of_t(tt), sr)
            return [self.sig_rho_dot(sigma_of_t(tt), sr, ed), ed]
        kw = dict(rtol=rtol, atol=atol, dense_output=True)
        if max_step:
            kw["max_step"] = max_step
        sol = solve_ivp(rhs, (t[0], t[-1]), [sig_rho0, 0.0], t_eval=t, **kw)
        return sol.y[0], sol.y[1]      # sigma_rho(t), eps_p(t)

    def forced_oscillation_full(self, f, sigA, sig_dc, ncyc=40, ppc=400, nharm=5):
        """Forced oscillation at FIXED bias sig_dc. Returns dict with
          Qinv       tan(delta_1): phase lag of the strain FUNDAMENTAL behind stress -- the
                     recommended nonlinear Q^-1 (Hein et al. 2025 Eq 1; O'Connell & Budiansky 1978).
                     Under sinusoidal stress only the fundamental does work, so this equals the
                     loop-area definition dE/(2 pi * 1/2 sigA eps1 cos delta1) exactly.
          Qinv_loop  loop area / (2 pi * in-phase stored energy)   (numerical cross-check)
          E_eff      sigA / eps_1
          THD        total harmonic distortion  sqrt(sum_{k>=2} |eps_k|^2) / |eps_1|  (nonlinearity)
        """
        w = 2 * np.pi * f; tmax = ncyc / f
        sr0 = self.steady_state_sig_rho(sig_dc)
        t = np.linspace(0, tmax, ncyc * ppc)
        _, ep = self.transient(t, lambda tt: sig_dc + sigA * np.sin(w * tt), sr0,
                               max_step=1.0 / f / ppc)
        eps = (sig_dc + sigA * np.sin(w * t)) / self.E_U + ep
        m = t > 0.5 * tmax; tt = t[m]
        # fit the steady creep drift (1, t) JOINTLY with the harmonics: detrending first leaks the
        # drift estimate into the harmonics and puts a floor under THD (review round 2)
        tc = (tt - tt.mean()) / (tt[-1] - tt[0])
        cols = []
        for k in range(1, nharm + 1):
            cols += [np.sin(k * w * tt), np.cos(k * w * tt)]
        cols += [np.ones_like(tt), tc]
        coef, *_ = np.linalg.lstsq(np.stack(cols, 1), eps[m], rcond=None)
        ee = eps[m] - coef[-2] - coef[-1] * tc
        coef = coef[:-2]
        a = np.hypot(coef[0::2], coef[1::2])
        delta = -np.arctan2(coef[1], coef[0])
        sig = sigA * np.sin(w * tt)
        loop = np.trapezoid(sig, ee) / ((tt[-1] - tt[0]) * f)      # oint sigma d eps per cycle (>0)
        E_in = 0.5 * sigA * a[0] * np.cos(delta)
        return dict(Qinv=float(np.tan(delta)), Qinv_loop=float(loop / (2 * np.pi * E_in)),
                    E_eff=float(sigA / a[0]), THD=float(np.sqrt(np.sum(a[1:] ** 2)) / a[0]),
                    sig_rho_ss=float(sr0))

    def forced_oscillation(self, f, sigA, sig_dc, ncyc=40, ppc=400):
        """(Qinv, E_eff) of `forced_oscillation_full` (kept for the older API)."""
        r = self.forced_oscillation_full(f, sigA, sig_dc, ncyc=ncyc, ppc=ppc)
        return r["Qinv"], r["E_eff"]

    def tangent_partials(self, bias):
        """HAND-DERIVED closed-form partials (independent check of `tangent_gsm`; SI eq. si:eq:dislpartials) of the rate equations at the steady state for applied stress `bias` [Pa].
        With f = eps_dot = A' sr^2 sinh(sigma_eff/sig_ref), sigma_eff = sigma - sr - sig_d, and
        g = sr_dot = M [S(f, sr) - R(sr)] (S = storage, R = d Phi*_rec/d sr):
            a = f_sigma = A' sr^2 cosh(sigma_eff/sig_ref)/sig_ref,     b = f_rho = 2 f/sr - f_sigma,
            c = g_sigma = M S_f f_sigma,                         lam = -g_rho = -M [S_f f_rho + S_rho - R'],
        and the combination that sets the steady-creep dashpot is free of cancellation:
            a lam + b c = M f_sigma (R' - S_rho).
        (Finite differences of a lam and b c separately lose ~5 digits at low bias, where b ~ -a.)"""
        sr = self.steady_state_sig_rho(bias)
        s = bias - sr - self.sig_d
        f = self.Aprime * sr ** 2 * np.sinh(s / self.sig_ref)
        fs = self.Aprime * sr ** 2 * np.cosh(s / self.sig_ref) / self.sig_ref
        fr = 2.0 * f / sr - fs
        if self.large_grain or self.sig_d == 0.0:
            S_f, S_r = 1.0, 0.0
        else:
            S_f = (sr + self.sig_d) / sr - np.sign(f) * sr / self.sig_rho_max
            S_r = -self.sig_d * f / sr ** 2 - abs(f) / self.sig_rho_max
        Rp = 5.0 * self.Rpipe * sr ** 4 + 3.0 * self.Rgb * sr ** 2 * self.sig_d + 3.0 * self.Rlat * sr ** 2
        lam = -self.M * (S_f * fr + S_r - Rp)
        return dict(a=fs, b=fr, c=self.M * S_f * fs, lam=lam, a_lam_plus_bc=self.M * fs * (Rp - S_r),
                    sig_rho_ss=sr, eps_dot_ss=f)

    def rate_model(self):
        """The model as a `gsmq.linearise.SymbolicRateModel` (f = eps_dot, g = sigma_rho_dot)."""
        if self._rate_model is None:
            from .linearise import SymbolicRateModel
            S = self._sym
            self._rate_model = SymbolicRateModel(S["sigma"], [S["sigma_rho"]], S["f"], [S["g"]], self.E_U,
                                                 name="DislocationCreep")
        return self._rate_model

    def tangent_gsm(self, bias):
        """EXACT small-amplitude linearisation about the steady state at `bias` [Pa], derived
        automatically from the model's potentials by `gsmq.linearise` (symbolic Jacobian of the rate
        equations, steady state and Jacobian in 40-digit arithmetic). With x = delta sigma_rho,
            d(eps_p)/dt = a s + b x,     dx/dt = c s - lam x      (partials at the steady state),
        J(w) = 1/E_U + dJ/(1 + i w tau) + 1/(i w eta),  tau = 1/lam, dJ = -b c/lam^2, eta = lam/(a lam + b c):
        a Burgers element. The dashpot eta is the linearised STEADY creep d(eps_dot_ss)/d(sigma); it is
        what Hein et al.'s back-stress SLS (`tangent_sls`) omits. The hand-derived closed form
        (`tangent_partials`, SI eq. for the partials) and finite differences (`tangent_fd_partials`)
        are independent checks."""
        m, info = self.rate_model().tangent(bias, [self.steady_state_sig_rho(bias)],
                                            name=f"tangent Burgers (bias {bias/1e6:.0f} MPa)")
        m.tangent_parts = dict(a=info["f_sigma"], b=info["f_x"][0], c=info["g_sigma"][0],
                               lam=-info["g_x"][0][0], sig_rho_ss=info["x_ss"][0])
        return m

    def tangent_fd_partials(self, bias, rel_step=1e-4):
        """Finite-difference partials (a, b, c, lam) of the potential-gradient rates -- a cross-check
        of `tangent_partials`. Not used for the tangent itself: at low bias b ~ -a and the dashpot
        combination a lam + b c cancels to ~5 digits, which finite differences cannot resolve."""
        sr = self.steady_state_sig_rho(bias)
        # the step must not cross eps_dot = 0 (kink of the |eps_dot| dynamic-recovery term), so it is
        # capped at a quarter of the effective stress, which is only ~1e2 Pa at 5 MPa bias
        h = min(rel_step * bias, 0.25 * abs(bias - sr - self.sig_d))
        hs, hr = h, h
        ed = lambda s_, r_: self.eps_dot(s_, r_)                              # noqa: E731
        rd = lambda s_, r_: self.sig_rho_dot(s_, r_, ed(s_, r_))               # noqa: E731
        return dict(a=(ed(bias + hs, sr) - ed(bias - hs, sr)) / (2 * hs),
                    b=(ed(bias, sr + hr) - ed(bias, sr - hr)) / (2 * hr),
                    c=(rd(bias + hs, sr) - rd(bias - hs, sr)) / (2 * hs),
                    lam=-(rd(bias, sr + hr) - rd(bias, sr - hr)) / (2 * hr), sig_rho_ss=sr)

    def tangent_sls(self, bias):
        """Small-amplitude (tangent) linearisation about the steady state at `bias` [Pa]: a uniaxial
        back-stress standard linear solid with this model's E_U and Hein et al.'s (2025) relaxed
        modulus E_R and glide viscosity evaluated at sigma_p = bias (the steady Taylor stress).
        Returned as an exact GSM (compliance J_U = 1/E_U, dJ = 1/E_R, tau = eta/E_R)."""
        from .materials import BackstressModel
        from .core import GSMModel
        bs = BackstressModel(T=self.T, sig_MPa=bias / 1e6 / 0.8, d=self.d)   # sigma_p = 0.8 * input
        return GSMModel.from_retardation(1.0 / self.E_U, [1.0 / bs.E_R], [bs.eta_glide / bs.E_R],
                                         name=f"tangent SLS (bias {bias/1e6:.0f} MPa)")


def breithaupt_stress_dip_model(T: float = 1523.0):
    """Single-crystal set-up of Breithaupt et al. (2023, PNAS) Fig. 2 stress-reduction tests: A' and
    R'_pipe are fixed by the steady state before the reduction (their Eqs 33-34). Returns
    (model, sigma_0 [Pa], sigma_rho_0 [Pa])."""
    sig_ref = 3.1e9 * 8.314 * T / 450e3
    eps0, sig0, sr0 = 3.76e-5, 162e6, 104e6
    Aprime = eps0 / (sr0 ** 2 * np.sinh((sig0 - sr0) / sig_ref))
    Rpipe = eps0 / sr0 ** 5
    return DislocationCreep(T=T, large_grain=True, M=26e9, Aprime=Aprime, Rpipe=Rpipe), sig0, sr0
