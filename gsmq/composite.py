"""
gsmq.composite: composite olivine creep with grain-size and dislocation-density evolution, written as ONE
nonlinear GSM, and its small-amplitude (seismic / tidal / postseismic) response functions.

State (stress control): viscous strain eps_v, Taylor (back) stress sigma_rho, mean grain size d.

Free energy (single source: `_build_symbolic`)
    Psi = 1/2 E_U (eps - eps_v)^2  +  sigma_rho^2 / (2 M)  +  c_gb gamma / d
          lattice elastic             dislocation network      grain-boundary energy
          (Breithaupt et al. 2023)                             (per unit volume; c_gb geometric factor)
    Affinities: sigma = dPsi/deps;  A_rho = sigma_rho (affinity of the back strain sigma_rho/M);
    A_d = dPsi/dd = -c_gb gamma / d^2 < 0, so the capillary force -A_d = c_gb gamma / d^2 > 0 (the system lowers
    Psi by coarsening).

Dual dissipation potentials (series creep mechanisms under one stress: the dual potentials ADD, so the rates add)
    Phi*_diff  = A_diff(d,T,P) sigma^2 / 2                                   diffusion creep, d^-3 (HK03 dry)
    Phi*_glide = 2 A'(T,P) sigma_rho^2 sigma_ref sinh^2(sigma_eff/(2 sigma_ref)),
                 sigma_eff = sigma - sigma_rho - sigma_d(d)                   glide with back stress (Breithaupt/Hein)
    Phi*_gbs   = A_gbs(d,T,P) |sigma|^(n+1) / (n+1)                          disGBS, d^-0.73 (Hansen et al. 2011)
    Phi*_rec   = R'_pipe sigma_rho^6/6 + R'_gb sigma_rho^4 sigma_d/4         static recovery
    Phi*_grow  = L(d) A_d^2 / 2,   L = K_g(T,P) d^(3-p) / (p c_gb gamma)     normal grain growth
  (keys `Omega_diff`, `Omega_glide`, `Omega_gbs`, `Omega_rec`, `Omega_grow` of the symbolic dict), so that
    eps_v_dot   = dPhi*_diff/dsigma + dPhi*_glide/dsigma + dPhi*_gbs/dsigma = f_diff + f_dis + f_gbs
    d_dot_grow  = dPhi*_grow/d(-A_d) = -L A_d = (K_g/p) d^(1-p)              (the p-law of normal grain growth)
    sigma_d     = beta mu b / d                                              (Breithaupt grain-size threshold; now
                                                                             coupled to the EVOLVING d)

Non-associative couplings (not gradients of a potential; the second law is checked term by term)
    Storage + Armstrong-Frederick dynamic recovery (exactly as gsmq.dislocation):
        sigma_rho_dot = M [ (sigma_rho+sigma_d)/sigma_rho f_dis - sigma_rho/sigma_rho_max |f_dis| - dPhi*_rec/dsigma_rho ]
    Wattmeter grain-size reduction (Austin & Evans 2007): a fraction lambda_w of the power dissipated by the
    dislocation-mediated processes creates boundary area, d/dt(c_gb gamma/d) = lambda_w D_dyn, i.e.
        d_dot_red = - lambda_w d^2 D_dyn / (c_gb gamma),
        D_dyn = sigma_eff f_dis + sigma_rho dPhi*_rec/dsigma_rho + sigma_rho^2/sigma_rho_max |f_dis| + sigma f_gbs
              = dislocation-glide + recovery + dynamic-recovery dissipation, plus the disGBS work.
    (partition="dissipation", default). At steady state D_dyn = sigma (f_dis + f_gbs) exactly (the energy stored in the
    network is recovered at the rate it is stored), so the steady grain size is the Austin & Evans (2007) wattmeter
        d_ss^(p+1) = c_gb gamma K_g / (p lambda_w sigma (f_dis + f_gbs)).
    partition="work" charges the literal work lambda_w sigma (f_dis + f_gbs) instead: same steady state, but in
    transients part of that work is still stored in the network, and the second law can then fail (see
    `dissipation_terms`, tests/test_composite.py).

Second law, term by term (partition="dissipation"). With Psi_int = sigma_rho^2/(2M) + c_gb gamma/d, the dissipation
rate D is
    D = sigma eps_v_dot - dPsi_int/dt
      = sigma f_diff                         >= 0   associative (quadratic Phi*_diff)
      + (1 - lambda_w) D_dyn                 >= 0   D_dyn >= 0 term by term (sinh glide law, convex Phi*_rec, AF term,
                                                    |sigma|^(n+1) GBS potential); lambda_w in [0, 1]
      + (-A_d) d_dot_grow = L A_d^2          >= 0   associative (quadratic Phi*_grow)
Associative: diffusion, glide (w.r.t. the effective stress sigma_eff), disGBS, static recovery, grain growth.
Non-associative: dislocation storage (sigma_d enhancement), AF dynamic recovery, wattmeter reduction.

Tangent: `tangent_full(bias)` = exact linearisation about the steady state (sigma_rho, d) by gsmq.linearise
(40-digit Jacobian): J(w) = 1/E_U + sum_{n=dis,d} dJ_n/(1 + i w tau_n) + 1/(i w eta). The back-stress mode has dJ > 0;
the grain-size mode has dJ < 0 (wattmeter weakening), so the full tangent is passive but not a spring-dashpot chain.
`tangent_gsm(bias)` is its GSM part (back-stress Kelvin element + short-time dashpot eta_s, grains frozen).
`hybrid_gsm(bias)` adds, in series, the Jackson & Faul (2010) anelastic band (OlivineJF10 WITHOUT its Maxwell dashpot,
which the creep laws replace) at the model's steady grain size, in SHEAR: the creep compliances are mapped from the
uniaxial (Young's) tangent to shear by the factor 3 of incompressible isotropic flow (J_G = 3 J_E for the deviatoric
creep part). Caveat: the tangent of a nonlinear law about a uniaxial bias is anisotropic; the factor 3 is exact for a
perturbation coaxial with the bias.

Parameters: config/params.toml [composite] (sources there); dislocation constants from DISLOCATION_OLIVINE.
lambda_w is calibrated (`calibrate_lambda_w`): least squares in ln d of the steady wattmeter grain size against the
Van der Wal et al. (1993) olivine piezometer (`piezometer_d`) over its 30-300 MPa range at a laboratory (T, P).
Since disGBS (rate ~ d^-p_gbs) carries the dislocation-mediated work, d_ss ~ lambda_w^(-1/(p+1-p_gbs)).
Units SI throughout (flow laws converted from MPa / um at the symbolic level).
"""
from __future__ import annotations

import importlib.resources
import pathlib
import tomllib
import warnings

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .dislocation import DISLOCATION_OLIVINE, R_GAS

__all__ = ["CompositeCreepGSM", "COMPOSITE_PARAMS", "load_composite_params", "piezometer_d",
           "calibrate_lambda_w"]

_CFG = pathlib.Path(__file__).resolve().parents[1] / "config" / "params.toml"   # source checkout / editable install


def load_composite_params() -> dict:
    """The [composite] table of config/params.toml (single source of the parameters). After a non-editable install
    there is no config/ next to the package; the copy shipped as package data (gsmq/data/composite.toml, checked
    against config/params.toml in CI) is read instead."""
    if _CFG.is_file():
        return dict(tomllib.loads(_CFG.read_text())["composite"])
    pkg = importlib.resources.files("gsmq") / "data" / "composite.toml"
    return dict(tomllib.loads(pkg.read_text(encoding="utf-8"))["composite"])


COMPOSITE_PARAMS = load_composite_params()


def piezometer_d(sigma, A_um=None, m=None):
    """Laboratory recrystallized-grain-size piezometer d = A sigma_MPa^-m (A in um), returned in m.
    Defaults: [composite] piezo_A_um, piezo_m (Van der Wal et al. 1993; see config/params.toml)."""
    c = COMPOSITE_PARAMS
    A_um = c["piezo_A_um"] if A_um is None else A_um
    m = c["piezo_m"] if m is None else m
    return A_um * 1e-6 * (np.asarray(sigma, float) / 1e6) ** (-m)


def calibrate_lambda_w(T=None, P=None, sig_range=None, n=None, A_um=None, m=None, **ov):
    """Least-squares calibration of the wattmeter work fraction lambda_w: minimise
        sum_i [ln d_ss(sigma_i; lambda_w) - ln d_piezo(sigma_i)]^2
    over n log-spaced stresses in sig_range, with d_ss from CompositeCreepGSM.steady_state (the model's own steady
    solver, all mechanisms and the evolving sigma_d included) at the laboratory (T, P). Defaults: [composite]
    calib_T, calib_P, piezo_sig_range, calib_n. **ov are passed to CompositeCreepGSM (e.g. other flow-law constants).
    Returns dict(lambda_w, rms, max_abs (misfits in log10 d), sigma, d_model, d_piezo)."""
    from scipy.optimize import minimize_scalar
    c = COMPOSITE_PARAMS
    T = c["calib_T"] if T is None else T
    P = c["calib_P"] if P is None else P
    lo, hi = c["piezo_sig_range"] if sig_range is None else sig_range
    n = int(c["calib_n"] if n is None else n)
    sig = np.logspace(np.log10(lo), np.log10(hi), n)
    target = np.log(piezometer_d(sig, A_um, m))

    def d_model(lam):
        mod = CompositeCreepGSM(T=T, P=P, lambda_w=lam, **ov)
        return np.array([mod.steady_state(s)["d"] for s in sig])

    def cost(x):
        return float(np.sum((np.log(d_model(np.exp(x))) - target) ** 2))

    r = minimize_scalar(cost, bounds=(np.log(1e-5), 0.0), method="bounded", options=dict(xatol=1e-7))
    lam = float(np.exp(r.x))
    if lam > 0.999:
        raise ValueError("calibrated lambda_w hits the bound 1: the piezometer is not reachable with lambda_w <= 1")
    dm = d_model(lam)
    res = np.log10(dm) - target / np.log(10)
    return dict(lambda_w=lam, rms=float(np.sqrt(np.mean(res ** 2))), max_abs=float(np.max(np.abs(res))),
                bias=float(np.mean(res)), sigma=sig, d_model=dm, d_piezo=np.exp(target), T=T, P=P)


class CompositeCreepGSM:
    """Composite olivine creep (diffusion + dislocation glide with back stress + disGBS) with dislocation-density
    and grain-size evolution, as a nonlinear GSM. See the module docstring for the potentials.

    Parameters
    ----------
    T, P       temperature [K], pressure [Pa]
    d0         grain size [m]: fixed value when evolve_d=False, initial guess otherwise
    evolve_d   grain size is a state variable (growth + wattmeter); False freezes d = d0
    gbs        include dislocation-accommodated GBS (Hansen et al. 2011)
    partition  "dissipation" (default, second law guaranteed) or "work" (literal Austin-Evans work)
    Rgb, Rlat  optional grain-boundary / lattice recovery coefficients (Pa units; default 0 as Breithaupt 2023)
    **ov       overrides of any [composite] entry or DISLOCATION_OLIVINE entry
    """

    def __init__(self, T: float | None = None, P: float | None = None, d0: float | None = None,
                 evolve_d: bool = True, gbs: bool = True, partition: str = "dissipation",
                 Rgb: float = 0.0, Rlat: float = 0.0, **ov):
        c = dict(COMPOSITE_PARAMS); dp = dict(DISLOCATION_OLIVINE)
        for k, v in ov.items():
            if k in c:
                c[k] = v
            elif k in dp:
                dp[k] = v
            else:
                raise KeyError(f"unknown parameter {k!r}")
        self.T = float(c["T"] if T is None else T)
        self.P = float(c["P"] if P is None else P)
        self.d0 = float(c["d0"] if d0 is None else d0)
        if partition not in ("dissipation", "work"):
            raise ValueError("partition must be 'dissipation' or 'work'")
        self.evolve_d, self.gbs, self.partition = bool(evolve_d), bool(gbs), partition
        self.c, self.dp = c, dp
        self.E_U = float(c["E_U"])
        self.M, self.sig_rho_max = dp["M"], dp["sig_rho_max"]
        self.mu, self.b, self.beta = dp["mu"], dp["b"], dp["beta"]
        self.lam_w = float(c["lambda_w"])
        if not 0.0 <= self.lam_w <= 1.0:
            raise ValueError("lambda_w must lie in [0, 1]")
        T_, P_ = self.T, self.P
        arr = lambda Q, V: np.exp(-(Q + P_ * V) / (R_GAS * T_))              # noqa: E731
        self.sig_ref = dp["sigP"] * R_GAS * T_ / dp["Q"]
        a_dis = arr(dp["Q"], c["dis_V"])
        self.Aprime = dp["Aprime_star"] * 1e-12 * a_dis                     # MPa^-2 s^-1 -> Pa^-2 s^-1
        self.Rpipe = dp["Rpipe_star"] * 1e-30 * a_dis                       # MPa^-5 s^-1 -> Pa^-5 s^-1
        self.Rgb, self.Rlat = float(Rgb), float(Rlat)
        self.k_diff = c["diff_A"] * arr(c["diff_Q"], c["diff_V"])           # edot = k sigma_MPa d_um^-p
        self.k_gbs = 10.0 ** c["gbs_logA"] * arr(c["gbs_Q"], c["gbs_V"]) if gbs else 0.0
        self.Kg = c["gg_Kg"] * arr(c["gg_E"], c["gg_V"])                    # [m^p s^-1]
        self.p_g = float(c["gg_p"])
        self.cg = c["c_gb"] * c["gamma_gb"]                                  # c_gb gamma [J/m^2]
        self._build_symbolic()

    # ------------------------------------------------------------------ potentials (single source)
    def _build_symbolic(self):
        c = self.c
        # sigma > 0: the model describes a biased (e.g. tectonic, compressive-positive) state; perturbations never
        # reverse the stress. With a positive symbol |sigma|^(n+1) is smooth and the Jacobian has no DiracDelta.
        sig = sp.Symbol("sigma", positive=True)
        sr = sp.Symbol("sigma_rho", real=True)
        dd = sp.Symbol("d", positive=True)
        X = sp.Symbol("X_d", positive=True)                                  # stands for -A_d, the capillary force
        d = dd if self.evolve_d else sp.Float(self.d0, 30)
        sd = self.beta * self.mu * self.b / d
        s = sig - sr - sd                                                      # sigma_eff
        # free energy (internal part; the elastic part gives sigma = E_U (eps - eps_v))
        Psi_int = sr ** 2 / (2 * self.M) + self.cg / d
        # dual dissipation potentials [Pa/s]
        O_diff = self.k_diff * 1e6 * (sig / 1e6) ** 2 / 2 * (d * 1e6) ** (-c["diff_p"])
        O_glide = 2 * self.Aprime * sr ** 2 * self.sig_ref * sp.sinh(s / (2 * self.sig_ref)) ** 2
        n = c["gbs_n"]
        O_gbs = (self.k_gbs * 1e6 * (sig / 1e6) ** (n + 1) / (n + 1) * (d * 1e6) ** (-c["gbs_p"])
                 if self.gbs else sp.Integer(0))
        O_rec = self.Rpipe * sr ** 6 / 6 + self.Rgb * sr ** 4 * sd / 4 + self.Rlat * sr ** 4 / 4
        L = self.Kg * d ** (3 - self.p_g) / (self.p_g * self.cg)
        O_grow = L * X ** 2 / 2
        X_d = -sp.diff(Psi_int, dd) if self.evolve_d else sp.Integer(0)       # -A_d = c gamma / d^2
        # rates = gradients of the potentials
        f_diff, f_dis, f_gbs = sp.diff(O_diff, sig), sp.diff(O_glide, sig), sp.diff(O_gbs, sig)
        f = f_diff + f_dis + f_gbs
        R = sp.diff(O_rec, sr)
        storage = (sr + sd) / sr * f_dis - sr / self.sig_rho_max * sp.Abs(f_dis)   # non-associative (Breithaupt)
        g_rho = self.M * (storage - R)
        D_glide = s * f_dis
        D_rec = sr * R
        D_af = sr ** 2 / self.sig_rho_max * sp.Abs(f_dis)
        D_gbs = sig * f_gbs
        D_dyn = (D_glide + D_rec + D_af + D_gbs) if self.partition == "dissipation" else sig * (f_dis + f_gbs)
        if self.evolve_d:
            d_grow = sp.diff(O_grow, X).subs(X, X_d)                           # (K_g/p) d^(1-p)
            d_red = -self.lam_w * dd ** 2 * D_dyn / self.cg                     # non-associative (wattmeter)
            g_d = d_grow + d_red
        else:
            d_grow = d_red = g_d = sp.Integer(0)
        x = [sr, dd] if self.evolve_d else [sr]
        g = [g_rho, g_d] if self.evolve_d else [g_rho]
        self._sym = dict(sigma=sig, sigma_rho=sr, d=dd, x=x, f=f, g=g, f_diff=f_diff, f_dis=f_dis, f_gbs=f_gbs,
                         R=R, g_rho=g_rho, g_d=g_d, d_grow=d_grow, d_red=d_red, X_d=X_d, Psi_int=Psi_int,
                         Omega_diff=O_diff, Omega_glide=O_glide, Omega_gbs=O_gbs, Omega_rec=O_rec,
                         Omega_grow=O_grow, D_glide=D_glide, D_rec=D_rec, D_af=D_af, D_gbs=D_gbs, D_dyn=D_dyn,
                         sigma_d=sd)
        args = (sig, sr, dd)
        lam = lambda e: sp.lambdify(args, e, "numpy")                          # noqa: E731
        self._num = {k: lam(self._sym[k]) for k in ("f", "f_diff", "f_dis", "f_gbs", "R", "g_rho", "g_d", "d_grow",
                                                     "d_red", "D_glide", "D_rec", "D_af", "D_gbs", "D_dyn",
                                                     "sigma_d")}
        for k, e in (("diff", f_diff), ("gbs", f_gbs), ("dis", f_dis)):
            self._num["fs_" + k] = sp.lambdify(args, sp.diff(e, sig), "numpy")
        s_sym = sp.Symbol("s_eff", positive=True)
        self._g_of_s = sp.lambdify((sig, s_sym, dd), g_rho.subs(sr, sig - sd - s_sym), "numpy")
        self._rate_model = None

    # ------------------------------------------------------------------ rates and energetics
    def _d(self, d):
        return d if self.evolve_d else self.d0

    def rates(self, sigma, sig_rho, d=None):
        """All rates at a state (float): eps_v_dot and its three parts, sigma_rho_dot, d_dot (growth, reduction)."""
        d = self._d(self.d0 if d is None else d)
        out = {k: float(self._num[k](sigma, sig_rho, d)) for k in ("f", "f_diff", "f_dis", "f_gbs", "g_rho", "g_d",
                                                                   "d_grow", "d_red", "sigma_d")}
        return out

    def sigma_d(self, d):
        """Breithaupt grain-size threshold stress beta mu b / d [Pa]."""
        return self.beta * self.mu * self.b / d

    def dissipation_terms(self, sigma, sig_rho, d=None):
        """Second-law bookkeeping at a state. Returns the terms of
            D = sigma f_diff + (1 - lambda_w) D_dyn + L A_d^2                 (partition="dissipation")
        and the direct evaluation D_direct = sigma eps_v_dot - dPsi_int/dt = sigma f - sigma_rho g_rho/M - A_d d_dot,
        which must agree. For partition="work" the reduction term is -lambda_w sigma (f_dis + f_gbs) and D can be < 0."""
        d = self._d(self.d0 if d is None else d)
        r = self.rates(sigma, sig_rho, d)
        n = {k: float(self._num[k](sigma, sig_rho, d)) for k in ("D_glide", "D_rec", "D_af", "D_gbs", "D_dyn")}
        X_d = self.cg / d ** 2 if self.evolve_d else 0.0                # capillary force -A_d
        D_direct = sigma * r["f"] - sig_rho * r["g_rho"] / self.M + X_d * r["g_d"]
        D_diff = sigma * r["f_diff"]
        D_grow = X_d * r["d_grow"]
        D_red = X_d * r["d_red"]                        # = -lambda_w D_dyn  (<= 0: energy stored as boundary area)
        D_dis_all = n["D_glide"] + n["D_rec"] + n["D_af"] + n["D_gbs"]
        return dict(D_diff=D_diff, D_glide=n["D_glide"], D_rec=n["D_rec"], D_af=n["D_af"], D_gbs=n["D_gbs"],
                    D_grow=D_grow, D_red=D_red, D_terms=D_diff + D_dis_all + D_grow + D_red, D_direct=D_direct)

    # ------------------------------------------------------------------ steady state
    def _sr_ss(self, sigma, d):
        """Steady Taylor stress at fixed (sigma, d), solved for the effective stress
        sigma_eff = sigma - sigma_rho - sigma_d in log space (g_rho written in sigma_eff directly): near the threshold
        and at low bias sigma_eff/sigma_rho is far below
        double-precision resolution, so bracketing sigma_rho itself fails."""
        sd = self.sigma_d(d)
        hi = sigma - sd
        if hi <= 0:
            raise ValueError(f"bias {sigma:.3g} Pa below the dislocation threshold sigma_d = {sd:.3g} Pa")
        g = lambda lns: float(self._g_of_s(sigma, np.exp(lns), d))             # noqa: E731
        lo_s, hi_s = np.log(hi) - 120.0, np.log(hi * (1 - 1e-9))
        if not (g(lo_s) < 0 < g(hi_s)):
            raise ValueError("steady Taylor stress not bracketed")
        s = np.exp(brentq(g, lo_s, hi_s, xtol=1e-15, rtol=1e-15, maxiter=800))
        return hi - s

    def steady_state(self, sigma):
        """Steady state at bias sigma [Pa]: dict(sig_rho, d, f, f_diff, f_dis, f_gbs), polished at 40 digits."""
        if not self.evolve_d:
            sr = self._sr_ss(sigma, self.d0); d = self.d0
            xs = self.rate_model().steady_state(sigma, [sr])
            sr = float(xs[0])
        else:
            d_min = self.beta * self.mu * self.b / sigma * 1.01
            def h(lnd):
                d = np.exp(lnd)
                return float(self._num["g_d"](sigma, self._sr_ss(sigma, d), d)) * d ** (self.p_g - 1)
            lo, hi = np.log(d_min), np.log(10.0)
            if h(lo) <= 0:
                raise ValueError("no steady grain size above the dislocation threshold")
            lnd = brentq(h, lo, hi, xtol=1e-14, rtol=1e-15, maxiter=500)
            d = float(np.exp(lnd)); sr = self._sr_ss(sigma, d)
            xs = self.rate_model().steady_state(sigma, [sr, d])
            sr, d = float(xs[0]), float(xs[1])
        r = self.rates(sigma, sr, d)
        return dict(sig_rho=sr, d=d, f=r["f"], f_diff=r["f_diff"], f_dis=r["f_dis"], f_gbs=r["f_gbs"],
                    sigma_d=self.sigma_d(d))

    def wattmeter_d(self, sigma, edot_dyn):
        """Austin & Evans (2007) steady grain size for a dislocation-process rate edot_dyn = f_dis + f_gbs:
            d^(p+1) = c_gb gamma K_g / (p lambda_w sigma edot_dyn)   (independent closed form)."""
        return (self.cg * self.Kg / (self.p_g * self.lam_w * sigma * edot_dyn)) ** (1.0 / (self.p_g + 1.0))

    def hk03_dislocation_rate(self, sigma):
        """HK03 dry dislocation power law (VBRc transcription), for comparison with the Breithaupt steady rate."""
        c = self.c
        return c["hk03_dis_A"] * (sigma / 1e6) ** c["hk03_dis_n"] * np.exp(-(c["hk03_dis_Q"] + self.P * c["dis_V"])
                                                                              / (R_GAS * self.T))

    # ------------------------------------------------------------------ tangent
    def rate_model(self):
        """The model as a gsmq.linearise.SymbolicRateModel (f = eps_v_dot, g = (sigma_rho_dot[, d_dot]))."""
        if self._rate_model is None:
            from .linearise import SymbolicRateModel
            S = self._sym
            f, g = S["f"], S["g"]
            self._rate_model = SymbolicRateModel(S["sigma"], S["x"], f, g, self.E_U, name="CompositeCreepGSM")
        return self._rate_model

    def tangent_full(self, bias):
        """EXACT tangent about the steady state at `bias` [Pa] (uniaxial), from gsmq.linearise with x = (sigma_rho, d):
            J(w) = 1/E_U + dJ_dis/(1 + i w tau_dis) + dJ_d/(1 + i w tau_d) + 1/(i w eta).
        With grain-size evolution the grain-size mode has dJ_d < 0: after a stress increase the wattmeter shrinks the
        grains and creep ACCELERATES (weakening), which no spring-dashpot chain produces -- the non-associative
        reduction takes the tangent out of the linear-GSM class. The exact identity
            dJ_d/(1 + i w tau_d) + 1/(i w eta) = 1/(i w eta_s) + a_d / (i w (1 + i w tau_d)),
            1/eta_s = 1/eta + dJ_d/tau_d  (short-time viscosity, grains frozen),  a_d = 1/eta - 1/eta_s > 0,
        splits it into a GSM part and an inerter-like weakening element; J'' >= 0 still holds for every w (passive).
        Returns info (linearise dict + labels, eta_s, a_d, tau_d, steady)."""
        ss = self.steady_state(bias)
        x0 = [ss["sig_rho"], ss["d"]] if self.evolve_d else [ss["sig_rho"]]
        info = self.rate_model().linearise(bias, x0)
        gx = np.array(info["g_x"])
        labels = []
        for lam_n in info["lam"]:
            k = int(np.argmin([abs(np.log(lam_n / max(-gx[i, i], 1e-300))) for i in range(gx.shape[0])]))
            labels.append("dislocation" if k == 0 else "grain size")
        info["labels"], info["steady"] = labels, ss
        inv_s = info["inv_eta"] + sum(dj / t for dj, t, lb in zip(info["dJ"], info["tau"], labels) if lb == "grain size")
        info["eta_s"] = 1.0 / inv_s
        info["a_d"] = info["inv_eta"] - inv_s
        info["tau_d"] = next((t for t, lb in zip(info["tau"], labels) if lb == "grain size"), np.inf)
        # additive split of the frozen-grain tangent fluidity 1/eta_s by mechanism: only glide depends on sigma_rho,
        # so 1/eta_s = f_s,diff + f_s,gbs + [f_s,dis - f_rho g_sigma/g_rho] (fast dislocation mode eliminated)
        st = (bias, ss["sig_rho"], ss["d"])
        fs = {k: float(self._num["fs_" + k](*st)) for k in ("diff", "gbs", "dis")}
        info["fluidity_split"] = dict(diff=fs["diff"], gbs=fs["gbs"], dis=inv_s - fs["diff"] - fs["gbs"])
        return info

    def compliance_full(self, bias, omega, info=None):
        """Exact tangent compliance (uniaxial) J(w) including the grain-size weakening mode."""
        info = info or self.tangent_full(bias)
        return self.rate_model().compliance(info, omega)

    def tangent_gsm(self, bias):
        """GSM part of the exact tangent (uniaxial Young's compliance): the dislocation (back-stress) Kelvin mode(s)
        and the short-time dashpot eta_s, i.e. the tangent with the grains frozen at the steady d_ss. It differs from
        `compliance_full` only by the weakening element a_d/(i w (1 + i w tau_d)), which is small for w tau_d >> 1
        (tau_d = grain-size mode time: decades to 1e8 yr below ~10 MPa bias; see hybrid_compliance). Attributes:
        tangent_info, steady, mode_labels."""
        from .core import GSMModel
        info = self.tangent_full(bias)
        keep = [i for i, lb in enumerate(info["labels"]) if lb == "dislocation"]
        dJ = [info["dJ"][i] for i in keep]; tau = [info["tau"][i] for i in keep]
        if any(x <= 0 for x in dJ) or info["eta_s"] <= 0:
            raise ValueError(f"dislocation tangent not a GSM chain: dJ={dJ}, eta_s={info['eta_s']}")
        m = GSMModel.from_retardation(1.0 / self.E_U, dJ, tau, eta_ss=info["eta_s"],
                                      name=f"composite tangent (bias {bias/1e6:.3g} MPa)")
        m.tangent_info, m.steady, m.mode_labels = info, info["steady"], ["dislocation"] * len(keep)
        return m

    def hybrid_gsm(self, bias, fit: str | None = None, ntau: int = 150):
        """One SHEAR GSM from seismic to postseismic periods: the JF10 anelastic band (no Maxwell dashpot) at the
        steady grain size, in series with the creep tangent GSM mapped to shear (J_G = 3 J_E for the deviatoric creep
        compliance). Attributes: parts (dJ, tau per component, eta_G, weakening element a_G, tau_d), jf10, tangent,
        steady."""
        from .core import GSMModel
        from .materials import OlivineJF10
        tan = self.tangent_gsm(bias)
        info = tan.tangent_info
        d = tan.steady["d"]
        jf = OlivineJF10(T=self.T, P=self.P, d=d, fit=fit or self.c["jf10_fit"], ntau=ntau)
        dJ_c = 3.0 * np.array(tan.dJ_ret); tau_c = np.array(tan.tau_ret)
        eta_G = info["eta_s"] / 3.0
        dJ = np.concatenate([jf.dJ_ret, dJ_c]); tau = np.concatenate([jf.tau_ret, tau_c])
        m = GSMModel.from_retardation(jf.J_U, dJ, tau, eta_ss=eta_G,
                                      name=f"hybrid JF10 band + composite tangent (bias {bias/1e6:.3g} MPa)")
        split = info["fluidity_split"]; tot = sum(split.values())
        m.parts = dict(jf10=(jf.dJ_ret, jf.tau_ret), creep=(dJ_c, tau_c), eta_G=eta_G, J_U=jf.J_U,
                       a_G=3.0 * info["a_d"], tau_d=info["tau_d"],
                       dashpot_split={k: v / tot for k, v in split.items()})
        m.jf10, m.tangent, m.steady = jf, tan, tan.steady
        return m

    @staticmethod
    def hybrid_compliance(hyb, omega, weakening=True):
        """Exact shear compliance of the hybrid: the GSM part plus (if weakening) the grain-size element
        a_G / (i w (1 + i w tau_d))."""
        w = np.atleast_1d(np.asarray(omega, float))
        J = 1.0 / hyb.complex_modulus(w)
        if weakening and np.isfinite(hyb.parts["tau_d"]):
            J = J + hyb.parts["a_G"] / (1j * w * (1 + 1j * w * hyb.parts["tau_d"]))
        return J

    @staticmethod
    def loss_partition(hyb, omega):
        """Shares of the loss compliance J'' of a `hybrid_gsm` (GSM part) at angular frequencies omega: 'band'
        (JF10), 'dislocation' (back-stress mode) and the steady dashpot split into 'dashpot_diff', 'dashpot_gbs',
        'dashpot_dis' by the additive fluidity split. Shares sum to 1 and are also the shares of Q^-1 = J''/J'."""
        w = np.atleast_1d(np.asarray(omega, float))
        loss = lambda dJ, tau: np.sum(dJ[:, None] * w * tau[:, None] / (1 + (w * tau[:, None]) ** 2), 0)  # noqa: E731
        parts = {"band": loss(*hyb.parts["jf10"]), "dislocation": loss(*hyb.parts["creep"])}
        dash = 1.0 / (w * hyb.parts["eta_G"])
        for k, v in hyb.parts["dashpot_split"].items():
            parts["dashpot_" + k] = v * dash
        tot = sum(parts.values())
        return {k: v / tot for k, v in parts.items()}

    # ------------------------------------------------------------------ nonlinear forcing
    def transient(self, t, sigma_of_t, sr0, d0=None, f_ref=0.0, rtol=1e-11, max_step=None):
        """Integrate the nonlinear model under an applied stress history sigma_of_t(t) from (sigma_rho, d) =
        (sr0, d0). Integrated in deviation variables (sigma_rho - sr0, ln d, eps_v - f_ref t) so that the small
        oscillatory response is not swamped by the steady creep drift. Returns sigma_rho(t), d(t), eps_v(t)."""
        f, gr, gd = self._num["f"], self._num["g_rho"], self._num["g_d"]
        ev = self.evolve_d
        def rhs(tt, y):
            s = sigma_of_t(tt); sr = sr0 + y[0]; d = np.exp(y[1]) if ev else self.d0
            return [gr(s, sr, d), (gd(s, sr, d) / d) if ev else 0.0, f(s, sr, d) - f_ref]
        y0 = [0.0, np.log(d0 if (ev and d0 is not None) else self.d0), 0.0]
        kw = dict(rtol=rtol, atol=[1e-9, 1e-14, 1e-24], method="LSODA")
        if max_step:
            kw["max_step"] = max_step
        sol = solve_ivp(rhs, (t[0], t[-1]), y0, t_eval=t, **kw)
        if sol.status != 0:
            warnings.warn(sol.message)
        return sr0 + sol.y[0], np.exp(sol.y[1]), sol.y[2] + f_ref * (t - t[0])

    def forced_oscillation_full(self, f, sigA, sig_dc, ncyc=30, ppc=300, nharm=4):
        """Forced oscillation at fixed bias (pattern of DislocationCreep.forced_oscillation_full), started from the
        steady state: eps = sigma/E_U + eps_v, harmonics fitted jointly with a quadratic creep drift. Returns
        dict(Qinv = tan delta_1, E_eff = sigA/eps_1, THD). The tangent is its sigA -> 0 limit; note the AF term
        |f_dis| has a kink where glide reverses, so linearity requires sigA below the steady effective stress
        sigma_eff = sigma - sigma_rho - sigma_d (tens of Pa at MPa bias); above it the response is piecewise linear and
        departs from the tangent by O(sigma_rho/sigma_rho_max) independently of amplitude."""
        w = 2 * np.pi * f; tmax = ncyc / f
        ss = self.steady_state(sig_dc)
        t = np.linspace(0, tmax, ncyc * ppc)
        _, _, ev = self.transient(t, lambda tt: sig_dc + sigA * np.sin(w * tt), ss["sig_rho"], ss["d"],
                                  f_ref=ss["f"], max_step=1.0 / f / ppc)
        ev = ev - ss["f"] * t                                     # remove the known steady drift before fitting
        eps = sigA * np.sin(w * t) / self.E_U + ev
        m = t > 0.5 * tmax; tt = t[m]
        tc = (tt - tt.mean()) / (tt[-1] - tt[0])
        cols = []
        for k in range(1, nharm + 1):
            cols += [np.sin(k * w * tt), np.cos(k * w * tt)]
        cols += [np.ones_like(tt), tc, tc ** 2]
        coef, *_ = np.linalg.lstsq(np.stack(cols, 1), eps[m], rcond=None)
        a = np.hypot(coef[0:2 * nharm:2], coef[1:2 * nharm:2])
        delta = -np.arctan2(coef[1], coef[0])
        return dict(Qinv=float(np.tan(delta)), E_eff=float(sigA / a[0]),
                    THD=float(np.sqrt(np.sum(a[1:] ** 2)) / a[0]), steady=ss)
