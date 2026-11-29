"""
gsmq.learned: learned (neural-network) GSM potentials, the data-driven alternative to analytic forms.

The GSM forward map is potentials -> relaxation spectrum -> M(omega), Q^-1. Nothing requires the
potentials to be analytic (Andrade, Burgers, ...). Here the relaxation spectrum is produced by an
INPUT-CONVEX NEURAL NETWORK (ICNN; Amos, Xu & Kolter 2017) of an external condition vector
(temperature, melt fraction, water, ...). What makes it admissible *by construction* is the OUTPUT layer:

  (1) the per-mode strengths are Delta_n = C_u sigmoid(s) softmax(z)_n, so Delta_n >= 0 and
      sum Delta_n < C_u for ANY weights => M''(omega) >= 0 and Q^-1 >= 0 (thermodynamic admissibility)
      for every network output, because each mode is then a positive Debye term of an exact GSM
      (positive K, H in the mode basis) and C_relax > 0.
  (2) Separately, the hidden activations are softplus (convex, non-decreasing) and the hidden->output
      weights are non-negative (|W| parameterisation), so the logits z and s are CONVEX functions of the
      condition vector (the ICNN property; the sigmoid and softmax that follow do not preserve convexity).
      This regularises how the spectrum varies with conditions; it is NOT what makes a single
      spectrum admissible -- (1) alone does that.

Pure numpy/scipy (no autodiff dependency): the spectrum->Q^-1 map is analytic and differentiable in
its parameters, so a learned spectrum can be fit to data by least squares (`fit_admissible_spectrum`)
or supplied by a trained network (`ICNNSpectrum`). This realises the paper's data-driven-learning
approach while keeping the released package light.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares
from .core import GSMModel

__all__ = ["ICNNSpectrum", "fit_admissible_spectrum", "fit_arrhenius_spectrum"]


def _softplus(x):
    return np.logaddexp(0.0, x)


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, float)))


def _softmax(z):
    z = np.asarray(z, float)
    e = np.exp(z - z.max())
    return e / e.sum()


class ICNNSpectrum:
    """
    Input-convex neural network mapping a condition vector x -> an admissible relaxation spectrum
    {Delta_n >= 0} on a fixed log-tau grid, and hence a GSM. Every weight setting yields a valid GSM.

    Parameters
    ----------
    n_cond   : int    dimension of the condition vector (e.g. [T_norm, phi])
    n_modes  : int    number of relaxation modes (fixed log-tau grid)
    n_hidden : int    hidden width
    tau_min, tau_max : float   relaxation-time grid bounds [s]
    C_u      : float  unrelaxed modulus [Pa]
    """

    def __init__(self, n_cond=1, n_modes=32, n_hidden=16, tau_min=1e-3, tau_max=1e3,
                 C_u=1.0, seed=0):
        self.tau = np.logspace(np.log10(tau_min), np.log10(tau_max), n_modes)
        self.C_u = float(C_u)
        self.n_cond, self.n_modes, self.n_hidden = n_cond, n_modes, n_hidden
        rng = np.random.default_rng(seed)
        self.W1 = 0.5 * rng.standard_normal((n_hidden, n_cond))
        self.b1 = np.zeros(n_hidden)
        self.W2 = 0.3 * rng.standard_normal((n_modes, n_hidden))   # mode-shape logits
        self.b2 = np.zeros(n_modes)
        self.Ws = 0.3 * rng.standard_normal(n_hidden)              # total-strength head
        self.bs = -1.5                                            # start at ~18% of C_u

    def spectrum(self, x):
        """Condition x -> (tau_n, Delta_n). Total strength sum(Delta_n)=C_u*sigmoid(.)<C_u, distributed
        by softmax, so Delta_n>=0 AND C_relax=C_u-sum(Delta_n)>0 => Q^-1>=0 for ANY weights."""
        x = np.atleast_1d(np.asarray(x, float))
        h = _softplus(self.W1 @ x + self.b1)              # convex, non-decreasing
        dC = self.C_u * _sigmoid(np.abs(self.Ws) @ h + self.bs)   # total relaxation strength in (0,C_u)
        Delta = dC * _softmax(np.abs(self.W2) @ h + self.b2)      # |W| => ICNN; softmax => shape, sum=1
        return self.tau, Delta

    def build(self, x):
        """Return the GSMModel for condition x."""
        tau, Delta = self.spectrum(x)
        return GSMModel.from_spectrum(tau, Delta, C_u=self.C_u, name="LearnedGSM")

    def Qinv(self, x, omega):
        """Q^-1(w) of the admissible GSM built for condition x."""
        return self.build(x).Qinv(omega)

    # ---- weight (un)packing + supervised training ----
    def _get_w(self):
        return np.concatenate([self.W1.ravel(), self.b1, self.W2.ravel(), self.b2,
                               self.Ws, [self.bs]])

    def _set_w(self, p):
        nh, nc, nm = self.n_hidden, self.n_cond, self.n_modes
        i = 0
        self.W1 = p[i:i+nh*nc].reshape(nh, nc); i += nh*nc
        self.b1 = p[i:i+nh]; i += nh
        self.W2 = p[i:i+nm*nh].reshape(nm, nh); i += nm*nh
        self.b2 = p[i:i+nm]; i += nm
        self.Ws = p[i:i+nh]; i += nh
        self.bs = float(p[i])

    def train(self, conditions, omega, Qinv_data, l2=1e-4, maxiter=400):
        """Supervised fit of the network weights to (condition -> Q^-1(omega)) data.

        conditions : list of condition vectors x_i
        omega      : (nω,) angular-frequency grid (shared)
        Qinv_data  : list of measured/target Q^-1(omega) arrays, one per condition
        Minimises the summed squared log-Q^-1 misfit + L2 weight penalty (L-BFGS-B). Admissibility
        (Delta_n>=0, C_relax>0) holds throughout training by construction. Returns self;
        stores self.train_loss."""
        from scipy.optimize import minimize
        omega = np.atleast_1d(np.asarray(omega, float))
        conds = [np.atleast_1d(np.asarray(c, float)) for c in conditions]
        logd = [np.log(np.clip(np.asarray(q, float), 1e-12, None)) for q in Qinv_data]

        def loss(p):
            self._set_w(p); e = 0.0
            for c, ld in zip(conds, logd):
                lq = np.log(np.clip(self.build(c).Qinv(omega), 1e-12, None))
                e += float(np.sum((lq - ld)**2))
            return e + l2 * float(np.sum(p**2))

        res = minimize(loss, self._get_w(), method="L-BFGS-B",
                       options={"maxiter": maxiter, "maxfun": 50000})
        self._set_w(res.x); self.train_loss = float(res.fun)
        return self


def fit_admissible_spectrum(omega, Qinv_target, tau_min=1e-3, tau_max=1e3, n_modes=40,
                            C_u=1.0, smooth=1e-3, seed=0):
    """
    Learn an admissible relaxation spectrum that reproduces a target Q^-1(omega) curve.

    Parameterises Delta_n = C_u sigmoid(s) softmax(theta)_n on a fixed log-tau grid (so Delta_n >= 0 and
    sum Delta_n < C_u for any (theta, s): the learned model is a thermodynamically admissible solid by
    construction, C_relax > 0, and cannot represent a fluid) and fits (theta, s) by least squares on
    log Q^-1, with a mild second-difference smoothness penalty `smooth` on theta (= on ln Delta_n). Returns the
    fitted GSMModel. This is the non-parametric demonstration of the data-driven approach; the
    parametric/condition-generalising version is `ICNNSpectrum`.
    """
    omega = np.atleast_1d(np.asarray(omega, float))
    q_t = np.asarray(Qinv_target, float)
    tau = np.logspace(np.log10(tau_min), np.log10(tau_max), n_modes)
    logq_t = np.log(np.clip(q_t, 1e-12, None))

    def spectrum(p):                                 # p = [theta_1..theta_n, s]
        dC = C_u * _sigmoid(p[-1])                   # total strength in (0, C_u) => C_relax>0
        return dC * _softmax(p[:-1])

    def model_logQ(p):
        m = GSMModel.from_spectrum(tau, spectrum(p), C_u=C_u)
        return np.log(np.clip(m.Qinv(omega), 1e-12, None))

    def resid(p):
        r = model_logQ(p) - logq_t
        reg = smooth * np.diff(p[:-1], 2)            # penalise spectral roughness
        return np.concatenate([r, reg])

    rng = np.random.default_rng(seed)
    p0 = np.concatenate([0.1 * rng.standard_normal(n_modes), [-1.5]])
    sol = least_squares(resid, p0, method="trf", max_nfev=8000)
    model = GSMModel.from_spectrum(tau, spectrum(sol.x), C_u=C_u, name="LearnedGSM(fit)")
    model.fit_cost = float(np.sqrt(np.mean((model_logQ(sol.x) - logq_t)**2)))
    return model


def fit_arrhenius_spectrum(T_list, omega, Qinv_list, T_ref, C_u=1.0,
                           tau_min=1e-3, tau_max=1e3, n_modes=40, smooth=1e-3,
                           Ea_R0=3.6e4, fit_C_u=False, seed=0):
    """
    Physically-parameterised inversion: fit ONE reference relaxation spectrum {Delta_n} at T_ref PLUS
    an activation energy E_a jointly to Q^-1(omega) measured at SEVERAL temperatures. At temperature T
    the reference spectrum is slid uniformly in time by Arrhenius time--temperature superposition,
        tau_n(T) = tau_n * exp[(E_a/R)(1/T - 1/T_ref)],
    so E_a is RECOVERED FROM THE DATA rather than assumed. This is the "third" inverse problem of the
    SI (parameterised, multi-condition): it bridges the single-state spectrum back to a law tau(T) and
    expresses the temperature dependence as a recoverable physical constant E_a instead of an opaque
    mode-reweighting.

    SELF-CONSISTENCY NOTE.  C_u is the UNRELAXED (anharmonic) modulus. Its physically correct value
    comes from a mineral-physics elastic database at (P, T, composition) -- NOT from rho*Vs^2, which is
    the finite-frequency, anelastically RELAXED modulus (C_u minus dispersion). Q^-1 alone barely
    constrains the absolute C_u (it couples to sum Delta_n), so prefer to SET C_u externally;
    fit_C_u=True is offered for exploration only. Velocity and Q^-1 are the real and imaginary parts of
    one complex modulus (Kramers--Kronig), so using both is a CONSISTENCY check, not two independent
    constraints -- see the SI section "From attenuation to potentials".

    Parameters
    ----------
    T_list    : sequence of temperatures [K]
    omega     : (nw,) shared angular-frequency grid [rad/s]
    Qinv_list : list of Q^-1(omega) arrays, one per temperature
    T_ref     : reference temperature for the recovered spectrum [K]
    C_u       : unrelaxed modulus [Pa] (set externally; see note)
    fit_C_u   : if True, also fit a scalar multiplier on C_u (exploration only)

    Returns
    -------
    dict with: Ea_R [K], Ea_kJ [kJ/mol], ref_model (GSMModel at T_ref), C_u, tau_ref, Delta,
               predict(T) -> GSMModel at temperature T, and rms_logQ (joint log-misfit).
    """
    R = 8.314
    omega = np.atleast_1d(np.asarray(omega, float))
    T_list = [float(T) for T in T_list]
    logq = [np.log(np.clip(np.asarray(q, float), 1e-12, None)) for q in Qinv_list]
    tau = np.logspace(np.log10(tau_min), np.log10(tau_max), n_modes)
    nreg = max(n_modes - 2, 0)

    def unpack(p):
        theta = p[:n_modes]; s = p[n_modes]; ea = p[n_modes + 1] * 1e4    # ea param ~O(1) -> E_a/R [K]
        cu = (C_u * np.exp(p[n_modes + 2])) if fit_C_u else C_u
        Delta = cu * _sigmoid(s) * _softmax(theta)                        # Delta_n>=0, sum<C_u
        return Delta, cu, ea

    def resid(p):
        Delta, cu, ea = unpack(p)
        m = GSMModel.from_spectrum(tau, Delta, C_u=cu)
        blocks = []
        for T, ld in zip(T_list, logq):
            a = np.exp(ea * (1.0 / T - 1.0 / T_ref))                      # Arrhenius time shift
            blocks.append(np.log(np.clip(m.Qinv(omega, tau_scale=a), 1e-12, None)) - ld)
        if nreg:
            blocks.append(smooth * np.diff(p[:n_modes], 2))
        return np.concatenate(blocks)

    rng = np.random.default_rng(seed)
    p0 = list(0.1 * rng.standard_normal(n_modes)) + [-1.0, Ea_R0 / 1e4]
    if fit_C_u:
        p0 = p0 + [0.0]
    sol = least_squares(resid, np.array(p0), method="trf", x_scale="jac", max_nfev=20000)
    Delta, cu, ea = unpack(sol.x)
    ref = GSMModel.from_spectrum(tau, Delta, C_u=cu, name="ArrheniusGSM(T_ref)")

    def predict(T):
        a = np.exp(ea * (1.0 / float(T) - 1.0 / T_ref))
        return GSMModel.from_spectrum(tau * a, Delta, C_u=cu, name=f"ArrheniusGSM(T={T:g}K)")

    r = resid(sol.x)
    data_res = r[:-nreg] if nreg else r
    return dict(Ea_R=float(ea), Ea_kJ=float(ea * R / 1e3), ref_model=ref, C_u=float(cu),
                tau_ref=tau, Delta=Delta, predict=predict,
                rms_logQ=float(np.sqrt(np.mean(data_res ** 2))))
