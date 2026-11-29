"""
gsmq.fit: fit the two potentials of a linear GSM to data (time series or Q^-1(f)).

Why this is possible. Every admissible relaxation spectrum {tau_n, Delta_n >= 0} is the spectrum of a GSM. One
realisation is the generalized Maxwell (Wiechert) gauge, in which internal variable n is the viscous strain of
one Maxwell arm:
    Psi = 1/2 C_r eps^2 + 1/2 sum_n Delta_n (eps - alpha_n)^2,     Phi = 1/2 sum_n eta_n alpha_n_dot^2,
    eta_n = Delta_n tau_n,  i.e.  K = diag(Delta),  H = diag(Delta tau),  B = -Delta,  C_u = C_r + sum Delta.
Any other gauge alpha -> T alpha gives the same response (Paper 1, limit ii). Fitting the potentials of a linear
GSM is therefore fitting non-negative strengths on a fixed grid of times, and for the three data types below the
response function is LINEAR in those strengths: each fit is a non-negative least-squares (NNLS) problem, convex, with a
unique minimiser for a given smoothing weight, and admissible (causal, passive, Kramers-Kronig) by construction.

(A) Strain-controlled time series (stress relaxation, constant strain rate, any strain history):
        sigma(t) = C_r eps(t) + sum_n Delta_n q_n(t),     q_n(t) = int_0^t exp(-(t-s)/tau_n) deps(s);
    unknowns C_r >= 0 (omit for a fluid) and Delta_n >= 0.                       -> fit_strain_controlled
(B) Stress-controlled time series (creep, stress steps, any stress history):
        eps(t) = J_U sigma(t) + sum_k dJ_k [sigma(t) - p_k(t)] + phi int_0^t sigma ds,
        p_k(t) = int_0^t exp(-(t-s)/tau_k) dsigma(s),   phi = 1/eta;
    unknowns J_U, dJ_k, phi >= 0: a generalized Burgers chain (GSMModel.from_retardation). -> fit_stress_controlled
    In (A) and (B) the convolution integrals are evaluated EXACTLY for inputs that are linear between samples
    (the recursion of gsmq.readouts.boltzmann_stress_spectral); a non-zero first sample is a step at t = t[0].
(C) Frequency-domain data, Q^-1(f), optionally with the storage modulus M'(f) or the phase velocity V(f) and the
    density (exact conversion |M| = rho V^2 cos^2(delta/2), M' = |M| cos(delta), tan(delta) = Q^-1):
        M'(w) = C_r + sum_n Delta_n w^2 tau_n^2/(1 + w^2 tau_n^2),   M''(w) = sum_n Delta_n w tau_n/(1 + w^2 tau_n^2).
    With M' (or V) the unknowns are absolute moduli. With Q^-1 alone the rows Q_i M'_i - M''_i = 0 are homogeneous
    and the scale is fixed by C_u = 1: only Delta_n/C_u is identifiable (Paper 1, limit i). The rows are weighted
    by 1/(sigma_lnQ Q_i M'_i), updated iteratively, so the misfit is the relative error of Q^-1.   -> fit_frequency

Regularisation. A curvature penalty lam s^2 ||L Delta||^2 on the strengths per unit ln tau (L = second difference
on the uniform ln-tau grid; s^2 = mean squared column norm of the weighted design matrix, so lam is dimensionless).
smooth="auto" applies the discrepancy principle: the largest lam whose mean squared weighted residual does not
exceed the noise variance by more than two standard deviations of a chi-square per datum. The noise is the
value given or, if none is given, estimated from the least-smoothed fit.

What the data identify (FitResult.identified): absolute moduli from (A), (B) and from (C) with M' or V; only
Delta_n/C_u from Q^-1 alone; the spectrum only inside the sensitivity window, tau in [t_res, T_rec] for a time
series (t_res the first sampling interval, T_rec the record length) and [1/(2 pi f_max), 1/(2 pi f_min)] for
frequency data. Outside the window the penalty decides; FitResult.ensemble makes that visible by refitting at
smoothing weights x0.1 and x10 and with noise-resampled data (parametric bootstrap). The ensemble does not vary
the FORM of the penalty (here: curvature of Delta per unit ln tau, which lets the spectrum decay to zero beyond
the window), so outside the window its spread is a lower bound on the extrapolation error, not an estimate of it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import nnls

from .core import GSMModel

__all__ = ["FitResult", "fit_strain_controlled", "fit_stress_controlled", "fit_time_series", "fit_frequency",
           "exp_convolution", "modulus_from_velocity", "wiechert_potentials", "burgers_potentials",
           "tau_grid"]

_TWO_PI = 2.0 * np.pi


# ============================================================================================ building blocks
def tau_grid(tau_lo: float, tau_hi: float, per_decade: int = 8, extend: float = 1.0) -> np.ndarray:
    """Log-uniform grid of relaxation times covering [tau_lo, tau_hi] widened by `extend` decades on each side."""
    if not (0 < tau_lo < tau_hi):
        raise ValueError("need 0 < tau_lo < tau_hi")
    a, b = np.log10(tau_lo) - extend, np.log10(tau_hi) + extend
    n = max(int(np.ceil((b - a) * per_decade)) + 1, 3)
    return np.logspace(a, b, n)


def exp_convolution(t, x, tau) -> np.ndarray:
    """q_n(t_k) = int_{t_0}^{t_k} exp(-(t_k - s)/tau_n) dx(s) for an input x that is linear between samples and
    jumps from 0 to x[0] at t_0. Exact (no quadrature error) for such inputs. Returns an array (len(t), len(tau)).

    Recursion over one interval h with slope r: q <- exp(-h/tau) q + r tau (1 - exp(-h/tau))."""
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    tau = np.atleast_1d(np.asarray(tau, float))
    if t.ndim != 1 or t.shape != x.shape:
        raise ValueError("t and x must be 1-D arrays of equal length")
    h = np.diff(t)
    if np.any(h <= 0):
        raise ValueError("t must increase strictly")
    E = np.exp(-h[:, None] / tau[None, :])                    # (N-1, n)
    G = -np.expm1(-h[:, None] / tau[None, :]) * tau[None, :]  # tau (1 - E)
    r = np.diff(x) / h                                        # slopes
    out = np.empty((t.size, tau.size))
    q = np.full(tau.size, x[0])
    out[0] = q
    for k in range(h.size):
        q = E[k] * q + r[k] * G[k]
        out[k + 1] = q
    return out


def _cumtrapz0(t, x):
    """int_{t_0}^{t_k} x ds for x linear between samples (exact), starting at 0."""
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    return np.concatenate([[0.0], np.cumsum(0.5 * (x[1:] + x[:-1]) * np.diff(t))])


def modulus_from_velocity(V, Qinv, rho):
    """Exact storage modulus from phase velocity, Q^-1 and density (e^{+i w t}; k = w sqrt(rho/M*)):
    |M| = rho V^2 cos^2(delta/2), M' = |M| cos(delta), M'' = |M| sin(delta), tan(delta) = Q^-1."""
    V = np.asarray(V, float)
    d = np.arctan(np.asarray(Qinv, float))
    Mabs = rho * V ** 2 * np.cos(d / 2) ** 2
    return Mabs * np.cos(d), Mabs * np.sin(d)


def _second_difference(n):
    L = np.zeros((max(n - 2, 0), n))
    for i in range(n - 2):
        L[i, i:i + 3] = (1.0, -2.0, 1.0)
    return L


def _nnls_penalised(A, y, reg_cols, lam, s2):
    """min ||A x - y||^2 + lam s2 ||L x[reg_cols]||^2,  x >= 0. Columns are rescaled to unit norm for
    conditioning; the penalty acts on the unscaled unknowns. Returns x (unscaled)."""
    m, p = A.shape
    c = np.linalg.norm(A, axis=0)
    c[c == 0] = 1.0
    As = A / c
    rows = [As]
    rhs = [y]
    if lam > 0 and reg_cols.stop - reg_cols.start >= 3:
        nr = reg_cols.stop - reg_cols.start
        L = np.zeros((nr - 2, p))
        L[:, reg_cols] = _second_difference(nr) / c[reg_cols][None, :]
        rows.append(np.sqrt(lam * s2) * L)
        rhs.append(np.zeros(nr - 2))
    xs, _ = nnls(np.vstack(rows), np.concatenate(rhs), maxiter=50 * p)
    return xs / c


def _choose_lambda(solve, lam_grid, m, noise_var):
    """Discrepancy principle. `solve(lam)` returns (x, rss) with rss the weighted residual sum of squares
    (weights 1/noise when the noise is known, 1 otherwise). Returns (lam, x, rss, scan, noise_var_used)."""
    scan = [(lam, *solve(lam)) for lam in lam_grid]
    rss = np.array([s[2] for s in scan])
    if noise_var is None:                                     # estimate from the least-smoothed fit
        x0 = scan[0][1]
        k = max(int(np.count_nonzero(x0)), 1)
        noise_var = rss[0] / max(m - k, 1)
    tol = noise_var * (1.0 + 2.0 * np.sqrt(2.0 / m))
    ok = np.where(rss / m <= tol)[0]
    i = int(ok[-1]) if ok.size else int(np.argmin(rss))
    lam, x, r = scan[i]
    return lam, x, r, (np.array([s[0] for s in scan]), rss / m), noise_var


_LAM_GRID = np.logspace(-8, 4, 25)


# ============================================================================================ result object
@dataclass
class FitResult:
    """Outcome of a fit. `model` is an admissible GSMModel; for Q^-1-only fits it is normalised (C_u = 1)."""
    model: GSMModel
    kind: str                         # "strain", "stress" or "frequency"
    normalised: bool                  # True: only Delta_n / C_u identified (Q^-1 alone)
    tau: np.ndarray                   # grid of relaxation (A, C) or retardation (B) times
    weights: np.ndarray               # Delta_n (A, C) or dJ_k (B) on the grid
    smooth: float                     # smoothing weight used
    noise: float                      # noise s.d. (data units for A, B; ln Q for C)
    window: tuple                     # sensitivity window (tau_lo, tau_hi) [s]
    rms: float                        # rms residual (data units; ln Q for C)
    chi2_red: float                   # mean squared residual / noise^2
    data: dict = field(default_factory=dict)
    scan: tuple = ()                  # (lam_grid, mean squared weighted residual)
    extras: dict = field(default_factory=dict)
    _refit: object = None             # callable(y_perturbed, lam) -> FitResult (used by ensemble)

    # --------------------------------------------------------------------------------- response functions
    def readouts(self, f=None, t=None):
        """Exact response functions of the fitted GSM: dict(f, Qinv, M_prime, t, G, J). Normalised by C_u if normalised."""
        from .readouts import creep_compliance, relaxation_modulus
        m = self.model
        out = {}
        if f is not None:
            w = _TWO_PI * np.asarray(f, float)
            out.update(f=np.asarray(f, float), Qinv=m.Qinv(w), M_prime=m.M_prime(w))
        if t is not None:
            t = np.asarray(t, float)
            out.update(t=t, G=relaxation_modulus(m, t), J=creep_compliance(m, t))
        return out

    def in_window(self, tau_or_period):
        x = np.asarray(tau_or_period, float)
        return (x >= self.window[0]) & (x <= self.window[1])

    # --------------------------------------------------------------------------------- uncertainty
    def ensemble(self, n_boot: int = 20, lam_factors=(0.1, 1.0, 10.0), seed: int = 0):
        """Refit with noise-resampled data (parametric bootstrap about the fitted response) at smoothing weights
        lam x lam_factors. Returns a list of FitResult. Inside the window the members agree to within the noise;
        outside it they differ by as much as the penalty allows."""
        if self._refit is None:
            raise RuntimeError("this FitResult cannot be refitted")
        rng = np.random.default_rng(seed)
        members = []
        for fac in lam_factors:
            for _ in range(n_boot):
                members.append(self._refit(rng, self.smooth * fac))
        return members

    def ensemble_readouts(self, f=None, t=None, n_boot: int = 20, lam_factors=(0.1, 1.0, 10.0), seed: int = 0,
                          q=(16, 50, 84)):
        """Percentiles over the ensemble of Q^-1(f), M'(f), G(t), J(t)."""
        mem = self.ensemble(n_boot=n_boot, lam_factors=lam_factors, seed=seed)
        stacks = {}
        for r in mem:
            for k, v in r.readouts(f=f, t=t).items():
                if k in ("f", "t"):
                    continue
                stacks.setdefault(k, []).append(v)
        return {k: np.percentile(np.array(v), q, axis=0) for k, v in stacks.items()}

    # --------------------------------------------------------------------------------- potentials
    def potentials(self, gauge: str = "maxwell", prune: float = 1e-12):
        """The fitted potentials as matrices (K, H, B, C_u) in a chosen gauge (both generate the same spectrum):
        'maxwell' (Wiechert: alpha_n = viscous strain of Maxwell arm n) or 'burgers' (generalized Burgers chain:
        beta_k = strain of Kelvin element k, plus a Maxwell dashpot for a fluid)."""
        if gauge == "maxwell":
            return wiechert_potentials(self.model, prune=prune)
        if gauge == "burgers":
            return burgers_potentials(self.model, prune=prune)
        raise ValueError("gauge must be 'maxwell' or 'burgers'")

    # --------------------------------------------------------------------------------- what is identified
    def identified(self) -> dict:
        """What this data set constrains, as numbers and one sentence per item."""
        m = self.model
        lo, hi = self.window
        fluid = m.C_relax == 0.0
        unit = "C_u" if self.normalised else "Pa"
        items = {
            "absolute_moduli": not self.normalised,
            "C_u": m.C_u, "C_r": m.C_relax, "fluid": fluid,
            "window_tau_s": (lo, hi),
            "window_f_Hz": (1.0 / (_TWO_PI * hi), 1.0 / (_TWO_PI * lo)),
            "strength_in_window": float(m.Delta_n[(m.tau_n >= lo) & (m.tau_n <= hi)].sum()),
            "strength_total": float(m.Delta_n.sum()),
        }
        if fluid:
            items["eta_ss"] = float(np.sum(m.Delta_n * m.tau_n))
        txt = []
        if self.normalised:
            txt.append("Q^-1 alone fixes only the strengths relative to the unrelaxed modulus (Delta_n/C_u); the "
                       "absolute moduli need velocity, a storage modulus or a stress-strain record.")
        else:
            txt.append(f"Absolute moduli are identified: C_u = {m.C_u:.4g} {unit}, C_r = {m.C_relax:.4g} {unit}.")
        txt.append(f"The spectrum is constrained for tau between {lo:.3g} and {hi:.3g} s (frequencies "
                   f"{items['window_f_Hz'][0]:.3g}-{items['window_f_Hz'][1]:.3g} Hz); outside that window the "
                   "smoothing penalty, not the data, sets it. The ensemble spread there reflects the noise and the "
                   "penalty weight but not the form of the penalty, so it is a lower bound on the error of any "
                   "extrapolation.")
        if fluid:
            txt.append(f"The fit is a fluid (C_r = 0) with steady viscosity {items['eta_ss']:.3g} "
                       f"{'C_u s' if self.normalised else 'Pa s'}; whether the true material flows is decided by "
                       "data longer than the record, not by this fit.")
        txt.append("Only the quadratic part of the potentials at this state is identified (linear data); its "
                   "matrices are fixed only up to a change of internal variables.")
        items["text"] = txt
        return items


# ============================================================================================ (A), (B) time series
def _prepare_series(t, x, y, baseline):
    t = np.asarray(t, float).ravel()
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    if not (t.shape == x.shape == y.shape):
        raise ValueError("t, input and response must have equal length")
    if t.size < 5:
        raise ValueError("need at least 5 samples")
    good = np.isfinite(t) & np.isfinite(x) & np.isfinite(y)
    t, x, y = t[good], x[good], y[good]
    order = np.argsort(t, kind="stable")
    t, x, y = t[order], x[order], y[order]
    keep = np.concatenate([[True], np.diff(t) > 0])           # drop duplicate times
    t, x, y = t[keep] - t[keep][0], x[keep], y[keep]
    if baseline == "first":                                   # start from equilibrium at the first sample
        x, y = x - x[0], y - y[0]
    elif baseline != "none":
        raise ValueError("baseline must be 'none' or 'first'")
    return t, x, y


def _series_window(t):
    """(t_res, T_rec): the first sampling interval after t_0 (a mode faster than it has relaxed before the first
    sample after a step and cannot be told from the elastic response), and the record length."""
    h = np.diff(t)
    return float(max(h[0], h.min())), float(t[-1] - t[0])


def _thin_rows(n, max_rows):
    if n <= max_rows:
        return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, max_rows)).astype(int))


def fit_strain_controlled(t, strain, stress, *, tau=None, fluid: bool = False, smooth="auto", noise=None,
                          baseline: str = "none", per_decade: int = 8, extend: float = 1.0,
                          max_rows: int = 4000) -> FitResult:
    """Fit an admissible GSM to a strain-controlled record: stress(t) is the response to the imposed strain(t).

    Model: sigma = C_r eps + sum_n Delta_n q_n(t) (module docstring, A); fluid=True fixes C_r = 0.
    tau: relaxation-time grid [s] (default: the sensitivity window widened by `extend` decades).
    smooth: curvature weight (dimensionless) or "auto" (discrepancy principle). noise: stress noise s.d. [stress
    units] if known. baseline="first" subtracts the first sample (equilibrium at t_0); "none" treats a non-zero
    first sample as a step from an unloaded state at t_0. Units are those of the inputs (e.g. Pa and strain)."""
    t, eps, sig = _prepare_series(t, strain, stress, baseline)
    t_res, T = _series_window(t)
    tau = tau_grid(t_res, T, per_decade, extend) if tau is None else np.sort(np.asarray(tau, float))
    Q = exp_convolution(t, eps, tau)
    A_full = Q if fluid else np.column_stack([eps, Q])
    reg = slice(0, tau.size) if fluid else slice(1, 1 + tau.size)
    rows = _thin_rows(t.size, max_rows)
    w = 1.0 / noise if noise else 1.0
    A, y = A_full[rows] * w, sig[rows] * w
    s2 = float(np.mean(np.sum(A[:, reg] ** 2, axis=0)))

    def solve(lam):
        x = _nnls_penalised(A, y, reg, lam, s2)
        r = A @ x - y
        return x, float(r @ r)

    if smooth == "auto":
        lam, x, rss, scan, nv = _choose_lambda(solve, _LAM_GRID, y.size, None if noise is None else 1.0)
    else:
        lam = float(smooth)
        x, rss = solve(lam)
        scan, nv = (), (1.0 if noise else rss / max(y.size - np.count_nonzero(x), 1))
    noise_sd = float(noise) if noise else float(np.sqrt(nv))
    Cr = 0.0 if fluid else float(x[0])
    D = x[reg]
    model = _model_from_relaxation(tau, D, Cr)
    pred = A_full @ x
    resid = pred - sig
    res = FitResult(model=model, kind="strain", normalised=False, tau=tau, weights=D, smooth=lam,
                    noise=noise_sd, window=(t_res, T), rms=float(np.sqrt(np.mean(resid ** 2))),
                    chi2_red=float(np.mean(resid ** 2) / noise_sd ** 2), scan=scan,
                    data=dict(t=t, input=eps, response=sig, fitted=pred, input_name="strain",
                              response_name="stress"),
                    extras=dict(C_r=Cr))

    def refit(rng, lam_b):
        yb = (pred[rows] + noise_sd * rng.standard_normal(rows.size)) * w
        xb = _nnls_penalised(A, yb, reg, lam_b, s2)
        mb = _model_from_relaxation(tau, xb[reg], 0.0 if fluid else float(xb[0]))
        return FitResult(model=mb, kind="strain", normalised=False, tau=tau, weights=xb[reg], smooth=lam_b,
                         noise=noise_sd, window=(t_res, T), rms=np.nan, chi2_red=np.nan)
    res._refit = refit
    return res


def fit_stress_controlled(t, stress, strain, *, tau=None, steady_flow: bool = True, smooth="auto", noise=None,
                          baseline: str = "none", per_decade: int = 8, extend: float = 1.0,
                          max_rows: int = 4000) -> FitResult:
    """Fit an admissible GSM to a stress-controlled record: strain(t) is the response to the imposed stress(t).

    Model (module docstring, B): eps = J_U sigma + sum_k dJ_k [sigma - p_k] + phi int sigma dt, a generalized
    Burgers chain; steady_flow=False fixes phi = 1/eta = 0 (a solid). tau is the RETARDATION-time grid. Other
    arguments as fit_strain_controlled (noise in strain units)."""
    t, sig, eps = _prepare_series(t, stress, strain, baseline)
    t_res, T = _series_window(t)
    tau = tau_grid(t_res, T, per_decade, extend) if tau is None else np.sort(np.asarray(tau, float))
    P = exp_convolution(t, sig, tau)
    cols = [sig, sig[:, None] - P]
    if steady_flow:
        cols.append(_cumtrapz0(t, sig))
    A_full = np.column_stack([cols[0], cols[1]] + ([cols[2]] if steady_flow else []))
    reg = slice(1, 1 + tau.size)
    rows = _thin_rows(t.size, max_rows)
    w = 1.0 / noise if noise else 1.0
    A, y = A_full[rows] * w, eps[rows] * w
    s2 = float(np.mean(np.sum(A[:, reg] ** 2, axis=0)))

    def solve(lam):
        x = _nnls_penalised(A, y, reg, lam, s2)
        r = A @ x - y
        return x, float(r @ r)

    if smooth == "auto":
        lam, x, rss, scan, nv = _choose_lambda(solve, _LAM_GRID, y.size, None if noise is None else 1.0)
    else:
        lam = float(smooth)
        x, rss = solve(lam)
        scan, nv = (), (1.0 if noise else rss / max(y.size - np.count_nonzero(x), 1))
    noise_sd = float(noise) if noise else float(np.sqrt(nv))
    model = _model_from_retardation(x, tau, steady_flow)
    pred = A_full @ x
    resid = pred - eps
    res = FitResult(model=model, kind="stress", normalised=False, tau=tau, weights=x[reg], smooth=lam,
                    noise=noise_sd, window=(t_res, T), rms=float(np.sqrt(np.mean(resid ** 2))),
                    chi2_red=float(np.mean(resid ** 2) / noise_sd ** 2), scan=scan,
                    data=dict(t=t, input=sig, response=eps, fitted=pred, input_name="stress",
                              response_name="strain"),
                    extras=dict(J_U=float(x[0]), eta=(1.0 / x[-1] if steady_flow and x[-1] > 0 else np.inf)))

    def refit(rng, lam_b):
        yb = (pred[rows] + noise_sd * rng.standard_normal(rows.size)) * w
        xb = _nnls_penalised(A, yb, reg, lam_b, s2)
        mb = _model_from_retardation(xb, tau, steady_flow)
        return FitResult(model=mb, kind="stress", normalised=False, tau=tau, weights=xb[reg], smooth=lam_b,
                         noise=noise_sd, window=(t_res, T), rms=np.nan, chi2_red=np.nan)
    res._refit = refit
    return res


def fit_time_series(t, strain, stress, control: str, **kw) -> FitResult:
    """Dispatch on the controlled variable: control='strain' (stress is the response) or 'stress'."""
    if control == "strain":
        return fit_strain_controlled(t, strain, stress, **kw)
    if control == "stress":
        return fit_stress_controlled(t, stress, strain, **kw)
    raise ValueError("control must be 'strain' or 'stress'")


def _model_from_relaxation(tau, D, Cr, prune=1e-12):
    D = np.asarray(D, float)
    tot = D.sum()
    if tot <= 0:
        raise ValueError("no anelastic relaxation resolved: all strengths are zero")
    keep = D > prune * tot
    return GSMModel.from_spectrum(tau[keep], D[keep], C_u=Cr + D[keep].sum(), name="GSM(fit)")


def _model_from_retardation(x, tau, steady_flow, prune=1e-12):
    J_U = float(x[0])
    dJ = np.asarray(x[1:1 + tau.size], float)
    phi = float(x[-1]) if steady_flow else 0.0
    if J_U <= 0:
        raise ValueError("instantaneous compliance not resolved (J_U = 0): the first sampling interval is too "
                         "long to separate the elastic jump from the fastest retardation; sample the loading step "
                         "more finely or start the tau grid below the first interval")
    keep = dJ > prune * max(dJ.sum(), 1e-300)
    if not np.any(keep) and phi == 0:
        raise ValueError("no anelastic response resolved")
    if not np.any(keep):                                      # pure Maxwell body: one tiny Kelvin mode is not needed
        keep = np.zeros_like(dJ, bool)
        keep[np.argmax(tau)] = True
        dJ = dJ.copy()
        dJ[keep] = 1e-12 * J_U
    eta = 1.0 / phi if phi > 0 else np.inf
    return GSMModel.from_retardation(J_U, dJ[keep], tau[keep], eta_ss=eta, name="GSM(fit, creep)")


# ============================================================================================ (C) frequency data
def fit_frequency(f, Qinv, *, M_prime=None, V=None, rho=None, sigma_lnQ=None, sigma_lnM=0.01, fluid=False,
                  tau=None, smooth="auto", per_decade: int = 8, extend: float = 1.5, n_irls: int = 8) -> FitResult:
    """Fit an admissible GSM to Q^-1(f) [f in Hz], optionally with M'(f) [Pa] or V(f) [m/s] and rho [kg m^-3].

    Without M' or V the fit is normalised (C_u = 1, only Delta_n/C_u identified). sigma_lnQ: s.d. of ln Q^-1
    (scalar or per point; estimated if None). sigma_lnM: s.d. of ln M' when M' or V is given. fluid=True fixes
    C_r = 0. Rows are weighted for relative error and the weights are iterated (IRLS) n_irls times."""
    f = np.asarray(f, float).ravel()
    q = np.asarray(Qinv, float).ravel()
    if f.shape != q.shape or f.size < 3:
        raise ValueError("need >= 3 frequencies and matching Q^-1")
    if np.any(f <= 0) or np.any(q <= 0):
        raise ValueError("frequencies and Q^-1 must be positive")
    if V is not None:
        if rho is None:
            raise ValueError("V needs rho")
        M_prime, _ = modulus_from_velocity(V, q, rho)
    absolute = M_prime is not None
    if absolute:
        Mp_obs = np.asarray(M_prime, float).ravel()
        if Mp_obs.shape != f.shape:
            raise ValueError("M_prime/V must match f")
    order = np.argsort(f)
    f, q = f[order], q[order]
    if absolute:
        Mp_obs = Mp_obs[order]
    sq = None if sigma_lnQ is None else np.broadcast_to(np.asarray(sigma_lnQ, float), f.shape)[order]
    w = _TWO_PI * f
    lo, hi = 1.0 / (_TWO_PI * f.max()), 1.0 / (_TWO_PI * f.min())
    tau = tau_grid(lo, hi, per_decade, extend) if tau is None else np.sort(np.asarray(tau, float))
    wt = w[:, None] * tau[None, :]
    Kp = wt ** 2 / (1 + wt ** 2)                               # dM'/dDelta_n
    Kpp = wt / (1 + wt ** 2)                                   # dM''/dDelta_n
    ncol = tau.size + (0 if fluid else 1)
    reg = slice(0, tau.size) if fluid else slice(1, 1 + tau.size)

    def assemble(x_prev, sqv):
        Ap = Kp if fluid else np.column_stack([np.ones_like(f), Kp])
        App = Kpp if fluid else np.column_stack([np.zeros_like(f), Kpp])
        sqv = np.ones_like(f) if sqv is None else sqv
        if absolute:
            A = np.vstack([Ap / (Mp_obs * sigma_lnM)[:, None], App / (q * Mp_obs * sqv)[:, None]])
            y = np.concatenate([1.0 / sigma_lnM * np.ones_like(f), 1.0 / sqv])
            return A, y
        Mp = np.ones_like(f) if x_prev is None else Ap @ x_prev
        Mp = np.clip(Mp, 1e-6, None)
        A_h = (q[:, None] * Ap - App) / (q * Mp * sqv)[:, None]  # homogeneous: Q M' - M'' = 0
        wn = 1e3 * np.sqrt(f.size) * float(np.max(np.abs(A_h)) if A_h.size else 1.0)
        A = np.vstack([A_h, wn * np.ones((1, ncol))])          # normalisation C_r + sum Delta = 1
        y = np.concatenate([np.zeros(f.size), [wn]])
        return A, y

    def solve_once(lam, sqv):
        x = None
        for _ in range(n_irls if not absolute else 1):
            A, y = assemble(x, sqv)
            s2 = float(np.mean(np.sum(A[:f.size if not absolute else None, reg] ** 2, axis=0)))
            x = _nnls_penalised(A, y, reg, lam, s2)
        return x

    def lnq_resid(x):
        m = _model_from_relaxation(tau, x[reg], 0.0 if fluid else float(x[0]))
        r = np.log(m.Qinv(w)) - np.log(q)
        if absolute:
            r = np.concatenate([r, np.log(m.M_prime(w)) - np.log(Mp_obs)])
        return r, m

    nd = f.size * (2 if absolute else 1)

    def solve(lam):
        x = solve_once(lam, sq)
        r, _ = lnq_resid(x)
        if absolute:
            r = r / np.concatenate([sq if sq is not None else np.ones_like(f), sigma_lnM * np.ones_like(f)])
        elif sq is not None:
            r = r / sq
        return x, float(r @ r)

    known = sq is not None
    if smooth == "auto":
        lam, x, rss, scan, nv = _choose_lambda(solve, _LAM_GRID, nd, 1.0 if known else None)
    else:
        lam = float(smooth)
        x, rss = solve(lam)
        scan, nv = (), (1.0 if known else rss / max(nd - np.count_nonzero(x), 1))
    r, model = lnq_resid(x)
    if not absolute:                                           # exact normalisation C_u = 1
        model = _model_from_relaxation(tau, x[reg] / model.C_u, (0.0 if fluid else float(x[0])) / model.C_u)
    rq = r[:f.size]
    noise_lnQ = float(np.median(sq)) if known else float(np.sqrt(nv))
    pred_q = model.Qinv(w)
    res = FitResult(model=model, kind="frequency", normalised=not absolute, tau=tau,
                    weights=x[reg] / (1.0 if absolute else (x[reg].sum() + (0.0 if fluid else x[0]))), smooth=lam, noise=noise_lnQ, window=(lo, hi),
                    rms=float(np.sqrt(np.mean(rq ** 2))), chi2_red=float(np.mean(rq ** 2) / noise_lnQ ** 2),
                    scan=scan, data=dict(f=f, Qinv=q, Qinv_fit=pred_q,
                                         M_prime=(Mp_obs if absolute else None),
                                         M_prime_fit=(model.M_prime(w) if absolute else None)),
                    extras=dict(C_r=model.C_relax))

    def refit(rng, lam_b):
        qb = pred_q * np.exp(noise_lnQ * rng.standard_normal(f.size))
        kw = dict(sigma_lnQ=noise_lnQ, sigma_lnM=sigma_lnM, fluid=fluid, tau=tau, smooth=lam_b, n_irls=n_irls)
        if absolute:
            Mb = model.M_prime(w) * np.exp(sigma_lnM * rng.standard_normal(f.size))
            out = fit_frequency(f, qb, M_prime=Mb, **kw)
        else:
            out = fit_frequency(f, qb, **kw)
        out._refit = None
        return out
    res._refit = refit
    return res


# ============================================================================================ potentials, two gauges
def wiechert_potentials(model: GSMModel, prune: float = 1e-12) -> dict:
    """Generalized Maxwell (Wiechert) gauge of a GSM: alpha_n is the viscous strain of Maxwell arm n,
        Psi = 1/2 C_r eps^2 + 1/2 sum Delta_n (eps - alpha_n)^2,   Phi = 1/2 sum eta_n alpha_n_dot^2,
        K = diag(Delta), H = diag(Delta tau), B = -Delta, C_u.
    Returns dict(K, H, B, C_u, C_r, tau, Delta, eta) with the springs and dashpots of each arm."""
    D, tau = model.Delta_n, model.tau_n
    keep = D > prune * D.sum()
    D, tau = D[keep], tau[keep]
    return dict(K=np.diag(D), H=np.diag(D * tau), B=-D, C_u=model.C_u, C_r=model.C_relax, tau=tau, Delta=D,
                eta=D * tau, gauge="maxwell")


def burgers_potentials(model: GSMModel, prune: float = 1e-12) -> dict:
    """Generalized Burgers-chain gauge: an elastic spring G_U = C_u in series with Kelvin elements (k_k = 1/dJ_k,
    eta_k = tau_k/dJ_k) and, for a fluid, a Maxwell dashpot eta_ss:
        Psi = 1/2 G_U (eps - sum beta)^2 + 1/2 sum k_k beta_k^2,
        Phi = 1/2 sum eta_k beta_k_dot^2 [+ 1/2 eta_ss b_dot^2].
    Returns dict(K, H, B, C_u, tau_ret, dJ, k, eta, eta_ss)."""
    tr, dJ, eta_ss = model.retardation_spectrum()
    keep = dJ > prune * max(dJ.sum(), 1e-300)
    tr, dJ = tr[keep], dJ[keep]
    G_U = model.C_u
    k = 1.0 / dJ
    eta = tr / dJ
    if np.isfinite(eta_ss):
        k = np.append(k, 0.0)
        eta = np.append(eta, eta_ss)
    n = k.size
    return dict(K=G_U * np.ones((n, n)) + np.diag(k), H=np.diag(eta), B=-G_U * np.ones(n), C_u=G_U,
                tau_ret=tr, dJ=dJ, k=k, eta=eta, eta_ss=eta_ss, gauge="burgers")
