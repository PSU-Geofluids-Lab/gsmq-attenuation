"""
gsmq.inversion: inverting Q^-1(f) data with the non-parametric spectrum inversion and the (T, grain size) grid
posterior of Paper 1 (Sec. inversion, Fig. synthinv; repro/paper1/fig_synth_inversion.py,
inversion_identifiability.py, inversion_ql6_prem.py, thermometry_joint.py).

(i) SPECTRUM (no microphysics). `fit_admissible_pruned` wraps gsmq.learned.fit_admissible_spectrum (admissible
    spectrum Delta_n >= 0, sum Delta_n < C_u on a fixed log-tau grid, least squares in ln Q^-1 plus a curvature
    penalty on ln Delta_n) and then drops near-empty modes (Delta_n <= prune x total): modes carrying < 1e-10 of
    the strength change M(w) by < 1e-9 C_u, but between near-degenerate poles they make the retardation root search
    miss roots. Q^-1 is a ratio, so only Delta_n/C_u is identifiable; `normalised_readouts` propagates a GSM EXACTLY
    to Q^-1(f), the relaxation modulus G(t)/C_u and the creep compliance J(t) C_u:
        G(t)/C_u = (C_r + sum_n Delta_n exp(-t/tau_n))/C_u,
        J(t) C_u = (J_U + sum_k dJ_k (1 - exp(-t/tau'_k)) + t/eta_ss) C_u    (retardation spectrum of the GSM).
    `sumrule_error` is the relative violation of J(inf) = 1/C_r (solid): a missed retardation root shows up there.
(ii) STATE (T, ln d) on a grid. Gaussian likelihood in ln Q^-1 (`lnQ_loglik`), uniform prior in T and
    log-uniform prior in d on d_prior (a mask on a log-spaced d grid, `prior_mask`, 0.1 % tolerance at the ends),
    `grid_posterior` returns the joint posterior, the T marginal (mean, sd, cdf) and the ln d marginal. Two
    normalisations are kept because the papers' figures use both: normalize="joint" returns p normalised to unit
    sum (fig_synth_inversion); normalize="marginal" returns p scaled to max 1 and normalises the marginals
    (inversion_identifiability, thermometry_joint, inversion_ql6_prem, thermometry.invert_temperature).
    `ridge_line`: the maximum-likelihood temperature at each d and its slope dT/dln d (for JF10-type laws
    ~ m_a R T^2/(E + P V*)); `prior_limited_sd` = |slope| ln(d_hi/d_lo)/sqrt(12), the T sd a flat ridge would give
    from the log-uniform prior alone. `refine_log_interp` interpolates ln Q^-1 linearly in ln d onto a finer grid
    (ln Q^-1 is almost exactly linear in ln d at fixed T for grain-size-scaled laws). `state_stats`: over noise
    realisations, the median T sd, the median sd ACROSS the ridge (T minus the noise-free ridge temperature) and the
    coverage of the central credible interval. `hpd_levels`: the density thresholds of the highest-posterior-density
    regions enclosing given probabilities (cells weighted by their measure), for contouring 68/95 per cent regions.
"""
from __future__ import annotations
import numpy as np

from .core import GSMModel

__all__ = ["normalised_readouts", "sumrule_error", "fit_admissible_pruned", "lognormal_data", "lnQ_loglik",
           "prior_mask", "grid_posterior", "credible_interval", "ridge_line", "prior_limited_sd",
           "refine_log_interp", "state_stats", "hpd_levels", "hpd_contour_levels"]


# ============================================================================ (i) spectrum inversion
def normalised_readouts(m, f, t):
    """Exact response functions of a GSM normalised by C_u: (Q^-1(f), G(t)/C_u, J(t) C_u); f in Hz, t in s."""
    tr, dJ, eta = m.retardation_spectrum()
    q = m.Qinv(2 * np.pi * np.asarray(f, float))
    G = (m.C_relax + np.sum(m.Delta_n[None] * np.exp(-t[:, None] / m.tau_n[None]), axis=1)) / m.C_u
    J = (1 / m.C_u + np.sum(dJ[None] * -np.expm1(-t[:, None] / tr[None]), axis=1) + t / eta) * m.C_u
    return q, G, J


def sumrule_error(m):
    """Relative error of the creep sum rule J(inf) = 1/C_r (solid) implied by the computed retardation spectrum
    (0 for a fluid, C_r = 0)."""
    tr, dJ, eta = m.retardation_spectrum()
    if m.C_relax <= 0:
        return 0.0
    return float(abs((1 / m.C_u + dJ.sum()) * m.C_relax - 1))


def fit_admissible_pruned(omega, q_obs, *, tau_min, tau_max, n_modes, smooth, seed=0, C_u=1.0, prune=1e-10):
    """Admissible-spectrum fit to Q^-1 data (gsmq.learned.fit_admissible_spectrum) followed by removal of the
    modes carrying <= prune of the total strength (module docstring). Returns (model, keep) where keep is the
    boolean mask of retained modes on the n_modes grid (model.tau_n = grid[keep])."""
    from .learned import fit_admissible_spectrum
    m = fit_admissible_spectrum(omega, q_obs, tau_min=tau_min, tau_max=tau_max, n_modes=n_modes, C_u=C_u,
                                smooth=smooth, seed=seed)
    keep = m.Delta_n > prune * m.Delta_n.sum()
    return GSMModel.from_spectrum(m.tau_n[keep], m.Delta_n[keep], C_u=C_u), keep


def lognormal_data(q_true, sig, xi):
    """Synthetic data with multiplicative log-normal noise: q_true exp(sig xi) (xi standard normal draws)."""
    return q_true * np.exp(sig * np.asarray(xi))


# ============================================================================ (ii) (T, d) grid posterior
def lnQ_loglik(Q, q_obs, sig):
    """Gaussian log-likelihood in ln Q^-1 summed over the last axis (frequencies): -0.5 sum((ln Q - ln q)/sig)^2.
    Q: model grid (..., n_f); q_obs: (n_f,)."""
    return -0.5 * np.sum(((np.log(Q) - np.log(q_obs)) / sig) ** 2, axis=-1)


def prior_mask(d_grid, d_prior):
    """Boolean mask of the grain sizes inside the log-uniform prior range d_prior = (lo, hi) (0.1 % end tolerance)."""
    lo, hi = d_prior
    return (d_grid >= lo * 0.999) & (d_grid <= hi * 1.001)


def grid_posterior(loglik, T_grid, d_grid, d_prior=None, normalize="joint"):
    """Posterior on a (d, T) grid from loglik[d, T]: uniform prior in T, log-uniform in d (d_grid log-spaced) over
    d_prior (None: the whole grid). normalize: "joint" (p sums to 1) or "marginal" (p has max 1 inside the prior;
    the marginals are normalised). Returns dict(p, pT, T_mean, T_sd, cdf (of T), pd, lnd_mean, lnd_sd)."""
    T_grid = np.asarray(T_grid, float); d_grid = np.asarray(d_grid, float)
    if d_prior is None:
        p = np.exp(loglik - loglik.max())
    else:
        sel = prior_mask(d_grid, d_prior)
        p = np.exp(loglik - loglik[sel].max()) * sel[:, None]
    if normalize == "joint":
        p /= p.sum()
        pT, pd = p.sum(axis=0), p.sum(axis=1)
    elif normalize == "marginal":
        pT = p.sum(axis=0); pT /= pT.sum(); pd = p.sum(axis=1); pd /= pd.sum()
    else:
        raise ValueError("normalize must be 'joint' or 'marginal'")
    mu = float(np.sum(pT * T_grid)); sd = float(np.sqrt(np.sum(pT * (T_grid - mu) ** 2)))
    ld = np.log(d_grid); mud = float(np.sum(pd * ld)); sdd = float(np.sqrt(np.sum(pd * (ld - mud) ** 2)))
    return dict(p=p, pT=pT, T_mean=mu, T_sd=sd, cdf=np.cumsum(pT), pd=pd, lnd_mean=mud, lnd_sd=sdd)


def hpd_levels(p, probs=(0.68, 0.95), weights=None):
    """Density thresholds of the highest-posterior-density (HPD) regions of a gridded density p.
    p: density on the grid (any normalisation); weights: measure of each cell (broadcastable to p; None = equal
    cells, e.g. uniform T x log-spaced d under a uniform-in-T, log-uniform-in-d prior). The cell masses p*weights
    are sorted in decreasing order of the DENSITY p, and for each probability c the threshold is the density of
    the cell at which the cumulative mass first reaches c of the total, so {p >= level} encloses c of the mass
    (to within one cell). Returns the levels in the order of probs (a larger probability gives a lower level)."""
    p = np.asarray(p, float)
    w = np.ones_like(p) if weights is None else np.broadcast_to(np.asarray(weights, float), p.shape)
    dens, mass = p.ravel(), (p * w).ravel()
    o = np.argsort(dens)[::-1]
    cm = np.cumsum(mass[o]); cm /= cm[-1]
    return [float(dens[o][min(np.searchsorted(cm, c), dens.size - 1)]) for c in probs]


def hpd_contour_levels(p, probs=(0.95, 0.68), weights=None):
    """HPD levels sorted increasing (as matplotlib contour needs), with their probabilities: (levels, probs)."""
    lv = hpd_levels(p, probs, weights)
    o = np.argsort(lv)
    return [lv[i] for i in o], [probs[i] for i in o]


def credible_interval(cdf, T_grid, cred):
    """Central credible interval (T_lo, T_hi) of probability cred from a T cdf on T_grid (linear interpolation)."""
    a = (1 - cred) / 2
    lo, hi = np.interp([a, 1 - a], cdf, T_grid)
    return float(lo), float(hi)


def ridge_line(loglik, T_grid, d_grid, mask=None):
    """Maximum-likelihood temperature at each grain size, and the slope dT/dln d of a straight-line fit over the
    grain sizes in `mask` (None: all). Returns (ridge_T, slope)."""
    ridge = np.asarray(T_grid)[np.argmax(loglik, axis=1)]
    sel = np.ones(len(d_grid), bool) if mask is None else mask
    return ridge, float(np.polyfit(np.log(np.asarray(d_grid)[sel]), ridge[sel], 1)[0])


def prior_limited_sd(slope, d_prior):
    """T sd implied by a ridge of slope dT/dln d under a log-uniform d prior alone: |slope| ln(hi/lo)/sqrt(12)."""
    lo, hi = d_prior
    return float(abs(slope) * np.log(hi / lo) / np.sqrt(12))


def refine_log_interp(d_grid, Q, n_fine):
    """Interpolate ln Q (Q[d, ...]) linearly in ln d onto n_fine log-spaced grain sizes spanning d_grid.
    Returns (d_fine, Q_fine)."""
    dg = np.asarray(d_grid, float)
    df = np.logspace(np.log10(dg[0]), np.log10(dg[-1]), n_fine)
    x, xf = np.log(dg), np.log(df)
    i = np.clip(np.searchsorted(x, xf) - 1, 0, x.size - 2)
    w = ((xf - x[i]) / (x[i + 1] - x[i])).reshape((-1,) + (1,) * (np.ndim(Q) - 1))
    lq = np.log(Q)
    return df, np.exp((1 - w) * lq[i] + w * lq[i + 1])


def state_stats(T_grid, d_grid, Q, q_true, levels, xi, *, d_prior, cred, T_true):
    """Posterior summaries of the (T, d) inversion over noise realisations (module docstring).
    Q[d, T, f]: model grid; q_true: noise-free data; levels: noise sds of ln Q^-1; xi: (n_draw, n_f) standard
    normal draws (reused at every level). Returns (by_level, ridge_T, slope, prior_limited_T_sd); by_level[s] =
    dict(T_sd_median, across_ridge_sd_median, T_mean_median, coverage)."""
    Tg = np.asarray(T_grid, float)
    ll0 = lnQ_loglik(Q, q_true, 1.0)
    ridge, slope = ridge_line(ll0, Tg, d_grid, prior_mask(d_grid, d_prior))     # noise-free ML T at each d
    out = {}
    for s in levels:
        sdT, sdX, cov, mus = [], [], [], []
        for x in xi:
            g = grid_posterior(lnQ_loglik(Q, lognormal_data(q_true, s, x), s), Tg, d_grid, d_prior, "joint")
            p = g["p"]
            dev = Tg[None, :] - ridge[:, None]
            mX = np.sum(p * dev); sdX.append(float(np.sqrt(np.sum(p * (dev - mX) ** 2))))
            sdT.append(g["T_sd"]); mus.append(g["T_mean"])
            tlo, thi = credible_interval(g["cdf"], Tg, cred)
            cov.append(bool(tlo <= T_true <= thi))
        out[s] = dict(T_sd_median=float(np.median(sdT)), across_ridge_sd_median=float(np.median(sdX)),
                      T_mean_median=float(np.median(mus)), coverage=float(np.mean(cov)))
    return out, ridge, slope, prior_limited_sd(slope, d_prior)
