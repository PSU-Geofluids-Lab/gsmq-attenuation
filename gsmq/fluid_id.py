"""gsmq.fluid_id: what bulk attenuation and bulk-modulus dispersion identify about a pore fluid when the fluid,
the permeability, the drainage length and the frame are all unknown.

Forward model: the exact drained-slab response of mesoscopic (wave-induced) flow,

    K*(w) = K_dry + alpha_B^2 M [1 - tanh(kL)/(kL)],   k = sqrt(i w / D),   D = kappa M / eta_f,
    1/M = (alpha_B - phi)/K_s + phi/K_f,   alpha_B = 1 - K_dry/K_s,

the same response as gsmq.MesoscopicFlowModel.modulus_exact, vectorised over parameter samples. The response
depends on the parameters only through the drained modulus K_dry, the strength alpha_B^2 M (which carries the fluid
compressibility) and the diffusion time L^2/D = L^2 eta_f/(kappa M); kappa, eta_f and L enter only through that time.

Posterior: Gaussian errors in ln Q_K^-1 and relative errors in K'(f), independent priors (log-uniform, uniform or
truncated normal), sampled by adaptive importance sampling (population Monte Carlo: a Gaussian proposal in the
unconstrained coordinates, refitted to the weighted samples at each iteration, weights = prior x likelihood /
proposal). Returns weighted samples and the effective sample size.
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi
NAMES = ("K_dry", "K_s", "phi", "K_f", "eta_f", "kappa", "L")


def slab_modulus(f, K_dry, K_s, phi, K_f, eta_f, kappa, L):
    """Complex bulk modulus K*(f) [Pa] of the drained slab; parameters are arrays of shape (n,), f of shape (m,).
    Returns shape (n, m)."""
    p = [np.atleast_1d(np.asarray(x, float)) for x in (K_dry, K_s, phi, K_f, eta_f, kappa, L)]
    K_dry, K_s, phi, K_f, eta_f, kappa, L = np.broadcast_arrays(*p)
    aB = 1.0 - K_dry / K_s
    M = 1.0 / ((aB - phi) / K_s + phi / K_f)
    D = kappa * M / eta_f
    z = np.sqrt(1j * TWO_PI * np.asarray(f, float)[None, :] / D[:, None]) * L[:, None]
    return K_dry[:, None] + (aB ** 2 * M)[:, None] * (1.0 - np.tanh(z) / z)


def diffusion_time(K_dry, K_s, phi, K_f, eta_f, kappa, L):
    """L^2 / D [s], the single time scale through which kappa, eta_f and L enter."""
    aB = 1.0 - np.asarray(K_dry, float) / K_s
    M = 1.0 / ((aB - phi) / K_s + phi / K_f)
    return np.asarray(L, float) ** 2 * eta_f / (np.asarray(kappa, float) * M)


def gassmann_strength(K_dry, K_s, phi, K_f):
    """alpha_B^2 M [Pa], the drained-to-undrained increment of the bulk modulus."""
    aB = 1.0 - np.asarray(K_dry, float) / K_s
    return aB ** 2 / ((aB - phi) / K_s + phi / np.asarray(K_f, float))


def synthetic_data(f, truth: dict, sig_lnQ: float, sig_K: float, seed: int = 0):
    """Q_K^-1(f) with log-normal noise sig_lnQ and K'(f) with relative noise sig_K, from the exact slab."""
    Kt = slab_modulus(f, *[truth[k] for k in NAMES])[0]
    rng = np.random.default_rng(seed)
    q = Kt.imag / Kt.real * np.exp(sig_lnQ * rng.standard_normal(Kt.size))
    k = Kt.real * (1.0 + sig_K * rng.standard_normal(Kt.size))
    return q, k


# ---- priors: name -> ("logu", lo, hi) | ("u", lo, hi) | ("norm", mean, sd, lo, hi) | ("fixed", value)
def _to_z(kind, x):
    return np.log(x) if kind == "logu" else x


def _from_z(kind, z):
    return np.exp(z) if kind == "logu" else z


def _log_prior_z(spec, z):
    """Log prior density in the unconstrained coordinate z (log x for log-uniform)."""
    kind = spec[0]
    if kind == "logu":
        lo, hi = np.log(spec[1]), np.log(spec[2])
        return np.where((z >= lo) & (z <= hi), -np.log(hi - lo), -np.inf)
    if kind == "u":
        lo, hi = spec[1], spec[2]
        return np.where((z >= lo) & (z <= hi), -np.log(hi - lo), -np.inf)
    if kind == "norm":
        m, s, lo, hi = spec[1:]
        return np.where((z >= lo) & (z <= hi), -0.5 * ((z - m) / s) ** 2, -np.inf)
    raise ValueError(kind)


def _sample_prior_z(spec, n, rng):
    kind = spec[0]
    if kind == "logu":
        return rng.uniform(np.log(spec[1]), np.log(spec[2]), n)
    if kind == "u":
        return rng.uniform(spec[1], spec[2], n)
    if kind == "norm":
        m, s, lo, hi = spec[1:]
        z = m + s * rng.standard_normal(n)
        return np.clip(z, lo, hi)
    raise ValueError(kind)


def posterior(f, q_obs, sig_lnQ, priors: dict, *, K_obs=None, sig_K=None, n=200_000, n_iter=4, seed=0,
              chunk=100_000, inflate=1.5):
    """Weighted posterior samples of the slab parameters given Q_K^-1 data (and optionally K' data).

    priors: one entry per name in NAMES (see the prior kinds above). Iteration 0 samples the prior; each later
    iteration samples a Gaussian (covariance x inflate^2) fitted to the previous weighted samples, in the
    unconstrained coordinates, and reweights by prior x likelihood / proposal. Returns dict with 'samples' (name ->
    array), 'weights' (normalised), 'ess' and 'ess_history'."""
    f = np.asarray(f, float)
    lq = np.log(np.asarray(q_obs, float))
    free = [k for k in NAMES if priors[k][0] != "fixed"]
    rng = np.random.default_rng(seed)

    def loglike(Z):
        x = {k: (_from_z(priors[k][0], Z[:, free.index(k)]) if k in free else np.full(Z.shape[0], priors[k][1]))
             for k in NAMES}
        out = np.empty(Z.shape[0])
        for a in range(0, Z.shape[0], chunk):
            s = slice(a, a + chunk)
            with np.errstate(all="ignore"):
                Km = slab_modulus(f, *[x[k][s] for k in NAMES])
                ll = -0.5 * np.sum(((np.log(Km.imag / Km.real) - lq) / sig_lnQ) ** 2, axis=1)
                if K_obs is not None:
                    ll += -0.5 * np.sum(((Km.real - K_obs) / (sig_K * np.asarray(K_obs))) ** 2, axis=1)
            out[s] = np.where(np.isfinite(ll), ll, -np.inf)
        return out, x

    def logprior(Z):
        return sum(_log_prior_z(priors[k], Z[:, i]) for i, k in enumerate(free))

    Z = np.column_stack([_sample_prior_z(priors[k], n, rng) for k in free])
    logq = logprior(Z)                                  # proposal = prior at iteration 0
    ess_hist = []
    for it in range(n_iter + 1):
        ll, x = loglike(Z)
        lw = logprior(Z) + ll - logq
        lw = np.where(np.isfinite(lw), lw, -np.inf)
        w = np.exp(lw - lw.max())
        w /= w.sum()
        ess_hist.append(float(1.0 / np.sum(w ** 2)))
        if it == n_iter:
            break
        mu = w @ Z
        C = np.cov(Z.T, aweights=w) * inflate ** 2 + 1e-12 * np.eye(len(free))
        Z = rng.multivariate_normal(mu, C, size=n)
        Ci = np.linalg.inv(C)
        dz = Z - mu
        logq = -0.5 * np.einsum("ij,jk,ik->i", dz, Ci, dz) - 0.5 * np.linalg.slogdet(2 * np.pi * C)[1]
    return dict(samples=x, weights=w, ess=ess_hist[-1], ess_history=ess_hist)


def wquantile(x, w, q):
    """Weighted quantiles q of samples x."""
    i = np.argsort(x)
    c = np.cumsum(w[i])
    return np.interp(np.atleast_1d(q), c / c[-1], np.asarray(x)[i])
