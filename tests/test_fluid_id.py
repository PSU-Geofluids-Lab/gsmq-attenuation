"""gsmq.fluid_id: the vectorised slab equals the package model, the response depends on kappa, eta_f and L only through
the diffusion time, and a small posterior run identifies the fluid (water vs CO2) but not the permeability.
These are the claims of the fluid-identification example (Paper 2 SI; Paper 1 Section 5)."""
import numpy as np
import pytest

import gsmq
from gsmq import fluid_id as F

WATER = dict(K_dry=25e9, K_s=60e9, phi=0.05, K_f=2.2e9, eta_f=5e-4, kappa=1e-16, L=0.5)
CO2 = dict(WATER, K_f=0.5e9, eta_f=7e-5)
F_BAND = np.logspace(-3, 1, 17)


def _priors(logs=False):
    p = dict(K_dry=("u", 15e9, 35e9), K_s=("fixed", 60e9), phi=("u", 0.02, 0.15), K_f=("logu", 2e7, 3e9),
             eta_f=("logu", 1e-5, 2e-3), kappa=("logu", 1e-18, 1e-13), L=("logu", 0.1, 5.0))
    if logs:
        p["phi"] = ("norm", 0.05, 0.01, 0.02, 0.15)
        p["K_dry"] = ("norm", 25e9, 1.5e9, 15e9, 35e9)
    return p


def test_vectorised_slab_equals_package_model():
    m = gsmq.MesoscopicFlowModel(*[WATER[k] for k in F.NAMES])
    w = 2 * np.pi * F_BAND
    K = F.slab_modulus(F_BAND, *[WATER[k] for k in F.NAMES])[0]
    assert np.max(np.abs(K / m.modulus_exact(w) - 1)) < 1e-12
    assert np.max(np.abs(K.imag / K.real / m.Qinv(w) - 1)) < 0.02          # the GSM (Prony) form, 200 modes
    assert abs(F.gassmann_strength(WATER["K_dry"], WATER["K_s"], WATER["phi"], WATER["K_f"])
               - (m.C_u - m.C_relax)) < 1e-6 * m.C_u


def test_kappa_eta_L_enter_only_through_the_diffusion_time():
    base = F.slab_modulus(F_BAND, *[WATER[k] for k in F.NAMES])[0]
    for a, b in ((10.0, 1.0), (0.1, 3.0), (100.0, 0.5)):        # kappa x a, eta x b, L chosen to keep L^2 eta/kappa
        p = dict(WATER, kappa=WATER["kappa"] * a, eta_f=WATER["eta_f"] * b, L=WATER["L"] * np.sqrt(a / b))
        K = F.slab_modulus(F_BAND, *[p[k] for k in F.NAMES])[0]
        assert np.max(np.abs(K / base - 1)) < 1e-12
    p = dict(WATER, kappa=WATER["kappa"] * 10)                    # a change of the time alone moves the response
    K = F.slab_modulus(F_BAND, *[p[k] for k in F.NAMES])[0]
    assert np.max(np.abs(K.imag / base.imag - 1)) > 0.5


@pytest.fixture(scope="module")
def runs():
    out = {}
    for name, truth, logs in (("W", WATER, False), ("C", CO2, True)):
        q, k = F.synthetic_data(F_BAND, truth, 0.10, 0.02, seed=1)
        out[name] = F.posterior(F_BAND, q, 0.10, _priors(logs), K_obs=k, sig_K=0.02, n=300_000, n_iter=6, seed=3)
    return out


def test_water_identified_permeability_not(runs):
    r = runs["W"]
    s, w = r["samples"], r["weights"]
    assert r["ess"] > 500
    lo, hi = F.wquantile(s["K_f"], w, [0.025, 0.975])
    assert lo < WATER["K_f"] < hi
    assert np.sum(w[s["K_f"] > 1e9]) > 0.8                         # water-like
    k16, k84 = np.log10(F.wquantile(s["kappa"], w, [0.16, 0.84]))
    assert k84 - k16 > 1.5                                          # permeability not identified
    t = F.diffusion_time(*[s[n] for n in F.NAMES])
    t16, t84 = np.log10(F.wquantile(t, w, [0.16, 0.84]))
    t_true = np.log10(F.diffusion_time(*[WATER[n] for n in F.NAMES]))
    assert t84 - t16 < 0.15 and t16 - 0.1 < t_true < t84 + 0.1      # the diffusion time is


def test_co2_with_logs_is_not_mistaken_for_water(runs):
    s, w = runs["C"]["samples"], runs["C"]["weights"]
    assert np.sum(w[s["K_f"] > 1e9]) < 0.05
    lo, hi = F.wquantile(s["K_f"], w, [0.025, 0.975])
    assert lo < CO2["K_f"] < hi and hi < WATER["K_f"]
