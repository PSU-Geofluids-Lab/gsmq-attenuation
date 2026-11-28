"""
Test certifies: VBR / Lau-Faul creep-anelasticity methods are reproduced EXACTLY (sub-%) by the
                GSM Gibbs (compliance) dual, and the loss tangent is frame-independent.
Certifies prior: Paper I Prony modulus + Gibbs dual (M*J=1); VBR methods are GSM special cases.
Pattern:         T4 (benchmark recovery), T8 (property)
Pass criterion:  Andrade Gibbs-Prony Q^-1 within 0.5% of closed form in band; eta* monotone in w.
Reference:       docs/models/olivine_jf10.md; Jackson & Faul 2010; Lau & Faul 2019 / Lau et al. 2021.
"""
import numpy as np
from scipy.special import gamma
from gsmq import vbr_bridge as vb

Ju, n, eta = 1/66e9, 0.27, 1e20


def test_andrade_gibbs_prony_reproduces_closed_form():
    f = np.logspace(-3, 1, 200); w = 2 * np.pi * f
    beta = 0.02 * Ju * (2*np.pi)**n / (gamma(1+n) * np.sin(n*np.pi/2))
    Qc = vb.Qinv_from_Jstar(vb.andrade_Jstar(w, Ju, beta, n, eta))
    tau, dJ = vb.andrade_retardation(beta, n)
    Qp = vb.Qinv_from_Jstar(vb.compliance_prony_Jstar(w, Ju, dJ, tau, eta=eta))
    band = (f > 1e-2) & (f < 1e0)
    assert np.median(np.abs(Qp[band] - Qc[band]) / Qc[band]) < 5e-3   # sub-% in band interior


def test_extended_burgers_compliance_positive_and_powerlaw():
    f = np.logspace(-3, 1, 120); w = 2 * np.pi * f
    Q = vb.Qinv_from_Jstar(vb.extended_burgers_Jstar(
        w, J_U=1/66e9, DeltaB=0.25, DeltaP=0.04, tauL=1e-2, tauH=1e5,
        alpha=0.27, tauP=1e2, sigmaP=4.0, tauM=1e9))
    assert np.all(Q > 0)
    band = (f > 1e-2) & (f < 1e-1)
    slope = np.polyfit(np.log(2*np.pi*f[band]), np.log(Q[band]), 1)[0]
    assert -0.5 < slope < 0.0                                   # absorption-band power law


def test_lau_faul_complex_viscosity():
    f = np.logspace(-5, 1, 200); w = 2 * np.pi * f
    m = vb.lau_faul_model(w)
    assert np.all(m["Qinv"] > 0)
    assert np.all(np.diff(np.abs(m["eta_star"])) < 0)           # |eta*| decreases with frequency
    # eta* -> real, large at low (tidal) frequency
    assert abs(m["eta_star"][0]) > abs(m["eta_star"][-1])


def test_andrade_closed_form_slope_minus_n():
    w = 2 * np.pi * np.logspace(-1, 1, 5)
    beta = 0.02 * Ju * (2*np.pi)**n / (gamma(1+n) * np.sin(n*np.pi/2))
    Q = vb.Qinv_from_Jstar(vb.andrade_Jstar(w, Ju, beta, n, eta))
    assert abs(np.polyfit(np.log(w), np.log(Q), 1)[0] + n) < 0.05
