"""
Test certifies: the GSM Gibbs (compliance) dual reproduces the *real* VBRc anelastic methods
                (vbr-calc/vbr; Jackson & Faul 2010 extended Burgers; andrade_analytical),
                including attenuation Q^-1 AND shear-wave speed Vs, across a mantle geotherm.
Certifies prior: VBRc computes Qinv = J2/J1 from a complex compliance == GSM Gibbs dual.
Pattern:         T4 (benchmark recovery against an external community code).
Pass criterion:  matched quadrature -> machine precision; independent log-grid Prony ->
                 Vs to < 0.01%, seismic-band Q to < 0.5%, andrade closed form to < 1e-10.
Reference:       gsmq/vbr_reference.py (faithful VBRc transcription); docs/models/olivine_jf10.md
"""
import numpy as np
from scipy.integrate import trapezoid
from gsmq import vbr_bridge as vb
from gsmq import vbr_reference as vr

RHO = 3300.0


def _gsm_eburgers_logprony(f, T, fit="bg_only", N=2000, P=0.2e9, d=1000.0):
    """eBurgers as an independent GSM Gibbs log-tau retardation-Prony series."""
    p = vr.JF10[fit]; Gu = vr.Gu_anharmonic(T, P); Ju = 1.0 / Gu
    TM = p["Tau_MR"] * vr._arrhenius(T, P, d, p, "m_v")
    LHP = vr._arrhenius(T, P, d, p, "m_a")
    TL, TH, TP = p["Tau_LR"] * LHP, p["Tau_HR"] * LHP, p["Tau_PR"] * LHP
    alf, DB, DP, sig = p["alf"], p["DeltaB"], p["DeltaP"], p["sig"]
    tb = np.logspace(np.log10(TL), np.log10(TH), N); dlnb = np.log(TH / TL) / (N - 1)
    XB = alf * tb ** alf / (TH ** alf - TL ** alf)
    dJ = Ju * DB * XB * dlnb; tau = tb.copy()
    if DP > 0:
        tp = np.logspace(np.log10(TP) - 6 * sig, np.log10(TP) + 6 * sig, N)
        dlnp = (np.log(tp[-1]) - np.log(tp[0])) / (N - 1)
        XP = np.exp(-(np.log(tp / TP)) ** 2 / (2 * sig ** 2)) / (sig * np.sqrt(2 * np.pi))
        dJ = np.concatenate([dJ, Ju * DP * XP * dlnp]); tau = np.concatenate([tau, tp])
    Js = vb.compliance_prony_Jstar(2 * np.pi * np.atleast_1d(f), Ju, dJ, tau, eta=TM / Ju)
    return vb.Qinv_from_Jstar(Js), np.abs(1.0 / Js)


def _gsm_eburgers_matched(f, T, fit="bg_only", ntau=500, P=0.2e9, d=1000.0):
    """eBurgers J* on VBRc's own tau grid + trapezoid weights (identical quadrature)."""
    p = vr.JF10[fit]; Gu = vr.Gu_anharmonic(T, P); Ju = 1.0 / Gu
    TM = p["Tau_MR"] * vr._arrhenius(T, P, d, p, "m_v")
    LHP = vr._arrhenius(T, P, d, p, "m_a")
    TL, TH = p["Tau_LR"] * LHP, p["Tau_HR"] * LHP
    alf, DB = p["alf"], p["DeltaB"]
    tau_x = np.logspace(np.log10(TL), np.log10(TH), ntau)
    D = (alf * tau_x ** (alf - 1)) / (TH ** alf - TL ** alf)
    w = 2 * np.pi * np.atleast_1d(f)
    Js = np.array([Ju * (1 + DB * trapezoid(D / (1 + 1j * wi * tau_x), tau_x))
                   + 1.0 / (1j * wi * (TM / Ju)) for wi in w])
    return vb.Qinv_from_Jstar(Js), np.abs(1.0 / Js)


def test_matched_quadrature_is_machine_precision():
    # VBRc J1 - i J2 IS the GSM Gibbs J* -> identical equations
    f = np.logspace(-3, 1, 40)
    for T in (1050.0, 1300.0, 1500.0):
        rv = vr.eburgers_vbrc(f, T, fit="bg_only")
        Qg, _ = _gsm_eburgers_matched(f, T)
        assert np.max(np.abs(Qg - rv["Qinv"]) / rv["Qinv"]) < 1e-12


def test_independent_prony_reproduces_Q_in_seismic_band():
    f = np.logspace(-3, 1, 60)
    for fit in ("bg_only", "bg_peak"):
        rv = vr.eburgers_vbrc(f, 1473.0, fit=fit)["Qinv"]
        qg, _ = _gsm_eburgers_logprony(f, 1473.0, fit=fit)
        assert np.median(np.abs(qg - rv) / rv) < 5e-3


def test_shear_wave_speed_vs_temperature():
    # Vs is the seismologically critical output; must match to < 0.01% across the geotherm
    for T in np.arange(1100.0, 1601.0, 50.0):
        Mv = vr.eburgers_vbrc(1.0, T, fit="bg_only")["M"][0]
        _, Mg = _gsm_eburgers_logprony(1.0, T, fit="bg_only")
        Vs_v = np.sqrt(Mv / RHO); Vs_g = np.sqrt(Mg[0] / RHO)
        assert abs(Vs_g - Vs_v) / Vs_v < 1e-4


def test_andrade_analytical_exact():
    f = np.logspace(-3, 1, 50)
    Gu, eta, alpha, Beta = 65e9, 1e19, 1 / 3, 1e-4
    rv = vr.andrade_analytical_vbrc(f, Gu, eta, alpha, Beta)
    Js = vb.andrade_Jstar(2 * np.pi * f, 1 / Gu, (1 / Gu) * Beta, alpha, eta=eta)
    assert np.max(np.abs(vb.Qinv_from_Jstar(Js) - rv["Qinv"]) / rv["Qinv"]) < 1e-10


def test_backstress_linear_is_single_mode_SLS():
    # Hein et al. 2025 dislocation back-stress == one-term GSM Gibbs series (SLS).
    f = np.logspace(-12, 1, 200)
    for T in (1200.0, 1400.0, 1600.0):
        rv = vr.backstress_linear_vbrc(f, T, sig_MPa=0.3)
        Js = vb.compliance_prony_Jstar(2 * np.pi * f, rv["J_U"],
                                       np.array([rv["dJ"]]), np.array([rv["tau"]]), eta=np.inf)
        assert np.max(np.abs(vb.Qinv_from_Jstar(Js) - rv["Qinv"])
                      / np.maximum(rv["Qinv"], 1e-300)) < 1e-12
        assert np.max(np.abs(np.abs(1.0 / Js) - rv["M"]) / rv["M"]) < 1e-12


def test_backstress_GSM_model_freq_and_time_domain():
    # The packaged BackstressModel is a full GSM object: matches VBRc in frequency AND
    # supports arbitrary forcings (stress relaxation, creep) via time_domain_response.
    import gsmq
    T, sig = 1400.0, 0.3
    m = gsmq.BackstressModel(T=T, sig_MPa=sig, d=1.0e-3)
    f = np.logspace(-12, 1, 120)
    rv = vr.backstress_linear_vbrc(f, T, sig_MPa=sig)
    assert np.max(np.abs(m.Qinv(2 * np.pi * f) - rv["Qinv"]) / np.maximum(rv["Qinv"], 1e-300)) < 1e-10
    # stress relaxation: step strain -> sigma decays from C_u to C_relax
    eps0 = 1e-6
    t = np.linspace(0, 6 * m.tau_n[0], 300)
    sig_t, _ = m.time_domain_response(t, lambda tt: eps0)
    assert abs(sig_t[1] / eps0 - m.C_u) / m.C_u < 0.05            # instantaneous -> C_u
    assert abs(sig_t[-1] / eps0 - m.C_relax) / m.C_relax < 0.02   # long-time  -> C_relax
