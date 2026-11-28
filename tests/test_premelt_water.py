"""
Test certifies: the pre-melting (Yamauchi-Takei 2016, VBRc xfit_premelt) and water (hydration)
                channels complete the framework's coverage of VBRc functionality.
Pattern:         T4 (benchmark recovery vs VBRc formula) + T8 (admissibility/monotonicity).
Reference:       Yamauchi & Takei 2016 (10.1002/2016JB013316), VBRc Q_xfit_premelt.m;
                 Hirth & Kohlstedt 2003 water exponent. SI sec:rudge / coverage table.
"""
import numpy as np
from scipy.special import erf
import gsmq
from gsmq.vbr_bridge import premelt_Jstar, premelt_ApSigp, Qinv_from_Jstar


def test_premelt_ApSigp_matches_vbrc_piecewise():
    # VBRc Q_xfit_premelt.m piecewise A_p, sigma_p in homologous temperature Tn
    Ap, sp = premelt_ApSigp(np.array([0.85, 0.93, 0.98, 1.05]))
    assert np.allclose(Ap, [0.01, 0.01 + 0.4 * (0.93 - 0.91), 0.03, 0.03], atol=1e-12)
    # sigma_p ramp starts at Tn=0.92, so Tn=0.93 is already in the ramp (=4.375)
    assert np.allclose(sp, [4.0, 4.0 + 37.5 * (0.93 - 0.92), 4.0 + 37.5 * (0.98 - 0.92), 7.0], atol=1e-9)


def test_premelt_is_admissible_gibbs_compliance():
    om = np.logspace(-8, 2, 400)
    for Tn in (0.85, 0.95, 1.0):
        J = premelt_Jstar(om, Gu=66e9, tau_m=1e9, Tn=Tn)
        assert np.all(np.real(J) > 0)              # storage compliance > 0
        assert np.all(Qinv_from_Jstar(J) > 0)      # Q^-1 = J2/J1 > 0 (dissipative, admissible)


def test_premelt_matches_vbrc_formula():
    # premelt_Jstar IS the VBRc xfit_premelt complex compliance; reproduce J1, J2 independently
    Gu, tau_m, Tn = 66e9, 1e9, 0.97
    om = np.logspace(-7, 1, 50); Ju = 1 / Gu; p = 1 / (om * tau_m)
    Ap, sp = (float(np.ravel(x)[0]) for x in premelt_ApSigp(np.array([Tn])))
    aB, AB, tpp = 0.38, 0.664, 6e-5; ln = np.log(tpp / p); pifac = np.sqrt(2 * np.pi) / 2
    J1 = Ju * (1 + AB * p ** aB / aB + pifac * Ap * sp * (1 - erf(ln / (np.sqrt(2) * sp))))
    J2 = Ju * np.pi / 2 * (AB * p ** aB + Ap * np.exp(-ln ** 2 / (2 * sp ** 2))) + Ju * p
    J = premelt_Jstar(om, Gu, tau_m, Tn)
    assert np.max(np.abs(np.real(J) - J1)) / np.max(np.abs(J1)) < 1e-12
    assert np.max(np.abs(-np.imag(J) - J2)) / np.max(np.abs(J2)) < 1e-12


def test_premelt_peak_grows_toward_solidus():
    Ap_sub, _ = premelt_ApSigp(np.array([0.88]))
    Ap_sol, sp_sol = premelt_ApSigp(np.array([1.0]))
    assert Ap_sol[0] > 2 * Ap_sub[0]               # peak amplitude triples 0.01 -> 0.03
    assert sp_sol[0] > premelt_ApSigp(np.array([0.92]))[1][0]   # peak broadens toward solidus


def test_water_shift_channel():
    # dry reference -> 1; more water -> shorter tau (shift < 1); power-law exponent r
    assert abs(gsmq.water_shift(50.0, 50.0) - 1.0) < 1e-12
    assert gsmq.water_shift(500.0, 50.0, r=1.0) < 1.0          # 10x water -> tau x0.1
    assert abs(gsmq.water_shift(500.0, 50.0, r=1.0) - 0.1) < 1e-9
    assert gsmq.water_shift(500.0, 50.0, r=0.7) > gsmq.water_shift(500.0, 50.0, r=1.2)
