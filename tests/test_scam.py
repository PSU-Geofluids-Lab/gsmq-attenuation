"""
Test certifies: the SCAM brittle damage-GSM (Petit et al. 2024) reproduces the paper's Westerly
                granite results: constant-strain-rate peak strength + post-peak softening, and
                three-phase brittle creep with stress-dependent time-to-failure.
Pattern:         T4 (benchmark recovery against published experiments + Table 1 parameters).
Reference:       Petit et al. 2024, G3, 10.1029/2023GC011229, Fig 4 + Table 1.
"""
import numpy as np
import gsmq


def test_constant_strain_rate_peak_and_softening():
    m = gsmq.SCAMModel()                       # Westerly granite default
    e, dsig, D = m.constant_strain_rate(rate=1e-5, pc=150e6)
    ip = int(np.argmax(dsig))
    assert abs(dsig[ip] - 1140) < 40          # peak differential stress ~1140 MPa (paper Fig 4a)
    assert 1.3 < e[ip] < 2.0                   # peak near ~1.5-1.8% strain
    assert dsig[-1] < dsig[ip]                 # post-peak softening
    # elastic slope d(diff stress)/d(strain) = 3 G0 (MPa per unit strain -> GPa via /1e3)
    slope_GPa = (dsig[5] - dsig[1]) / ((e[5] - e[1]) / 100) / 1e3
    assert abs(slope_GPa - 3 * m.G0 / 1e9) < 3


def test_brittle_creep_three_phase_and_time_to_failure():
    m = gsmq.SCAMModel()
    res = {fr: m.brittle_creep(hold_fraction=fr, pc=150e6) for fr in (0.80, 0.85, 0.90)}
    for fr, r in res.items():
        rate, im = r["strain_rate"], int(np.argmin(r["strain_rate"]))
        assert rate[1] > rate[im] * 1.02       # decelerating (primary) creep
        assert rate[-1] > rate[im] * 5         # accelerating (tertiary) creep
    # higher applied stress -> shorter time to failure
    assert res[0.80]["t_failure"] > res[0.85]["t_failure"] > res[0.90]["t_failure"]


def test_KI_sign_and_damage_gate():
    m = gsmq.SCAMModel()
    # at zero differential stress under confinement, cracks are closed (K_I <= 0, no growth)
    assert m.K_I(0.0, 150e6, m.Di) <= 0
    assert m.D_dot(0.0, 150e6, m.Di) == 0.0
    # large differential stress opens cracks (K_I > 0, growth)
    assert m.K_I(1000e6, 150e6, m.Di) > 0
    assert m.D_dot(1000e6, 150e6, m.Di) > 0
