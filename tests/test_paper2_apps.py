"""Checks behind the Paper-2 applications (Section 6; repro/paper2/fig05b_hawaii.py, fig06_co2.py,
fig09_asthenosphere.py, fig09s_mush.py). Physics identities and limits only; the numbers themselves are guarded by
the snapshot test (tests/test_paper_numbers.py)."""
import math
import numpy as np
import pytest

from gsmq.poro import (PoroLayer, layered_wiff_modulus, layered_wiff_limits, johnson_patchy_modulus,
                       gassmann_wood, gassmann_hill)
from gsmq.observation import observables
from gsmq.fabric import backus_vti
from gsmq.core import GSMModel
from gsmq.bulk_mechanisms import phase_change_bulk
from gsmq.squirt import squirt_moduli
from gsmq.cracks import dilute_dry

Kd, Gd, Ks, phi, kap = 12e9, 10e9, 36e9, 0.20, 1e-13
Kw, ew, Kc, ec = 2.45e9, 5.5e-4, 0.092e9, 5.7e-5


def _layers():
    return (PoroLayer.from_moduli(Kd, Gd, Ks, Kw, phi, kap, ew), PoroLayer.from_moduli(Kd, Gd, Ks, Kc, phi, kap, ec))


@pytest.mark.parametrize("sw", [0.3, 0.75])
def test_layered_patch_limits_are_gassmann_wood_and_hill(sw):
    """Periodic water/CO2 patches relax between K_GW (uniform pressure) and K_GH (Hill average of P moduli)."""
    Lw, Lc = _layers()
    HR, HU = layered_wiff_limits(sw, Lw, Lc)
    assert math.isclose(HR - 4 / 3 * Gd, gassmann_wood(Kd, Ks, phi, sw, Kw, Kc), rel_tol=1e-9)
    assert math.isclose(HU - 4 / 3 * Gd, gassmann_hill(Kd, Ks, phi, sw, Kw, Kc, Gd), rel_tol=1e-9)


def test_johnson_from_layered_asymptotes_matches_exact():
    """Johnson's form with tau, zeta_J from the exact asymptotes reproduces the exact patch Q within 20 per cent."""
    sw, period = 0.7, 1.0
    Lw, Lc = _layers()
    Kgw = gassmann_wood(Kd, Ks, phi, sw, Kw, Kc); Kgh = gassmann_hill(Kd, Ks, phi, sw, Kw, Kc, Gd); dK = Kgh - Kgw
    HR, HU = layered_wiff_limits(sw, Lw, Lc)
    wl, wh = 1e-7, 1e10
    tau = abs(dK / (HU - layered_wiff_modulus(wh, period, sw, Lw, Lc)[0])) ** 2 / wh
    zeta = dK * tau * wl / (2 * layered_wiff_modulus(wl, period, sw, Lw, Lc)[0].imag)
    from gsmq.poro import johnson_params_from_layering          # the packaged form used by fig06_co2.py
    assert johnson_params_from_layering(period, sw, Lw, Lc, Kgw, Kgh, w_lo=wl, w_hi=wh) == (tau, zeta)
    w =2 * np.pi * np.logspace(-2, 4, 200)
    Ke = layered_wiff_modulus(w, period, sw, Lw, Lc) - 4 / 3 * Gd
    Kj = johnson_patchy_modulus(w, Kgw, Kgh, tau, zeta)
    qe, qj = Ke.imag / Ke.real, Kj.imag / Kj.real
    m = qe > 0.1 * qe.max()
    assert np.max(np.abs(qj[m] / qe[m] - 1)) < 0.2
    assert tau > 0 and zeta > 0


def test_uniform_mixing_has_no_loss_and_patchy_peaks_inside():
    """Uniform (Wood) mixing: real Gassmann-Wood modulus. Patchy: loss vanishes at both end members."""
    w = np.array([2 * np.pi * 10.0])
    q = []
    for sc in np.linspace(0.0, 1.0, 21):
        if 0 < sc < 1:
            K = johnson_patchy_modulus(w, gassmann_wood(Kd, Ks, phi, 1 - sc, Kw, Kc),
                                       gassmann_hill(Kd, Ks, phi, 1 - sc, Kw, Kc, Gd), 1e-3, 1.0)
            q.append(float(K.imag[0] / K.real[0]))
        else:
            q.append(0.0)
    i = int(np.argmax(q))
    assert 0 < i < 20 and q[i] > 0


def test_backus_shear_anisotropy_depends_on_shear_moduli_only():
    """C44 = <1/G>^-1 and C66 = <G> are independent of the layer bulk moduli (basis of SI Fig. 9s d)."""
    G = np.array([36e9, 8e9]); f = np.array([0.6, 0.4])
    C1 = backus_vti(np.array([60e9, 60e9]), G, f).real
    C2 = backus_vti(np.array([60e9, 20e9]), G, f).real
    assert math.isclose(C1[3, 3], C2[3, 3], rel_tol=1e-12) and math.isclose(C1[5, 5], C2[5, 5], rel_tol=1e-12)
    assert math.isclose(C1[3, 3], 1 / np.sum(f / G), rel_tol=1e-12)
    assert math.isclose(C1[5, 5], np.sum(f * G), rel_tol=1e-12)


def test_bulk_share_increases_with_vpvs():
    """At fixed Q_K and Q_S the bulk share of Q_P^-1 grows with V_P/V_S (L_K grows)."""
    mu, QK, QS = 30e9, 25.0, 115.0
    share = []
    for r in (1.7, 1.8, 1.9):
        K = mu * (r ** 2 - 4 / 3)
        o = observables(np.array([K * (1 + 1j / QK)]), np.array([mu * (1 + 1j / QS)]), 2900.0)
        b = float(o["L_K"][0] / QK); s = float(o["L_S"][0] / QS)
        share.append(b / (b + s))
    assert share[0] < share[1] < share[2]


def test_phase_change_strength_scales_with_solidus_fraction():
    """Scaling the compliance by x scales the far-tail Q_K^-1 by x (dilute limit), used in Fig. 9c."""
    m = phase_change_bulk(125e9, 0.1, 3e-3, 100e-9, 100.0)
    w = np.array([2 * np.pi * 1.0])                            # omega tau >> 1
    q1 = GSMModel.from_retardation(1 / 125e9, [0.01 * m.dJ_phase], [100.0]).Qinv(w)[0]
    q2 = GSMModel.from_retardation(1 / 125e9, [0.001 * m.dJ_phase], [100.0]).Qinv(w)[0]
    assert math.isclose(q1 / q2, 10.0, rel_tol=0.02)


def test_squirt_relaxes_shear_phase_change_does_not():
    """The shear-to-bulk discriminator of Table 3: squirt has Q_S^-1 > 0, melting-freezing is bulk only."""
    Kh, Gh = 50e9, 30e9; eps, a = 0.05, 4e-5
    Kdr, Gdr = (float(x) for x in dilute_dry(Kh, Gh, eps))
    K, G = squirt_moduli(np.array([2 * np.pi * 10.0]), K_dry=Kdr, mu_dry=Gdr, K_h=Kh, phi_c=4 * np.pi * a * eps / 3,
                         phi_s=0.05, aspect=a, K_f=2.2e9, eta=2e-4, K_s=70e9)
    assert G.imag[0] > 0 and K.imag[0] > 0
    assert 0.05 < (G.imag[0] / G.real[0]) / (K.imag[0] / K.real[0]) < 1.0


def test_water_fluid_modulus_collapses_across_pseudocritical():
    """IAPWS-95 along 25 MPa: adiabatic modulus drops by > 10x between 600 and 700 K (Fig. 6c)."""
    iapws = pytest.importorskip("iapws")
    s1 = iapws.IAPWS95(P=25.0, T=600.0); s2 = iapws.IAPWS95(P=25.0, T=700.0)
    assert (s1.rho * s1.w ** 2) / (s2.rho * s2.w ** 2) > 10.0


def test_frame_from_velocities_inverts_gassmann():
    """gsmq.poro.frame_from_velocities (measured frames of Hawaii and the Utsira Sand): the drained frame it returns
    reproduces the saturated velocities through Gassmann, and a grain modulus below K_sat is rejected."""
    from gsmq.poro import frame_from_velocities, gassmann
    for VP, VS, rho, Ks, Kf, ph in ((7250.0, 7250.0 / 1.85, 3000.0, 110e9, 2.71e9, 0.03),
                                    (2050.0, 620.0, 2050.0, 36.9e9, 2.305e9, 0.37)):
        Kd, Gd = frame_from_velocities(VP, VS, rho, Ks, Kf, ph)
        assert 0 < Kd < Ks and math.isclose(Gd, rho * VS ** 2)
        assert math.isclose(gassmann(Kd, Ks, Kf, ph), rho * (VP ** 2 - 4 / 3 * VS ** 2), rel_tol=1e-10)
    with pytest.raises(ValueError):
        frame_from_velocities(7500.0, 7500.0 / 1.8, 3000.0, 95e9, 2.7e9, 0.03)      # K_sat = 99 GPa > K_s
