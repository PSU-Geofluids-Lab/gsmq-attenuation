"""New bulk mechanisms: phase-change (melting-freezing), intergranular thermoelastic, melt moduli."""
import numpy as np
from gsmq import bulk_mechanisms as bm

W = lambda f: 2 * np.pi * np.asarray(f, float)  # noqa: E731


def test_phase_change_limits_and_order_of_magnitude():
    """Isothermal (thermally equilibrated lab sample): large softening, cf. Weidner & Li (2021)."""
    m = bm.phase_change_bulk(K_U=125e9, dv=0.1, dphi_dT=3e-3, clapeyron=100e-9, tau_pc=100.0,
                             thermal="isothermal")
    K = m.complex_modulus(W([1e-9, 1e6]))
    assert np.isclose(K[1].real, 125e9, rtol=1e-4)
    K_R = 1 / (1 / 125e9 + 0.1 * 3e-3 * 100e-9)
    assert np.isclose(K[0].real, K_R, rtol=1e-4) and 10e9 < K_R < 40e9   # cf. Weidner & Li 2021 (~15 GPa)
    assert np.all(m.Qinv(W(np.logspace(-6, 2, 50))) > 0)


def test_phase_change_adiabatic_factor():
    """Seismic (adiabatic) regime: latent heat and adiabatic heating cut the melt production.
    f = (1 - aT/(rho c_p Gamma)) / (1 + phi_T T dS / c_p), checked against an explicit energy balance."""
    phi_T, G, T, a, rho, cp, dS = 3e-3, 100e-9, 1600.0, 3e-5, 3300.0, 1200.0, 300.0
    f = bm.adiabatic_factor(phi_T, G, T, a, rho, cp, dS)
    # explicit solve of the 2x2 linear balance for dP = 1: unknowns (dT, dphi)
    A = np.array([[rho * cp, rho * T * dS], [-phi_T, 1.0]]); b = np.array([a * T, -phi_T * G])
    dT, dphi = np.linalg.solve(A, b)
    assert np.isclose(f, abs(dphi) / (phi_T * G), rtol=1e-12)
    assert 0.3 < f < 0.6
    mi = bm.phase_change_bulk(125e9, 0.1, phi_T, G, 100.0, thermal="isothermal")
    ma = bm.phase_change_bulk(125e9, 0.1, phi_T, G, 100.0)                   # adiabatic default
    assert np.isclose(ma.dJ_phase, f * mi.dJ_phase) and ma.C_relax > mi.C_relax


def test_thermoelastic_strength_and_corner():
    # olivine-like alpha_v = 3.5e-5 /K (review round 2: 9e-5 implied a Grueneisen parameter ~3)
    m = bm.thermoelastic_bulk(K=130e9, alpha_v=3.5e-5, T=1600.0, rho=3300.0, c_p=1200.0, D_th=1e-6, grain=1e-3)
    assert 0.02 < m.dK_te / 130e9 < 0.08                       # upper bound is a few % of K
    f = np.logspace(-4, 4, 2001); q = m.Qinv(W(f))
    fc = 1e-6 / (np.pi * 1e-6)                                   # D/(pi d^2) = 0.318 Hz
    assert 0.2 * fc < f[q.argmax()] < 2 * fc


def test_melt_moduli_limits_passive():
    w = W(np.logspace(-6, 12, 100))
    G = bm.melt_shear_modulus(w, eta=10.0); K = bm.melt_bulk_modulus(w, 15e9, 20e9, 1e-9)
    assert np.all(G.imag >= 0) and np.all(K.imag >= 0)
    assert abs(G[0]) < 1e-3 and np.isclose(G[-1].real, 10e9, rtol=1e-3)
    assert np.isclose(K[0].real, 15e9, rtol=1e-6) and np.isclose(K[-1].real, 20e9, rtol=1e-3)


def test_adiabatic_phase_change_compliance_from_balance_equations():
    """Final review 2026-11-27: the adiabatic relaxed compliance solved directly from the entropy, equilibrium and
    volume balances (a 2x2 linear system per unit pressure), independent of the closed form, including the thermal
    expansion of the rock heated by the latent heat."""
    import numpy as np
    from gsmq.bulk_mechanisms import phase_change_bulk
    K_U, dv, a, G, T, al, rho, cp, dS = 125e9, 0.1, 3e-3, 100e-9, 1623.0, 4e-5, 3300.0, 1000.0, 300.0
    # unknowns per unit dP: x = (dT, dphi).  (cp/T) dT + dS dphi = al/rho ;  -a dT + dphi = -a G
    A = np.array([[cp / T, dS], [-a, 1.0]])
    dT, dphi = np.linalg.solve(A, [al / rho, -a * G])
    dT_U = al * T / (rho * cp)                       # unrelaxed adiabatic heating (dphi = 0)
    dJ_balance = -(al * dT + dv * dphi) + al * dT_U  # -(dv/v)/dP relaxed minus unrelaxed
    m = phase_change_bulk(K_U, dv, a, G, 10.0, thermal="adiabatic", T=T, alpha=al, rho=rho, c_p=cp, dS=dS)
    assert abs(m.dJ_phase / dJ_balance - 1) < 1e-12
    # the melt-production-only factor (the pre-2026-11-27 form) misses it by the latent-expansion factor
    from gsmq.bulk_mechanisms import adiabatic_factor
    old = adiabatic_factor(a, G, T, al, rho, cp, dS) * dv * a * G
    assert abs(old / dJ_balance - 1) > 0.1
    iso = phase_change_bulk(K_U, dv, a, G, 10.0, thermal="isothermal")
    assert abs(iso.dJ_phase - dv * a * G) < 1e-30
