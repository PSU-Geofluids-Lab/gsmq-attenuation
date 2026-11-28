"""MushJF10: melt effects on the broadband JF10 backbone. Certifies the two scalings analytically:
time-scale weakening shifts the spectrum (Q^-1 ratio = weak^(-alpha) in the band interior for a pure
time shift), compliance softening leaves Q^-1 unchanged (common factor), phi=0 == OlivineJF10,
monotone increase of Q^-1 with phi, admissibility."""
import numpy as np
import gsmq

W = lambda f: 2 * np.pi * np.asarray(f, float)  # noqa: E731


def test_phi_zero_is_olivine():
    a = gsmq.MushJF10(0.0, T=1500.0, P=3e9, d=5e-3); b = gsmq.OlivineJF10(T=1500.0, P=3e9, d=5e-3, ntau=150)
    f = np.logspace(-4, 1, 20)
    assert np.allclose(a.Qinv(W(f)), b.Qinv(W(f)), rtol=1e-10)


def test_softening_alone_leaves_Q_unchanged():
    f = np.logspace(-4, 1, 20)
    a = gsmq.MushJF10(0.05, alpha_phi=0.0); b = gsmq.MushJF10(0.0)
    assert np.allclose(a.Qinv(W(f)), b.Qinv(W(f)), rtol=1e-8)
    assert np.isclose(1 / a.J_U, (1 - 4.0 * 0.05) / b.J_U, rtol=1e-12)


def test_weakening_is_a_pure_time_shift():
    f = np.logspace(-3, 0, 10); phi, al = 0.04, 25.0
    a = gsmq.MushJF10(phi, c_mu=0.0, alpha_phi=al); b = gsmq.MushJF10(0.0)
    assert np.allclose(a.Qinv(W(f)), b.Qinv(W(f) * np.exp(-al * phi)), rtol=1e-8)


def test_monotone_in_melt_and_admissible():
    w = W([0.02])
    q = [gsmq.MushJF10(p, x_phi_c=5.0).Qinv(w)[0] for p in (0.0, 1e-4, 1e-3, 1e-2, 0.05)]
    assert np.all(np.diff(q) > 0) and q[0] > 0
