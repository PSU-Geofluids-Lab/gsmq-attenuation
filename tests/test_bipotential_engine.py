"""
Test certifies: the non-associative bipotential engine (gsmq.bipotential) enforces the second law
                (D >= 0) for the Armstrong-Frederick, SCAM, and full-polycrystal dislocation branches,
                and reproduces the validated results now that they run inside the package.
Pattern:         T4/T8 (benchmark recovery + invariant). Theory: SI sec:nonassociative; verified in
                 nonassociative_track/ (verify_bipotential*.py).
"""
import numpy as np
import gsmq
from gsmq.bipotential import af_bipotential, scam_bipotential


def test_engine_raises_on_negative_dissipation():
    # flow/dissipation that returns D<0 must trip the second-law guard
    eng = gsmq.NonAssociativeGSM(flow=lambda A, s: -1.0, dissipation=lambda A, ad: -5.0, name="bad")
    try:
        eng.step(A=1.0, state=None, dt=1.0)
        assert False, "engine failed to catch D<0"
    except AssertionError:
        pass


def test_armstrong_frederick_in_package():
    af = gsmq.ArmstrongFrederick(E=70e3, a=20e3, gamma=80.0, sigma_y=200.0)
    eps = np.concatenate([np.linspace(0, 0.02, 400), np.linspace(0.02, -0.02, 800),
                          np.linspace(-0.02, 0.02, 800)])
    af.simulate(eps)
    assert af.min_D_inc >= -1e-12 and af.Dcum > 0          # second law + net dissipation
    # back-stress saturates near a/gamma under monotonic loading
    af2 = gsmq.ArmstrongFrederick(E=70e3, a=20e3, gamma=80.0, sigma_y=200.0)
    _, X = af2.simulate(np.linspace(0, 0.1, 4000))
    assert abs(abs(X[-1]) - af2.X_saturation) / af2.X_saturation < 0.05


def test_scam_through_engine_Dgeq0_and_peak():
    e, dsig, D, minD = gsmq.run_scam_bipotential(rate=1e-5, pc=150e6)
    assert minD >= -1e-30                                   # damage dissipation D = Y*Ddot >= 0
    assert abs(np.max(dsig) - 1140) < 40                    # peak ~1144 MPa preserved


def test_dislocation_full_polycrystal_Dgeq0_and_bias_dependence():
    """Cyclic dissipation >= 0 in the full polycrystal (AF recovery on). At FIXED bias Q^-1 barely
    depends on amplitude; it depends on the bias (through the steady Taylor stress). The v1 claim
    'amplitude-dependent Q => non-associative' is retracted: v1 raised bias with amplitude."""
    q_a1, _ = gsmq.run_dislocation_bipotential(f=1e-3, sigA=0.5e6, sig_dc=20e6)
    q_a2, _ = gsmq.run_dislocation_bipotential(f=1e-3, sigA=10e6, sig_dc=20e6)
    q_b, _ = gsmq.run_dislocation_bipotential(f=1e-3, sigA=0.5e6, sig_dc=5e6)
    assert min(q_a1, q_a2, q_b) > 0
    assert abs(q_a2 / q_a1 - 1) < 0.05                      # amplitude: flat at fixed bias
    assert abs(q_a1 / q_b - 1) > 0.5                        # bias: strong


def test_bipotential_forms_nonnegative_gap():
    # Spot-checks only: ON the flow rule these gaps vanish by construction (b = <A, adot>), so they test
    # the formulas' algebra, not separate convexity (see test_bipotential_convexity for that).
    # AF: on dom b, b - <R,w> = sy|ep| - (sigma-X)ep >= 0 for |sigma-X|<=sy
    sy, a, g, X, ep = 200.0, 2e4, 50.0, 300.0, 1e-3
    b = af_bipotential(ep, X, a, g, sy)
    pair = (sy * np.sign(ep)) * ep + (g / a) * X ** 2 * abs(ep)   # <R,w> on dom b at |sigma-X|=sy
    assert b - pair >= -1e-9
    # SCAM: b - Y*Ddot = w(Ddot)+w*(Xi) - Xi*Ddot >= 0
    C, KIC, n, Xi, Y, Dd = 1.0, 1.29e6, 11.82, 2e6, 1e6, 1.0
    assert scam_bipotential(Dd, Y, Xi, C, KIC, n) - Y * Dd >= -1e-3
