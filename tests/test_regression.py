"""
Test certifies: the calibrated olivine/mush outputs do not drift from the verified, anchored values.
Certifies prior: docs/priors.md P-MONO-PHI and regression anchors
Certifies eq:    Paper I (olivine band; mush)
Pattern:         T6 (golden master) — ANCHORED by: olivine band calibration
                 (one-off calibration, Q^-1(1Hz,1273K)=0.0073), the analytic mush
                 phi_max=0.122, and the sum-rule equality tests above.
Pass criterion:  match anchored values within stated rtol (NOT bit-exact)
Capture:         2026-06-13, gsm 1.0.0
Reference:       the anchored values above
"""
import numpy as np
import gsmq

# Anchored values (independently justified — see module docstring), NOT "what the code printed".
OLIVINE_Q1HZ = {1100: 0.00082, 1200: 0.00442, 1273: 0.0073, 1400: 0.01447, 1500: 0.02278}  # JF10 bg_only: E_a=303 kJ/mol, alpha=0.257, m=1.19
MUSH_BUDGET_GPA = {0.0: 15.00, 0.05: 30.98, 0.10: 36.89, 0.122: 37.39, 0.20: 32.80}


def test_olivine_Q1Hz_table_anchored():
    w = np.array([2 * np.pi * 1.0])
    for T, q_anchor in OLIVINE_Q1HZ.items():
        q = float(gsmq.OlivineModel(T=float(T)).Qinv(w)[0])
        assert abs(q - q_anchor) < 0.0003, f"T={T}: {q:.4f} vs anchor {q_anchor}"


def test_olivine_reference_anchor_exact():
    # The calibration anchor itself: Q^-1(1 Hz, 1273 K) = 0.0073
    q = float(gsmq.OlivineModel(T=1273.0).Qinv(np.array([2 * np.pi]))[0])
    assert abs(q - 0.0073) < 5e-5


def test_mush_budget_table_anchored():
    for phi, b_anchor in MUSH_BUDGET_GPA.items():
        b = gsmq.MushModel(phi_melt=phi).relaxation_budget() / 1e9
        assert abs(b - b_anchor) < 0.05, f"phi={phi}: {b:.2f} vs anchor {b_anchor}"


def test_mush_budget_peak_anchored():
    phis = np.linspace(0, 0.3, 601)
    budget = np.array([gsmq.MushModel(phi_melt=p).relaxation_budget() for p in phis]) / 1e9
    ipk = int(np.argmax(budget))
    assert abs(phis[ipk] - 0.122) < 0.002 and abs(budget[ipk] - 37.39) < 0.1
