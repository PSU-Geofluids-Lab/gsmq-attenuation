"""McCarthy et al. (2011) master curve (VBRc xfit_mxw) as a KK-exact GSM. Certifies: calibrated
(closest admissible) model within 1% of the approximate VBRc-form Q^-1 for 1e-10 <= p <= 1e-3 and
within 6% everywhere in 1e-14..1e2 (the 1e-11 branch kink is the worst point); admissible (dJ >= 0,
Q^-1 > 0); the approximate J1, J2 are not a KK pair (exact-kernel version differs by >5% somewhere)."""
import numpy as np
from gsmq.vbr_bridge import mxw_gsm, mxw_Jstar, mxw_X, Qinv_from_Jstar

Gu, TM = 60e9, 1e9


def test_master_curve_continuity_at_branch_point():
    assert abs(mxw_X(1e-11 * (1 + 1e-9))[0] / mxw_X(1e-11 * (1 - 1e-9))[0] - 1) < 0.05


def test_calibrated_mxw_is_closest_admissible():
    m = mxw_gsm(Gu, TM)
    assert np.all(m.dJ_ret > 0)
    p = np.logspace(-10, -3, 15); w = 1 / (p * TM)
    r = m.Qinv(w) / Qinv_from_Jstar(mxw_Jstar(w, Gu, TM)) - 1
    assert np.max(np.abs(r)) < 0.01
    p = np.logspace(-14, 2, 33); w = 1 / (p * TM)
    r = m.Qinv(w) / Qinv_from_Jstar(mxw_Jstar(w, Gu, TM)) - 1
    assert np.max(np.abs(r)) < 0.06 and np.all(m.Qinv(w) > 0)


def test_vbrc_form_not_kk_pair():
    p = np.logspace(-14, 2, 33); w = 1 / (p * TM)
    r = mxw_gsm(Gu, TM, mode="exact").Qinv(w) / Qinv_from_Jstar(mxw_Jstar(w, Gu, TM)) - 1
    assert np.max(np.abs(r)) > 0.05
