"""
Test certifies: Rudge (2025) transient diffusion creep (grain-scale FE model of diffusionally-
                accommodated grain-boundary sliding) is reproduced exactly as a GSM Gibbs Andrade
                compliance, and the published parameter relations hold.
Pattern:         T4 (benchmark recovery against an external grain-scale model).
Reference:       Rudge 2025, arXiv:2507.08484, Eq. 47 + Table 1.
"""
import numpy as np
from scipy.special import gamma
from gsmq import vbr_bridge as vb


def test_rudge_is_gsm_andrade_exactly():
    G0, tauM, alpha, tauA = 66e9, 1.0, 0.3672092, 1.315
    om = np.logspace(-2, 6, 300)
    J = vb.rudge_diffusion_Jstar(om, G0, tauM, alpha, tauA)
    J0 = 1.0 / G0
    Jgsm = vb.andrade_Jstar(om, J0, tauA ** (-alpha) / G0, alpha, eta=tauM * G0)
    assert np.max(np.abs(J - Jgsm) / np.abs(J)) < 1e-12


def test_high_freq_andrade_slope():
    G0, alpha, tauA = 66e9, 0.3672092, 1.315
    om = np.logspace(-1, 8, 2000)
    Q = vb.Qinv_from_Jstar(vb.rudge_diffusion_Jstar(om, G0, 1.0, alpha, tauA))
    hi = (om > 1e5) & (om < 1e7)
    slope = np.polyfit(np.log(om[hi]), np.log(Q[hi]), 1)[0]
    assert abs(slope + alpha) < 0.01            # Q^-1 ~ omega^{-alpha}


def test_tauH_relation_matches_paper():
    # hexagon nu=0.3: alpha=0.3672092, tauA/tauM=1.315, Delta=0.33 -> tauH/tauM = 0.166 (paper)
    assert abs(vb.rudge_tauH(1.315, 0.3672092, 0.33) - 0.166) < 0.005
    # tetrakaidecahedron: alpha=1/3, tauA/tauM=1.7, Delta=0.55 -> ~0.68-0.70 (paper 0.685)
    th = vb.rudge_tauH(1.7, 1 / 3, 0.55)
    assert 0.66 < th < 0.72


def _peak_fwhm(sigma_eta):
    om = np.logspace(-12, 12, 8000)
    Gloss = np.abs(np.imag(vb.eagbs_distributed_modulus(om, sigma_eta)))
    pk = Gloss.max()
    idx = np.where(Gloss >= pk / 2)[0]
    return pk, np.log(om[idx[-1]]) - np.log(om[idx[0]])


def test_li_rudge_eagbs_broadening():
    # Li & Rudge 2026 Fig 6: broad GB-viscosity distribution suppresses + broadens the Debye peak
    ses = [0.10, 0.50, 1.0, 2.0, 3.0, 5.0, 7.0]
    pks, fwhms = zip(*[_peak_fwhm(s) for s in ses])
    assert all(np.diff(pks) < 0)            # peak height decreases monotonically
    assert all(np.diff(fwhms) > 0)          # FWHM increases monotonically
    assert abs(pks[0] - 0.14) < 0.01        # narrow-distribution peak ~0.14 (paper)
    assert abs(pks[-1] - 0.025) < 0.01      # broad-distribution peak ~0.025 (paper)
    assert fwhms[-1] > 5 * fwhms[0]         # large broadening
