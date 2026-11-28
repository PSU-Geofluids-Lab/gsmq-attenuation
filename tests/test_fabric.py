"""VTI fabric: isotropic Gassmann limit, BK consistency, and the saturated low-f anisotropy."""
import numpy as np
from gsmq import fabric as fb
from gsmq.poro import gassmann


def test_anisotropic_gassmann_reduces_to_isotropic():
    Kd, Gd, Ks, Kf, phi = 20e9, 15e9, 37e9, 2.2e9, 0.1
    C = fb.anisotropic_gassmann(fb.iso_stiffness(Kd, Gd), Ks, Kf, phi)
    K_sat = C[:3, :3].sum() / 9
    assert np.isclose(K_sat, gassmann(Kd, Ks, Kf, phi), rtol=1e-12)
    assert np.isclose(C[3, 3], Gd, rtol=1e-12)                 # shear unchanged


def test_crack_compliance_ratio_and_isotropic_limit():
    C = fb.aligned_crack_dry_vti(40e9, 30e9, 0.0)
    assert np.allclose(C, fb.iso_stiffness(40e9, 30e9))
    t = fb.thomsen(fb.aligned_crack_dry_vti(40e9, 30e9, 0.1))
    assert t["epsilon"] > 0 and t["gamma"] > 0


def test_saturated_lowf_anisotropy_much_smaller_than_dry():
    """Audit B-3: using the DRY frame as the low-f limit overstates P anisotropy; the saturated
    (Brown-Korringa) limit removes most of the crack-normal compliance in P but not in S."""
    K0, G0, Ks, Kf, eps, aspect = 40e9, 30e9, 60e9, 2.2e9, 0.1, 1e-3
    phi = 4 * np.pi / 3 * aspect * eps                          # crack porosity of thin penny cracks
    Cd = fb.aligned_crack_dry_vti(K0, G0, eps)
    Cs = fb.anisotropic_gassmann(Cd, Ks, Kf, phi)
    td, ts = fb.thomsen(Cd), fb.thomsen(Cs)
    assert ts["epsilon"] < 0.2 * td["epsilon"]
    assert np.isclose(ts["gamma"], td["gamma"], rtol=1e-12)    # fluids do not change shear (Gassmann)


def test_backus_christoffel_limits_and_passivity():
    """Backus + Christoffel (ported from v1 extensions_sketch/backus_viscoelastic.py):
    identical layers -> isotropic and angle-independent Q (= the constituent loss tangents);
    elastic layers -> textbook Backus (C44 harmonic, C66 arithmetic mean of mu); viscoelastic layering ->
    directional Q with all Q^-1 > 0; SH at theta = 0 / 90 deg equals C44 / C66."""
    import numpy as np
    from gsmq.fabric import backus_vti, christoffel_vti, directional_Qinv, iso_stiffness
    mu = 60e9 * (1 + 0.01j); K = 130e9 * (1 + 0.002j)
    C = backus_vti([K, K], [mu, mu], [0.3, 0.7])
    for th in np.deg2rad([0, 30, 60, 90]):
        qP, qSV, qSH = directional_Qinv(C, th)
        assert np.isclose(qSV, 0.01, rtol=1e-9) and np.isclose(qSH, 0.01, rtol=1e-9)
        M = K + 4 / 3 * mu
        assert np.isclose(qP, M.imag / M.real, rtol=1e-9)
    Ce = backus_vti([130e9, 80e9], [60e9, 20e9], [0.5, 0.5]).real
    assert np.isclose(Ce[3, 3], 1 / (0.5 / 60e9 + 0.5 / 20e9)) and np.isclose(Ce[5, 5], 40e9)
    Ci = iso_stiffness(130e9, 60e9)
    qP, qSV, qSH = christoffel_vti(Ci, 0.7)
    assert np.isclose(qP, 130e9 + 80e9) and np.isclose(qSV, 60e9) and np.isclose(qSH, 60e9)
    Cv = backus_vti([130e9, 120e9], [60e9 * (1 + 0.02j), 80e9], [0.5, 0.5])
    for th in np.linspace(0, np.pi / 2, 7):
        assert all(q > 0 for q in directional_Qinv(Cv, th))
    assert np.isclose(christoffel_vti(Cv, 0.0)[2], Cv[3, 3]) and np.isclose(christoffel_vti(Cv, np.pi / 2)[2], Cv[5, 5])
