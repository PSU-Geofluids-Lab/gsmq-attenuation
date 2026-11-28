"""
Tests for gsmq.mixing — the linear homogenization layer.

Each test ties to a physical prior (docs/priors.md) or an equation of the papers:
  - co-active mechanisms: additive loss  M''_tot = sum_k M''_k  (exact, GSM-native)
  - Voigt mixing = union of weighted spectra (exact)
  - bound ordering  Reuss <= HS- <= HS+ <= Voigt  on the storage modulus (Hashin-Shtrikman)
  - single-phase / zero-crack / unit-contiguity limiting cases
  - admissibility  Q^-1 >= 0  for every effective modulus
"""
import numpy as np
import pytest
import gsmq
from gsmq import mixing


# ---------------------------------------------------------------- co-active (axis 1)
def _three_mechanisms():
    """A diffusion-like background, a dislocation-like peak, and a squirt channel (all anelastic,
    so their combined relaxation strength stays below the shared backbone C_u)."""
    bg = gsmq.OlivineModel(T=1400.0)                                  # broad background, dC~1.5e10
    pk = gsmq.StandardLinearSolid(k1=40e9, k2=20e9, eta=1e12)         # a peak, dC~0.7e10
    sq = gsmq.StandardLinearSolid(k1=30e9, k2=15e9, eta=1e8)          # a faster squirt-like peak
    return [bg, pk, sq]


def test_coactive_loss_is_additive():
    """M''_tot(omega) of the combined GSM == sum of the per-mechanism loss moduli (machine prec)."""
    mechs = _three_mechanisms()
    w = 2 * np.pi * np.logspace(-6, 2, 200)
    combined = mixing.parallel_mechanisms(mechs)
    per, total = mixing.loss_decomposition(mechs, w)
    assert np.allclose(combined.M_double_prime(w), total, rtol=1e-10, atol=1e-3)
    # and the sum really is the sum of the parts
    assert np.allclose(total, sum(per), rtol=1e-12, atol=0.0)


def test_coactive_spectrum_is_union():
    """For pure-Prony channels, the combined modulus == GSM on the concatenated (union) spectrum."""
    a = gsmq.GSMModel.from_spectrum([1e-2, 1e0], [5e9, 3e9], C_u=60e9)
    b = gsmq.GSMModel.from_spectrum([1e1, 1e3], [4e9, 2e9], C_u=60e9)
    w = 2 * np.pi * np.logspace(-5, 2, 150)
    combined = mixing.parallel_mechanisms([a, b], C_u=60e9)
    taus, Deltas = combined.spectrum
    assert taus.size == a.tau_n.size + b.tau_n.size                 # union of spectra
    union = gsmq.GSMModel.from_spectrum(taus, Deltas, 60e9)
    assert np.allclose(combined.complex_modulus(w), union.complex_modulus(w), rtol=1e-10, atol=1e-3)


def test_coactive_Qinv_positive():
    mechs = _three_mechanisms()
    w = 2 * np.pi * np.logspace(-8, 3, 300)
    co = mixing.parallel_mechanisms(mechs)
    assert co.C_relax > 0                                            # admissible relaxed modulus
    assert np.all(co.Qinv(w) >= -1e-12)


def test_coactive_overstrong_channels_warn():
    """Stacking channels whose total relaxation strength exceeds C_u must warn (M'(0) would be <0)."""
    flow = [gsmq.BurgersModel(k_M=60e9, k_K=30e9, eta_M=1e16, eta_K=1e16) for _ in range(3)]   # each relaxes to ~0
    with pytest.warns(RuntimeWarning):
        mixing.parallel_mechanisms(flow, C_u=60e9)


# ---------------------------------------------------------------- phase mixing (axis 2)
def test_voigt_is_union_of_weighted_spectra():
    """Voigt mixing of pure-Prony GSM moduli == a GSM whose spectrum is the f-weighted union."""
    a = gsmq.GSMModel.from_spectrum([1e-2, 1e0], [5e9, 3e9], C_u=70e9)
    b = gsmq.GSMModel.from_spectrum([1e1, 1e3], [4e9, 2e9], C_u=50e9)
    f = [0.7, 0.3]
    w = 2 * np.pi * np.logspace(-6, 2, 150)
    M_voigt = mixing.voigt([a, b], f, w)
    # f-weighted union: Delta scaled by f, C_u = f-weighted (Voigt averages the unrelaxed moduli too)
    taus = np.concatenate([a.tau_n, b.tau_n])
    Deltas = np.concatenate([f[0] * a.Delta_n, f[1] * b.Delta_n])
    Cu = f[0] * a.C_u + f[1] * b.C_u
    union = gsmq.GSMModel.from_spectrum(taus, Deltas, Cu)
    assert np.allclose(M_voigt, union.complex_modulus(w), rtol=1e-10, atol=1e-2)


def test_bound_ordering_storage_modulus():
    """Reuss <= HS_lower <= HS_upper <= Voigt for the storage (real) modulus, all omega."""
    rock = gsmq.OlivineModel(T=1350.0)            # stiff solid phase (shear ~ 60 GPa)
    # a soft, lossy second phase (e.g. a weak/altered phase): lower modulus SLS
    soft = gsmq.StandardLinearSolid(k1=8e9, k2=4e9, eta=1e12)
    f = [0.85, 0.15]
    Kphases = [130e9, 20e9]                      # bulk moduli (real)
    w = 2 * np.pi * np.logspace(-4, 2, 120)
    V = np.real(mixing.voigt([rock, soft], f, w))
    R = np.real(mixing.reuss([rock, soft], f, w))
    HSu = np.real(mixing.hashin_shtrikman([rock, soft], Kphases, f, w, bound="upper"))
    HSl = np.real(mixing.hashin_shtrikman([rock, soft], Kphases, f, w, bound="lower"))
    tol = 1e-3 * V                               # relative slack
    assert np.all(R <= HSl + tol)
    assert np.all(HSl <= HSu + tol)
    assert np.all(HSu <= V + tol)


def test_single_phase_limits_recover_the_phase():
    rock = gsmq.OlivineModel(T=1400.0)
    w = 2 * np.pi * np.logspace(-4, 1, 60)
    M0 = rock.complex_modulus(w)
    assert np.allclose(mixing.voigt([rock, rock], [0.6, 0.4], w), M0, rtol=1e-10)
    assert np.allclose(mixing.reuss([rock, rock], [0.6, 0.4], w), M0, rtol=1e-10)
    # f -> all in one phase
    other = gsmq.StandardLinearSolid(k1=10e9, k2=5e9, eta=1e12)
    assert np.allclose(mixing.voigt([rock, other], [1.0, 0.0], w), M0, rtol=1e-10)


def test_mixed_Qinv_nonnegative():
    rock = gsmq.OlivineModel(T=1400.0)
    soft = gsmq.StandardLinearSolid(k1=8e9, k2=4e9, eta=1e12)
    w = 2 * np.pi * np.logspace(-4, 2, 120)
    for M in (mixing.voigt([rock, soft], [0.8, 0.2], w),
              mixing.reuss([rock, soft], [0.8, 0.2], w),
              mixing.hashin_shtrikman([rock, soft], [130e9, 20e9], [0.8, 0.2], w)):
        assert np.all(mixing.Qinv_of(M) >= -1e-12)


# ---------------------------------------------------------------- geometry (axis 3)
def test_contiguity_limits():
    assert mixing.melt_contiguity(0.0) == pytest.approx(1.0)         # dry -> fully contiguous
    # more melt -> lower contiguity; smaller dihedral angle -> faster loss (more wetting)
    assert mixing.melt_contiguity(0.05, 10.0) < mixing.melt_contiguity(0.05, 50.0)
    assert mixing.melt_contiguity(0.10) < mixing.melt_contiguity(0.02)
    assert 0.0 <= float(mixing.melt_contiguity(0.30, 10.0)) <= 1.0


def test_melt_skeleton_factor_monotone():
    f0 = mixing.melt_skeleton_factor(0.0)
    f5 = mixing.melt_skeleton_factor(0.05)
    assert f0 == pytest.approx(1.0)                                  # no melt -> solid
    assert 0.0 <= f5 < f0                                            # melt softens the skeleton


def test_crack_density_limits():
    G0, nu0 = 60e9, 0.25
    assert mixing.crack_density_modulus(G0, nu0, 0.0) == pytest.approx(G0)   # intact
    assert mixing.crack_density_modulus(G0, nu0, 0.1) < G0                    # cracks soften
    # known dilute slope (32/45)(1-nu)(5-nu)/(2-nu)
    slope = (32 / 45) * ((1 - nu0) * (5 - nu0) / (2 - nu0))
    assert mixing.crack_density_modulus(G0, nu0, 0.05) == pytest.approx(G0 * (1 - slope * 0.05))


def test_series_mechanisms_fluid_backbone_admissible_and_additive():
    """Co-active mechanisms under common stress (strain rates add): compliances add exactly, and the
    result is admissible even with a fluid (Maxwell-bearing) backbone -- where the parallel (common
    strain) sum would need more relaxation than C_u allows."""
    import numpy as np
    import gsmq
    bg = gsmq.OlivineJF10(T=1600.0, P=3e9, d=5e-3, ntau=80)
    d1 = gsmq.StandardLinearSolid(k1=20e9, k2=10e9, eta=3e9)
    d2 = gsmq.StandardLinearSolid(k1=15e9, k2=8e9, eta=2e6)
    co = gsmq.series_mechanisms(bg, [d1, d2])
    w = 2 * np.pi * np.logspace(-8, 2, 60)
    J = co.compliance(w)
    parts = [m.compliance(w) - 1.0 / m.C_u for m in (bg, d1, d2)]          # anelastic (+ viscous) parts
    assert np.allclose(J - 1.0 / bg.C_u, sum(parts), rtol=1e-8, atol=0)
    assert co.C_relax == 0.0 and np.all(co.Qinv(w) > 0) and np.all(co.Delta_n >= 0)
    assert np.isclose(co.eta_ss, bg.eta_ss)                                  # SLS channels add no flow
