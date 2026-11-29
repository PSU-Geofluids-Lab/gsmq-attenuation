"""
gsmq.mixing: linear homogenization layer: composing single-RVE GSM objects into the
heterogeneous, multiphase, textured rocks that the calibrated single-mineral models idealize away.

Everything here is the *linear* (seismic-Q / anelastic) regime, where the elastic-viscoelastic
correspondence principle (Hashin 1970) is exact: a composite's effective complex modulus is the
classical elastic homogenization formula with the real moduli replaced by the complex, frequency-
dependent moduli M_i(omega). Because each phase / mechanism is a convex Prony series, composing
them yields another (broader) effective spectrum. Four axes, in increasing geometric commitment:

  1. CO-ACTIVE MECHANISMS  (parallel_mechanisms, loss_decomposition)  -- GSM-native, EXACT.
     Several dissipative mechanisms acting on one RVE = a direct sum of internal-variable blocks
     with ADDITIVE dissipation potential Phi_tot = sum_k Phi_k.  Block-diagonal (K,H) => the
     combined relaxation operator's spectrum is the UNION of the mechanisms' spectra, and the loss
     moduli ADD:  M''_tot(omega) = sum_k M''_k(omega).  No approximation, no geometry. This is the
     deformation-mechanism-map physics, and it is just GSM.from_spectrum on concatenated spectra.

  2. PHASE MIXING  (voigt, reuss, hashin_shtrikman)  -- multimineralic aggregates.
     Complex Voigt (iso-strain, upper) / Reuss (iso-stress, lower) bound the storage modulus;
     Hashin-Shtrikman-Walpole is the tighter two-point-geometry estimate. Spectrally, Voigt mixing
     is the volume-weighted UNION of the phase spectra.

  3. SECOND-PHASE GEOMETRY  (melt_contiguity, melt_skeleton_factor, crack_density_modulus).
     The "melt/cracks are not uniform" axis: phi alone is insufficient -- the geometry (dihedral
     angle -> contiguity; crack density) sets the relaxed modulus and the squirt relaxation strength.
     Reduced, limit-correct forms (Takei 2002 contiguity; O'Connell & Budiansky 1974 crack density);
     published coefficients are substitutable.

  (Anisotropy / CPO -- a tensorial M_ijkl(omega) from an orientation distribution -- is the natural
   next axis; the GSM potentials are tensorial in principle, but it is not implemented here.)

References: Hashin & Shtrikman (1963) JMPS; Hashin (1970) Int. J. Solids Struct. (viscoelastic
correspondence); Walpole (1966) JMPS; Takei (2002) JGR 107(B2) 2043; O'Connell & Budiansky (1974)
JGR 79, 5412; Mavko, Mukerji & Dvorkin, The Rock Physics Handbook.
"""
from __future__ import annotations
import numpy as np
from .core import GSMModel

__all__ = ["series_mechanisms", "parallel_mechanisms", "loss_decomposition", "CoactiveGSM",
           "voigt", "reuss", "hashin_shtrikman", "Qinv_of",
           "melt_contiguity", "melt_skeleton_factor", "crack_density_modulus"]


def _M(obj, omega):
    """Complex modulus array M(omega) from a GSMModel, a callable, or a precomputed array."""
    omega = np.atleast_1d(np.asarray(omega, float))
    if hasattr(obj, "complex_modulus"):
        return np.atleast_1d(obj.complex_modulus(omega)).astype(complex)
    if callable(obj):
        return np.atleast_1d(obj(omega)).astype(complex)
    return np.atleast_1d(np.asarray(obj, complex))


def Qinv_of(Mstar):
    """Q^-1 = M''/M' = loss tangent of a complex modulus (this code's sign: M''=Im(M)>0)."""
    Mstar = np.asarray(Mstar, complex)
    return np.imag(Mstar) / np.real(Mstar)


# ============================================================================
# Axis 1 -- CO-ACTIVE MECHANISMS (exact, GSM-native)
# ============================================================================
class CoactiveGSM:
    """
    Several anelastic mechanisms acting on the SAME volume (shared strain), combined exactly.

    Theory: parallel dissipative mechanisms <=> a direct sum of internal-variable spaces with a
    block-diagonal viscosity/stiffness (H = diag(H_1,...,H_m), K = diag(K_1,...,K_m)) and an
    ADDITIVE dissipation potential Phi_tot(adot) = sum_k Phi_k(adot_k). Sharing one elastic backbone
    of unrelaxed modulus C_u (the generalized-Maxwell / Wiechert construction), each mechanism k
    removes stiffness equal to its own relaxation deficit  D_k(omega) = C_u^{(k)} - M_k(omega):

        M_tot(omega) = C_u - sum_k ( C_u^{(k)} - M_k(omega) ).

    Because C_u and C_u^{(k)} are real, the imaginary part is exactly additive,

        M''_tot(omega) = sum_k M''_k(omega)        (the additive-loss property),

    so co-active mechanisms superpose anelastically with NO approximation. This holds for any
    mechanism (argument `channels`), including ones with a steady-flow (viscous) tail beyond a finite Prony
    spectrum. The combined relaxation spectrum is the UNION of the mechanisms' spectra.
    """

    def __init__(self, channels, C_u=None, name="co-active"):
        import warnings
        self.channels = list(channels)
        if not self.channels:
            raise ValueError("need at least one mechanism")
        self.C_u = float(C_u) if C_u is not None else max(float(m.C_u) for m in self.channels)
        self.name = name
        # Admissibility: the combined relaxed modulus C_u - sum_k (C_u_k - C_relax_k) must stay >= 0.
        # Stacking mechanisms whose total relaxation strength exceeds the shared backbone is unphysical
        # (it would make M'(0) < 0). Check when each mechanism exposes C_u and C_relax (GSMModel does).
        try:
            dC = sum(float(m.C_u) - float(m.C_relax) for m in self.channels)
            self.C_relax = self.C_u - dC
            if self.C_relax < -1e-9 * self.C_u:
                warnings.warn(
                    f"[{name}] combined relaxed modulus C_relax={self.C_relax:.3e} Pa < 0: the "
                    f"mechanisms' total relaxation strength ({dC:.3e}) exceeds the shared backbone "
                    f"C_u={self.C_u:.3e}. Increase C_u or use anelastic (non-fully-relaxing) mechanisms.",
                    RuntimeWarning)
        except (AttributeError, TypeError):
            self.C_relax = None

    def complex_modulus(self, omega):
        """Complex modulus of the parallel (common-strain) combination: shared C_u minus every mechanism's relaxation."""
        omega = np.atleast_1d(np.asarray(omega, float))
        deficit = sum(float(m.C_u) - _M(m, omega) for m in self.channels)
        M = self.C_u - deficit
        return M[0] if M.size == 1 and np.ndim(omega) == 0 else M

    def M_prime(self, omega):
        """Storage modulus of the parallel combination."""
        return np.real(np.atleast_1d(self.complex_modulus(omega)))

    def M_double_prime(self, omega):
        """Loss modulus: exactly the sum of the mechanisms' loss moduli."""
        return np.imag(np.atleast_1d(self.complex_modulus(omega)))

    def Qinv(self, omega):
        """Q^-1 = M''/M' of the parallel combination."""
        M = np.atleast_1d(self.complex_modulus(omega))
        return np.imag(M) / np.real(M)

    @property
    def spectrum(self):
        """Concatenated finite Prony spectrum (tau_n, Delta_n): the union of the mechanisms' spectra."""
        taus = np.concatenate([np.atleast_1d(m.tau_n) for m in self.channels])
        Deltas = np.concatenate([np.atleast_1d(m.Delta_n) for m in self.channels])
        return taus, Deltas

    def summary(self):
        """One-line description of the combination."""
        return (f"{self.name}: {len(self.channels)} co-active mechanisms, "
                f"C_u={self.C_u:.3e} Pa, {self.spectrum[0].size} total relaxation modes")


def parallel_mechanisms(models, C_u=None, name="co-active"):
    """Combine co-active anelastic mechanisms into one CoactiveGSM (shared elastic backbone C_u;
    default C_u = max over the mechanisms). See CoactiveGSM for the construction and the
    additive-loss property M''_tot = sum_k M''_k."""
    return CoactiveGSM(models, C_u=C_u, name=name)


def series_mechanisms(backbone, others, name="co-active (series)"):
    """Co-active deformation mechanisms under a COMMON STRESS (the usual case for creep mechanisms in
    one grain: their strain rates add). Compliances add: the backbone supplies the elastic compliance
    J_U = 1/C_u, every mechanism adds its anelastic retardation modes, and steady flows add as
    1/eta = sum_k 1/eta_k. Built as one generalized Burgers chain (GSMModel.from_retardation), so the
    result is causal and passive for ANY admissible inputs -- including fluids -- and the loss
    COMPLIANCES are exactly additive, J''_tot = sum_k J''_k (the anelastic parts).
    Contrast `parallel_mechanisms` (common strain, shared C_u): there the relaxation strengths must fit
    inside C_u, which a fluid backbone (C_relax = 0) already exhausts."""
    J_U = 1.0 / backbone.C_u
    taus, dJs, inv_eta = [], [], 0.0
    for m in [backbone] + list(others):
        tr, dJ, eta = m.retardation_spectrum()
        taus.append(np.asarray(tr, float)); dJs.append(np.asarray(dJ, float))
        if np.isfinite(eta):
            inv_eta += 1.0 / eta
    eta_tot = np.inf if inv_eta == 0.0 else 1.0 / inv_eta
    return GSMModel.from_retardation(J_U, np.concatenate(dJs), np.concatenate(taus), eta_ss=eta_tot, name=name)


def loss_decomposition(models, omega):
    """
    Per-mechanism loss moduli and their sum, demonstrating the additive-loss property.

    Returns (per, total) where per[k] = M''_k(omega) and total = sum_k per[k]. By construction
    total == parallel_mechanisms(models).M_double_prime(omega) to machine precision (the imaginary
    part of the Wiechert sum is exactly additive). This is the precise statement that co-active
    deformation mechanisms superpose anelastically.
    """
    omega = np.atleast_1d(np.asarray(omega, float))
    per = [np.imag(_M(m, omega)) for m in models]
    return per, np.sum(per, axis=0)


# ============================================================================
# Axis 2 -- PHASE MIXING (multimineralic): complex Voigt / Reuss / Hashin-Shtrikman
# ============================================================================
def _frac(fractions, n):
    f = np.asarray(fractions, float)
    if f.size != n:
        raise ValueError(f"need {n} volume fractions, got {f.size}")
    if np.any(f < 0):
        raise ValueError("volume fractions must be non-negative")
    return f / f.sum()


def voigt(objs, fractions, omega):
    """Voigt (iso-strain, upper-bound) effective complex modulus  M_V = sum_i f_i M_i(omega)."""
    objs = list(objs); f = _frac(fractions, len(objs))
    Ms = [_M(o, omega) for o in objs]
    return sum(fi * Mi for fi, Mi in zip(f, Ms))


def reuss(objs, fractions, omega):
    """Reuss (iso-stress, lower-bound) effective complex modulus  1/M_R = sum_i f_i / M_i(omega)."""
    objs = list(objs); f = _frac(fractions, len(objs))
    Ms = [_M(o, omega) for o in objs]
    return 1.0 / sum(fi / Mi for fi, Mi in zip(f, Ms))


def _zeta(K, G):
    """Hashin-Shtrikman-Walpole shear comparison kernel zeta = (G/6)(9K+8G)/(K+2G)."""
    return (G / 6.0) * (9.0 * K + 8.0 * G) / (K + 2.0 * G)


def hashin_shtrikman(G_objs, K_phases, fractions, omega, bound="upper"):
    """
    Hashin-Shtrikman-Walpole effective complex SHEAR modulus of an isotropic N-phase aggregate.

        G_HS = [ sum_i f_i / (G_i + zeta_c) ]^{-1} - zeta_c,   zeta_c = zeta(K_c, G_c)

    with the comparison medium (K_c, G_c) = the stiffest phase (bound="upper") or softest phase
    (bound="lower"), selected by band-averaged Re(G_i). For viscoelastic (complex) moduli these are
    HS *estimates*, not strict bounds: the rigorous viscoelastic bounds are regions in the complex
    plane (Milton; Berryman). The bulk moduli K_phases set Poisson coupling and are taken real
    (bulk dissipation is negligible for these mechanisms).

    Parameters
    ----------
    G_objs   : iterable of GSMModel/callable/array  complex shear modulus per phase
    K_phases : iterable of float                    bulk modulus per phase [Pa]
    fractions, omega, bound
    """
    G_objs = list(G_objs); K_phases = np.asarray(K_phases, float)
    f = _frac(fractions, len(G_objs))
    omega = np.atleast_1d(np.asarray(omega, float))
    Gs = [_M(o, omega) for o in G_objs]                              # each (nω,)
    reG = np.array([np.mean(np.real(Gi)) for Gi in Gs])
    c = int(np.argmax(reG)) if bound == "upper" else int(np.argmin(reG))
    zc = _zeta(K_phases[c], Gs[c])                                   # complex, (nω,)
    inv = sum(fi / (Gi + zc) for fi, Gi in zip(f, Gs))
    return 1.0 / inv - zc


# ============================================================================
# Axis 3 -- SECOND-PHASE GEOMETRY (melt / cracks not uniform)
# ============================================================================
def melt_contiguity(phi, dihedral_deg=30.0, law="sqrt"):
    """Contiguity psi(phi); thin wrapper around `gsmq.texture.contiguity` (kept for the older API).
    Default here is the dihedral-angle-dependent square-root form; Paper 2 uses law="equilibrium"
    (Wimert & Hier-Majumder 2012 fit, 30 deg). See gsmq.texture for all laws."""
    from .texture import contiguity
    return contiguity(phi, law, dihedral_deg)


def melt_skeleton_factor(phi, dihedral_deg=30.0, p=None, law="sqrt"):
    """Normalized drained-skeleton shear modulus G_sk/G_s = psi^n. p = None (default): n CALIBRATED to Takei's
    small-melt softening (Delta G/G = 4 phi at 1% melt; gsmq.texture). An explicit p overrides it -- note that
    p ~ 1.5 overstates the softening several-fold (see gsmq.texture)."""
    from .texture import skeleton_moduli
    return skeleton_moduli(1.0, 1.0, phi, law=law, dihedral_deg=dihedral_deg, n_G=p)[1]


def crack_density_modulus(G0, nu0, eps):
    """
    Dilute (first-order) dry effective shear modulus of a cracked solid (O'Connell & Budiansky 1974):

        G_eff/G0 = 1 - (32/45) * (1-nu0)(5-nu0)/(2-nu0) * eps,

    with crack density eps = N <a^3>/V and uncracked Poisson ratio nu0. eps->0 recovers the intact
    solid. Fluid-saturated cracks add a squirt relaxation mechanism (combine via parallel_mechanisms
    with a SquirtFlowModel); this returns the dry/relaxed reduction.
    """
    eps = np.asarray(eps, float)
    factor = (32.0 / 45.0) * ((1.0 - nu0) * (5.0 - nu0) / (2.0 - nu0))
    return G0 * (1.0 - factor * eps)
