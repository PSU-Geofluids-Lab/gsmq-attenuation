"""
gsmq.core: Generalized Standard Material base class.

Implements the verified two-potential GSM theory (Paper I, Section 2; derivations in its Supporting Information):

    Free energy        Psi(eps, a) = 1/2 C_u eps^2 + B^T a eps + 1/2 a^T K a      [eq:Psi]
    Dissipation pot.   Phi(adot)   = 1/2 adot^T H adot                            [eq:phi]
    Stress             sigma = dPsi/deps = C_u eps + B^T a                        [eq:stress]
    Evolution          H adot + K a = -B eps                                      [eq:biot_ode]
    Complex modulus    M(w) = C_u - B^T (i w H + K)^{-1} B                        [eq:M]
    Spectral form      M(w) = C_u - sum_n Delta_n/(1 + i w tau_n)                 [eq:Mw_prony]
    GEP                K v_n = lambda_n H v_n,  v_m^T H v_n = delta_mn            [eq:gep]
    tau_n = 1/lambda_n,  Delta_n = (v_n^T B)^2 / lambda_n                         [eq:tau_Delta]
    Sum rule           sum_n Delta_n = B^T K^{-1} B = C_u - C_relax (EQUALITY)    [eq:sumrule]
    Attenuation        Q^{-1} = M''/M'                                            [eq:Qinv]

All quantities SI (Pa, s, K). K, H symmetric positive definite (SPD).
"""
from __future__ import annotations
import warnings
from typing import Callable
import numpy as np
from scipy import linalg, integrate

__all__ = ["GSMModel", "is_spd"]


def is_spd(A: np.ndarray, tol: float = 1e-10) -> bool:
    """True if A is symmetric positive definite (Cholesky test, eigenvalue fallback)."""
    A = np.atleast_2d(A)
    if A.shape[0] != A.shape[1] or not np.allclose(A, A.T, rtol=1e-10, atol=0.0):
        return False
    try:
        np.linalg.cholesky(A)
        return True
    except np.linalg.LinAlgError:
        return bool(np.all(np.linalg.eigvalsh(A) > tol))


def _secular_spectrum(J_U, dJ, tau, eta_ss):
    """Roots/residues of the generalized-Burgers compliance (see GSMModel.from_retardation)."""
    from scipy.optimize import brentq
    order = np.argsort(tau)[::-1]                        # increasing rates r = 1/tau
    dJ, tau = dJ[order], tau[order]
    # Kelvin elements whose retardation times agree to 2e-12 in ln tau act as one element (their compliances add
    # exactly); the extra degrees of freedom are modes of zero strength (B^T v = 0) and are not returned.
    new = np.concatenate([[True], np.abs(np.diff(np.log(tau))) > 2e-12])
    if not new.all():
        grp = np.cumsum(new) - 1
        dJ = np.bincount(grp, weights=dJ)
        tau = tau[new]
    r = 1.0 / tau
    inv_eta = 0.0 if not np.isfinite(eta_ss) else 1.0 / eta_ss

    def f(x):                                            # x = ln(lambda)
        lam = np.exp(x)
        with np.errstate(divide="ignore", invalid="ignore"):   # poles lam = 1/tau_n are bracketed, never hit
            return J_U + np.sum(dJ / (1.0 - lam * tau)) - inv_eta / lam

    def fprime_s(lam):                                   # dJ/ds at s = -lam
        return -np.sum(dJ * tau / (1.0 - lam * tau) ** 2) - inv_eta / lam ** 2

    def hugging_pole(n):
        """Root closer to pole n than the bracket offset (a Kelvin element of tiny dJ_n): first-order
        perturbation about the pole. With J_reg = J(-r_n) without the n-th term, J_reg + dJ_n/(1 - lam tau_n) = 0
        gives lam = r_n (1 + dJ_n/J_reg), and the residue Delta = -1/(lam J_s) with the singular part of J_s
        taken analytically, -tau_n J_reg^2/dJ_n, since 1 - lam tau_n cannot be formed in floating point.
        The neglected terms are O(dJ_n/J_reg) relative, below 1e-12 whenever the bracket misses the root."""
        others = np.arange(r.size) != n
        rn = r[n]
        J_reg = J_U + np.sum(dJ[others] / (1.0 - rn * tau[others])) - inv_eta / rn
        lam = rn * (1.0 + dJ[n] / J_reg)
        Js_reg = -np.sum(dJ[others] * tau[others] / (1.0 - lam * tau[others]) ** 2) - inv_eta / lam ** 2
        return lam, 1.0 / (lam * (tau[n] * J_reg ** 2 / dJ[n] - Js_reg))

    lnr = np.log(r)
    tiny = 1e-12
    brackets = []                                        # (lo, hi, pole below, pole above) in ln(lambda)
    if inv_eta > 0:
        brackets.append((lnr[0] - 60.0, lnr[0] - tiny, None, 0))      # Maxwell-dominated slowest mode
    brackets += [(lnr[i] + tiny, lnr[i + 1] - tiny, i, i + 1) for i in range(len(r) - 1)]
    brackets.append((lnr[-1] + tiny, lnr[-1] + 60.0, len(r) - 1, None))   # fastest mode, above the largest rate
    lams, Deltas, n_pert = [], [], 0
    for lo, hi, below, above in brackets:
        flo, fhi = f(lo), f(hi)
        if flo * fhi > 0:
            # f increases across the interval, so the root lies outside it, within the 1e-12 offset of the
            # pole below (both values positive) or above (both negative)
            n = below if flo > 0 else above
            if n is None:
                continue
            lam, Dl = hugging_pole(n)
            n_pert += 1
        else:
            lam = np.exp(brentq(f, lo, hi, xtol=1e-14, rtol=1e-15, maxiter=500))
            Dl = -1.0 / (lam * fprime_s(lam))
        lams.append(lam); Deltas.append(Dl)
    lams = np.array(lams); Delta = np.array(Deltas)
    n_exp = len(r) + (1 if inv_eta > 0 else 0)
    if lams.size != n_exp:                               # should not happen: every bracket yields a root
        warnings.warn(f"_secular_spectrum: {lams.size} roots for {n_exp} modes")
    return lams, Delta


class GSMModel:
    """
    A linear Generalized Standard Material defined by two convex potentials.

    A model is fully specified by (K, H, B, C_u). The relaxation spectrum
    (tau_n, Delta_n) is obtained from the generalized eigenproblem K v = lambda H v
    [eq:gep]; a model may instead be constructed directly from a known diagonal
    spectrum via `from_spectrum`, which builds the *consistent* GSM matrices
    K = I, H = diag(tau), B = sqrt(Delta) (paper §2.7) rather than decorative ones.

    Parameters
    ----------
    K, H : (N, N) ndarray   SPD stiffness / viscosity matrices [Pa], [Pa s]
    B    : (N,) ndarray     strain-internal coupling [Pa]
    C_u  : float            unrelaxed modulus [Pa]
    name : str
    validate : bool         enforce SPD + sum-rule equality, finite spectrum and sum(Delta_n) <= C_u
                            (default True; C_u > 0 is always enforced)
    """

    def __init__(self, K, H, B, C_u: float, name: str = "GSMModel",
                 validate: bool = True, _diagonal_spectrum=None):
        """
        _diagonal_spectrum : optional (tau_n, Delta_n) for the canonical diagonal construction
            (K=I, H=diag(tau), B=sqrt(Delta)). When given, the trivial GEP is short-circuited
            (no dense eigh); used by `from_spectrum` for large Andrade/mush spectra.
        """
        K = np.atleast_2d(np.asarray(K, float))
        H = np.atleast_2d(np.asarray(H, float))
        B = np.atleast_1d(np.asarray(B, float)).ravel()
        N = K.shape[0]
        if K.shape != (N, N):
            raise ValueError(f"K must be square, got {K.shape}")
        if H.shape != (N, N):
            raise ValueError(f"H must match K shape, got {H.shape} vs {K.shape}")
        if B.shape != (N,):
            raise ValueError(f"B must have length {N}, got {B.shape}")

        self.K, self.H, self.B = K, H, B
        self.C_u = float(C_u)
        if not (np.isfinite(self.C_u) and self.C_u > 0):
            raise ValueError(f"[{name}] the unrelaxed modulus C_u must be finite and > 0, got {C_u!r}")
        self.name = name
        self.n_dof = N

        if _diagonal_spectrum is not None:
            tau, Delta = _diagonal_spectrum
            idx = np.argsort(tau)
            self.tau_n = np.asarray(tau, float)[idx]
            self.Delta_n = np.asarray(Delta, float)[idx]
            self.eigenvalues = 1.0 / self.tau_n
            self.eigenvectors = None
            self.C_relax = self._relaxed_from_sum()
            if validate:
                self._check_admissible()
        else:
            if validate:
                if not is_spd(K):
                    raise ValueError("K must be symmetric positive definite")
                if not is_spd(H):
                    raise ValueError("H must be symmetric positive definite")
            self._solve_gep()
            if validate:
                self._check_admissible()
                self._check_sum_rule()

    # ---- alternative constructor: from a known diagonal Debye spectrum ----
    @classmethod
    def from_spectrum(cls, tau_n, Delta_n, C_u: float, name: str = "GSMModel"):
        """
        Build a GSM from a diagonal relaxation spectrum using the *consistent*
        canonical matrices K=I, H=diag(tau), B=sqrt(Delta) (paper §2.7).

        With these, the GEP gives lambda_n = 1/tau_n and (v_n^T B)^2/lambda_n = Delta_n
        exactly, so the object's matrices truly generate its own spectrum.
        """
        tau = np.atleast_1d(np.asarray(tau_n, float)).ravel()
        Delta = np.atleast_1d(np.asarray(Delta_n, float)).ravel()
        if tau.shape != Delta.shape:
            raise ValueError("tau_n and Delta_n must have the same length")
        if not (np.all(np.isfinite(tau)) and np.all(np.isfinite(Delta))):
            raise ValueError("tau_n and Delta_n must be finite (no NaN or inf)")
        if np.any(tau <= 0):
            raise ValueError("relaxation times must be positive")
        if np.any(Delta < 0):
            raise ValueError("spectral weights must be non-negative")
        N = tau.size
        K = np.eye(N)
        H = np.diag(tau)
        B = np.sqrt(Delta)
        # canonical diagonal construction => GEP is trivial (lambda=1/tau, weights=Delta);
        # skip the dense eigh via the fast path.
        return cls(K, H, B, C_u, name=name, _diagonal_spectrum=(tau, Delta))

    @classmethod
    def from_retardation(cls, J_U: float, dJ_n, tau_ret_n, eta_ss: float = np.inf,
                         name: str = "GSMModel"):
        """
        Build the exact Helmholtz-form GSM of a Gibbs (compliance) spectrum
            J*(w) = J_U + sum_n dJ_n/(1 + i w tau_n) + 1/(i w eta_ss)
        as a generalized Burgers chain: unrelaxed spring G_U = 1/J_U in series with one Kelvin
        element per retardation mode (k_n = 1/dJ_n, eta_n = tau_n/dJ_n) and, if eta_ss is finite,
        a Maxwell dashpot. Internal variables are the element strains beta:
            Psi = 1/2 G_U (eps - sum beta)^2 + 1/2 sum k_n beta_n^2,   Phi = 1/2 sum eta_n bdot_n^2
        =>  K = G_U 11^T + diag(k_n, [0]),  H = diag(eta_n, [eta_ss]),  B = -G_U 1,  C_u = G_U.
        K is SPD (x^T K x = G_U (sum x)^2 + sum k_n x_n^2 > 0). The GEP then returns the
        *relaxation* spectrum; retardation and relaxation times differ (tau_relax < tau_ret).
        """
        dJ = np.atleast_1d(np.asarray(dJ_n, float)).ravel()
        tr = np.atleast_1d(np.asarray(tau_ret_n, float)).ravel()
        if not (np.isfinite(J_U) and J_U > 0):
            raise ValueError(f"the unrelaxed compliance J_U must be finite and > 0, got {J_U!r}")
        if np.isnan(eta_ss) or eta_ss <= 0:
            raise ValueError(f"eta_ss must be > 0 (np.inf for a solid), got {eta_ss!r}")
        if not (np.all(np.isfinite(dJ)) and np.all(np.isfinite(tr))):
            raise ValueError("dJ_n and tau_ret_n must be finite (no NaN or inf)")
        if dJ.shape != tr.shape or np.any(dJ <= 0) or np.any(tr <= 0):
            raise ValueError("need positive dJ_n and tau_ret_n of equal length")
        # drop modes carrying < 1e-12 of the total anelastic compliance: their Kelvin stiffness
        # 1/dJ_n would span >12 decades and wreck the conditioning of K (effect on J* < 1e-12)
        keep = dJ > 1e-12 * dJ.sum()
        dJ, tr = dJ[keep], tr[keep]
        G_U = 1.0 / float(J_U)
        k = 1.0 / dJ
        eta = tr / dJ
        if np.isfinite(eta_ss):
            k = np.append(k, 0.0)
            eta = np.append(eta, float(eta_ss))
        n = k.size
        K = G_U * np.ones((n, n)) + np.diag(k)
        H = np.diag(eta)
        B = -G_U * np.ones(n)
        # Relaxation spectrum from the SECULAR EQUATION rather than dense eigh: the chain's
        # relaxation rates are the roots of J(-lambda) = 0, i.e.
        #   f(lam) = J_U + sum dJ_n/(1 - lam tau_n) - 1/(lam eta_ss) = 0,
        # f is strictly increasing between consecutive retardation rates r_n = 1/tau_n, so exactly
        # one root is bracketed in each interval (interlacing) and is found to full relative
        # precision even when the rates span >20 decades (Maxwell time ~1e20 s). Weights from the
        # residue of M = 1/J:  Delta_k = -1/(lam_k J'(-lam_k)) > 0.  This equals the GEP of (K, H).
        lam, Delta = _secular_spectrum(float(J_U), dJ, tr, float(eta_ss))
        obj = cls(K, H, B, G_U, name=name, _diagonal_spectrum=(1.0 / lam, Delta))
        if np.isfinite(eta_ss):
            obj.C_relax = 0.0                            # fluid by construction (Maxwell dashpot)
        obj._check_sum_rule(rtol=1e-8)
        obj.J_U, obj.dJ_ret, obj.tau_ret, obj.eta_ss = float(J_U), dJ, tr, float(eta_ss)
        return obj

    def compliance(self, omega):
        """J*(w) = 1/M*(w) (Gibbs dual, exact)."""
        return 1.0 / self._modulus(omega)

    # ---- generalized eigenproblem [eq:gep], spectrum [eq:tau_Delta] ----
    def _solve_gep(self):
        # V^T H V = I (H-orthonormal). LAPACK dsygv (implicit QL/QR), not SciPy's default divide-and-conquer
        # dsygvd: on wide spectra dsygvd loses the slow rates once they span ~15 decades, while dsygv keeps
        # ~1e-6 relative to 30 decades (Paper I SI; repro/paper1/si_solver_range.py). Chains built with
        # from_retardation and from_spectrum never reach this solver.
        lam, V = linalg.eigh(self.K, self.H, driver="gv")
        if np.any(lam <= 0):
            raise ValueError("non-positive generalized eigenvalue (check K, H SPD)")
        Bv = self.B @ V                                 # (v_n^T B)
        self.eigenvalues = lam
        self.eigenvectors = V
        self.tau_n = 1.0 / lam
        self.Delta_n = Bv**2 / lam                      # H-normalized => no W_n factor
        # sort by relaxation time
        idx = np.argsort(self.tau_n)
        for a in ("tau_n", "Delta_n", "eigenvalues"):
            setattr(self, a, getattr(self, a)[idx])
        self.eigenvectors = self.eigenvectors[:, idx]
        # relaxed modulus from the spectrum, and independently from B^T K^{-1} B
        self.C_relax = self._relaxed_from_sum()

    def _relaxed_from_sum(self) -> float:
        """C_relax = C_u - sum Delta, with round-off snapped to an exact 0 (fluid). A relaxed modulus
        below 1e-12 C_u is not resolvable in double precision, and a +/-1e-15 C_u residue would
        otherwise flip the sign of M'(w) at w tau_max << 1 (negative Q^-1) and fake a solid."""
        c = self.C_u - float(self.Delta_n.sum())
        return 0.0 if abs(c) < 1e-12 * abs(self.C_u) else c

    def _check_admissible(self):
        """Reject a spectrum that no convex free energy generates: tau_n and Delta_n finite, and
        sum_n Delta_n <= C_u, i.e. C_relax >= 0 (a relative excess up to 1e-9 is round-off of a fluid)."""
        if not (np.all(np.isfinite(self.tau_n)) and np.all(np.isfinite(self.Delta_n))):
            raise ValueError(f"[{self.name}] relaxation times and strengths must be finite (no NaN or inf)")
        s = float(self.Delta_n.sum())
        if s > self.C_u * (1.0 + 1e-9):
            raise ValueError(f"[{self.name}] sum(Delta_n) = {s:.6e} exceeds C_u = {self.C_u:.6e} by a relative "
                             f"{s / self.C_u - 1.0:.3e}: the relaxed modulus C_u - sum(Delta_n) would be negative "
                             "(free energy not convex; Q^-1 < 0 at low frequency)")

    def _check_sum_rule(self, rtol: float = 1e-8):
        """Verify the EQUALITY sum_n Delta_n == B^T K^{-1} B (not just <= C_u)."""
        bkb = float(self.B @ np.linalg.solve(self.K, self.B))
        s = float(self.Delta_n.sum())
        rel = abs(s - bkb) / max(abs(bkb), 1e-300)
        if rel > rtol:
            warnings.warn(f"[{self.name}] sum-rule equality off by {rel:.2e} "
                          f"(sum Delta={s:.6e}, B^T K^-1 B={bkb:.6e})", RuntimeWarning)
        if self.C_relax < -rtol * self.C_u:
            warnings.warn(f"[{self.name}] negative relaxed modulus C_relax={self.C_relax:.3e}",
                          RuntimeWarning)
        return rel

    # ---- core modulus (single vectorized implementation; C-7 fix) ----
    def _modulus(self, omega, tau_scale: float = 1.0):
        """M(w) = C_u - sum_n Delta_n/(1 + i w tau_n) = C_relax + sum_n Delta_n i w tau_n/(1 + i w tau_n).
        The second (algebraically identical) form is used: it has no C_u - sum Delta cancellation, so
        M' stays positive and Q^-1 accurate for w tau << 1 (fluids, long periods)."""
        omega = np.atleast_1d(np.asarray(omega, float))
        tau = self.tau_n[:, None] * tau_scale            # (N,1)
        x = 1j * omega[None, :] * tau                    # (N, len w)
        M = self.C_relax + np.sum(self.Delta_n[:, None] * x / (1.0 + x), axis=0)
        return M

    def complex_modulus(self, omega):
        """Complex modulus M*(w) = C_u - sum_n Delta_n/(1 + i w tau_n) (e^{+i w t}); scalar in, scalar out."""
        omega = np.atleast_1d(np.asarray(omega, float))
        M = self._modulus(omega)
        return M[0] if M.size == 1 and np.ndim(omega) == 0 else M

    def M_prime(self, omega):
        """Storage modulus M'(w)."""
        return np.real(self._modulus(omega))

    def M_double_prime(self, omega):
        """Loss modulus M''(w) >= 0 (passivity)."""
        return np.imag(self._modulus(omega))

    def Qinv(self, omega, tau_scale: float = 1.0):
        """Q^{-1}(w) = M''/M' [eq:Qinv]. Optional tau_scale applies a uniform time shift."""
        M = self._modulus(omega, tau_scale=tau_scale)
        Mp, Mpp = np.real(M), np.imag(M)
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(np.abs(Mp) > 1e-300, Mpp / Mp, 0.0)
        return q

    def time_domain_response(self, t, epsilon_t: Callable, method: str = "LSODA"):
        """
        Integrate H a' + K a = -B eps(t), a(0)=0; return (sigma(t), alpha(t)).
        sigma = C_u eps + B^T a   [eq:stress]  (note: +B^T a, verified sign).
        """
        t = np.asarray(t, float)
        if t[0] != 0:
            raise ValueError("time array must start at 0")
        if not np.all(np.diff(t) > 0):
            raise ValueError("time array must be strictly increasing")
        Hinv = linalg.inv(self.H)
        K, B = self.K, self.B

        def rhs(_t, a):
            return Hinv @ (-K @ a - B * epsilon_t(_t))

        sol = integrate.solve_ivp(rhs, (t[0], t[-1]), np.zeros(self.n_dof),
                                  t_eval=t, method=method, rtol=1e-9, atol=1e-12)
        if sol.status != 0:
            warnings.warn(f"ODE solver status {sol.status}: {sol.message}")
        alpha = sol.y.T
        eps = np.array([epsilon_t(ti) for ti in t])
        sigma = self.C_u * eps + alpha @ self.B          # +B^T a
        return sigma, alpha

    def retardation_spectrum(self):
        """Gibbs (creep) spectrum. Under stress control the internal variables obey
            H a' + (K - B B^T / C_u) a = -B sigma / C_u,   eps = (sigma - B^T a) / C_u,
        so retardation rates are the generalized eigenvalues of (K - B B^T/C_u, H). Returns
        (tau_ret, dJ) with J*(w) = 1/C_u + sum dJ/(1 + i w tau_ret) [+ 1/(i w eta) if C_relax = 0,
        in which case the zero eigenvalue is dropped and returned as eta = 1/(lim)]. Retardation and
        relaxation times interlace, and tau_ret > tau_relax mode by mode.
        Uses the relaxation spectrum (tau_n, Delta_n) and residues of J = 1/M, so it is valid for any
        construction (including from_spectrum / from_retardation)."""
        from scipy.optimize import brentq
        tau, Dl, Cu = self.tau_n, self.Delta_n, self.C_u
        order = np.argsort(tau); tau, Dl = tau[order], Dl[order]
        Ms = lambda s: Cu - np.sum(Dl / (1.0 + s * tau))          # noqa: E731
        dMs = lambda s: np.sum(Dl * tau / (1.0 + s * tau) ** 2)   # noqa: E731
        # zeros of M(s) on s<0 lie between consecutive poles s=-1/tau_n (interlacing); M is
        # increasing in s between poles. Solve in x=ln(-s), which keeps the bracketing stable.
        r = np.sort(1.0 / tau)                                      # pole rates, ascending
        f = lambda x: Ms(-np.exp(x))                               # noqa: E731
        lnr = np.log(r); tiny = 1e-12
        br = [(lnr[i] + tiny, lnr[i + 1] - tiny) for i in range(len(r) - 1)]
        # Fluid (M(0) = 0): the slowest "zero" is s = 0 itself (steady flow, returned as eta). Decide
        # this from structure, not from the sign of the rounded C_relax -- a +1e-15 C_u round-off
        # would otherwise create a spurious root below the slowest pole that duplicates the dashpot.
        fluid = self.C_relax == 0.0                   # exact zero: set structurally / snapped (_relaxed_from_sum)
        if not fluid:
            br.insert(0, (lnr[0] - 60.0, lnr[0] - tiny))
        rates = []
        for lo, hi in br:
            if f(lo) * f(hi) < 0:
                rates.append(np.exp(brentq(f, lo, hi, xtol=1e-14, rtol=1e-15, maxiter=500)))
        rates = np.array(rates)
        tau_ret = 1.0 / rates
        # residue of J=1/M at s0=-q is 1/M'(s0); a term dJ/(1+s tau_ret) has residue dJ*q
        dJ = np.array([1.0 / (dMs(-q) * q) for q in rates])
        eta = np.inf
        if fluid:                                                   # M(0)=0, J ~ 1/(M'(0) s)
            eta = float(np.sum(Dl * tau))                           # steady-state viscosity M'(0)
        n_exp = len(r) - 1 if fluid else len(r)
        if rates.size != n_exp:
            warnings.warn(f"retardation_spectrum: {rates.size} roots for {n_exp} expected modes")
        return tau_ret, dJ, eta

    def creep_response(self, t, sigma_t: Callable, method: str = "LSODA"):
        """Stress-controlled (creep) integration: H a' + (K - B B^T/C_u) a = -B sigma(t)/C_u,
        a(0)=0; returns (eps(t), alpha(t)) with eps = (sigma - B^T a)/C_u."""
        t = np.asarray(t, float)
        if t[0] != 0 or not np.all(np.diff(t) > 0):
            raise ValueError("time array must start at 0 and increase strictly")
        Keff = self.K - np.outer(self.B, self.B) / self.C_u
        Hinv = linalg.inv(self.H)
        B, Cu = self.B, self.C_u
        sol = integrate.solve_ivp(lambda _t, a: Hinv @ (-Keff @ a - B * sigma_t(_t) / Cu),
                                  (t[0], t[-1]), np.zeros(self.n_dof), t_eval=t, method=method,
                                  rtol=1e-9, atol=1e-30)
        alpha = sol.y.T
        sig = np.array([sigma_t(ti) for ti in t])
        return (sig - alpha @ B) / Cu, alpha

    def summary(self) -> str:
        """One-line description: size, C_u, C_relax, sum of strengths and the range of relaxation times."""
        return (f"{self.name}: N={self.n_dof}, C_u={self.C_u:.4e} Pa, "
                f"C_relax={self.C_relax:.4e} Pa, sum Delta={self.Delta_n.sum():.4e} Pa, "
                f"tau in [{self.tau_n.min():.2e}, {self.tau_n.max():.2e}] s")
