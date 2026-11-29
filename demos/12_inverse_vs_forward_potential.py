"""
inverse_vs_forward_potential.py: how the form-inverted object relates to the genuine two-potential
(free energy Psi, dissipation potential Phi) pair of a forward viscoelastic model.

Forward linear GSM:
    Psi(eps,alpha) = 1/2 C_u eps^2 + eps B^T alpha + 1/2 alpha^T K alpha      (free energy)
    Phi(alpha_dot) = 1/2 alpha_dot^T H alpha_dot                              (dissipation potential)
  => sigma = dPsi/deps = C_u eps + B^T alpha ;  H alpha_dot + K alpha = -B eps
  => complex modulus  M(w) = C_u - B^T (K + i w H)^{-1} B.
The generalized eigenproblem  K v = lambda H v  (the Spectral Hessian Decomposition) diagonalises
this into a Prony spectrum  M(w) = C_u - sum_n Delta_n/(1 + i w tau_n),  tau_n = 1/lambda_n,
sum rule  sum Delta_n = B^T K^{-1} B = C_u - C_relax.

CLAIM demonstrated below:
 (1) Every linear observable (M, Q^-1, creep, relaxation) depends on (C_u, B, K, H) ONLY through
     the spectrum {tau_n, Delta_n, C_u}. The matrices carry an internal-variable GAUGE: alpha -> T alpha
     sends (B,K,H) -> (T^T B, T^T K T, T^T H T) but leaves M(w), hence the spectrum, unchanged.
 (2) The form inversion recovers that gauge-invariant spectrum. It therefore recovers the genuine
     (Psi, Phi) up to (a) the internal-variable gauge (unobservable) and (b) band-limited resolution
     (finite-frequency data cannot resolve the fine structure of the distribution). What it returns
     is the CANONICAL member of the gauge class: the decoupled Wiechert (generalized-Maxwell) array,
     H = I, K = diag(1/tau_n), B_n = sqrt(Delta_n).
 (3) What is NOT recovered: gauge-dependent micro-structure (unobservable anyway), unresolved
     spectral detail (genuine loss), and anything nonlinear (Psi, Phi beyond quadratic).

Run (from the repository root):  python demos/12_inverse_vs_forward_potential.py
"""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gsmq as gsm
from gsmq.core import GSMModel

# ---- (0) a KNOWN forward potential pair: a 3-mode Wiechert solid (C_u, B, K, H) ----
tau_t = np.array([0.1, 3.0, 80.0]); D_t = np.array([8e9, 12e9, 6e9]); Cu = 70e9
fwd = GSMModel.from_spectrum(tau_t, D_t, C_u=Cu)
f = np.logspace(-3, 1, 48); w = 2 * np.pi * f
Qf = fwd.Qinv(w)
print("(0) forward potential (Psi,Phi) as a 3-mode Wiechert solid:")
print(f"    C_u={Cu/1e9:.0f} GPa  C_relax={fwd.C_relax/1e9:.1f} GPa  tau={tau_t}  Delta(GPa)={D_t/1e9}")
print(f"    matrices: K {fwd.K.shape}, H {fwd.H.shape}, B {fwd.B.shape}  (the Hessians of Psi, Phi)")

# ---- (1) GAUGE: relabel internal variables by a random invertible T; response is identical ----
rng = np.random.default_rng(0); n = fwd.K.shape[0]
T = rng.normal(size=(n, n)); T += 3 * np.eye(n)                  # invertible
Kp, Hp, Bp = T.T @ fwd.K @ T, T.T @ fwd.H @ T, T.T @ fwd.B
twin = GSMModel(Kp, Hp, Bp, C_u=Cu)
relQ = np.max(np.abs(twin.Qinv(w) - Qf) / Qf)
lam_fwd = np.sort(np.linalg.eigvals(np.linalg.solve(fwd.H, fwd.K)).real)
lam_twin = np.sort(np.linalg.eigvals(np.linalg.solve(Hp, Kp)).real)
print("\n(1) internal-variable GAUGE (alpha -> T alpha):")
print(f"    matrices differ: ||K'-K||/||K|| = {np.linalg.norm(Kp-fwd.K)/np.linalg.norm(fwd.K):.2f}  (NOT equal)")
print(f"    response identical: max rel diff in Q^-1 = {relQ:.2e}")
print(f"    eigenvalues 1/tau match: {np.allclose(lam_fwd, lam_twin)}  => the SPECTRUM is the invariant")

# ---- (2) FORM INVERSION recovers the gauge-invariant spectrum (the canonical Psi,Phi) ----
inv = gsm.fit_admissible_spectrum(w, Qf, tau_min=1e-3, tau_max=1e3, n_modes=40, C_u=Cu, smooth=1e-4)
relM = np.median(np.abs(inv.complex_modulus(w) - fwd.complex_modulus(w)) / np.abs(fwd.complex_modulus(w))) * 100
# where did the recovered strength land? (should cluster at tau_t)
edges = [0.03, 0.7, 20.0, 1e3]
band_strength = [inv.Delta_n[(inv.tau_n >= a) & (inv.tau_n < b)].sum() / 1e9 for a, b in zip(edges[:-1], edges[1:])]
print("\n(2) FORM INVERSION of Q^-1 -> spectrum (the canonical, decoupled Psi,Phi):")
print(f"    M(w) reproduced to median {relM:.2f}% ; C_relax {inv.C_relax/1e9:.1f} GPa (true {fwd.C_relax/1e9:.1f})")
print(f"    recovered strength near tau~0.1/3/80 s = {band_strength[0]:.1f}/{band_strength[1]:.1f}/{band_strength[2]:.1f} GPa "
      f"(true 8/12/6); the 3 modes are recovered as clusters on the grid")
print("    (a continuous/finer true spectrum would be recovered only to the data's frequency resolution.)")

print("\nSUMMARY: forward (Psi,Phi)=(C_u,B,K,H)  --SHD/GEP-->  spectrum {tau_n,Delta_n,C_u}  <--inversion-- Q^-1(w).")
print("The inverted object = the forward potential pair modulo (i) internal-variable gauge and")
print("(ii) band-limited resolution; it is exact on all LINEAR observables, blind to gauge + nonlinearity.")
