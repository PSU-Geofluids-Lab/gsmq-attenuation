"""
Demo 20 -- Tangent linearisation of power-law (Glen/dislocation) creep: a Maxwell GSM with eta_tan = eta_sec/n.

Run (from the repository root):  python demos/20_powerlaw_tangent.py
Shows: a Maxwell body whose dashpot follows edot = A sigma^n (dissipation potential D = n/(n+1) A^(-1/n)
|adot|^(1+1/n), non-quadratic) is loaded by a bias stress sigma0 (e.g. convective stress in an ice shell) plus a
small tidal perturbation. The integrated NONLINEAR response (markers) equals the tangent Maxwell GSM with
eta_tan = sigma0/(n edot0) = d^2 D/d adot^2 (lines), not the secant Maxwell eta_sec = sigma0/edot0 (dashed):
the relevant Maxwell time is n times shorter. Illustrative ice values: G = 3.3 GPa, n = 3,
A = 2.4e-24 Pa^-3 s^-1 (Glen law near 0 C, Cuffey & Paterson 2010), sigma0 = 100 kPa.
"""
import pathlib, sys
import numpy as np
from scipy.integrate import solve_ivp
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
from gsmq import rheology_library as rl
from _plotstyle import save, plt, PAL, INK2
import gsmq

G, n, A, s0 = 3.3e9, 3.0, 2.4e-24, 1e5
tan = rl.powerlaw_tangent_maxwell(G, A, n, s0)
sec = gsmq.MaxwellModel(G, tan.eta_sec)
tau = tan.eta / G
print(f"edot0 = {tan.edot0:.2e} /s, eta_sec = {tan.eta_sec:.2e} Pa s, eta_tan = {tan.eta:.2e} Pa s "
      f"(ratio {tan.eta_sec/tan.eta:.2f} = n), tangent Maxwell time {tau:.0f} s")


def nonlinear_modulus(w, d=1e-9):
    """Steady harmonic stress of the nonlinear body for strain = edot0 t + d sin(w t), about sigma0."""
    rhs = lambda t, s: [G * d * w * np.cos(w * t) - G * A * ((s0 + s[0]) ** n - s0 ** n)]   # noqa: E731
    T = 2 * np.pi / w
    t0 = max(30 * tau, 4 * T)
    t = np.linspace(t0, t0 + 3 * T, 900)
    sol = solve_ivp(rhs, (0, t[-1]), [0.0], t_eval=t, rtol=1e-10, atol=1e-10 * G * d, method="LSODA")
    X = np.column_stack([np.sin(w * t), np.cos(w * t)])
    cs, cc = np.linalg.lstsq(X, sol.y[0], rcond=None)[0]
    return (cs + 1j * cc) / d


wt = np.logspace(-2, 2, 9)
Mnl = np.array([nonlinear_modulus(x / tau) for x in wt])
Mt = tan.complex_modulus(wt / tau)
print(f"nonlinear (small amplitude) vs tangent Maxwell: max rel dev {np.max(np.abs(Mnl/Mt-1)):.1e}; "
      f"vs secant Maxwell: {np.max(np.abs(Mnl/sec.complex_modulus(wt/tau)-1)):.2f}")

wf = np.logspace(-2.5, 2.5, 200) / tau
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))
for k, (lab, m, ls) in enumerate([(r"tangent Maxwell, $\eta_{tan}=\eta_{sec}/n$", tan, "-"),
                                   (r"secant Maxwell, $\eta_{sec}=\sigma_0/\dot\varepsilon_0$", sec, "--")]):
    ax[0].loglog(wf * tau, m.Qinv(wf), color=PAL[k], ls=ls, label=lab)
    ax[1].semilogx(wf * tau, m.M_prime(wf) / G, color=PAL[k], ls=ls, label=lab)
ax[0].plot(wt, Mnl.imag / Mnl.real, "o", mfc="none", mec=INK2, ms=5, label="nonlinear body, integrated")
ax[1].plot(wt, Mnl.real / G, "o", mfc="none", mec=INK2, ms=5)
ax[0].set(xlabel=r"$\omega\,\eta_{tan}/G$", ylabel=r"$Q^{-1}$", title="(a) attenuation about the bias")
ax[1].set(xlabel=r"$\omega\,\eta_{tan}/G$", ylabel=r"$M'/G$", title="(b) storage modulus")
ax[0].legend(loc="lower left", fontsize=6.8)
adot = np.logspace(-2, 1, 200) * tan.edot0
D, dD, d2D = rl.powerlaw_dissipation_potential(adot, A, n)
ax[2].loglog(adot / tan.edot0, d2D, color=PAL[0], label=r"$\partial^2\mathcal{D}/\partial\dot\alpha^2$ (tangent H)")
ax[2].loglog(adot / tan.edot0, dD / adot, color=PAL[1], ls="--", label=r"$\sigma/\dot\alpha$ (secant)")
ax[2].axvline(1.0, color=INK2, lw=0.8, ls=":")
ax[2].set(xlabel=r"$\dot\alpha/\dot\varepsilon_0$", ylabel="viscosity (Pa s)", title="(c) Hessian of $\\mathcal{D}$ = tangent $H$")
ax[2].legend(loc="upper right", fontsize=6.8)
fig.suptitle(r"Power-law creep ($n$ = 3, ice) about a bias stress $\sigma_0$ = 100 kPa: the tangent GSM", fontsize=10)
fig.tight_layout()
save(fig, "20_powerlaw_tangent", "powerlaw_tangent")
