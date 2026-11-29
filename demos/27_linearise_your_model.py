"""
Demo 27. Linearise your own nonlinear model: the exact small-amplitude tangent from its potentials.

Run (from the repository root):  python demos/27_linearise_your_model.py
Physics: a nonlinear creep law with a back stress x is written as potentials (sympy; the dual dissipation
potentials Phi*_g, Phi*_r are the variables Omega_g, Omega_r below):
    glide potential   Phi*_g(sigma, x) = A s0 cosh((sigma - x)/s0)        ->  eps_p_dot = dPhi*_g/dsigma
    back-stress store Psi_b(x) = x^2/(2h)                                  (hardening modulus h)
    recovery          Phi*_r(x) = c x^(m+1)/(m+1)                          ->  x_dot = h (eps_p_dot - dPhi*_r/dx)
About a steady state at bias sigma0 the linear response to a small stress increment is EXACTLY a generalized
Burgers chain, J(w) = 1/E_U + dJ/(1 + i w tau) + 1/(i w eta): gsmq.linearise.SymbolicRateModel differentiates the
expressions symbolically and evaluates the Jacobian in 40-digit arithmetic. We verify it at one frequency against
a direct integration of the nonlinear ODE (scipy), then show the same machinery on gsmq.DislocationCreep with the
optional lattice-diffusion recovery Rlat switched on (Breithaupt et al. 2023 set Rlat = 0).
Related: Paper 1 Section on nonlinear mechanisms (dislocation back stress); docs/models/dislocation_backstress.md,
docs/models/powerlaw_tangent.md; demos 20 and 21.
Figure: demos/figs/27_linearise_your_model.png
"""
import pathlib, sys
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
import gsmq
from gsmq.linearise import SymbolicRateModel
from _plotstyle import save, plt, PAL, INK2

# ---------------------------------------------------------------- (A) your model, written as potentials
E_U = 70e9           # elastic (unrelaxed) modulus [Pa]
A, s0 = 1e-8, 5e6    # glide rate scale [1/s] and activation stress [Pa]
h = 20e9             # back-stress hardening modulus [Pa]
c, mexp = 3.5e-30, 3  # static recovery coefficient [Pa^-3 s^-1] and exponent
sig, x = sp.symbols("sigma x", real=True)
Omega_g = A * s0 * sp.cosh((sig - x) / s0)
Omega_r = c * x ** (mexp + 1) / (mexp + 1)
f_expr = sp.diff(Omega_g, sig)                            # plastic strain rate
g_expr = h * (f_expr - sp.diff(Omega_r, x))               # back-stress rate (storage - recovery)
model = SymbolicRateModel(sig, [x], f_expr, [g_expr], E_U, name="toy back-stress creep")
print("toy model:  eps_p_dot =", f_expr, "\n            x_dot     =", g_expr)

f_num = sp.lambdify((sig, x), f_expr, "numpy"); g_num = sp.lambdify((sig, x), g_expr, "numpy")


def x_steady(s):
    """Steady back stress (g = 0) by bracketing, used as the starting guess for the 40-digit Newton solve."""
    return brentq(lambda xx: g_num(s, xx), 0.0, s, xtol=1e-6)


biases = [5e6, 10e6, 20e6]
f = np.logspace(-8, -1, 200)
tangents = {}
for b in biases:
    tg, info = model.tangent(b, [x_steady(b)])
    tangents[b] = tg
    print(f"bias {b/1e6:4.0f} MPa: x_ss = {info['x_ss'][0]/1e6:6.3f} MPa, eps_dot_ss = {info['f_ss']:.2e} /s, "
          f"tangent tau = {info['tau'][0]:.3e} s, dJ E_U = {info['dJ'][0]*E_U:.3f}, eta = {info['eta']:.3e} Pa s")

# ---------------------------------------------------------------- (A') direct nonlinear forced oscillation
b0, sA, fchk = 10e6, 0.05e6, 1e-4            # bias, small stress amplitude (1% of s0), frequency [Hz]
wchk = 2 * np.pi * fchk; ncyc, ppc = 30, 200
tt = np.linspace(0, ncyc / fchk, ncyc * ppc + 1)
rhs = lambda t, y: [f_num(b0 + sA * np.sin(wchk * t), y[1]), g_num(b0 + sA * np.sin(wchk * t), y[1])]  # noqa: E731
sol = solve_ivp(rhs, (0, tt[-1]), [0.0, x_steady(b0)], t_eval=tt, method="Radau", rtol=1e-11, atol=[1e-16, 1e-3])
eps = (b0 + sA * np.sin(wchk * tt)) / E_U + sol.y[0]
keep = tt > 0.5 * tt[-1]; tk = tt[keep]
X = np.stack([np.sin(wchk * tk), np.cos(wchk * tk), np.ones_like(tk), tk - tk.mean()], 1)
coef = np.linalg.lstsq(X, eps[keep], rcond=None)[0]   # eps = sA (J' sin + Im J cos) + mean + steady-creep drift
p, q = coef[0], coef[1]
J_num = (p + 1j * q) / sA
J_tan = tangents[b0].compliance(np.array([wchk]))[0]
Q_num, Q_tan = -J_num.imag / J_num.real, float(tangents[b0].Qinv(np.array([wchk]))[0])
print(f"check at bias {b0/1e6:g} MPa, f = {fchk:g} Hz, amplitude {sA/1e6:g} MPa: nonlinear ODE Q^-1 = {Q_num:.5f}, "
      f"exact tangent Q^-1 = {Q_tan:.5f} (rel. diff {Q_num/Q_tan-1:+.1e}); |J| rel. diff {abs(J_num)/abs(J_tan)-1:+.1e}")

# ---------------------------------------------------------------- (B) DislocationCreep: Rlat off vs on
T, bias = 1473.0, 20e6
base = gsmq.DislocationCreep(T=T, d=1e-3, large_grain=True)
sr0 = base.steady_state_sig_rho(bias)
fB = np.logspace(-8, 0, 200)
cases = [("Rlat = 0 (Breithaupt 2023)", 0.0)]
for ratio in (1.0, 10.0):   # lattice recovery Rlat sr^3 = ratio x pipe recovery Rpipe sr^5 at the steady sigma_rho
    cases.append((f"Rlat on: lattice = {ratio:g} x pipe recovery", ratio * base.Rpipe * sr0 ** 2))
resB = []
for lab, Rl in cases:
    mdl = gsmq.DislocationCreep(T=T, d=1e-3, large_grain=True, Rlat=Rl)
    tg = mdl.tangent_gsm(bias)
    srs = mdl.steady_state_sig_rho(bias)
    resB.append((lab, tg, srs, mdl.eps_dot(bias, srs)))
    print(f"DislocationCreep {lab.replace('$', '').replace(chr(92), '')}: Rlat = {Rl:.2e} Pa^-3/s, sigma_rho_ss = "
          f"{srs/1e6:.3f} MPa, eps_dot_ss = {mdl.eps_dot(bias, srs):.2e} /s, tau = {tg.tau_ret[0]:.3e} s, "
          f"Q^-1(1 mHz) = {tg.Qinv(np.array([2*np.pi*1e-3]))[0]:.4f}, Q^-1(1 Hz) = {tg.Qinv(np.array([2*np.pi]))[0]:.2e}")

# ================================================================ figure
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
a = ax[0]
for k, b in enumerate(biases):
    a.loglog(f, tangents[b].Qinv(2 * np.pi * f), color=PAL[k], label=f"exact tangent, bias {b/1e6:g} MPa")
a.plot([fchk], [Q_num], "o", mfc="none", mec=INK2, ms=8, mew=1.5,
       label=f"nonlinear ODE, bias {b0/1e6:g} MPa, $\\sigma_A$ = {sA/1e6:g} MPa")
a.set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$ (small amplitude)",
      title="(a) toy back-stress creep: tangent at 3 biases", ylim=(1e-3, 30))
a.legend(loc="lower left", fontsize=7)

a = ax[1]
sig_t = b0 + sA * np.sin(wchk * tt)
eps_osc = eps - coef[2] - coef[3] * (tt - tk.mean())                    # remove the fitted mean + steady creep drift
a.plot(tt[keep][:2 * ppc] * fchk, (sig_t[keep][:2 * ppc] - b0) / sA, color=PAL[0], label=r"stress $(\sigma-\sigma_0)/\sigma_A$")
a.plot(tt[keep][:2 * ppc] * fchk, eps_osc[keep][:2 * ppc] / (sA * abs(J_num)), color=PAL[1], ls="--",
       label=r"strain (drift removed) $/(\sigma_A|J|)$")
a.text(0.02, 0.04, f"phase lag $\\delta$ = {np.degrees(np.arctan(Q_num)):.2f}°  ->  $Q^{{-1}}=\\tan\\delta$ = {Q_num:.4f}",
       transform=a.transAxes, fontsize=7.5, color=INK2)
a.set(xlabel="time (cycles)", ylabel="normalised signal", title=f"(b) direct integration at {fchk:g} Hz (2 cycles)",
      ylim=(-1.35, 1.6))
a.legend(loc="upper right", fontsize=7, ncol=1)

a = ax[2]
for k, (lab, tg, srs, ed) in enumerate(resB):
    a.loglog(fB, tg.Qinv(2 * np.pi * fB), color=PAL[k], ls=("-", "--", ":")[k],
             label=lab + f"\n   steady rate {ed:.1e} /s")
a.text(0.97, 0.97, "Rlat changes the steady-creep dashpot\n(low f), not the transient (high f)",
       transform=a.transAxes, ha="right", va="top", fontsize=7, color=INK2)
a.set(xlabel="frequency f (Hz)", ylabel=r"tangent $Q^{-1}$",
      title=f"(c) DislocationCreep {T:g} K, bias {bias/1e6:g} MPa: Rlat", ylim=(1e-4, 30))
a.legend(loc="lower left", fontsize=7)
fig.suptitle("Automatic exact linearisation of nonlinear potentials (gsmq.linearise)", fontsize=10)
fig.tight_layout()
save(fig, "27_linearise_your_model")
