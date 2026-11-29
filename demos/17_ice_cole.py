"""
Demo 17. The Cole & Durell (1995) ice model (Tobie et al. 2025, eq. 14) as a GSM: the closest-admissible case.

Run (from the repository root):  python demos/17_ice_cole.py
Shows: T25 eq. 14 pairs J1 = the narrow-kernel integral of a sech retardation density X with J2 = the exact
Fuoss-Kirkwood loss of a DIFFERENT density F. It is therefore not a Kramers-Kronig pair. Three admissible GSMs:
'exact' (X as a density: J2 at the peak 0.216 dD vs the printed 0.265 dD, i.e. the formula overstates the peak
loss by ~23%), 'fk' (J2 exact, J1 shifted by up to ~0.03 dD) and 'calibrated' (NNLS closest fit). The KK
residual of the printed pair is shown against the (zero) residual of the GSM chains.
T25 Fig. 3 ice parameters: G = 3.3 GPa, eta = 1e14 Pa s, alpha_g = 0.53, tau_d = 3300 s, dD = 1.4e-9 /Pa.
"""
import pathlib, sys, warnings
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
from gsmq import rheology_library as rl
from _plotstyle import readout_figure, save, plt, PAL, INK2

with warnings.catch_warnings():
    warnings.simplefilter("ignore")          # sech tails: roots of negligible-weight modes are dropped (see log)
    ms = {k: rl.ColeModel(mode=k) for k in ("exact", "fk", "calibrated")}
ex = ms["exact"]
pub, gsm = ex.loss_peak()
print(f"peak loss at w tau_d = 1: printed {pub:.4f} dD, exact-X GSM {gsm:.4f} dD -> printed/exact - 1 = {pub/gsm-1:+.1%}")
print(f"FK reading: peak {ms['fk'].loss_peak()[1]:.4f} dD (= printed); calibrated: peak {ms['calibrated'].loss_peak()[1]:.4f} dD, "
      f"max Q^-1 misfit to printed over w tau_d in [1e-6, 1e6] = {ms['calibrated'].calib_misfit:.1%}")
for k, m in ms.items():
    print(f"  {k:10s}: {m.n_dof} internal variables, sum-rule C_relax = {m.C_relax:.1e} (fluid), "
          f"min Q^-1 = {m.Qinv(np.logspace(-10, 2, 49)).min():.2e} > 0")

x = np.logspace(-4, 4, 161)
w = x / ex.tau_d
anel = lambda m, ww: m.compliance(ww) - 1 / (1j * ww * m.eta) - 1 / m.G          # noqa: E731
Jp = rl.cole_published_Jstar(w, ex.G, np.inf) - 1 / ex.G
fig, ax = plt.subplots(2, 2, figsize=(8.2, 6.0))
ax[0, 0].semilogx(x, Jp.real / ex.dD, color=INK2, lw=2.6, label="T25 eq. 14 (printed)")
ax[0, 1].semilogx(x, -Jp.imag / ex.dD, color=INK2, lw=2.6, label="T25 eq. 14 (printed)")
for k, (lab, m) in enumerate([("exact: X as density", ms["exact"]), ("fk: Fuoss-Kirkwood density", ms["fk"]),
                              ("calibrated: closest NNLS fit", ms["calibrated"])]):
    J = anel(m, w)
    ax[0, 0].semilogx(x, J.real / m.dD, color=PAL[k], lw=1.4, label=lab)
    ax[0, 1].semilogx(x, -J.imag / m.dD, color=PAL[k], lw=1.4, label=lab)
    ax[1, 0].loglog(x / (2 * np.pi * ex.tau_d), m.Qinv(w), color=PAL[k], lw=1.4, label=lab)
Jfull = rl.cole_published_Jstar(w, ex.G, ex.eta)
ax[1, 0].loglog(x / (2 * np.pi * ex.tau_d), -Jfull.imag / Jfull.real, "o", mfc="none", mec=INK2, markevery=10,
                label="printed")
ax[0, 1].annotate(f"printed peak {pub:.3f}\nexact-X peak {gsm:.3f}\n(+{pub/gsm-1:.0%})", xy=(1, gsm), xytext=(40, 0.17),
                  fontsize=7.5, color=INK2, arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
xs = np.logspace(-3, 3, 13)
ws = xs / ex.tau_d
kk_p = rl.kk_storage_from_loss(lambda z: -np.imag(rl.cole_published_Jstar(z, ex.G, np.inf)), ws, 1 / ex.G)
ax[1, 1].semilogx(xs, (rl.cole_published_Jstar(ws, ex.G, np.inf).real - kk_p) / ex.dD, "o-", color=INK2,
                  label="printed pair")
for k, key in enumerate(("exact", "fk")):
    m = ms[key]
    kk = rl.kk_storage_from_loss(lambda z: -np.imag(anel(m, z)), ws, 0.0)
    ax[1, 1].semilogx(xs, (anel(m, ws).real - kk) / m.dD, "s-", ms=4, color=PAL[k], label=f"GSM {key}")
ax[0, 0].set(xlabel=r"$\omega\tau_d$", ylabel=r"$(J_1 - 1/G)/\delta D$", title="(a) storage compliance")
ax[0, 1].set(xlabel=r"$\omega\tau_d$", ylabel=r"$J_2/\delta D$ (no flow term)", title="(b) loss compliance")
ax[1, 0].set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}$ (with $\eta$ = 1e14 Pa s)", title="(c) attenuation")
ax[1, 1].set(xlabel=r"$\omega\tau_d$", ylabel=r"$(J_1 - J_1^{KK})/\delta D$", title="(d) Kramers-Kronig residual")
ax[0, 0].legend(loc="lower left"); ax[1, 1].legend(loc="upper left")
fig.suptitle(r"Cole & Durell (1995) ice (T25 eq. 14): G = 3.3 GPa, $\alpha_g$ = 0.53, $\tau_d$ = 3300 s, "
             r"$\delta D$ = 1.4e-9 Pa$^{-1}$", fontsize=10)
fig.tight_layout()
save(fig, "17_cole", "cole")

t = np.logspace(0, 8, 160); f = np.logspace(-9, 0, 160)
fig, ax = readout_figure([dict(label="Cole, exact-X GSM", model=ms["exact"],
                               pub_Jw=lambda ww: rl.cole_published_Jstar(ww, ex.G, ex.eta)),
                          dict(label="Cole, FK GSM", model=ms["fk"])],
                         t, f, "Cole ice model: four response functions of the admissible GSMs (markers: printed eq. 14)",
                         every=10)
save(fig, "17_cole_readouts", "cole_readouts")
