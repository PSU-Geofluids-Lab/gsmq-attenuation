"""
Demo 18 -- Yamauchi & Takei pre-melting (2016) + direct melt effect (2024) as a GSM family.

Run (from the repository root):  python demos/18_premelt_melt.py
Shows: the YT24 retardation spectrum X(tau'; T', phi) = (A_B + beta_B phi) tau'^alpha + A_P(T', phi) G(ln tau')
(beta_B = 6.94, beta_P = 1.38, Delta_poro = 4 phi), its admissible GSMs (exact density and closest admissible
fit to YT24 eq. 7), the near-solidus viscosity factor A_eta(T', phi) (YT16; YT24 eq. 10), and Q^-1 at 1 Hz
across the solidus with the full eq. 9 viscosity. State variables enter only through H (tau_M) and the
spectrum amplitudes: one potential pair per state. Solidus, grain size and melt path are ILLUSTRATIVE.
"""
import pathlib, sys, warnings
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "demos"))
from gsmq import vbr_bridge as vb
from gsmq.vbr_reference import Gu_anharmonic
from _plotstyle import readout_figure, save, plt, PAL, INK2

C = vb.YT24_DIRECT_MELT
Gu, tm, Tn = 60e9, 1e9, 1.02
kw = lambda phi: dict(beta_B=C["beta_B"], Beta_p=C["Beta_p"], Delta_poro=C["Lambda_poro"] * phi)   # noqa: E731
f = np.logspace(-6, 2, 120); w = 2 * np.pi * f
print(f"YT24 direct melt terms: {C}")
fig, ax = plt.subplots(2, 2, figsize=(8.2, 6.0))
tn = np.logspace(-14, 1, 300)
for k, phi in enumerate((0.0, 0.003, 0.01, 0.03)):
    X = vb.premelt_X(tn, Tn, phi, beta_B=C["beta_B"], Beta_p=C["Beta_p"])
    ax[0, 0].loglog(tn, X, color=PAL[k], label=rf"$\phi$ = {phi}")
    ex = vb.premelt_yt24_gsm(Gu, tm, Tn, phi, mode="exact")
    ca = vb.premelt_yt24_gsm(Gu, tm, Tn, phi)
    qp = vb.Qinv_from_Jstar(vb.premelt_Jstar(w, Gu, tm, Tn, phi=phi, **kw(phi)))
    ax[0, 1].loglog(f, ca.Qinv(w), color=PAL[k], label=rf"$\phi$ = {phi}")
    ax[0, 1].loglog(f, ex.Qinv(w), color=PAL[k], ls="--", lw=1.1)
    ax[0, 1].plot(f[::10], qp[::10], "o", mfc="none", mec=PAL[k], ms=4.5)
    print(f"  T'={Tn}, phi={phi}: Q^-1(1 Hz) printed eq.7 {qp[np.argmin(abs(f-1))]:.4f}, calibrated GSM "
          f"{ca.Qinv(np.array([2*np.pi]))[0]:.4f} (misfit {ca.calib_misfit:.1%}), exact-X GSM "
          f"{ex.Qinv(np.array([2*np.pi]))[0]:.4f}")
ax[0, 0].set(xlabel=r"$\tau' = \tau/\tau_M$", ylabel=r"$X(\tau')$ per $d\ln\tau'$",
             title=f"(a) YT24 spectrum at T' = {Tn}", ylim=(1e-4, 1))
ax[0, 0].legend(loc="upper left")
ax[0, 1].set(xlabel=r"frequency f (Hz), $\tau_M$ = 1e9 s", ylabel=r"$Q^{-1}$",
             title="(b) lines: closest-admissible GSM, dashed: exact-X\nmarkers: YT24 eq. 7")
Tp = np.linspace(0.88, 1.08, 300)
for k, phi in enumerate((0.0, 0.01, 0.03)):
    ax[1, 0].semilogy(Tp, vb.premelt_viscosity_factor(Tp, np.where(Tp >= 1, phi, 0.0)), color=PAL[k],
                      label=rf"$\phi$ = {phi} above solidus")
ax[1, 0].axvline(1.0, color=INK2, lw=0.8, ls=":")
ax[1, 0].set(xlabel=r"$T' = T/T_{solidus}$", ylabel=r"$A_\eta(T',\phi)$", title="(c) near-solidus viscosity factor")
ax[1, 0].legend(loc="lower left")
Tsol, P, d = 1600.0, 2.5e9, 5e-3                               # illustrative
Ts = np.linspace(0.85 * Tsol, 1.06 * Tsol, 40)
for k, (lab, phifun) in enumerate([(r"$\phi$ = 0", lambda T: 0.0),
                                    (r"$\phi$ = 0.5% x (T-T$_s$)/(0.05 T$_s$) above solidus",
                                     lambda T: 0.005 * max(T / Tsol - 1, 0) / 0.05)]):
    qg, qp_ = [], []
    for T in Ts:
        phi = phifun(T); G = Gu_anharmonic(T, P)
        eta = vb.premelt_viscosity(T, Tsol, P, d, phi)[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = vb.premelt_yt24_gsm(G, eta / G, T / Tsol, phi)
        qg.append(m.Qinv(np.array([2 * np.pi]))[0])
        qp_.append(vb.Qinv_from_Jstar(vb.premelt_Jstar(np.array([2 * np.pi]), G, eta / G, T / Tsol, phi=phi, **kw(phi)))[0])
    ax[1, 1].semilogy(Ts / Tsol, qg, color=PAL[k], label=lab)
    ax[1, 1].plot(Ts[::3] / Tsol, qp_[::3], "o", mfc="none", mec=PAL[k], ms=4.5)
ax[1, 1].axvline(1.0, color=INK2, lw=0.8, ls=":")
ax[1, 1].set(xlabel=r"$T/T_{solidus}$ ($T_s$ = 1600 K, 2.5 GPa, d = 5 mm; illustrative)", ylabel=r"$Q^{-1}$ at 1 Hz",
             title="(d) across the solidus, eq. 9 viscosity")
ax[1, 1].legend(loc="upper left", fontsize=6.8)
fig.suptitle("Yamauchi & Takei (2016, 2024): pre-melting + melt as a GSM family", fontsize=10)
fig.tight_layout()
save(fig, "18_premelt_melt", "premelt_yt24")

phi = 0.01
t = np.logspace(3, 11, 150)
fig, ax = readout_figure(
    [dict(label="closest-admissible GSM", model=vb.premelt_yt24_gsm(Gu, tm, Tn, phi),
          pub_Jw=lambda ww: vb.premelt_Jstar(ww, Gu, tm, Tn, phi=phi, **kw(phi))),
     dict(label="exact-X GSM", model=vb.premelt_yt24_gsm(Gu, tm, Tn, phi, mode="exact"))],
    t, np.logspace(-11, 1, 150), rf"YT24 at T' = {Tn}, $\phi$ = {phi}, $\tau_M$ = 1e9 s (markers: YT24 eq. 7)", every=10)
save(fig, "18_premelt_readouts", "premelt_yt24_readouts")
