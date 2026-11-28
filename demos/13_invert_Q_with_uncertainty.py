"""
invert_Q_with_uncertainty.py — invert a measured attenuation spectrum Q^-1(f) +/- sigma to an
ENSEMBLE of admissible GSM potentials, propagating the data uncertainties.

This is the "do it properly, uncertainties and all" inversion. For a single Q^-1(f) curve the bare
fit (gsm.fit_admissible_spectrum) returns one admissible spectrum {tau_n, Delta_n, C_u, C_relax}.
That spectrum is non-unique: sparse / band-limited / noisy data under-determine the relaxation
distribution. We quantify that by a parametric bootstrap — perturb the data within its stated
uncertainty, re-invert, and report the posterior spread of admissible spectra (the recovered
potential AND its non-uniqueness).

NOTE ON STATE VARIABLES. This inversion has NONE. It does not know or use temperature, grain size,
melt fraction, water, or pressure. It recovers only the GSM *form* (the relaxation spectrum) that
reproduces the loss curve at whatever — fixed, unknown — conditions the data were measured; T is
implicit in where the spectrum sits on the tau-axis. Mapping the recovered potential to T is a
separate, degenerate step (T trades off with grain size / melt / water) and is NOT done here.

USAGE
  # synthetic self-test (default): invert a known olivine law + noise, recover it with error bars
  python demos/13_invert_Q_with_uncertainty.py
  # real data: a 3-column CSV with header  f_Hz,Qinv,sigma_log10Q  (sigma in log10 Q^-1 units)
  python demos/13_invert_Q_with_uncertainty.py  path/to/Qspectrum.csv  [C_u_GPa]

Ready for, e.g., normal-mode mantle-Q (QS4L3; Talavera-Soza, Deuss, Cobden, Faul et al. 2024,
github.com/sujania/QS4L3), QL6 mode Q's (Durek & Ekstrom 1996), or any tabulated surface-wave
Q(period) +/- sigma. Just export it to the CSV format above.
"""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # code/ on path
import gsmq as gsm
from gsmq import vbr_reference as vr


def invert_with_uncertainty(f, Qinv, sigma_log10, C_u, tau_min=1e-3, tau_max=1e3,
                            n_modes=24, smooth=3e-2, n_boot=120, seed=0):
    """Parametric bootstrap inversion. sigma_log10 = 1-sigma uncertainty in log10(Q^-1) (scalar or
    per-point). Returns (base_model, tau_n, Delta_pct[3,n_modes] = 16/50/84 percentiles in GPa)."""
    w = 2 * np.pi * np.asarray(f, float)
    base = gsm.fit_admissible_spectrum(w, Qinv, tau_min=tau_min, tau_max=tau_max,
                                       n_modes=n_modes, C_u=C_u, smooth=smooth)
    rng = np.random.default_rng(seed)
    sig = np.broadcast_to(sigma_log10, Qinv.shape)
    boots = np.empty((n_boot, base.Delta_n.size))
    for b in range(n_boot):
        Qp = Qinv * 10.0 ** rng.normal(0.0, sig)            # perturb within the stated uncertainty
        m = gsm.fit_admissible_spectrum(w, Qp, tau_min=tau_min, tau_max=tau_max,
                                        n_modes=n_modes, C_u=C_u, smooth=smooth)
        boots[b] = m.Delta_n
    pct = np.percentile(boots, [16, 50, 84], axis=0)
    return base, base.tau_n, pct


def load_csv(path):
    a = np.genfromtxt(path, delimiter=",", names=True)
    return a["f_Hz"], a["Qinv"], a["sigma_log10Q"]


if __name__ == "__main__":
    if len(sys.argv) > 1:                                    # real data path
        f, Qinv, sig = load_csv(sys.argv[1])
        C_u = (float(sys.argv[2]) * 1e9) if len(sys.argv) > 2 else 66e9
        label = f"data: {pathlib.Path(sys.argv[1]).name}"
        tmin, tmax = 1e-2, 1e4
    else:                                                    # synthetic self-test
        # "truth": real JF10 olivine bg_only law at 1200 C, sampled at 8 periods like a mode set
        f = np.logspace(-2.2, 0.2, 9)
        truth = vr.eburgers_vbrc(f, 1473.0, fit="bg_only")["Qinv"]
        C_u = float(vr.eburgers_vbrc(np.array([1.0]), 1473.0, fit="bg_only")["Gu"])
        sig = 0.05                                           # 1-sigma in log10 Q^-1 (typical seismic)
        rng = np.random.default_rng(1)
        Qinv = truth * 10.0 ** rng.normal(0.0, sig, truth.shape)   # add measurement noise
        label = "synthetic (JF10 olivine bg_only @1200C + 0.05 dex noise)"
        tmin, tmax = 1e-3, 1e3

    base, tau, pct = invert_with_uncertainty(f, Qinv, sig, C_u, tau_min=tmin, tau_max=tmax)
    w = 2 * np.pi * f
    rel = np.median(np.abs(base.Qinv(w) - Qinv) / Qinv) * 100
    print(f"Inversion of {label}")
    print(f"  points: {len(f)} over f = {f.min():.3g}-{f.max():.3g} Hz;  sigma(log10 Q^-1) = "
          f"{np.mean(np.broadcast_to(sig, np.shape(Qinv))):.3f} dex")
    print(f"  best admissible fit: median {rel:.2f}% | Delta_n>=0 {bool(np.all(base.Delta_n>=0))} | "
          f"C_u {base.C_u/1e9:.0f} GPa  C_relax {base.C_relax/1e9:.0f} GPa")
    print(f"  recovered relaxation strength sum(Delta_n) = {base.Delta_n.sum()/1e9:.1f} GPa "
          f"(bootstrap 16-84%: {pct[0].sum()/1e9:.1f}-{pct[2].sum()/1e9:.1f} GPa)")
    print("  => the 16-84% band on Delta_n(tau) is the inversion non-uniqueness; it widens where the")
    print("     data have no frequency coverage (the honest content of a Q->potential inversion).")

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, os
        os.makedirs(pathlib.Path(__file__).resolve().parent / "figs", exist_ok=True)
        fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.1))
        fw = np.logspace(np.log10(f.min()) - 0.3, np.log10(f.max()) + 0.3, 200)
        ax[0].errorbar(f, Qinv, yerr=Qinv * np.log(10) * np.broadcast_to(sig, np.shape(Qinv)),
                       fmt='o', color="#10233f", ms=6, capsize=3, label="data $\\pm\\sigma$", zorder=5)
        ax[0].loglog(fw, base.Qinv(2 * np.pi * fw), '-', color="#E25C4B", lw=2, label="inverted GSM")
        ax[0].set_xlabel("frequency (Hz)"); ax[0].set_ylabel(r"$Q^{-1}$")
        ax[0].set_title("(a) Data vs inverted potential"); ax[0].legend(fontsize=9); ax[0].grid(alpha=.15, which="both")
        ax[1].fill_between(tau, pct[0] / 1e9, pct[2] / 1e9, color="#1C7293", alpha=.3, label="16–84% (non-uniqueness)")
        ax[1].semilogx(tau, pct[1] / 1e9, color="#1C7293", lw=2, label="median")
        ax[1].semilogx(tau, base.Delta_n / 1e9, 'k--', lw=1.4, label="best fit")
        ax[1].set_xlabel(r"relaxation time $\tau_n$ (s)"); ax[1].set_ylabel(r"$\Delta_n$ (GPa per mode)")
        ax[1].set_title("(b) Recovered spectrum + uncertainty"); ax[1].legend(fontsize=8.5); ax[1].grid(alpha=.15, which="both")
        plt.tight_layout(); plt.savefig(pathlib.Path(__file__).resolve().parent / "figs" / "invert_Q_with_uncertainty.png", dpi=120)
        print("\nsaved demos/figs/invert_Q_with_uncertainty.png")
    except Exception as e:
        print("(plot skipped:", e, ")")
