"""
Paper 2, Fig. 3 -- grain-scale squirt as exact GSMs, acting on BOTH channels.

(a) Disk-drainage kernel: one crack vs log-normal aspect-ratio populations (sigma_ln = 0.5, 1.0), each an
    exact GSM (positive retardation series), vs normalised frequency w/w_D (dilute approximation).
(b) Coupled bulk and shear loss of the Gurevich et al. (2010) modified frame with the Mavko-Jizba 4/15 shear
    rule, water-saturated sandstone: squirt attenuates shear as well as bulk.
(c) Diffusion rate w_D(alpha): alpha^3 for thin cracks, alpha^2 once fluid storage dominates, crossover at
    alpha_c = c_e K_f/E' (water and melt); the loss peak sits at nu* w_D, nu* = argmax(-Im Phi). Drawn only for
    thin cracks, alpha <= [p2_squirt].aspect_thin_max; a crossover beyond that (melt) is not drawn.
Parameters: config/params.toml [p2_squirt] (illustrative). Output: build/p2_fig03_squirt.{pdf,png,json}
"""
from __future__ import annotations
import json, pathlib, sys, tomllib
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
from gsmq.squirt import penny_gsm, distributed_penny_gsm, squirt_moduli, omega_diffusion, disk_peak_factor  # noqa: E402
import figstyle as fs  # noqa: E402

fs.apply()
C = tomllib.loads((ROOT / "config" / "params.toml").read_text())["p2_squirt"]
out = {"nu_star": disk_peak_factor()}
fig, ax = plt.subplots(1, 3, figsize=(fs.WIDTH_2COL, 2.45))
a = ax[0]
x = np.logspace(-4, 5, 400)
models = [("one crack", penny_gsm(C["kernel_MU"], C["kernel_MR"], 1.0))] + [(rf"log-normal, $\sigma$ = {s:g}", distributed_penny_gsm(C["kernel_MU"], C["kernel_MR"], 1.0, s))
                                                        for s in C["sigma_ln_aspect"]]
for k, (lab, m) in enumerate(models):
    q = m.Qinv(x); h = q >= q.max() / 2
    # JSON keys keep "$\sigma$" (read by repro/paper2_numbers.py); the legend names the width sigma_ln(alpha)
    a.loglog(x, q, color=fs.SERIES[k], ls=fs.STYLES[k], label=lab.replace(r"$\sigma$", r"$\sigma_{\ln\alpha}$"))
    out[lab] = dict(Qinv_peak=float(q.max()), fwhm_decades=float(np.log10(x[h][-1] / x[h][0])))
a.set(xlabel=r"$\omega/\omega_D$", ylabel=r"$Q^{-1}$", title="(a) disk kernel as a GSM", ylim=(1e-9, 0.2))
a.legend(loc="lower center", fontsize=8, handlelength=2.2, borderaxespad=0.2)
a = ax[1]
f = np.logspace(0, 9, 400)
P = {k: C[k] for k in ("K_dry", "mu_dry", "K_h", "phi_c", "phi_s", "aspect", "K_s")}
K, mu = squirt_moduli(2 * np.pi * f, K_f=C["K_f"], eta=C["eta_f"], **P)
qK, qS = K.imag / K.real, mu.imag / mu.real
a.loglog(f, qK, color=fs.SERIES[0], ls=fs.STYLES[0], label=r"bulk $Q_K^{-1}$")
a.loglog(f, qS, color=fs.SERIES[1], ls=fs.STYLES[1], label=r"shear $Q_S^{-1}$")
out["coupled_water"] = dict(QK_peak=float(qK.max()), QS_peak=float(qS.max()), f_peak_K=float(f[qK.argmax()]), f_peak_S=float(f[qS.argmax()]),
                            shear_to_bulk_peak=float(qS.max() / qK.max()))
a.set(xlabel="frequency (Hz)", ylabel=r"$Q^{-1}$", title="(b) coupled bulk and shear", ylim=(1e-5, 30))
a.legend(loc="upper left", fontsize=8)
a = ax[2]
al = np.logspace(-5, np.log10(C["aspect_thin_max"]), 300)     # thin cracks only: alpha <= aspect_thin_max
for k, (lab, Kf, eta) in enumerate((("water", C["K_f"], C["eta_f"]), ("melt", C["melt"]["K_f"], C["melt"]["eta"]))):
    wD = omega_diffusion(al, eta, C["E_prime"], Kf)
    a.loglog(al, out["nu_star"] * wD / (2 * np.pi), color=fs.SERIES[k], ls=fs.STYLES[k], label=lab)
    ac = (4 / np.pi) * Kf / C["E_prime"]
    out[f"alpha_c_{lab}"] = float(ac)
    if ac <= al[-1]:                                         # crossover inside the thin-crack range shown
        a.axvline(ac, color=fs.SERIES[k], lw=0.8, ls=":")
a.text(0.80, 0.05, r"crossover $\alpha_c$ (dotted)", transform=a.transAxes, va="bottom",
       ha="right", fontsize=8, color=fs.INK2)
a.set_xlim(al[0], al[-1])
a.set(xlabel=r"crack aspect ratio $\alpha$", ylabel="loss-peak frequency (Hz)", title=r"(c) squirt peak vs $\alpha$")
a.legend(loc="upper left", fontsize=8)
fig.tight_layout(w_pad=1.0)
fig.savefig(ROOT / "build" / "p2_fig03_squirt.pdf"); fig.savefig(ROOT / "build" / "p2_fig03_squirt.png", dpi=150)
(ROOT / "build" / "p2_fig03_squirt.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
