"""
Fig. 5 -- Nonlinear dislocation anelasticity (Breithaupt et al. 2023; Hein et al. 2025) as a GSM.

(a) stress-reduction transient creep (Breithaupt Fig. 2 set-up): forward creep after small
    reductions, reverse (Bauschinger) strain after large ones -- the back stress stores energy;
(b) forced oscillation at FIXED bias (20 MPa, 1473 K, 1 mHz): Q^-1 = tan(delta_1) vs stress amplitude,
    both branches (large-grain and full polycrystal) -- flat;
(c) the nonlinearity shows in the harmonics: THD grows in proportion to the amplitude;
(d) Q^-1(f) at small amplitude for two biases vs the EXACT tangent GSM (a Burgers element: back-stress
    SLS + linearised steady-creep dashpot), Hein et al.'s back-stress SLS (no dashpot) and VBRc's
    sigma_p = 0.8 bias convention.
Output: build/fig05_dislocation.{pdf,png}, build/fig05_dislocation.json
"""
from __future__ import annotations
import json, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
from gsmq.dislocation import DislocationCreep, breithaupt_stress_dip_model  # noqa: E402
import figstyle as fs  # noqa: E402

fs.apply()
W = lambda f: 2 * np.pi * np.asarray(f, float)  # noqa: E731
out = {}

# (a) stress-reduction transients
md, sig0, sr0 = breithaupt_stress_dip_model()
t = np.linspace(0, 1000, 3000)
red_list = (5, 40, 69, 79)
trans = {r: md.transient(t, lambda tt, r=r: sig0 * (1 - r / 100), sr0)[1] for r in red_list}
out["stress_dip_final_strain"] = {str(r): float(e[-1]) for r, e in trans.items()}

# (b, c) amplitude sweep at fixed bias
T, d, bias, f0 = 1473.0, 1e-3, 20e6, 1e-3
amps = np.array([0.25, 0.5, 1, 2, 5, 10, 15]) * 1e6
sweep = {}
for lg, name in ((True, "large-grain"), (False, "full polycrystal")):
    m = DislocationCreep(T=T, d=d, large_grain=lg)
    r = [m.forced_oscillation_full(f0, a, bias, ncyc=30, ppc=300) for a in amps]
    sweep[name] = dict(Qinv=[x["Qinv"] for x in r], THD=[x["THD"] for x in r])
out["amplitude_sweep"] = dict(T=T, d=d, bias=bias, f=f0, sigA=amps.tolist(), **sweep)

# (d) small-amplitude Q^-1(f) for two biases vs the tangent SLS and VBRc's convention
m = DislocationCreep(T=T, d=d, large_grain=True)
fq = np.logspace(-5, -1.5, 8); fl = np.logspace(-6, 0, 200)
spec = {}
for b in (5e6, 20e6):
    qn = [m.forced_oscillation_full(ff, 0.02 * b, b, ncyc=40, ppc=400)["Qinv"] for ff in fq]
    tg, sls, vb = m.tangent_gsm(b), m.tangent_sls(b), m.tangent_sls(0.8 * b)   # VBRc: sigma_p = 0.8 bias
    spec[b] = (qn, tg.Qinv(W(fl)), sls.Qinv(W(fl)), vb.Qinv(W(fl)))
    out[f"bias_{b/1e6:.0f}MPa"] = dict(
        f=fq.tolist(), Qinv_nonlinear=qn,
        max_rel_dev_vs_exact_tangent=float(np.max(np.abs(np.array(qn) / tg.Qinv(W(fq)) - 1))),
        max_rel_dev_vs_hein_sls=float(np.max(np.abs(np.array(qn) / sls.Qinv(W(fq)) - 1))),
        tangent_eta=float(tg.eta_ss))
(ROOT / "build" / "fig05_dislocation.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "amplitude_sweep"}, indent=1))

fig, ax = plt.subplots(2, 2, figsize=(fs.WIDTH_2COL, 4.3))
a = ax[0, 0]
for k, r in enumerate(red_list):
    a.plot(t, 1e3 * trans[r], color=fs.SERIES[k], ls=fs.STYLES[k], label=f"{r}% reduction")
a.axhline(0, color=fs.MUTED, lw=0.6)
a.set_yscale("symlog", linthresh=0.05, linscale=0.6)   # no kink at +-1 (linear only below 5e-5)
a.set_ylim(-12, 60)
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator  # noqa: E402
_yt = [-1, -0.1, 0, 0.1, 1, 10]
a.yaxis.set_major_locator(FixedLocator(_yt)); a.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in _yt]))
a.yaxis.set_minor_locator(NullLocator())
a.text(500, -3.2, "reverse (Bauschinger) strain", fontsize=8, color=fs.INK2, ha="center", va="top")
a.set(xlabel="time after stress reduction (s)", ylabel=r"plastic strain $\varepsilon_p$ ($10^{-3}$)",
      title="(a) transient creep after a stress reduction")
a.legend(loc="center right", fontsize=8)
a = ax[0, 1]
for k, (name, v) in enumerate(sweep.items()):
    a.semilogx(amps / 1e6, v["Qinv"], color=fs.SERIES[k], ls=fs.STYLES[k], marker="os"[k], ms=3, label=name)
a.set(xlabel=r"stress amplitude $\sigma_A$ (MPa)", ylabel=r"$Q^{-1} = \tan\delta_1$",
      title=f"(b) fixed bias {bias/1e6:.0f} MPa: Q$^{{-1}}$ flat in amplitude")
qa = np.concatenate([v["Qinv"] for v in sweep.values()])
a.set_ylim(0, 1.6 * qa.max()); a.legend(loc="lower right", fontsize=8)
a = ax[1, 0]
for k, (name, v) in enumerate(sweep.items()):
    a.loglog(amps / 1e6, v["THD"], color=fs.SERIES[k], ls=fs.STYLES[k], marker="os"[k], ms=3, label=name)
ref = 3.0 * sweep["large-grain"]["THD"][0] * amps / amps[0]           # slope-1 guide, offset above the data
a.loglog(amps / 1e6, ref, color=fs.INK2, lw=0.8, ls=(0, (4, 2)))
a.text(amps[2] / 1e6, ref[2] * 1.3, r"slope 1 ($\propto\sigma_A$)", fontsize=8, color=fs.INK2, ha="right", va="bottom")
a.set(xlabel=r"stress amplitude $\sigma_A$ (MPa)", ylabel="total harmonic distortion",
      title="(c) the nonlinearity is in the harmonics")
a.legend(loc="lower right", fontsize=8)
a = ax[1, 1]
for k, b in enumerate((5e6, 20e6)):
    qn, qt, qs, qv = spec[b]
    a.loglog(fl, qt, color=fs.SERIES[k], ls="-", lw=1.2)
    a.loglog(fl, qs, color=fs.SERIES[k], ls="--", lw=0.9)
    a.loglog(fl, qv, color=fs.SERIES[k], ls=":", lw=0.9)
    a.loglog(fq, qn, "o", color=fs.SERIES[k], ms=3.5)
from matplotlib.lines import Line2D  # noqa: E402
a.legend(handles=[Line2D([], [], color=fs.SERIES[0], lw=2, label="bias 5 MPa"),
                  Line2D([], [], color=fs.SERIES[1], lw=2, label="bias 20 MPa"),
                  Line2D([], [], color=fs.INK, marker="o", ls="none", ms=3.5, label="nonlinear model, small amplitude"),
                  Line2D([], [], color=fs.INK, ls="-", label="exact tangent GSM (Burgers)"),
                  Line2D([], [], color=fs.INK, ls="--", lw=0.9, label=r"back-stress SLS, $\sigma_p$ = bias"),
                  Line2D([], [], color=fs.INK, ls=":", lw=0.9, label=r"VBRc, $\sigma_p$ = 0.8 bias")],
         loc="lower left", fontsize=8)
a.set(xlabel="frequency (Hz)", ylabel=r"$Q^{-1}$", title="(d) small-amplitude limit = tangent GSM", ylim=(3e-6, 3))
fig.tight_layout(h_pad=1.2, w_pad=1.2)
fig.savefig(ROOT / "build" / "fig05_dislocation.pdf"); fig.savefig(ROOT / "build" / "fig05_dislocation.png", dpi=150)
