"""
Demo 42 -- what Q^-1(f) alone identifies, and what a modulus adds (gsmq.fit; Paper 1, Sections 2.6-2.7).

Laboratory-style Q^-1 at 13 periods (1-1000 s) of fine-grained olivine (gsmq.examples, known truth) is fitted three
ways: (A) Q^-1 alone, (B) Q^-1 with the storage modulus G', and, for comparison, (C) the creep record of demo 41 at the
same state. Q^-1 alone fixes only Delta_n/C_u inside its band: the fit is normalised (C_u = 1) and its long-period
creep is set by the smoothing penalty, not the data. Adding G' makes the moduli absolute; the time-domain record
constrains steady flow as well. A surface-wave Q^-1 with V_S and density (mantle example) shows the same with velocity.

Run from the repository root:  python demos/42_fit_Q_spectrum.py      -> demos/figs/42_fit_Q_spectrum.png
Your own data: CSV with freq_Hz (or period), Qinv (or Q), optional sigma_lnQ and M_prime_Pa or V_m_s, then
    gsmq.fit.fit_frequency(f, Qinv, M_prime=..., or V=..., rho=..., sigma_lnQ=...)
or the GUI: `gsmq-gui`, tab 3.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from gsmq import examples as X  # noqa: E402
from gsmq import fit as F  # noqa: E402
from gsmq.readouts import creep_compliance  # noqa: E402

FIGS = ROOT / "demos" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
TWO_PI = 2 * np.pi

lab = X.olivine_Q_lab(T=1373.0)
X.write_csv(lab, FIGS / "42_olivine_Q_lab.csv")
truth = lab["truth"]
rA = F.fit_frequency(lab["f"], lab["Qinv"], sigma_lnQ=lab["sigma_lnQ"])
rB = F.fit_frequency(lab["f"], lab["Qinv"], M_prime=lab["M_prime"], sigma_lnQ=lab["sigma_lnQ"], sigma_lnM=0.01)
cr = X.olivine_creep_recovery(T=1373.0)
rC = F.fit_time_series(cr["t"], cr["strain"], cr["stress"], "stress", noise=cr["noise"])
for name, r in (("(A) Q only", rA), ("(B) Q and G'", rB), ("(C) creep record", rC)):
    print(f"\n{name}: normalised={r.normalised}, C_u={r.model.C_u:.4g} "
          f"({'C_u' if r.normalised else 'Pa'}; true G_U {truth.C_u:.4g} Pa), chi2 {r.chi2_red:.2f}")
    print("  ", r.identified()["text"][0])

mantle = X.mantle_Q_seismic()
rV = F.fit_frequency(mantle["f"], mantle["Qinv"], V=mantle["V"], rho=mantle["rho"], sigma_lnQ=mantle["sigma_lnQ"])
print(f"\nmantle Q^-1 + V_S: C_u {rV.model.C_u / 1e9:.1f} GPa (true {mantle['truth'].C_u / 1e9:.1f} GPa)")

f = np.logspace(-7, 2, 200)
t = np.logspace(-2, 8, 200)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].loglog(f, truth.Qinv(TWO_PI * f), "k-", label="truth")
for r, lab_, st in ((rA, "(A) Q only", "C1-."), (rB, "(B) Q + G'", "C2:"), (rC, "(C) creep record", "C0--")):
    ax[0].loglog(f, r.model.Qinv(TWO_PI * f), st, label=lab_)
ax[0].loglog(lab["f"], lab["Qinv"], "ko", mfc="none", ms=4, label="Q data")
ax[0].set(xlabel="frequency [Hz]", ylabel="Q^-1", ylim=(1e-3, 3), title="(a) Q^-1 predicted by each fit")
ax[0].legend(fontsize=7)
ax[1].loglog(t, creep_compliance(truth, t) * truth.C_u, "k-", label="truth")
ax[1].loglog(t, creep_compliance(rA.model, t), "C1-.", label="(A), J C_u")
ax[1].loglog(t, creep_compliance(rB.model, t) * rB.model.C_u, "C2:", label="(B)")
ax[1].loglog(t, creep_compliance(rC.model, t) * rC.model.C_u, "C0--", label="(C)")
ax[1].set(xlabel="time [s]", ylabel="J(t) G_U", title="(b) creep predicted by each fit")
ax[1].legend(fontsize=7)
fig.tight_layout()
out = FIGS / "42_fit_Q_spectrum.png"
fig.savefig(out, dpi=130)
print(f"\nsaved {out.relative_to(ROOT)}")
