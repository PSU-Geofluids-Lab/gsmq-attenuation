"""
Demo 41. Fit the two potentials to a stress-strain record (gsmq.fit; Paper 1, 'Fitting the potentials to data').

A virtual creep-and-recovery test on fine-grained olivine (gsmq.examples, known truth) is written to CSV in the
format the GUI reads, read back as a user would read their own data, and fitted with an admissible GSM by
non-negative least squares (stress control: a generalized Burgers chain). A strain-controlled stress-relaxation
record of a standard linear solid is fitted the same way. The script prints what each record identifies and the
fitted potentials in the generalized Maxwell (Wiechert) gauge, and plots the record, Q^-1(f) predicted from the
record against the truth with the ensemble spread, and the cumulative relaxation spectrum.

Run from the repository root:  python demos/41_fit_stress_strain_record.py      -> demos/figs/41_fit_stress_strain_record.png
Your own data: a CSV with columns time_s, strain, stress_Pa (any names; see gsmq.examples.write_csv), then
    gsmq.fit.fit_time_series(t, strain, stress, control="stress" or "strain", noise=<s.d. or None>)
or the GUI: `gsmq-gui`, tab 2.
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

FIGS = ROOT / "demos" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
TWO_PI = 2 * np.pi

# 1. a record on disk, in the GUI's CSV format
ex = X.olivine_creep_recovery()
csv = FIGS / "41_olivine_creep_recovery.csv"
X.write_csv(ex, csv)
d = np.genfromtxt(csv, delimiter=",", names=True, comments="#")
print(f"read {csv.name}: {d.size} samples, columns {d.dtype.names}")

# 2. fit (stress control: strain is the response); the strain noise is known here
r = F.fit_time_series(d["time_s"], d["strain"], d["stress_Pa"], "stress", noise=ex["noise"])
print(f"\nfit: chi2 per datum {r.chi2_red:.2f}, smoothing {r.smooth:.2g}, {r.model.tau_n.size} relaxation modes")
print(f"G_U fitted {r.model.C_u / 1e9:.2f} GPa, true {ex['truth'].C_u / 1e9:.2f} GPa")
for line in r.identified()["text"]:
    print(" -", line)
w = F.wiechert_potentials(r.model)
print("\nWiechert potentials: Psi = 1/2 C_r eps^2 + 1/2 sum Delta_n (eps - alpha_n)^2,  Phi = 1/2 sum eta_n alpha_n_dot^2")
print("   tau_n [s]    Delta_n [GPa]   eta_n [GPa s]   (five strongest arms)")
for k in np.argsort(w["Delta"])[::-1][:5]:
    print(f"  {w['tau'][k]:10.3g}  {w['Delta'][k] / 1e9:12.4g}  {w['eta'][k] / 1e9:12.4g}")

# 3. a strain-controlled record of a standard linear solid
sls = X.sls_relaxation()
r2 = F.fit_time_series(sls["t"], sls["strain"], sls["stress"], "strain", noise=sls["noise"])
print(f"\nSLS relaxation: C_u {r2.model.C_u / 1e9:.2f} (true {sls['truth'].C_u / 1e9:.2f}) GPa, "
      f"C_r {r2.model.C_relax / 1e9:.2f} (true {sls['truth'].C_relax / 1e9:.2f}) GPa")

# 4. figure
f = np.logspace(-6, 2, 200)
E = r.ensemble_readouts(f=f, n_boot=10)
truth = ex["truth"]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ax[0].plot(d["time_s"], d["strain"] * 1e6, ".", ms=2, color="0.5", label="record")
ax[0].plot(r.data["t"], r.data["fitted"] * 1e6, "-", color="C0", label="fitted GSM")
ax[0].set(xlabel="time [s]", ylabel="strain [1e-6]", title="(a) creep and recovery")
ax[0].legend()
lo, hi = r.window
ax[1].axvspan(1 / (TWO_PI * hi), 1 / (TWO_PI * lo), color="0.92", label="window of the record")
ax[1].fill_between(f, E["Qinv"][0], E["Qinv"][2], color="C0", alpha=0.3, lw=0, label="ensemble 16-84 %")
ax[1].loglog(f, truth.Qinv(TWO_PI * f), "k--", label="truth")
ax[1].loglog(f, r.model.Qinv(TWO_PI * f), "C0", label="predicted from the record")
ax[1].set(xlabel="frequency [Hz]", ylabel="Q^-1", title="(b) attenuation from the record", ylim=(1e-3, 3))
ax[1].legend(fontsize=7)
for m, lab, st in ((truth, "truth", "k--"), (r.model, "fit", "C0")):
    o = np.argsort(m.tau_n)
    ax[2].step(m.tau_n[o], np.cumsum(m.Delta_n[o]) / m.C_u, st, where="post", label=lab)
ax[2].axvspan(lo, hi, color="0.92")
ax[2].set(xscale="log", xlabel="relaxation time [s]", ylabel="cumulative Delta/C_u", title="(c) spectrum", xlim=(1e-3, 1e8))
ax[2].legend()
fig.tight_layout()
out = FIGS / "41_fit_stress_strain_record.png"
fig.savefig(out, dpi=130)
print(f"\nsaved {out.relative_to(ROOT)}")
