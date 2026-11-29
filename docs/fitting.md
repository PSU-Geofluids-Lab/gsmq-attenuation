# Fitting the two potentials to data (`gsmq.fit`) and the GUI

Every admissible relaxation spectrum is the spectrum of a GSM. In the generalized Maxwell (Wiechert) gauge,
internal variable *n* is the viscous strain of one Maxwell arm,

    Psi = 1/2 C_r eps^2 + 1/2 sum_n Delta_n (eps - alpha_n)^2,     Phi = 1/2 sum_n Delta_n tau_n alpha_n_dot^2,

so `K = diag(Delta)`, `H = diag(Delta tau)`, `B = -Delta`, `C_u = C_r + sum Delta`. Fitting the quadratic potentials is
therefore fitting non-negative strengths on a fixed grid of relaxation times, and for the three common data types the
response function is linear in them. Each fit is a non-negative least-squares (NNLS) problem with a curvature penalty on the
strengths per unit ln tau (weight by the discrepancy principle): convex, a unique minimiser for a given weight, and
admissible by construction. Theory and validation: Paper 1, Section "Fitting the potentials to data", Fig. datafit.

| Data | Function | Model | Identifies |
|---|---|---|---|
| strain-controlled record (relaxation, ramps, any strain history) | `fit_strain_controlled(t, strain, stress)` | sigma = C_r eps + sum Delta_n int exp(-(t-s)/tau_n) d eps | absolute C_u, C_r, spectrum in [first sampling interval, record length] |
| stress-controlled record (creep, recovery, forced oscillation) | `fit_stress_controlled(t, stress, strain)` | eps = J_U sigma + sum dJ_k int [1 - exp(-(t-s)/tau_k)] d sigma + (1/eta) int sigma dt | absolute J_U = 1/C_u, retardation spectrum, steady viscosity within the record |
| either, chosen by name | `fit_time_series(t, strain, stress, control)` | as above | as above |
| Q^-1(f), optionally M'(f) or V(f) and rho | `fit_frequency(f, Qinv, M_prime=..., V=..., rho=...)` | Q_i M'_i - M''_i = 0 (Q only, C_u = 1) or M', M'' directly | Delta_n/C_u only from Q alone; absolute with M' or V; spectrum in [1/(2 pi f_max), 1/(2 pi f_min)] |

Conventions: SI units, `e^{+i w t}`, frequencies in Hz for `fit_frequency` (the `Qinv` method of a model takes rad/s).
Time-series convolutions are exact for inputs that are linear between samples; a non-zero first sample is a step
from an unloaded state (`baseline="first"` instead subtracts the first sample). Give the noise standard deviation
if you know it (`noise=` in data units, `sigma_lnQ=` for Q); otherwise it is estimated from the least-smoothed fit.

```python
import numpy as np, gsmq
from gsmq import fit, examples

ex = examples.olivine_creep_recovery()                 # or your own arrays t, strain, stress
r = fit.fit_time_series(ex["t"], ex["strain"], ex["stress"], "stress", noise=ex["noise"])
print(r.identified()["text"])                          # what this record constrains, in words and numbers
f = np.logspace(-6, 2, 200)
q = r.model.Qinv(2 * np.pi * f)                        # Q^-1(f) predicted by the fitted potentials
band = r.ensemble_readouts(f=f, n_boot=20)             # 16/50/84 % over noise resampling x smoothing weights
W = r.potentials("maxwell"); B = r.potentials("burgers")   # the potentials in two gauges
```

`FitResult` carries the admissible `model` (a `GSMModel`, so every response function in `gsmq.readouts` applies), the
sensitivity `window`, the smoothing weight, the misfit, the data and fitted response, and the methods `readouts`,
`ensemble`, `ensemble_readouts`, `potentials` and `identified`.

**What the ensemble means.** It refits noise-resampled data at the chosen smoothing weight and at x0.1 and x10. Inside
the window its spread is the uncertainty from noise. Outside the window it shows how much the noise and the penalty
weight move the extrapolation, but not the form of the penalty, so there it is a lower bound on the error.

**Beyond the quadratic part.** Linear data at one state identify only the quadratic part of the potentials, up to a
change of internal variables. Records at several amplitudes (fixed-bias forced oscillation, `gsmq.DislocationCreep`) and
at several states (one activation energy: `gsmq.learned.fit_arrhenius_spectrum`) go further.

## The GUI

```bash
pip install -e ".[gui]"      # streamlit, plotly, pandas
gsmq-gui                     # or: python -m gsmq.gui, or: streamlit run gsmq/gui/app.py
```

Four tabs:
1. **Forward model**: standard linear solid, Burgers, Maxwell-Andrade, broadband olivine (Jackson & Faul 2010),
   partially molten olivine, mesoscopic flow in fractured crust; Q^-1(f), M'(f), G(t), J(t), the spectrum,
   stress-strain loops and the potentials in two gauges; JSON download.
2. **Fit a stress-strain record**: upload a CSV (time, strain, stress; any column names, units chosen in the app) or
   use an example; choose strain or stress control; the fit, its residual, what the record identifies, Q^-1(f) and
   creep predicted with the ensemble, the spectrum and the potentials; JSON and CSV downloads.
3. **Fit Q(f) data**: frequency or period, Q^-1 or Q, optional sigma of ln Q and M' or V with density (a comment line
   `# rho_kg_m3 = 3300` in the CSV sets it); the same outputs, normalised when no modulus is given. Columns are
   recognised from their names (`freq`/`Hz` or `period`, `Q` or `Qinv`, `sigma`), so a file such as
   `period_s,Q,sigma_lnQ` needs no clicks; a column that is not a positive number gives a message, not a crash.
4. **How it works**: the equations, what each data type identifies, the CSV formats.

Example CSVs in the upload format: the download button in each tab, or `gsmq.examples.write_csv`. Demos 41 and 42 run
the same workflow as scripts. Tests: `tests/test_fit.py` (exactness of the convolution basis, a deliberately wrong
quadrature that the test rejects, independent time-stepping, recovery inside the window, normalisation, gauges) and
`tests/test_gui.py` (every tab with every example, headless) and `tests/test_gui_upload.py` (uploads in a user's own
layout: period and Q, velocity in km/s with the density in a comment, a stress-strain record, a text column; the
misfit shown equals that of a direct `gsmq.fit` call on the same numbers).
