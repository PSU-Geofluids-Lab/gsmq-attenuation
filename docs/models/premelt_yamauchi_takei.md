# Yamauchi–Takei pre-melting (2016) + direct melt effect (2024)

[Catalogue](index.md) · `gsmq.vbr_bridge.premelt_gsm(Gu, tau_m, Tn, phi, mode, beta_B, Delta_poro, Beta_p)`, `premelt_yt24_gsm(Gu, tau_m, Tn, phi, mode="calibrated")`, `premelt_Jstar`, `premelt_X`, `premelt_viscosity_factor`, `premelt_viscosity`, `YT24_DIRECT_MELT` · demos [`18_premelt_melt.py`](../../demos/18_premelt_melt.py), [`06_premelt_water.py`](../../demos/06_premelt_water.py), [`03_vbr_bridge.py`](../../demos/03_vbr_bridge.py) · API [`gsmq.vbr_bridge`](../api.md#gsmqvbr_bridge) · SI: `SI_models_band.tex`, "Yamauchi–Takei pre-melting (2016) and melt (2024)"; `SI_andrade_prefactor.tex` Steps 4–6 (narrow kernel)

## Theory
The normalised retardation spectrum per $d\ln\tau'$, with $\tau'=\tau/\tau_M$ and $T'=T/T_{solidus}$ (YT24 eqs. 3–6, pp. 10–11; YT16):
$$X(\tau';T',\phi)=(A_B+\beta_B\phi)\,\tau'^{\alpha}+A_P(T',\phi)\exp\!\left[-\frac{\ln^2(\tau'/\tau'_P)}{2\sigma_P^2(T')}\right],$$
$A_B=0.664$, $\alpha=0.38$, $\tau'_P=6\times10^{-5}$. $A_P$ rises from 0.01 to 0.03 over $T'$ = 0.91–0.96, then $A_P^H+\beta_P\phi$ for $T'\ge1$. $\sigma_P$ rises from 4 to 7 over $T'$ = 0.92–1. YT24 final model (Table 5 line 10; Table 6): $\beta_B=6.94$, $\beta_P=1.38$, and $\Delta_{poro}=\Lambda_N\phi$ with $\Lambda_N\approx4$ (`YT24_DIRECT_MELT`; the same values as VBRc `include_direct_melt_effect=1`).
The published $J_1,J_2$ (YT24 eq. 7) are the narrow-kernel approximations
$J_1/J_U=1+\Delta_{poro}+(A_B+\beta_B\phi)p'^\alpha/\alpha+\tfrac{\sqrt{2\pi}}2A_P\sigma_P[1-\mathrm{erf}(\ln(\tau'_P/p')/\sqrt2\sigma_P)]$ and
$J_2/J_U=\tfrac\pi2[(A_B+\beta_B\phi)p'^\alpha+A_Pe^{-\ln^2(\tau'_P/p')/2\sigma_P^2}]+p'$, with $p'=1/(\omega\tau_M)$.

### Viscosity (enters only through $\mathbf H$)
YT24 eq. 9: $\eta=\eta_r(d/d_r)^m e^{(H/R)(1/T-1/T_r)}e^{(V/R)(P/T-P_r/T_r)}A_\eta(T',\phi)$. Here $A_\eta=1$ for $T'<0.94$; $\exp[-\frac{T'-0.94}{T'-0.94T'}\ln\gamma]$ for $0.94\le T'<1$ (YT16); and $\gamma^{-1}B^{-1}e^{-\lambda\phi}$ for $T'\ge1$ (YT24 eq. 10), with $\gamma=5$, $B=1$, $\lambda=30$. The reference values ($\eta_r=6.22\times10^{21}$ Pa s, $T_r=1473$ K, $P_r=1.5$ GPa, $d_r=4$ mm, $m=3$, $H=462.5$ kJ/mol, $V=7.913\times10^{-6}$ m³/mol) are the VBRc viscous `xfit_premelt` defaults.

### GSM
$X\ge0$ for $\phi\ge0$, so the model is a generalized Burgers chain $J_U=(1+\Delta_{poro})/G_U$, $\delta J_n=X(\tau'_n)w_n/G_U$, $\eta=\tau_MG_U$ (matrices as for [Andrade](andrade.md)). $\Delta_{poro}$ enters as extra unrelaxed compliance, exactly as eq. 7 adds it to $J_1$ only. It is the melt-squirt relaxation that YT24 assume relaxed at lab frequencies; at seismic frequencies it may be unrelaxed (Paper 2).

## GSM status
The printed eq. 7 is closest-admissible (narrow kernel, not KK). $X$ read as a density is an exact infinite chain (`mode="exact"`). `mode="calibrated"` (default) is the NNLS closest admissible fit to eq. 7 (misfit ≈ 8.5% max over $p'\in[10^{-14},10^2]$; ≤ 2.5% in the seismic–tidal band, see `test_premelt_exact.py`).

## Worked example
```python
from gsmq import vbr_bridge as vb
m  = vb.premelt_yt24_gsm(Gu=60e9, tau_m=1e9, Tn=1.02, phi=0.01)              # closest admissible
mx = vb.premelt_yt24_gsm(60e9, 1e9, 1.02, 0.01, mode="exact")                # X as a density
eta = vb.premelt_viscosity(T=1600., T_solidus=1600/1.02, P=2.5e9, d=5e-3, phi=0.01)
```
Results (demo 18; $T'$ = 1.02, $\tau_M=10^9$ s, 1 Hz). Printed eq. 7 gives $Q^{-1}$ = 0.0089, 0.0100, 0.0123 and 0.0183 for $\phi$ = 0, 0.003, 0.01 and 0.03. The calibrated GSM gives 0.0088, 0.0098, 0.0122 and 0.0181; the exact-X GSM gives 0.0093, 0.0104, 0.0129 and 0.0192. The melt term $\beta_B\phi$ raises the whole background: at $\phi$ = 0.01 it adds 10% to $A_B$.

![YT24 as a GSM family](../figs/models/premelt_yt24.png)

Figure (demo 18), YT24 with the direct melt effect ($\beta_B$ = 6.94, $\beta_P$ = 1.38, $\Delta_{poro}=4\phi$). (a) Normalised retardation density $X(\tau')$ per $d\ln\tau'$ (log) against $\tau'=\tau/\tau_M$ (log) at $T'$ = 1.02, for melt fractions $\phi$ = 0, 0.003, 0.01 and 0.03 (colours, legend). (b) $Q^{-1}$ against frequency (Hz) for $G_U$ = 60 GPa, $\tau_M$ = $10^9$ s, $T'$ = 1.02 and the same four $\phi$ (same colours): solid, closest-admissible GSM (`mode="calibrated"`); dashed, exact-X GSM; open circles, printed YT24 eq. 7. (c) Viscosity factor $A_\eta(T',\phi)$ (log) against $T'=T/T_{solidus}$, with $\phi$ = 0 below the solidus and $\phi$ = 0, 0.01 or 0.03 above it (colours); dotted line, the solidus. (d) $Q^{-1}$ at 1 Hz against $T/T_{solidus}$ for an illustrative profile ($T_{solidus}$ = 1600 K, 2.5 GPa, 5 mm grain size, anharmonic $G_U(T,P)$, eq. 9 viscosity): blue, melt-free; orange, melt fraction rising linearly from 0 at the solidus to 0.5% at $1.05\,T_{solidus}$. Lines: closest-admissible GSM; open circles: printed eq. 7.

![YT24 response functions](../figs/models/premelt_yt24_readouts.png)

Figure (demo 18), four response functions at $T'$ = 1.02, $\phi$ = 0.01, $G_U$ = 60 GPa, $\tau_M$ = $10^9$ s. Blue, closest-admissible GSM; orange, exact-X GSM. Here $G_U$ in the axis labels is the model's unrelaxed modulus $C_u=G_U/(1+\Delta_{poro})$. (a) Creep compliance $J(t)G_U$ (dimensionless, log) after a unit stress step, against time $t$ (s, log). (b) Relaxation modulus $G(t)/G_U$ (linear) after a unit strain step. (c) Attenuation $Q^{-1}=M''/M'$ (log) against frequency $f$ (Hz, log). (d) Storage modulus $M'(f)/G_U$ (linear). Solid lines: the GSM solution (normal modes of $\mathbf K\mathbf v=\lambda\mathbf H\mathbf v$; creep through the Gibbs dual). Open blue circles in (c) and (d): printed YT24 eq. 7, every tenth point.

![Demo 06: pre-melting peak and water](../figs/models/premelt_water_demo06.png)

Figure (demo 06), the printed YT16 formula (not the GSM) with $G_U$ = 66 GPa and $\tau_M$ = $10^3$ s. Left: $Q^{-1}$ against frequency (Hz), log–log, at $T_n=T/T_{solidus}$ = 0.85, 0.93, 0.97 and 1.00 (colours, legend); the dotted line is the pre-melting peak frequency $f_{pp}=1/(2\pi\tau'_P\tau_M)$ = 2.65 Hz. Right: $Q^{-1}$ at $T_n$ = 0.95 for water contents of 10, 50, 200 and 1000 ppm H/Si (colours): water shortens $\tau_M$ through `water_shift` (reference 50 ppm, exponent 1) and slides the whole curve along the frequency axis.

## Checks
| Test | Checks | Outcome |
|---|---|---|
| `test_model_library.py::test_yt24_defaults_reproduce_yt16_and_melt_terms` | defaults = YT16 bit-for-bit; eq. 7 with melt terms ≤ 1e-13 | pass |
| `test_model_library.py::test_yt24_exact_gsm_equals_quadrature_and_is_admissible` | exact chain = quad ≤ 1e-6; calibrated weights ≥ 0, misfit < 12%; melt raises $Q^{-1}$ | pass |
| `test_model_library.py::test_premelt_viscosity_factor` | $A_\eta$ = 1 below 0.94, continuous at $T'$ = 1, $e^{-\lambda\phi}$; eq. 9 reference state | pass |
| `test_premelt_exact.py`, `test_premelt_water.py` (existing) | YT16 exact/calibrated, VBRc match | pass |
