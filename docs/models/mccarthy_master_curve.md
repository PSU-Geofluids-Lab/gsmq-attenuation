# McCarthy et al. (2011) master curve (VBRc xfit_mxw)

[Catalogue](index.md) · `gsmq.vbr_bridge.mxw_X`, `mxw_Jstar`, `mxw_gsm(Gu, tau_m, mode="calibrated"|"exact")` · demos [`23_vbrc_olivine.py`](../../demos/23_vbrc_olivine.py), [`03_vbr_bridge.py`](../../demos/03_vbr_bridge.py) · API [`gsmq.vbr_bridge`](../api.md#gsmqvbr_bridge) · SI: `SI_models_band.tex`, "McCarthy master curve"; `SI_andrade_prefactor.tex` Steps 4–6

## Theory
McCarthy, Takei & Hiraga (2011, *JGR* 116, B09207), normalised spectrum per $d\ln\tau'$:
$X(\tau')=0.32\,\tau'^{\,0.39-0.28/(1+2.6\tau'^{0.1})}$ for $\tau'\ge10^{-11}$ and $1853\,\tau'^{1/2}$ below. The narrow-kernel pair is $J_1=J_U[1+\int_0^{p}X\,d\ln\tau']$ and $J_2=J_U[\tfrac\pi2X(p)+p]$, with $p=1/(\omega\tau_M)$.
GSM: a generalized Burgers chain with $\delta J_n=J_UX(\tau'_n)w_n$ and $\eta=\tau_MG_U$ (matrices as for [Andrade](andrade.md)).

## GSM status
The printed pair is closest-admissible (narrow kernel, not KK); `mode="exact"` (X as a density) is an exact infinite chain.

## Worked example
```python
from gsmq import vbr_bridge as vb
m = vb.mxw_gsm(Gu=60e9, tau_m=1e9)          # closest admissible (NNLS)
m.calib_misfit                               # 0.051 (max relative Q^-1 misfit over p in [1e-14, 1e2])
```
Result (demo 23): the calibrated misfit is 5.1%. The exact-density reading has a median offset of 5%.

![Master curve (panel c)](../figs/models/vbrc_olivine.png)

Figure (demo 23). Only panel (c) belongs to this page: $Q^{-1}$ (log) against the normalised period $p=1/(\omega\tau_M)$ (log) for $G_U$ = 60 GPa and $\tau_M$ = $10^9$ s. Blue solid, closest-admissible GSM (`mode="calibrated"`); orange dashed, exact-density GSM (`mode="exact"`); open grey circles, the printed narrow-kernel pair (every tenth point). The other panels are described on [olivine_jf10.md](olivine_jf10.md).

## Checks
| Test (existing) | Checks | Outcome |
|---|---|---|
| `test_mxw_master_curve.py` (3 tests) | continuity at the branch point; calibrated is closest admissible; VBRc form is not a KK pair | pass |
