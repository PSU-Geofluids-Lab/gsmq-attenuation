# Partially molten olivine (MushJF10)

[Catalogue](index.md) · class `gsmq.MushJF10(phi, T, P, d, fit, c_mu=4, alpha_phi=25, x_phi_c=1, phi_c=1e-5)` · demos [`23_vbrc_olivine.py`](../../demos/23_vbrc_olivine.py), [`02_olivine_mush.py`](../../demos/02_olivine_mush.py) · API [`gsmq.materials`](../api.md#gsmqmaterials) · SI: `SI_sensitivity.tex` (melt enters as in `SI_models_band.tex`, "Extended Burgers (Jackson and Faul)")

## Theory
The [OlivineJF10](olivine_jf10.md) Gibbs chain with two explicit melt effects:
1. unrelaxed (contiguity/poroelastic) softening: every compliance ($J_U$ and all $\delta J_n$) is scaled by $1/(1-c_\mu\phi)$, with $c_\mu=\Lambda_N\approx4$ (Takei 2002; YT24);
2. melt weakening of all time scales: $\tau\to\tau e^{-\alpha_\phi\phi}$, $\alpha_\phi=25$ (Mei et al. 2002; Hirth & Kohlstedt 2003). There is an optional Holtzman (2016) small-melt step $x_{\phi_c}^{\mathrm{erf}(\phi/\phi_c)}$, off by default as in VBRc.

The potentials are those of the olivine chain with $\mathbf K$ scaled by $(1-c_\mu\phi)$ and $\mathbf H$ by $(1-c_\mu\phi)e^{-\alpha_\phi\phi}$. Melt is a pure time shift in $Q$ (the softening leaves $Q$ unchanged), which is the source of the melt–temperature degeneracy (demo 02). The YT24 alternative, with melt entering the spectrum shape, is on [premelt_yamauchi_takei.md](premelt_yamauchi_takei.md).

## GSM status
Exact infinite chain (bounded band + Maxwell), for $c_\mu\phi<0.8$.

## Worked example
```python
mu = gsmq.MushJF10(phi=0.02, T=1573., P=3e9, d=3e-3)
mu.Qinv(2*np.pi*np.array([1.0]))
```
![Mush response functions (with olivine)](../figs/models/olivine_readouts.png)

Figure (demo 23), four response functions of `OlivineJF10` (blue; 1573 K, 3 GPa, 3 mm) and `MushJF10` with $\phi$ = 0.02 at the same conditions (orange). $G_U$ is each model's unrelaxed modulus, so the unrelaxed softening $1/(1-c_\mu\phi)$ cancels from the normalised curves and only the time shift $e^{-\alpha_\phi\phi}$ remains visible. (a) Creep compliance $J(t)G_U$ (dimensionless, log) after a unit stress step, against time $t$ (s, log). (b) Relaxation modulus $G(t)/G_U$ (linear) after a unit strain step. (c) Attenuation $Q^{-1}=M''/M'$ (log) against frequency $f$ (Hz, log). (d) Storage modulus $M'(f)/G_U$ (linear). Solid lines: the GSM solution (normal modes of $\mathbf K\mathbf v=\lambda\mathbf H\mathbf v$; creep through the Gibbs dual).

Demo 23 panel (b) and demo 02 show $Q^{-1}(f)$ for $\phi$ = 0, 0.01 and 0.03.

## Checks
| Test (existing) | Checks | Outcome |
|---|---|---|
| `test_mush_jf10.py` (4 tests) | $\phi=0$ equals olivine; softening alone leaves $Q$; weakening is a pure time shift; monotone in melt and admissible | pass |
