"""
Demo 03 -- The VBR calculator's anelastic methods as GSMs.

Run (from the repository root):  python demos/03_vbr_bridge.py
Shows: Andrade and extended Burgers reproduced by the GSM Gibbs (compliance) dual; Lau & Faul complex
viscosity; Rudge (2025) tau_H; and the master-curve methods (pre-melting, McCarthy master curve), whose
narrow-kernel formulas are NOT exact Kramers-Kronig pairs: the exact-kernel reading and the closest
admissible (calibrated) GSM. (The VBRc forms here are a Python transcription, not VBRc itself.)
"""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gsmq
FIGS = ROOT / "demos" / "figs"; FIGS.mkdir(parents=True, exist_ok=True)
W = lambda f: 2 * np.pi * np.asarray(f, float)  # noqa: E731

from scipy.special import gamma
from gsmq import vbr_bridge as vb

f = np.logspace(-3, 1, 80); w = W(f)
Ju, n, eta = 1 / 66e9, 0.27, 1e20
beta = 0.02 * Ju * (2 * np.pi) ** n / (gamma(1 + n) * np.sin(n * np.pi / 2))
Qc = vb.Qinv_from_Jstar(vb.andrade_Jstar(w, Ju, beta, n, eta))
tau, dJ = vb.andrade_retardation(beta, n)
Qp = vb.Qinv_from_Jstar(vb.compliance_prony_Jstar(w, Ju, dJ, tau, eta=eta))
band = (f > 1e-2) & (f < 1e0)
print(f"Andrade: Gibbs-Prony GSM vs closed form, median {np.median(np.abs(Qp[band]/Qc[band]-1))*100:.3f}% (seismic band)")
m = vb.lau_faul_model(w)
print(f"Lau-Faul: |eta*| {np.abs(m['eta_star']).max():.1e} -> {np.abs(m['eta_star']).min():.1e} Pa s; Q^-1>0: {np.all(m['Qinv']>0)}")
print(f"Rudge tau_H/tau_M (hexagon): {vb.rudge_tauH(1.315, 0.3672092, 0.33):.3f} (paper 0.166)")

Gu, tm = 60e9, 1e9
p = np.logspace(-14, -3, 23); wp = 1 / (p * tm)
print("\nMaster-curve methods, seismic-tidal band p = 1/(w tau_M) <= 1e-3:")
for Tn in (0.85, 0.98):
    ap = vb.Qinv_from_Jstar(vb.premelt_Jstar(wp, Gu, tm, Tn))
    ex = vb.premelt_gsm(Gu, tm, Tn, mode="exact").Qinv(wp); ca = vb.premelt_gsm(Gu, tm, Tn).Qinv(wp)
    print(f"  pre-melting T/Ts={Tn}: exact-kernel reading {100*np.median(np.abs(ex/ap-1)):.0f}% off (amplitude "
          f"convention); closest admissible GSM within {100*np.max(np.abs(ca/ap-1)):.1f}% (the KK violation)")
ap = vb.Qinv_from_Jstar(vb.mxw_Jstar(wp, Gu, tm)); ca = vb.mxw_gsm(Gu, tm).Qinv(wp)
print(f"  master curve: closest admissible GSM within {100*np.max(np.abs(ca/ap-1)):.1f}%")
