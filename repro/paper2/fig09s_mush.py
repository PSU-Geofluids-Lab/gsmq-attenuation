"""
Paper 2, SI figure -- crustal mush beneath Yellowstone: what V_S, V_P/V_S and radial anisotropy say about melt.

Merges the former app_texture_constraint.py (panels a-b) and app_yellowstone.py (panel c; both removed 2026-09-25) and adds the positive case
(panel d). Ported from the prototypes onto gsmq: equilibrium textures use gsmq.texture (contiguity closure calibrated
to Lambda = 4), isotropic cracks gsmq.cracks.dem_dry (cut at self-consistent percolation for panel b), aligned cracks
gsmq.fabric.aligned_crack_dry_vti (Z_N, Z_T of Kachanov 1992 / Sayers & Kachanov 1995), fine layering
gsmq.fabric.backus_vti (Backus 1962).
(a) Relaxed V_S/V_S0 against melt fraction for five textures: one V_S, many melt fractions.
(b) (V_S, V_P/V_S) together (relaxed, Gassmann with melt).
(c) Aligned cracks (share zeta of the population aligned): radial anisotropy xi = 2(V_SH - V_SV)/(V_SH + V_SV)
    over (phi, alpha), masked where the dilute aligned-crack operator is invalid; the 20 per cent contour.
(d) POSITIVE CASE: Backus average of melt-rich sills (shear modulus G_sill) in a crystal matrix (melt fraction
    [p2_mush].phi_matrix): xi and the isotropic (Voigt) V_S reduction over sill volume fraction and G_sill/G_s; the
    region meeting ~20 per cent anisotropy AND a > 20 (> 30) per cent reduction. G_sill is mapped to a sill melt fraction
    with the calibrated contiguity closures where they reach it.
OBSERVABLES (verified by the literature agent 2026-09-25): Maguire et al. (2022, Science 378:1001): V_S < 2.3 km/s at
3-8 km, > 30% reduction, 16-20% melt; Wu et al. (2023, EPSL 616:118244): > 20% isotropic reduction in a 4-7 km layer,
~20% radial anisotropy with V_SH > V_SV, up to 28% melt. Other estimates: 5-15% (Farrell et al. 2014), 32% (Chu et al.
2010). Crustal (rhyolitic) parameters are the prototype's (ILLUSTRATIVE); densities are held fixed in the velocity
ratios. Caveat: the calibrated closure is anchored at small melt fractions; 10-40% melt is an extrapolation, and the
sqrt-law vertical drop near 16% melt is a closure artefact (its disaggregation), not physics.
Parameters: config/params.toml [p2_mush]. Output: build/p2_fig09s_mush.{pdf,png,json}
"""
from __future__ import annotations
import json, pathlib, sys, tomllib, warnings
import numpy as np
from scipy.optimize import brentq
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
from gsmq import texture                                   # noqa: E402
from gsmq.cracks import dem_dry, dilute_dry, crack_density_from_porosity  # noqa: E402
from gsmq.fabric import aligned_crack_dry_vti, backus_vti  # noqa: E402
from gsmq.poro import gassmann                             # noqa: E402
import figstyle as fs                                      # noqa: E402

warnings.filterwarnings("ignore")
fs.apply()
MU = tomllib.loads((ROOT / "config" / "params.toml").read_text())["p2_mush"]
K_s, G_s, rho_s = 60e9, 36e9, 2750.0           # melt-free crystal aggregate (plag + px), prototype values
K_f, rho_f = 17e9, 2500.0                      # silicate melt (prototype values)
VS0 = np.sqrt(G_s / rho_s)
RED = MU["obs_reduction"]; RA_OBS = 100 * MU["obs_RA"]; RA_TOL = 100 * MU["RA_tol"]
RATIOS = [1 - r for r in RED]                  # V_S/V_S0 at the observed reductions
ZETA = 0.9                                     # aligned share of the crack population (prototype value)
EPS_VALID = 0.5                                # dilute aligned-crack operator valid below this aligned crack density
matplotlib.rcParams["hatch.color"] = fs.INK2; matplotlib.rcParams["hatch.linewidth"] = 0.4
INVALID = "#c8c7c3"                            # colour of the invalid region in panel (c) (hatched)
LAWS = {"equilibrium (WHM12)": "equilibrium", "square-root law": "sqrt", "power law": "power"}
CRACKS = {r"cracks $\alpha$ = 0.05": 0.05, r"cracks $\alpha$ = 0.02": 0.02}


crack_density = crack_density_from_porosity      # eps = 3 phi/(4 pi alpha), gsmq.cracks


def moduli(name, p):
    if name in LAWS:
        return (float(x) for x in texture.skeleton_moduli(K_s, G_s, p, law=LAWS[name]))
    eps = crack_density(p, CRACKS[name])
    if eps >= 9.0 / 16.0:                      # SC percolation: the crack network has lost rigidity
        return 0.0, 0.0
    K, G = dem_dry(K_s, G_s, eps)
    return float(K[-1]), float(G[-1])


def curve(name, phi):
    vs, r = [], []
    for p in phi:
        Kd, Gd = moduli(name, p)
        if Gd <= 0.0:
            vs.append(np.nan); r.append(np.nan); continue
        K = float(gassmann(Kd, K_s, K_f, p)); rho = (1 - p) * rho_s + p * rho_f
        vs.append(np.sqrt(Gd / rho) / VS0); r.append(np.sqrt((K + 4 / 3 * Gd) / Gd))
    return np.array(vs), np.array(r)


def vti_shear(phi, alpha):
    """Horizontal-propagation V_SV (C44) and V_SH (C66) of an aligned-crack VTI medium [m/s]."""
    Kb, Gb = dilute_dry(K_s, G_s, crack_density((1 - ZETA) * phi, alpha))
    C = aligned_crack_dry_vti(float(Kb), float(Gb), ZETA * crack_density(phi, alpha))
    return np.sqrt(C[3, 3] / rho_s), np.sqrt(C[5, 5] / rho_s)


def sill_stack(fs_, g):
    """Backus stack: sills of shear modulus g G_s in a crystal matrix. V_SV = sqrt(C44/rho) and V_SH = sqrt(C66/rho),
    hence xi and the Voigt V_S, depend on the layer SHEAR moduli only (C44 = <1/G>^-1, C66 = <G>), so the sill bulk
    modulus (set to K_s here) does not enter panel (d)."""
    Km, Gm = K_s, G_s
    if MU["phi_matrix"] > 0:
        Kd, Gm = (float(x) for x in texture.skeleton_moduli(K_s, G_s, MU["phi_matrix"]))
        Km = float(gassmann(Kd, K_s, K_f, MU["phi_matrix"]))
    C = backus_vti(np.array([Km, K_s]), np.array([Gm, g * G_s]), np.array([1 - fs_, fs_])).real
    vsv, vsh = np.sqrt(C[3, 3] / rho_s), np.sqrt(C[5, 5] / rho_s)
    return 200 * (vsh - vsv) / (vsh + vsv), 100 * (1 - np.sqrt((2 * vsv ** 2 + vsh ** 2) / 3) / VS0)


def phi_for_G(g, law):
    """Sill melt fraction at which a calibrated closure gives G_sk/G_s = g (None if never reached)."""
    h = lambda p: float(texture.skeleton_moduli(K_s, G_s, p, law=law)[1]) / G_s - g  # noqa: E731
    ps = np.linspace(1e-3, 0.6, 600); v = np.array([h(p) for p in ps])
    i = np.where((v[:-1] > 0) & (v[1:] <= 0))[0]
    if not i.size or v[i[0] + 1] <= -g + 1e-12:                 # a jump to G = 0 (disaggregation) is not a crossing
        return None
    return float(brentq(h, ps[i[0]], ps[i[0] + 1]))


def main():
    out = {"obs": dict(reduction=RED, RA=RA_OBS), "implied_phi": {}, "VpVs_at_target": {}}
    fig, axs = plt.subplots(2, 2, figsize=(fs.SI_LINEWIDTH - 0.2, 5.0)); ax = axs.ravel()   # SI line width less the savefig pad
    phi = np.linspace(1e-3, 0.40, 400)
    names = list(LAWS) + list(CRACKS)
    for k, name in enumerate(names):
        vs, r = curve(name, phi)
        ls = "--" if name in CRACKS else "-"
        ax[0].plot(phi * 100, vs, color=fs.SERIES[k], ls=fs.STYLES[k], label=name)
        ax[1].plot(vs, r, color=fs.SERIES[k], ls=fs.STYLES[k], label=name)
        ok = np.isfinite(vs); out["implied_phi"][name] = {}; out["VpVs_at_target"][name] = {}
        for tgt in RATIOS:
            if vs[ok].min() <= tgt <= vs[ok].max():
                i = np.where(ok & (vs <= tgt))[0][0]
                out["implied_phi"][name][f"{tgt:.2f}"] = float(phi[i]); out["VpVs_at_target"][name][f"{tgt:.2f}"] = float(r[i])
            else:
                out["implied_phi"][name][f"{tgt:.2f}"] = None; out["VpVs_at_target"][name][f"{tgt:.2f}"] = None
    a = ax[0]
    a.axhspan(min(RATIOS), max(RATIOS), color=fs.BAND, lw=0, zorder=0)
    # band-edge sources above the curves (beside the band, the 8-pt labels crossed the power-law curve)
    a.text(39, 1.18, "band: > 20% drop (Wu et al. 2023)\nto > 30% (Maguire et al. 2022)",
           fontsize=8, color=fs.INK2, ha="right", va="top")
    a.set(xlabel="melt fraction (%)", ylabel=r"$V_S/V_{S0}$ (relaxed)", ylim=(0, 1.2), xlim=(0, 40),
          yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
          title="(a) velocity alone: texture and melt trade off")
    a.legend(fontsize=8, loc="lower left", handlelength=1.5, labelspacing=0.3, borderaxespad=0.2)
    a = ax[1]
    a.axvspan(min(RATIOS), max(RATIOS), color=fs.BAND, lw=0, zorder=0)
    a.set(xlabel=r"$V_S/V_{S0}$", ylabel=r"$V_P/V_S$", xlim=(0.2, 1.02), ylim=(1.6, 4.0),
          title=r"(b) $V_S$ and $V_P/V_S$ together")
    # (c) aligned cracks ----------------------------------------------------------------------------------
    PH = np.linspace(0.01, 0.34, 90); AL = np.logspace(-3, -1, 90)
    RA = np.full((AL.size, PH.size), np.nan); RD = np.full_like(RA, np.nan)
    for i, al in enumerate(AL):
        for j, p in enumerate(PH):
            if ZETA * crack_density(p, al) < EPS_VALID:
                vsv, vsh = vti_shear(p, al)
                RA[i, j] = 200 * (vsh - vsv) / (vsh + vsv)
                RD[i, j] = 100 * (1 - np.sqrt((2 * vsv ** 2 + vsh ** 2) / 3) / VS0)
    near = np.abs(RA - RA_OBS) < RA_TOL
    out["cracks"] = dict(zeta=ZETA, max_iso_reduction_on_20pct_locus=float(np.nanmax(np.where(near, RD, np.nan))) if near.any() else None)
    a = ax[2]
    cmap_c = plt.get_cmap("Blues").copy(); cmap_c.set_bad(INVALID)      # invalid (masked) cells: grey, hatched
    pcm = a.pcolormesh(PH * 100, AL, np.ma.masked_invalid(np.clip(RA, 0, 60)), shading="auto", cmap=cmap_c, vmin=0, vmax=60)
    a.contourf(PH * 100, AL, np.isnan(RA).astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
    cb = fig.colorbar(pcm, ax=a, pad=0.02, extend="max"); cb.set_label(r"radial anisotropy $\xi$ (%)", fontsize=8)
    a.contour(PH * 100, AL, RA, levels=[RA_OBS], colors=fs.INK, linewidths=1.3)
    a.contour(PH * 100, AL, RD, levels=[100 * RED[0]], colors=fs.SERIES[1], linewidths=1.1, linestyles="--")
    a.set(yscale="log", xlabel="melt fraction (%)", ylabel=r"crack aspect ratio $\alpha$",
          title=rf"(c) aligned cracks ($\zeta$ = {ZETA:g})")
    a.text(0.97, 0.05, rf"solid: $\xi$ = {RA_OBS:g}%" + "\n" + rf"dashed: $V_S$ reduction {100 * RED[0]:g}%", transform=a.transAxes,
           fontsize=8, ha="right", va="bottom", color=fs.INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5))
    # (d) Backus sills -----------------------------------------------------------------------------------
    FS = np.linspace(0.02, 0.98, 97); GG = np.logspace(-2, 0, 101)
    XI = np.zeros((GG.size, FS.size)); RR = np.zeros_like(XI)
    for i, g in enumerate(GG):
        for j, f_ in enumerate(FS):
            XI[i, j], RR[i, j] = sill_stack(f_, g)
    a = ax[3]
    both = (np.abs(XI - RA_OBS) <= RA_TOL) & (RR >= 100 * RED[0])
    both30 = (np.abs(XI - RA_OBS) <= RA_TOL) & (RR >= 100 * RED[1])
    pcm = a.pcolormesh(FS * 100, GG, np.clip(XI, 0, 60), shading="auto", cmap="Blues", vmin=0, vmax=60)
    fig.colorbar(pcm, ax=a, pad=0.02, extend="max").set_label(r"radial anisotropy $\xi$ (%)", fontsize=8)
    a.contourf(FS * 100, GG, both.astype(float), levels=[0.5, 1.5], colors=[fs.SERIES[3]], alpha=0.8)
    a.contour(FS * 100, GG, XI, levels=[RA_OBS], colors=fs.INK, linewidths=1.3)
    cs = a.contour(FS * 100, GG, RR, levels=[100 * r for r in RED], colors=fs.SERIES[1], linewidths=1.0, linestyles=["--", ":"])
    a.clabel(cs, fmt={100 * r: f"{100 * r:g}%" for r in RED}, fontsize=8)
    # labels placed where no contour or contour label crosses them (sqrt: left end; equilibrium: right end)
    for law, lab, xt, ha in (("equilibrium", "equilibrium", 95, "right"), ("sqrt", "square-root", 4, "left")):
        gmin = min(float(texture.skeleton_moduli(K_s, G_s, p, law=law)[1]) / G_s
                   for p in np.linspace(1e-3, 0.6, 600) if float(texture.skeleton_moduli(K_s, G_s, p, law=law)[1]) > 0)
        a.axhline(gmin, color=fs.MUTED, lw=0.7, ls="-.")
        a.text(xt, gmin * 1.05, f"softest {lab} closure", fontsize=8, color=fs.INK2, va="bottom",
               ha=ha, bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.4))
    a.text(50, 0.012, r"$\xi$ = 20% with > 20% $V_S$ drop", fontsize=8, color=fs.INK, ha="center", va="bottom",   # key, clear of the contours
           bbox=dict(fc=fs.SERIES[3], ec="none", alpha=0.8, pad=0.5))
    a.set(yscale="log", xlabel="sill volume fraction (%)", ylabel=r"sill shear modulus $G_{\mathrm{sill}}/G_s$",
          title="(d) Backus sills: positive case")
    # positive-case numbers
    xi_max = XI.max(axis=1)                                      # best xi over sill fraction, per G ratio
    g_max = float(GG[np.where(xi_max >= RA_OBS)[0].max()])       # stiffest sill that can give 20% anisotropy
    sel = np.where(both); sel30 = np.where(both30)
    out["sills"] = dict(G_ratio_max_for_RA=g_max,
                        f_range_both20=[float(FS[sel[1]].min()), float(FS[sel[1]].max())] if both.any() else None,
                        G_range_both20=[float(GG[sel[0]].min()), float(GG[sel[0]].max())] if both.any() else None,
                        f_range_both30=[float(FS[sel30[1]].min()), float(FS[sel30[1]].max())] if both30.any() else None,
                        G_range_both30=[float(GG[sel30[0]].min()), float(GG[sel30[0]].max())] if both30.any() else None,
                        phi_sill_for_Gmax={law: phi_for_G(g_max, law) for law in ("equilibrium", "sqrt", "power")},
                        disaggregation_equilibrium=float(texture._whm12_disaggregation()))
    # least bulk melt fraction f * phi_sill in the region meeting both observables (equilibrium closure; sills softer
    # than the closure's last value are assigned the disaggregation melt fraction, a LOWER bound)
    dis = float(texture._whm12_disaggregation())
    phig = np.array([phi_for_G(g, "equilibrium") or dis for g in GG])
    for tag, m in (("20", both), ("30", both30)):
        bm = np.where(m, FS[None, :] * phig[:, None], np.nan)
        out["sills"][f"bulk_melt_min{tag}"] = float(np.nanmin(bm)) if m.any() else None
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    B = ROOT / "build"
    fig.savefig(B / "p2_fig09s_mush.pdf"); fig.savefig(B / "p2_fig09s_mush.png", dpi=200)
    (B / "p2_fig09s_mush.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
