"""
Paper 2, geothermal application: the exact Q_P partition applied to published Q_P and Q_S models.

For each resolved node the partition Q_P^-1 = L_K Q_K^-1 + L_S Q_S^-1 (L_S = (4/3)(V_S/V_P)^2 with the real-part
moduli, L_K = 1 - L_S) gives the bulk-to-shear loss ratio from the observed Q_S/Q_P alone,
    r = Q_K^-1 / Q_S^-1 = (Q_S/Q_P - L_S) / L_K     (gsmq.observation.bulk_shear_ratio).
r > 1: bulk loss exceeds shear loss; r < 0 is impossible for intrinsic loss.

Data
  * New Zealand Wide 2.3 Q_P and Q_S and the 2.2 velocity model on the same grid (Eberhart-Phillips et al.,
    doi:10.5281/zenodo.5098356, CC-BY 4.0; fetched by repro/fetch_external_data.sh). Resolved: SF < 4 in both Q
    models (small spread = resolved; see config/geothermal_data.toml).
  * TVZ outline: the NSHM 2022 Taupo Rift domain (config/regions/nz_taupo_volcanic_2.coords). The first draft used
    a lat/lon box that took in ~185 resolved greywacke nodes outside the TVZ; it is kept only as a sensitivity case.
  * Southern California: Hauksson & Shearer (2006) regional Q_S/Q_P; Schlotterbeck & Abers (2001) lower crust
    beneath the Salton Trough. Hawaii: Butler (2025) at 10 Hz (text values and the digitized curves).
Statistics (gsmq.fielddata): nodes are smoothed, so all comparisons use node-COLUMN medians, with three nulls for the
producing fields (exchangeable column permutation; rigid translation of the five-field configuration inside the
TVZ; five random centres) and a rigid translation of the TVZ outline over the North Island for the TVZ contrast.
Writes build/p2_fig10_geothermal.{pdf,png,json} and build/numbers_p2_geothermal.tex.
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
import figstyle as fs  # noqa: E402

fs.apply()                                            # shared Paper-2 style (TrueType fonts: no Type 3)
# The figure is drawn narrower than the GJI double column and included at \textwidth, so that the 7-pt tick labels
# of the shared style print at >= 7 pt (referee layout: 39 pc; final layout: 42 pc).
FIG_W = 0.9 * fs.WIDTH_2COL
C_FIELD, C_REST, C_OTHER = fs.SERIES[7], fs.SERIES[0], fs.MUTED     # red: field nodes; blue: outside TVZ; grey: rest of TVZ

try:
    import tomllib
except ImportError:                                   # pragma: no cover
    import tomli as tomllib

CF = tomllib.loads((ROOT / "config" / "geothermal_data.toml").read_text())["p2_geothermal_data"]
DATA = ROOT / "data" / "external" / "nz_wide_2p3"
BUILD = ROOT / "build"

from gsmq.observation import bulk_shear_ratio as bulk_ratio, shear_weight_from_vpvs as L_S  # noqa: E402,F401
from gsmq.observation import qs_over_qp_from_ratio  # noqa: E402,F401
from gsmq.fielddata import (load_nzwide, flat_distance_km, column_permutation_test, column_key,  # noqa: E402
                            load_polygon, in_polygon, column_medians, columns_near, translation_test,
                            random_centre_test, region_translation_test)


def _fmt(x, nd=2):
    return f"{x:.{nd}f}"


def _p(x):
    return f"{x:.3f}" if x >= 1e-3 else r"<0.001"


def summarise(q, r):
    return dict(n=int(q.size), qs_qp_median=float(np.median(q)), qs_qp_p16=float(np.percentile(q, 16)),
                qs_qp_p84=float(np.percentile(q, 84)), r_median=float(np.median(r)), r_p16=float(np.percentile(r, 16)),
                r_p84=float(np.percentile(r, 84)), frac_gt1=float(np.mean(r > 1)), frac_neg=float(np.mean(r < 0)))


def field_analysis(P, ok, dep, region, rr, radius, n_spatial, seed, inside_fn):
    """Field-vs-rest-of-region statistics at one radius (node and column level, three nulls)."""
    base = ok & dep & region
    near = np.zeros(P["Q"].size, bool)
    for la, lo in CF["fields"].values():
        near |= flat_distance_km(P["lat"], P["lon"], la, lo) <= radius
    clat, clon, cmed, _ = column_medians(rr[base], P["lat"][base], P["lon"][base])
    centres = np.array(list(CF["fields"].values()), float)
    fcol = columns_near(clat, clon, centres, radius)
    perm = column_permutation_test(rr[base], column_key(P["lat"][base], P["lon"][base]), near[base], CF["n_perm"], seed)
    tr = translation_test(clat, clon, cmed, centres, radius, inside_fn, n_spatial, seed)
    rc = random_centre_test(clat, clon, cmed, centres, radius, n_spatial, seed)
    return dict(radius_km=radius, n_field_nodes=int((base & near).sum()), n_other_nodes=int((base & ~near).sum()),
                n_field_cols=int(fcol.sum()), n_other_cols=int((~fcol).sum()),
                r_field=float(np.median(rr[base & near])), r_other=float(np.median(rr[base & ~near])),
                frac_gt1_field=float(np.mean(rr[base & near] > 1)), frac_gt1_other=float(np.mean(rr[base & ~near] > 1)),
                col_median_field=perm["median_in"], p_col=perm["p"], p95_col=perm["null_p95"],
                p_trans=tr["p"], p95_trans=tr["null_p95"], n_trans=tr["n"], p_rand=rc["p"], p95_rand=rc["null_p95"])


def main():
    P, S, V = load_nzwide(DATA)                                       # same grid (asserted)
    ok = (P["SF"] < CF["sf_max"]) & (S["SF"] < CF["sf_max"])
    zlo, zhi = CF["depth_range_km"]
    dep = (P["z"] >= zlo) & (P["z"] <= zhi)
    node_depths = sorted(float(z) for z in np.unique(P["z"][dep & ok]))
    plat, plon = load_polygon(ROOT / CF["tvz_polygon"])
    tvz = in_polygon(P["lat"], P["lon"], plat, plon)
    la0, la1, lo0, lo1 = CF["tvz_box"]
    box = (P["lat"] >= la0) & (P["lat"] <= la1) & (P["lon"] >= lo0) & (P["lon"] <= lo1)
    nla0, nla1, nlo0, nlo1 = CF["north_island_box"]
    ni = (P["lat"] >= nla0) & (P["lat"] <= nla1) & (P["lon"] >= nlo0) & (P["lon"] <= nlo1)
    qsqp = S["Q"] / P["Q"]
    vpvs = V["VpVs"]
    rr = bulk_ratio(qsqp, vpvs)
    vp = CF["vpvs_ref"]; vlo, vhi = CF["vpvs_range"]
    out = dict(vpvs_ref=vp, vpvs_range=[vlo, vhi], node_depths_km=node_depths)

    # ---- region contrasts (polygon), plus the old box for the record
    sel_t, sel_r = ok & dep & tvz, ok & dep & ni & ~tvz
    out["tvz"] = summarise(qsqp[sel_t], rr[sel_t]); out["rest"] = summarise(qsqp[sel_r], rr[sel_r])
    out["tvz"].update(vpvs_median=float(np.median(vpvs[sel_t])), vpvs_p16=float(np.percentile(vpvs[sel_t], 16)),
                      vpvs_p84=float(np.percentile(vpvs[sel_t], 84)),
                      r_median_const=float(np.median(bulk_ratio(qsqp[sel_t], vp))))
    out["rest"]["r_median_const"] = float(np.median(bulk_ratio(qsqp[sel_r], vp)))
    out["box"] = summarise(qsqp[ok & dep & box], rr[ok & dep & box])
    out["box_not_tvz"] = summarise(qsqp[ok & dep & box & ~tvz], rr[ok & dep & box & ~tvz])
    # stricter resolution: SF < sf_strict (EP2021: at SF 3-4 patterns are reasonable, values weakly constrained)
    ok3 = (P["SF"] < CF["sf_strict"]) & (S["SF"] < CF["sf_strict"])
    out["sf_strict"] = dict(sf=CF["sf_strict"], tvz=summarise(qsqp[ok3 & dep & tvz], rr[ok3 & dep & tvz]),
                            rest=summarise(qsqp[ok3 & dep & ni & ~tvz], rr[ok3 & dep & ni & ~tvz]))
    niset = ok & dep & ni
    clat, clon, cmed, _ = column_medians(rr[niset], P["lat"][niset], P["lon"][niset])
    reg = region_translation_test(clat, clon, cmed, plat, plon, CF["n_region"], CF["perm_seed"])
    inside_c = in_polygon(clat, clon, plat, plon)
    perm_reg = column_permutation_test(rr[niset], column_key(P["lat"][niset], P["lon"][niset]), tvz[niset],
                                       CF["n_perm"], CF["perm_seed"])
    out["region_test"] = dict(n_cols_tvz=int(inside_c.sum()), n_cols_rest=int((~inside_c).sum()),
                              col_median_tvz=reg["median_in"], col_median_rest=reg["median_out"],
                              p_translate=reg["p"], p95_translate=reg["null_p95"], n_translate=reg["n"],
                              p_col=perm_reg["p"])

    # ---- producing fields vs the rest of the TVZ (baseline radius and sensitivities)
    inside_fn = lambda la, lo: in_polygon(la, lo, plat, plon)          # noqa: E731
    ft = field_analysis(P, ok, dep, tvz, rr, CF["field_radius_km"], CF["n_spatial"], CF["perm_seed"], inside_fn)
    out["field_test"] = ft
    out["field_radius_sens"] = [field_analysis(P, ok, dep, tvz, rr, rad, CF["n_spatial"], CF["perm_seed"], inside_fn)
                                for rad in CF["field_radius_sens_km"]]
    # distance from each field to its nearest resolved column (in the depth window) and shared columns
    base = ok & dep & tvz
    bl, bo, _, _ = column_medians(rr[base], P["lat"][base], P["lon"][base])
    fc = {}
    for name, (la, lo) in CF["fields"].items():
        d = flat_distance_km(bl, bo, la, lo)
        fc[name] = dict(nearest_km=float(d.min()), cols=[int(k) for k in np.flatnonzero(d <= CF["field_radius_km"])])
    for name in fc:
        fc[name]["shared_with"] = [o for o in fc if o != name and set(fc[name]["cols"]) & set(fc[o]["cols"])]
    out["field_columns"] = fc
    # per-depth medians: field columns vs other TVZ vs rest of the North Island
    near = np.zeros(P["Q"].size, bool)
    for la, lo in CF["fields"].values():
        near |= flat_distance_km(P["lat"], P["lon"], la, lo) <= CF["field_radius_km"]
    prof = []
    for z in sorted(set(node_depths) | {15.0}):
        at = ok & (P["z"] == z)
        prof.append(dict(z=z, field=float(np.median(rr[at & tvz & near])) if (at & tvz & near).any() else None,
                         tvz_other=float(np.median(rr[at & tvz & ~near])), rest=float(np.median(rr[at & ni & ~tvz]))))
    out["depth_profile"] = prof
    # Q_P frequency-convention sensitivity: if the TVZ Q_P kept the 2008 (10 Hz) convention, the frequency-independent
    # equivalent of Q_S/Q_P is Q_S/Q_P x factor (SRL 2015 eq. 4 -> x0.54; EP2008 -> x1.41; opposite directions)
    out["qp_convention"] = []
    for fac, src in zip(CF["qsqp_factors"], CF["qsqp_factor_src"]):
        r2 = bulk_ratio(fac * qsqp, vpvs)
        out["qp_convention"].append(dict(factor=fac, source=src, r_tvz=float(np.median(r2[sel_t])),
                                         frac_gt1_tvz=float(np.mean(r2[sel_t] > 1)),
                                         r_field=float(np.median(r2[ok & dep & tvz & near]))))
    # convention-free contrast: TVZ vs adjacent crust of the same regional study (same inversion history)
    a0, a1, b0, b1 = CF["adjacent_window"]
    adj = ok & dep & (P["lat"] >= a0) & (P["lat"] <= a1) & (P["lon"] >= b0) & (P["lon"] <= b1) & ~tvz
    tvz_in = ok & dep & tvz & (P["lat"] >= a0) & (P["lat"] <= a1) & (P["lon"] >= b0) & (P["lon"] <= b1)
    both = adj | tvz_in
    # column medians, then a label-shuffle test on the difference of group medians (TVZ minus adjacent)
    ct = column_medians(rr[tvz_in], P["lat"][tvz_in], P["lon"][tvz_in])[2]
    ca = column_medians(rr[adj], P["lat"][adj], P["lon"][adj])[2]
    pool = np.r_[ct, ca]; d0 = np.median(ct) - np.median(ca)
    rng = np.random.default_rng(CF["perm_seed"])
    null = np.empty(CF["n_perm"])
    for i in range(CF["n_perm"]):
        q = rng.permutation(pool); null[i] = np.median(q[:ct.size]) - np.median(q[ct.size:])
    out["adjacent"] = dict(tvz=summarise(qsqp[tvz_in], rr[tvz_in]), adj=summarise(qsqp[adj], rr[adj]),
                           p_col=float(np.mean(null >= d0)), n_cols_tvz=int(ct.size), n_cols_adj=int(ca.size),
                           col_tvz=float(np.median(ct)), col_adj=float(np.median(ca)))
    # ---- southern California and Hawaii on the same scale
    sc = CF["socal"]
    out["socal"] = {k: dict(qs_qp=v, r=float(bulk_ratio(v, vp)), r_vlo=float(bulk_ratio(v, vlo)),
                            r_vhi=float(bulk_ratio(v, vhi))) for k, v in sc.items()}
    PT = tomllib.loads((ROOT / "config" / "params.toml").read_text())
    txt, hw = PT["p2_partition"], PT["p2_hawaii"]
    dig_p = BUILD / "p2_hawaii_fit.json"
    dig = json.loads(dig_p.read_text())["digitized_10Hz"] if dig_p.exists() else None
    out["hawaii"] = {}
    for name, vpvs_h in (("MaunaLoa", hw["VpVs_ML"]), ("Kilauea", float(np.mean(hw["VpVs_KI"])))):
        rs = [txt[name]["Q_mu"] / txt[name]["Q_K"]] + ([dig[f"{name}_Q_mu"] / dig[f"{name}_Q_K"]] if dig else [])
        ls_h = float(L_S(vpvs_h))
        out["hawaii"][name] = dict(r_lo=min(rs), r_hi=max(rs), vpvs=vpvs_h,
                                   qs_qp_lo=float((1 - ls_h) * min(rs) + ls_h), qs_qp_hi=float((1 - ls_h) * max(rs) + ls_h))
    out["qs_qp_threshold_ref"] = float(L_S(vp))

    figure(P, S, ok, dep, tvz, near, ni, rr, qsqp, plat, plon, out)
    (BUILD / "p2_fig10_geothermal.json").write_text(json.dumps(out, indent=1))
    write_macros(out)
    return out


def figure(P, S, ok, dep, tvz, near, ni, rr, qsqp, plat, plon, out):
    """Four panels in the shared Paper-2 style (repro/figstyle.py). Presentation only: every plotted value is the
    one written to the JSON and the macros."""
    fig, ax = plt.subplots(2, 2, figsize=(FIG_W, 4.6), gridspec_kw=dict(width_ratios=[1.05, 1], height_ratios=[1.2, 1]))
    ax = ax.ravel()
    zlo, zhi = CF["depth_range_km"]
    ft = out["field_test"]
    lab_rest, lab_oth = "North Island outside the TVZ", "TVZ away from fields"
    lab_fld = f"within {CF['field_radius_km']:g} km of a field"
    # (a) map of column medians: diverging about 1 (bulk = shear loss), starting at 0 (no column median is negative)
    a = ax[0]
    win = ok & dep & (P["lat"] >= -40.2) & (P["lat"] <= -37.2) & (P["lon"] >= 174.8) & (P["lon"] <= 177.8)
    clat, clon, cmed, _ = column_medians(rr[win], P["lat"][win], P["lon"][win])
    vmax = 3.0
    sc_ = a.scatter(clon, clat, c=np.clip(cmed, 0, vmax), cmap="RdBu_r", norm=TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=vmax),
                    s=9, marker="s", edgecolor="none", zorder=2)
    a.plot(np.r_[plon, plon[0]], np.r_[plat, plat[0]], color=fs.INK, ls="--", lw=0.9, zorder=3)
    offs = dict(Wairakei=(-40, -10), Rotokawa=(2, -11), Ohaaki=(5, 3), Kawerau=(-40, 3), Mokai=(-30, 5))
    for name, (la, lo) in CF["fields"].items():
        a.plot(lo, la, "^", color=fs.INK, ms=4.5, zorder=4)
        a.annotate(name, (lo, la), xytext=offs.get(name, (4, 3)), textcoords="offset points", fontsize=8, zorder=5,
                   bbox=dict(boxstyle="round,pad=0.1", fc="w", ec="none", alpha=0.85))
    a.set(xlim=(174.8, 177.8), ylim=(-40.2, -37.2), xlabel="longitude (°E)", ylabel="latitude (°)",
          title="(a) central North Island", aspect=1.0 / np.cos(np.radians(38.7)))
    a.set_xticks([175, 176, 177]); a.set_yticks([-40, -39, -38])
    cb = fig.colorbar(sc_, ax=a, shrink=0.9, pad=0.03, extend="max", ticks=[0, 0.5, 1, 2, 3])
    cb.set_label(r"column median $Q_K^{-1}/Q_S^{-1}$", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    # (b) distributions: field nodes as a red step outline (no fill), so nothing is hidden where sets overlap
    a = ax[1]
    bins = np.arange(-0.4, 5.0 + 1e-9, 0.4)
    rest = ok & dep & ni & ~tvz; oth = ok & dep & tvz & ~near; fld = ok & dep & tvz & near
    a.hist(rr[oth], bins=bins, density=True, color=C_OTHER, alpha=0.45, lw=0, label=f"{lab_oth} (n = {ft['n_other_nodes']})")
    a.hist(rr[rest], bins=bins, density=True, histtype="step", lw=1.3, color=C_REST,
           label=f"outside the TVZ (n = {int(rest.sum())})")
    a.hist(rr[fld], bins=bins, density=True, histtype="step", lw=1.6, color=C_FIELD,
           label=f"{lab_fld}\n(n = {ft['n_field_nodes']}, {ft['n_field_cols']} columns)")
    a.axvline(1, color=fs.INK, ls=":", lw=1.0); a.axvline(0, color=fs.INK2, lw=0.8)
    a.set(xlabel=r"$Q_K^{-1}/Q_S^{-1}$ at resolved nodes, %g–%g km" % (zlo, zhi), ylabel="probability density",
          title=r"(b) bulk-to-shear loss, node $V_P/V_S$", xlim=(-0.5, 5.0), ylim=(0, 1.3))   # headroom: legend above the bars
    a.legend(loc="upper right", fontsize=8, handlelength=1.6)
    # (c) depth profile
    a = ax[2]
    prof = out["depth_profile"]
    zz = [p["z"] for p in prof]
    # direct labels above the profiles, in two rows so they do not overlap (colours as in b)
    for key, st, c, txt, xy, ha in (("rest", "o-", C_REST, "outside the TVZ", (0.6, -0.5), "left"),
                                    ("tvz_other", "s--", fs.INK2, "TVZ away from fields", (1.55, -2.6), "center"),
                                    ("field", "^-.", C_FIELD, lab_fld, (2.53, -0.5), "right")):
        a.plot([p[key] for p in prof], zz, st, color=c, ms=3.5)
        a.text(*xy, txt, ha=ha, va="bottom", fontsize=8, color=c, bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.3))
    a.axvline(1, color=fs.INK, ls=":", lw=1.0)
    a.set(xlabel=r"median $Q_K^{-1}/Q_S^{-1}$", ylabel="node depth (km)", ylim=(16, -4.4), yticks=[0, 5, 10, 15],
          title="(c) depth profile of the median ratio", xlim=(0.55, 2.55), xticks=[1.0, 1.5, 2.0, 2.5])
    # (d) the partition map with all observations
    a = ax[3]
    qq = np.linspace(0.3, 3.6, 200)
    vp = CF["vpvs_ref"]; vlo, vhi = CF["vpvs_range"]
    for v, ls_ in ((vlo, "--"), (vp, "-"), (vhi, "-.")):
        a.plot(qq, bulk_ratio(qq, v), color=fs.INK, ls=ls_, lw=0.9, label=rf"$V_P/V_S$ = {v:.2f}")
    a.axhline(1, color=fs.INK, ls=":", lw=0.9); a.axhline(0, color=fs.INK2, lw=0.8)
    for key, c, lab in (("tvz", C_FIELD, "TVZ"), ("rest", C_REST, "outside TVZ")):
        d = out[key]
        a.errorbar(d["qs_qp_median"], d["r_median"], xerr=[[d["qs_qp_median"] - d["qs_qp_p16"]], [d["qs_qp_p84"] - d["qs_qp_median"]]],
                   fmt="o", color=c, ms=4.5, capsize=2.5, lw=1.0, label=f"{lab}, median, 16–84%", zorder=5)
    q_f = float(np.median(qsqp[fld]))
    a.plot(q_f, float(np.median(rr[fld])), "*", color=C_FIELD, ms=9, mec=fs.INK, mew=0.5, zorder=6, label="TVZ field nodes, median")
    mk = dict(socal_median="s", socal_mean="D", salton_sw_lo="v", salton_sw_hi="^")
    nm = dict(socal_median="S. California median (HS06)", socal_mean="S. California mean (HS06)",
              salton_sw_lo="Salton Trough, low (SA01)", salton_sw_hi="Salton Trough, high (SA01)")
    for k, v in out["socal"].items():
        a.plot(v["qs_qp"], v["r"], mk[k], color=fs.INK, ms=4.5, mfc="none" if "salton" in k else fs.INK,   # black: CVD-safe against TVZ red
               label=nm[k], zorder=5)
    for name, c, lab in (("MaunaLoa", fs.SERIES[6], "Mauna Loa, 10 Hz (B25)"), ("Kilauea", fs.SERIES[3], "Kīlauea, 10 Hz (B25)")):
        h = out["hawaii"][name]
        a.plot([h["qs_qp_lo"], h["qs_qp_hi"]], [h["r_lo"], h["r_hi"]], "-", color=c, lw=2.5, zorder=4)
        a.plot([h["qs_qp_lo"], h["qs_qp_hi"]], [h["r_lo"], h["r_hi"]], "o", color=c, ms=3.5, mec=fs.INK, mew=0.4, zorder=5,
               label=lab)
    a.set(xlabel=r"observed $Q_S/Q_P$", ylabel=r"$Q_K^{-1}/Q_S^{-1}$ (exact partition)", xlim=(0.3, 3.6), ylim=(-1.2, 5.0),
          title=r"(d) what a $Q_S/Q_P$ ratio implies")
    # legend of (d) below the panels (opaque frame): it covers neither data nor the y = 1 and y = 0 lines
    fig.tight_layout(h_pad=0.6, w_pad=1.0, rect=(0, 0.14, 1, 1))
    h_, l_ = a.get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", bbox_to_anchor=(0.5, 0.0), fontsize=8, ncol=3, frameon=True, framealpha=1.0,
               facecolor="white", edgecolor=fs.GRID, handlelength=1.8, labelspacing=0.2, columnspacing=1.2, borderpad=0.3,
               title="symbols in (d)", title_fontsize=8, alignment="left")
    for ext in ("pdf", "png"):
        fig.savefig(BUILD / f"p2_fig10_geothermal.{ext}", dpi=200)
    plt.close(fig)


def write_macros(o):
    """LaTeX macros for Paper 2 (numbers policy: no typed numbers). Prefix \\pGt."""
    ft, t, r, sc, rg = o["field_test"], o["tvz"], o["rest"], o["socal"], o["region_test"]
    s5, s15 = o["field_radius_sens"]
    qc5, qc3 = o["qp_convention"]
    nd = o["node_depths_km"]
    M = dict(
        GtVpVs=_fmt(o["vpvs_ref"]), GtVpVsLo=_fmt(o["vpvs_range"][0]), GtVpVsHi=_fmt(o["vpvs_range"][1]),
        GtLS=_fmt(o["qs_qp_threshold_ref"]), GtSFmax=f"{CF['sf_max']:g}",
        GtNodeDepths=", ".join(f"{z:g}" for z in nd[:-1]) + f" and {nd[-1]:g}", GtZlo=f"{nd[0]:g}", GtZhi=f"{nd[-1]:g}",
        GtRadius=f"{CF['field_radius_km']:g}",
        GtNtvz=str(t["n"]), GtNrest=str(r["n"]),
        GtTvzQsQp=_fmt(t["qs_qp_median"]), GtTvzR=_fmt(t["r_median"]), GtRestQsQp=_fmt(r["qs_qp_median"]), GtRestR=_fmt(r["r_median"]),
        GtTvzFracGt=f"{100*t['frac_gt1']:.0f}", GtRestFracGt=f"{100*r['frac_gt1']:.0f}",
        GtTvzFracNeg=f"{100*t['frac_neg']:.0f}", GtRestFracNeg=f"{100*r['frac_neg']:.0f}",
        GtTvzVpVs=_fmt(t["vpvs_median"]), GtTvzVpVsLo=_fmt(t["vpvs_p16"]), GtTvzVpVsHi=_fmt(t["vpvs_p84"]),
        GtConstShift=f"{max(abs(t['r_median']-t['r_median_const']), abs(r['r_median']-r['r_median_const'])):.3f}",
        GtBoxNotTvzN=str(o["box_not_tvz"]["n"]), GtBoxNotTvzQsQp=_fmt(o["box_not_tvz"]["qs_qp_median"]),
        GtRegColsTvz=str(rg["n_cols_tvz"]), GtRegColsRest=str(rg["n_cols_rest"]),
        GtRegColTvz=_fmt(rg["col_median_tvz"]), GtRegColRest=_fmt(rg["col_median_rest"]),
        GtRegPtrans=_p(rg["p_translate"]), GtRegPninetyFive=_fmt(rg["p95_translate"]), GtRegNtrans=str(rg["n_translate"]),
        GtRegPcol=_p(rg["p_col"]),
        GtNfield=str(ft["n_field_nodes"]), GtNother=str(ft["n_other_nodes"]), GtNfieldCols=str(ft["n_field_cols"]),
        GtNotherCols=str(ft["n_other_cols"]), GtRfield=_fmt(ft["r_field"]), GtRother=_fmt(ft["r_other"]),
        GtFracField=f"{100*ft['frac_gt1_field']:.0f}", GtFracOther=f"{100*ft['frac_gt1_other']:.0f}",
        GtColRfield=_fmt(ft["col_median_field"]), GtPcol=_p(ft["p_col"]), GtPtrans=_p(ft["p_trans"]),
        GtPrand=_p(ft["p_rand"]), GtNtrans=str(ft["n_trans"]), GtNspatial=str(CF["n_spatial"]), GtNperm=str(CF["n_perm"]),
        GtRadLo=f"{s5['radius_km']:g}", GtRadHi=f"{s15['radius_km']:g}", GtRadLoCols=str(s5["n_field_cols"]),
        GtRadHiCols=str(s15["n_field_cols"]), GtRadLoPtrans=_p(s5["p_trans"]), GtRadHiPtrans=_p(s15["p_trans"]),
        GtRadHiPcol=_p(s15["p_col"]),
        GtQcFacA=_fmt(qc5["factor"]), GtQcFacB=_fmt(qc3["factor"]),
        GtQcTvzA=_fmt(qc5["r_tvz"], 1), GtQcTvzB=_fmt(qc3["r_tvz"], 1),
        GtQcFieldA=_fmt(qc5["r_field"], 1), GtQcFieldB=_fmt(qc3["r_field"], 1),
        GtQcFracA=f"{100*qc5['frac_gt1_tvz']:.0f}", GtQcFracB=f"{100*qc3['frac_gt1_tvz']:.0f}",
        GtAdjTvzR=_fmt(o["adjacent"]["tvz"]["r_median"]), GtAdjR=_fmt(o["adjacent"]["adj"]["r_median"]),
        GtAdjTvzQsQp=_fmt(o["adjacent"]["tvz"]["qs_qp_median"]), GtAdjQsQp=_fmt(o["adjacent"]["adj"]["qs_qp_median"]),
        GtAdjN=str(o["adjacent"]["adj"]["n"]), GtAdjFactor=_fmt(o["adjacent"]["tvz"]["qs_qp_median"] / o["adjacent"]["adj"]["qs_qp_median"], 1),
        GtAdjColTvz=_fmt(o["adjacent"]["col_tvz"]), GtAdjColAdj=_fmt(o["adjacent"]["col_adj"]), GtAdjColsTvz=str(o["adjacent"]["n_cols_tvz"]),
        GtAdjColsAdj=str(o["adjacent"]["n_cols_adj"]), GtAdjPcol=_p(o["adjacent"]["p_col"]),
        GtScMed=_fmt(sc["socal_median"]["qs_qp"], 1), GtScMean=_fmt(sc["socal_mean"]["qs_qp"], 1),
        GtScMedR=_fmt(sc["socal_median"]["r"], 1), GtScMeanR=_fmt(sc["socal_mean"]["r"], 1),
        GtSaltLo=_fmt(sc["salton_sw_lo"]["qs_qp"], 1), GtSaltHi=_fmt(sc["salton_sw_hi"]["qs_qp"], 1),
        GtSaltLoR=_fmt(sc["salton_sw_lo"]["r"], 1), GtSaltHiR=_fmt(sc["salton_sw_hi"]["r"], 1),
        GtMLrLo=_fmt(o["hawaii"]["MaunaLoa"]["r_lo"], 1), GtMLrHi=_fmt(o["hawaii"]["MaunaLoa"]["r_hi"], 1),
        GtKIrLo=_fmt(o["hawaii"]["Kilauea"]["r_lo"], 2), GtKIrHi=_fmt(o["hawaii"]["Kilauea"]["r_hi"], 2),
    )
    ss = o["sf_strict"]
    M.update(GtSFstrict=f"{ss['sf']:g}", GtSFstrictTvzR=_fmt(ss["tvz"]["r_median"]), GtSFstrictRestR=_fmt(ss["rest"]["r_median"]),
             GtSFstrictNtvz=str(ss["tvz"]["n"]))
    fc = o["field_columns"]
    d = [v["nearest_km"] for v in fc.values()]
    M.update(GtFieldDistLo=_fmt(min(d), 1), GtFieldDistHi=_fmt(max(d), 1),
             GtKawerauDist=_fmt(fc["Kawerau"]["nearest_km"], 1), GtKawerauCols=str(len(fc["Kawerau"]["cols"])))
    prof = {p["z"]: p for p in o["depth_profile"]}
    fz = [prof[z]["field"] for z in o["node_depths_km"]]
    oz = [prof[z]["tvz_other"] for z in o["node_depths_km"]]
    M.update(GtProfFieldLo=_fmt(min(fz), 1), GtProfFieldHi=_fmt(max(fz), 1),
             GtProfOtherLo=_fmt(min(oz), 1), GtProfOtherHi=_fmt(max(oz), 1))
    L = CF["lit"]
    rng_ = lambda a: f"{a[0]:g}--{a[1]:g}"                                  # noqa: E731
    M.update(GtLitCoso=rng_(L["coso_depth_km"]), GtLitYoshRatio=rng_(L["yoshimoto_ratio"]),
             GtLitYoshBand=rng_(L["yoshimoto_band_Hz"]), GtLitInfill=rng_(L["infill_km"]), GtLitPlume=rng_(L["plume_bdt_km"]),
             GtLitMush=rng_(L["mush_km"]), GtLitVpVsTwo=f"{L['vpvs_2km']:g}", GtLitVpVsDepth=f"{L['vpvs_2km_depth']:g}", GtLitBoil=f"{L['boiling_top_km']:g}",
             GtLitQpRef=f"{L['qp_ref_Hz']:g}", GtLitEpBand=rng_(L["ep21_band_Hz"]), GtLitEpEquiv=f"{L['ep08_equiv_Hz']:g}")
    pk = CF["ponko"]
    M.update(GtPonkoPlo=f"{pk['p_depth_km'][0]:g}", GtPonkoPhi=f"{pk['p_depth_km'][1]:g}",
             GtPonkoSlo=f"{pk['s_avg_depth_km'][0]:g}", GtPonkoShi=f"{pk['s_avg_depth_km'][1]:g}")
    lines = ["% generated by repro/paper2/geothermal_partition.py -- do not edit"]
    lines += [rf"\newcommand{{\p{k}}}{{{v}}}" for k, v in M.items()]
    (BUILD / "numbers_p2_geothermal.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    o = main()
    print(json.dumps({k: o[k] for k in ("node_depths_km", "tvz", "rest", "box_not_tvz", "region_test", "field_test",
                                        "field_radius_sens", "field_columns", "depth_profile", "qp_convention", "adjacent")},
                     indent=1, default=float))
