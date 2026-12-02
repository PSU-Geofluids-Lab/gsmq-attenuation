"""
Paper 2, Fig. 6 -- reservoirs: CO2 storage (uniform vs patchy mixing) and a geothermal fluid across its critical point.

Restructured 2026-09-25 so that it does not repeat Paper 1 Sec. 5 (water vs CO2 end members in fractured crust):
(a) CO2 in the Utsira Sand at Sleipner ([p2_reservoir], measured values; frame derived below): Q_K^-1 at 1 and 10 Hz against CO2 saturation. UNIFORM
    (fine-scale, Wood) mixing equilibrates pressure at the pore scale and has no wave-induced flow (Gassmann-Wood,
    no loss); PATCHY mixing -- Johnson (2001) branch-point model (gsmq.poro.johnson_patchy_modulus) between the Gassmann-Wood
    and Gassmann-Hill limits, its tau and zeta_J set from the low- and high-frequency asymptotes of the exact
    periodic water/CO2 layering (gsmq.poro.layered_wiff_modulus, patch period [p2_reservoir].patch_period);
    the calibrated Johnson form is checked against the exact layered solution (JSON: johnson_vs_exact).
(b) V_P for uniform (Gassmann-Wood) and patchy mixing at 10 Hz (the classic uniform/patchy velocity contrast).
(c) Water along a supercritical isobar ([p2_geothermal].P_MPa) from IAPWS-95 (Wagner & Pruss 2002, `iapws` package;
    viscosity IAPWS 2008): adiabatic fluid modulus rho c^2 (c = sound speed), isothermal modulus K_T = rho c^2 c_v/c_p
    and viscosity, normalised by the liquid values. Which applies depends on fluid-rock heat exchange at the scale of
    the flow (thermal diffusion length in water ~ 50 um at 10 Hz): adiabatic and isothermal bracket it.
(d) Q_K^-1 at 1 and 10 Hz of the drained-slab flow in the fractured crust of [bulk_example] (Paper 1's frame, with
    the permeability and spacing of [p2_geothermal]) as the pore water crosses the pseudo-critical temperature.
JSON keys "1Hz"/"10Hz" keep the uniform-mixing values used by existing macros (now for the sandstone aquifer).
Parameters: config/params.toml [p2_reservoir], [p2_geothermal], [bulk_example], [p2_co2]. ILLUSTRATIVE.
Output: build/p2_fig06_co2.{pdf,png,json}
"""
from __future__ import annotations
import json, pathlib, sys, tomllib, warnings
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "repro"))
import gsmq  # noqa: E402
from gsmq.observation import observables  # noqa: E402
from gsmq.poro import (PoroLayer, layered_wiff_modulus, johnson_patchy_modulus,  # noqa: E402
                       gassmann_wood, gassmann_hill, johnson_params_from_layering)
import figstyle as fs  # noqa: E402

warnings.filterwarnings("ignore")
fs.apply()
CF = tomllib.loads((ROOT / "config" / "params.toml").read_text())
R, GT, BX, C = CF["p2_reservoir"], CF["p2_geothermal"], CF["bulk_example"], CF["p2_co2"]
from gsmq.poro import frame_from_velocities  # noqa: E402
# Utsira Sand frame from the brine-saturated log velocities (Gassmann inversion; config comments give the sources)
R["K_dry"], R["G_dry"] = frame_from_velocities(R["V_P"], R["V_S"], R["rho"], R["K_s"], R["K_w"], R["phi"])


def uniform_K(w, sc):
    Kf = 1.0 / (sc / R["K_c"] + (1 - sc) / R["K_w"])           # Wood (Reuss) fluid, CO2 saturation sc
    eta = np.exp(sc * np.log(R["eta_c"]) + (1 - sc) * np.log(R["eta_w"]))
    return gsmq.MesoscopicFlowModel(R["K_dry"], R["K_s"], R["phi"], Kf, eta, R["kappa"], R["L"]).complex_modulus(w)


def layers(sw):
    Lw = PoroLayer.from_moduli(R["K_dry"], R["G_dry"], R["K_s"], R["K_w"], R["phi"], R["kappa"], R["eta_w"])
    Lc = PoroLayer.from_moduli(R["K_dry"], R["G_dry"], R["K_s"], R["K_c"], R["phi"], R["kappa"], R["eta_c"])
    return Lw, Lc


def johnson_params(sw):
    """tau, zeta_J of Johnson's form from the asymptotes of the exact periodic layering (same limits K_GW, K_GH)."""
    Lw, Lc = layers(sw)
    Kgw = gassmann_wood(R["K_dry"], R["K_s"], R["phi"], sw, R["K_w"], R["K_c"])
    Kgh = gassmann_hill(R["K_dry"], R["K_s"], R["phi"], sw, R["K_w"], R["K_c"], R["G_dry"])
    tau, zeta = johnson_params_from_layering(R["patch_period"], sw, Lw, Lc, Kgw, Kgh, w_lo=1e-7, w_hi=1e10)
    return Kgw, Kgh, tau, zeta


def patchy_K(w, sc):
    sw = 1 - sc
    if sc <= 0 or sw <= 0:
        return np.full(np.shape(w), gassmann_wood(R["K_dry"], R["K_s"], R["phi"], sw, R["K_w"], R["K_c"]) + 0j)
    Kgw, Kgh, tau, zeta = johnson_params(sw)
    return johnson_patchy_modulus(w, Kgw, Kgh, tau, zeta)


S = np.linspace(0, 1, R["S_n"])
out = {}
fig, axs = plt.subplots(2, 2, figsize=(fs.WIDTH_2COL * 0.82, 4.3))
ax = axs.ravel()
G0 = np.array([R["G_dry"] + 0j])
Kgw_all = np.array([gassmann_wood(R["K_dry"], R["K_s"], R["phi"], 1 - sc, R["K_w"], R["K_c"]) for sc in S])
vgw = np.array([float(observables(np.array([k + 0j]), G0, R["rho"])["V_P"][0]) for k in Kgw_all])
for k, fo in enumerate(C["f_obs"]):
    w = np.array([2 * np.pi * fo])
    qu, qp, vu, vp, qPu, qe = [], [], [], [], [], []
    for sc in S:
        Ku = uniform_K(w, sc); Kp = patchy_K(w, sc)
        ou = observables(Ku, G0, R["rho"]); op = observables(Kp, G0, R["rho"])
        qu.append(float((Ku.imag / Ku.real)[0])); qp.append(float((Kp.imag / Kp.real)[0]))
        vu.append(float(ou["V_P"][0])); vp.append(float(op["V_P"][0])); qPu.append(float(ou["Qinv_P"][0]))
        if 0 < sc < 1:
            Lw, Lc = layers(1 - sc)
            He = layered_wiff_modulus(w, R["patch_period"], 1 - sc, Lw, Lc)[0] - 4 / 3 * R["G_dry"]
            qe.append(float(He.imag / He.real))
        else:
            qe.append(0.0)
    qu, qp, vu, vp, qe = map(np.array, (qu, qp, vu, vp, qe))
    i10 = int(np.argmin(abs(S - R["S_quote"])))
    ax[0].plot(S, qp, color=fs.SERIES[k], ls=fs.STYLES[k], label=f"patchy, {fo:g} Hz")
    ax[0].plot(S, qe, color=fs.INK2, ls=(0, (1, 1.5)), lw=0.9, label="exact periodic patches" if k == len(C["f_obs"]) - 1 else None)
    if fo == max(C["f_obs"]):
        ax[1].plot(S, vgw / vgw[0], color=fs.SERIES[2], label="uniform (Gassmann–Wood)")
        ax[1].plot(S, vp / vp[0], color=fs.SERIES[1], ls="--", label=f"patchy, {fo:g} Hz")
    # "QK_max", "VP_drop", ... : uniform mixing with flow to drained boundaries 2L apart (legacy keys of the
    # earlier Fig. 6, kept so existing macros still resolve; not plotted)
    # exact periodic patches (final review 2026-11-27: the quoted numbers use the exact solution, not Johnson's form)
    vpe = []
    for sc in S:
        if 0 < sc < 1:
            Lw, Lc = layers(1 - sc)
            He = layered_wiff_modulus(w, R["patch_period"], 1 - sc, Lw, Lc)[0] - 4 / 3 * R["G_dry"]
            vpe.append(float(observables(np.array([He]), G0, R["rho"])["V_P"][0]))
        else:
            vpe.append(float(vgw[0] if sc <= 0 else vgw[-1]))
    vpe = np.array(vpe)
    out[f"{fo:g}Hz_exact"] = dict(QK_max=float(qe.max()), S_at_max=float(S[int(np.argmax(qe))]),
                                  VP_drop_S10=float(1 - vpe[i10] / vpe[0]), VP_drop_full=float(1 - vpe.min() / vpe[0]))
    out[f"{fo:g}Hz"] = dict(QK_max=float(qu.max()), S_at_QK_max=float(S[int(np.argmax(qu))]), QP_water=qPu[0],
                            QP_max=max(qPu), VP_drop=float(1 - vu.min() / vu[0]),
                            patchy_QK_max=float(qp.max()), patchy_S_at_max=float(S[int(np.argmax(qp))]),
                            VP_drop_uniform_S10=float(1 - vgw[i10] / vgw[0]), VP_drop_patchy_S10=float(1 - vp[i10] / vp[0]),
                            VP_drop_uniform_full=float(1 - vgw[-1] / vgw[0]), VP_drop_patchy_full=float(1 - vp.min() / vp[0]))
ax[0].axhline(0, color=fs.SERIES[2], lw=1.2)
TOP = 1.8 * max(out[f"{fo:g}Hz"]["patchy_QK_max"] for fo in C["f_obs"])   # headroom: legend above the peak
ax[0].text(0.5, -0.03 * TOP, "uniform (Gassmann–Wood): no loss", fontsize=8, color=fs.INK2, ha="center", va="top")
ax[0].set(xlabel=r"CO$_2$ saturation", ylabel=r"$Q_K^{-1}$", title="(a) CO$_2$, Utsira Sand: $Q_K^{-1}$", xlim=(0, 1),
          ylim=(-0.11 * TOP, TOP))
ax[0].legend(loc="upper right", fontsize=8, handlelength=2.4)
ax[1].set(xlabel=r"CO$_2$ saturation", ylabel=r"$V_P/V_P(\mathrm{water})$", title="(b) CO$_2$: $V_P$", xlim=(0, 1))
ax[1].legend(loc="upper right", fontsize=8)
# check: calibrated Johnson vs exact layering (P modulus minus 4G/3), 1e-2..1e4 Hz, at three saturations
fchk = np.logspace(-2, 4, 200); wchk = 2 * np.pi * fchk; err = 0.0
for sw in (0.2, 0.5, 0.8):
    Lw, Lc = layers(sw)
    Ke = layered_wiff_modulus(wchk, R["patch_period"], sw, Lw, Lc) - 4 / 3 * R["G_dry"]
    Kj = patchy_K(wchk, 1 - sw)
    qe, qj = Ke.imag / Ke.real, Kj.imag / Kj.real
    m = qe > 0.1 * qe.max()
    err = max(err, float(np.max(np.abs(qj[m] / qe[m] - 1))))
out["johnson_vs_exact"] = err
Mw = gsmq.MesoscopicFlowModel(R["K_dry"], R["K_s"], R["phi"], R["K_w"], R["eta_w"], R["kappa"], R["L"])
fr = np.logspace(-4, 5, 3000); out["fpeak_ref"] = float(fr[np.argmax(Mw.Qinv(2 * np.pi * fr))])
# (c)-(d) geothermal ------------------------------------------------------------------------------------
from iapws import IAPWS95  # noqa: E402
T = np.linspace(GT["T_range"][0], GT["T_range"][1], GT["n_T"])
Kf, eta, cp, KfT = [], [], [], []
for t in T:
    st = IAPWS95(P=GT["P_MPa"], T=float(t)); Kf.append(st.rho * st.w ** 2); eta.append(st.mu); cp.append(st.cp)
    KfT.append(st.rho * st.w ** 2 * st.cv / st.cp)     # isothermal modulus K_T = K_S c_v/c_p
Kf, eta, cp, KfT = map(np.array, (Kf, eta, cp, KfT))
# deeper isobar (adiabatic and isothermal)
Kf2, eta2, KfT2 = [], [], []
for t in T:
    st = IAPWS95(P=GT["P_deep_MPa"], T=float(t)); Kf2.append(st.rho * st.w ** 2); eta2.append(st.mu)
    KfT2.append(st.rho * st.w ** 2 * st.cv / st.cp)
Kf2, eta2, KfT2 = map(np.array, (Kf2, eta2, KfT2))
Tpc = float(T[int(np.argmax(cp))])
a = ax[2]
a.semilogy(T, Kf / Kf[0], color=fs.SERIES[0], label=r"fluid modulus $\rho c^2$")
a.semilogy(T, KfT / Kf[0], color=fs.SERIES[0], ls=":", label=r"isothermal modulus $K_T$")
a.semilogy(T, eta / eta[0], color=fs.SERIES[1], ls="--", label=r"viscosity $\eta_f$")
a.axvline(Tpc, color=fs.MUTED, lw=0.8, ls=":")
a.text(Tpc + 4, 1.0, "pseudo-critical", fontsize=8, color=fs.INK2, ha="left", va="center")   # above the curves
a.set(xlabel="temperature (K)", ylabel="relative to liquid at start", title=f"(c) water at {GT['P_MPa']:g} MPa",
      ylim=(1e-5, 2.0))
a.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)   # below the K_T minimum
a = ax[3]
geo = {}
for k, fo in enumerate(C["f_obs"]):
    w = np.array([2 * np.pi * fo]); q, vpv = [], []
    for kf, et in zip(Kf, eta):
        M = gsmq.MesoscopicFlowModel(BX["K_dry"], BX["K_s"], BX["phi"], kf, et, GT["kappa"], GT["L"])
        K = M.complex_modulus(w); o = observables(K, np.array([C["G_dry"] + 0j]), C["rho"])
        q.append(float((K.imag / K.real)[0])); vpv.append(float(o["V_P"][0]))
    q = np.array(q); vpv = np.array(vpv)
    a.semilogy(T, q, color=fs.SERIES[k], ls=fs.STYLES[k], label=f"{fo:g} Hz")
    geo[f"{fo:g}Hz"] = dict(QK_liquid=float(q[0]), QK_super=float(q[-1]), QK_max=float(q.max()),
                            T_at_max=float(T[int(np.argmax(q))]), drop=float(q[0] / q[-1]), VP_drop=float(1 - vpv[-1] / vpv[0]))
def qk_curve(Kseq, etaseq, fo):
    w = np.array([2 * np.pi * fo]); q = []
    for kf, et in zip(Kseq, etaseq):
        M = gsmq.MesoscopicFlowModel(BX["K_dry"], BX["K_s"], BX["phi"], kf, et, GT["kappa"], GT["L"])
        K = M.complex_modulus(w); q.append(float((K.imag / K.real)[0]))
    return np.array(q)


fhi = max(C["f_obs"])
qT = qk_curve(KfT, eta, fhi); q2 = qk_curve(Kf2, eta2, fhi); q2T = qk_curve(KfT2, eta2, fhi)
a.semilogy(T, qT, color=fs.SERIES[1], ls=":", lw=1.1, label=f"{fhi:g} Hz, isothermal")
a.semilogy(T, q2, color=fs.SERIES[2], ls="-.", lw=1.1, label=f"{fhi:g} Hz, {GT['P_deep_MPa']:g} MPa")
geo_extra = dict(iso=dict(drop=float(qT[0] / qT[-1]), QK_min=float(qT.min()), T_at_min=float(T[int(np.argmin(qT))]),
                          dip=float(qT[-1] / qT.min()), ratio_iso_ad_super=float(qT[-1] / geo[f"{fhi:g}Hz"]["QK_super"])),
                 deep=dict(P_MPa=GT["P_deep_MPa"], drop=float(q2[0] / q2[-1]), drop_iso=float(q2T[0] / q2T[-1]),
                           T_pc=float(T[int(np.argmax(np.gradient(-np.log(Kf2), T)))])),
                 cp_cv_max=float(np.max(Kf / KfT)))
a.axvline(Tpc, color=fs.MUTED, lw=0.8, ls=":")
a.set(xlabel="temperature (K)", ylabel=r"$Q_K^{-1}$", title="(d) geothermal: bulk attenuation", ylim=(4e-5, 3.0))
a.legend(loc="upper right", fontsize=8, ncol=2, columnspacing=1.0, handlelength=1.8)
out["geothermal"] = dict(T_pc=Tpc, Kf_ratio=float(Kf[0] / Kf[-1]), eta_ratio=float(eta[0] / eta[-1]),
                         Kf_liquid=float(Kf[0]), Kf_super=float(Kf[-1]), T_lo=float(T[0]), T_hi=float(T[-1]), **geo,
                         **geo_extra)
fig.tight_layout(h_pad=1.0, w_pad=1.2)
fig.savefig(ROOT / "build" / "p2_fig06_co2.pdf"); fig.savefig(ROOT / "build" / "p2_fig06_co2.png", dpi=200)
(ROOT / "build" / "p2_fig06_co2.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
