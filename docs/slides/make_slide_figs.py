"""Figures for docs/slides/gsmq_concepts.tex: small illustrative models built with gsmq (no field or laboratory
data, no results of the papers). Each figure is drawn at the size it fills on the slide, with Fira Sans text and
Computer Modern maths to match the deck.

    python docs/slides/make_slide_figs.py        # writes docs/slides/figs/*.pdf
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))   # repository root, as the demos do
import gsmq  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)

INK, MUTED, BLUE, ORANGE, LIGHT = "#1F2A37", "#5B6470", "#1F5FA8", "#C8602B", "#C9CED6"
plt.rcParams.update({
    "font.family": "Fira Sans", "mathtext.fontset": "cm", "font.size": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.6,
    "legend.frameon": False, "savefig.transparent": True,
    "pdf.fonttype": 3,    # Fira Sans ships as CFF OpenType; Type 42 would put CFF data under a TrueType font dict
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def sls_readouts():
    """Standard linear solid with k1 = k2 = 1 (C_u = 1, C_r = 1/2, tau = eta/2): Q^-1, M' and G, J."""
    m = gsmq.StandardLinearSolid(1.0, 1.0, 2.0)            # tau = eta / (k1 + k2) = 1
    tau = float(m.tau_n[0])
    wt = np.logspace(-2, 2, 400)
    w = wt / tau
    fig, ax = plt.subplots(1, 2, figsize=(4.6, 1.9), gridspec_kw=dict(wspace=0.45))
    ax[0].semilogx(wt, m.M_prime(w) / m.C_u, color=MUTED, label=r"$M'/C_u$")
    ax[0].semilogx(wt, 2 * m.Qinv(w), color=BLUE, label=r"$2\,Q^{-1}$")
    ax[0].axvline(np.sqrt(m.C_relax / m.C_u), color=LIGHT, lw=0.8, ls="--")
    ax[0].set_xlabel(r"$\omega\tau$")
    ax[0].set_ylim(0, 1.08)
    ax[0].legend(loc="upper left", handlelength=1.4)
    t = np.logspace(-2, 2, 400) * tau
    G = m.relaxation_function(t) / m.C_u
    J = m.creep_function(t) * m.C_u
    ax[1].semilogx(t / tau, G, color=BLUE, label=r"$G(t)/C_u$")
    ax[1].semilogx(t / tau, J, color=ORANGE, label=r"$J(t)\,C_u$")
    ax[1].set_xlabel(r"$t/\tau$")
    ax[1].set_ylim(0, 2.6)
    ax[1].legend(loc="upper left", handlelength=1.4)
    save(fig, "sls_readouts")


def spectrum_debye():
    """A four-mode GSM: strengths at their times, and Q^-1 as the sum of one Debye peak per mode."""
    tau = np.array([1e-2, 1e-1, 1.0, 1e1])
    Delta = np.array([0.06, 0.10, 0.12, 0.08])
    m = gsmq.GSMModel.from_spectrum(tau, Delta, C_u=1.0)
    w = np.logspace(-3, 3, 500)
    fig, ax = plt.subplots(2, 1, figsize=(3.2, 2.6), gridspec_kw=dict(height_ratios=[1, 1.5], hspace=0.65))
    ax[0].vlines(tau, 0, Delta, color=BLUE, lw=2.2)
    ax[0].plot(tau, Delta, "o", color=BLUE, ms=3.5)
    ax[0].set_xscale("log")
    ax[0].set_xlim(1e-3, 1e3)
    ax[0].set_ylim(0, 0.15)
    ax[0].set_xlabel(r"relaxation time $\tau_n$")
    ax[0].set_ylabel(r"$\Delta_n/C_u$")
    Mp = m.M_prime(w)
    for tn, dn in zip(tau, Delta):
        ax[1].semilogx(w, dn * w * tn / (1 + (w * tn) ** 2) / Mp, color=LIGHT, lw=1.1, ls="--")
    ax[1].semilogx(w, m.Qinv(w), color=BLUE)
    ax[1].set_xlim(1e-3, 1e3)
    ax[1].set_xlabel(r"angular frequency $\omega$")
    ax[1].set_ylabel(r"$Q^{-1}$")
    ax[1].set_ylim(0, None)
    save(fig, "spectrum_debye")


def gibbs_dual():
    """Generalized Burgers chain (three Kelvin elements and a dashpot): its relaxation times (strain control) and
    retardation times (stress control) interlace, and both describe one material."""
    m = gsmq.GSMModel.from_retardation(1.0, [0.5, 0.7, 0.9], [0.1, 1.0, 10.0], eta_ss=300.0)
    tau_rel = np.sort(np.asarray(m.tau_n, float))
    tau_ret = np.array([0.1, 1.0, 10.0])
    fig, ax = plt.subplots(2, 1, figsize=(3.3, 2.6), gridspec_kw=dict(height_ratios=[0.6, 1.6], hspace=0.6))
    ax[0].vlines(tau_rel, 0.55, 1.0, color=BLUE, lw=2)
    ax[0].vlines(tau_ret, 0.0, 0.45, color=ORANGE, lw=2)
    ax[0].text(2e3, 0.78, "relaxation", color=BLUE, fontsize=8, va="center")
    ax[0].text(2e3, 0.22, "retardation", color=ORANGE, fontsize=8, va="center")
    ax[0].set_xscale("log")
    ax[0].set_xlim(3e-2, 1e5)
    ax[0].set_ylim(0, 1)
    ax[0].set_yticks([])
    ax[0].spines["left"].set_visible(False)
    ax[0].set_xlabel(r"time scale")
    t = np.logspace(-1.5, 5, 400)
    from gsmq.readouts import creep_compliance, relaxation_modulus
    ax[1].loglog(t, relaxation_modulus(m, t) / m.C_u, color=BLUE, label=r"$G(t)/C_u$ (strain step)")
    ax[1].loglog(t, creep_compliance(m, t) * m.C_u, color=ORANGE, label=r"$J(t)\,C_u$ (stress step)")
    ax[1].set_xlim(3e-2, 1e5)
    ax[1].set_ylim(1e-3, 1e3)
    ax[1].set_xlabel(r"time $t$")
    ax[1].legend(loc="upper left", handlelength=1.4)
    save(fig, "gibbs_dual")


def secular():
    """Generalized Burgers chain: J(s) on the negative real axis, s = -lambda. Poles at lambda = 1/tau_k, one root
    (a relaxation rate) between consecutive poles and one below the slowest pole for a fluid."""
    J_U, tau_k, dJ_k, eta = 1.0, np.array([0.1, 1.0, 10.0]), np.array([0.5, 0.7, 0.9]), 300.0
    lam = np.logspace(-3.2, 1.8, 6000)
    s = -lam
    J = J_U + np.sum(dJ_k[:, None] / (1 + s[None, :] * tau_k[:, None]), axis=0) + 1.0 / (s * eta)
    J = np.where(np.abs(J) > 6, np.nan, J)
    m = gsmq.GSMModel.from_retardation(J_U, dJ_k, tau_k, eta_ss=eta)
    roots = np.sort(1.0 / np.asarray(m.tau_n, float))
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    ax.axhline(0, color=LIGHT, lw=0.8)
    for p in 1 / tau_k:
        ax.axvline(p, color=ORANGE, lw=0.9, ls="--")
    ax.semilogx(lam, J, color=INK, lw=1.3)
    ax.plot(roots, np.zeros_like(roots), "o", color=BLUE, ms=5, zorder=5)
    ax.set_ylim(-6, 6)
    ax.set_xlim(lam[0], lam[-1])
    ax.set_xlabel(r"rate $\lambda$  ($s=-\lambda$)")
    ax.set_ylabel(r"$J(-\lambda)$")
    save(fig, "secular")


def loop():
    """Steady stress-strain loop of the standard linear solid at the frequency of its attenuation peak."""
    m = gsmq.StandardLinearSolid(1.0, 1.0, 2.0)
    w = np.sqrt(m.C_relax / m.C_u) / float(m.tau_n[0])
    M = m.complex_modulus(np.array([w]))[0]
    th = np.linspace(0, 2 * np.pi, 400)
    eps = np.cos(th)
    sig = (M * np.exp(1j * th)).real
    fig, ax = plt.subplots(figsize=(1.9, 1.9))
    ax.fill(eps, sig, color=BLUE, alpha=0.12, lw=0)
    ax.plot(eps, sig, color=BLUE)
    ax.plot([-1, 1], [-M.real, M.real], color=LIGHT, lw=0.8, ls="--")
    ax.set_xlabel(r"strain $\varepsilon/\varepsilon_0$")
    ax.set_ylabel(r"stress $\sigma/(C_u\varepsilon_0)$")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.0, 1.0)
    ax.set_aspect("auto")
    save(fig, "loop")


def slab_modes():
    """Drained slab between fractures: mode times 4L^2/((2n-1)^2 pi^2 D) and strengths 8/((2n-1)^2 pi^2) of the
    total, and the resulting bulk attenuation (illustrative moduli, C_u = 1, total strength 0.3)."""
    n = np.arange(1, 9)
    tau = 1.0 / (2 * n - 1) ** 2                       # in units of tau_1
    frac = 8 / ((2 * n - 1) ** 2 * np.pi ** 2)
    nn = np.arange(1, 4001)
    m = gsmq.GSMModel.from_spectrum(1.0 / (2 * nn - 1) ** 2, 0.3 * 8 / ((2 * nn - 1) ** 2 * np.pi ** 2), C_u=1.0)
    w = np.logspace(-2, 3, 500)
    fig, ax = plt.subplots(1, 2, figsize=(4.6, 1.9), gridspec_kw=dict(wspace=0.5))
    ax[0].vlines(tau, 0, frac, color=BLUE, lw=2)
    ax[0].plot(tau, frac, "o", color=BLUE, ms=3)
    ax[0].set_xscale("log")
    ax[0].set_xlabel(r"$\tau_n/\tau_1$")
    ax[0].set_ylabel(r"$\Delta_n\,/\sum\Delta_n$")
    ax[0].set_ylim(0, 0.9)
    ax[1].loglog(w, m.Qinv(w), color=BLUE)
    ref = w[w > 30]
    ax[1].loglog(ref, 0.6 * m.Qinv(np.array([30.0]))[0] * (ref / 30) ** -0.5, color=MUTED, lw=0.9, ls="--")
    ax[1].text(150, 0.6 * m.Qinv(np.array([30.0]))[0] * (150 / 30) ** -0.5 * 1.9, r"$\omega^{-1/2}$",
               color=MUTED, fontsize=8)
    ax[1].set_xlabel(r"$\omega\tau_1$")
    ax[1].set_ylabel(r"$Q_K^{-1}$")
    save(fig, "slab_modes")


if __name__ == "__main__":
    sls_readouts()
    spectrum_debye()
    gibbs_dual()
    secular()
    loop()
    slab_modes()
