"""Shared plotting helpers for the model-library demos (15-24). Not a demo itself (leading underscore).

Style: one categorical palette in fixed order, thin lines for the GSM route, open markers for the
published closed form, recessive grid. Every figure is saved twice: demos/figs/<demo>.png (regenerated)
and docs/figs/models/<page>.png (used by docs/models/*.md)."""
import os
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from gsmq.models import creep_function, relaxation_function  # noqa: E402  (work for ANY GSMModel)

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEMO_FIGS = ROOT / "demos" / "figs"
DOC_FIGS = ROOT / "docs" / "figs" / "models"
DEMO_FIGS.mkdir(parents=True, exist_ok=True)
DOC_FIGS.mkdir(parents=True, exist_ok=True)

PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7"]
INK, INK2 = "#0b0b0b", "#52514e"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6, "lines.linewidth": 1.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 150,
})


def save(fig, demo_name, doc_name=None):
    """Save to demos/figs/<demo_name>.png and (optionally) docs/figs/models/<doc_name>.png. GSMQ_DEMO_DOC_FIGS=0 skips
    the docs copy (the tests set it, so running them leaves the tracked documentation figures untouched)."""
    fig.savefig(DEMO_FIGS / f"{demo_name}.png", bbox_inches="tight")
    if doc_name and os.environ.get("GSMQ_DEMO_DOC_FIGS", "1") != "0":
        fig.savefig(DOC_FIGS / f"{doc_name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved demos/figs/{demo_name}.png" + (f" and docs/figs/models/{doc_name}.png" if doc_name else ""))


def _pub(ax, x, y, color, every):
    idx = slice(None, None, every)
    ax.plot(np.asarray(x)[idx], np.asarray(y)[idx], "o", ms=4.5, mfc="none", mec=color, mew=1.1, ls="none")


def readout_figure(series, t, f, title, units_note="", every=6, time_unit="s"):
    """Four read-outs of one or more GSMs: (a) J(t) G_U, (b) G(t)/G_U, (c) Q^-1(f), (d) M'(f)/G_U.
    series: list of dicts with keys label, model (GSM), and optional pub_J(t), pub_G(t), pub_Jw(omega)
    (published closed forms, drawn as open markers)."""
    w = 2 * np.pi * f
    fig, ax = plt.subplots(2, 2, figsize=(8.2, 6.0))
    for k, s in enumerate(series):
        m, c = s["model"], PAL[k % len(PAL)]
        GU = s.get("GU", m.C_u)
        ax[0, 0].loglog(t, creep_function(m, t) * GU, color=c, label=s["label"])
        ax[0, 1].semilogx(t, relaxation_function(m, t) / GU, color=c, label=s["label"])
        ax[1, 0].loglog(f, m.Qinv(w), color=c, label=s["label"])
        ax[1, 1].semilogx(f, m.M_prime(w) / GU, color=c, label=s["label"])
        if "pub_J" in s:
            _pub(ax[0, 0], t, s["pub_J"](t) * GU, c, every)
        if "pub_G" in s:
            _pub(ax[0, 1], t, s["pub_G"](t) / GU, c, every)
        if "pub_Jw" in s:
            Jp = s["pub_Jw"](w)
            _pub(ax[1, 0], f, -Jp.imag / Jp.real, c, every)
            _pub(ax[1, 1], f, (1 / Jp).real / GU, c, every)
    ax[0, 0].set(xlabel=f"time t ({time_unit})", ylabel=r"creep $J(t)\,G_U$", title="(a) creep compliance")
    ax[0, 1].set(xlabel=f"time t ({time_unit})", ylabel=r"relaxation $G(t)/G_U$", title="(b) relaxation modulus")
    ax[1, 0].set(xlabel="frequency f (Hz)", ylabel=r"$Q^{-1}=M''/M'$", title="(c) attenuation")
    ax[1, 1].set(xlabel="frequency f (Hz)", ylabel=r"storage $M'(f)/G_U$", title="(d) dispersion")
    ax[0, 1].set_ylim(-0.03, 1.05); ax[1, 1].set_ylim(-0.03, 1.05)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=PAL[k % len(PAL)], label=s["label"]) for k, s in enumerate(series)]
    if any(("pub_J" in s) or ("pub_Jw" in s) for s in series):
        handles += [Line2D([], [], color=INK2, label="GSM route (lines)"),
                    Line2D([], [], color=INK2, marker="o", mfc="none", ls="none", label="published formula")]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 4), bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(title + (f"\n{units_note}" if units_note else ""), fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig, ax
