"""
Shared figure style for the GSM papers (GJI print + screen).

Colour follows the dataviz method: categorical hues in FIXED order (validated palette: adjacent CVD
dE >= 9.1, normal-vision >= 19.6; first three slots pass all-pairs; slot 4 replaced 2026-11-28, see SERIES), never cycled; a single-hue
light->dark ramp for ordered magnitudes (temperature fans); no dual axes. Three slots sit below 3:1
contrast on white, so every multi-series panel carries SECONDARY encoding (line style + direct labels)
-- which also makes the figures legible in greyscale print.
"""
from __future__ import annotations
import matplotlib as mpl
import numpy as np

# slot 4 is Okabe-Ito reddish purple (was pink #e87ba4, CVD dE 8.9 against slot 2; now >= 15 against every slot)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#cc79a7", "#008300", "#4a3aa7", "#e34948"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1)), (0, (1, 1)), (0, (7, 2))]
INK = "#0b0b0b"; INK2 = "#52514e"; MUTED = "#8a8985"; GRID = "#e6e5e1"
BAND = "#f0efec"                                  # observation-band shading (neutral, recessive)
MM = 1 / 25.4
WIDTH_2COL = 174 * MM                             # GJI double column
WIDTH_1COL = 84 * MM
SI_LINEWIDTH = 165.9 * MM                         # SI documents: letter-size article, 2.5 cm margins (\linewidth)


def seq_ramp(n, lo="#cfe0f6", hi="#0d3b75"):
    """Single-hue (blue) light->dark ramp for ordered magnitudes (e.g. temperature)."""
    c0 = np.array(mpl.colors.to_rgb(lo)); c1 = np.array(mpl.colors.to_rgb(hi))
    return [tuple(c0 + (c1 - c0) * t) for t in np.linspace(0, 1, n)]


def apply():
    mpl.rcParams.update({
        # GJI 5.3: labels in a common font (Times, Arial or Helvetica) at ~8 pt in print. Liberation Sans is metric-
        # identical to Arial (TrueType, embeds as Type 42); DejaVu Sans supplies glyphs it lacks; STIX sans for math.
        "font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,   # GJI: ~8 pt in print
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.linewidth": 0.6, "lines.linewidth": 1.4, "lines.markersize": 4,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
        "savefig.bbox": "tight", "figure.dpi": 110, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlelocation": "left",
        "axes.titleweight": "bold", "mathtext.fontset": "stixsans",
    })


def label_end(ax, x, y, text, color=INK2, dx=4, fontsize=8, va="center"):
    """Direct label at the end of a line (text in ink, not series colour)."""
    ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points", fontsize=fontsize,
                color=color, va=va, ha="left")


def bands(ax, which=("seismic", "tidal"), orientation="x", label=True, label_y=0.97, va="top"):
    """Shade observation bands on a frequency axis [Hz]; labels rotated, at axes-fraction label_y."""
    B = {"seismic": (1e-3, 10.0), "normal modes": (2e-4, 1e-2), "tidal": (1e-6, 3e-5),
         "postseismic": (1e-9, 1e-6), "GIA": (1e-12, 1e-9)}
    for k in which:
        lo, hi = B[k]
        (ax.axvspan if orientation == "x" else ax.axhspan)(lo, hi, color=BAND, zorder=0, lw=0)
        if label:
            ax.text(np.sqrt(lo * hi), label_y, k, transform=ax.get_xaxis_transform(), ha="center",
                    va=va, rotation=90, fontsize=8, color=MUTED)


def density_per_lntau(tau, weight):
    """Discrete mode weights -> density per unit ln(tau), dividing by each node's trapezoid width in
    ln(tau) (half-width at the ends), so a discretised continuous spectrum plots without grid artefacts."""
    tau = np.asarray(tau, float); weight = np.asarray(weight, float)
    o = np.argsort(tau); lt = np.log(tau[o])
    w = np.empty_like(lt)
    if lt.size == 1:
        return tau, weight
    w[1:-1] = 0.5 * (lt[2:] - lt[:-2]); w[0] = 0.5 * (lt[1] - lt[0]); w[-1] = 0.5 * (lt[-1] - lt[-2])
    return tau[o], weight[o] / w
