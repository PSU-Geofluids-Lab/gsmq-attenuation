"""
Fig. 1 -- The framework: two convex potentials -> one relaxation spectrum -> three read-outs.

Top: state (T, P, d, melt, fluids) enters only through the potentials Psi (stored energy) and
D (dissipation potential, script D; phi is reserved for melt fraction). Middle: Biot's relaxation ODE H a' + K a = -B eps and its normal modes (K v = lam H v)
give the exact spectrum (tau_n, Delta_n) with causality (lam > 0), passivity (Delta >= 0) and the sum
rule sum Delta = C_u - C_r (= the Kramers-Kronig dispersion). Bottom: the same spectrum read out
as lab stress-strain/creep (time domain, stress or strain control), seismic Q and V (frequency domain)
and geodetic transients (tides, postseismic, GIA). Side note: outside the linear corner the GEP is
lost; a bipotential keeps the dissipation >= 0 and the tangent at a steady state is again a GSM.
Output: build/fig01_schematic.{pdf,png}
"""
from __future__ import annotations
import pathlib, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "repro"))
import figstyle as fs  # noqa: E402

fs.apply()
fig = plt.figure(figsize=(fs.WIDTH_2COL, 3.6))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
FILL = {"pot": "#e8f0fb", "core": "#eef7f2", "out": "#fbf1e9", "side": "#f3f2ef"}


def box(x, y, w, h, title, body, kind, tsize=8.5, bsize=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=FILL[kind], ec=fs.INK2, lw=0.6))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=tsize, weight="bold", color=fs.INK)
    ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top", fontsize=bsize, color=fs.INK2, linespacing=1.35)


def arrow(x0, y0, x1, y1, label=None, lx=0, ly=0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.8, color=fs.INK2))
    if label:
        ax.text((x0 + x1) / 2 + lx, (y0 + y1) / 2 + ly, label, fontsize=8, color=fs.MUTED, ha="left", va="center",
                style="italic")


# state
ax.text(50, 60.5, "state:  temperature T,  pressure P,  grain size d,  melt fraction φ,  fluids", ha="center",
        va="top", fontsize=8, color=fs.INK2)
arrow(30, 57.6, 30, 55.2); arrow(70, 57.6, 70, 55.2)
# potentials
# Lines that contain $...$ are drawn entirely with the math font, which has no fallback for characters such as
# subscript n or superscript minus, so those lines are written fully in mathtext.
box(8, 44, 38, 10.5, "Free energy  Ψ(ε, α)",
    r"½$C_u\varepsilon^2 + \varepsilon B^{\mathrm{T}}\alpha$ + ½$\alpha^{\mathrm{T}}K\alpha$"
    "\nstored (recoverable) energy;  " r"$K \succ 0$", "pot")
box(54, 44, 38, 10.5, "Dissipation potential  $\\Phi(\\dot{\\alpha})$",
    r"½$\dot\alpha^{\mathrm{T}}H\dot\alpha$"
    "\nconvex; dissipation rate " r"$\mathcal{D} = 2\Phi \geq 0$;  $H \succ 0$", "pot")
arrow(27, 43.5, 40, 38.6, "$A_\\alpha = \\partial\\Psi/\\partial\\alpha$", -14, 0.5); arrow(73, 43.5, 60, 38.6, "$X^d = \\partial\\Phi/\\partial\\dot{\\alpha}$", 6.0, 0.5)
# core
box(16, 25.5, 68, 12.5, "One relaxation spectrum",
    r"$H\dot\alpha + K\alpha = -B\varepsilon$   $\rightarrow$   normal modes  $Kv = \lambda Hv$   $\rightarrow$   "
    r"$(\tau_n = 1/\lambda_n,\ \Delta_n)$" "\n"
    r"stable ($\lambda > 0$), passive ($\Delta \geq 0$), causal (Kramers–Kronig);  sum rule "
    r"$\Sigma\Delta_n = B^{\mathrm{T}}K^{-1}B = C_u - C_r$" "\n"
    "G(t), J(t) (Gibbs dual) and M*(ω) are exact response functions of these modes", "core",
    bsize=8)
# observables
arrow(28, 25, 17, 20.8); arrow(50, 25, 50, 20.8); arrow(72, 25, 83, 20.8)
box(2, 4.2, 30, 16, "Laboratory",
    "strain or stress control\nstress–strain loops, creep,\nstress relaxation\n(forced oscillation: Q⁻¹ = tan δ)",
    "out")
box(35, 4.2, 30, 16, "Seismology",
    "Q⁻¹(ω) = M″/M′,  V(ω)\nsurface & body waves,\nnormal modes\n" r"($Q^{-1}$ fixes only $\Delta_n/C_u$)", "out")
box(68, 4.2, 30, 16, "Geodesy",
    "tides (M₂), postseismic,\nglacial isostatic adjustment\ntransients across the\nMaxwell time $\\tau_M$", "out")
ax.text(50, 0.6, "one set of potentials, three kinds of observation: no separate rheology for each", ha="center",
        va="bottom", fontsize=8, color=fs.INK2, style="italic")
# small pad: the drawing fills the canvas, so the default 0.1 in pad would shrink the lettering to < 8 pt at 174 mm
fig.savefig(ROOT / "build" / "fig01_schematic.pdf", pad_inches=0.02)
fig.savefig(ROOT / "build" / "fig01_schematic.png", dpi=150, pad_inches=0.02)
print("ok")
