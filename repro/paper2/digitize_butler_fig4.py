"""
Digitize the median Q(f) curves of Butler (2025, GJI 244, ggaf474) Fig. 4.

Input : the raster of Fig. 4 embedded in refs/reading/ggaf474.pdf (page 4, second image, 992 x 937 px, JPEG). Pass
        its path as the first argument; without one it is extracted with poppler's `pdfimages -j -f 4 -l 4` into
        build/. Neither the PDF nor the raster is redistributed; the CSV is the product.
Output: data/butler2025_fig4_digitized.csv (volcano, quantity, f_Hz, Q) at 0.25 Hz spacing within each curve's extent,
        build/p2_butler_digitize_check.png (digitized curves over the raster) and build/p2_butler_digitize.json
        (calibration residuals, checks against Butler's quoted values).

Method
  Axes. Every labelled gridline, the plot frame and the coloured reference lines are located as image rows (columns) in which
  more than 70 per cent of the plot width (height) is darker than the white background; each run of such rows is
  reduced to its intensity-weighted centre. The x axis is linear (0-40 Hz, gridlines every 5 Hz). The y axis is
  mapped by monotone piecewise-linear interpolation between the located grey gridlines of known value; the coloured
  reference lines (Butler's Q_mu = 650 cyan line; red lines, nominally 500 in A and 300 in B) are read back as an
  independent check. The labelled values are unevenly chosen (Panel B: 0, 50, 100, 200, 400, 600, 800, 1000), and
  two global mappings are tested against the located lines: y linear in Q and y linear in sqrt(Q) (JSON). The
  linear mapping fits to ~1-2 px; sqrt(Q) is rejected (~30 px rms).
  Curves. For each image column inside the plot frame, pixels of the curve colour are selected:
    Kilauea Q_mu  dark red   R > 110, G < 90, B < 90, R - G > 60 (the pale-red Q = 500 reference line is excluded)
    Mauna Loa Q_mu black     max(R,G,B) < 95 and max - min < 45 (gridlines, grey error bars and red excluded);
                             the curve label "Mauna Loa Summit-NW" is masked out.
    Kilauea Q_K   blue       B > 110, R < 90, G < 110, B - R > 60
    Mauna Loa Q_K orange     the curve is drawn orange with a black core: orange (R > 150, 90 < G < 200, B < 110,
                             R - B > 80) or black pixels below the "Mauna Loa Summit-NW" label (y > label bottom);
                             in the two rows on the bottom frame line only saturated brown pixels (R - B > 40,
                             R >= G >= B), because below ~5 Hz the curve (Q < 10) runs along the frame.
  The curve row in each column is the median row of the selected pixels (mid-point of steep segments); columns are
  converted to (f, Q) and averaged in 0.25 Hz bins. Bins with no curve pixels are left out (no interpolation across
  gaps wider than one bin).
  Uncertainty. The line centre is located to about 1 px and the calibration lines to about 1 px, so the digitizing
  error is about 1.5 px in y, i.e. +-dQ = 1.5 px x (local Q per px); the axis nonlinearity adds the difference between
  the piecewise-linear mapping and the best global linear mapping at the same row (JSON: 'dQ_axis_max').
"""
from __future__ import annotations
import json, pathlib, sys
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_CSV = ROOT / "data" / "butler2025_fig4_digitized.csv"
DF = 0.25                       # output spacing [Hz]
PIX_ERR = 1.5                   # digitizing error in y [px] (line centre + calibration, see docstring)

# Panel layout (image pixels): plot-frame boxes and the known values of the horizontal lines, top to bottom.
PANELS = {
    "A": dict(box=(118, 18, 992, 368), values=[1000, 800, 650, 600, 500, 400, 300, 200, 100, 0],
              colored={650: "cyan", 500: "red"}),
    "B": dict(box=(118, 488, 992, 838), values=[1000, 800, 600, 400, 300, 200, 100, 50, 0],
              colored={300: "red"}),
}
F_TICKS = [0, 5, 10, 15, 20, 25, 30, 35, 40]
# curve label boxes (x0, y0, x1, y1) to mask; the Mauna Loa labels sit over the curves' frequency range
LABEL_MASK = {"A_black": (390, 305, 730, 352), "B_orange": (560, 760, 910, 800)}
# frequency extent searched for each curve [Hz] (the drawn curves span about these ranges)
EXTENT = {"A_red": (0.4, 39.6), "A_black": (2.4, 32.0), "B_blue": (0.5, 38.6), "B_orange": (3.0, 25.2)}
# largest row jump [px] between successive tracked columns outside a steep run (grows by this much per skipped column)
MAX_JUMP = {"A_red": 25, "A_black": 25, "B_blue": 25, "B_orange": 8}
PANELS_COLS: dict = {}          # filled by calibrate()


def _lines(g, axis, lo, hi, span, thr=238, frac=0.70):
    """Centres of runs of rows (axis=0) or columns (axis=1) darker than thr over > frac of span."""
    idx = []
    for k in range(lo, hi):
        v = g[k, span[0]:span[1]] if axis == 0 else g[span[0]:span[1], k]
        if (v < thr).mean() > frac:
            idx.append(k)
    runs, cur = [], [idx[0]]
    for k in idx[1:]:
        if k - cur[-1] <= 1:
            cur.append(k)
        else:
            runs.append(cur); cur = [k]
    runs.append(cur)
    out = []
    for r in runs:
        w = np.array([255.0 - (g[k, span[0]:span[1]] if axis == 0 else g[span[0]:span[1], k]).mean() for k in r])
        out.append(float(np.dot(r, w) / w.sum()))
    return out


def calibrate(im, g, name):
    P = PANELS[name]; x0, y0, x1, y1 = P["box"]
    rows = _lines(g, 0, y0, y1, (x0 + 15, x1 - 15))
    if len(rows) != len(P["values"]):
        raise RuntimeError(f"panel {name}: found {len(rows)} horizontal lines {rows}, expected {len(P['values'])}")
    cols = _lines(g, 1, x0, x1, (y0 + 15, y1 - 15), frac=0.93)       # error bars are tall but not full-height
    if len(cols) != len(F_TICKS):
        raise RuntimeError(f"panel {name}: found {len(cols)} vertical lines {cols}")
    Qall = np.array(P["values"], float); yall = np.array(rows)
    # colour check of the reference lines; they are NOT used for calibration (independent check)
    for q, c in P["colored"].items():
        y = int(round(yall[list(Qall).index(q)])); px = im[y - 1:y + 2, x0 + 20:x1 - 20].reshape(-1, 3).mean(0)
        ok = (px[2] > px[0] + 10) if c == "cyan" else (px[0] > px[2] + 15)
        if not ok:
            raise RuntimeError(f"panel {name}: line at Q={q} is not {c}: {px}")
    grid = np.array([q not in P["colored"] for q in Qall])
    Qv, yv = Qall[grid], yall[grid]
    # global mappings: y = a + b Q and y = a + b sqrt(Q)
    lin = np.polyfit(Qv, yv, 1); sq = np.polyfit(np.sqrt(Qv), yv, 1)
    res = dict(rows=dict(zip([int(q) for q in Qv], [round(v, 2) for v in yv])), cols=[round(c, 2) for c in cols],
               ref_rows={int(q): round(float(yall[list(Qall).index(q)]), 2) for q in P["colored"]},
               px_per_Hz=float(np.mean(np.diff(cols)) / 5),
               rms_linear_px=float(np.sqrt(np.mean((np.polyval(lin, Qv) - yv) ** 2))),
               max_linear_px=float(np.max(np.abs(np.polyval(lin, Qv) - yv))),
               rms_sqrt_px=float(np.sqrt(np.mean((np.polyval(sq, np.sqrt(Qv)) - yv) ** 2))),
               Q_per_px=float(-1 / lin[0]))
    order = np.argsort(yv)
    PANELS_COLS[name] = cols

    def y2Q(y):
        return np.interp(y, yv[order], Qv[order])

    def x2f(x):
        return np.interp(x, cols, F_TICKS)

    def dQ_axis(y):
        return np.abs(y2Q(y) - (y - lin[1]) / lin[0])

    return y2Q, x2f, dQ_axis, res


def masks(im):
    R, G, B = (im[..., k] for k in range(3))
    mx, mn = im.max(2), im.min(2)
    return {
        "red": (R > 110) & (G < 90) & (B < 90) & (R - G > 60),
        "black": (mx < 95) & (mx - mn < 45),
        "blue": (B > 110) & (R < 90) & (G < 110) & (B - R > 60),
        "orange": ((R > 150) & (G > 90) & (G < 200) & (B < 110) & (R - B > 80)) | ((mx < 95) & (mx - mn < 45)),
        # orange/brown only (saturated, R >= G >= B): the dark-brown core where the curve runs along the frame
        "brown": (R - B > 40) & (R >= G) & (G + 5 >= B) & (R > 40) & (mn < 110),
    }


CURVES = [  # (volcano, quantity, panel, mask, extra row limits)
    ("Kilauea", "Q_mu", "A", "red", "A_red"),
    ("MaunaLoa", "Q_mu", "A", "black", "A_black"),
    ("Kilauea", "Q_K", "B", "blue", "B_blue"),
    ("MaunaLoa", "Q_K", "B", "orange", "B_orange"),
]


def extract(im, g, M, name, key, tag, y2Q, x2f, dQ_axis):
    x0, y0, x1, y1 = PANELS[name]["box"]
    m = M[key].copy()
    inner = np.zeros_like(m); inner[y0 + 8:y1 - 7, x0 + 7:x1 - 5] = True       # inside the frame lines
    m &= inner
    if tag == "A_red":
        m[:y0 + 90, :] = False                                                  # curve label "Kilauea Caldera-POHA"
    if tag in LABEL_MASK:
        a, b, c, d = LABEL_MASK[tag]; m[b:d, a:c] = False
    if tag == "B_orange":
        m[:LABEL_MASK[tag][3], :] = False                                       # orange text lies above the curve
        # below ~5 Hz the curve runs along the bottom frame (Q < 10): admit saturated brown pixels down to the frame
        # centre row (the grey frame itself is unsaturated and stays excluded)
        m[y1 - 7:y1 - 5, x0 + 7:x1 - 5] = M["brown"][y1 - 7:y1 - 5, x0 + 7:x1 - 5]
    if tag == "B_blue":
        m[:y0 + 90, :] = False; lab = (540, 580, 780, 615); m[lab[1]:lab[3], lab[0]:lab[2]] = False
    # frequency window of the curve (visual extent, slightly generous) -> column window
    fa, fz = EXTENT[tag]
    cols = PANELS_COLS[name]
    xa, xz = (int(np.floor(np.interp(v, F_TICKS, cols))) for v in (fa, fz))
    # track the curve column by column: split the selected rows into runs (gaps <= 2 px), keep the run nearest the
    # previous row (a steep segment is one long run containing it); isolated specks (error-bar caps, text) are skipped
    xs, ys, prev, skip = [], [], None, 0
    for x in range(max(xa, x0), min(xz, x1)):
        r = np.nonzero(m[:, x])[0]
        if r.size < 2:
            continue
        runs = np.split(r, np.nonzero(np.diff(r) > 2)[0] + 1)
        runs = [u for u in runs if u.size >= 2]
        if not runs:
            continue
        if prev is None:
            u = max(runs, key=len)
        else:
            d = [0.0 if u[0] <= prev <= u[-1] else float(min(abs(prev - u[0]), abs(prev - u[-1]))) for u in runs]
            k = int(np.argmin(d)); u = runs[k]
            if d[k] > MAX_JUMP[tag] * (1 + skip):
                skip += 1
                continue
        xs.append(x); ys.append(float(np.median(u))); prev = ys[-1]; skip = 0
    xs, ys = np.array(xs), np.array(ys)
    f, Q, dQ = x2f(xs), y2Q(ys), dQ_axis(ys)
    fb = np.arange(np.ceil(f.min() / DF) * DF, np.floor(f.max() / DF) * DF + 1e-9, DF)
    rows = []
    for fk in fb:
        s = np.abs(f - fk) <= DF / 2
        if s.sum() >= 2:
            rows.append((round(float(fk), 2), float(np.mean(Q[s])), float(np.max(dQ[s]))))
    return rows, (xs, ys)


def main(path):
    im = np.asarray(Image.open(path).convert("RGB")).astype(int); g = im.mean(2)
    if im.shape[:2] != (937, 992):
        raise RuntimeError(f"unexpected raster size {im.shape}")
    M = masks(im)
    cal, data, traces, info = {}, [], {}, {}
    for name in PANELS:
        cal[name] = calibrate(im, g, name)
    for vol, qty, name, key, tag in CURVES:
        y2Q, x2f, dQa, res = cal[name]
        rows, tr = extract(im, g, M, name, key, tag, y2Q, x2f, dQa)
        traces[(vol, qty)] = (name, tr)
        dq_pix = PIX_ERR * res["Q_per_px"]
        info[f"{vol}_{qty}"] = dict(f_min=rows[0][0], f_max=rows[-1][0], n=len(rows), dQ_pix=dq_pix,
                                    dQ_axis_max=max(r[2] for r in rows))
        data += [(vol, qty, fk, q) for fk, q, _ in rows]
    info["calibration"] = {k: v[3] for k, v in cal.items()}
    # checks against values stated by Butler (2025): abstract and Sec. 4 (10 Hz), Fig. 4 caption (cyan 650)
    def at(vol, qty, f0, w=0.5):
        v = [q for (a, b, fk, q) in data if a == vol and b == qty and abs(fk - f0) <= w]
        return float(np.mean(v))
    info["checks"] = dict(
        KI_Qmu_10Hz=dict(digitized=at("Kilauea", "Q_mu", 10.0), butler=400.0),
        ML_Qmu_10Hz=dict(digitized=at("MaunaLoa", "Q_mu", 10.0), butler=115.0),
        KI_QK_10Hz=dict(digitized=at("Kilauea", "Q_K", 10.0), butler=425.0),
        ML_QK_10Hz=dict(digitized=at("MaunaLoa", "Q_K", 10.0), butler=25.0),
        cyan_line_A=dict(digitized=float(cal["A"][0](cal["A"][3]["ref_rows"][650])), butler=650.0),
        red_line_A=dict(digitized=float(cal["A"][0](cal["A"][3]["ref_rows"][500])), nominal=500.0),
        red_line_B=dict(digitized=float(cal["B"][0](cal["B"][3]["ref_rows"][300])), nominal=300.0),
    )
    # write CSV
    OUT_CSV.parent.mkdir(exist_ok=True)
    dqA, dqB = PIX_ERR * cal["A"][3]["Q_per_px"], PIX_ERR * cal["B"][3]["Q_per_px"]
    axA = max(info[f"{v}_Q_mu"]["dQ_axis_max"] for v in ("Kilauea", "MaunaLoa"))
    axB = max(info[f"{v}_Q_K"]["dQ_axis_max"] for v in ("Kilauea", "MaunaLoa"))
    hdr = [
        "# Digitized from Butler, R. (2025), Geophys. J. Int. 244, ggaf474, Fig. 4: median Q(f) curves.",
        "#   Panel A (Q_mu): Kilauea Caldera-POHA (red), Mauna Loa Summit-NW (black).",
        "#   Panel B (Q_K):  Kilauea Caldera-POHA (blue), Mauna Loa Summit-NW (orange).",
        "# The grey 50%-range bars (median absolute deviation) are NOT digitized; only the median curves are.",
        "# Method: repro/paper2/digitize_butler_fig4.py. x: linear, gridlines 0-40 Hz. y: monotone piecewise-linear",
        "#   between the located gridlines (A: 0,100,200,300,400,600,800,1000; B: 0,50,100,200,400,600,800,1000);",
        "#   the coloured reference lines (A: red 500, cyan 650; B: red 300) are used only as checks.",
        "#   Colour masks per curve; tracked median row per column; mean in 0.25 Hz bins.",
        "#   The labelled values are unevenly chosen but the axis is close to linear in Q: a global linear mapping leaves",
        f"#   rms {cal['A'][3]['rms_linear_px']:.1f} px (A) and {cal['B'][3]['rms_linear_px']:.1f} px (B) at the lines,"
        f" a sqrt(Q) mapping {cal['A'][3]['rms_sqrt_px']:.1f} and {cal['B'][3]['rms_sqrt_px']:.1f} px (rejected).",
        f"# Digitizing uncertainty (absolute, not relative): +-{dqA:.0f} in Q_mu and +-{dqB:.0f} in Q_K "
        f"({PIX_ERR} px x {cal['A'][3]['Q_per_px']:.1f}, {cal['B'][3]['Q_per_px']:.1f} Q/px),",
        f"#   plus up to {axA:.0f} (A) / {axB:.0f} (B) from the axis nonlinearity. Relative error is large where Q is small",
        "#   (Mauna Loa Q_K < 20 below ~6 Hz; below ~4.6 Hz the curve lies on the frame line, Q < ~10, read as an upper",
        "#   bound). Steep spikes are resolved only to ~0.25 Hz and their tips are clipped; bins with no curve pixels",
        "#   (e.g. where the Mauna Loa Q_mu curve passes under the Kilauea curve) are omitted.",
        "#   Reference lines read with the gridline calibration: " + ", ".join(
            f"{k} {v['digitized']:.0f}" for k, v in info["checks"].items() if "line" in k) + ".",
        "# Butler (2025) values at 10 Hz: Q_mu 400 (KI), 115 (ML); Q_K 425 (KI), 25 (ML). Digitized (10+-0.5 Hz):",
        "#   " + ", ".join(f"{k} {v['digitized']:.0f}" for k, v in info["checks"].items() if "10Hz" in k),
        "# meta: " + json.dumps(dict(
            checks={k: round(v["digitized"], 1) for k, v in info["checks"].items()},
            nominal={k: v.get("butler", v.get("nominal")) for k, v in info["checks"].items()},
            rms_linear_px={k: round(cal[k][3]["rms_linear_px"], 2) for k in PANELS},
            rms_sqrt_px={k: round(cal[k][3]["rms_sqrt_px"], 1) for k in PANELS},
            Q_per_px={k: round(cal[k][3]["Q_per_px"], 2) for k in PANELS}, pix_err=PIX_ERR)),
        "volcano,quantity,f_Hz,Q",
    ]
    OUT_CSV.write_text("\n".join(hdr) + "\n" + "\n".join(f"{a},{b},{fk:.2f},{q:.1f}" for a, b, fk, q in data) + "\n")
    (ROOT / "build").mkdir(exist_ok=True)
    (ROOT / "build" / "p2_butler_digitize.json").write_text(json.dumps(info, indent=1))
    # overlay check
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9.92, 9.37), dpi=100)
    ax.imshow(im.astype(np.uint8)); ax.set_axis_off()
    colors = {("Kilauea", "Q_mu"): "lime", ("MaunaLoa", "Q_mu"): "magenta", ("Kilauea", "Q_K"): "lime",
              ("MaunaLoa", "Q_K"): "magenta"}
    for (vol, qty), (name, (xs, ys)) in traces.items():
        cf = cal[name][3]["cols"]; rw = cal[name][3]["rows"]
        qs = np.array(sorted(rw)); yy = np.array([rw[q] for q in qs])
        pts = [(fk, q) for (a, b, fk, q) in data if a == vol and b == qty]
        fx = np.interp([p[0] for p in pts], F_TICKS, cf)
        qy = np.interp([p[1] for p in pts], qs, yy)
        ax.plot(fx, qy, ".", ms=2.2, color=colors[(vol, qty)])
    for name in PANELS:
        for q, y in cal[name][3]["rows"].items():
            ax.axhline(y, color="cyan", lw=0.3, ls=":")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(ROOT / "build" / "p2_butler_digitize_check.png")
    print(json.dumps(info, indent=1))


def raster_from_pdf():
    import subprocess
    pdf = ROOT / "refs" / "reading" / "ggaf474.pdf"
    (ROOT / "build").mkdir(exist_ok=True)
    stem = ROOT / "build" / "butler2025_p4"
    subprocess.run(["pdfimages", "-j", "-f", "4", "-l", "4", str(pdf), str(stem)], check=True)
    return str(ROOT / "build" / "butler2025_p4-001.jpg")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else raster_from_pdf())
