"""
gsmq.fielddata: field-data analysis used by Paper 2 (published Q models and digitized Q(f) spectra).

Two data sets, and the generic statistics applied to them. The physics (the exact Q_P partition and its ratio
form r = Q_K^-1/Q_S^-1 = (Q_S/Q_P - L_S)/L_K) lives in gsmq.observation (`bulk_shear_ratio`,
`qs_over_qp_from_ratio`); the candidate mechanisms in gsmq.poro, gsmq.squirt, gsmq.texture, gsmq.bulk_mechanisms.
The configuration (boxes, depth windows, fields, bands) stays in config/ and repro/paper2/.

1. New Zealand Wide model 2.3 Q_P, Q_S (Eberhart-Phillips et al. 2021, doi:10.5281/zenodo.5098356, CC-BY 4.0)
   and the NZ-wide 2.3 velocity model on the same grid (`load_nzwide`; tables from doi:10.5281/zenodo.13799996).
   SPREAD-FUNCTION CONVENTION: SMALL spread function SF = well resolved; SF = 6 is the unconstrained default value
   (95 % of the nodes below 200 km, most offshore edge nodes), and nodes under the dense Wairakei network have
   SF ~ 1.3 (the usual simul convention; the README wording "where SF<4, there is little information" is inverted).
   Paper 2 keeps nodes with SF < 4 in both Q models (config/geothermal_data.toml, sf_max).
   Tomographic nodes are smoothed, so the unit of independence of a spatial comparison is a horizontal node
   COLUMN (`column_key`); `column_permutation_test` compares the median over the columns in a set with the
   medians of equally many randomly drawn columns outside it.
2. Butler (2025, GJI 244, ggaf474) Fig. 4 median Q_K(f), Q_mu(f) at Mauna Loa and Kilauea, digitized by
   repro/paper2/digitize_butler_fig4.py into data/butler2025_fig4_digitized.csv (`load_butler2025_fig4`,
   `load_butler2025_meta`), and the fit machinery of Paper 2 Sec. 6.1:
     * `fit_lnQ`: weighted least squares in y = ln Q^-1 with per-point variance s0^2 + d2, the common scatter s0
       fitted by maximum likelihood (alternating: parameters by bounded least squares, then a 1-D likelihood
       maximisation in ln s0; six passes), optionally from the best point of a parameter grid, and with
       right-censored points (Q below the frame line: y_true > yb) entering as -2 ln F_N((model - yb)/sqrt(s0^2
       + dc2)) (F_N the standard normal distribution function) in a final joint L-BFGS-B refinement (accepted only
       if it lowers -2 ln L).
     * `acf_length`: residual autocorrelation length (first lag with ACF < 1/e), a check on the correlation
       length used for n_eff.
     * `information_criteria`: AIC and BIC with the likelihood scaled to n_eff effective independent points,
       -2 ln L_eff = (n_eff/n)(-2 ln L), AIC = -2 ln L_eff + 2k, BIC = -2 ln L_eff + k ln n_eff.
"""
from __future__ import annotations
import csv
import gzip
import json
import math
import pathlib

import numpy as np

__all__ = ["load_nzwide_table", "load_nzwide_velocity", "load_nzwide", "column_key", "flat_distance_km",
           "column_permutation_test", "load_polygon", "in_polygon", "column_medians", "columns_near",
           "translation_test", "random_centre_test", "region_translation_test", "load_butler2025_fig4", "load_butler2025_meta", "neg2lnL_gauss",
           "fit_lnQ", "acf_length", "information_criteria"]

KM_PER_DEG = 111.0          # flat-Earth degree length used for "within R km of a field" selections


# ============================================================================ NZ-wide Q and velocity models
def load_nzwide_table(path):
    """One NZ-wide Q table (*xyzltln.tbl.txt, two header lines): dict(Q, SF, x, y, z, lat, lon) arrays.
    z is depth below sea level [km]; SF the spread function (small = resolved; module docstring)."""
    a = np.loadtxt(path, skiprows=2)
    return dict(Q=a[:, 0], SF=a[:, 1], x=a[:, 2], y=a[:, 3], z=a[:, 4], lat=a[:, 5], lon=a[:, 6])


def load_nzwide_velocity(path):
    """NZ-wide velocity table (plain or gzipped, two header lines): dict(Vp, VpVs, Vs, SF_VpVs, x, y, z)."""
    path = pathlib.Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as fh:
            a = np.loadtxt(fh, skiprows=2)
    else:
        a = np.loadtxt(path, skiprows=2)
    return dict(Vp=a[:, 0], VpVs=a[:, 1], Vs=a[:, 2], SF_VpVs=a[:, 5], x=a[:, 6], y=a[:, 7], z=a[:, 8])


def load_nzwide(data_dir, q_version="2p3", vel_file="vlnzw2p3dnxyzltln.tbl.txt"):
    """Q_P, Q_S (NZ-wide `q_version`) and the NZ-wide 2.3 velocity model (uncompressed tables of Zenodo record
    13799996, doi:10.5281/zenodo.13799996; the 2.3 velocity update of 2022 changed only southern South Island nodes)
    from `data_dir`, checked to share one grid and node order. Returns (P, S, V) dicts
    (`load_nzwide_table`, `load_nzwide_velocity`). Raises AssertionError if the grids differ."""
    d = pathlib.Path(data_dir)
    P = load_nzwide_table(d / f"Qpnzw{q_version}xyzltln.tbl.txt")
    S = load_nzwide_table(d / f"Qsnzw{q_version}xyzltln.tbl.txt")
    assert np.allclose(P["x"], S["x"]) and np.allclose(P["z"], S["z"]), "Q_P and Q_S grids differ"
    V = load_nzwide_velocity(d / vel_file)
    assert np.allclose(V["x"], P["x"]) and np.allclose(V["y"], P["y"]) and np.allclose(V["z"], P["z"]), \
        "velocity and Q grids differ"
    return P, S, V


def column_key(lat, lon):
    """A scalar key per horizontal node column: round(lat, 3) * 1e4 + round(lon, 3)."""
    return np.round(lat, 3) * 1e4 + np.round(lon, 3)


def flat_distance_km(lat, lon, lat0, lon0):
    """Horizontal distance [km] from (lat0, lon0) on a local flat Earth (111 km per degree, cos(lat0) in lon)."""
    return np.hypot((lat - lat0) * KM_PER_DEG, (lon - lon0) * KM_PER_DEG * np.cos(np.radians(lat0)))


def column_permutation_test(values, column_keys, in_mask, n_perm, seed):
    """Is the median over the node columns in a set larger than for random columns outside it?

    values, column_keys, in_mask: equal-length node arrays (already restricted to the nodes being compared, e.g.
    resolved nodes of one region and depth window); in_mask marks the nodes of the tested set.
    Each column is summarised by the median of its nodes' values. The statistic is the median over the n_in
    in-set column medians; its null distribution is the median of n_in column medians drawn WITHOUT replacement
    from the out-of-set columns, n_perm times (numpy default_rng(seed).choice). One-sided p = P(null >= observed).
    Returns dict(col_in, col_out (column medians, in unique-key order), median_in, null, null_p5, null_p50,
    null_p95, p)."""
    values = np.asarray(values, float); column_keys = np.asarray(column_keys); in_mask = np.asarray(in_mask, bool)

    def col_medians(mask):
        cs = np.unique(column_keys[mask])
        return np.array([np.median(values[mask & (column_keys == c)]) for c in cs])
    cf, co = col_medians(in_mask), col_medians(~in_mask)
    rng = np.random.default_rng(seed)
    null = np.array([np.median(rng.choice(co, cf.size, replace=False)) for _ in range(n_perm)])
    med = np.median(cf)
    return dict(col_in=cf, col_out=co, median_in=float(med), null=null, null_p5=float(np.percentile(null, 5)),
                null_p50=float(np.percentile(null, 50)), null_p95=float(np.percentile(null, 95)),
                p=float(np.mean(null >= med)))


# ============================================================================ regions and spatial nulls
def load_polygon(path):
    """Polygon vertices from a text file of 'lat, lon' lines (e.g. the NSHM 2022 region files of GNS Science's
    nzshm-opensha, MIT). Returns (lat, lon) arrays."""
    rows = [ln.replace(",", " ").split() for ln in pathlib.Path(path).read_text().splitlines() if ln.strip()]
    a = np.array([[float(r[0]), float(r[1])] for r in rows])
    return a[:, 0], a[:, 1]


def in_polygon(lat, lon, poly_lat, poly_lon):
    """Even-odd (ray-casting) point-in-polygon test in (lon, lat); vectorised over points. Points exactly on an
    edge may fall either way (immaterial for node selections)."""
    x = np.asarray(lon, float)[..., None]; y = np.asarray(lat, float)[..., None]
    xp, yp = np.asarray(poly_lon, float), np.asarray(poly_lat, float)
    xq, yq = np.roll(xp, -1), np.roll(yp, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = ((yp > y) != (yq > y)) & (x < (xq - xp) * (y - yp) / (yq - yp) + xp)
    return np.sum(cross, axis=-1) % 2 == 1


def column_medians(values, lat, lon):
    """Median of `values` per horizontal node column. Returns (col_lat, col_lon, col_median, col_index_of_node)."""
    key = column_key(lat, lon)
    u, inv = np.unique(key, return_inverse=True)
    med = np.array([np.median(values[inv == k]) for k in range(u.size)])
    clat = np.array([lat[inv == k][0] for k in range(u.size)]); clon = np.array([lon[inv == k][0] for k in range(u.size)])
    return clat, clon, med, inv


def columns_near(clat, clon, centres, radius_km):
    """Boolean mask of columns within radius_km of any centre (flat-Earth distance)."""
    m = np.zeros(np.size(clat), bool)
    for la, lo in centres:
        m |= flat_distance_km(clat, clon, la, lo) <= radius_km
    return m


def translation_test(clat, clon, cmed, centres, radius_km, inside, n, seed, max_shift_deg=1.6, min_frac=0.5,
                     max_tries=200000):
    """Spatial null for a set of sites: rigidly translate the whole configuration of `centres` (lat, lon pairs) by a
    random shift (uniform in +-max_shift_deg in lat and lon), keep placements whose centres all satisfy
    `inside(lat, lon)` (e.g. lie in the same region), select at least max(3, min_frac * n_obs) columns and share no
    column with the real set. Statistic: median of the column medians near the centres. One-sided p = P(null >=
    observed). This null keeps the spatial clustering of the real sites, unlike an exchangeable column permutation.
    Returns dict(median_in, null, null_p95, p, n)."""
    centres = np.asarray(centres, float)
    real = columns_near(clat, clon, centres, radius_km)
    stat = float(np.median(cmed[real]))
    rng = np.random.default_rng(seed)
    null, tries = [], 0
    while len(null) < n and tries < max_tries:
        tries += 1
        c = centres + rng.uniform(-max_shift_deg, max_shift_deg, 2)
        if not np.all(inside(c[:, 0], c[:, 1])):
            continue
        m = columns_near(clat, clon, c, radius_km)
        if m.sum() < max(3, int(min_frac * real.sum())) or np.any(m & real):
            continue
        null.append(np.median(cmed[m]))
    null = np.array(null)
    return dict(median_in=stat, null=null, n=int(null.size), null_p95=float(np.percentile(null, 95)) if null.size else None,
                p=float(np.mean(null >= stat)) if null.size else None)


def random_centre_test(clat, clon, cmed, centres, radius_km, n, seed):
    """Spatial null: place as many centres as in `centres` at randomly chosen columns outside the real set, and take
    the median of the column medians within radius_km of them (real-set columns excluded). One-sided p."""
    centres = np.asarray(centres, float)
    real = columns_near(clat, clon, centres, radius_km)
    stat = float(np.median(cmed[real]))
    rng = np.random.default_rng(seed)
    oc = np.flatnonzero(~real)
    null = []
    for _ in range(n):
        k = rng.choice(oc, len(centres), replace=False)
        m = columns_near(clat, clon, np.c_[clat[k], clon[k]], radius_km) & ~real
        null.append(np.median(cmed[m]))
    null = np.array(null)
    return dict(median_in=stat, null=null, null_p95=float(np.percentile(null, 95)), p=float(np.mean(null >= stat)))


def region_translation_test(clat, clon, cmed, poly_lat, poly_lon, n, seed, dlat=(-4.0, 4.0), dlon=(-3.0, 3.0),
                            min_offset_deg=0.8, min_frac=0.5, max_tries=200000):
    """Is a region anomalous relative to region-shaped areas elsewhere? Translate the polygon rigidly (uniform shift in
    dlat, dlon; shifts with both |dlat| and |dlon| < min_offset_deg are rejected), keep placements covering at least
    min_frac of the region's column count with columns OUTSIDE the real region, and take the median of their
    column medians. One-sided p = P(null >= observed). Returns dict(median_in, median_out, null, null_p95, p, n)."""
    inside = in_polygon(clat, clon, poly_lat, poly_lon)
    stat = float(np.median(cmed[inside]))
    rng = np.random.default_rng(seed)
    null, tries = [], 0
    while len(null) < n and tries < max_tries:
        tries += 1
        a, b = rng.uniform(*dlat), rng.uniform(*dlon)
        if abs(a) < min_offset_deg and abs(b) < min_offset_deg:
            continue
        m = in_polygon(clat, clon, np.asarray(poly_lat) + a, np.asarray(poly_lon) + b) & ~inside
        if m.sum() < min_frac * inside.sum():
            continue
        null.append(np.median(cmed[m]))
    null = np.array(null)
    return dict(median_in=stat, median_out=float(np.median(cmed[~inside])), null=null, n=int(null.size),
                null_p95=float(np.percentile(null, 95)) if null.size else None,
                p=float(np.mean(null >= stat)) if null.size else None)


# ============================================================================ Butler (2025) digitized spectra
def load_butler2025_meta(csv_path):
    """The digitizer's calibration summary (the '# meta: {json}' header line of the CSV); {} if absent."""
    for line in pathlib.Path(csv_path).read_text().splitlines():
        if line.startswith("# meta: "):
            return json.loads(line[len("# meta: "):])
    return {}


def load_butler2025_fig4(csv_path):
    """{(volcano, quantity): (f [Hz], Q)} from the digitized CSV (columns volcano, quantity, f, Q; lines starting
    with '#' are comments). Quantities are 'Q_K' and 'Q_mu', volcanoes 'MaunaLoa' and 'Kilauea'."""
    text = pathlib.Path(csv_path).read_text().splitlines()
    rows = [r for r in csv.reader(line for line in text if not line.startswith("#"))][1:]
    out = {}
    for v, q, f, Q in rows:
        out.setdefault((v, q), ([], []))
        out[(v, q)][0].append(float(f)); out[(v, q)][1].append(float(Q))
    return {k: (np.array(a), np.array(b)) for k, (a, b) in out.items()}


# ============================================================================ censored ML fit in ln Q^-1
def neg2lnL_gauss(r, d2, s0):
    """-2 ln L of residuals r with per-point variance s0^2 + d2: sum r^2/v + ln(2 pi v)."""
    v = s0 ** 2 + d2
    return float(np.sum(r ** 2 / v + np.log(2 * np.pi * v)))


def fit_lnQ(model, p0, lb, ub, f, y, d2, grid=None, cens=None, s0_start=0.3, n_alt=6, ln_s0_bounds=(-8.0, 2.0)):
    """Fit model(f, p) to y = ln Q^-1 with variance s0^2 + d2 and the scatter s0 free (module docstring).

    grid: optional list of parameter vectors; the one with the lowest total -2 ln L at s0_start replaces p0.
    cens: optional (fc, yb, dc2): censored frequencies where y_true > yb, with variance s0^2 + dc2.
    Returns dict(p, s0, r (residuals, model - y), m2lnL (total, incl. censored terms), rms, at_bound (per
    parameter, within 1e-3 of a bound))."""
    from scipy.optimize import least_squares, minimize, minimize_scalar
    from scipy.stats import norm

    def res(p, s0):
        return (model(f, p) - y) / np.sqrt(s0 ** 2 + d2)

    def total(p, s0):
        t = neg2lnL_gauss(model(f, p) - y, d2, s0)
        if cens is not None:
            fc, yb, dc2 = cens
            t += float(np.sum(-2 * norm.logcdf((model(fc, p) - yb) / np.sqrt(s0 ** 2 + dc2))))
        return t
    s0 = s0_start
    if grid is not None:                                             # global start from a parameter grid
        vals = [total(np.array(q, float), s0) for q in grid]
        vals = [v if np.isfinite(v) else np.inf for v in vals]
        p0 = np.array(grid[int(np.argmin(vals))], float)
    p = np.array(p0, float)
    for _ in range(n_alt):
        sol = least_squares(res, p, bounds=(lb, ub), args=(s0,), x_scale="jac")
        p = sol.x
        r = model(f, p) - y
        s0 = math.exp(float(minimize_scalar(lambda ls: neg2lnL_gauss(r, d2, math.exp(ls)), bounds=ln_s0_bounds,
                                            method="bounded").x))
    if cens is not None:
        x0 = np.r_[p, math.log(s0)]
        sol = minimize(lambda x: total(x[:-1], math.exp(x[-1])), x0, method="L-BFGS-B",
                       bounds=list(zip(lb, ub)) + [tuple(ln_s0_bounds)])
        if sol.fun <= total(p, s0):
            p, s0 = sol.x[:-1], math.exp(sol.x[-1])
    r = model(f, p) - y
    return dict(p=np.asarray(p).tolist(), s0=s0, r=r, m2lnL=total(p, s0), rms=float(np.sqrt(np.mean(r ** 2))),
                at_bound=[bool(abs(p[i] - lb[i]) < 1e-3 or abs(p[i] - ub[i]) < 1e-3) for i in range(len(p))])


def acf_length(f, r):
    """Lag [same unit as f] at which the autocorrelation of the residuals r(f) (uniform spacing, taken as the
    median step) first falls below 1/e; (n//2) steps if it never does."""
    r = r - r.mean(); df = float(np.median(np.diff(f))); n = r.size
    c0 = float(np.dot(r, r))
    for k in range(1, n // 2):
        if float(np.dot(r[:-k], r[k:])) / c0 < math.exp(-1):
            return k * df
    return (n // 2) * df


def information_criteria(m2lnL, k, n, n_eff):
    """AIC and BIC with the likelihood scaled to n_eff effective independent points (of n correlated ones):
    -2 ln L_eff = (n_eff/n) m2lnL; AIC = -2 ln L_eff + 2k, BIC = -2 ln L_eff + k ln n_eff. k counts every free
    parameter, including a fitted scatter. Returns dict(m2lnL_eff, AIC, BIC)."""
    m2 = (n_eff / n) * m2lnL
    return dict(m2lnL_eff=m2, AIC=m2 + 2 * k, BIC=m2 + k * math.log(n_eff))
