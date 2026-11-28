"""
Paper 1 SI -- the numerical settings of the three inversions (main-text Figs 3, 6c and 7), read
directly from the scripts that produce them and from config/params.toml, and written as LaTeX macros
for the SI methods section. The SI therefore never types a grid size, a noise level or a number of
draws: if a script changes, rerunning this file changes the SI.

Sources parsed (with `ast`, not imported, so nothing is recomputed):
    repro/paper1/inversion_identifiability.py   (Fig. 3)
    repro/paper1/inversion_ql6_prem.py          (Fig. 6c; settings mostly in config [real_data])
    repro/paper1/thermometry_joint.py           (Fig. 7)
    gsmq/learned.py (fit_admissible_spectrum), gsmq/thermometry.py (density), gsmq/vbr_reference.py,
    gsmq/bipotential.py (check_bipotential defaults)

Outputs: build/p1_si_methods.tex (macros \\nM...), build/p1_si_methods.json
Run (from the repository root):  python repro/paper1/si_methods_numbers.py
"""
from __future__ import annotations
import ast, inspect, json, math, pathlib, re, sys, tomllib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gsmq import thermometry as th, vbr_reference as vr, bipotential as bp  # noqa: E402
from gsmq import learned  # noqa: E402

CFG = tomllib.loads((ROOT / "config" / "params.toml").read_text())
P1 = ROOT / "repro" / "paper1"


def top_assignments(path, extra=None):
    """Evaluate simple top-level assignments (constants, numpy calls on earlier names)."""
    tree = ast.parse(path.read_text())
    env = dict(np=np, **(extra or {}))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                val = eval(compile(ast.Expression(node.value), str(path), "eval"), env)  # noqa: S307
            except Exception:
                continue
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    env[tgt.id] = val
                elif isinstance(tgt, ast.Tuple) and isinstance(val, tuple):
                    for n_, v_ in zip(tgt.elts, val):
                        if isinstance(n_, ast.Name):
                            env[n_.id] = v_
    return env, tree


def call_kwargs(tree, func_name):
    """Keyword constants of every call to `func_name` (attribute or name)."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name == func_name:
                kw = {}
                for k in node.keywords:
                    try:
                        kw[k.arg] = ast.literal_eval(k.value)
                    except Exception:
                        pass
                args = []
                for a in node.args:
                    try:
                        args.append(ast.literal_eval(a))
                    except Exception:
                        args.append(None)
                out.append((args, kw))
    return out


def for_literals(tree):
    """Literal iterables of top-level-or-nested `for` loops (e.g. the prior list)."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            try:
                out.append(ast.literal_eval(node.iter))
            except Exception:
                pass
    return out


M: dict[str, str] = {}


def put(name, latex):
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(name)
    M[name] = str(latex)


def num(v, sig=3):
    v = float(v)
    if v == 0:
        return "0"
    e = math.floor(math.log10(abs(v)))
    if -2 <= e < 4:
        s = f"{v:.{max(sig - 1 - e, 0)}f}"
        return s.rstrip("0").rstrip(".") if "." in s else s
    mant = v / 10 ** e
    ms = f"{mant:.{sig - 1}f}".rstrip("0").rstrip(".")
    return (rf"10^{{{e}}}" if ms == "1" else rf"{ms}\times10^{{{e}}}")


# ============================================================== Fig. 3 (identifiability)
env, tree = top_assignments(P1 / "inversion_identifiability.py")
T = env["TRUTH"]
put("nMIdT", f"{T['T']:.0f}"); put("nMIdP", num(T["P"] / 1e9)); put("nMIdD", num(T["d"] * 1e3))
fo = env["f_obs"]
put("nMIdNf", f"{fo.size}"); put("nMIdFmin", num(fo.min())); put("nMIdFmax", num(fo.max()))
put("nMIdSigPct", num(100 * env["sig_log"])); put("nMIdSigMTwoPct", num(100 * env["sig_m2"]))
put("nMIdFMTwo", num(env["F_M2"]))
seeds = [a[0] for a, _ in call_kwargs(tree, "default_rng") if a and a[0] is not None]
put("nMIdSeed", f"{seeds[0]}")
tg = env["TAU_GRID"]
put("nMIdTauMin", num(tg["tau_min"])); put("nMIdTauMax", num(tg["tau_max"])); put("nMIdNtau", f"{tg['n_modes']}")
sm = env["SMOOTH"]
for tag, v in zip(("Weak", "Mid", "Strong"), sm):
    put(f"nMIdSmooth{tag}", num(v))
put("nMIdNboot", f"{env['n_boot']}")
ntaus = [kw.get("ntau") for _, kw in call_kwargs(tree, "eburgers_vbrc") if "ntau" in kw]
put("nMIdNtauVBR", f"{ntaus[0]}")
Tg, dg = env["Tg"], env["dg"]
put("nMIdTmin", f"{Tg.min():.0f}"); put("nMIdTmax", f"{Tg.max():.0f}"); put("nMIdNT", f"{Tg.size}")
put("nMIdDT", f"{Tg[1] - Tg[0]:.0f}")
put("nMIdDmin", num(dg.min() * 1e3)); put("nMIdDmax", num(dg.max() * 1e3)); put("nMIdNd", f"{dg.size}")
priors = [x for x in for_literals(tree) if isinstance(x, tuple) and x and isinstance(x[0], tuple)
          and isinstance(x[0][0], str) and "mm" in x[0][0]]
edges = [x for x in for_literals(tree) if isinstance(x, tuple) and x and isinstance(x[0], tuple)
         and isinstance(x[0][0], str) and "T=" in x[0][0]]
pri = sorted([p[1] for p in priors[0]], key=lambda r: r[1] / r[0])
for tag, (lo, hi) in zip(("Narrow", "Seis", "Wide"), pri):
    put(f"nMIdPrior{tag}Lo", num(lo * 1e3)); put(f"nMIdPrior{tag}Hi", num(hi * 1e3))
for tag, (lab, (Te, de)) in zip(("One", "Two"), edges[0]):
    put(f"nMIdEdge{tag}T", f"{Te:.0f}"); put(f"nMIdEdge{tag}D", num(de * 1e3))
js = json.loads((ROOT / "build" / "inversion_identifiability.json").read_text())
win = js["sensitivity_window_s"]
put("nMIdWinLo", num(win[0], 2)); put("nMIdWinHi", num(win[1], 2))
chis = [v["chi2_per_datum"] for v in js["form_by_smoothing"].values()]
put("nMIdChiMin", num(min(chis), 1)); put("nMIdChiMax", num(max(chis), 1))
# fit_admissible_spectrum internals
src = inspect.getsource(learned.fit_admissible_spectrum)
put("nMFitMaxNfev", re.search(r"max_nfev=(\d+)", src).group(1))
put("nMFitInitScale", re.search(r"p0 = np.concatenate\(\[([\d.]+) \* rng", src).group(1))
put("nMFitInitS", re.search(r"\[(-?[\d.]+)\]\]\)", src).group(1))

# ============================================================== Fig. 6c (PREM / QL6)
C = CFG["real_data"]
put("nMRdP", num(C["P"] / 1e9)); put("nMRdDepth", f"{C['depth_km']:.0f}")
put("nMRdFmin", num(C["f_band"][0])); put("nMRdFmax", num(C["f_band"][1])); put("nMRdNf", f"{C['n_f']}")
put("nMRdQprem", f"{C['Q_PREM']:.0f}"); put("nMRdQqlsix", f"{C['Q_QL6']:.0f}")
put("nMRdSig", num(C["sig_lnQ"])); put("nMRdDmin", num(C["d_prior_mm"][0])); put("nMRdDmax", num(C["d_prior_mm"][1]))
put("nMRdTmin", f"{C['T_grid'][0]:.0f}"); put("nMRdTstep", f"{C['T_grid'][2]:.0f}")
put("nMRdTsol", f"{C['T_solidus']:.0f}")
envq, treeq = top_assignments(P1 / "inversion_ql6_prem.py", extra=dict(C=C))
put("nMRdNd", f"{envq['dg'].size}"); put("nMRdNT", f"{envq['Tg'].size}")
nt_q = [kw["ntau"] for _, kw in call_kwargs(treeq, "OlivineJF10") if "ntau" in kw]
put("nMRdNtau", f"{nt_q[0]}")
fref = math.sqrt(C["f_band"][0] * C["f_band"][1])
put("nMRdFref", num(fref, 2))
brq = [a for a, _ in call_kwargs(treeq, "brentq")]
put("nMRdBrentLo", f"{brq[0][1]:.0f}" if len(brq[0]) > 1 and brq[0][1] else "1300")
put("nMRdBrentHi", f"{brq[0][2]:.0f}" if len(brq[0]) > 2 and brq[0][2] else "2100")

# ============================================================== Fig. 7 (thermometry)
envt, treet = top_assignments(P1 / "thermometry_joint.py")
put("nMThT", f"{envt['T0']:.0f}"); put("nMThP", num(envt["P"] / 1e9)); put("nMThD", num(envt["d0"] * 1e3))
put("nMThF", num(envt["f"])); put("nMThNtau", f"{envt['NT']}")
Tgt, dgt = envt["Tg"], envt["dg"]
put("nMThTmin", f"{Tgt.min():.0f}"); put("nMThTmax", f"{Tgt.max():.0f}"); put("nMThDT", f"{Tgt[1] - Tgt[0]:.0f}")
put("nMThDmin", num(dgt.min() * 1e3)); put("nMThDmax", num(dgt.max() * 1e3)); put("nMThNd", f"{dgt.size}")
put("nMThPerDecade", f"{(dgt.size - 1) / math.log10(dgt.max() / dgt.min()):.0f}")
pri_t = sorted(envt["PRIORS"].values(), key=lambda r: r[1] / r[0])
for tag, (lo, hi) in zip(("Narrow", "Seis", "Wide"), pri_t):
    put(f"nMThPrior{tag}Lo", num(lo * 1e3)); put(f"nMThPrior{tag}Hi", num(hi * 1e3))
# sigma levels of the cases dict (sig_lnV / sig_lnQ keywords)
sigV, sigQ = set(), set()
for node in ast.walk(treet):
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "dict":
        for k in node.keywords:
            if k.arg == "sig_lnV":
                sigV.add(ast.literal_eval(k.value))
            if k.arg == "sig_lnQ":
                sigQ.add(ast.literal_eval(k.value))
sigV, sigQ = sorted(sigV), sorted(sigQ)
put("nMThSigVlo", num(100 * sigV[0])); put("nMThSigVhi", num(100 * sigV[1]))
put("nMThSigQlo", num(100 * sigQ[0])); put("nMThSigQhi", num(100 * sigQ[1]))
dfix = sorted({a[2] for a, _ in call_kwargs(treet, "T_fix") if len(a) > 2 and isinstance(a[2], float)})
put("nMThRidgeDlo", num(dfix[0] * 1e3)); put("nMThRidgeDhi", num(dfix[-1] * 1e3))
put("nMThGUpct", "0.5"); put("nMThRhoPct", "1")          # stated in the script's bias_model keys
if not ('"V, G_U +0.5%"' in (P1 / "thermometry_joint.py").read_text()
        and '"V, rho +1%"' in (P1 / "thermometry_joint.py").read_text()):
    raise SystemExit("thermometry_joint.py bias perturbations changed: update nMThGUpct / nMThRhoPct")
sig_d = inspect.signature(th.density).parameters
put("nMRhoZero", f"{sig_d['rho0'].default:.0f}"); put("nMRhoAlpha", num(sig_d["alpha_th"].default))
put("nMRhoKT", num(sig_d["K_T"].default / 1e9))
put("nMGUzero", num(vr.GU0_OL / 1e9)); put("nMGUdT", num(vr.DGDT / 1e6)); put("nMGUdP", num(vr.DGDP))


# fixed grain sizes and frequency used for the point temperatures
comp = [ast.literal_eval(g.iter) for n in ast.walk(treeq) if isinstance(n, ast.DictComp)
        for g in n.generators if isinstance(g.iter, ast.Tuple)]
put("nMRdDfixLo", f"{min(comp[0])}"); put("nMRdDfixHi", f"{max(comp[0])}")
d_peak = [a[0] for a, _ in call_kwargs(treeq, "T_at") if a and isinstance(a[0], float)]
put("nMRdDpeak", num(d_peak[0] * 1e3))
ff_bias = [kw["ff"] for _, kw in call_kwargs(treet, "T_fix") if "ff" in kw]
put("nMThFbias", num(ff_bias[0]))
put("nMTstp", f"{vr.T_STP:.0f}")

# ============================================================== JF10 bg_only reference parameters (Table S2)
p = vr.JF10["bg_only"]
put("nMJfTR", f"{p['TR']:.0f}"); put("nMJfPR", num(p["PR"] / 1e9)); put("nMJfDR", num(p["dR"]))
put("nMJfTauL", num(p["Tau_LR"])); put("nMJfTauH", num(p["Tau_HR"]))
put("nMJfTauMlog", num(math.log10(p["Tau_MR"]))); put("nMJfDeltaB", num(p["DeltaB"]))
put("nMJfMv", num(p["m_v"]))

# ============================================================== check_bipotential defaults
sig_b = inspect.signature(bp.check_bipotential).parameters
put("nMBipN", f"{sig_b['n'].default}"); put("nMBipNgraph", f"{sig_b['n_graph'].default}")

L = ["% AUTO-GENERATED by repro/paper1/si_methods_numbers.py -- do not edit."]
L += [rf"\newcommand{{\{k}}}{{\ensuremath{{{v}}}}}" for k, v in M.items()]
(ROOT / "build" / "p1_si_methods.tex").write_text("\n".join(L) + "\n")
(ROOT / "build" / "p1_si_methods.json").write_text(json.dumps(M, indent=1))
print("\n".join(f"{k} = {v}" for k, v in M.items()))
