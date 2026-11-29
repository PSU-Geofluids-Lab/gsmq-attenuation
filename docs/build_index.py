"""Write docs/index.html, the landing page of the documentation, from the indexes the repository already keeps:
docs/index.md (documents and model groups), docs/models/*.md (titles and figures), demos/README.md (the demo table)
and tutorials/README.md (the notebooks). Links to Markdown, notebooks and scripts point to the GitHub-rendered files
(repository URL from pyproject.toml); figures are relative, so the page works from GitHub Pages (source: /docs) and
from a local checkout. Rerun after editing any of those indexes:

    python docs/build_index.py            # write docs/index.html
    python docs/build_index.py --check    # exit 1 if docs/index.html is out of date (used by the tests)
"""
from __future__ import annotations

import html
import posixpath
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "index.html"
REPO = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["urls"]["Source"].rstrip("/")
BLOB = REPO + "/blob/main/"


def repo_path(link: str, src: str) -> str:
    """Repository-relative path of a link written in file `src` (both relative to the repository root)."""
    path, _, frag = link.partition("#")
    p = posixpath.normpath(posixpath.join(posixpath.dirname(src), path))
    return p + ("#" + frag if frag else "")


def href(link: str, src: str) -> str:
    if re.match(r"https?://", link):
        return link
    return BLOB + repo_path(link, src)


TEX = {r"\tau": "τ", r"\omega": "ω", r"\mu": "μ", r"\eta": "η", r"\partial": "∂", r"\gamma": "γ",
       r"\epsilon": "ε", r"\varepsilon": "ε", r"\Delta": "Δ", r"\pi": "π", r"\beta": "β", r"\zeta": "ζ",
       r"\alpha": "α", r"\sigma": "σ", r"\phi": "φ", r"\lambda": "λ", r"\psi": "ψ", r"\Psi": "Ψ",
       r"\Phi": "Φ", r"\Upsilon": "Υ",
       r"\leftrightarrow": "↔", r"\ge": "≥", r"\le": "≤", r"\lvert": "|", r"\rvert": "|", r"\ln": "ln",
       r"\,": " ", r"\times": "×", r"\approx": "≈", r"\infty": "∞", r"\sim": "~"}


def tex(m: str) -> str:
    """The small set of inline LaTeX used in the indexes, as HTML (no MathJax, so the page works offline)."""
    m = re.sub(r"\\mathbf\s*\{?([A-Za-z])\}?", r"<b>\1</b>", m)
    m = re.sub(r"\\mathcal\s*\{?D\}?", "𝒟", m)                           # dissipation rate (potential: \Phi)
    m = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", m)
    m = re.sub(r"\\dot\s*\{?W\}?", "Ẇ", m)
    m = re.sub(r"\\lvert\s*", "|", m)
    for k in sorted(TEX, key=len, reverse=True):
        stop = r"(?![A-Za-z])" if k[1:].isalpha() else ""          # \tau must not match \tauX; \, may precede a letter
        m = re.sub(re.escape(k) + stop, TEX[k], m)
    m = re.sub(r"\^\{([^}]*)\}", lambda g: "<sup>" + g.group(1).replace("-", "−") + "</sup>", m)
    m = re.sub(r"\^(.)", r"<sup>\1</sup>", m)
    m = re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", m)
    m = re.sub(r"_(.)", r"<sub>\1</sub>", m)
    return f'<span class="m">{m.replace("{", "").replace("}", "")}</span>'


def inline(md: str, src: str) -> str:
    """Inline Markdown (code, bold, links, simple $...$ maths) to HTML."""
    parts = re.split(r"(`[^`]*`|\[[^\]]*\]\([^)]*\))", md)
    out = []
    for p in parts:
        if p.startswith("`") and p.endswith("`") and len(p) > 1:
            out.append(f"<code>{html.escape(p[1:-1])}</code>")
        elif re.fullmatch(r"\[[^\]]*\]\([^)]*\)", p or "x"):
            text, link = re.fullmatch(r"\[([^\]]*)\]\(([^)]*)\)", p).groups()
            out.append(f'<a href="{html.escape(href(link, src))}">{inline(text, src)}</a>')
        else:
            t = html.escape(p, quote=False)
            t = re.sub(r"\$([^$]+)\$", lambda g: tex(g.group(1)), t)
            out.append(re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t))
    return "".join(out)


def table_rows(md_text: str):
    """Data rows of every Markdown table in `md_text`, as lists of cell strings."""
    for line in md_text.splitlines():
        s = line.strip()
        if s.startswith("|") and not re.fullmatch(r"\|[\s:|-]+\|", s):
            cells = [c.strip() for c in s.strip("|").split("|")]
            yield cells


def section(md_text: str, heading: str) -> str:
    m = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", md_text, re.S | re.M)
    return m.group(1) if m else ""


# ---------------------------------------------------------------------------------------------------- sources
DOCS_MD = "docs/index.md"
doc_index = (ROOT / DOCS_MD).read_text()


def doc_rows(heading):
    rows = []
    for cells in table_rows(section(doc_index, heading)):
        if cells[0] in ("Document",) or len(cells) < 2:
            continue
        m = re.fullmatch(r"\[`?([^\]`]*)`?\]\(([^)]*)\)(.*)", cells[0])
        rows.append((cells[0], cells[1]) if m is None else (cells[0], cells[1]))
    return rows


def model_groups():
    groups = []
    for line in section(doc_index, "Model pages").splitlines():
        m = re.match(r"([^:\[]+):\s*(.*)", line.strip())
        if not m:
            continue
        links = re.findall(r"\[([^\]]+)\]\(([^)]+)\)", m.group(2))
        groups.append((m.group(1).strip(), [(t, repo_path(l, DOCS_MD)) for t, l in links]))
    return groups


def model_card(name, path):
    text = (ROOT / path).read_text()
    title = re.search(r"^# (.+)$", text, re.M).group(1).strip()
    img = re.search(r"!\[[^\]]*\]\(([^)]+\.png)\)", text)
    thumb = ""
    if img:
        rel = posixpath.relpath(repo_path(img.group(1), path), "docs")
        thumb = f'<img src="{html.escape(rel)}" alt="Figure from the {html.escape(name)} page" loading="lazy">'
    sub = "" if title.lower() == name.lower() else f'<span class="cs">{inline(title, path)}</span>'
    return f'<a class="card" href="{html.escape(BLOB + path)}">{thumb}<span class="ct">{html.escape(name)}</span>{sub}</a>'


def demo_rows():
    rows = []
    src = "demos/README.md"
    for cells in table_rows((ROOT / src).read_text()):
        m = re.fullmatch(r"`(\d\d_[A-Za-z0-9_]+\.py)`", cells[0])
        if m:
            rows.append((m.group(1), cells[1], cells[2] if len(cells) > 2 else ""))
    return rows


SLIDES = "docs/slides/gsmq_concepts.tex"
SLIDE_THUMBS = (3, 8, 13, 20)       # pages shown on the landing page; docs/slides/thumbs/slideNN.png (make slides)


def slide_cards():
    tex = (ROOT / SLIDES).read_text()
    titles = re.findall(r"\\begin\{frame\}(?:\[[^\]]*\])?(?:\{([^}]*)\})?", tex)
    cards = []
    for n in SLIDE_THUMBS:
        title = re.sub(r"\\texttt\{([^}]*)\}", r"\1", titles[n - 1])
        cards.append(f'<a class="card slide" href="slides/gsmq_concepts.pdf#page={n}"><img src="slides/thumbs/'
                     f'slide{n:02d}.png" alt="Slide {n}: {html.escape(title)}" loading="lazy">'
                     f'<span class="ct">{html.escape(title)}</span><span class="cs">slide {n} of {len(titles)}</span></a>')
    return len(titles), "\n".join(cards)


def tutorial_rows():
    rows = []
    src = "tutorials/README.md"
    for cells in table_rows((ROOT / src).read_text()):
        m = re.fullmatch(r"\[([^\]]+)\]\(([^)]+\.ipynb)\)", cells[1]) if len(cells) > 1 else None
        if m:
            rows.append((cells[0], m.group(1), repo_path(m.group(2), src), cells[2], cells[3] if len(cells) > 3 else ""))
    return rows


# ---------------------------------------------------------------------------------------------------- page
CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1f;--mut:#5b5b60;--line:#e2e2e0;--card:#ffffff;--acc:#1f5fa8;--on:#ffffff;--code:#f2f2ef}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--fg:#ececec;--mut:#a3a3aa;--line:#2c2c31;--card:#1c1c20;
--acc:#7fb0ea;--on:#0d1b2a;--code:#202026}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Liberation Sans",Arial,sans-serif}
main,header .in,footer{max-width:1120px;margin:0 auto;padding:0 24px}
header{border-bottom:1px solid var(--line);padding:40px 0 24px}h1{font-size:2rem;margin:0 0 6px}
.tag{color:var(--mut);margin:0 0 18px;max-width:780px}
nav a{display:inline-block;margin:0 8px 8px 0;padding:6px 12px;border:1px solid var(--line);border-radius:6px;
color:var(--fg);text-decoration:none;background:var(--card)}nav a.pri{background:var(--acc);border-color:var(--acc);color:var(--on)}
h2{font-size:1.35rem;margin:44px 0 10px;padding-top:6px}h3{font-size:1.05rem;margin:22px 0 8px}
p,li{max-width:860px}a{color:var(--acc)}code{background:var(--code);padding:1px 5px;border-radius:4px;font-size:.88em}
pre{background:var(--code);padding:12px 14px;border-radius:6px;overflow-x:auto;font-size:.86em;line-height:1.45}
pre code{background:none;padding:0}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:14px}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px}
.card,.box{background:var(--card);border:1px solid var(--line);border-radius:8px}
.card{display:flex;flex-direction:column;text-decoration:none;color:var(--fg);overflow:hidden}
.card img{width:100%;height:140px;object-fit:contain;background:#fff;border-bottom:1px solid var(--line)}
.card.slide img{height:auto;aspect-ratio:16/9;object-fit:cover}
.ct{font-weight:600;padding:10px 12px 2px}.cs{color:var(--mut);font-size:.86em;padding:0 12px 12px}
.box{padding:16px 18px}.box h3{margin-top:0}.m{font-family:"STIX Two Text","Cambria Math","Times New Roman",serif;
font-style:italic;white-space:nowrap}.m b{font-style:normal}
table{border-collapse:collapse;width:100%;font-size:.92em}th,td{text-align:left;vertical-align:top;padding:7px 8px;
border-bottom:1px solid var(--line)}th{color:var(--mut);font-weight:600}td.nw{white-space:nowrap}
.wrap{overflow-x:auto}
footer{border-top:1px solid var(--line);margin-top:56px;padding:20px 24px 40px;color:var(--mut);font-size:.9em}
"""


Q_CSV = "period_s,Q,sigma_lnQ\n20,85,0.15\n40,80,0.15\n80,72,0.20\n"
TS_CSV = "time_s,strain,stress_MPa\n0.0,0.0,1.0\n10.0,1.9e-5,1.0\n20.0,2.4e-5,1.0\n"


def build() -> str:
    src = "README.md"
    readme = (ROOT / src).read_text()
    intro = re.search(r"^`gsmq` computes(.*?)\n\n", readme, re.S | re.M).group(0).strip()
    n_slides, cards = slide_cards()
    parts = [f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>gsmq: seismic attenuation from two thermodynamic potentials</title>
<meta name="description" content="Documentation, GUI, tutorials and runnable examples for the gsmq Python package.">
<style>{CSS}</style>
</head><body>
<!-- AUTO-GENERATED by docs/build_index.py; edit the indexes it reads, then rerun it. -->
<header><div class="in">
<h1>gsmq</h1>
<p class="tag">{inline(intro, src)}</p>
<nav><a class="pri" href="#install">Install</a><a class="pri" href="#gui">Fit your data (GUI)</a>
<a href="#slides">Concepts (slides)</a><a href="#tutorials">Tutorials</a><a href="#models">Models</a><a href="#demos">Examples</a><a href="#docs">Documents</a>
<a href="#papers">Reproduce the papers</a><a href="{REPO}">Source on GitHub</a></nav>
</div></header><main>

<h2 id="install">Install and run</h2>
<pre><code>git clone {REPO}.git
cd {REPO.rsplit('/', 1)[1]}
conda env create -f environment.yml &amp;&amp; conda activate gsmq
# or, in any Python &gt;= 3.11:  pip install -e ".[figures,test,gui]"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # single-threaded BLAS is fastest here
make test     # full test suite
make demos    # run every example below
gsmq-gui      # the browser GUI</code></pre>

<h2 id="gui">Fit your own data in the GUI</h2>
<p>Start it with <code>gsmq-gui</code> (after <code>pip install -e ".[gui]"</code>); it opens in the browser. Each fit
returns an admissible pair of potentials, the relaxation spectrum, every response function (Q⁻¹(f), modulus dispersion,
relaxation and creep), what the data identify, an ensemble that shows where the data stop constraining the
spectrum, and JSON/CSV downloads. Each tab also has worked examples with a known answer and a button that downloads
them in the upload format. Details: <a href="{BLOB}docs/fitting.md">fitting the potentials to data</a>.</p>
<div class="two">
<div class="box"><h3>Q data directly (tab 3, “Fit Q(f) data”)</h3>
<p>Upload a CSV with frequency <em>or</em> period and Q⁻¹ <em>or</em> Q; optionally the s.d. of ln Q⁻¹,
and the storage modulus or the phase velocity (with a line <code># rho_kg_m3 = 3300</code>) to make the moduli
absolute. Columns named like this are recognised without any clicks; any other names can be assigned in the app.</p>
<pre><code>{html.escape(Q_CSV)}</code></pre>
<p>Q⁻¹ alone fixes the relaxation strengths relative to the unrelaxed modulus inside the observed band.</p></div>
<div class="box"><h3>Stress–strain time series (tab 2, “Fit a stress–strain record”)</h3>
<p>Upload a CSV with time, strain and stress (creep, relaxation, forced oscillation or any loading history).
Units are read from the column names (s, min, h; strain, per cent, microstrain; Pa, kPa, MPa, GPa) and can be
changed; the app proposes strain or stress control from the record.</p>
<pre><code>{html.escape(TS_CSV)}</code></pre>
<p>The same fits from Python: <code>gsmq.fit.fit_frequency</code>, <code>fit_stress_controlled</code>,
<code>fit_strain_controlled</code> (examples 41 and 42).</p></div>
</div>

<h2 id="slides">Concepts and method in slides</h2>
<p>A {n_slides}-slide introduction to the framework: the two potentials, the relaxation equation and its normal modes,
admissibility, the response functions of one spectrum, published models as generalized Burgers chains, fitting the
potentials to data, and attenuation in bulk (volumetric) deformation. It covers the method only, with small illustrative models:
<a href="slides/gsmq_concepts.pdf">open the slides (PDF)</a>; source and rebuild in
<a href="{BLOB}docs/slides/README.md">docs/slides</a>.</p>
<div class="grid">
{cards}
</div>

<h2 id="tutorials">Tutorials</h2>
<p>Six executed notebooks, readable on GitHub before running anything; start here.</p>
<div class="wrap"><table><tr><th>#</th><th>Notebook</th><th>You will learn</th><th>Paper</th></tr>"""]
    for num, title, path, learn, paper in tutorial_rows():
        parts.append(f'<tr><td>{html.escape(num)}</td><td><a href="{BLOB + path}">{inline(title, path)}</a></td>'
                     f'<td>{inline(learn, "tutorials/README.md")}</td><td>{inline(paper, "tutorials/README.md")}</td></tr>')
    parts.append(f'</table></div>\n\n<h2 id="models">Model catalogue</h2>\n<p>One page per model: its two potentials, '
                 f'GSM status, a worked example and the checks (<a href="{BLOB}docs/models/index.md">full catalogue '
                 f'table</a>).</p>')
    for group, models in model_groups():
        parts.append(f"<h3>{html.escape(group)}</h3>\n<div class=\"grid\">")
        parts += [model_card(name, path) for name, path in models]
        parts.append("</div>")
    parts.append('\n<h2 id="demos">Examples (runnable scripts)</h2>\n<p>Each runs in seconds from the repository '
                 'root, <code>python demos/NN_name.py</code>, and writes its figure to <code>demos/figs/</code>; '
                 f'<code>make demos</code> runs them all (<a href="{BLOB}demos/README.md">details</a>).</p>\n'
                 '<div class="wrap"><table><tr><th>Script</th><th>What it shows</th></tr>')
    for name, what, _models in demo_rows():
        parts.append(f'<tr><td class="nw"><a href="{BLOB}demos/{name}">{name[:-3]}</a></td><td>{inline(what, "demos/README.md")}'
                     f'</td></tr>')
    parts.append('</table></div>\n\n<h2 id="docs">Documents</h2>\n<div class="wrap"><table><tr><th>Document</th>'
                 '<th>What it is</th></tr>')
    seen = set()
    for heading in ("Start here", "Theory"):
        for first, desc in doc_rows(heading):
            m = re.fullmatch(r"\[`?([^\]`]*)`?\]\(([^)]*)\)(.*)", first)
            if m and m.group(2) in seen:
                continue
            if m:
                seen.add(m.group(2))
                cell = (f'<a href="{html.escape(href(m.group(2), DOCS_MD))}">'
                        f'{html.escape(repo_path(m.group(2), DOCS_MD))}</a>')
                cell += inline(m.group(3), DOCS_MD)
            else:
                cell = inline(first, DOCS_MD)
            parts.append(f"<tr><td>{cell}</td><td>{inline(desc, DOCS_MD)}</td></tr>")
    parts.append(f"""</table></div>

<h2 id="papers">Reproduce the papers</h2>
<p>Every figure and every number quoted in the two companion papers is generated by the scripts in
<a href="{BLOB}repro">repro/</a> from one parameter file, <a href="{BLOB}config/params.toml">config/params.toml</a>,
and a snapshot test guards each number against drift.</p>
<pre><code>make figures numbers         # Paper 1 figures and numbers -&gt; build/
make paper2-numbers          # Paper 2 figures, numbers and Table S1 -&gt; build/</code></pre>
</main>
<footer>MIT licence. Cite the software with <a href="{BLOB}CITATION.cff">CITATION.cff</a>. Source, issues and
releases: <a href="{REPO}">{REPO.replace('https://', '')}</a>. This page is generated by
<code>docs/build_index.py</code>.</footer>
</body></html>
""")
    return "\n".join(parts)


def main(argv):
    page = build()
    if "--check" in argv:
        current = OUT.read_text() if OUT.exists() else ""
        if current != page:
            print("docs/index.html is out of date: run python docs/build_index.py")
            return 1
        print("docs/index.html is up to date")
        return 0
    OUT.write_text(page)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(page) // 1024} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
