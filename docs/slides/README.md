# Slides: concepts, theory and method

`gsmq_concepts.pdf` is a 26-slide introduction to the framework behind `gsmq`: the two thermodynamic potentials,
the relaxation equation and its normal modes, why convexity makes a model admissible, the response functions of one spectrum,
how published models are built as generalized Burgers chains, how data are fitted, and attenuation in bulk
(volumetric) deformation. It shows
the method only; the results of the two companion papers are in the papers.

The plots are small illustrative models computed with `gsmq`; the diagrams are drawn in TikZ.

Rebuild (from the repository root; needs Fira Sans and Fira Mono, and a XeTeX engine such as tectonic):

```bash
make slides
# or, step by step:
python docs/slides/make_slide_figs.py              # docs/slides/figs/*.pdf
cd docs/slides && tectonic gsmq_concepts.tex       # docs/slides/gsmq_concepts.pdf
```
