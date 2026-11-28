# gsmq tutorials — a starting place for students

Six short, executed Jupyter notebooks that take you from two scalar functions to the results in both papers.
Each one runs in well under a minute, stores its figures (so you can read it on GitHub before running anything), and
ends with **Try it** exercises. Work through them in order.

| # | Notebook | You will learn | Paper |
|---|---|---|---|
| 1 | [From two potentials to Q](01_two_potentials_to_Q.ipynb) | write Ψ and 𝒟 for a standard linear solid, derive K, H, B symbolically, solve the eigenproblem, read out Q, relaxation, creep and the hysteresis-loop meaning of Q | Paper 1 §2 |
| 2 | [The classical models as GSMs](02_classical_models.ipynb) | Maxwell, Kelvin–Voigt, SLS, Burgers, Andrade on one set of axes; the Kramers–Kronig sum rule; relaxation vs creep (Gibbs dual); turning a published spectrum back into potentials | Paper 1 §2–3, SI S5 |
| 3 | [Olivine: Q, temperature and grain size](03_olivine_and_temperature.ipynb) | the Jackson–Faul olivine model; why hotter and finer-grained look alike; a Bayesian temperature estimate from Q and V_S | Paper 1 §5 |
| 4 | [Nonlinear models and exact tangents](04_nonlinear_and_tangents.ipynb) | power-law creep, dislocation back stress, the automatic tangent (`gsmq.linearise`) checked against the nonlinear model; write your own nonlinear model | Paper 1 §3.3, SI S5 |
| 5 | [Bulk attenuation and the Q_P partition](05_bulk_and_partition.ipynb) | a fluid-flow bulk mechanism as a GSM; the exact split of P-wave loss into bulk and shear | Paper 2 §2, §6 |
| 6 | [Inverting Q(f)](06_synthetic_inversion.ipynb) | noisy synthetic data → admissible spectrum; what the data decide and what the regulariser decides | Paper 1 synthetic inversion |

**Running them.** From the repository root, with the project environment active: `jupyter lab tutorials/`. The notebooks add the
repository to `sys.path`, so no installation is needed. Requirements: numpy, scipy, sympy, mpmath, matplotlib.

**Editing them.** The notebooks are generated from `build_tutorials.py` so they cannot drift from the code:
edit the cells there, then run `python tutorials/build_tutorials.py` to rebuild and re-execute. `tests/test_tutorials.py`
runs every notebook as part of the test suite.

**After the tutorials:** `demos/` (a runnable script for every model and paper figure, see `demos/README.md`),
`docs/models/` (one page per model: potentials, GSM status, worked example, checks), `docs/notation.md`, and the papers.
