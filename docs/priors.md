# Physical priors enforced by the tests

Every result of `gsmq` must satisfy the constraints below. Each has an identifier used in the test headers, a
statement, and the tests that enforce it. The equations are those of Paper I (framework and shear deformation) and Paper II
(bulk attenuation in fluid- and melt-bearing rock) and their Supporting Information; notation is in [`notation.md`](notation.md).

## Thermodynamic admissibility

| ID | Statement | Enforced by |
|---|---|---|
| P-SPD-1 | `K` symmetric positive definite (free energy bounded below; real, positive relaxation rates) | `test_sum_rule_and_properties.py` |
| P-SPD-2 | `H` symmetric positive definite (non-negative dissipation) | `test_sum_rule_and_properties.py` |
| P-PASS-1 | Passivity: M''(w) >= 0 for w >= 0 | `test_sum_rule_and_properties.py` |
| P-DISS-1 | Every modal strength Delta_n = (v_n^T B)^2 / lambda_n >= 0 | `test_sum_rule_and_properties.py` |
| P-SUM-1 | Sum rule: sum_n Delta_n = B^T K^-1 B = C_u - C_r, to round-off for any number of modes | `test_sum_rule_and_properties.py`, `test_convergence_symmetry.py`, `test_solver_range.py` |

## Limiting cases

| ID | Statement | Enforced by |
|---|---|---|
| P-LIM-MAXWELL | One Maxwell mode: Q^-1 = 1/(w tau), C_r = 0 | `test_limiting_cases.py` |
| P-LIM-SLS | Standard linear solid: peak Q^-1 = Delta / (2 sqrt(C_r C_u)) at w = 1/sqrt(tau_relax tau_creep) | `test_limiting_cases.py` |
| P-LIM-BURGERS | Generalized eigenproblem reproduces the analytic Burgers modulus | `test_limiting_cases.py` |
| P-LIM-OMEGA | w -> 0: M -> C_r and Q^-1 -> 0 (solid); w -> infinity: M -> C_u and Q^-1 -> 0 | `test_limiting_cases.py` |
| P-LIM-ANDRADE | A discretized Andrade spectrum approaches the continuum slope Q^-1 ~ w^-alpha | `test_convergence_symmetry.py` |

## Signs and monotonicity

| ID | Statement | Enforced by |
|---|---|---|
| P-POS-1 | Q^-1(w) >= 0 and M'(w) > 0 everywhere | `test_sum_rule_and_properties.py` |
| P-POS-2 | tau_n > 0, lambda_n > 0 | `test_sum_rule_and_properties.py` |
| P-MONO-T | Q^-1 at fixed frequency increases with temperature for a thermally activated band (seismic frequencies; at periods of a year and longer the band edge can reverse this, see Paper I) | `test_sum_rule_and_properties.py` |
| P-MONO-PHI | The mush relaxation budget is non-monotonic in melt fraction, with an interior maximum (a regression anchor, not a bound) | `test_sum_rule_and_properties.py`, `test_regression.py` |

## Numerics

| ID | Statement | Enforced by |
|---|---|---|
| P-NUM-CONV | Time-domain integration agrees with the spectral (frequency-domain) method; discretized spectra converge with the number of modes; the relaxation spectrum of a Burgers chain is exact for any span (90-digit reference to 35 decades) and every chain model builds over its full parameter range | `test_readouts.py`, `test_fit.py`, `test_energy_route.py`, `test_convergence_symmetry.py`, `test_solver_range.py` |

Benchmarks for bulk deformation (Gassmann and Biot-Gassmann, Wood and Hill, layered flow, patchy saturation, Biot) are the
B-series of the Paper II Supporting Information and are tested in `test_poro_bulk.py` and `test_bulk_mechanisms.py`.
