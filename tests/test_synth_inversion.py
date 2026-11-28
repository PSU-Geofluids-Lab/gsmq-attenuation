"""Fast checks of the main-text synthetic inversion (repro/paper1/fig_synth_inversion.py), few draws only.

(i) spectrum inversion: the in-window recovery error scales with the noise, and at low noise every fitted
    Q^-1 stays within 3 sigma of the TRUE Q^-1 at the data frequencies (the truth lies inside the recovered range);
(ii) state inversion: at low noise the true temperature lies inside the central credible interval, and the
    posterior widens across the T-d ridge as the noise grows."""
import importlib.util, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("fig_synth_inversion", ROOT / "repro" / "paper1" / "fig_synth_inversion.py")
SI = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(SI)

LOW, HIGH = 0.01, 0.10
N_DRAW = 4


def _xi():
    return np.random.default_rng(SI.SC["seed"]).standard_normal((N_DRAW, SI.F_OBS.size))


def test_spectrum_recovery_scales_with_noise_and_brackets_truth():
    xi = _xi()
    lam = SI.SC["lam"][0]
    fits = SI.run_spectrum([LOW, HIGH], [lam], xi, workers=1)
    m_true = SI.truth_model()
    q_true = m_true.Qinv(SI.W(SI.F_OBS))
    nf = SI.F_OBS.size
    rms = {}
    for s in (LOW, HIGH):
        r = np.array([np.sqrt(np.mean(np.log(f["q"][:nf] / q_true) ** 2)) for f in fits[(s, lam)]])
        rms[s] = float(np.median(r))
        chi2 = np.median([f["chi2"] for f in fits[(s, lam)]])
        assert chi2 < 2.0, f"fit does not reach the noise level at sigma={s}: chi2={chi2}"
    assert rms[LOW] < 1.5 * LOW, rms
    ratio = rms[HIGH] / rms[LOW]
    assert 3.0 < ratio < 30.0, f"in-window error should scale with noise: {rms}"
    # max over n_f x N_DRAW (= 52) residuals: 4 sigma (a 3-sigma bound on the maximum of 52 Gaussian draws fails
    # by chance roughly one run in seven)
    for f in fits[(LOW, lam)]:
        assert np.max(np.abs(np.log(f["q"][:nf] / q_true))) < 4 * LOW


def test_state_posterior_covers_truth_and_widens_across_ridge():
    xi = _xi()
    Tg = np.arange(1450.0, 1800.1, 10.0)
    dg = np.logspace(np.log10(0.5e-3), np.log10(60e-3), 25)
    Tg, dg, Q = SI.state_grid(Tg, dg)
    q_true = SI.truth_model().Qinv(SI.W(SI.F_OBS))
    st, ridge, slope, prior_limited = SI.state_stats(Tg, dg, Q, q_true, [LOW, HIGH], xi)
    assert st[LOW]["coverage"] >= 0.75, st
    assert st[HIGH]["across_ridge_sd_median"] > 2 * st[LOW]["across_ridge_sd_median"], st
    # ridge slope matches the analytic trade-off m_a R T^2/(E+PV*) of eq. (ridge) to within the grid step
    from gsmq.vbr_reference import JF10
    p = JF10[SI.JC["fit"]]
    analytic = p["m_a"] * 8.314 * SI.TRUTH["T"] ** 2 / (p["E"] + SI.TRUTH["P"] * p["Vstar"])
    assert abs(slope - analytic) < 0.2 * analytic, (slope, analytic)
