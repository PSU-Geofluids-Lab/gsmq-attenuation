"""gsmq.composite: composite olivine creep (diffusion + back-stress glide + disGBS) with dislocation-density and
grain-size (wattmeter) evolution as one nonlinear GSM; its exact tangent and the hybrid with the JF10 band."""
import numpy as np
import pytest
import sympy as sp

from gsmq.composite import CompositeCreepGSM, calibrate_lambda_w, load_composite_params, piezometer_d
from gsmq.core import GSMModel

B = 3e6                                   # reference bias [Pa]


@pytest.fixture(scope="module")
def model():
    return CompositeCreepGSM()


@pytest.fixture(scope="module")
def tan(model):
    return model.tangent_full(B)


def test_parameters_come_from_params_toml(model):
    c = load_composite_params()
    assert model.T == c["T"] and model.P == c["P"] and model.lam_w == c["lambda_w"]
    assert 0.0 <= model.lam_w <= 1.0


def test_lambda_w_is_calibrated_to_the_olivine_piezometer():
    """lambda_w in params.toml is the least-squares fit (in ln d) of the model's steady wattmeter grain size to the
    Van der Wal et al. (1993) piezometer over 30-300 MPa at the laboratory (T, P): the configured value reproduces the
    piezometer within the misfit stated in the SI (rms 0.026, max 0.046 in log10 d), and is the optimum to rounding."""
    c = load_composite_params()
    # the piezometer as configured: 15000 um at 1 MPa, 36-40 um give 87-93 MPa (Bickert et al. 2023 check)
    assert piezometer_d(1e6) == pytest.approx(15000e-6)
    assert piezometer_d(93e6) * 1e6 == pytest.approx(36, abs=1) and piezometer_d(87e6) * 1e6 == pytest.approx(39, abs=1)
    m = CompositeCreepGSM(T=c["calib_T"], P=c["calib_P"])
    sig = np.logspace(np.log10(c["piezo_sig_range"][0]), np.log10(c["piezo_sig_range"][1]), c["calib_n"])
    r = np.log10([m.steady_state(s)["d"] for s in sig]) - np.log10(piezometer_d(sig))
    assert np.sqrt(np.mean(r ** 2)) < 0.027 and np.max(np.abs(r)) < 0.047
    cal = calibrate_lambda_w()
    assert c["lambda_w"] == pytest.approx(cal["lambda_w"], rel=5e-3)
    assert cal["rms"] < 0.027 and abs(cal["bias"]) < 1e-3          # least squares in ln d: mean residual ~ 0
    # a 10 per cent change of lambda_w worsens the fit (it is the minimum)
    for f in (0.9, 1.1):
        m2 = CompositeCreepGSM(T=c["calib_T"], P=c["calib_P"], lambda_w=f * cal["lambda_w"])
        r2 = np.log10([m2.steady_state(s)["d"] for s in sig]) - np.log10(piezometer_d(sig))
        assert np.mean(r2 ** 2) > np.mean(r ** 2)


def test_lambda_w_sensitivity_exponent_is_set_by_disgbs():
    """d_ss ~ lambda_w^(-1/(p+1-p_gbs)), not lambda_w^(-1/(p+1)): the dislocation-mediated work is carried by disGBS,
    whose rate scales as d^-p_gbs, so the wattmeter balance d^(p+1) ~ 1/(lambda sigma f_gbs(d)) shifts the exponent."""
    c = load_composite_params()
    lo, hi = CompositeCreepGSM(lambda_w=0.04), CompositeCreepGSM(lambda_w=0.4)
    for s in c["bias_list"]:
        k = -np.log(hi.steady_state(s)["d"] / lo.steady_state(s)["d"]) / np.log(10.0)
        assert k == pytest.approx(1 / (c["gg_p"] + 1 - c["gbs_p"]), rel=5e-3)
        assert abs(k - 1 / (c["gg_p"] + 1)) > 0.05


def test_rates_are_gradients_of_the_potentials(model):
    """eps_v_dot = sum of d Omega_k / d sigma; growth = d Omega_grow / d X_d at X_d = -dPsi/dd = c gamma / d^2."""
    S = model._sym
    sig, sr, d = S["sigma"], S["sigma_rho"], S["d"]
    f_expected = sp.diff(S["Omega_diff"] + S["Omega_glide"] + S["Omega_gbs"], sig)
    pt = {sig: 2.1e6, sr: 1.7e6, d: 3e-3}
    assert float((S["f"] - f_expected).subs(pt)) == pytest.approx(0.0, abs=1e-30)
    X = sp.Symbol("X_d", positive=True)
    grow = sp.diff(S["Omega_grow"], X).subs(X, model.cg / d ** 2)
    assert float((S["d_grow"] - grow).subs(pt)) == pytest.approx(0.0, abs=1e-30)
    # the growth law is the p-law of normal grain growth (K_g/p) d^(1-p)
    dd = 3e-3
    assert float(S["d_grow"].subs(d, dd)) == pytest.approx(model.Kg / model.p_g * dd ** (1 - model.p_g), rel=1e-12)


def test_steady_state_is_the_austin_evans_wattmeter(model):
    """d_ss from the full model equals the closed-form Austin & Evans (2007) wattmeter evaluated with the model's own
    steady dislocation-process rate, d^(p+1) = c gamma K_g / (p lambda sigma (f_dis + f_gbs))."""
    for s in (0.3e6, 1e6, 3e6, 10e6):
        ss = model.steady_state(s)
        dw = model.wattmeter_d(s, ss["f_dis"] + ss["f_gbs"])
        assert ss["d"] == pytest.approx(dw, rel=1e-9)
        r = model.rates(s, ss["sig_rho"], ss["d"])
        assert abs(r["g_d"]) < 1e-9 * abs(r["d_grow"])
    # piezometric scaling: d decreases with stress
    ds = [model.steady_state(s)["d"] for s in (0.3e6, 1e6, 3e6, 10e6)]
    assert np.all(np.diff(ds) < 0)


def test_second_law_term_by_term(model):
    """D = sigma eps_v_dot - dPsi_int/dt equals the sum of the term-by-term dissipations and is >= 0 everywhere
    (random off-steady states, including sigma < sigma_rho, i.e. reversed glide) for the default partition."""
    rng = np.random.default_rng(1)
    for _ in range(400):
        s = 10 ** rng.uniform(5, 8)
        d = 10 ** rng.uniform(-4.5, -1)
        sr = s * rng.uniform(0.01, 1.5)
        D = model.dissipation_terms(s, sr, d)
        assert D["D_direct"] == pytest.approx(D["D_terms"], rel=1e-9, abs=1e-300)
        for k in ("D_diff", "D_glide", "D_rec", "D_af", "D_gbs", "D_grow"):
            assert D[k] >= 0.0
        assert D["D_red"] <= 0.0
        assert D["D_direct"] >= 0.0


def test_literal_work_partition_can_violate_second_law():
    """partition='work' (lambda sigma (f_dis + f_gbs)) has the same steady state, but where glide is fast and the
    network is still being charged, part of that work is stored, not dissipated, and D < 0 is possible."""
    mw = CompositeCreepGSM(partition="work", lambda_w=1.0)
    md = CompositeCreepGSM(lambda_w=1.0)
    s = 3e6
    assert mw.steady_state(s)["d"] == pytest.approx(md.steady_state(s)["d"], rel=1e-9)
    worst = min(mw.dissipation_terms(s, sr, 3e-3)["D_direct"] for sr in np.linspace(0.05, 0.95, 19) * s)
    assert worst < 0.0
    assert min(md.dissipation_terms(s, sr, 3e-3)["D_direct"] for sr in np.linspace(0.05, 0.95, 19) * s) >= 0.0


def test_full_tangent_structure_and_grain_size_weakening_mode(model, tan):
    """Two real positive rates. The dislocation mode is a Kelvin element (dJ > 0); the grain-size mode has dJ < 0
    (wattmeter weakening: creep accelerates as grains shrink), so the full tangent is passive but not a spring-dashpot
    chain. The GSM part (dislocation mode + eta_s) equals the frozen-grain-size tangent to O(tau_dis/tau_d)."""
    assert sorted(tan["labels"]) == ["dislocation", "grain size"]
    dJ = dict(zip(tan["labels"], tan["dJ"]))
    assert dJ["dislocation"] > 0 and dJ["grain size"] < 0
    assert tan["a_d"] > 0 and tan["eta_s"] > tan["eta"] > 0
    w = 2 * np.pi * np.logspace(-14, 2, 400)
    J = model.compliance_full(B, w, tan)
    assert np.all(-J.imag > 0)                                   # passive: J'' > 0 at every frequency
    fr = CompositeCreepGSM(d0=tan["steady"]["d"], evolve_d=False).tangent_full(B)
    sep = min(tan["tau"]) / max(tan["tau"])                      # time-scale separation, ~1e-5 at 3 MPa
    assert fr["dJ"][0] == pytest.approx(dJ["dislocation"], rel=10 * sep)
    assert fr["tau"][0] == pytest.approx(tan["tau"][tan["labels"].index("dislocation")], rel=10 * sep)
    assert fr["eta"] == pytest.approx(tan["eta_s"], rel=10 * sep)


def test_tangent_dashpot_is_slope_of_steady_composite_creep(model, tan):
    """1/eta of the full tangent = d eps_ss / d sigma along steady states (sigma_rho and d both steady)."""
    h = 1e-4 * B
    fp, fm = model.steady_state(B + h)["f"], model.steady_state(B - h)["f"]
    assert (fp - fm) / (2 * h) == pytest.approx(tan["inv_eta"], rel=1e-6)
    # frozen grain size: slope of steady creep at fixed d is that model's tangent fluidity
    fr = CompositeCreepGSM(d0=tan["steady"]["d"], evolve_d=False)
    fp, fm = fr.steady_state(B + h)["f"], fr.steady_state(B - h)["f"]
    assert (fp - fm) / (2 * h) == pytest.approx(fr.tangent_full(B)["inv_eta"], rel=1e-6)


@pytest.mark.parametrize("f", [1e-5, 1e-6])
def test_tangent_matches_nonlinear_forced_oscillation(model, tan, f):
    """Nonlinear model (sigma_rho, d, eps_v integrated) under B + A sin(wt), A = 3 Pa (below the 31 Pa steady
    effective stress, so the AF |f_dis| kink is not crossed): Q^-1 and |E| equal the exact tangent."""
    J = model.compliance_full(B, 2 * np.pi * f, tan)[0]
    r = model.forced_oscillation_full(f, 3.0, B, ncyc=30, ppc=300)
    assert r["Qinv"] == pytest.approx(-J.imag / J.real, rel=1e-5)
    assert r["E_eff"] == pytest.approx(1 / abs(J), rel=1e-5)


def test_hybrid_is_passive_and_satisfies_the_sum_rule(model):
    for b in (0.3e6, 3e6):
        h = model.hybrid_gsm(b)
        assert isinstance(h, GSMModel)
        assert h._check_sum_rule() < 1e-8
        w = 2 * np.pi * np.logspace(-11, 2, 300)
        assert np.all(h.M_double_prime(w) >= 0) and np.all(h.Qinv(w) > 0)
        assert np.all(-CompositeCreepGSM.hybrid_compliance(h, w).imag > 0)
        P = CompositeCreepGSM.loss_partition(h, w)
        assert np.allclose(sum(P.values()), 1.0)
        # grain-size weakening element negligible down to 1e-9 Hz at these biases
        wl = 2 * np.pi * np.logspace(-9, 1, 50)
        Jx = CompositeCreepGSM.hybrid_compliance(h, wl)
        Jg = CompositeCreepGSM.hybrid_compliance(h, wl, weakening=False)
        assert np.max(np.abs(Jx / Jg - 1)) < 1e-2


def test_tiny_bias_limit_is_diffusion_maxwell_plus_jf10():
    """Frozen grain size, bias just above the glide threshold: the hybrid tends to JF10 band + diffusion-creep
    Maxwell dashpot; the disGBS fluidity (~ sigma^1.9) and the back-stress mode (tau ~ sigma^-2) fade out."""
    dev = []
    for b in (1e4, 5e3):
        m = CompositeCreepGSM(d0=20e-3, evolve_d=False)
        h = m.hybrid_gsm(b)
        ref = GSMModel.from_retardation(h.jf10.J_U, h.jf10.dJ_ret, h.jf10.tau_ret,
                                        eta_ss=b / h.steady["f_diff"] / 3.0)
        w = 2 * np.pi * np.logspace(-9, 1, 41)
        dev.append(np.max(np.abs(h.complex_modulus(w) / ref.complex_modulus(w) - 1)))
    assert dev[1] < 1e-3 and dev[1] < dev[0] / 5
    m = CompositeCreepGSM(d0=20e-3, evolve_d=False, gbs=False)
    h = m.hybrid_gsm(5e3)
    ref = GSMModel.from_retardation(h.jf10.J_U, h.jf10.dJ_ret, h.jf10.tau_ret, eta_ss=5e3 / h.steady["f_diff"] / 3)
    w = 2 * np.pi * np.logspace(-9, 1, 41)
    # residual = the back-stress Kelvin mode (tau ~ 2e11 s here), largest at the lowest frequency
    assert np.max(np.abs(h.complex_modulus(w) / ref.complex_modulus(w) - 1)) < 3e-4


def test_large_bias_limit_is_hein_backstress_sls(model):
    """At large bias recovery is slow compared with glide: the dislocation mode tends to Hein et al.'s back-stress
    SLS, dJ -> sigma_rho / (M (sigma_rho + sigma_d)), tau -> 1/(M f_sigma,dis) (within 1 per cent at 30 MPa)."""
    i = model.tangent_full(30e6)
    st = i["steady"]
    k = i["labels"].index("dislocation")
    dJ_hein = st["sig_rho"] / (model.M * (st["sig_rho"] + st["sigma_d"]))
    fsd = float(model._num["fs_dis"](30e6, st["sig_rho"], st["d"]))
    assert i["dJ"][k] == pytest.approx(dJ_hein, rel=1e-2)
    assert i["tau"][k] * model.M * fsd == pytest.approx(1.0, rel=1e-2)
    # dislocation-mediated processes (glide + disGBS) carry the steady creep
    assert (st["f_dis"] + st["f_gbs"]) / st["f"] > 0.9
