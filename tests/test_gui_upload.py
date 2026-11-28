"""Headless tests of the two upload routes of the GUI: your own Q(f) table and your own stress-strain record.
The CSVs are written in a user's layout (period and Q instead of frequency and Q^-1, velocity in km/s with the density
in a comment line, columns in a different order) and the fitted spectrum is compared with a direct call to gsmq.fit
on the same numbers. A file the app cannot read must give a message, not a traceback."""
import pathlib

import numpy as np
import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
pytest.importorskip("plotly")

from gsmq import examples as X  # noqa: E402
from gsmq import fit as F  # noqa: E402

APP = str(pathlib.Path(__file__).resolve().parents[1] / "gsmq" / "gui" / "app.py")


def _app():
    at = st_testing.AppTest.from_file(APP, default_timeout=240)
    at.run(timeout=240)
    assert not at.exception, [e.value for e in at.exception]
    return at


def _run(at):
    at.run(timeout=240)
    assert not at.exception, [e.value for e in at.exception]
    return at


def _q_table_csv():
    """Upper-mantle example as a user would have it: period [s], Q (not Q^-1), V_S [km/s], density in a comment."""
    ex = X.mantle_Q_seismic()
    period, Q, v_kms = 1.0 / ex["f"], 1.0 / ex["Qinv"], ex["V"] / 1e3
    rows = "\n".join(f"{v:.8g},{p:.8g},{q:.8g}" for p, q, v in zip(period, Q, v_kms))
    text = f"Vs_kms,period_s,Q\n# my surface-wave Q\n# rho_kg_m3 = {ex['rho']:.6g}\n{rows}\n"
    return ex, text.encode()


def _q_misfit(at):
    """Misfit chi^2/N shown in the Q(f) tab (every tab renders, so take the last such metric: tab 3 follows tab 2)."""
    vals = [m.value for m in at.metric if m.label == "misfit χ²/N"]
    return float(vals[-1].split()[0])


def test_upload_q_table_needs_no_column_choices():
    """A labelled file (period_s, Q) is read as period and Q without any clicks."""
    ex, data = _q_table_csv()
    at = _app()
    at.selectbox(key="qf_src").set_value("Upload a CSV file")
    _run(at)
    at.file_uploader(key="qf_up").set_value(("myQ.csv", data, "text/csv"))
    _run(at)
    assert not at.error, [e.value for e in at.error]
    assert at.selectbox(key="qf_fc").value == "period_s" and at.radio(key="qf_fk").value == "period [s]"
    assert at.selectbox(key="qf_qc").value == "Q" and at.radio(key="qf_qk").value == "Q"
    # the same numbers through the Python API give the same fit, so the period -> f and Q -> Q^-1 conversions are right
    assert _q_misfit(at) == pytest.approx(F.fit_frequency(ex["f"], ex["Qinv"]).chi2_red, rel=0.02)


def test_upload_q_table_period_and_Q():
    ex, data = _q_table_csv()
    at = _app()
    at.selectbox(key="qf_src").set_value("Upload a CSV file")
    _run(at)
    at.file_uploader(key="qf_up").set_value(("myQ.csv", data, "text/csv"))
    _run(at)
    at.selectbox(key="qf_fc").set_value("period_s")
    at.radio(key="qf_fk").set_value("period [s]")
    at.selectbox(key="qf_qc").set_value("Q")
    at.radio(key="qf_qk").set_value("Q")
    _run(at)
    assert not at.error, [e.value for e in at.error]
    assert any("What these data identify" in m.value for m in at.markdown)
    assert _q_misfit(at) == pytest.approx(F.fit_frequency(ex["f"], ex["Qinv"]).chi2_red, rel=0.02)


def test_upload_q_table_with_velocity_in_km_s():
    _, data = _q_table_csv()
    at = _app()
    at.selectbox(key="qf_src").set_value("Upload a CSV file")
    _run(at)
    at.file_uploader(key="qf_up").set_value(("myQ.csv", data, "text/csv"))
    _run(at)
    at.selectbox(key="qf_fc").set_value("period_s")
    at.radio(key="qf_fk").set_value("period [s]")
    at.selectbox(key="qf_qc").set_value("Q")
    at.radio(key="qf_qk").set_value("Q")
    _run(at)
    at.selectbox(key="qf_mc").set_value("Vs_kms")
    _run(at)
    at.selectbox(key="qf_mk").set_value("V [km/s]")
    _run(at)
    assert not at.error, [e.value for e in at.error]
    assert at.number_input(key="qf_rho").value == pytest.approx(X.mantle_Q_seismic()["rho"], rel=1e-5)


def test_upload_stress_strain_record(tmp_path):
    ex = X.olivine_creep_recovery()
    path = tmp_path / "creep.csv"
    X.write_csv(ex, path)
    at = _app()
    at.selectbox(key="ts_src").set_value("Upload a CSV file")
    _run(at)
    at.file_uploader(key="ts_up").set_value(("creep.csv", path.read_bytes(), "text/csv"))
    _run(at)
    assert not at.error, [e.value for e in at.error]
    assert at.radio(key="ts_ctrl").value == "stress"      # creep: the stress is the controlled variable
    assert any("What these data identify" in m.value for m in at.markdown)


def test_unreadable_column_gives_a_message_not_a_traceback():
    at = _app()
    at.selectbox(key="qf_src").set_value("Upload a CSV file")
    _run(at)
    bad = b"site,freq_Hz,Qinv\nA,0.01,0.012\nB,0.02,0.010\nC,0.04,0.008\n"
    at.file_uploader(key="qf_up").set_value(("bad.csv", bad, "text/csv"))
    _run(at)
    assert not at.error and at.selectbox(key="qf_fc").value == "freq_Hz"   # the guess skips the text column
    at.selectbox(key="qf_fc").set_value("site")                            # a user picks the text column anyway
    _run(at)
    assert at.error and "not positive numbers" in at.error[0].value
