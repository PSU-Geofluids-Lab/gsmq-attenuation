"""Headless smoke tests of the Streamlit GUI (gsmq/gui/app.py): every tab renders with every example and every
forward model without an exception. Skipped when streamlit is not installed (optional dependency, gsmq[gui])."""
import pathlib

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
pytest.importorskip("plotly")

APP = str(pathlib.Path(__file__).resolve().parents[1] / "gsmq" / "gui" / "app.py")


def _run(at):
    at.run(timeout=240)
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_app_default_view():
    at = _run(st_testing.AppTest.from_file(APP, default_timeout=240))
    assert len(at.tabs) == 4
    assert any("What these data identify" in m.value for m in at.markdown)


@pytest.mark.parametrize("model", ["Standard linear solid (Zener)", "Burgers body", "Maxwell–Andrade (creep form)",
                                   "Partially molten olivine", "Mesoscopic flow in fractured crust (bulk modulus)"])
def test_forward_models(model):
    at = _run(st_testing.AppTest.from_file(APP, default_timeout=240))
    at.selectbox(key="fw_model").set_value(model)
    _run(at)


@pytest.mark.parametrize("src", ["Example: standard linear solid, stress relaxation",
                                 "Example: olivine forced oscillation at 1, 10, 100 s"])
def test_time_series_examples(src):
    at = _run(st_testing.AppTest.from_file(APP, default_timeout=240))
    at.selectbox(key="ts_src").set_value(src)
    _run(at)


def test_frequency_examples_with_and_without_modulus():
    at = _run(st_testing.AppTest.from_file(APP, default_timeout=240))
    at.toggle(key="qf_usemod").set_value(True)
    _run(at)
    at.selectbox(key="qf_src").set_value("Example: upper-mantle Q⁻¹ and V_S in a surface-wave band")
    _run(at)
    at.toggle(key="qf_usemod").set_value(False)
    _run(at)
    assert any("Delta_n/C_u" in m.value for m in at.markdown)
