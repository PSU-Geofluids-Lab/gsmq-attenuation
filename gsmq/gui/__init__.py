"""gsmq.gui -- a browser GUI (Streamlit) for forward models and data fits.

Launch with the console script `gsmq-gui`, with `python -m gsmq.gui`, or with `streamlit run gsmq/gui/app.py`.
Requires the optional dependencies: pip install "gsmq[gui]" (streamlit, plotly, pandas). Extra arguments are passed
to `streamlit run` (e.g. `gsmq-gui --server.port 8502`)."""
from __future__ import annotations

import pathlib
import subprocess
import sys

APP = pathlib.Path(__file__).with_name("app.py")


def main(argv=None) -> int:
    try:
        import plotly  # noqa: F401
        import streamlit  # noqa: F401
    except ImportError:                                         # pragma: no cover
        sys.stderr.write('The GUI needs streamlit and plotly: pip install "gsmq[gui]"\n')
        return 1
    args = list(sys.argv[1:] if argv is None else argv)
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(APP), *args])
