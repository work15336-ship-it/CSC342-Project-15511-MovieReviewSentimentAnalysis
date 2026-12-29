"""Streamlit AppTest smoke check (skipped until final artifacts exist)."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from src import config  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (config.RESULTS_DIR / "metrics.json").exists(),
    reason="final artifacts not present yet")


def test_app_boots_without_exception():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=180).run()
    assert not app.exception
