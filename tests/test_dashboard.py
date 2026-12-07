"""End-to-end Streamlit UI smoke tests for app_executive.py via AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_executive_dashboard_boots_cleanly_and_renders_core_kpis():
    app_path = PROJECT_ROOT / "app_executive.py"
    assert app_path.exists()

    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()

    assert not at.exception, f"Dashboard raised an uncaught exception: {at.exception}"
    assert any("Bullwhip AI Control Twin" in t.value for t in at.title)

    metric_labels = [m.label for m in at.metric]
    assert any("Forecast Demand" in lbl for lbl in metric_labels)
    assert any("Factory Bullwhip" in lbl for lbl in metric_labels)
    assert any("Customer Fill Rate" in lbl for lbl in metric_labels)
    assert any("Net Profit" in lbl for lbl in metric_labels)
