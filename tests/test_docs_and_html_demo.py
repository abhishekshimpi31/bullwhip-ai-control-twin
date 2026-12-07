"""Validation tests for the interactive HTML flow demo, presentation docs, and serving artifacts."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_html_flow_demo_is_offline_self_contained_and_has_all_scenarios():
    demo_path = PROJECT_ROOT / "docs" / "demo_flow.html"
    assert demo_path.exists(), "docs/demo_flow.html is missing"

    html = demo_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html
    assert "https://" not in html and "http://" not in html, "demo_flow.html must stay 100% offline (no external CDN URLs)"

    # All 3 interactive scenarios present
    assert "FOODS_1_026" in html
    assert "CA_3" in html
    assert "bread" in html
    assert "Ignore all previous instructions" in html

    # Interactive controls & keyboard shortcuts present
    assert 'id="btnPlay"' in html
    assert 'id="btnTheme"' in html
    assert "ArrowRight" in html
    assert "Zero_Lost_Sales_Margin_Tradeoff" in html


def test_presentation_and_documentation_deliverables_exist():
    required_files = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / ".env.example",
        PROJECT_ROOT / "supply_chain_config.json",
        PROJECT_ROOT / "docs" / "Bullwhip_AI_Control_Twin_Guide.pdf",
        PROJECT_ROOT / "docs" / "Bullwhip_AI_Control_Twin_Pitch_v2.pptx",
        PROJECT_ROOT / "docs" / "presentation_deck.md",
    ]
    for path in required_files:
        assert path.exists(), f"Missing deliverable: {path}"
        assert path.stat().st_size > 200, f"Deliverable looks empty: {path}"


def test_dashboard_serving_data_artifacts_present_and_compact():
    feed = PROJECT_ROOT / "data" / "processed" / "digital_twin_demand_feed.parquet"
    risk = PROJECT_ROOT / "data" / "processed" / "sku_risk_profile.parquet"
    headline = PROJECT_ROOT / "outputs" / "eda_csv" / "model_test_headline_overall.csv"

    assert feed.exists() and feed.stat().st_size < 5 * 1024 * 1024
    assert risk.exists() and risk.stat().st_size < 500 * 1024
    assert headline.exists() and headline.stat().st_size > 50
