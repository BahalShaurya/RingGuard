import pytest

from src import report_readme as R


def test_readme_metrics_block_is_up_to_date():
    needed = ["phase4_metrics.json", "phase5_ring_metrics.json", "phase11_adversarial.json",
              "model_risk_metrics.json"]
    if not all((R.REPORTS / n).exists() for n in needed):
        pytest.skip("reports not generated yet")
    current = R.README.read_text(encoding="utf-8")
    assert R.render(current) == current, "run: python -m src.report_readme"


def test_render_requires_markers():
    with pytest.raises(SystemExit):
        R.render("no markers here")
