import pytest

from src import advanced as AD
from src import analysis as A
from src import dashboard as DB


def test_dashboard_numbers_match_world_row(tables, tmp_path):
    cy, gy, snap = tables["cy"], tables["gy"], tables["snap"]
    adv = AD.run_advanced(cy, gy, snap)
    etpi = A.etpi_score(A.etpi_inputs(cy)[0])
    acc, fc = A.run_forecasts(cy, gy)
    gc = A.group_comparison(snap)
    path = DB.write_dashboard(None, cy, gy, snap, etpi, fc, acc, adv, gc, tmp_path / "dashboard.html")
    html = path.read_text(encoding="utf-8")
    w = gy[(gy["area"] == "World") & (gy["year"] == 2024)].iloc[0]
    assert f"{w['total_generation']:,.0f} TWh" in html and f"{w['renewable_share']:.1f}%" in html
    assert "NaN" not in html.split("<table>")[1].split("</table>")[0]
    assert "2025" in html and "excluded" in html        # provisional-year note present
