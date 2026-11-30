"""Tests for the interactive world maps (src/maps.py). Small fake data + the real data when available."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from src import maps as M
from src import tables as T


@pytest.fixture
def fake_cy(fake_cleaned):
    cy = T.build_country_year(fake_cleaned)
    # the fake data has only 2023-2024: stretch it so the map window logic can be exercised
    return cy


def test_prepare_map_data_countries_only_and_no_provisional(fake_cy):
    extra = fake_cy[fake_cy["year"] == 2024].copy()
    extra["year"] = 2025                      # pretend a provisional year exists
    d = M.prepare_map_data(pd.concat([fake_cy, extra]), years=[2023, 2024, 2025])
    assert d["year"].max() == 2024            # 2025 is left out
    assert d["iso_3_code"].notna().all()      # no region/group rows
    assert not d.duplicated(["iso_3_code", "year"]).any()


def test_hover_shows_na_for_missing_not_zero():
    d = pd.DataFrame({"area": ["Aaa"], "iso_3_code": ["AAA"], "year": [2024], "continent": ["Africa"],
                      "total_generation": [10.0], "renewable_share": [np.nan], "fossil_share": [50.0],
                      "wind_and_solar": [np.nan], "wind_and_solar_share": [np.nan],
                      "emissions_total_mtco2e": [np.nan], "emissions_intensity_gco2e_kwh": [np.nan]})
    h = M.hover_text(d).iloc[0]
    assert "Renewable share: n/a" in h and "Emissions: n/a" in h
    assert "Total generation: 10.0 TWh" in h


def test_log_colour_values_floor_and_nan():
    cfg = M.INDICATORS["total_generation"]
    z = M.colour_values(pd.Series([0.0, 1.0, 100.0, np.nan]), cfg)
    assert z.iloc[0] == pytest.approx(-1.0)   # zero -> floor 0.1 -> log10 = -1
    assert z.iloc[2] == pytest.approx(2.0)
    assert np.isnan(z.iloc[3])                # missing stays missing


def test_change_table_filters_small_and_missing():
    cy = pd.DataFrame({
        "iso_3_code": ["AAA", "AAA", "BBB", "BBB", "CCC"], "area": list("AABBC"), "continent": ["Asia"] * 5,
        "year": [2015, 2024, 2015, 2024, 2024], "renewable_share": [10.0, 30.0, 50.0, 80.0, 20.0],
        "total_generation": [100.0, 120.0, 0.5, 0.6, 50.0]})
    t = M.change_table(cy, 2015, 2024)
    assert list(t["iso_3_code"]) == ["AAA"]   # BBB too small, CCC missing 2015
    assert t["change_pp"].iloc[0] == pytest.approx(20.0)


def test_explorer_payload_matches_table(fake_cy):
    payload = M.explorer_payload(fake_cy)
    assert payload["years"] == [2023, 2024]   # both fake years are inside the 2000-2024 map window
    i = payload["iso"].index("AAA")
    val = payload["data"]["total_generation"][-1][i]
    assert val == pytest.approx(40.0)         # solar 10 + coal 30
    json.dumps(payload)                        # must be JSON-serialisable (no NaN)


def test_all_maps_written_from_real_data(tables, tmp_path, monkeypatch):
    monkeypatch.setattr(M, "MAP_DIR", tmp_path)
    cy = tables["cy"]
    paths = M.make_all_maps(cy)
    names = {p.name for p in paths}
    assert {"index.html", "world_map_explorer.html", "map_renewable_share_by_year.html",
            "map_renewable_share_change_2015_2024.html"} <= names
    html = (tmp_path / "world_map_explorer.html").read_text(encoding="utf-8")
    assert "NaN" not in re.search(r"const D = (.*?);\nconst el", html, re.S).group(1)
    assert 2025 not in M.explorer_payload(cy)["years"]
    assert max(M.explorer_payload(cy)["years"]) == 2024


def test_map_values_agree_with_dataset_for_world_check(tables):
    """Spot-check: the explorer value for Germany 2024 equals the country-year table."""
    cy = tables["cy"]
    p = M.explorer_payload(cy)
    deu = cy[(cy["iso_3_code"] == "DEU") & (cy["year"] == 2024)].iloc[0]
    got = p["data"]["renewable_share"][p["years"].index(2024)][p["iso"].index("DEU")]
    assert got == pytest.approx(round(deu["renewable_share"], 3))


# ------------------------------------------------------------ advanced layers (real data)
def test_advanced_maps_written_and_clean(tables, tmp_path, monkeypatch):
    from src import advanced as AD
    from src import maps_advanced as MA
    monkeypatch.setattr(M, "MAP_DIR", tmp_path)
    adv = AD.run_advanced(tables["cy"], tables["gy"], tables["snap"])
    cye = adv["country_year_enriched"]
    paths = M.make_all_maps(cye, None, adv)
    names = {p.name for p in paths}
    assert {"map_country_clusters_2024.html", "map_dominant_source_by_year.html", "map_coal_peak_year.html",
            "map_net_import_dependence_by_year.html", "map_fossil_share_change_2015_2024.html",
            "country_comparison.html", "index.html"} <= names
    html = (tmp_path / "country_comparison.html").read_text(encoding="utf-8")
    assert "NaN" not in re.search(r"const D = (.*?);\nconst el", html, re.S).group(1)
    assert max(M.explorer_payload(cye)["years"]) == 2024 and "net_import_dependence" in M.explorer_payload(cye)["cfg"]
    fig = MA.make_cluster_map(adv["clusters"], adv["cluster_centroids"])
    assert len(fig.data) == adv["clusters"]["cluster"].nunique()
    dom = MA.make_dominant_source_map(cye)
    assert len(dom.frames) == 25 and dom.frames[-1].name == "2024"


def test_change_layer_filters_small_countries():
    cy = pd.DataFrame({"iso_3_code": ["A", "A", "B", "B"], "area": list("AABB"), "continent": "x", "year": [2015, 2024] * 2,
                       "fossil_share": [80.0, 60.0, 50.0, 40.0], "total_generation": [100.0, 110.0, 0.5, 0.6]})
    from src import maps_advanced as MA
    t = MA.change_table_generic(cy, "fossil_share", 2015, 2024)
    assert list(t["iso_3_code"]) == ["A"] and t["change"].iloc[0] == pytest.approx(-20.0)
