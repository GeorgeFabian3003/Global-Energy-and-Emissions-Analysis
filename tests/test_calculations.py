"""Unit tests with small fake datasets whose answers are known by hand."""
import numpy as np
import pandas as pd
import pytest

from src import analysis as A
from src import tables as T
from src.cleaning import add_helpers, clean_names, slug, standardise_types
from conftest import make_fake_raw


# ------------------------------------------------------------ cleaning
def test_slug_and_clean_names():
    assert slug("Generation (TWh)") == "generation_twh"
    assert slug("Emissions intensity (gCO2e/kWh)") == "emissions_intensity_gco2e_kwh"
    df = clean_names(pd.DataFrame(columns=["ISO 3 code", "Share of generation (%)"]))
    assert list(df.columns) == ["iso_3_code", "share_of_generation"]


def test_standardise_types_strips_text_and_keeps_missing():
    raw = clean_names(make_fake_raw())
    raw.loc[0, "area"] = "  Aaa "
    raw.loc[0, "capacity_gw"] = np.nan
    out = standardise_types(raw)
    assert out.loc[0, "area"] == "Aaa"
    assert pd.isna(out.loc[0, "capacity_gw"])           # not filled with zero
    assert out["year"].dtype.kind == "i"


def test_helper_columns(fake_cleaned):
    d = fake_cleaned
    assert d.loc[d["electricity_source"] == "Solar", "source_type"].eq("individual").all()
    assert d.loc[d["electricity_source"] == "Fossil", "source_type"].eq("total").all()
    assert d.loc[d["electricity_source"] == "Net imports", "source_type"].eq("other").all()
    assert d.loc[d["area"] == "World", "is_country"].eq(False).all()


def test_balanced_flag(fake_cleaned):
    assert fake_cleaned.loc[fake_cleaned["is_country"], "in_balanced_sample"].eq(False).all()  # only 2023-24, not 2000-24


# ------------------------------------------------------------ tables
def test_country_year_table(fake_cleaned):
    cy = T.build_country_year(fake_cleaned)
    assert len(cy) == 4                                    # 2 countries x 2 years, no World
    a = cy[(cy["iso_3_code"] == "AAA") & (cy["year"] == 2024)].iloc[0]
    assert a["total_generation"] == 40
    assert a["renewable_share"] == pytest.approx(25.0)
    assert a["fossil_share"] == pytest.approx(75.0)
    assert a["cap_solar"] == 5
    assert a["emissions_total_mtco2e"] == 30
    b = cy[(cy["iso_3_code"] == "BBB") & (cy["year"] == 2024)].iloc[0]
    assert b["total_generation"] == 80


def test_group_year_table(fake_cleaned):
    gy = T.build_group_year(fake_cleaned)
    assert set(gy["area"]) == {"World"}
    assert gy.loc[gy["year"] == 2024, "renewable_share"].iloc[0] == pytest.approx(25.0)


def test_cagr():
    assert T.cagr(100, 121, 2) == pytest.approx(0.10)
    assert np.isnan(T.cagr(0, 5, 3))                       # undefined from a zero base
    assert T.cagr(np.array([100, 0]), np.array([200, 5]), 1)[0] == pytest.approx(1.0)


def test_add_growth_only_uses_consecutive_years():
    t = pd.DataFrame({"iso_3_code": ["X"] * 3, "year": [2000, 2001, 2005], "v": [10.0, 12.0, 30.0]})
    g = T.add_growth(t, ["v"])
    assert g["v_yoy_change"].iloc[1] == 2
    assert pd.isna(g["v_yoy_change"].iloc[2])              # 2001 -> 2005 is a gap, not a 1-year change
    assert g["v_yoy_pct"].iloc[1] == pytest.approx(20.0)


def test_balanced_panel_requires_every_year():
    t = pd.DataFrame({"iso_3_code": ["A"] * 3 + ["B"] * 2, "area": ["A"] * 3 + ["B"] * 2,
                      "year": [2000, 2001, 2002, 2000, 2002], "total_generation": [1.0, 1, 1, 1, 1]})
    p = T.build_balanced_panel(t, 2000, 2002)
    assert set(p["iso_3_code"]) == {"A"}


# ------------------------------------------------------------ analysis helpers
def test_group_share_is_weighted_not_simple_average():
    df = pd.DataFrame({"renewables": [90.0, 1.0], "total_generation": [100.0, 10000.0]})
    # simple average of shares = (90 + 0.01) / 2 = 45; weighted = 91 / 10100 = 0.9%
    assert A.group_share(df, df.index >= 0) == pytest.approx(91 / 10100 * 100)


def test_renewable_share_small_example():
    t = pd.DataFrame({"total_generation": [200.0], "renewables": [50.0], "fossil": [150.0], "clean": [50.0]})
    t = T.add_shares(t)
    assert t["renewable_share"].iloc[0] == 25.0
    assert t["fossil_share"].iloc[0] == 75.0


def test_scale_direction_and_range():
    s = pd.Series(np.arange(101, dtype=float))
    hi, lo = A.scale(s, True), A.scale(s, False)
    assert hi.min() == 0 and hi.max() == 100
    assert (hi + lo).round(6).eq(100).all()


def test_etpi_equal_weights_and_ranking():
    inp = pd.DataFrame({"area": list("abc"), "continent": "x", "total_generation": 5.0,
                        "renewable_share": [90, 50, 10], "renewable_share_change_pp": [10, 5, 0],
                        "fossil_share": [10, 50, 90], "emissions_intensity_gco2e_kwh": [50, 400, 900]},
                       index=pd.Index(["A", "B", "C"], name="iso_3_code"))
    out = A.etpi_score(inp).set_index("iso_3_code")
    assert list(out["rank"]) == [1, 2, 3]
    assert out.loc["A", "etpi"] > out.loc["B", "etpi"] > out.loc["C", "etpi"]


def test_capacity_factor():
    cy = pd.DataFrame({"iso_3_code": ["X"], "area": ["X"], "year": [2023], "solar": [8.76], "cap_solar": [10.0]})
    cf = A.capacity_factor(cy, ("solar",))
    assert cf["cf_solar"].iloc[0] == pytest.approx(0.1)   # 8.76 TWh from 10 GW over 8760 h = 10%
    cy["cap_solar"] = np.nan
    assert A.capacity_factor(cy, ("solar",))["cf_solar"].isna().all()   # missing capacity stays missing


def test_mann_whitney_returns_sizes_and_effect():
    r = A.mann_whitney([5, 6, 7, 8], [1, 2, 3, 4], "hi", "lo")
    assert (r["n_a"], r["n_b"]) == (4, 4)
    assert r["rank_biserial"] == pytest.approx(1.0)


def test_peak_year_and_min_peak():
    p = pd.DataFrame({"iso_3_code": ["A"] * 3 + ["T"] * 3, "area": ["A"] * 3 + ["T"] * 3, "year": [2000, 2001, 2002] * 2,
                      "fossil": [10.0, 20.0, 10.0, 0.4, 0.5, 0.0]})
    out = A.peak_years(p, "fossil", min_peak=1.0)
    assert list(out["iso_3_code"]) == ["A"]
    assert out["peak_year"].iloc[0] == 2001 and out["fall_from_peak_pct"].iloc[0] == pytest.approx(-50.0)


# ------------------------------------------------------------ forecasting
def test_forecast_shapes_and_intervals():
    s = pd.Series(100 + 3.0 * np.arange(25) + np.random.default_rng(0).normal(0, 1, 25), index=range(2000, 2025))
    acc = A.backtest(s)
    assert set(acc["model"]) == set(A.MODELS)
    assert acc["test_years"].iloc[0] == "2020-2024"
    fc, _, chosen = A.forecast_series(s, horizon=5)
    assert list(fc["year"]) == [2025, 2026, 2027, 2028, 2029]
    assert (fc["lower_95"] <= fc["forecast"]).all() and (fc["forecast"] <= fc["upper_95"]).all()


def test_forecast_never_trains_on_2025():
    s = pd.Series(np.arange(27, dtype=float) + 100, index=range(1999, 2026))
    fc, acc, _ = A.forecast_series(s, horizon=3)
    assert fc["year"].min() == 2025 and acc["train_years"].iloc[0].endswith("2019")
