"""Tests for src/advanced.py: hand-checkable synthetic cases first, then the real data."""
import numpy as np
import pandas as pd
import pytest

from src import advanced as AD
from src import config as C
from src.iso3 import invalid_codes


# ------------------------------------------------------------ LMDI emissions decomposition
def test_lmdi_effects_add_up_exactly():
    rng = np.random.default_rng(1)
    g0, g1 = rng.uniform(50, 500, 20), rng.uniform(50, 500, 20)
    f0, f1 = g0 * rng.uniform(.2, .9, 20), g1 * rng.uniform(.2, .9, 20)
    e0, e1 = f0 * rng.uniform(.5, 1.1, 20), f1 * rng.uniform(.5, 1.1, 20)
    d = AD.lmdi_decomposition(e0, e1, g0, g1, f0, f1)
    assert np.allclose(d["activity"] + d["fossil_share"] + d["carbon_intensity"], e1 - e0)


def test_lmdi_pure_activity_change():
    # double generation, same fossil share and same emissions per fossil TWh -> all of the change is "activity"
    d = AD.lmdi_decomposition(100, 200, 100, 200, 60, 120)
    assert d["activity"] == pytest.approx(100.0)
    assert d["fossil_share"] == pytest.approx(0.0, abs=1e-9) and d["carbon_intensity"] == pytest.approx(0.0, abs=1e-9)


def test_lmdi_pure_fossil_share_change():
    # same generation (100) and same emissions per fossil TWh (1.0); fossil share 80% -> 40%
    d = AD.lmdi_decomposition(80, 40, 100, 100, 80, 40)
    assert d["activity"] == pytest.approx(0.0, abs=1e-9)
    assert d["fossil_share"] == pytest.approx(-40.0)


def test_lmdi_nonpositive_input_gives_nan():
    d = AD.lmdi_decomposition(0, 10, 100, 100, 50, 50)
    assert np.isnan(d["total"])


# ------------------------------------------------------------ diversification
def _mix(**kw):
    row = {s: 0.0 for s in AD.SRC}
    row.update(kw)
    return pd.DataFrame([row])


def test_diversification_single_and_even_mix():
    one = AD.diversification(_mix(coal=100.0)).iloc[0]
    assert one["hhi"] == pytest.approx(1.0) and one["effective_sources"] == pytest.approx(1.0) and one["shannon_norm"] == pytest.approx(0.0)
    assert one["dominant_source"] == "Coal"
    even = AD.diversification(pd.DataFrame([{s: 10.0 for s in AD.SRC}])).iloc[0]
    assert even["hhi"] == pytest.approx(1 / 9) and even["effective_sources"] == pytest.approx(9.0) and even["shannon_norm"] == pytest.approx(1.0)


def test_diversification_ignores_totals_and_keeps_missing():
    m = _mix(coal=50.0, gas=50.0)
    m["renewables"] = 999.0                       # a total must never enter the calculation
    assert AD.diversification(m)["effective_sources"].iloc[0] == pytest.approx(2.0)
    empty = pd.DataFrame([{s: np.nan for s in AD.SRC}])
    assert AD.diversification(empty)[["hhi", "effective_sources"]].isna().all(axis=None)


def test_net_import_dependence_sign():
    t = pd.DataFrame({"demand": [100.0, 50.0, 0.0], "net_imports": [20.0, -100.0, 5.0], "total_generation": [80.0, 150.0, 1.0],
                      "wind_and_solar": [0.0] * 3, "bioenergy": [0.0] * 3, "other_renewables": [0.0] * 3, "other_fossil": [0.0] * 3,
                      **{s: [1.0] * 3 for s in AD.SRC if s not in ("bioenergy", "other_renewables", "other_fossil")}})
    e = AD.enrich_country_year(t)
    assert e["net_import_dependence"].iloc[0] == pytest.approx(20.0)
    assert e["net_import_dependence"].iloc[1] == pytest.approx(-200.0)     # net exporter
    assert np.isnan(e["net_import_dependence"].iloc[2])                    # no demand -> missing, not 0 or inf


# ------------------------------------------------------------ trends, convergence, peaks, anomalies
def test_trend_break_finds_slope_change():
    years = np.arange(2000, 2025)
    y = np.where(years < 2012, 10 + 0.1 * (years - 2000), 11.2 + 3.0 * (years - 2012))
    r = AD.trend_break(years, y + np.random.default_rng(0).normal(0, .1, len(years)))
    assert abs(r["break_year"] - 2012) <= 1
    assert r["slope_after"] > r["slope_before"] + 2 and r["p_value"] < 1e-6


def test_trend_break_short_series_returns_nan():
    assert np.isnan(AD.trend_break([2000, 2001, 2002], [1, 2, 3])["break_year"])


def _panel_for_convergence():
    rng = np.random.default_rng(2)
    x0 = rng.uniform(0, 90, 60)
    x1 = x0 + (50 - x0) * 0.5 + rng.normal(0, 2, 60)          # everyone moves halfway toward 50: convergence
    rows = []
    for i, (a, b) in enumerate(zip(x0, x1)):
        for yr, v in ((2000, a), (2024, b)):
            rows.append({"iso_3_code": f"C{i}", "year": yr, "renewable_share": v, "total_generation": 10.0})
    return pd.DataFrame(rows)


def test_beta_convergence_detects_catch_up():
    r = AD.beta_convergence(_panel_for_convergence(), "renewable_share", 2000, 2024)
    assert r["converging"] and r["slope"] < 0 and r["n"] == 60
    s = AD.sigma_convergence(_panel_for_convergence())
    assert s.loc[s["year"] == 2024, "std"].iloc[0] < s.loc[s["year"] == 2000, "std"].iloc[0]


def test_coal_peak_year_status_and_small_countries_skipped():
    p = pd.DataFrame({"iso_3_code": ["A"] * 4 + ["T"] * 4, "area": ["A"] * 4 + ["T"] * 4, "continent": "x",
                      "year": [2000, 2001, 2002, 2003] * 2, "coal": [10.0, 20.0, 15.0, 5.0, .2, .3, .1, 0.0]})
    out = AD.coal_peak(p, min_peak=1.0)
    assert list(out["iso_3_code"]) == ["A"]
    r = out.iloc[0]
    assert r["coal_peak_year"] == 2001 and r["fall_from_peak_pct"] == pytest.approx(-75.0) and r["status"] == "past peak"


def test_anomaly_detector_flags_injected_spike():
    rng = np.random.default_rng(3)
    rows = []
    for i in range(30):
        gen, ren = 100.0 + i, 20.0
        for yr in range(2000, 2025):
            gen *= 1 + rng.normal(0.02, 0.01)
            ren += rng.normal(0.3, 0.2)
            spike = (i == 7 and yr == 2015)
            rows.append({"iso_3_code": f"C{i}", "area": f"C{i}", "year": yr, "total_generation": gen * (3 if spike else 1),
                         "renewable_share": ren + (40 if spike else 0), "emissions_intensity_gco2e_kwh": 400 + rng.normal(0, 5)})
    a = AD.detect_anomalies(pd.DataFrame(rows))
    hit = a[(a["iso_3_code"] == "C7") & (a["year"] == 2015)]
    assert len(hit) == 1 and hit["n_flags"].iloc[0] == 2


# ------------------------------------------------------------ real data
@pytest.fixture(scope="session")
def adv(tables):
    return AD.run_advanced(tables["cy"], tables["gy"], tables["snap"])


def test_iso3_codes_validated(cleaned):
    assert invalid_codes(cleaned.loc[cleaned["is_country"], "iso_3_code"].unique()) == []
    assert invalid_codes(["ZZZ", "USA", "XKX"]) == ["ZZZ"]


def test_world_decomposition_adds_up_and_matches_data(adv, tables):
    d = adv["decomp_world"]
    assert (d["check_sum_gap"].abs() < 1e-6).all()
    cye = adv["country_year_enriched"]
    p = cye[cye["in_balanced_sample"] == True]  # noqa: E712
    row = d[d["period"] == "2015-2024"].iloc[0]
    e = p.groupby("year")["emissions_total_mtco2e"].sum()
    # same set of countries must be used on both sides; compare only on the countries the decomposition used
    used = AD.decompose_countries(p, 2015, 2024)["iso_3_code"]
    pe = p[p["iso_3_code"].isin(used)].groupby("year")["emissions_total_mtco2e"].sum()
    assert row["total"] == pytest.approx(pe[2024] - pe[2015], abs=1e-6)


def test_clusters_cover_large_countries_and_are_reproducible(adv, tables):
    cl = adv["clusters"]
    assert cl["cluster_name"].nunique() == adv["cluster_centroids"]["cluster_name"].nunique() == cl["cluster"].nunique()
    big = tables["snap"][tables["snap"]["total_generation"] >= C.MIN_TWH_FOR_SHARE_RANKING]["iso_3_code"]
    assert set(cl["iso_3_code"]) <= set(big)
    sizes = cl["cluster"].value_counts().sort_index()
    assert sizes.is_monotonic_decreasing                                # cluster 0 is the largest
    again, _, _ = AD.cluster_countries(adv["country_year_enriched"].query("year == 2024"))
    assert again["cluster"].tolist() == cl["cluster"].tolist()


def test_no_2025_and_no_provisional_in_advanced_outputs(adv):
    assert adv["sigma_convergence"]["year"].max() == 2024
    assert adv["anomalies"]["year"].max() <= 2024
    assert adv["coal_peak"]["coal_peak_year"].max() <= 2024


def test_diversification_bounds_real(adv):
    d = adv["diversification_2024"]
    assert d["hhi"].between(1 / 9 - 1e-9, 1 + 1e-9).all()
    assert d["effective_sources"].between(1 - 1e-9, 9 + 1e-9).all()
    assert d["shannon_norm"].between(-1e-9, 1 + 1e-9).all()
