"""Data quality tests on the real dataset (Phase 2 checks reused as automated tests)."""
import pytest

from src import checks as K
from src import config as C


def test_no_duplicates(cleaned):
    assert not cleaned.duplicated(["area", "year", "electricity_source"]).any()


def test_fossil_plus_clean_is_total(cleaned):
    assert K.check_fossil_plus_clean(cleaned)["passed"]


def test_renewables_plus_nuclear_is_clean(cleaned):
    assert K.check_renewables_plus_nuclear(cleaned)["passed"]


def test_solar_plus_wind_is_wind_and_solar(cleaned):
    assert K.check_solar_plus_wind(cleaned)["passed"]


def test_demand_identity(cleaned):
    assert K.check_demand_identity(cleaned)["passed"]


def test_shares_in_range_for_the_mix(cleaned):
    assert K.check_share_range(cleaned)["passed"]


def test_valid_iso_codes(cleaned):
    assert K.check_iso_codes(cleaned)["passed"]


def test_country_rows_do_not_include_region_names(cleaned):
    regions = set(cleaned.loc[~cleaned["is_country"], "area"])
    assert not (set(cleaned.loc[cleaned["is_country"], "area"]) & regions)


def test_countries_sum_close_to_world(cleaned):
    assert K.check_countries_vs_world(cleaned)["passed"]


def test_negative_net_imports_are_kept(cleaned):
    n = ((cleaned["electricity_source"] == "Net imports") & (cleaned["generation_twh"] < 0)).sum()
    assert n == 1401


def test_missing_values_not_filled_with_zero(cleaned):
    assert cleaned["capacity_gw"].isna().sum() == 28282
    assert cleaned["emissions_mtco2e"].isna().sum() == 6307


def test_2025_is_provisional(cleaned):
    assert cleaned.loc[cleaned["year"] == 2025, "is_provisional"].all()
    assert not cleaned.loc[cleaned["year"] != 2025, "is_provisional"].any()


def test_membership_flags_constant(cleaned):
    assert K.check_flags_constant(cleaned)["passed"]


def test_all_checks_run(cleaned):
    res = K.run_all_checks(cleaned)
    assert len(res) == len(K.ALL_CHECKS)
    assert {"name", "passed", "n_issues", "message"} <= set(res.columns)


def test_world_2024_matches_guide(tables):
    """Our own calculations must reproduce the numbers quoted in the project guide."""
    gy = tables["gy"]
    w = gy[(gy["area"] == "World") & (gy["year"] == 2024)].iloc[0]
    ref = C.GUIDE_REFERENCE_2024
    assert w["total_generation"] == pytest.approx(ref["world_total_twh"], abs=1)
    assert w["fossil_share"] == pytest.approx(ref["world_fossil_share"], abs=0.1)
    assert w["renewable_share"] == pytest.approx(ref["world_renewable_share"], abs=0.1)
    assert w["clean_share"] == pytest.approx(ref["world_clean_share"], abs=0.1)
    assert w["coal_share"] == pytest.approx(ref["world_coal_share"], abs=0.1)
    assert w["emissions_total_mtco2e"] == pytest.approx(ref["world_emissions_mt"], abs=1)
    assert w["emissions_intensity_gco2e_kwh"] == pytest.approx(ref["world_intensity"], abs=1)
    a = gy[(gy["area"] == "Africa") & (gy["year"] == 2024)].iloc[0]
    assert a["total_generation"] == pytest.approx(ref["africa_total_twh"], abs=1)
    assert a["renewable_share"] == pytest.approx(ref["africa_renewable_share"], abs=0.1)
    assert a["fossil_share"] == pytest.approx(ref["africa_fossil_share"], abs=0.1)


def test_snapshot_excludes_2025(tables):
    assert tables["snap"]["year"].eq(2024).all()
    assert len(tables["snap"]) == 194


def test_calculated_shares_match_dataset(cleaned, tables):
    from src.analysis import verify_shares
    v = verify_shares(cleaned, tables["cy"])
    assert (v["max_diff_pp_countries_ge_1twh"] < 0.1).all()
