"""Phase 2: data quality checks. Each check returns a dict:
{name, passed, n_issues, message}. run_all_checks() returns them as a DataFrame,
and the same functions are reused by the pytest suite (Phase 12)."""
from __future__ import annotations

import pandas as pd

from . import config as C

KEY = ["area", "year", "electricity_source"]


def _result(name: str, passed: bool, n_issues: int, message: str) -> dict:
    return {"name": name, "passed": bool(passed), "n_issues": int(n_issues), "message": message}


def country_wide(df: pd.DataFrame, value: str = "generation_twh") -> pd.DataFrame:
    """Countries only, one row per country-year, one column per source_key."""
    c = df[df["is_country"]]
    return c.pivot(index=["iso_3_code", "year"], columns="source_key", values=value)


# ---------------------------------------------------------------- structure
def check_duplicates(df):
    n = int(df.duplicated(KEY).sum())
    return _result("no_duplicates", n == 0, n, f"{n} duplicate area-year-source rows")


def check_iso_codes(df):
    c = df[df["is_country"]]
    missing = int(c["iso_3_code"].isna().sum())
    bad_len = int((c["iso_3_code"].dropna().str.len() != 3).sum())
    codes = c.drop_duplicates(["iso_3_code", "area"])
    multi_name = int((codes.groupby("iso_3_code")["area"].nunique() > 1).sum())
    multi_code = int((codes.groupby("area")["iso_3_code"].nunique() > 1).sum())
    n = missing + bad_len + multi_name + multi_code
    return _result("valid_iso_codes", n == 0, n,
                   f"missing={missing}, wrong length={bad_len}, codes with >1 name={multi_name}, names with >1 code={multi_code}")


def check_regions_have_no_iso(df):
    r = df[~df["is_country"]]
    n = int(r["iso_3_code"].notna().sum())
    return _result("regions_have_no_iso_code", n == 0, n, f"{n} region rows carry an ISO code")


# ---------------------------------------------------------------- hierarchy
def _hierarchy(df, parts, whole, name, tol=0.05):
    w = country_wide(df)
    need = [*parts, whole]
    if any(k not in w.columns for k in need):
        return _result(name, False, 0, f"missing columns for {need}")
    sub = w[need].dropna()
    diff = (sub[parts].sum(axis=1) - sub[whole]).abs()
    n = int((diff > tol).sum())
    return _result(name, n == 0, n,
                   f"{n} of {len(sub)} country-years differ by more than {tol} TWh (max gap {diff.max():.3f} TWh)")


def check_fossil_plus_clean(df, tol=0.05):
    return _hierarchy(df, ["fossil", "clean"], "total_generation", "fossil_plus_clean_equals_total", tol)


def check_renewables_plus_nuclear(df, tol=0.05):
    return _hierarchy(df, ["renewables", "nuclear"], "clean", "renewables_plus_nuclear_equals_clean", tol)


def check_solar_plus_wind(df, tol=0.05):
    return _hierarchy(df, ["solar", "wind"], "wind_and_solar", "solar_plus_wind_equals_wind_and_solar", tol)


def check_demand_identity(df, tol=0.05):
    w = country_wide(df)
    if not {"demand", "total_generation", "net_imports"} <= set(w.columns):
        return _result("demand_equals_generation_plus_imports", False, 0, "columns missing")
    sub = w[["demand", "total_generation", "net_imports"]].dropna()
    diff = (sub["total_generation"] + sub["net_imports"] - sub["demand"]).abs()
    n = int((diff > tol).sum())
    return _result("demand_equals_generation_plus_imports", n == 0, n,
                   f"{n} of {len(sub)} country-years differ by more than {tol} TWh (max gap {diff.max():.3f})")


def country_vs_world(df, years=None) -> pd.DataFrame:
    """% gap between the sum of countries and the published World row."""
    tot = df[df["electricity_source"] == "Total generation"]
    cty = tot[tot["is_country"]].groupby("year")["generation_twh"].sum()
    world = tot[tot["area"] == "World"].set_index("year")["generation_twh"]
    gap = ((cty - world) / world * 100).rename("gap_pct")
    out = pd.concat([cty.rename("countries_sum_twh"), world.rename("world_twh"), gap], axis=1)
    return out if years is None else out.loc[years]


def check_countries_vs_world(df, max_gap_pct=1.0):
    g = country_vs_world(df, range(2000, C.LAST_COMPLETE_YEAR + 1))
    n = int((g["gap_pct"].abs() > max_gap_pct).sum())
    return _result("countries_sum_close_to_world", n == 0, n,
                   f"accepted gap {max_gap_pct}%; years above: {n}; max gap {g['gap_pct'].abs().max():.2f}% "
                   f"(2024: {g.loc[C.LAST_COMPLETE_YEAR, 'gap_pct']:.2f}%)")


# ---------------------------------------------------------------- values
def check_share_range(df, max_share=100.5, min_twh=0.1):
    """Shares of the generation MIX (individual sources and totals) must lie in 0-100.
    Demand and Net imports are excluded: the file expresses them relative to total
    generation, so Demand can be above 100% and Net imports negative. Values a
    little above 100 on tiny bases (< min_twh) are rounding and are not counted."""
    col = "share_of_generation_pct" if "share_of_generation_pct" in df else "share_of_generation"
    mix = df[(df["source_type"] != "other") & df[col].notna()]
    bad = mix[(mix[col] < -0.01) | (mix[col] > max_share)]
    bad = bad[bad["generation_twh"].abs() >= min_twh]
    tiny = int(((mix[col] > 100.01) & (mix[col] <= max_share)).sum())
    return _result("shares_between_0_and_100", len(bad) == 0, len(bad),
                   f"{len(bad)} mix-share values outside 0-{max_share}; {tiny} values of 100.01-{max_share} "
                   f"are rounding on tiny bases. Demand/Net imports shares excluded (relative to generation).")


def check_negative_generation(df):
    g = df[(df["source_type"] != "other") & (df["generation_twh"] < -1e-9)]
    return _result("no_negative_generation", len(g) == 0, len(g),
                   f"{len(g)} negative generation rows (Net imports excluded: negatives there are valid)")


def check_intensity_range(df, lo=0, hi=1500):
    s = df.loc[df["electricity_source"] == "Total generation", "emissions_intensity_gco2e_kwh"].dropna()
    n = int((~s.between(lo, hi)).sum())
    return _result("intensity_plausible", n == 0, n,
                   f"{n} total-generation intensities outside {lo}-{hi} gCO2e/kWh (max {s.max():.0f})")


def check_big_jumps(df, pct=200, min_twh=10):
    """Flag country total-generation jumps above pct % (informational: often series breaks)."""
    t = df[(df["is_country"]) & (df["electricity_source"] == "Total generation")].sort_values(["iso_3_code", "year"])
    prev = t.groupby("iso_3_code")["generation_twh"].shift()
    jump = ((t["generation_twh"] - prev) / prev * 100).abs()
    hit = t[(jump > pct) & (prev >= min_twh)]
    names = ", ".join(f"{r.area} {r.year}" for r in hit.itertuples())
    return _result("no_extreme_jumps", len(hit) == 0, len(hit),
                   f"{len(hit)} country-years with total generation change above {pct}% (base >= {min_twh} TWh): {names or '-'}. "
                   "Probable series break (e.g. German reunification 1990): do not use as a growth rate.")


def check_zero_collapse(df):
    t = df[(df["is_country"]) & (df["electricity_source"] == "Total generation")].sort_values(["iso_3_code", "year"])
    prev = t.groupby("iso_3_code")["generation_twh"].shift()
    n = int(((t["generation_twh"] == 0) & (prev > 1)).sum())
    return _result("no_sudden_drop_to_zero", n == 0, n, f"{n} country-years where generation drops from >1 TWh to 0")


# ---------------------------------------------------------------- coverage / flags
def coverage_by_year(df) -> pd.DataFrame:
    t = df[(df["is_country"]) & (df["electricity_source"] == "Total generation") & df["generation_twh"].notna()]
    return t.groupby("year")["iso_3_code"].nunique().rename("n_countries").to_frame()


def check_coverage(df, thin_below=100):
    cov = coverage_by_year(df)["n_countries"]
    thin = [int(y) for y in cov[cov < thin_below].index]
    return _result("coverage_flagged", True, len(thin),
                   f"{len(thin)} years have fewer than {thin_below} countries with total generation: "
                   f"{min(thin) if thin else '-'}-{max(y for y in thin if y < 2025) if thin else '-'} and 2025. "
                   f"2024: {int(cov.get(2024, 0))} countries, 2025: {int(cov.get(C.PROVISIONAL_YEAR, 0))} (provisional). "
                   "Use balanced samples for long trends.")


def check_flags_constant(df):
    c = df[df["is_country"]]
    flags = [f for f in C.GROUP_FLAGS.values() if f in c.columns]
    n = sum(int((c.groupby("iso_3_code")[f].nunique() > 1).sum()) for f in flags)
    return _result("membership_flags_constant_over_time", n == 0, n,
                   "flags never change within a country => they are CURRENT membership, not historical" if n == 0
                   else f"{n} countries with changing flags")


def oecd_late_joiners(df) -> pd.DataFrame:
    c = df[df["is_country"] & df["oecd_member"]].drop_duplicates("iso_3_code")
    out = c[c["iso_3_code"].isin(C.OECD_JOIN_AFTER_1990)][["iso_3_code", "area"]].copy()
    out["joined_oecd"] = out["iso_3_code"].map(C.OECD_JOIN_AFTER_1990)
    return out.sort_values("joined_oecd").reset_index(drop=True)


def missing_report(df) -> pd.DataFrame:
    m = df.isna().sum().rename("missing").to_frame()
    m["pct"] = (m["missing"] / len(df) * 100).round(2)
    return m[m["missing"] > 0].sort_values("missing", ascending=False)


def missing_by(df, col="capacity_gw", by="electricity_source") -> pd.DataFrame:
    g = df.groupby(by)[col].apply(lambda s: s.isna().mean() * 100).round(1)
    return g.rename(f"{col}_missing_pct").sort_values(ascending=False).to_frame()


ALL_CHECKS = [
    check_duplicates, check_iso_codes, check_regions_have_no_iso, check_fossil_plus_clean,
    check_renewables_plus_nuclear, check_solar_plus_wind, check_demand_identity,
    check_countries_vs_world, check_share_range, check_negative_generation,
    check_intensity_range, check_big_jumps, check_zero_collapse, check_coverage, check_flags_constant,
]


def run_all_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Re-run every check with one call."""
    return pd.DataFrame([f(df) for f in ALL_CHECKS])


def write_quality_report(df: pd.DataFrame, results: pd.DataFrame, path) -> str:
    fine = results[results["passed"]]
    flawed = results[~results["passed"]]
    miss = missing_report(df)
    lines = ["# Data quality report", "",
             f"Rows: {len(df):,}. Columns: {df.shape[1]}. Checks run: {len(results)}.", "",
             "## What is fine", ""]
    lines += [f"- **{r['name']}**: {r['message']}" for _, r in fine.iterrows()] or ["- (none)"]
    lines += ["", "## What is flawed or needs care", ""]
    lines += [f"- **{r['name']}**: {r['message']}" for _, r in flawed.iterrows()] or ["- (no check failed)"]
    lines += ["", "Missing values (counts and share of all rows):", ""]
    lines += [f"- `{i}`: {int(r['missing']):,} ({r['pct']}%)" for i, r in miss.iterrows()]
    lines += ["", "## What we will do about it", "",
              "- Keep missing values as missing; never fill with zero. Always report how many countries a capacity figure covers.",
              "- Keep negative Net imports (net exporters).",
              "- Use countries only for totals and rankings; never add overlapping groups.",
              "- Treat 2025 as provisional: excluded from rankings, growth and forecasts.",
              "- Use the balanced sample (countries present every year 2000-2024) for long trends.",
              "- Membership flags are current membership; a year-aware OECD flag (`oecd_member_in_year`) is built from join years.",
              "- Accepted gap between the sum of countries and the World row: 1% (2000-2024)."]
    text = "\n".join(lines) + "\n"
    from pathlib import Path
    Path(path).write_text(text, encoding="utf-8")
    return text
