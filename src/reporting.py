"""Documentation and report helpers generated from code (Phases 1, 11, 13), so every
number in the written report is traceable to a function and a table."""
from __future__ import annotations

import pandas as pd

from . import config as C


def data_dictionary(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in raw.columns:
        meaning, unit, warn = C.COLUMN_INFO.get(col, ("", "", ""))
        rows.append({"column": col, "dtype": str(raw[col].dtype), "meaning": meaning, "unit": unit,
                     "missing": int(raw[col].isna().sum()), "missing_pct": round(raw[col].isna().mean() * 100, 2),
                     "can_be_empty": bool(raw[col].isna().any()), "warning": warn})
    return pd.DataFrame(rows)


def write_data_dictionary(raw: pd.DataFrame, path) -> None:
    d = data_dictionary(raw)
    lines = ["# Data dictionary", "", f"File: `release_generation_yearly_global.csv` - {len(raw):,} rows, {raw.shape[1]} columns.",
             "One row = one area, in one year, for one electricity source.", "",
             "| Column | Type | Meaning | Unit | Missing | Can be empty | Warning |", "|---|---|---|---|---|---|---|"]
    for r in d.itertuples():
        lines.append(f"| {r.column} | {r.dtype} | {r.meaning} | {r.unit} | {r.missing:,} ({r.missing_pct}%) | {'yes' if r.can_be_empty else 'no'} | {r.warning} |")
    lines += ["", "## Row and source types", "",
              f"- Individual sources: {', '.join(C.INDIVIDUAL)}.", f"- Totals (sums of the above): {', '.join(C.TOTALS)}.",
              f"- Other (not generation sources): {', '.join(C.OTHER)}.",
              "- `Share of generation (%)` for Demand and Net imports is relative to total generation: Demand can exceed 100% and Net imports can be negative.",
              "- Countries vs groups: `Area type` = 'Country or economy' or 'Region'. Groups overlap; never add them."]
    from pathlib import Path
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def key_figures(gy: pd.DataFrame, cy: pd.DataFrame, snap: pd.DataFrame, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Final table of key figures with the code that produces each one."""
    y = C.LAST_COMPLETE_YEAR
    w = gy[(gy["area"] == "World") & (gy["year"] == y)].iloc[0]
    a = gy[(gy["area"] == "Africa") & (gy["year"] == y)].iloc[0]
    w0 = gy[(gy["area"] == "World") & (gy["year"] == 2000)].iloc[0]
    top10 = snap.nlargest(10, "total_generation")["total_generation"].sum() / snap["total_generation"].sum() * 100
    n100 = int(((snap["total_generation"] >= C.MIN_TWH_FOR_SHARE_RANKING) & (snap["renewable_share"] >= 99.5)).sum())
    extra = []
    if df is not None:
        wd = df[(df["area"] == "World") & (df["year"] == y) & (df["source_type"] == "individual")].set_index("source_key")
        em = wd["emissions_mtco2e"]
        extra = [("World coal emissions 2024 (MtCO2e)", em["coal"], "Coal row, emissions_mtco2e"),
                 ("Coal share of world emissions 2024 (%)", em["coal"] / em.sum() * 100, "coal / sum of individual sources"),
                 ("Coal is the largest emitting source (1=yes)", float(em.idxmax() == "coal"), "idxmax of emissions by source"),
                 ("World solar capacity 2024 (GW)", wd.loc["solar", "capacity_gw"], "Solar row, capacity_gw")]
    rows = [
        ("Countries >= 1 TWh with renewable share >= 99.5% (2024)", n100, "snapshot filter"),
        ("World total generation 2024 (TWh)", w["total_generation"], "group_year[World, 2024].total_generation"),
        ("World total generation 2000 (TWh)", w0["total_generation"], "group_year[World, 2000].total_generation"),
        ("World fossil share 2024 (%)", w["fossil_share"], "fossil / total_generation"),
        ("World renewable share 2024 (%)", w["renewable_share"], "renewables / total_generation"),
        ("World renewable share 2000 (%)", w0["renewable_share"], "renewables / total_generation"),
        ("World clean share 2024 (%)", w["clean_share"], "clean / total_generation"),
        ("World coal share of generation 2024 (%)", w["coal_share"], "coal / total_generation"),
        ("World solar share 2024 (%)", w["solar_share"], "solar / total_generation"),
        ("World wind share 2024 (%)", w["wind_share"], "wind / total_generation"),
        ("World electricity emissions 2024 (MtCO2e)", w["emissions_total_mtco2e"], "Total generation row, emissions_mtco2e"),
        ("World emissions intensity 2024 (gCO2e/kWh)", w["emissions_intensity_gco2e_kwh"], "Total generation row, intensity"),
        ("Africa total generation 2024 (TWh)", a["total_generation"], "group_year[Africa, 2024]"),
        ("Africa renewable share 2024 (%)", a["renewable_share"], "renewables / total_generation"),
        ("Africa fossil share 2024 (%)", a["fossil_share"], "fossil / total_generation"),
        ("Top-10 generators' share of country total 2024 (%)", top10, "snapshot top 10 / sum of countries"),
        ("Countries with 2024 total generation", len(snap), "snapshot rows"),
        *extra,
    ]
    return pd.DataFrame(rows, columns=["metric", "value", "source_in_code"]).round({"value": 2})


def executive_summary_draft(kf: pd.DataFrame, rank: dict, etpi: pd.DataFrame, tests: pd.DataFrame,
                            corr: pd.DataFrame, acc: pd.DataFrame) -> str:
    """Draft only: numbers come from code; the wording must be reviewed and rewritten by the author."""
    k = kf.set_index("metric")["value"]
    top_vol = rank["renewable_generation"].iloc[0]
    c = corr.iloc[0]
    oecd = tests[(tests["group_a"] == "OECD") & (tests["variable"] == "renewable_share")].iloc[0]
    higher = "higher" if oecd["median_a"] > oecd["median_b"] else "lower"
    sig = "a statistically detectable" if oecd["p_value"] < 0.05 else "no statistically detectable"
    world_acc = acc[(acc["entity"] == "World") & (acc["variable"] == "total_generation")].sort_values("mae").iloc[0]
    beat = "beat" if world_acc["beats_naive"] else "did not beat"
    coal_line = ("Coal is the largest source of emissions" if k.get("Coal is the largest emitting source (1=yes)", 0) == 1
                 else "Coal is a major source of emissions")
    n100 = int(k["Countries >= 1 TWh with renewable share >= 99.5% (2024)"])
    return f"""# Executive summary (DRAFT - review and rewrite in your own words)

**Question.** How has the world's electricity mix, renewable energy and carbon intensity changed, and how do countries,
regions and groups compare?

**Data.** Global yearly electricity data, 1985-2024 (2025 is provisional and excluded). Countries and groups are
never mixed in totals; membership flags are current membership.

**Key findings (all numbers come from code, see `key_figures.csv`).**

1. World electricity generation rose from {k['World total generation 2000 (TWh)']:,.0f} TWh in 2000 to {k['World total generation 2024 (TWh)']:,.0f} TWh in 2024.
2. Renewables supplied {k['World renewable share 2024 (%)']:.1f}% of generation in 2024 (up from {k['World renewable share 2000 (%)']:.1f}% in 2000); solar and wind together about {k['World solar share 2024 (%)'] + k['World wind share 2024 (%)']:.1f}%. Fossil fuels still supplied {k['World fossil share 2024 (%)']:.1f}%.
3. Coal produced {k['World coal share of generation 2024 (%)']:.1f}% of electricity but {k['Coal share of world emissions 2024 (%)']:.0f}% of the {k['World electricity emissions 2024 (MtCO2e)']:,.0f} MtCO2e emitted. {coal_line}. World grid intensity was {k['World emissions intensity 2024 (gCO2e/kWh)']:.0f} gCO2e/kWh.
4. Rankings depend on the measure: {n100} countries of at least 1 TWh run on (almost) 100% renewables, mostly small hydro-rich systems, while {top_vol['area']} generates the most renewable electricity in absolute terms.
5. Across countries, renewable share and emissions intensity are strongly negatively related (Spearman {c['spearman_rho']:.2f}, n={int(c['n'])}); this is expected by construction and is not a causal claim. OECD members have a {higher} median renewable share than other economies ({sig} difference; effect size {oecd['rank_biserial']:.2f}, n={int(oecd['n_a'])} vs {int(oecd['n_b'])}; current membership).
6. Africa generated {k['Africa total generation 2024 (TWh)']:,.0f} TWh in 2024 with {k['Africa renewable share 2024 (%)']:.1f}% renewables, but its 51 countries differ greatly; Africa is not one market.

**Index and forecasts.** The Energy Transition Performance Index ranks {len(etpi)} countries; {etpi.iloc[0]['area']} is first with equal weights (rankings shift with weights: see the sensitivity table).
For the world series the best model (`{world_acc['model']}`, held-out MAPE {world_acc['mape_pct']:.1f}%) {beat} the naive baseline; forecasts are a continuation of past trends, not predictions. The 2020-2024 test window includes the COVID-19 shock.

**Limits.** Changing country coverage before 2000, current (not historical) membership flags, small-country effects, no population data in the file, countries are not independent observations.
"""
