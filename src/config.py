"""Project-wide settings, constants and column descriptions.

Everything that more than one module needs lives here so that definitions
(for example which sources are individual and which are totals) are written once.
"""
from __future__ import annotations

import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths (work the same on a laptop, in Google Colab and in GitHub Actions)
# ----------------------------------------------------------------------------
ROOT = Path(os.environ.get("GEA_ROOT", Path(__file__).resolve().parents[1]))
RAW_CSV = ROOT / "data" / "raw" / "release_generation_yearly_global.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
ANALYTICAL_DIR = ROOT / "data" / "analytical"
FIG_DIR = ROOT / "outputs" / "figures"
REPORT_DIR = ROOT / "outputs" / "reports"
POWERBI_DIR = ROOT / "outputs" / "powerbi"
DOCS_DIR = ROOT / "docs"
CLEANED_PATH = PROCESSED_DIR / "electricity_cleaned.parquet"


def ensure_dirs() -> None:
    for d in (PROCESSED_DIR, ANALYTICAL_DIR, FIG_DIR, REPORT_DIR, POWERBI_DIR, DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# Analysis settings
# ----------------------------------------------------------------------------
FIRST_YEAR = 1985
LAST_COMPLETE_YEAR = 2024      # last year with broad country coverage
PROVISIONAL_YEAR = 2025        # incomplete: kept out of rankings, growth and forecasts
BALANCED_START = 2000          # balanced panel: same countries in every year 2000-2024
MIN_TWH_FOR_SHARE_RANKING = 1.0
GROWTH_START = 2015            # growth window for rankings (2015 -> 2024)
HOURS_IN_YEAR = 8760
FORECAST_TEST_YEARS = 5
FORECAST_HORIZON = 10
RANDOM_SEED = 42

# ----------------------------------------------------------------------------
# Sources: individual, totals, other. Never add individuals + totals together.
# ----------------------------------------------------------------------------
INDIVIDUAL = ["Solar", "Wind", "Hydro", "Bioenergy", "Other renewables",
              "Nuclear", "Coal", "Gas", "Other fossil"]
TOTALS = ["Wind and solar", "Hydro, bioenergy and other renewables",
          "Renewables", "Clean", "Fossil", "Total generation"]
OTHER = ["Demand", "Net imports"]
RENEWABLE_PARTS = ["Solar", "Wind", "Hydro", "Bioenergy", "Other renewables"]
FOSSIL_PARTS = ["Coal", "Gas", "Other fossil"]

# Region system used for the whole analysis (guide, Phase 6B): Continent.
# Reason: it has one clean label per country and no overlap; Ember region splits
# Asia into Middle East / Asia and merges Americas differently.
REGION_COLUMN = "continent"

# Group flags in the cleaned layer (all are CURRENT membership, not historical)
GROUP_FLAGS = {"EU": "eu_member", "OECD": "oecd_member", "G20": "g20_member",
               "G7": "g7_member", "ASEAN": "asean_member"}

# OECD members that joined after 1990 (ISO3 -> join year). Used to build a
# historical OECD flag, because the file only has today's membership.
OECD_JOIN_AFTER_1990 = {
    "MEX": 1994, "CZE": 1995, "HUN": 1996, "POL": 1996, "KOR": 1996,
    "SVK": 2000, "CHL": 2010, "SVN": 2010, "ISR": 2010, "EST": 2010,
    "LVA": 2016, "LTU": 2018, "COL": 2020, "CRI": 2021,
}

# G7 members (ISO3) used to cross-check the file's flags
G7_ISO = ["CAN", "FRA", "DEU", "ITA", "JPN", "GBR", "USA"]

# Series used for forecasting (world + large economies with complete history)
FORECAST_ENTITIES_COUNTRIES = ["USA", "CHN", "IND", "DEU", "BRA"]

# ----------------------------------------------------------------------------
# Data dictionary text (raw column name -> (meaning, unit, warning))
# ----------------------------------------------------------------------------
COLUMN_INFO = {
    "Area": ("Country, economy, region or group name", "text",
             "Names are not stable labels; join on ISO 3 code."),
    "ISO 3 code": ("Three-letter country code", "text",
                   "Empty for region and group rows."),
    "Year": ("Calendar year", "year", "2025 is incomplete (provisional)."),
    "Area type": ("'Country or economy' or 'Region'", "text",
                  "Never add countries and regions together."),
    "Electricity source": ("Source or aggregate category (17 values)", "text",
                           "Individual sources and totals share one column: do not double count."),
    "Is aggregated source": ("True for totals built from other sources", "bool",
                             "Net imports is marked False but is not a generation source."),
    "Generation (TWh)": ("Electricity generated (Demand and Net imports rows: TWh too)", "TWh",
                         "Net imports can be negative (net exporter): valid."),
    "Generation YoY change (TWh)": ("Year-on-year change in generation", "TWh",
                                    "Empty for the first year of a series."),
    "Generation YoY change (%)": ("Year-on-year change in generation", "%",
                                  "Huge percentages on tiny bases are not meaningful."),
    "Share of generation (%)": ("Share of total generation", "%", "Checks should stay within 0-100."),
    "Share of generation YoY change (% points)": ("Change in share vs previous year", "% points", ""),
    "Capacity (GW)": ("Installed capacity", "GW",
                      "Missing for many rows (Demand, Net imports, some countries): missing is not zero."),
    "Emissions (MtCO2e)": ("Electricity-related emissions", "MtCO2e", ""),
    "Emissions YoY change (MtCO2e)": ("Year-on-year change in emissions", "MtCO2e", ""),
    "Emissions YoY change (%)": ("Year-on-year change in emissions", "%", ""),
    "Share of emissions (%)": ("Share of total electricity emissions", "%", ""),
    "Emissions intensity (gCO2e/kWh)": ("Emissions per kWh generated", "gCO2e/kWh",
                                        "Missing where generation is zero or emissions unknown."),
    "Continent": ("Continent label of the country", "text",
                  "Empty for region/group rows; no separate Latin America label."),
    "Ember region": ("Ember's regional grouping", "text", "Empty for region/group rows."),
    "EU member": ("Current EU membership flag", "bool", "Constant over time: not historical."),
    "OECD member": ("Current OECD membership flag", "bool", "Constant over time: not historical."),
    "G20 member": ("Current G20 membership flag", "bool", "Constant over time: not historical."),
    "G7 member": ("Current G7 membership flag", "bool", "Constant over time: not historical."),
    "ASEAN member": ("Current ASEAN membership flag", "bool", "Constant over time: not historical."),
}

# Values quoted in the project guide for World / Africa 2024: used as a sanity
# check that our own calculations reproduce the published numbers.
GUIDE_REFERENCE_2024 = {
    "world_total_twh": 31121,
    "world_fossil_share": 59.3,
    "world_renewable_share": 31.8,
    "world_clean_share": 40.7,
    "world_coal_share": 34.2,
    "world_emissions_mt": 14702,
    "world_intensity": 472,
    "africa_total_twh": 975,
    "africa_renewable_share": 25.8,
    "africa_fossil_share": 73.4,
}
