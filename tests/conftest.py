import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.cleaning import add_balanced_flag, add_helpers, add_historical_oecd_flag, clean_names, load_raw, standardise_types  # noqa: E402

RAW_EXISTS = C.RAW_CSV.exists()


@pytest.fixture(scope="session")
def cleaned():
    if not RAW_EXISTS:
        pytest.skip("raw CSV not in data/raw (download it first, see README)")
    from src.cleaning import run_cleaning
    return run_cleaning(load_raw(), save=False)[0]


@pytest.fixture(scope="session")
def tables(cleaned):
    from src import tables as T
    cy = T.build_country_year(cleaned)
    return {"cy": cy, "gy": T.build_group_year(cleaned), "snap": T.build_snapshot(cy)}


def make_fake_raw():
    """Two countries (AAA, BBB) + a World row, 2 years, known numbers. AAA: solar 10, coal 30 => total 40."""
    rows = []
    flags = dict(zip(["EU member", "OECD member", "G20 member", "G7 member", "ASEAN member"], [False, True, False, False, False]))

    def add(area, iso, year, atype, src, gen, cap=np.nan, em=np.nan, share=np.nan):
        rows.append({"Area": area, "ISO 3 code": iso, "Year": year, "Area type": atype, "Electricity source": src,
                     "Is aggregated source": src in C.TOTALS, "Generation (TWh)": gen, "Capacity (GW)": cap,
                     "Emissions (MtCO2e)": em, "Emissions intensity (gCO2e/kWh)": np.nan,
                     "Share of generation (%)": share, "Continent": "Africa" if iso else np.nan,
                     "Ember region": "Africa" if iso else np.nan, **flags})

    for area, iso, mult in [("Aaa", "AAA", 1.0), ("Bbb", "BBB", 2.0)]:
        for year in (2023, 2024):
            g = {"Solar": 10 * mult, "Wind": 0, "Hydro": 0, "Bioenergy": 0, "Other renewables": 0, "Nuclear": 0,
                 "Coal": 30 * mult, "Gas": 0, "Other fossil": 0}
            ren = g["Solar"]
            tot = sum(g.values())
            for s, v in g.items():
                add(area, iso, year, "Country or economy", s, v, cap=5 * mult if s == "Solar" else np.nan)
            add(area, iso, year, "Country or economy", "Wind and solar", g["Solar"])
            add(area, iso, year, "Country or economy", "Hydro, bioenergy and other renewables", 0)
            add(area, iso, year, "Country or economy", "Renewables", ren)
            add(area, iso, year, "Country or economy", "Clean", ren)
            add(area, iso, year, "Country or economy", "Fossil", tot - ren)
            add(area, iso, year, "Country or economy", "Total generation", tot, em=30 * mult)
            add(area, iso, year, "Country or economy", "Demand", tot)
            add(area, iso, year, "Country or economy", "Net imports", 0)
    for year in (2023, 2024):
        add("World", np.nan, year, "Region", "Total generation", 120)
        add("World", np.nan, year, "Region", "Renewables", 30)
    return pd.DataFrame(rows)


@pytest.fixture
def fake_cleaned():
    d = add_historical_oecd_flag(add_balanced_flag(add_helpers(standardise_types(clean_names(make_fake_raw())))))
    return d
