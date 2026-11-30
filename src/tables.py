"""Phase 4: the analytical layer (country-year, group-year, balanced panel, snapshot)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .cleaning import slug

ID = ["iso_3_code", "area", "year"]
GEN_KEYS = [slug(s) for s in C.INDIVIDUAL + C.TOTALS + C.OTHER]
LABEL_COLS = ["continent", "ember_region", "eu_member", "oecd_member", "g20_member", "g7_member", "asean_member"]


def add_shares(t: pd.DataFrame) -> pd.DataFrame:
    """Shares (%) calculated by us from generation: renewable, fossil, clean, solar, wind, hydro ..."""
    t = t.copy()
    tot = t["total_generation"].where(t["total_generation"] > 0)
    for key in ["renewables", "fossil", "clean", "solar", "wind", "hydro", "bioenergy", "nuclear",
                "coal", "gas", "wind_and_solar"]:
        if key in t.columns:
            name = {"renewables": "renewable", "fossil": "fossil", "clean": "clean"}.get(key, key)
            t[f"{name}_share"] = t[key] / tot * 100
    return t


def _pivot(df, value, prefix="", keys=None):
    p = df.pivot(index=ID if df["is_country"].all() else ["area", "year"], columns="source_key", values=value)
    if keys is not None:
        p = p[[k for k in keys if k in p.columns]]
    return p.add_prefix(prefix)


def build_country_year(df: pd.DataFrame) -> pd.DataFrame:
    """One row per country and year: generation by source, totals, demand, net imports,
    capacity (cap_*), emissions and intensity, labels and flags. Countries only."""
    c = df[df["is_country"]]
    gen = _pivot(c, "generation_twh", keys=GEN_KEYS)
    cap = _pivot(c, "capacity_gw", prefix="cap_", keys=[slug(s) for s in C.INDIVIDUAL + C.TOTALS])
    em = _pivot(c, "emissions_mtco2e", prefix="emis_", keys=[slug(s) for s in C.INDIVIDUAL + C.TOTALS])
    em = em.rename(columns={"emis_total_generation": "emissions_total_mtco2e"})
    inten = (c[c["electricity_source"] == "Total generation"]
             .set_index(ID)["emissions_intensity_gco2e_kwh"].rename("emissions_intensity_gco2e_kwh"))
    t = gen.join(cap).join(em).join(inten).reset_index()
    labels = c.drop_duplicates("iso_3_code").set_index("iso_3_code")[LABEL_COLS]
    t = t.join(labels, on="iso_3_code")
    flags = (c.drop_duplicates(["iso_3_code", "year"])
             .set_index(["iso_3_code", "year"])[["is_provisional", "in_balanced_sample", "oecd_member_in_year"]])
    t = t.join(flags, on=["iso_3_code", "year"])
    t = add_shares(t)
    return t.sort_values(["iso_3_code", "year"]).reset_index(drop=True)


def build_group_year(df: pd.DataFrame) -> pd.DataFrame:
    """Published group rows: World, continents, G20, G7, OECD, EU, ASEAN, AU, MENA, ... (they overlap!)."""
    g = df[~df["is_country"]]
    gen = g.pivot(index=["area", "year"], columns="source_key", values="generation_twh")
    gen = gen[[k for k in GEN_KEYS if k in gen.columns]]
    em = g[g["electricity_source"] == "Total generation"].set_index(["area", "year"])[
        ["emissions_mtco2e", "emissions_intensity_gco2e_kwh"]].rename(columns={"emissions_mtco2e": "emissions_total_mtco2e"})
    t = add_shares(gen.join(em).reset_index())
    t["is_provisional"] = t["year"].eq(C.PROVISIONAL_YEAR)
    return t.sort_values(["area", "year"]).reset_index(drop=True)


def build_balanced_panel(cy: pd.DataFrame, start=C.BALANCED_START, end=C.LAST_COMPLETE_YEAR) -> pd.DataFrame:
    """Only countries with total generation in every year start..end."""
    w = cy[cy["year"].between(start, end)]
    n = w.groupby("iso_3_code")["total_generation"].apply(lambda s: s.notna().sum())
    keep = n[n == end - start + 1].index
    return w[w["iso_3_code"].isin(keep)].reset_index(drop=True)


def build_snapshot(cy: pd.DataFrame, year=C.LAST_COMPLETE_YEAR) -> pd.DataFrame:
    s = cy[cy["year"] == year].copy()
    return s[s["total_generation"].notna()].reset_index(drop=True)


def country_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Region and group labels per country. Flags are CURRENT membership, not historical."""
    c = df[df["is_country"]].drop_duplicates("iso_3_code")
    out = c[["iso_3_code", "area", *LABEL_COLS]].reset_index(drop=True)
    out.attrs["note"] = "Membership flags are current membership and do not change over time."
    return out


# ------------------------------------------------------------------ growth
def cagr(start_value, end_value, n_years):
    """Compound annual growth rate (fraction). NaN when the start value is not positive."""
    start_value = np.asarray(start_value, dtype=float)
    end_value = np.asarray(end_value, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(start_value > 0, (end_value / start_value) ** (1 / n_years) - 1, np.nan)
    return out if out.ndim else float(out)


def add_growth(t: pd.DataFrame, cols, by="iso_3_code") -> pd.DataFrame:
    """Year-on-year change (absolute and %) and five-year change for each column.
    Computed only across consecutive years so gaps do not create fake changes."""
    t = t.sort_values([by, "year"]).copy()
    for col in cols:
        g = t.groupby(by)[col]
        prev1 = g.shift(1).where(t["year"] - t.groupby(by)["year"].shift(1) == 1)
        prev5 = g.shift(5).where(t["year"] - t.groupby(by)["year"].shift(5) == 5)
        t[f"{col}_yoy_change"] = t[col] - prev1
        t[f"{col}_yoy_pct"] = np.where(prev1 > 0, (t[col] - prev1) / prev1 * 100, np.nan)
        t[f"{col}_5y_change"] = t[col] - prev5
    return t


def growth_table(cy: pd.DataFrame, col: str, start: int, end: int, min_start: float = 0.0) -> pd.DataFrame:
    """Start value, end value, absolute change and CAGR for one column between two years."""
    a = cy[cy["year"] == start].set_index("iso_3_code")[col]
    b = cy[cy["year"] == end].set_index("iso_3_code")[col]
    out = pd.concat([a.rename("start"), b.rename("end")], axis=1).dropna()
    out["abs_change"] = out["end"] - out["start"]
    out["cagr_pct"] = np.where(out["start"] > min_start, cagr(out["start"], out["end"], end - start) * 100, np.nan)
    names = cy.drop_duplicates("iso_3_code").set_index("iso_3_code")["area"]
    return out.join(names).reset_index()


def save_tables(tables: dict, folder=C.ANALYTICAL_DIR) -> None:
    C.ensure_dirs()
    for name, t in tables.items():
        t.to_csv(folder / f"{name}.csv", index=False)
