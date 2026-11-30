"""Phase 3: raw -> cleaned layer. One reusable function per cleaning step.

Rules (see docs/methodology.md):
* the raw file is never edited;
* missing values stay missing (a missing capacity is not zero capacity);
* negative Net imports are valid and are kept;
* nothing is silently deleted: every step is written to the processing log.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def slug(text: str) -> str:
    """'Generation (TWh)' -> 'generation_twh'."""
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def load_raw(path: str | Path = C.RAW_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [slug(c) for c in df.columns]
    return df


def standardise_types(df: pd.DataFrame) -> pd.DataFrame:
    """Strip text, make year an integer and the member flags real booleans."""
    df = df.copy()
    for col in ("area", "iso_3_code", "area_type", "electricity_source", "continent", "ember_region"):
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()
            df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    df["year"] = df["year"].astype(int)
    for col in [c for c in df.columns if c.endswith("_member")] + ["is_aggregated_source"]:
        df[col] = df[col].astype(bool)
    return df


def add_helpers(df: pd.DataFrame) -> pd.DataFrame:
    """source_type, source_key, is_country and is_provisional helper columns."""
    df = df.copy()
    df["source_type"] = "individual"
    df.loc[df["electricity_source"].isin(C.TOTALS), "source_type"] = "total"
    df.loc[df["electricity_source"].isin(C.OTHER), "source_type"] = "other"
    df["source_key"] = df["electricity_source"].map(slug)
    df["is_country"] = df["area_type"].eq("Country or economy")
    df["is_provisional"] = df["year"].eq(C.PROVISIONAL_YEAR)
    return df


def add_balanced_flag(df: pd.DataFrame, start: int = C.BALANCED_START,
                      end: int = C.LAST_COMPLETE_YEAR) -> pd.DataFrame:
    """Mark country rows that belong to the balanced sample (total generation
    present in every year start..end). Group rows are always False."""
    df = df.copy()
    tot = df[(df["is_country"]) & (df["electricity_source"] == "Total generation")
             & (df["year"].between(start, end)) & (df["generation_twh"].notna())]
    counts = tot.groupby("iso_3_code")["year"].nunique()
    keep = set(counts[counts == (end - start + 1)].index)
    df["in_balanced_sample"] = df["is_country"] & df["iso_3_code"].isin(keep)
    return df


def add_historical_oecd_flag(df: pd.DataFrame) -> pd.DataFrame:
    """The file only has today's OECD flag. Build a year-aware version using the
    join years of members that entered after 1990 (config.OECD_JOIN_AFTER_1990)."""
    df = df.copy()
    join = df["iso_3_code"].map(C.OECD_JOIN_AFTER_1990)
    df["oecd_member_in_year"] = df["oecd_member"] & (join.isna() | (df["year"] >= join))
    return df


def run_cleaning(raw: pd.DataFrame | None = None, save: bool = True):
    """Run the whole raw -> cleaned pipeline. Returns (cleaned_df, processing_log_df)."""
    raw = load_raw() if raw is None else raw
    log = []

    def step(name, before, after, note):
        log.append({"step": name, "rows_in": len(before), "rows_out": len(after), "note": note})
        return after

    df = step("clean_names", raw, clean_names(raw), "Column names to lowercase_with_underscores")
    df = step("standardise_types", df, standardise_types(df),
              "Year to int, flags to bool, text stripped. No values changed.")
    df = step("add_helpers", df, add_helpers(df),
              "Added source_type, source_key, is_country, is_provisional")
    df = step("add_balanced_flag", df, add_balanced_flag(df),
              f"in_balanced_sample = total generation present every year {C.BALANCED_START}-{C.LAST_COMPLETE_YEAR}")
    df = step("add_historical_oecd_flag", df, add_historical_oecd_flag(df),
              "oecd_member_in_year uses join years of post-1990 members (config)")
    n_missing = int(df[["generation_twh", "capacity_gw", "emissions_mtco2e"]].isna().sum().sum())
    log.append({"step": "missing_values", "rows_in": len(df), "rows_out": len(df),
                "note": f"{n_missing} missing cells in generation/capacity/emissions kept as missing (not zero)"})
    n_neg = int(((df["electricity_source"] == "Net imports") & (df["generation_twh"] < 0)).sum())
    log.append({"step": "negative_net_imports", "rows_in": len(df), "rows_out": len(df),
                "note": f"{n_neg} negative Net imports rows kept (net exporters)"})
    log_df = pd.DataFrame(log)
    if save:
        C.ensure_dirs()
        try:
            df.to_parquet(C.CLEANED_PATH, index=False)
        except Exception:  # pyarrow missing -> fall back to CSV
            df.to_csv(C.CLEANED_PATH.with_suffix(".csv"), index=False)
        log_df.to_csv(C.PROCESSED_DIR / "processing_log.csv", index=False)
    return df, log_df


def load_cleaned() -> pd.DataFrame:
    if C.CLEANED_PATH.exists():
        return pd.read_parquet(C.CLEANED_PATH)
    csv = C.CLEANED_PATH.with_suffix(".csv")
    if csv.exists():
        return pd.read_csv(csv)
    return run_cleaning()[0]
