"""Phases 5-9: exploratory measures, comparisons, statistics, the Energy Transition
Performance Index (ETPI) and forecasting. Pure functions: tables in, tables out."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .cleaning import slug
from .tables import cagr, growth_table

# =========================================================================
# Phase 4/5 helpers
# =========================================================================

def verify_shares(df: pd.DataFrame, cy: pd.DataFrame) -> pd.DataFrame:
    """Compare OUR calculated shares with the dataset's own share column."""
    c = df[df["is_country"]]
    ds = c.pivot(index=["iso_3_code", "year"], columns="source_key", values="share_of_generation")
    mine = cy.set_index(["iso_3_code", "year"])
    big = mine["total_generation"] >= 1
    rows = []
    for key, name in [("renewables", "renewable_share"), ("fossil", "fossil_share"), ("clean", "clean_share"),
                      ("solar", "solar_share"), ("wind", "wind_share"), ("hydro", "hydro_share")]:
        d = (mine[name] - ds[key]).dropna().abs()
        db = d[big.reindex(d.index).fillna(False)]
        rows.append({"share": name, "n": len(d), "max_abs_diff_pp": round(d.max(), 3),
                     "pct_within_0.1pp": round((d <= 0.1).mean() * 100, 2),
                     "max_diff_pp_countries_ge_1twh": round(db.max(), 4)})
    return pd.DataFrame(rows)


def hours_in_year(year):
    year = np.asarray(year)
    return np.where((year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0)), 8784, 8760)


def capacity_factor(cy: pd.DataFrame, sources=("solar", "wind", "hydro", "nuclear", "coal", "gas")) -> pd.DataFrame:
    """Generation (TWh) / (capacity GW * hours / 1000). Rows with no capacity stay NaN."""
    out = cy[["iso_3_code", "area", "year"]].copy()
    h = hours_in_year(cy["year"])
    for s in sources:
        if s in cy and f"cap_{s}" in cy:
            cap = cy[f"cap_{s}"].where(cy[f"cap_{s}"] > 0)
            out[f"cf_{s}"] = cy[s] * 1000 / (cap * h)
    return out


def world_capacity_vs_generation(gy_world_cap: pd.DataFrame) -> pd.DataFrame:
    return gy_world_cap


def capacity_coverage(cy: pd.DataFrame, year=C.LAST_COMPLETE_YEAR, sources=("solar", "wind", "coal", "gas", "nuclear", "hydro")):
    s = cy[(cy["year"] == year) & cy["total_generation"].notna()]
    return pd.DataFrame({"source": list(sources),
                         "countries_with_capacity": [int(s[f"cap_{k}"].notna().sum()) for k in sources],
                         "countries_total": len(s)})


# =========================================================================
# Phase 6: groups and rankings
# =========================================================================

def group_masks(snap: pd.DataFrame) -> dict:
    """Boolean masks over a country snapshot. Groups overlap: compare, never sum."""
    m = {"World (countries)": pd.Series(True, index=snap.index)}
    for cont in sorted(snap["continent"].dropna().unique()):
        m[cont] = snap["continent"] == cont
    for g, flag in C.GROUP_FLAGS.items():
        m[g] = snap[flag]
    for g in ("G20", "G7", "OECD"):
        m[f"non-{g}"] = ~snap[C.GROUP_FLAGS[g]]
    return m


def group_share(df: pd.DataFrame, mask, numerator="renewables", denominator="total_generation") -> float:
    """Weighted group share (%) = sum(numerator) / sum(denominator). NOT a mean of country shares."""
    sub = df[mask].dropna(subset=[numerator, denominator])
    d = sub[denominator].sum()
    return float(sub[numerator].sum() / d * 100) if d > 0 else np.nan


def group_comparison(snap: pd.DataFrame, masks: dict | None = None) -> pd.DataFrame:
    """Same indicators, same year, every group. Weighted figures and the median country."""
    masks = group_masks(snap) if masks is None else masks
    rows = []
    for name, mask in masks.items():
        s = snap[mask]
        em = s.dropna(subset=["emissions_total_mtco2e", "total_generation"])
        rows.append({
            "group": name,
            "n_countries": len(s),
            "total_generation_twh": s["total_generation"].sum(),
            "demand_twh": s["demand"].sum(min_count=1),
            "renewable_share_weighted": group_share(snap, mask, "renewables"),
            "renewable_share_median": s["renewable_share"].median(),
            "fossil_share_weighted": group_share(snap, mask, "fossil"),
            "clean_share_weighted": group_share(snap, mask, "clean"),
            "solar_wind_share_weighted": group_share(snap, mask, "wind_and_solar"),
            "emissions_mtco2e": em["emissions_total_mtco2e"].sum(),
            "intensity_weighted_gco2e_kwh": em["emissions_total_mtco2e"].sum() / em["total_generation"].sum() * 1000,
            "intensity_median_gco2e_kwh": s["emissions_intensity_gco2e_kwh"].median(),
        })
    return pd.DataFrame(rows)


def classify_quartiles(snap: pd.DataFrame, col="renewable_share", min_twh=C.MIN_TWH_FOR_SHARE_RANKING) -> pd.DataFrame:
    """Rule: among countries >= min_twh, top quartile = Leader, bottom quartile = Laggard, rest = Middle."""
    s = snap[snap["total_generation"] >= min_twh].dropna(subset=[col]).copy()
    q1, q3 = s[col].quantile([0.25, 0.75])
    s["tier"] = np.where(s[col] >= q3, "Leader", np.where(s[col] <= q1, "Laggard", "Middle"))
    s.attrs["rule"] = f"Leader: {col} >= {q3:.1f}; Laggard: <= {q1:.1f}; countries >= {min_twh} TWh"
    return s[["iso_3_code", "area", "continent", "total_generation", col, "tier"]].sort_values(col, ascending=False)


def rankings(snap: pd.DataFrame, cy: pd.DataFrame, top=15, min_twh=C.MIN_TWH_FOR_SHARE_RANKING) -> dict:
    """Country rankings for the latest complete year. Countries only; shares need >= min_twh."""
    big = snap[snap["total_generation"] >= min_twh]
    cols = ["iso_3_code", "area", "continent"]

    def _top(df, col, asc=False, extra=()):
        return df.dropna(subset=[col]).sort_values(col, ascending=asc)[[*cols, col, *extra]].head(top).reset_index(drop=True)

    out = {
        "total_generation": _top(snap, "total_generation"),
        "renewable_generation": _top(snap, "renewables"),
        "renewable_share": _top(big, "renewable_share", extra=["total_generation"]),
        "solar_generation": _top(snap, "solar"),
        "wind_generation": _top(snap, "wind"),
        "hydro_generation": _top(snap, "hydro"),
        "fossil_share": _top(big, "fossil_share", extra=["total_generation"]),
        "emissions_total": _top(snap, "emissions_total_mtco2e"),
        "intensity_highest": _top(big[big["emissions_intensity_gco2e_kwh"] >= 0], "emissions_intensity_gco2e_kwh", extra=["total_generation"]),
        "intensity_lowest": _top(big[big["emissions_intensity_gco2e_kwh"] >= 0], "emissions_intensity_gco2e_kwh", asc=True, extra=["total_generation"]),
        "installed_capacity": _top(snap, "cap_total_generation"),
        "demand": _top(snap, "demand"),
        "net_importers": _top(snap, "net_imports"),
        "net_exporters": _top(snap, "net_imports", asc=True),
    }
    g = growth_table(cy[cy["year"].isin([C.GROWTH_START, C.LAST_COMPLETE_YEAR])], "renewables", C.GROWTH_START, C.LAST_COMPLETE_YEAR, min_start=0.1)
    g = g[g["start"] >= 0.1]
    out["renewable_growth_abs"] = g.sort_values("abs_change", ascending=False).head(top).reset_index(drop=True)
    out["renewable_growth_cagr"] = g[g["end"] >= min_twh].sort_values("cagr_pct", ascending=False).head(top).reset_index(drop=True)
    return out


def solar_wind_added(cy: pd.DataFrame, start=2015, end=C.LAST_COMPLETE_YEAR, top=15) -> pd.DataFrame:
    """Guide question 1: which countries added the most solar and wind generation?"""
    g = growth_table(cy[cy["year"].isin([start, end])], "wind_and_solar", start, end)
    return g.sort_values("abs_change", ascending=False).head(top).reset_index(drop=True)


def africa_inside(snap: pd.DataFrame, min_twh=0.1) -> pd.DataFrame:
    """Do not treat Africa as one market: dominant source per African country."""
    a = snap[(snap["continent"] == "Africa") & (snap["total_generation"] >= min_twh)].copy()
    srcs = ["hydro", "gas", "coal", "other_fossil", "solar", "wind", "nuclear", "bioenergy", "other_renewables"]
    a["dominant_source"] = a[srcs].idxmax(axis=1)
    a["dominant_share"] = a[srcs].max(axis=1) / a["total_generation"] * 100
    return a[["iso_3_code", "area", "total_generation", "renewable_share", "fossil_share", "dominant_source", "dominant_share"]] \
        .sort_values("total_generation", ascending=False).reset_index(drop=True)


def g7_story(cy: pd.DataFrame, years=(2000, 2010, 2024)) -> pd.DataFrame:
    """Mix of each G7 country in selected years (check each claim in the data before writing it)."""
    s = cy[cy["iso_3_code"].isin(C.G7_ISO) & cy["year"].isin(years)]
    return s[["area", "year", "total_generation", "renewable_share", "fossil_share", "nuclear_share",
              "hydro_share", "wind_share", "solar_share", "coal_share", "gas_share"]].round(1).sort_values(["area", "year"])


# =========================================================================
# Phase 7: statistics
# =========================================================================

def correlation_table(snap: pd.DataFrame, min_twh=C.MIN_TWH_FOR_SHARE_RANKING) -> pd.DataFrame:
    """Pearson and Spearman for the pairs named in the guide. Log scale for skewed totals."""
    s = snap[snap["total_generation"] >= min_twh].copy()
    s["log_generation"] = np.log10(s["total_generation"])
    s["log_emissions"] = np.log10(s["emissions_total_mtco2e"].where(s["emissions_total_mtco2e"] > 0))
    s["log_capacity"] = np.log10(s["cap_total_generation"].where(s["cap_total_generation"] > 0))
    s["log_demand"] = np.log10(s["demand"].where(s["demand"] > 0))
    pairs = [("renewable_share", "emissions_intensity_gco2e_kwh"), ("fossil_share", "emissions_intensity_gco2e_kwh"),
             ("log_generation", "log_emissions"), ("log_capacity", "log_generation"), ("log_demand", "log_generation")]
    rows = []
    for x, y in pairs:
        d = s[[x, y]].dropna()
        if len(d) < 5:
            continue
        pr, pp = stats.pearsonr(d[x], d[y])
        sr, sp = stats.spearmanr(d[x], d[y])
        rows.append({"x": x, "y": y, "n": len(d), "pearson_r": pr, "pearson_p": pp, "spearman_rho": sr, "spearman_p": sp})
    return pd.DataFrame(rows)


def mann_whitney(a, b, label_a="A", label_b="B", variable="renewable_share") -> dict:
    """Mann-Whitney U with sample sizes, medians and rank-biserial effect size (-1..1)."""
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"variable": variable, "group_a": label_a, "group_b": label_b, "n_a": len(a), "n_b": len(b),
            "median_a": a.median(), "median_b": b.median(), "U": u, "p_value": p,
            "rank_biserial": 2 * u / (len(a) * len(b)) - 1}


def kruskal(snap: pd.DataFrame, value="renewable_share", group="continent", min_twh=C.MIN_TWH_FOR_SHARE_RANKING) -> dict:
    s = snap[snap["total_generation"] >= min_twh].dropna(subset=[value, group])
    samples = [g[value].values for _, g in s.groupby(group) if len(g) >= 3]
    h, p = stats.kruskal(*samples)
    n = sum(len(x) for x in samples)
    return {"variable": value, "grouping": group, "n_groups": len(samples), "n": n, "H": h, "p_value": p,
            "epsilon_squared": h * (n + 1) / (n ** 2 - 1)}


def group_tests(snap: pd.DataFrame, min_twh=C.MIN_TWH_FOR_SHARE_RANKING) -> pd.DataFrame:
    """OECD / G20 / G7 vs the rest (current membership) and Africa vs the rest, on renewable share and intensity."""
    s = snap[snap["total_generation"] >= min_twh]
    rows = []
    for name, mask in [("OECD", s["oecd_member"]), ("G20", s["g20_member"]), ("Africa", s["continent"] == "Africa")]:
        for var in ("renewable_share", "emissions_intensity_gco2e_kwh"):
            rows.append(mann_whitney(s.loc[mask, var], s.loc[~mask, var], name, f"non-{name}", var))
    return pd.DataFrame(rows)


def linear_trend(years, values) -> dict:
    """Simple trend line with slope per year, r2 and p-value."""
    d = pd.DataFrame({"x": years, "y": values}).dropna()
    r = stats.linregress(d["x"], d["y"])
    return {"slope_per_year": r.slope, "r2": r.rvalue ** 2, "p_value": r.pvalue, "n": len(d)}


def peak_years(panel: pd.DataFrame, col="fossil", min_peak=1.0) -> pd.DataFrame:
    """Peak year of a column per country (balanced panel) and the fall since the peak.
    Countries whose peak is below min_peak (TWh) are skipped: percentage falls on tiny bases mislead."""
    rows = []
    for iso, g in panel.groupby("iso_3_code"):
        g = g.dropna(subset=[col])
        if g.empty or g[col].max() < min_peak:
            continue
        i = g[col].idxmax()
        last = g.loc[g["year"].idxmax()]
        rows.append({"iso_3_code": iso, "area": g["area"].iloc[0], "peak_year": int(g.loc[i, "year"]),
                     "peak_value": g.loc[i, col], "latest_value": last[col],
                     "fall_from_peak_pct": (last[col] / g.loc[i, col] - 1) * 100,
                     "fall_from_peak_abs": last[col] - g.loc[i, col]})
    return pd.DataFrame(rows)


def takeoff_year(panel: pd.DataFrame, col="solar_share", threshold=1.0) -> pd.DataFrame:
    """First year a country's share of `col` reached the threshold (%) and stayed above it."""
    rows = []
    for iso, g in panel.sort_values("year").groupby("iso_3_code"):
        g = g.dropna(subset=[col])
        above = g[g[col] >= threshold]
        year = np.nan
        for y in above["year"]:
            if (g.loc[g["year"] >= y, col] >= threshold).all():
                year = y
                break
        rows.append({"iso_3_code": iso, "area": g["area"].iloc[0] if len(g) else "", "first_year_above": year})
    return pd.DataFrame(rows)


# =========================================================================
# Phase 8: Energy Transition Performance Index
# =========================================================================
ETPI_INDICATORS = {  # name -> higher_is_better
    "renewable_share": True,
    "renewable_share_change_pp": True,
    "fossil_share": False,
    "emissions_intensity_gco2e_kwh": False,
}


def scale(s: pd.Series, higher_is_better=True, lo_q=0.05, hi_q=0.95) -> pd.Series:
    """Cap at the 5th/95th percentile, min-max to 0-100, flip when lower is better."""
    lo, hi = s.quantile(lo_q), s.quantile(hi_q)
    x = (s.clip(lo, hi) - lo) / (hi - lo) * 100
    return x if higher_is_better else 100 - x


def etpi_inputs(cy: pd.DataFrame, year=C.LAST_COMPLETE_YEAR, window=5, min_twh=C.MIN_TWH_FOR_SHARE_RANKING):
    """Indicator table for countries of the latest year. Returns (included, excluded)."""
    now = cy[cy["year"] == year].set_index("iso_3_code")
    before = cy[cy["year"] == year - window].set_index("iso_3_code")["renewable_share"]
    t = now[["area", "continent", "total_generation", "renewable_share", "fossil_share", "emissions_intensity_gco2e_kwh"]].copy()
    t["renewable_share_change_pp"] = t["renewable_share"] - before
    ok = (t["total_generation"] >= min_twh) & t[list(ETPI_INDICATORS)].notna().all(axis=1) & (t["emissions_intensity_gco2e_kwh"] >= 0)
    excluded = t[~ok].copy()
    excluded["reason"] = np.where(t.loc[~ok, "total_generation"] < min_twh, f"< {min_twh} TWh", "missing indicator")
    return t[ok].copy(), excluded


def etpi_score(inputs: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    """Weighted mean of the scaled indicators (equal weights by default)."""
    weights = weights or {k: 1 / len(ETPI_INDICATORS) for k in ETPI_INDICATORS}
    w = pd.Series(weights, dtype=float)
    w = w / w.sum()
    t = inputs.copy()
    for k, hib in ETPI_INDICATORS.items():
        t[f"s_{k}"] = scale(t[k], hib)
    t["etpi"] = sum(t[f"s_{k}"] * w[k] for k in ETPI_INDICATORS)
    t["rank"] = t["etpi"].rank(ascending=False, method="min").astype(int)
    return t.sort_values("etpi", ascending=False).reset_index()


WEIGHT_SCENARIOS = {
    "equal": {"renewable_share": .25, "renewable_share_change_pp": .25, "fossil_share": .25, "emissions_intensity_gco2e_kwh": .25},
    "level_heavy": {"renewable_share": .4, "renewable_share_change_pp": .1, "fossil_share": .25, "emissions_intensity_gco2e_kwh": .25},
    "growth_heavy": {"renewable_share": .15, "renewable_share_change_pp": .45, "fossil_share": .2, "emissions_intensity_gco2e_kwh": .2},
    "carbon_heavy": {"renewable_share": .2, "renewable_share_change_pp": .1, "fossil_share": .2, "emissions_intensity_gco2e_kwh": .5},
}


def etpi_sensitivity(cy: pd.DataFrame, top_movers=10):
    """Re-score with other weights, another time window and other minimum sizes.
    Returns (summary, movers) where summary has Spearman rank correlation vs the baseline."""
    base_in, _ = etpi_inputs(cy)
    base = etpi_score(base_in).set_index("iso_3_code")["rank"]
    runs = {}
    for name, w in WEIGHT_SCENARIOS.items():
        runs[f"weights: {name}"] = etpi_score(base_in, w).set_index("iso_3_code")["rank"]
    inp10, _ = etpi_inputs(cy, window=10)
    runs["window: 10 years"] = etpi_score(inp10).set_index("iso_3_code")["rank"]
    for m in (5, 10):
        inp, _ = etpi_inputs(cy, min_twh=m)
        runs[f"min size: {m} TWh"] = etpi_score(inp).set_index("iso_3_code")["rank"]
    summary, shifts = [], []
    for name, r in runs.items():
        common = base.index.intersection(r.index)
        # re-rank both on the common country set so a changed sample does not shift ranks mechanically
        b_c = base[common].rank(method="min")
        r_c = r[common].rank(method="min")
        rho = stats.spearmanr(b_c, r_c)[0]
        top10_overlap = len(set(b_c.nsmallest(10).index) & set(r_c.nsmallest(10).index))
        summary.append({"scenario": name, "n_countries": len(r), "spearman_vs_baseline": rho, "top10_overlap": top10_overlap})
        sh = (r_c - b_c).rename(name)
        shifts.append(sh)
    shifts = pd.concat(shifts, axis=1)
    big = shifts.abs().max(axis=1).sort_values(ascending=False).head(top_movers)
    names = cy.drop_duplicates("iso_3_code").set_index("iso_3_code")["area"]
    movers = shifts.loc[big.index].assign(max_abs_rank_shift=big).join(names).reset_index()
    return pd.DataFrame(summary), movers


# =========================================================================
# Phase 9: forecasting
# =========================================================================

def _naive_interval(train, mean, h):
    sd = np.std(np.diff(train), ddof=1)
    steps = np.arange(1, h + 1)
    return mean - 1.96 * sd * np.sqrt(steps), mean + 1.96 * sd * np.sqrt(steps)


def fit_predict(name: str, train: np.ndarray, h: int):
    """Return (mean, lower95, upper95) arrays for a model name."""
    train = np.asarray(train, dtype=float)
    n = len(train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "naive_last":
            mean = np.repeat(train[-1], h)
            lo, hi = _naive_interval(train, mean, h)
        elif name == "naive_drift":
            drift = (train[-1] - train[0]) / (n - 1)
            mean = train[-1] + drift * np.arange(1, h + 1)
            lo, hi = _naive_interval(train, mean, h)
        elif name == "linear_trend":
            import statsmodels.api as sm
            X = sm.add_constant(np.arange(n))
            res = sm.OLS(train, X).fit()
            fr = res.get_prediction(sm.add_constant(np.arange(n, n + h), has_constant="add")).summary_frame(alpha=0.05)
            mean, lo, hi = fr["mean"].values, fr["obs_ci_lower"].values, fr["obs_ci_upper"].values
        elif name == "ets_damped_trend":
            from statsmodels.tsa.exponential_smoothing.ets import ETSModel
            res = ETSModel(pd.Series(train), error="add", trend="add", damped_trend=True).fit(disp=False)
            fr = res.get_prediction(start=n, end=n + h - 1).summary_frame(alpha=0.05)
            mean, lo, hi = fr["mean"].values, fr["pi_lower"].values, fr["pi_upper"].values
        elif name == "arima_111_drift":
            from statsmodels.tsa.arima.model import ARIMA
            res = ARIMA(train, order=(1, 1, 1), trend="t").fit()
            fr = res.get_forecast(h).summary_frame(alpha=0.05)
            mean, lo, hi = fr["mean"].values, fr["mean_ci_lower"].values, fr["mean_ci_upper"].values
        else:
            raise ValueError(name)
    return np.asarray(mean), np.asarray(lo), np.asarray(hi)


MODELS = ["naive_last", "naive_drift", "linear_trend", "ets_damped_trend", "arima_111_drift"]
BASELINES = ["naive_last", "naive_drift"]


def backtest(series: pd.Series, test_years=C.FORECAST_TEST_YEARS) -> pd.DataFrame:
    """Hold out the last `test_years` years; report MAE and MAPE for every model."""
    s = series.dropna().sort_index()
    s = s[s.index <= C.LAST_COMPLETE_YEAR]
    train, test = s.iloc[:-test_years], s.iloc[-test_years:]
    rows = []
    for m in MODELS:
        try:
            pred, _, _ = fit_predict(m, train.values, test_years)
            mae = float(np.mean(np.abs(test.values - pred)))
            mape = float(np.mean(np.abs((test.values - pred) / test.values)) * 100)
        except Exception as e:  # keep the run going; record the failure
            mae, mape = np.nan, np.nan
        rows.append({"model": m, "mae": mae, "mape_pct": mape})
    r = pd.DataFrame(rows)
    best_naive = r[r["model"].isin(BASELINES)]["mae"].min()
    r["beats_naive"] = r["mae"] < best_naive
    r["train_years"] = f"{train.index.min()}-{train.index.max()}"
    r["test_years"] = f"{test.index.min()}-{test.index.max()}"
    return r


def forecast_series(series: pd.Series, horizon=C.FORECAST_HORIZON):
    """Backtest, pick the best model by held-out MAE, re-train on all years to 2024, forecast with 95% interval.
    Returns (forecast_df, accuracy_df, chosen_model)."""
    s = series.dropna().sort_index()
    s = s[s.index <= C.LAST_COMPLETE_YEAR]
    acc = backtest(s)
    chosen = acc.sort_values("mae").iloc[0]["model"]
    mean, lo, hi = fit_predict(chosen, s.values, horizon)
    years = np.arange(s.index.max() + 1, s.index.max() + 1 + horizon)
    fc = pd.DataFrame({"year": years, "forecast": mean, "lower_95": lo, "upper_95": hi, "model": chosen})
    return fc, acc, chosen


def run_forecasts(cy: pd.DataFrame, gy: pd.DataFrame, variables=("total_generation", "demand", "renewables"),
                  countries=C.FORECAST_ENTITIES_COUNTRIES, start=C.BALANCED_START):
    """Forecast World plus a few countries with complete history. Returns (accuracy, forecasts)."""
    series = {}
    world = gy[gy["area"] == "World"].set_index("year")
    for v in variables:
        if v in world and world[v].notna().sum() > 15:
            series[("World", v)] = world.loc[start:, v]
    for iso in countries:
        c = cy[cy["iso_3_code"] == iso].set_index("year")
        for v in variables:
            if v in c and c.loc[start:C.LAST_COMPLETE_YEAR, v].notna().sum() >= 20:
                series[(c["area"].iloc[0], v)] = c.loc[start:, v]
    acc_all, fc_all = [], []
    for (entity, v), s in series.items():
        fc, acc, chosen = forecast_series(s)
        acc.insert(0, "variable", v)
        acc.insert(0, "entity", entity)
        fc.insert(0, "variable", v)
        fc.insert(0, "entity", entity)
        acc_all.append(acc)
        fc_all.append(fc)
    return pd.concat(acc_all, ignore_index=True), pd.concat(fc_all, ignore_index=True)
