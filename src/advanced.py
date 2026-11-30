"""Advanced analytics (Phases 14-19): everything beyond the core guide.

1. enrich_country_year      derived indicators (net import dependence, diversification, dominant source)
2. cluster_countries        machine-learning segmentation of electricity mixes (KMeans + PCA)
3. lmdi_decomposition       what drove the change in electricity emissions (activity / fossil share / carbon intensity)
4. convergence              sigma- and beta-convergence of renewable shares
5. diversification          HHI, effective number of sources, Shannon entropy
6. trend_breaks / coal_peak structural change and peak detection
7. detect_anomalies         robust statistical (MAD) and machine-learning (Isolation Forest) anomalies
8. time_series_diagnostics  stationarity (ADF) of the world series

Rules kept (same as the rest of the project): countries only, 2025 excluded, missing stays
missing, individual sources and totals are never added together, group rows never summed.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .cleaning import slug

SRC = [slug(s) for s in C.INDIVIDUAL]           # the nine individual generation sources
MIX_COLS = ["solar_wind_share", "hydro_share", "other_re_share", "nuclear_share",
            "coal_share", "gas_share", "other_fossil_share"]
SOURCE_LABELS = {"solar": "Solar", "wind": "Wind", "hydro": "Hydro", "bioenergy": "Bioenergy",
                 "other_renewables": "Other renewables", "nuclear": "Nuclear", "coal": "Coal",
                 "gas": "Gas", "other_fossil": "Other fossil"}


# =========================================================================
# 1. Derived indicators
# =========================================================================
def diversification(cy: pd.DataFrame) -> pd.DataFrame:
    """Concentration of the generation mix, per country-year.

    Shares are of the sum of the nine INDIVIDUAL sources only (totals are never added in).
    hhi = sum(share^2), 0-1 (1 = one source). effective_sources = 1 / hhi.
    shannon_norm = Shannon entropy / ln(9), 0-1 (1 = perfectly even). Rows with no
    individual-source data stay NaN.
    """
    x = cy[[s for s in SRC if s in cy.columns]].clip(lower=0)
    tot = x.sum(axis=1, min_count=1).where(lambda s: s > 0)
    p = x.div(tot, axis=0)
    hhi = (p ** 2).sum(axis=1, min_count=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(p * np.log(p.where(p > 0))).sum(axis=1, min_count=1)
    out = pd.DataFrame({"hhi": hhi, "effective_sources": 1 / hhi, "shannon_norm": ent / np.log(len(SRC))},
                       index=cy.index)
    out.loc[tot.isna(), :] = np.nan
    ok = tot.notna()
    dom = pd.Series(np.nan, index=cy.index, dtype=object)
    if ok.any():                                   # idxmax raises on all-NaN rows, so only use rows with data
        dom[ok] = p[ok].idxmax(axis=1)
    out["dominant_source"] = dom.map(SOURCE_LABELS)
    out["dominant_share"] = p.max(axis=1).where(ok) * 100
    return out


def enrich_country_year(cy: pd.DataFrame) -> pd.DataFrame:
    """Add map- and analysis-ready indicators to the country-year table (returns a copy)."""
    t = cy.copy()
    dem = t["demand"].where(t["demand"] > 0)
    t["net_import_dependence"] = t["net_imports"] / dem * 100          # % of demand; negative = net exporter
    div = diversification(t)
    for c in div.columns:
        t[c] = div[c]
    t["solar_wind_share"] = t["wind_and_solar"] / t["total_generation"].where(t["total_generation"] > 0) * 100
    t["other_re_share"] = (t["bioenergy"] + t["other_renewables"]) / t["total_generation"].where(t["total_generation"] > 0) * 100
    t["other_fossil_share"] = t["other_fossil"] / t["total_generation"].where(t["total_generation"] > 0) * 100
    return t


# =========================================================================
# 2. Machine-learning segmentation
# =========================================================================
def cluster_features(snap: pd.DataFrame, min_twh: float = C.MIN_TWH_FOR_SHARE_RANKING) -> pd.DataFrame:
    """Feature table for clustering: seven mix shares (%) + log10 intensity. Countries >= min_twh only."""
    s = enrich_country_year(snap)
    s = s[s["total_generation"] >= min_twh].copy()
    s["log_intensity"] = np.log10(s["emissions_intensity_gco2e_kwh"].where(s["emissions_intensity_gco2e_kwh"] > 0))
    feats = s.set_index("iso_3_code")[MIX_COLS + ["log_intensity"]]
    return feats.dropna()


def cluster_countries(snap: pd.DataFrame, k_range=range(3, 9), k: int | None = None,
                      min_twh: float = C.MIN_TWH_FOR_SHARE_RANKING, seed: int = C.RANDOM_SEED):
    """KMeans on standardised mix features. k is chosen by the silhouette score unless given.

    Returns (assignments, centroids, selection) where
      assignments: iso, area, continent, cluster (int), cluster_name, pc1, pc2
      centroids:   mean feature values per cluster (original units) + n_countries
      selection:   k, silhouette
    Cluster ids are re-numbered by size (0 = largest) so results are stable between runs.
    """
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    feats = cluster_features(snap, min_twh)
    X = StandardScaler().fit_transform(feats.values)
    sel = []
    for kk in k_range:
        lab = KMeans(n_clusters=kk, n_init=20, random_state=seed).fit_predict(X)
        sel.append({"k": kk, "silhouette": float(silhouette_score(X, lab))})
    selection = pd.DataFrame(sel)
    best_k = int(k or selection.sort_values("silhouette", ascending=False).iloc[0]["k"])
    km = KMeans(n_clusters=best_k, n_init=20, random_state=seed).fit(X)
    lab = pd.Series(km.labels_, index=feats.index)
    order = lab.value_counts().index.tolist()                      # largest first
    lab = lab.map({old: new for new, old in enumerate(order)})
    pcs = PCA(n_components=2, random_state=seed).fit_transform(X)
    names = snap.drop_duplicates("iso_3_code").set_index("iso_3_code")[["area", "continent"]]
    out = pd.DataFrame({"cluster": lab, "pc1": pcs[:, 0], "pc2": pcs[:, 1]}).join(names).reset_index()
    cent = feats.assign(cluster=lab).groupby("cluster").mean()
    cent["n_countries"] = lab.value_counts().sort_index()
    cent["cluster_name"] = [name_cluster(r) for _, r in cent.iterrows()]
    out["cluster_name"] = out["cluster"].map(cent["cluster_name"])
    # make names unique if two clusters got the same label
    dup = cent["cluster_name"].duplicated(keep=False)
    if dup.any():
        cent["cluster_name"] = [f"{n} ({i})" if d else n for i, (n, d) in enumerate(zip(cent["cluster_name"], dup))]
        out["cluster_name"] = out["cluster"].map(cent["cluster_name"])
    return out, cent.reset_index(), selection


def name_cluster(row: pd.Series) -> str:
    """Plain-language label from the centroid: the dominant mix feature."""
    shares = {"Hydro": row["hydro_share"], "Nuclear": row["nuclear_share"], "Coal": row["coal_share"],
              "Gas": row["gas_share"], "Solar + wind": row["solar_wind_share"],
              "Other renewables": row["other_re_share"], "Oil and other fossil": row["other_fossil_share"]}
    top = max(shares, key=shares.get)
    return f"{top}-led" if shares[top] >= 35 else "Mixed"


# =========================================================================
# 3. Emissions decomposition (LMDI-I, additive)
# =========================================================================
def _logmean(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lm = np.where(np.isclose(a, b), a, (a - b) / (np.log(a) - np.log(b)))
    return lm


def lmdi_decomposition(e0, e1, g0, g1, f0, f1) -> dict:
    """Additive LMDI-I of the change in electricity emissions E = G x (F/G) x (E/F).

    G = total generation, F = fossil generation, E = emissions.
      activity effect:         change from more (or less) electricity generated
      fossil share effect:     change from the fossil fraction of generation
      carbon intensity effect: change in emissions per unit of fossil generation
    The three effects add up exactly to E1 - E0. All inputs must be > 0 (else NaN).
    """
    e0, e1, g0, g1, f0, f1 = (np.asarray(v, float) for v in (e0, e1, g0, g1, f0, f1))
    ok = (e0 > 0) & (e1 > 0) & (g0 > 0) & (g1 > 0) & (f0 > 0) & (f1 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        L = _logmean(e1, e0)
        act = L * np.log(g1 / g0)
        mix = L * np.log((f1 / g1) / (f0 / g0))
        car = L * np.log((e1 / f1) / (e0 / f0))
    res = {"activity": act, "fossil_share": mix, "carbon_intensity": car, "total": e1 - e0}
    return {k: np.where(ok, v, np.nan) for k, v in res.items()}


def decompose_countries(cy: pd.DataFrame, start: int = C.GROWTH_START, end: int = C.LAST_COMPLETE_YEAR) -> pd.DataFrame:
    """Per-country decomposition between two years (countries with valid data in both)."""
    cols = ["emissions_total_mtco2e", "total_generation", "fossil"]
    a = cy[cy["year"] == start].set_index("iso_3_code")[cols]
    b = cy[cy["year"] == end].set_index("iso_3_code")[cols]
    j = a.join(b, lsuffix="0", rsuffix="1", how="inner").dropna()
    d = lmdi_decomposition(j["emissions_total_mtco2e0"], j["emissions_total_mtco2e1"], j["total_generation0"],
                           j["total_generation1"], j["fossil0"], j["fossil1"])
    out = pd.DataFrame({k: v for k, v in d.items()}, index=j.index).dropna()
    names = cy.drop_duplicates("iso_3_code").set_index("iso_3_code")[["area", "continent"]]
    out = out.join(names)
    out["start_year"], out["end_year"] = start, end
    return out.reset_index().sort_values("total")


def decompose_world(cy: pd.DataFrame, periods=((2000, 2010), (2010, 2015), (2015, 2024), (2000, 2024))) -> pd.DataFrame:
    """World decomposition on the balanced panel (same countries in every year), summed over countries.

    Summing country effects is valid here because countries do not overlap and every effect is additive.
    """
    p = cy[cy["in_balanced_sample"] == True]  # noqa: E712
    rows = []
    for s, e in periods:
        d = decompose_countries(p, s, e)
        r = {k: float(d[k].sum()) for k in ["activity", "fossil_share", "carbon_intensity", "total"]}
        r.update(period=f"{s}-{e}", n_countries=len(d))
        rows.append(r)
    out = pd.DataFrame(rows)
    out["check_sum_gap"] = out["total"] - out[["activity", "fossil_share", "carbon_intensity"]].sum(axis=1)
    return out[["period", "n_countries", "activity", "fossil_share", "carbon_intensity", "total", "check_sum_gap"]]


# =========================================================================
# 4. Convergence
# =========================================================================
def sigma_convergence(panel: pd.DataFrame, col: str = "renewable_share") -> pd.DataFrame:
    """Spread of `col` across the balanced panel by year: std, coefficient of variation, IQR."""
    g = panel.groupby("year")[col]
    out = pd.DataFrame({"mean": g.mean(), "std": g.std(), "iqr": g.quantile(.75) - g.quantile(.25)})
    out["cv"] = out["std"] / out["mean"]
    return out.reset_index()


def beta_convergence(panel: pd.DataFrame, col: str = "renewable_share", start: int = C.BALANCED_START,
                     end: int = C.LAST_COMPLETE_YEAR, min_twh: float = C.MIN_TWH_FOR_SHARE_RANKING) -> dict:
    """Absolute beta-convergence: annual change (pp/year) regressed on the starting level.

    Negative slope = countries that started lower moved faster (catch-up). HC3 robust errors.
    Countries must have >= min_twh in the start year. Not a causal statement.
    """
    import statsmodels.api as sm
    a = panel[panel["year"] == start].set_index("iso_3_code")
    b = panel[panel["year"] == end].set_index("iso_3_code")
    d = pd.DataFrame({"x0": a[col], "x1": b[col], "gen": a["total_generation"]}).dropna()
    d = d[d["gen"] >= min_twh]
    d["rate"] = (d["x1"] - d["x0"]) / (end - start)
    res = sm.OLS(d["rate"], sm.add_constant(d["x0"])).fit(cov_type="HC3")
    return {"indicator": col, "start": start, "end": end, "n": int(len(d)), "slope": float(res.params["x0"]),
            "intercept": float(res.params["const"]), "p_value": float(res.pvalues["x0"]),
            "r2": float(res.rsquared), "converging": bool(res.params["x0"] < 0 and res.pvalues["x0"] < 0.05)}


# =========================================================================
# 5/6. Structural change, trend detection, peaks
# =========================================================================
def trend_break(years, values, min_seg: int = 5) -> dict:
    """Single structural break in a linear trend (piecewise least squares).

    Tries every break year leaving >= min_seg points on each side; picks the lowest SSE.
    Reports slopes before/after and an F-test p-value against one straight line (a screening
    tool: the break year is the best single candidate, not a proven event).
    """
    d = pd.DataFrame({"x": np.asarray(years, float), "y": np.asarray(values, float)}).dropna().sort_values("x")
    n = len(d)
    if n < 2 * min_seg + 2:
        return {"break_year": np.nan, "slope_before": np.nan, "slope_after": np.nan, "p_value": np.nan, "n": n}
    x, y = d["x"].to_numpy(), d["y"].to_numpy()
    base = np.polyfit(x, y, 1)
    sse0 = float(((y - np.polyval(base, x)) ** 2).sum())
    best = None
    for i in range(min_seg, n - min_seg + 1):
        l, r = slice(0, i), slice(i, n)
        pl, pr = np.polyfit(x[l], y[l], 1), np.polyfit(x[r], y[r], 1)
        sse = float(((y[l] - np.polyval(pl, x[l])) ** 2).sum() + ((y[r] - np.polyval(pr, x[r])) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, int(x[i]), pl[0], pr[0])
    sse1, by, sb, sa = best
    df2 = n - 4
    with np.errstate(divide="ignore", invalid="ignore"):
        f = ((sse0 - sse1) / 2) / (sse1 / df2) if sse1 > 1e-12 else np.inf
    p = float(stats.f.sf(f, 2, df2)) if np.isfinite(f) else 0.0
    return {"break_year": by, "slope_before": float(sb), "slope_after": float(sa), "p_value": p, "n": n}


def trend_breaks(panel: pd.DataFrame, col: str = "renewable_share", min_twh: float = C.MIN_TWH_FOR_SHARE_RANKING,
                 alpha: float = 0.01) -> pd.DataFrame:
    """Break year per balanced-panel country (>= min_twh in the last year). Marks `significant` at alpha."""
    last = panel[panel["year"] == panel["year"].max()].set_index("iso_3_code")["total_generation"]
    rows = []
    for iso, g in panel.groupby("iso_3_code"):
        if last.get(iso, 0) < min_twh:
            continue
        r = trend_break(g["year"], g[col])
        r.update(iso_3_code=iso, area=g["area"].iloc[0], continent=g["continent"].iloc[0])
        rows.append(r)
    out = pd.DataFrame(rows).dropna(subset=["break_year"])
    out["significant"] = out["p_value"] < alpha          # optimistic: the break year was searched, not pre-specified
    out["slope_change"] = out["slope_after"] - out["slope_before"]
    out["strong"] = out["significant"] & (out["slope_change"].abs() >= 0.5)   # also a material change (>= 0.5 pp/year)
    return out.sort_values("slope_change", ascending=False).reset_index(drop=True)


def coal_peak(panel: pd.DataFrame, min_peak: float = 1.0) -> pd.DataFrame:
    """Peak year of coal generation per balanced-panel country, 2000-2024.

    status: 'past peak' (fell >= 5% from the peak), 'at or near peak' (peak in the last 2 years or
    within 5%). Peaks in 2000 or 2024 are edge cases (the true peak may lie outside the window).
    """
    rows = []
    for iso, g in panel.groupby("iso_3_code"):
        g = g.dropna(subset=["coal"])
        if g.empty or g["coal"].max() < min_peak:
            continue
        i = g["coal"].idxmax()
        peak_y, peak_v = int(g.loc[i, "year"]), float(g.loc[i, "coal"])
        last = g.loc[g["year"].idxmax()]
        fall = (last["coal"] / peak_v - 1) * 100
        rows.append({"iso_3_code": iso, "area": g["area"].iloc[0], "continent": g["continent"].iloc[0],
                     "coal_peak_year": peak_y, "coal_peak_twh": peak_v, "coal_latest_twh": float(last["coal"]),
                     "fall_from_peak_pct": fall,
                     "status": "past peak" if fall <= -5 else "at or near peak",
                     "edge_case": peak_y in (g["year"].min(), g["year"].max())})
    return pd.DataFrame(rows).sort_values("coal_peak_year").reset_index(drop=True)


# =========================================================================
# 7. Anomaly detection
# =========================================================================
def anomaly_features(panel: pd.DataFrame, min_twh: float = C.MIN_TWH_FOR_SHARE_RANKING) -> pd.DataFrame:
    """Year-on-year features per country-year (consecutive years only) for countries >= min_twh."""
    t = panel.sort_values(["iso_3_code", "year"]).copy()
    g = t.groupby("iso_3_code")
    consecutive = (t["year"] - g["year"].shift(1)) == 1
    prev_gen = g["total_generation"].shift(1).where(consecutive)
    t["gen_growth_pct"] = (t["total_generation"] / prev_gen.where(prev_gen > 0) - 1) * 100
    t["renew_change_pp"] = (t["renewable_share"] - g["renewable_share"].shift(1)).where(consecutive)
    prev_int = g["emissions_intensity_gco2e_kwh"].shift(1).where(consecutive)
    t["intensity_change_pct"] = (t["emissions_intensity_gco2e_kwh"] / prev_int.where(prev_int > 0) - 1) * 100
    t = t[(t["total_generation"] >= min_twh) & (prev_gen >= min_twh)]
    return t[["iso_3_code", "area", "year", "total_generation", "gen_growth_pct", "renew_change_pp",
              "intensity_change_pct"]].dropna().reset_index(drop=True)


def _robust_z(s: pd.Series) -> pd.Series:
    med = s.median()
    mad = (s - med).abs().median()
    return (s - med) / (1.4826 * mad) if mad > 0 else s * 0


def detect_anomalies(panel: pd.DataFrame, z_threshold: float = 4.0, contamination: float = 0.01,
                     seed: int = C.RANDOM_SEED) -> pd.DataFrame:
    """Two independent detectors on year-on-year changes.

    statistical: |robust z| (median/MAD, computed within each country) above z_threshold on any feature.
    machine learning: Isolation Forest on the standardised features (global, `contamination` share flagged).
    Output keeps every flagged row with both flags and `n_flags` (2 = both methods agree). These are
    candidates for review (series breaks, COVID-19, outages), not errors.
    """
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    f = anomaly_features(panel)
    feats = ["gen_growth_pct", "renew_change_pp", "intensity_change_pct"]
    z = f.groupby("iso_3_code")[feats].transform(_robust_z)
    f["max_abs_z"] = z.abs().max(axis=1)
    f["stat_flag"] = f["max_abs_z"] > z_threshold
    X = StandardScaler().fit_transform(f[feats].clip(-200, 200))
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=seed).fit(X)
    f["ml_flag"] = iso.predict(X) == -1
    f["ml_score"] = -iso.score_samples(X)
    f["n_flags"] = f["stat_flag"].astype(int) + f["ml_flag"].astype(int)
    return f[f["n_flags"] > 0].sort_values(["n_flags", "ml_score"], ascending=False).reset_index(drop=True)


# =========================================================================
# 8. Time-series diagnostics
# =========================================================================
def time_series_diagnostics(gy: pd.DataFrame, start: int = C.BALANCED_START) -> pd.DataFrame:
    """Augmented Dickey-Fuller test (levels and first differences) for the World series, to 2024."""
    from statsmodels.tsa.stattools import acf, adfuller
    w = gy[(gy["area"] == "World") & gy["year"].between(start, C.LAST_COMPLETE_YEAR)].set_index("year")
    rows = []
    for col in ["total_generation", "renewables", "fossil", "renewable_share", "emissions_intensity_gco2e_kwh"]:
        s = w[col].dropna()
        if len(s) < 12:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_lvl = adfuller(s, regression="ct", autolag="AIC")[1]
            p_dif = adfuller(s.diff().dropna(), regression="c", autolag="AIC")[1]
            a1 = float(acf(s.diff().dropna(), nlags=1)[1])
        rows.append({"series": col, "n": len(s), "adf_p_levels": p_lvl, "adf_p_first_diff": p_dif,
                     "levels_stationary_5pct": bool(p_lvl < 0.05), "first_diff_stationary_5pct": bool(p_dif < 0.05),
                     "acf_lag1_of_changes": a1})
    return pd.DataFrame(rows)


# =========================================================================
# Convenience: run everything
# =========================================================================
def run_advanced(cy: pd.DataFrame, gy: pd.DataFrame, snap: pd.DataFrame) -> dict:
    """Run every advanced method on the standard tables. Returns a dict of DataFrames."""
    cye = enrich_country_year(cy)
    snap_e = cye[cye["year"] == C.LAST_COMPLETE_YEAR].dropna(subset=["total_generation"]).reset_index(drop=True)
    panel = cye[(cye["in_balanced_sample"] == True) & cye["year"].between(C.BALANCED_START, C.LAST_COMPLETE_YEAR)]  # noqa: E712
    clusters, centroids, selection = cluster_countries(snap_e)
    out = {
        "country_year_enriched": cye,
        "clusters": clusters, "cluster_centroids": centroids, "cluster_selection": selection,
        "decomp_world": decompose_world(cye),
        "decomp_countries": decompose_countries(cye),
        "sigma_convergence": sigma_convergence(panel[panel["total_generation"] >= 1]),
        "beta_convergence": pd.DataFrame([beta_convergence(panel, "renewable_share"),
                                          beta_convergence(panel, "emissions_intensity_gco2e_kwh")]),
        "trend_breaks": trend_breaks(panel),
        "coal_peak": coal_peak(panel),
        "anomalies": detect_anomalies(panel),
        "ts_diagnostics": time_series_diagnostics(gy),
        "diversification_2024": snap_e[["iso_3_code", "area", "continent", "total_generation", "hhi",
                                        "effective_sources", "shannon_norm", "dominant_source", "dominant_share"]]
                                .sort_values("effective_sources", ascending=False).reset_index(drop=True),
        "net_import_dependence_2024": snap_e[["iso_3_code", "area", "continent", "demand", "net_imports",
                                              "net_import_dependence"]].dropna(subset=["net_import_dependence"])
                                      .sort_values("net_import_dependence", ascending=False).reset_index(drop=True),
    }
    return out
