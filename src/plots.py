"""Phase 10: charts. Every chart has a title that states the finding (computed from the data),
units, and a source note. Static charts: Matplotlib; interactive map: Plotly."""
from __future__ import annotations

import matplotlib

import sys as _sys
if "ipykernel" not in _sys.modules:
    matplotlib.use("Agg")  # headless runs (GitHub Actions, scripts); notebooks keep their own backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .cleaning import slug

SOURCE_NOTE = "Source: global yearly electricity data (Ember), 1985-2024; 2025 excluded (provisional)."
COLORS = {"solar": "#f2c14e", "wind": "#4aa3a2", "hydro": "#2a6fb0", "bioenergy": "#7fb069", "other_renewables": "#b5d99c",
          "nuclear": "#8e6bbf", "coal": "#3d3d3d", "gas": "#d9822b", "other_fossil": "#a0522d",
          "renewables": "#2e8b57", "fossil": "#8b3a3a", "clean": "#3b7ea1"}
LABEL = {k: slug(k) for k in C.INDIVIDUAL}
SRC_KEYS = [slug(s) for s in C.INDIVIDUAL]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.grid": True,
                     "grid.alpha": 0.25})


def _save(fig, name, note=SOURCE_NOTE):
    C.ensure_dirs()
    fig.text(0.01, 0.005, note, fontsize=7, color="gray", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    path = C.FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _world(df, value="generation_twh", sources=SRC_KEYS, years=(1985, C.LAST_COMPLETE_YEAR)):
    w = df[(df["area"] == "World") & df["year"].between(*years)]
    return w.pivot(index="year", columns="source_key", values=value)[[k for k in sources if k in w["source_key"].unique()]]


def _share(w, a, b="total_generation"):
    return w[a] / w[b] * 100


def global_generation_trend(df):
    w = _world(df, sources=["total_generation", "demand"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(w.index, w["total_generation"], lw=2.5, color="#2a6fb0")
    ax.set_ylabel("TWh")
    x = w["total_generation"]
    ax.set_title(f"World electricity generation grew from {x.iloc[0]:,.0f} TWh in {x.index[0]} to {x.iloc[-1]:,.0f} TWh in {x.index[-1]}")
    return _save(fig, "01_global_generation_trend")


def generation_by_source(df):
    w = _world(df)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.stackplot(w.index, [w[k] for k in w.columns], labels=[k.replace("_", " ") for k in w.columns],
                 colors=[COLORS[k] for k in w.columns])
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    ax.set_ylabel("TWh")
    last = w.iloc[-1]
    ax.set_title(f"Coal still supplies {last['coal'] / last.sum() * 100:.0f}% of world electricity; solar and wind are growing fastest")
    return _save(fig, "02_generation_by_source")


def renewable_vs_fossil(df):
    w = _world(df, sources=["renewables", "fossil", "clean", "total_generation"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, lab in [("renewables", "Renewables"), ("fossil", "Fossil"), ("clean", "Clean (renewables + nuclear)")]:
        ax.plot(w.index, _share(w, k), lw=2.3, color=COLORS[k], label=lab)
    ax.set_ylabel("% of world generation")
    ax.legend()
    ax.set_title(f"Renewables supplied {_share(w, 'renewables').iloc[-1]:.1f}% of world electricity in {w.index[-1]}; fossil {_share(w, 'fossil').iloc[-1]:.1f}%")
    return _save(fig, "03_renewable_vs_fossil_share")


def renewable_growth(df):
    w = _world(df, sources=[slug(s) for s in C.RENEWABLE_PARTS])
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for k in w.columns:
        ax.plot(w.index, w[k], lw=2.2, color=COLORS[k], label=k.replace("_", " "))
    ax.legend(ncol=2)
    ax.set_ylabel("TWh")
    gain = (w.iloc[-1] - w.loc[2015]).sort_values(ascending=False)
    ax.set_title(f"{gain.index[0].capitalize()} added the most renewable electricity since 2015 (+{gain.iloc[0]:,.0f} TWh)")
    return _save(fig, "04_renewable_generation_by_source")


def top_generators(snap, n=10):
    t = snap.nlargest(n, "total_generation").iloc[::-1]
    world = snap["total_generation"].sum()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(t["area"], t["total_generation"], color="#2a6fb0")
    ax.set_xlabel("TWh, 2024")
    ax.set_title(f"The ten largest generators supply {t['total_generation'].sum() / world * 100:.0f}% of the world's electricity")
    return _save(fig, "05_top10_generating_countries")


def renewable_rankings(snap, n=12, min_twh=C.MIN_TWH_FOR_SHARE_RANKING):
    big = snap[snap["total_generation"] >= min_twh]
    a = big.nlargest(n, "renewable_share").iloc[::-1]
    b = snap.nlargest(n, "renewables").iloc[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    axs[0].barh(a["area"], a["renewable_share"], color="#2e8b57")
    axs[0].set_xlabel(f"% of generation (countries >= {min_twh:g} TWh)")
    axs[0].set_title("Highest renewable share", fontsize=11)
    axs[1].barh(b["area"], b["renewables"], color="#4aa3a2")
    axs[1].set_xlabel("TWh")
    axs[1].set_title("Largest renewable generation", fontsize=11)
    fig.suptitle("Small, hydro- or geothermal-rich countries lead on share; large economies lead on volume", fontweight="bold")
    return _save(fig, "06_renewable_rankings_2024")


def regional_comparison(cy, year=C.LAST_COMPLETE_YEAR):
    s = cy[(cy["year"] == year) & cy["continent"].notna()]
    g = s.groupby("continent")[["renewables", "nuclear", "fossil", "total_generation"]].sum()
    for k in ["renewables", "nuclear", "fossil"]:
        g[k] = g[k] / g["total_generation"] * 100
    g = g.sort_values("renewables")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    left = np.zeros(len(g))
    for k, col in [("renewables", COLORS["renewables"]), ("nuclear", COLORS["nuclear"]), ("fossil", COLORS["fossil"])]:
        ax.barh(g.index, g[k], left=left, color=col, label=k)
        left += g[k].values
    ax.set_xlabel("% of regional generation (sum of countries), 2024")
    ax.legend(ncol=3, loc="lower right")
    ax.set_title(f"{g.index[-1]} leads on renewables ({g['renewables'].iloc[-1]:.0f}%); {g['fossil'].idxmax()} is most fossil-heavy ({g['fossil'].max():.0f}%)")
    return _save(fig, "07_regional_mix_2024")


def g20_comparison(snap):
    g = snap[snap["g20_member"]].copy()
    for k in ["wind_and_solar", "hydro", "nuclear", "fossil"]:
        g[f"{k}_s"] = g[k] / g["total_generation"] * 100
    g["other_re_s"] = g["renewable_share"] - g["wind_and_solar_s"] - g["hydro_s"]
    g = g.sort_values("renewable_share")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    left = np.zeros(len(g))
    for k, lab, col in [("wind_and_solar_s", "Wind + solar", "#f2c14e"), ("hydro_s", "Hydro", COLORS["hydro"]),
                        ("other_re_s", "Other renewables", COLORS["bioenergy"]), ("nuclear_s", "Nuclear", COLORS["nuclear"]),
                        ("fossil_s", "Fossil", COLORS["fossil"])]:
        ax.barh(g["area"], g[k], left=left, color=col, label=lab)
        left += g[k].fillna(0).values
    ax.set_xlabel("% of generation, 2024")
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.set_title(f"Among G20 members, {g['area'].iloc[-1]} has the highest renewable share ({g['renewable_share'].iloc[-1]:.0f}%)")
    return _save(fig, "08_g20_mix_2024")


def g7_renewables(cy):
    g = cy[cy["iso_3_code"].isin(C.G7_ISO) & cy["year"].between(2000, C.LAST_COMPLETE_YEAR)]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for area, d in g.groupby("area"):
        ax.plot(d["year"], d["renewable_share"], lw=2, label=area)
    ax.set_ylabel("Renewables, % of generation")
    ax.legend(ncol=2, fontsize=8)
    last = g[g["year"] == C.LAST_COMPLETE_YEAR].sort_values("renewable_share")
    ax.set_title(f"G7: {last['area'].iloc[-1]} ({last['renewable_share'].iloc[-1]:.0f}%) leads and {last['area'].iloc[0]} ({last['renewable_share'].iloc[0]:.0f}%) trails on renewable share")
    return _save(fig, "09_g7_renewable_share")


def oecd_vs_non_oecd(cy):
    p = cy[cy["in_balanced_sample"] & cy["year"].between(C.BALANCED_START, C.LAST_COMPLETE_YEAR)]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    out = {}
    for lab, mask, col in [("OECD (members in that year)", p["oecd_member_in_year"], "#2a6fb0"),
                           ("non-OECD", ~p["oecd_member_in_year"], "#d9822b")]:
        s = p[mask].groupby("year")[["renewables", "total_generation"]].sum()
        out[lab] = s["renewables"] / s["total_generation"] * 100
        ax.plot(out[lab].index, out[lab], lw=2.3, color=col, label=lab)
    ax.set_ylabel("Renewables, % of group generation (weighted)")
    ax.legend()
    a, b = [v.iloc[-1] for v in out.values()]
    ax.set_title(f"Renewable share in {C.LAST_COMPLETE_YEAR}: OECD {a:.0f}% vs non-OECD {b:.0f}% (balanced sample)")
    return _save(fig, "10_oecd_vs_non_oecd", SOURCE_NOTE + " OECD membership by join year; balanced panel 2000-2024.")


def africa_vs_regions(gy):
    names = ["Africa", "Asia", "Europe", "North America", "Oceania", "Latin America and Caribbean", "Middle East"]
    g = gy[gy["area"].isin(names) & gy["year"].between(2000, C.LAST_COMPLETE_YEAR)]
    fig, ax = plt.subplots(figsize=(9, 5))
    for area, d in g.groupby("area"):
        ax.plot(d["year"], d["renewable_share"], lw=3.2 if area == "Africa" else 1.8, label=area, zorder=3 if area == "Africa" else 2)
    ax.set_ylabel("Renewables, % of generation")
    ax.legend(ncol=2, fontsize=8)
    last = g[g["year"] == C.LAST_COMPLETE_YEAR].set_index("area")["renewable_share"].sort_values()
    ax.set_title(f"Africa's renewable share ({last['Africa']:.0f}%) ranks {list(last.index[::-1]).index('Africa') + 1} of {len(last)} regions in 2024")
    return _save(fig, "11_africa_vs_other_regions", SOURCE_NOTE + " Published regional rows (Ember regions).")


def emissions_by_source(df):
    w = _world(df, value="emissions_mtco2e", sources=["coal", "gas", "other_fossil", "bioenergy", "other_renewables", "hydro", "solar", "wind", "nuclear"])
    w = w.loc[:, w.sum() > 0]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.stackplot(w.index, [w[k] for k in w.columns], labels=[k.replace("_", " ") for k in w.columns], colors=[COLORS[k] for k in w.columns])
    ax.legend(loc="upper left", fontsize=8)
    ax.set_ylabel("MtCO2e")
    ax.set_title(f"Electricity emissions reached {w.iloc[-1].sum():,.0f} MtCO2e in {w.index[-1]}, mostly from coal")
    return _save(fig, "12_emissions_by_source")


def coal_share_vs_emissions(df, year=C.LAST_COMPLETE_YEAR):
    w = df[(df["area"] == "World") & (df["year"] == year) & (df["source_type"] == "individual")].set_index("source_key")
    d = pd.DataFrame({"generation": w["generation_twh"] / w["generation_twh"].sum() * 100,
                      "emissions": w["emissions_mtco2e"] / w["emissions_mtco2e"].sum() * 100}).loc[SRC_KEYS]
    d = d.sort_values("emissions", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(d))
    ax.bar(x - 0.2, d["generation"], 0.4, label="Share of generation", color="#2a6fb0")
    ax.bar(x + 0.2, d["emissions"], 0.4, label="Share of emissions", color="#8b3a3a")
    ax.set_xticks(x, [k.replace("_", " ") for k in d.index], rotation=30)
    ax.set_ylabel("%")
    ax.legend()
    ax.set_title(f"Coal: {d.loc['coal', 'generation']:.0f}% of generation but {d.loc['coal', 'emissions']:.0f}% of emissions ({year})")
    return _save(fig, "13_coal_generation_vs_emissions_share")


def intensity_by_country(snap, n=12, min_twh=C.MIN_TWH_FOR_SHARE_RANKING):
    b = snap[(snap["total_generation"] >= min_twh) & (snap["emissions_intensity_gco2e_kwh"] >= 0)]
    lo, hi = b.nsmallest(n, "emissions_intensity_gco2e_kwh"), b.nlargest(n, "emissions_intensity_gco2e_kwh")
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    axs[0].barh(lo["area"][::-1], lo["emissions_intensity_gco2e_kwh"][::-1], color="#2e8b57")
    axs[0].set_title("Cleanest grids", fontsize=11)
    axs[1].barh(hi["area"][::-1], hi["emissions_intensity_gco2e_kwh"][::-1], color="#8b3a3a")
    axs[1].set_title("Most carbon-heavy grids", fontsize=11)
    for a in axs:
        a.set_xlabel("gCO2e per kWh, 2024")
    fig.suptitle(f"Grid carbon intensity ranges from {lo['emissions_intensity_gco2e_kwh'].iloc[0]:.0f} to {hi['emissions_intensity_gco2e_kwh'].iloc[0]:.0f} gCO2e/kWh (countries >= {min_twh:g} TWh)", fontweight="bold")
    return _save(fig, "14_emissions_intensity_by_country_2024")


def demand_vs_generation(gy):
    w = gy[(gy["area"] == "World") & (gy["year"].between(1990, C.LAST_COMPLETE_YEAR))].set_index("year")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(w.index, w["total_generation"], lw=2.5, label="Generation", color="#2a6fb0")
    if "demand" in w and w["demand"].notna().any():
        ax.plot(w.index, w["demand"], lw=1.8, ls="--", label="Demand", color="#d9822b")
    ax.set_ylabel("TWh")
    ax.legend()
    ax.set_title("World demand tracks generation closely (net imports net out across countries)")
    return _save(fig, "15_demand_vs_generation")


def capacity_vs_generation(df, year=C.LAST_COMPLETE_YEAR):
    w = df[(df["area"] == "World") & (df["year"] == year) & (df["source_type"] == "individual")].set_index("source_key")
    d = pd.DataFrame({"capacity": w["capacity_gw"] / w["capacity_gw"].sum() * 100,
                      "generation": w["generation_twh"] / w["generation_twh"].sum() * 100}).loc[SRC_KEYS].dropna()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(d))
    ax.bar(x - 0.2, d["capacity"], 0.4, label="Share of capacity (GW)", color="#7fb069")
    ax.bar(x + 0.2, d["generation"], 0.4, label="Share of generation (TWh)", color="#2a6fb0")
    ax.set_xticks(x, [k.replace("_", " ") for k in d.index], rotation=30)
    ax.set_ylabel("%")
    ax.legend()
    sol = w.loc["solar"]
    ax.set_title(f"Solar is {d.loc['solar', 'capacity']:.0f}% of capacity ({sol['capacity_gw']:,.0f} GW) but {d.loc['solar', 'generation']:.0f}% of generation")
    return _save(fig, "16_capacity_vs_generation_share_2024")


def scatter_correlations(snap, min_twh=C.MIN_TWH_FOR_SHARE_RANKING):
    s = snap[snap["total_generation"] >= min_twh].dropna(subset=["emissions_intensity_gco2e_kwh"])
    from scipy import stats
    out = []
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(s["renewable_share"], s["emissions_intensity_gco2e_kwh"], s=18, alpha=0.7, color="#2a6fb0")
    rho = stats.spearmanr(s["renewable_share"], s["emissions_intensity_gco2e_kwh"])[0]
    ax.set_xlabel("Renewable share, % (2024)")
    ax.set_ylabel("gCO2e per kWh")
    ax.set_title(f"Higher renewable share goes with lower grid intensity (Spearman {rho:.2f}, n={len(s)})")
    out.append(_save(fig, "17_scatter_renewable_share_vs_intensity"))
    t = snap[(snap["total_generation"] >= min_twh) & (snap["emissions_total_mtco2e"] > 0)]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(t["total_generation"], t["emissions_total_mtco2e"], s=18, alpha=0.7, color="#8b3a3a")
    ax.set_xscale("log")
    ax.set_yscale("log")
    rho = stats.spearmanr(t["total_generation"], t["emissions_total_mtco2e"])[0]
    ax.set_xlabel("Generation, TWh (log scale)")
    ax.set_ylabel("Emissions, MtCO2e (log scale)")
    ax.set_title(f"Bigger systems emit more, with wide spread (Spearman {rho:.2f}, n={len(t)})")
    out.append(_save(fig, "18_scatter_generation_vs_emissions"))
    return out


def etpi_chart(ranking, n=15):
    top, bot = ranking.head(n).iloc[::-1], ranking.tail(n).iloc[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.5))
    axs[0].barh(top["area"], top["etpi"], color="#2e8b57")
    axs[0].set_title("Top of the index", fontsize=11)
    axs[1].barh(bot["area"], bot["etpi"], color="#8b3a3a")
    axs[1].set_title("Bottom of the index", fontsize=11)
    for a in axs:
        a.set_xlabel("ETPI score (0-100)")
    fig.suptitle(f"Energy Transition Performance Index: {ranking['area'].iloc[0]} ranks first of {len(ranking)} countries", fontweight="bold")
    return _save(fig, "19_etpi_ranking", SOURCE_NOTE + " Equal weights; countries >= 1 TWh.")


def forecast_chart(cy, gy, fc, acc, variable="total_generation"):
    ents = fc[fc["variable"] == variable]["entity"].unique()
    fig, axs = plt.subplots(2, 3, figsize=(14, 7))
    for ax, ent in zip(axs.ravel(), ents):
        if ent == "World":
            hist = gy[gy["area"] == "World"].set_index("year")[variable]
        else:
            hist = cy[cy["area"] == ent].set_index("year")[variable]
        hist = hist.loc[C.BALANCED_START:C.LAST_COMPLETE_YEAR]
        f = fc[(fc["entity"] == ent) & (fc["variable"] == variable)]
        ax.plot(hist.index, hist, color="#2a6fb0", lw=2)
        ax.plot(f["year"], f["forecast"], color="#d9822b", lw=2, ls="--")
        ax.fill_between(f["year"], f["lower_95"], f["upper_95"], color="#d9822b", alpha=0.2)
        a = acc[(acc["entity"] == ent) & (acc["variable"] == variable)].sort_values("mae").iloc[0]
        ax.set_title(f"{ent}: {f['model'].iloc[0]} (test MAPE {a['mape_pct']:.1f}%)", fontsize=9)
        ax.set_ylabel("TWh")
    for ax in axs.ravel()[len(ents):]:
        ax.axis("off")
    fig.suptitle("Continuing past trends: 10-year forecasts with 95% intervals (not predictions)", fontweight="bold")
    return _save(fig, f"20_forecast_{variable}", SOURCE_NOTE + " Models trained to 2024; last 5 years held out for testing.")


def world_map(snap, column="renewable_share", title=None, name="renewable_share_map_2024"):
    import plotly.express as px
    fig = px.choropleth(snap, locations="iso_3_code", color=column, hover_name="area",
                        color_continuous_scale="Viridis",
                        title=title or "Renewable share of electricity generation, 2024 (%)")
    C.ensure_dirs()
    path = C.FIG_DIR / f"{name}.html"
    fig.write_html(path)
    return path


def make_all_figures(df, cy, gy, snap, etpi_ranking=None, fc=None, acc=None):
    paths = [global_generation_trend(df), generation_by_source(df), renewable_vs_fossil(df), renewable_growth(df),
             top_generators(snap), renewable_rankings(snap), regional_comparison(cy), g20_comparison(snap),
             g7_renewables(cy), oecd_vs_non_oecd(cy), africa_vs_regions(gy), emissions_by_source(df),
             coal_share_vs_emissions(df), intensity_by_country(snap), demand_vs_generation(gy),
             capacity_vs_generation(df), *scatter_correlations(snap)]
    if etpi_ranking is not None:
        paths.append(etpi_chart(etpi_ranking))
    if fc is not None:
        paths.append(forecast_chart(cy, gy, fc, acc))
    paths.append(world_map(snap))
    paths.append(world_map(snap, "total_generation", "Total electricity generation, 2024 (TWh)", "generation_map_2024"))
    return paths
