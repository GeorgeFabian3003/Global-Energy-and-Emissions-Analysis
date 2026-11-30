"""Analytical dashboard and landing page (HTML, Plotly) for GitHub Pages.

docs/dashboard.html  : KPIs + interactive charts (mix, renewables vs fossil, ETPI, clusters,
                       emissions decomposition, convergence, forecast, group comparison table)
docs/index.html      : landing page that links the dashboard, the maps and the reports

All numbers come from the pipeline tables passed in: nothing is typed by hand.
"""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .cleaning import slug

SRC = [slug(s) for s in C.INDIVIDUAL]
COLORS = {"solar": "#f2c14e", "wind": "#4aa3a2", "hydro": "#2a6fb0", "bioenergy": "#7fb069", "other_renewables": "#b5d99c",
          "nuclear": "#8e6bbf", "coal": "#3d3d3d", "gas": "#d9822b", "other_fossil": "#a0522d"}
CSS = """body{font-family:Arial,Helvetica,sans-serif;margin:0;color:#222;background:#fafafa}
header{background:#12355b;color:#fff;padding:18px 24px}h1{margin:0;font-size:22px}header p{margin:4px 0 0;font-size:13px;opacity:.85}
main{max-width:1180px;margin:0 auto;padding:16px}.kpis{display:flex;flex-wrap:wrap;gap:12px;margin:8px 0 16px}
.kpi{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 16px;min-width:200px}.kpi b{display:block;font-size:24px}
.kpi span{font-size:12px;color:#555}.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px;margin:12px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:12px}h2{font-size:16px;margin:18px 0 4px}
.note{font-size:12px;color:#555}table{border-collapse:collapse;font-size:12px;width:100%}th,td{border-bottom:1px solid #e5e5e5;padding:4px 6px;text-align:right}
th:first-child,td:first-child{text-align:left}a{color:#12557f}"""


def _kpi(value: str, label: str) -> str:
    return f'<div class="kpi"><b>{html.escape(value)}</b><span>{html.escape(label)}</span></div>'


def _fig_html(fig, first: bool) -> str:
    fig.update_layout(margin=dict(l=50, r=15, t=50, b=40), font=dict(size=12), template="plotly_white")
    return fig.to_html(full_html=False, include_plotlyjs="cdn" if first else False, config={"displaylogo": False, "responsive": True})


def build_figures(df, cy, gy, snap, etpi, fc, acc, adv: dict) -> dict:
    """Return {name: plotly figure}. Every chart title states the finding (computed from data)."""
    import plotly.graph_objects as go
    figs = {}
    y = C.LAST_COMPLETE_YEAR
    w = gy[(gy["area"] == "World") & gy["year"].between(2000, y)].set_index("year")

    f = go.Figure()
    for k in SRC:
        f.add_trace(go.Scatter(x=w.index, y=w[k], stackgroup="one", name=k.replace("_", " "), line=dict(width=0.5), fillcolor=COLORS[k],
                               hovertemplate="%{y:,.0f} TWh<extra>" + k.replace("_", " ") + "</extra>"))
    f.update_layout(title=f"World generation by source: coal still {w['coal_share'].iloc[-1]:.0f}% of electricity in {y}", yaxis_title="TWh")
    figs["mix"] = f

    f = go.Figure()
    for k, lab, col in [("renewable_share", "Renewables", "#2e8b57"), ("fossil_share", "Fossil", "#8b3a3a"), ("clean_share", "Clean", "#3b7ea1")]:
        f.add_trace(go.Scatter(x=w.index, y=w[k], name=lab, line=dict(color=col, width=3)))
    f.update_layout(title=f"Renewables reached {w['renewable_share'].iloc[-1]:.1f}% of world electricity in {y} (from {w['renewable_share'].iloc[0]:.1f}% in 2000)",
                    yaxis_title="% of generation")
    figs["shares"] = f

    top = etpi.head(15).iloc[::-1]
    f = go.Figure(go.Bar(x=top["etpi"], y=top["area"], orientation="h", marker_color="#2e8b57",
                         hovertemplate="%{y}: %{x:.1f}<extra></extra>"))
    f.update_layout(title=f"Energy Transition Performance Index: {etpi['area'].iloc[0]} ranks first of {len(etpi)} countries", xaxis_title="ETPI (0-100)")
    figs["etpi"] = f

    if "clusters" in adv:
        cl, cent = adv["clusters"], adv["cluster_centroids"]
        f = go.Figure()
        for nm in cent.sort_values("cluster")["cluster_name"]:
            s = cl[cl["cluster_name"] == nm]
            f.add_trace(go.Scatter(x=s["pc1"], y=s["pc2"], mode="markers", name=f"{nm} ({len(s)})", text=s["area"],
                                   hovertemplate="%{text}<extra>" + nm + "</extra>"))
        f.update_layout(title=f"{len(cent)} country segments by electricity mix (PCA view of the K-means clusters)",
                        xaxis_title="Principal component 1", yaxis_title="Principal component 2")
        figs["clusters"] = f

    if "decomp_world" in adv:
        d = adv["decomp_world"]
        f = go.Figure()
        for k, lab, col in [("activity", "Activity (more electricity)", "#d9822b"), ("fossil_share", "Fossil share of generation", "#2e8b57"),
                            ("carbon_intensity", "Carbon intensity of fossil generation", "#2a6fb0"), ("total", "Total change", "#222222")]:
            f.add_trace(go.Bar(x=d["period"], y=d[k], name=lab, marker_color=col))
        f.update_layout(barmode="group", yaxis_title="Change in emissions, MtCO2e",
                        title="What changed electricity emissions? More generation pushed up, cleaner mixes pushed down")
        figs["decomp"] = f

    if "sigma_convergence" in adv:
        s = adv["sigma_convergence"]
        f = go.Figure(go.Scatter(x=s["year"], y=s["std"], line=dict(color="#12355b", width=3)))
        f.update_layout(title="Spread of renewable shares across countries (sigma convergence; balanced panel, >= 1 TWh)",
                        yaxis_title="Std. deviation, percentage points")
        figs["sigma"] = f

    if fc is not None and acc is not None:
        e = fc[(fc["entity"] == "World") & (fc["variable"] == "total_generation")]
        if len(e):
            f = go.Figure()
            f.add_trace(go.Scatter(x=w.index, y=w["total_generation"], name="History", line=dict(color="#2a6fb0", width=3)))
            f.add_trace(go.Scatter(x=e["year"], y=e["upper_95"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
            f.add_trace(go.Scatter(x=e["year"], y=e["lower_95"], fill="tonexty", fillcolor="rgba(217,130,43,0.2)", line=dict(width=0),
                                   name="95% interval"))
            f.add_trace(go.Scatter(x=e["year"], y=e["forecast"], name=f"Forecast ({e['model'].iloc[0]})", line=dict(color="#d9822b", dash="dash", width=3)))
            f.update_layout(title="World generation: continuation of past trends (a projection, not a prediction)", yaxis_title="TWh")
            figs["forecast"] = f
    return figs


def group_table_html(gc: pd.DataFrame) -> str:
    cols = ["group", "n_countries", "total_generation_twh", "renewable_share_weighted", "renewable_share_median",
            "fossil_share_weighted", "intensity_weighted_gco2e_kwh"]
    heads = ["Group", "Countries", "Generation (TWh)", "Renewables % (weighted)", "Renewables % (median country)", "Fossil % (weighted)",
             "Intensity (gCO2e/kWh)"]
    rows = "".join("<tr><td>" + html.escape(str(r["group"])) + "</td>" + "".join(
        f"<td>{r[c]:,.0f}</td>" if c in ("n_countries", "total_generation_twh", "intensity_weighted_gco2e_kwh") else f"<td>{r[c]:.1f}</td>"
        for c in cols[1:]) + "</tr>" for _, r in gc.iterrows())
    return "<table><tr>" + "".join(f"<th>{h}</th>" for h in heads) + "</tr>" + rows + "</table>"


def write_dashboard(df, cy, gy, snap, etpi, fc, acc, adv: dict, gc: pd.DataFrame, path: Path | None = None) -> Path:
    path = Path(path or C.DOCS_DIR / "dashboard.html")
    y = C.LAST_COMPLETE_YEAR
    w = gy[(gy["area"] == "World") & (gy["year"] == y)].iloc[0]
    w0 = gy[(gy["area"] == "World") & (gy["year"] == 2000)].iloc[0]
    kpis = "".join([
        _kpi(f"{w['total_generation']:,.0f} TWh", f"World generation {y} ({w0['total_generation']:,.0f} TWh in 2000)"),
        _kpi(f"{w['renewable_share']:.1f}%", f"Renewable share {y} ({w0['renewable_share']:.1f}% in 2000)"),
        _kpi(f"{w['fossil_share']:.1f}%", f"Fossil share {y}"),
        _kpi(f"{w['emissions_total_mtco2e']:,.0f} MtCO2e", f"Electricity emissions {y}"),
        _kpi(f"{w['emissions_intensity_gco2e_kwh']:.0f} g/kWh", f"Emissions intensity {y}"),
    ])
    figs = build_figures(df, cy, gy, snap, etpi, fc, acc, adv)
    blocks, first = [], True
    for name in ["mix", "shares", "etpi", "clusters", "decomp", "sigma", "forecast"]:
        if name in figs:
            blocks.append(f'<div class="card">{_fig_html(figs[name], first)}</div>')
            first = False
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Global electricity dashboard</title><style>{CSS}</style></head><body>
<header><h1>Global electricity, renewables and carbon emissions: dashboard</h1>
<p>Yearly data, 1985-{y} (2025 is provisional and excluded). <a style="color:#cfe3f5" href="index.html">Home</a> |
<a style="color:#cfe3f5" href="maps/index.html">Interactive maps</a></p></header><main>
<div class="kpis">{kpis}</div>
<div class="grid">{''.join(blocks)}</div>
<h2>Group comparison, {y} (groups overlap: compared side by side, never summed)</h2>
<div class="card">{group_table_html(gc)}</div>
<p class="note">Group shares are generation-weighted (sum of numerators / sum of denominators), shown beside the median country.
Countries only; missing values are never filled with zero; membership flags are current membership.
Source: Ember global yearly electricity data. All values are produced by the pipeline (see outputs/reports/key_figures.csv).</p>
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path


def write_landing(path: Path | None = None, has_maps: bool = True) -> Path:
    path = Path(path or C.DOCS_DIR / "index.html")
    items = ['<li><a href="dashboard.html"><b>Dashboard</b></a>: key figures and interactive charts</li>']
    if has_maps:
        items += ['<li><a href="maps/index.html"><b>Interactive world maps</b></a>: explorer, animated maps (2000-2024), clusters, '
                  'dominant source, change since 2015, coal peak year, net import dependence, Energy Transition Performance Index</li>',
                  '<li><a href="maps/country_comparison.html"><b>Country comparison</b></a>: pick countries and an indicator</li>']
    items += ['<li>Methodology, data dictionary and data quality report: see the <code>docs/</code> folder of the repository.</li>']
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Global electricity analysis</title><style>{CSS}</style></head><body>
<header><h1>Global Electricity Generation, Renewable Energy and Carbon Emissions Analysis</h1>
<p>Reproducible Python analytics: pandas, SciPy, statsmodels, scikit-learn, Plotly. Built and tested in Google Colab.</p></header>
<main><ul>{''.join(items)}</ul>
<p class="note">Rules: countries only for totals and rankings; groups overlap and are never summed; individual sources and totals are never added;
missing is never zero; 2025 is provisional and excluded; joins use ISO 3 codes.</p></main></body></html>"""
    path.write_text(page, encoding="utf-8")
    return path
